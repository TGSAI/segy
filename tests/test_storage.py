"""Range and SEG-Y integration tests for fsspec and opt-in obstore."""

from __future__ import annotations

import multiprocessing
import sys
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest
from fsspec import AbstractFileSystem
from numpy.testing import assert_array_equal

from segy import SegyFactory
from segy import SegyFile
from segy import _storage
from segy._storage import ForkedObstoreError
from segy._storage import FsspecStorage
from segy._storage import base
from segy._storage import open_storage
from segy.config import SegyFileSettings
from segy.indexing import TraceIndexer
from segy.schema import Endianness
from segy.schema import ScalarType
from segy.schema import SegyStandard
from segy.schema import TextHeaderEncoding
from segy.standards import get_segy_standard

if TYPE_CHECKING:
    from types import ModuleType

    from conftest import HttpRangeServerFactory

    from segy._storage import StorageBackend
    from segy._storage import StorageBackendName

DATA = bytes(range(64))


@pytest.fixture
def local_segy_path(tmp_path: Path) -> Path:
    """Write six traces with distinct headers and samples."""
    spec = get_segy_standard(SegyStandard.REV1)
    spec.endianness = Endianness.BIG
    spec.trace.data.format = ScalarType.FLOAT32
    spec.set_text_header_encoding(TextHeaderEncoding.ASCII)
    factory = SegyFactory(spec=spec, sample_interval=2000, samples_per_trace=16)
    headers = factory.create_trace_header_template(6)
    samples = factory.create_trace_sample_template(6)
    for idx in range(6):
        headers["trace_seq_num_line"][idx] = idx + 1
        samples[idx] = float(idx)

    path = tmp_path / "sample.segy"
    path.write_bytes(
        factory.create_textual_header()
        + factory.create_binary_header()
        + factory.create_traces(headers, samples)
    )
    return path


class StorageContract:
    """Shared range and file-access contracts for both storage backends."""

    backend: StorageBackendName

    @pytest.fixture
    def storage(self, tmp_path: Path) -> StorageBackend:
        """Read a real local file through the selected backend."""
        path = tmp_path / "ranges.bin"
        path.write_bytes(DATA)
        return open_storage(path, backend=self.backend)

    def test_single_range(self, storage: StorageBackend) -> None:
        """Require exact reads and reject invalid offsets and lengths."""
        assert storage.size == len(DATA)
        assert storage.read_range(10, 20) == DATA[10:30]
        with pytest.raises(OSError, match="Short read"):
            storage.read_range(len(DATA) - 2, 4)
        with pytest.raises(ValueError, match="Invalid byte range"):
            storage.read_range(-1, 0)
        with pytest.raises(ValueError, match="Invalid byte range"):
            storage.read_range(0, -1)

    @pytest.mark.parametrize(
        ("starts", "ends", "message"),
        [
            ([0, 2], [2], "Mismatched range bounds"),
            ([-1], [2], "Invalid byte range"),
            ([5], [3], "Invalid byte range"),
            ([0, -1], [0, -1], "Invalid byte range"),
        ],
    )
    def test_invalid_bounds(
        self, storage: StorageBackend, starts: list[int], ends: list[int], message: str
    ) -> None:
        """Validate all bounds before dropping empty ranges or merging."""
        with pytest.raises(ValueError, match=message):
            storage.read_range_buffers(starts, ends)
        with pytest.raises(ValueError, match=message):
            storage.read_range_buffers(starts, ends, coalesce_adjacent=False)
        with pytest.raises(ValueError, match=message):
            storage.read_ranges(starts, ends)

    def test_empty_ranges_skip_io(
        self, storage: StorageBackend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Preserve empty buffer positions without fetching bytes."""
        fetch = Mock()
        monkeypatch.setattr(storage, "_fetch_range", fetch)
        monkeypatch.setattr(storage, "_fetch_range_buffers", fetch)
        assert storage.read_range(10, 0) == b""
        assert storage.read_range_buffers([], []) == []
        assert storage.read_range_buffers([8, 0, 8], [8, 0, 8]) == [b""] * 3
        assert (
            storage.read_range_buffers([8, 0, 8], [8, 0, 8], coalesce_adjacent=False)
            == [b""] * 3
        )
        assert storage.read_ranges([], []) == bytearray()
        assert storage.read_ranges([8, 0, 8], [8, 0, 8]) == bytearray()
        fetch.assert_not_called()

    def test_exact_and_merged_ranges(self, storage: StorageBackend) -> None:
        """Only merged reads sort, deduplicate and combine overlapping ranges."""
        starts = [32, 8, 4, 0, 8, 6, 16]
        ends = [40, 16, 4, 10, 16, 12, 20]
        expected = [DATA[s:e] for s, e in zip(starts, ends, strict=True)]
        buffers = storage.read_range_buffers(starts, ends)
        assert [bytes(buf) for buf in buffers] == expected
        disjoint_buffers = storage.read_range_buffers(
            starts, ends, coalesce_adjacent=False
        )
        assert [bytes(buf) for buf in disjoint_buffers] == expected
        assert storage.read_ranges(starts, ends) == DATA[:20] + DATA[32:40]
        assert storage.read_ranges([4, 0], [8, 6], block_size=6) == DATA[:6] + DATA[4:8]

    def test_file_buffers_and_indexers(self, local_segy_path: Path) -> None:
        """Expose exact buffers and one usable filesystem across file accessors."""
        raw = local_segy_path.read_bytes()
        file = SegyFile(
            local_segy_path, settings=SegyFileSettings(storage_backend=self.backend)
        )
        buffers = file.read_range_buffers((3200, 10, 0), (3240, 10, 16))
        assert [bytes(buf) for buf in buffers] == [raw[3200:3240], b"", raw[:16]]
        split_buffers = file.read_range_buffers(
            (0, 16, 16, 32), (16, 32, 16, 48), coalesce_adjacent=False
        )
        assert [bytes(buf) for buf in split_buffers] == [
            raw[:16],
            raw[16:32],
            b"",
            raw[32:48],
        ]
        assert isinstance(file.fs, AbstractFileSystem)
        for indexer in (file.trace, file.sample, file.header):
            assert indexer.fs is file.fs
            assert indexer.fs.read_bytes(indexer.url, 0, 4) == raw[:4]


class TestFsspecStorage(StorageContract):
    """Default backend and legacy fsspec compatibility."""

    backend = "fsspec"

    def test_default_never_loads_obstore(
        self, local_segy_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Installing obstore must not change the default backend or its options."""
        monkeypatch.delenv("SEGY_STORAGE_BACKEND", raising=False)
        load = Mock(side_effect=ImportError)
        monkeypatch.setattr(_storage, "import_module", load)
        settings = SegyFileSettings(storage_options={"auto_mkdir": True})
        file = SegyFile(local_segy_path, settings=settings)
        assert isinstance(file._storage, FsspecStorage)
        assert file.fs.auto_mkdir is True
        load.assert_not_called()
        with pytest.raises(ImportError, match=r"segy\[obstore\]"):
            open_storage(local_segy_path, backend="obstore")

    def test_auto_is_not_a_backend(self) -> None:
        """Backend selection must be explicit, not inferred from installed packages."""
        with pytest.raises(ValueError, match="storage_backend"):
            SegyFileSettings(storage_backend="auto")  # type: ignore[arg-type]

    def test_lazy_size(self) -> None:
        """Wrapping a filesystem defers metadata I/O and caches the size."""
        fs = Mock(spec=AbstractFileSystem)
        fs.info.return_value = {"size": 4096}
        storage = FsspecStorage(fs, "memory://file.bin")
        assert storage.to_fsspec() is fs
        fs.info.assert_not_called()
        assert storage.size == 4096
        assert storage.size == 4096
        fs.info.assert_called_once_with(storage.url)

    @pytest.mark.parametrize(
        ("buffers", "message"),
        [
            ([], "Mismatched range count"),
            ([b"01"], "Short read"),
            ([b"01234"], "Overlong read"),
        ],
    )
    def test_invalid_responses(self, buffers: list[bytes], message: str) -> None:
        """Both read paths reject incorrect buffer counts and lengths."""
        fs = Mock(spec=AbstractFileSystem)
        fs.cat_ranges.return_value = buffers
        storage = FsspecStorage(fs, "memory://file.bin")
        with pytest.raises(OSError, match=message):
            storage.read_range_buffers([0], [4])
        with pytest.raises(OSError, match=message):
            storage.read_ranges([0], [4])

    def test_legacy_indexer(self, local_segy_path: Path) -> None:
        """TraceIndexer still accepts a raw fsspec filesystem."""
        file = SegyFile(local_segy_path)
        indexer = TraceIndexer(
            file.fs,
            file.url,
            file.spec.trace,
            file.num_traces,
            transform_pipeline=file.accessors.trace_decode_pipeline,
        )
        assert indexer.fs is file.fs
        assert_array_equal(indexer[0], file.trace[0])

    def test_indexer_rejects_different_url(self, local_segy_path: Path) -> None:
        """An indexer cannot read a different file from its storage backend."""
        file = SegyFile(local_segy_path)
        with pytest.raises(ValueError, match="Indexer URL"):
            TraceIndexer(file._storage, "other.sgy", file.spec.trace, file.num_traces)


@pytest.mark.usefixtures("requires_obstore")
class TestObstoreStorage(StorageContract):
    """Opt-in native buffers, filesystem adapters and process safety."""

    backend = "obstore"

    def test_native_options_and_failure(
        self, requires_obstore: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Forward native options unchanged and never retry with another driver."""
        native = Mock()
        fallback = Mock()
        monkeypatch.setattr("segy._storage.obstore.from_url", native)
        monkeypatch.setattr(FsspecStorage, "from_url", fallback)
        head = Mock(side_effect=PermissionError("denied"))
        monkeypatch.setattr(requires_obstore, "head", head)
        options = {"skip_signature": True, "retry_config": {"max_retries": 2}}
        with pytest.raises(PermissionError, match="denied"):
            open_storage("s3://bucket/data/file.sgy", options, backend="obstore")
        native.assert_called_once_with("s3://bucket/data", **options)
        head.assert_called_once_with(native.return_value, "file.sgy")
        fallback.assert_not_called()

    def test_remote_url_splitting(
        self,
        requires_obstore: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Preserve container/bucket prefixes in from_url and reject trailing slashes."""
        native = Mock()
        head = Mock(return_value={"size": 16})
        monkeypatch.setattr("segy._storage.obstore.from_url", native)
        monkeypatch.setattr(requires_obstore, "head", head)

        url = "https://acct.blob.core.windows.net/container/dir/file.sgy"
        open_storage(url, {"skip_signature": True}, backend="obstore")
        native.assert_called_once_with(
            "https://acct.blob.core.windows.net/container/dir",
            skip_signature=True,
        )
        head.assert_called_once_with(native.return_value, "file.sgy")

        with pytest.raises(ValueError, match="empty or dot segments"):
            open_storage("s3://bucket/dir/", backend="obstore")

    @pytest.mark.parametrize(
        ("url", "expected_parent", "expected_key"),
        [
            (
                "s3://bucket/dir%20a/file%201.sgy",
                "s3://bucket/dir%20a",
                "file 1.sgy",
            ),
            (
                "s3://bucket/dir%23a/survey%231.sgy",
                "s3://bucket/dir%23a",
                "survey#1.sgy",
            ),
        ],
    )
    def test_remote_url_percent_decoding(
        self,
        requires_obstore: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        url: str,
        expected_parent: str,
        expected_key: str,
    ) -> None:
        """Decode percent-encoded object keys consistently with obstore.from_url."""
        native = Mock()
        head = Mock(return_value={"size": 16})
        monkeypatch.setattr("segy._storage.obstore.from_url", native)
        monkeypatch.setattr(requires_obstore, "head", head)

        open_storage(url, {"skip_signature": True}, backend="obstore")
        native.assert_called_once_with(expected_parent, skip_signature=True)
        head.assert_called_once_with(native.return_value, expected_key)

    @pytest.mark.parametrize(
        ("bad_url", "message"),
        [
            ("s3://bucket/dir%2Fa/file.sgy", "Encoded path separator"),
            ("s3://bucket/dir/file%2f1.sgy", "Encoded path separator"),
            ("http://127.0.0.1:8080/dir%2Fa/file%2F1.sgy", "Encoded path separator"),
            ("s3://bucket/dir/bad%FF.sgy", "Invalid percent-encoded UTF-8"),
            ("file:///tmp/bad%FF.sgy", "Invalid percent-encoded UTF-8"),
            ("file:///tmp/dir%2Fa.sgy", "Encoded path separator"),
            ("file:///tmp/file.sgy?query=1", "query or fragment"),
            (
                "https://mybucket.s3.us-east-1.amazonaws.com/dir/./file.sgy",
                "dot segments",
            ),
            (
                "https://mybucket.s3.us-east-1.amazonaws.com/dir/../file.sgy",
                "dot segments",
            ),
            (
                "https://mybucket.s3.us-east-1.amazonaws.com/dir/%2e/file.sgy",
                "dot segments",
            ),
            (
                "https://mybucket.s3.us-east-1.amazonaws.com/dir//file.sgy",
                "empty or dot",
            ),
        ],
    )
    def test_rejects_malformed_urls(self, bad_url: str, message: str) -> None:
        """Reject encoded slashes, bad UTF-8 escapes, empty segments, and dot segments."""
        with pytest.raises(ValueError, match=message):
            open_storage(bad_url, backend="obstore")

    def test_fsspec_adapter_url_validation(
        self, requires_obstore: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fsspec adapters apply strict protocol, query, UTF-8, and slash validation."""
        monkeypatch.setattr(requires_obstore, "head", Mock(return_value={"size": 16}))
        azure = open_storage(
            "https://acct.blob.core.windows.net/container/dir/file.sgy",
            {"skip_signature": True},
            backend="obstore",
        )
        fs = azure.to_fsspec()
        with pytest.raises(ValueError, match="Encoded path separator"):
            fs._split_path(
                "https://acct.blob.core.windows.net/cont%2Fainer/dir/file.sgy"
            )
        with pytest.raises(ValueError, match="Encoded path separator"):
            fs._split_path(
                "https://acct.blob.core.windows.net/container/dir%2Fa/file.sgy"
            )
        with pytest.raises(ValueError, match="Invalid percent-encoded UTF-8"):
            fs._split_path("https://acct.blob.core.windows.net/container/bad%FF.sgy")
        with pytest.raises(ValueError, match="Expected protocol"):
            fs._split_path("s3://bucket/dir/file.sgy")
        with pytest.raises(ValueError, match="query or fragment"):
            fs._split_path("https://acct.blob.core.windows.net/container/file.sgy?a=1")

    @pytest.mark.parametrize(
        (
            "url",
            "options",
            "expected_bucket",
            "expected_key",
            "config_key",
            "config_val",
        ),
        [
            (
                "https://acct.blob.core.windows.net/container/dir/file.sgy",
                {"skip_signature": True},
                "acct.blob.core.windows.net/container",
                "dir/file.sgy",
                "container_name",
                "container",
            ),
            (
                "https://acct.dfs.core.windows.net/container/file.sgy",
                {"skip_signature": True},
                "acct.dfs.core.windows.net/container",
                "file.sgy",
                "container_name",
                "container",
            ),
            (
                "https://s3.us-east-1.amazonaws.com/mybucket/dir/file.sgy",
                {"skip_signature": True},
                "s3.us-east-1.amazonaws.com/mybucket",
                "dir/file.sgy",
                "bucket",
                "mybucket",
            ),
            (
                "https://s3.us-east-1.amazonaws.com/mybucket/dir/file.sgy",
                {"skip_signature": True, "virtual_hosted_style_request": True},
                "s3.us-east-1.amazonaws.com/mybucket",
                "dir/file.sgy",
                "bucket",
                "mybucket",
            ),
            (
                "https://mybucket.s3.us-east-1.amazonaws.com/dir/file.sgy",
                {"skip_signature": True},
                "mybucket.s3.us-east-1.amazonaws.com",
                "dir/file.sgy",
                "bucket",
                "mybucket",
            ),
            (
                "https://mybucket.s3.us-east-1.amazonaws.com/mybucket/dir/file.sgy",
                {"skip_signature": True},
                "mybucket.s3.us-east-1.amazonaws.com",
                "mybucket/dir/file.sgy",
                "bucket",
                "mybucket",
            ),
        ],
    )
    def test_https_cloud_to_fsspec(  # noqa: PLR0913
        self,
        requires_obstore: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        url: str,
        options: dict[str, Any],
        expected_bucket: str,
        expected_key: str,
        config_key: str,
        config_val: str,
    ) -> None:
        """Build fsspec adapters whose constructed store matches the resolved bucket."""
        monkeypatch.setattr(requires_obstore, "head", Mock(return_value={"size": 64}))

        storage = open_storage(url, options, backend="obstore")
        fs = storage.to_fsspec()
        assert fs._split_path(storage.url) == (expected_bucket, expected_key)
        store = fs._construct_store(expected_bucket)
        assert store.config[config_key] == config_val

        schemeless = url.removeprefix("https://")
        assert fs._split_path(schemeless) == (expected_bucket, expected_key)

    def test_azure_https_fsspec_read_bytes(
        self,
        requires_obstore: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Reading via file.fs on an Azure HTTPS URL preserves the container name."""
        monkeypatch.setattr(requires_obstore, "head", Mock(return_value={"size": 64}))

        url = "https://acct.blob.core.windows.net/container/dir%20a/file%201.sgy"
        storage = open_storage(url, {"skip_signature": True}, backend="obstore")
        fs = storage.to_fsspec()
        assert fs._split_path("https://acct.blob.core.windows.net") == (
            "acct.blob.core.windows.net",
            "",
        )

        async def fake_get_range_async(path: str, *, start: int, end: int) -> object:
            assert path == "dir a/file 1.sgy"
            return requires_obstore.Bytes(DATA[start:end])

        fake_store = Mock()
        fake_store.get_range_async = fake_get_range_async
        monkeypatch.setattr(
            fs,
            "_construct_store",
            Mock(
                side_effect=lambda bucket: (
                    fake_store
                    if bucket == "acct.blob.core.windows.net/container"
                    else None
                )
            ),
        )
        assert fs.read_bytes(storage.url, 4, 12) == DATA[4:12]

    def test_local_uris_and_literal_percent_paths(
        self, local_segy_path: Path, tmp_path: Path
    ) -> None:
        """Decode file:// and local:// URIs while leaving ordinary paths untouched."""
        raw = local_segy_path.read_bytes()

        special_dir = tmp_path / "dir a"
        special_dir.mkdir()
        special_file = special_dir / "survey #1%20.segy"
        special_file.write_bytes(raw)

        uri = special_file.as_uri()
        localhost_uri = uri.replace("file:///", "file://localhost/", 1)
        local_uri = uri.replace("file://", "local://", 1)
        local_localhost_uri = uri.replace("file:///", "local://localhost/", 1)
        encoded_ascii_uri = localhost_uri.replace("survey", "%73urvey", 1)

        for url in (
            uri,
            localhost_uri,
            local_uri,
            local_localhost_uri,
            encoded_ascii_uri,
        ):
            file = SegyFile(url, settings=SegyFileSettings(storage_backend="obstore"))
            assert file.file_size == len(raw)
            assert file.header[2]["trace_seq_num_line"] == 3
            assert file.fs.read_bytes(file.url, 0, 4) == raw[:4]

        literal_dir = tmp_path / "100%20real"
        literal_dir.mkdir()
        literal_file = literal_dir / "sample.segy"
        literal_file.write_bytes(raw)
        plain = SegyFile(
            str(literal_file), settings=SegyFileSettings(storage_backend="obstore")
        )
        assert plain.file_size == len(raw)
        assert plain.fs.read_bytes(plain.url, 0, 4) == raw[:4]

    @pytest.mark.parametrize("scheme", ["file", "local"])
    def test_relative_local_uri_survives_chdir(
        self,
        local_segy_path: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        scheme: str,
    ) -> None:
        """Relative file://./ and local://./ URIs resolve to absolute paths."""
        raw = local_segy_path.read_bytes()
        other_dir = tmp_path / "other"
        other_dir.mkdir()
        (other_dir / local_segy_path.name).write_bytes(b"\x00" * len(raw))

        monkeypatch.chdir(local_segy_path.parent)
        file = SegyFile(
            f"{scheme}://./{local_segy_path.name}",
            settings=SegyFileSettings(storage_backend="obstore"),
        )
        assert Path(file.url).is_absolute()

        monkeypatch.chdir(other_dir)
        assert file.read_range_buffers([0], [4]) == [raw[:4]]
        assert file.fs.read_bytes(file.url, 0, 4) == raw[:4]

    @pytest.mark.skipif(
        sys.platform == "win32", reason="POSIX root colon paths are invalid on Windows"
    )
    def test_posix_root_colon_uri_preserved(self) -> None:
        """POSIX file:///x:ray/... URIs keep their leading slash."""
        obstore_mod = import_module("segy._storage.obstore")
        url = "file:///x:ray/a.sgy"
        assert obstore_mod._resolve_local_url(url, urlsplit(url)) == "/x:ray/a.sgy"

    @pytest.mark.parametrize(
        ("exc_name", "expected_type"),
        [
            ("NotFoundError", FileNotFoundError),
            ("PermissionDeniedError", PermissionError),
            ("GenericError", OSError),
        ],
    )
    def test_obstore_exception_mapping(
        self,
        requires_obstore: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        exc_name: str,
        expected_type: type[OSError],
    ) -> None:
        """Map obstore errors to specific Python OSError subclasses."""
        exc_cls = getattr(requires_obstore.exceptions, exc_name)
        monkeypatch.setattr("segy._storage.obstore.from_url", Mock())
        monkeypatch.setattr(
            requires_obstore, "head", Mock(side_effect=exc_cls("storage failure"))
        )
        with pytest.raises(expected_type, match="storage failure") as exc_info:
            open_storage("s3://bucket/data/file.sgy", backend="obstore")
        assert type(exc_info.value) is expected_type

    @pytest.mark.skipif(
        sys.platform == "win32", reason="colons are invalid in Windows paths"
    )
    def test_local_path_with_colon(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Relative local paths containing colons stay on the local backend."""
        colon_dir = tmp_path / "run:1"
        colon_dir.mkdir()
        (colon_dir / "a.bin").write_bytes(DATA)
        monkeypatch.chdir(tmp_path)
        local = open_storage("run:1/a.bin", backend="obstore")
        assert local.read_range(0, 8) == DATA[:8]

    def test_native_buffers(
        self, local_segy_path: Path, requires_obstore: ModuleType
    ) -> None:
        """SegyFile returns native obstore buffers without copying to Python bytes."""
        obstore = requires_obstore
        file = SegyFile(
            local_segy_path, settings=SegyFileSettings(storage_backend="obstore")
        )
        first, empty, last = file.read_range_buffers([8, 4, 0], [16, 4, 8])
        assert isinstance(first, obstore.Bytes)
        assert empty == b""
        assert isinstance(last, obstore.Bytes)

    def test_indexing_parity(self, local_segy_path: Path) -> None:
        """Match fsspec for slices, scalars, sorted, unsorted and repeated indices."""
        native = SegyFile(
            local_segy_path, settings=SegyFileSettings(storage_backend="obstore")
        )
        default = SegyFile(local_segy_path)
        assert native.url == default.url
        assert native.file_size == default.file_size
        assert native.text_header == default.text_header
        assert_array_equal(native.binary_header, default.binary_header)
        queries: list[slice | int | list[int]] = [
            slice(None),
            3,
            [0, 2, 5],
            [4, 1, 0, 5],
            [4, 1, 4, 0],
            [2, 2],
        ]
        for query in queries:
            assert_array_equal(native.header[query], default.header[query])
            assert_array_equal(native.sample[query], default.sample[query])
            assert_array_equal(native.trace[query], default.trace[query])

    def test_local_symlink(self, local_segy_path: Path) -> None:
        """Preserve the link URL while reading its target in another directory."""
        link = local_segy_path.parent / "links" / "alias.segy"
        link.parent.mkdir()
        try:
            link.symlink_to(local_segy_path)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                pytest.skip("Windows symlink privilege unavailable")
            raise

        file = SegyFile(link, settings=SegyFileSettings(storage_backend="obstore"))
        assert file.url == file.header.url == open_storage(link, backend="fsspec").url
        assert file.header[2]["trace_seq_num_line"] == 3
        assert file.fs.read_bytes(file.url, 0, 4) == local_segy_path.read_bytes()[:4]

    @pytest.mark.parametrize(
        ("path", "expected_wire_path"),
        [
            ("/data/sample.segy", "/data/sample.segy"),
            ("/dir%20a/file%201.segy", "/dir%20a/file%201.segy"),
            ("/dir%23a/survey%231.segy", "/dir%23a/survey%231.segy"),
            ("/dir%2Ba/file.segy", "/dir+a/file.segy"),
            ("/dir/file;1.segy", "/dir/file;1.segy"),
        ],
    )
    def test_http(
        self,
        local_segy_path: Path,
        http_range_server: HttpRangeServerFactory,
        path: str,
        expected_wire_path: str,
    ) -> None:
        """Native HTTP reads and file.fs hit the exact same wire path for special URLs."""
        payload = local_segy_path.read_bytes()
        with http_range_server(payload, path, expected_path=expected_wire_path) as (
            url,
            _,
        ):
            settings = SegyFileSettings(
                storage_backend="obstore",
                storage_options={"client_options": {"allow_http": True}},
            )
            file = SegyFile(url, settings=settings)
            assert file.num_traces == 6
            assert file.header[2]["trace_seq_num_line"] == 3
            assert_array_equal(file.sample[3], [3.0] * 16)
            assert file.fs.read_bytes(file.url, 0, 4) == payload[:4]

    def test_fork_guard(
        self, local_segy_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reject new stores and cached adapters in a forked child."""
        file = SegyFile(
            local_segy_path, settings=SegyFileSettings(storage_backend="obstore")
        )
        indexer = file.trace
        assert file.fs is indexer.fs
        monkeypatch.setattr(base, "_FORKED_CHILD", True)
        with pytest.raises(ForkedObstoreError):
            open_storage(local_segy_path, backend="obstore")
        with pytest.raises(ForkedObstoreError):
            _ = file.fs
        with pytest.raises(ForkedObstoreError):
            _ = indexer.fs

    @pytest.mark.skipif(
        "fork" not in multiprocessing.get_all_start_methods(), reason="requires fork"
    )
    @pytest.mark.filterwarnings(
        "ignore:This process .* is multi-threaded, use of fork.*:DeprecationWarning:"
        "multiprocessing.popen_fork"
    )
    def test_inherited_storage(self, storage: StorageBackend) -> None:
        """Guard inherited native reads after fork without affecting the parent."""

        def read_in_child() -> None:
            assert base._FORKED_CHILD
            with pytest.raises(ForkedObstoreError):
                storage.read_range(0, 4)
            with pytest.raises(ForkedObstoreError):
                storage.read_range_buffers([0], [4])
            with pytest.raises(ForkedObstoreError):
                storage.read_ranges([0, 4], [4, 8], block_size=4)

        child = multiprocessing.get_context("fork").Process(target=read_in_child)
        child.start()
        try:
            child.join(timeout=10)
            assert child.exitcode == 0
        finally:
            if child.is_alive():
                child.kill()
                child.join(timeout=5)
        assert storage.read_range(0, 4) == DATA[:4]
