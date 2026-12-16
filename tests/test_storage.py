"""Range and SEG-Y integration tests for fsspec and opt-in obstore."""

from __future__ import annotations

import multiprocessing
import sys
import threading
from http.server import BaseHTTPRequestHandler
from http.server import HTTPServer
from typing import TYPE_CHECKING
from unittest.mock import Mock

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
    from collections.abc import Iterator
    from pathlib import Path
    from types import ModuleType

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


@pytest.fixture
def http_segy_url(local_segy_path: Path) -> Iterator[str]:
    """Serve the sample file on loopback with byte-range support."""
    payload = local_segy_path.read_bytes()

    class RangeHandler(BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:  # noqa: N802
            if self.path != "/data/sample.segy":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if self.path != "/data/sample.segy":
                self.send_error(404)
                return
            if not (bounds := self.headers.get("Range")):
                self.do_HEAD()
                self.wfile.write(payload)
                return
            start, end = map(int, bounds.removeprefix("bytes=").split("-"))
            chunk = payload[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)

    with HTTPServer(("127.0.0.1", 0), RangeHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/data/sample.segy"
        finally:
            server.shutdown()
            thread.join()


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
        assert storage.read_ranges([], []) == bytearray()
        assert storage.read_ranges([8, 0, 8], [8, 0, 8]) == bytearray()
        fetch.assert_not_called()

    def test_exact_and_merged_ranges(self, storage: StorageBackend) -> None:
        """Only merged reads sort, deduplicate and combine overlapping ranges."""
        starts = [32, 8, 4, 0, 8, 6, 16]
        ends = [40, 16, 4, 10, 16, 12, 20]
        buffers = storage.read_range_buffers(starts, ends)
        assert [bytes(buf) for buf in buffers] == [
            DATA[s:e] for s, e in zip(starts, ends, strict=True)
        ]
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

        with pytest.raises(ValueError, match="object URL"):
            open_storage("s3://bucket/dir/", backend="obstore")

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

    def test_http(self, http_segy_url: str, local_segy_path: Path) -> None:
        """Read via the native HTTP store and its fsspec adapter."""
        settings = SegyFileSettings(
            storage_backend="obstore",
            storage_options={"client_options": {"allow_http": True}},
        )
        file = SegyFile(http_segy_url, settings=settings)
        assert file.num_traces == 6
        assert file.header[2]["trace_seq_num_line"] == 3
        assert_array_equal(file.sample[3], [3.0] * 16)
        assert file.fs.read_bytes(file.url, 0, 4) == local_segy_path.read_bytes()[:4]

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
