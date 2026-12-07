"""Tests for the internal storage backend and transparent obstore support."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler
from http.server import HTTPServer
from typing import TYPE_CHECKING
from typing import Any

import obstore
import obstore.store as obstore_store
import pytest
from fsspec import AbstractFileSystem
from numpy.testing import assert_array_almost_equal
from numpy.testing import assert_array_equal

from segy import SegyFactory
from segy import SegyFile
from segy import _storage
from segy._storage import FsspecStorage
from segy._storage import ObstoreStorage
from segy._storage import _extract_local_path
from segy._storage import _translate_storage_options
from segy._storage import _try_open_obstore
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

    from fsspec.implementations.memory import MemoryFileSystem


def _build_sample_segy_bytes() -> bytes:
    """Create a small valid SEG-Y file in memory as raw bytes."""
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

    return (
        factory.create_textual_header()
        + factory.create_binary_header()
        + factory.create_traces(headers, samples)
    )


@pytest.fixture
def local_segy_path(tmp_path: Path) -> Path:
    """Write a valid SEG-Y file to a temporary local path."""
    path = tmp_path / "sample.segy"
    path.write_bytes(_build_sample_segy_bytes())
    return path


@pytest.fixture
def http_segy_url() -> Iterator[str]:
    """Serve a valid SEG-Y file over local HTTP with range-request support."""
    payload = _build_sample_segy_bytes()

    class _RangeHandler(BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:  # noqa: N802
            if self.path != "/data/sample.segy":
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if self.path != "/data/sample.segy":
                self.send_response(404)
                self.end_headers()
                return
            range_hdr = self.headers.get("Range")
            if range_hdr and range_hdr.startswith("bytes="):
                start_s, end_s = range_hdr[6:].split("-", maxsplit=1)
                start = int(start_s)
                end = int(end_s)
                chunk = payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, ARG002, ANN401
            """Suppress HTTP server log output during tests."""

    server = HTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/data/sample.segy"
    finally:
        server.shutdown()
        server.server_close()


class TestObstoreStorage:
    """Direct tests for ObstoreStorage byte-range operations."""

    def test_memory_store_reads(self) -> None:
        """Test head, single range, empty range, sparse ranges, and adjacent blocks."""
        data = bytes(range(256)) * 2
        store = obstore_store.MemoryStore()
        obstore.put(store, "file.bin", data)

        backend = ObstoreStorage(
            store,
            key="file.bin",
            url="memory:///file.bin",
            protocol="memory",
        )

        assert backend.size == len(data)
        assert backend.read_range(10, 0) == b""
        assert backend.read_range(10, 20) == data[10:30]
        assert backend.read_ranges([], []) == bytearray()

        # Single merged contiguous range
        assert backend.read_ranges([0, 4], [4, 8]) == bytearray(data[0:8])

        # Non-adjacent ranges via obstore.get_ranges
        starts = [0, 50, 200]
        ends = [10, 65, 220]
        expected = bytearray(data[0:10] + data[50:65] + data[200:220])
        assert backend.read_ranges(starts, ends) == expected

        # Adjacent blocks split by small block_size -> parallel fanout path
        assert backend.read_ranges(
            [0, 16, 32, 48],
            [16, 32, 48, 64],
            block_size=16,
        ) == bytearray(data[0:64])

        # Direct zero-copy multi-range buffers (empty, single, non-adjacent, adjacent)
        assert backend.read_range_buffers([], []) == []
        assert [bytes(b) for b in backend.read_range_buffers([10], [20])] == [
            data[10:20]
        ]
        assert [
            bytes(b) for b in backend.read_range_buffers([0, 50, 200], [10, 65, 220])
        ] == [data[0:10], data[50:65], data[200:220]]
        assert [
            bytes(b)
            for b in backend.read_range_buffers([0, 16, 32, 48], [16, 32, 48, 64])
        ] == [data[0:16], data[16:32], data[32:48], data[48:64]]

    def test_local_store_to_fsspec(self, local_segy_path: Path) -> None:
        """Test lazy fsspec adapter returned by ObstoreStorage.to_fsspec."""
        backend = open_storage(str(local_segy_path))
        assert isinstance(backend, ObstoreStorage)

        fs = backend.to_fsspec()
        assert isinstance(fs, AbstractFileSystem)
        assert fs.read_bytes(backend.url, 0, 16) == local_segy_path.read_bytes()[:16]


class TestFsspecStorage:
    """Direct tests for FsspecStorage byte-range operations."""

    def test_memory_fs_reads(self, mock_filesystem: MemoryFileSystem) -> None:
        """Test FsspecStorage size, read_range, empty ranges, and to_fsspec."""
        uri = "memory://test_fsspec_storage.bin"
        payload = b"0123456789abcdefghij"
        with mock_filesystem.open(uri, mode="wb") as fp:
            fp.write(payload)

        backend = FsspecStorage.from_url(uri)
        assert backend.size == len(payload)
        assert backend.read_range(0, 0) == b""
        assert backend.read_range(5, 5) == payload[5:10]
        assert backend.read_ranges([], []) == bytearray()
        assert backend.read_ranges([0, 10], [4, 14]) == bytearray(
            payload[0:4] + payload[10:14]
        )
        assert isinstance(backend.to_fsspec(), AbstractFileSystem)


class TestStorageDispatchAndSafety:
    """Test transparent obstore dispatch, option translation, and safe fallbacks."""

    def test_local_file_transparent_obstore_and_fallback(
        self,
        local_segy_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test SegyFile reads identically under obstore and fsspec backends."""
        segy_ob = SegyFile(str(local_segy_path))
        assert isinstance(segy_ob._storage, ObstoreStorage)  # noqa: SLF001

        monkeypatch.setattr(_storage, "HAS_OBSTORE", False)
        segy_fs = SegyFile(str(local_segy_path))
        assert isinstance(segy_fs._storage, FsspecStorage)  # noqa: SLF001

        assert segy_ob.file_size == segy_fs.file_size
        assert segy_ob.text_header == segy_fs.text_header
        assert_array_equal(segy_ob.binary_header, segy_fs.binary_header)
        assert_array_equal(segy_ob.header[:], segy_fs.header[:])
        assert_array_almost_equal(segy_ob.sample[:], segy_fs.sample[:])
        assert_array_equal(segy_ob.trace[[4, 1, 4, 0]], segy_fs.trace[[4, 1, 4, 0]])
        assert segy_ob.fs.read_bytes(segy_ob.url, 0, 80) == segy_fs.fs.read_bytes(
            segy_fs.url, 0, 80
        )

    def test_file_uri_uses_obstore(self, local_segy_path: Path) -> None:
        """Test file:// URI resolves cleanly to ObstoreStorage."""
        backend = open_storage(local_segy_path.as_uri())
        assert isinstance(backend, ObstoreStorage)
        assert backend.size == local_segy_path.stat().st_size

    def test_missing_local_file_raises_file_not_found(self, tmp_path: Path) -> None:
        """Test missing local file raises FileNotFoundError directly."""
        missing = tmp_path / "does_not_exist.segy"
        with pytest.raises(FileNotFoundError):
            open_storage(str(missing))

    def test_local_with_storage_options_falls_back_to_fsspec(
        self,
        local_segy_path: Path,
    ) -> None:
        """Test non-empty storage_options on local path falls back safely to fsspec."""
        settings = SegyFileSettings(storage_options={"auto_mkdir": False})
        segy_file = SegyFile(str(local_segy_path), settings=settings)
        assert isinstance(segy_file._storage, FsspecStorage)  # noqa: SLF001

    def test_http_transparent_obstore(self, http_segy_url: str) -> None:
        """Test HTTP SEG-Y file transparently uses ObstoreStorage."""
        segy_file = SegyFile(http_segy_url)
        assert isinstance(segy_file._storage, ObstoreStorage)  # noqa: SLF001
        assert segy_file.num_traces == 6
        assert segy_file.header[2]["trace_seq_num_line"] == 3
        assert_array_almost_equal(segy_file.sample[3], [3.0] * 16)

    def test_memory_and_chained_urls_skip_obstore(
        self,
        mock_filesystem: MemoryFileSystem,
        tmp_path: Path,
    ) -> None:
        """Test memory://, chained ::, directory, remote file://, and query URLs."""
        uri = "memory://skip_obstore.bin"
        with mock_filesystem.open(uri, mode="wb") as fp:
            fp.write(b"abcd")

        assert isinstance(open_storage(uri), FsspecStorage)
        assert _try_open_obstore("simplecache::s3://bucket/a.sgy", {}) is None
        assert _try_open_obstore("ftp://host/a.sgy", {}) is None
        assert _try_open_obstore("https://example.com/a.sgy?token=1", {}) is None
        assert _try_open_obstore("s3://bucket", {}) is None
        assert _try_open_obstore(str(tmp_path), {}) is None
        assert _extract_local_path("file://remote-host/share/a.sgy") is None

    def test_obstore_failure_falls_back_to_fsspec(
        self,
        local_segy_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test runtime obstore init errors transparently fall back to fsspec."""

        def _boom(*_args: object, **_kwargs: object) -> ObstoreStorage:
            msg = "simulated obstore error"
            raise RuntimeError(msg)

        monkeypatch.setattr(_storage, "_try_open_obstore", _boom)
        backend = open_storage(str(local_segy_path))
        assert isinstance(backend, FsspecStorage)

    def test_obstore_error_reraised_when_fsspec_plugin_missing(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test original obstore error surfaces if fsspec backend raises ImportError."""

        def _obstore_fail(*_args: object, **_kwargs: object) -> ObstoreStorage:
            msg = "obstore auth failed"
            raise PermissionError(msg)

        def _fsspec_missing(*_args: object, **_kwargs: object) -> FsspecStorage:
            msg = "s3fs is required"
            raise ImportError(msg)

        monkeypatch.setattr(_storage, "_try_open_obstore", _obstore_fail)
        monkeypatch.setattr(FsspecStorage, "from_url", classmethod(_fsspec_missing))

        with pytest.raises(PermissionError, match="obstore auth failed"):
            open_storage("s3://bucket/file.segy")

    def test_fsspec_import_error_propagates_when_obstore_skipped(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test fsspec ImportError propagates when obstore does not handle the URL."""

        def _fsspec_missing(*_args: object, **_kwargs: object) -> FsspecStorage:
            msg = "missing protocol driver"
            raise ImportError(msg)

        monkeypatch.setattr(FsspecStorage, "from_url", classmethod(_fsspec_missing))

        with pytest.raises(ImportError, match="missing protocol driver"):
            open_storage("ftp://host/file.segy")

    def test_legacy_indexer_accepts_fsspec_filesystem(
        self,
        mock_filesystem: MemoryFileSystem,
    ) -> None:
        """Test direct TraceIndexer instantiation with raw fsspec filesystem."""
        uri = "memory://legacy_indexer.segy"
        with mock_filesystem.open(uri, mode="wb") as fp:
            fp.write(_build_sample_segy_bytes())

        segy_file = SegyFile(uri)
        indexer = TraceIndexer(
            segy_file.fs,
            segy_file.url,
            segy_file.spec.trace,
            segy_file.num_traces,
            transform_pipeline=segy_file.accessors.trace_decode_pipeline,
        )
        assert_array_equal(indexer[0], segy_file.trace[0])


class TestOptionTranslation:
    """Test fsspec-to-obstore storage_options translation rules."""

    def test_s3_options_translation(self) -> None:
        """Test valid S3 fsspec options translate cleanly to obstore kwargs."""
        translated = _translate_storage_options(
            "s3",
            {
                "anon": True,
                "key": "AKIA",
                "secret": "SECRET",
                "token": "TOK",
                "requester_pays": True,
                "client_kwargs": {
                    "endpoint_url": "http://localhost:9000",
                    "region_name": "us-east-1",
                    "verify": False,
                },
            },
        )
        assert translated == {
            "skip_signature": True,
            "access_key_id": "AKIA",
            "secret_access_key": "SECRET",
            "session_token": "TOK",
            "request_payer": True,
            "endpoint": "http://localhost:9000",
            "region": "us-east-1",
            "client_options": {
                "allow_invalid_certificates": True,
                "allow_http": True,
            },
        }

    def test_s3_verify_true_and_endpoint_url(self) -> None:
        """Test S3 verify=True is accepted without disabling cert checks."""
        translated = _translate_storage_options(
            "s3a",
            {
                "endpoint_url": "https://s3.example.com",
                "client_kwargs": {"verify": True},
            },
        )
        assert translated == {"endpoint": "https://s3.example.com"}

    @pytest.mark.parametrize(
        "bad_options",
        [
            {"anon": "yes"},
            {"client_kwargs": "not-a-mapping"},
            {"client_kwargs": {"unsupported_key": 1}},
            {"client_kwargs": {"verify": "/path/to/ca.pem"}},
        ],
    )
    def test_s3_unsupported_options_raise_value_error(
        self,
        bad_options: dict[str, Any],
    ) -> None:
        """Test unsupported S3 options raise ValueError to trigger fsspec fallback."""
        with pytest.raises(ValueError, match="."):
            _translate_storage_options("s3", bad_options)

    def test_gcs_options_translation(self) -> None:
        """Test GCS anonymous token option translation."""
        assert _translate_storage_options("gcs", {"token": "anon"}) == {
            "skip_signature": True
        }
        assert _translate_storage_options("gs", {"bucket": "b"}) == {"bucket": "b"}

    def test_azure_options_translation(self) -> None:
        """Test Azure anon and sas_token translation."""
        translated = _translate_storage_options(
            "abfs",
            {"anon": True, "sas_token": "sv=2020", "account_name": "acct"},
        )
        assert translated == {
            "skip_signature": True,
            "sas_key": "sv=2020",
            "account_name": "acct",
        }

        with pytest.raises(ValueError, match="anon"):
            _translate_storage_options("az", {"anon": "true"})

    def test_http_options_translation(self) -> None:
        """Test HTTP allow_http handling and unsupported option rejection."""
        assert _translate_storage_options("http", {}) == {
            "client_options": {"allow_http": True}
        }
        assert _translate_storage_options("https", {}) == {}
        with pytest.raises(ValueError, match="Unsupported HTTP"):
            _translate_storage_options("https", {"headers": {"X-Test": "1"}})

    def test_fsspec_only_options_stripped_for_cloud_stores(self) -> None:
        """Test fsspec/s3fs-only options do not leak into obstore kwargs."""
        fsspec_only = {
            "loop": object(),
            "default_cache_type": "none",
            "default_block_size": 8_388_608,
            "config_kwargs": {"max_pool_connections": 64},
        }
        assert _translate_storage_options("s3", {"anon": True, **fsspec_only}) == {
            "skip_signature": True
        }
        assert _translate_storage_options("gs", fsspec_only) == {}
        assert _translate_storage_options("abfs", fsspec_only) == {}
