"""Shared fixtures for tests."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from http.server import HTTPServer
from typing import TYPE_CHECKING
from typing import Protocol

import pytest
from fsspec.implementations.memory import MemoryFileSystem

from segy.factory import get_default_text
from segy.schema import HeaderField
from segy.schema import HeaderSpec
from segy.schema import ScalarType
from segy.standards import get_segy_standard

if TYPE_CHECKING:
    from collections.abc import Iterator
    from contextlib import AbstractContextManager
    from types import ModuleType


class HttpRangeServerFactory(Protocol):
    """Callable factory returning a loopback HTTP range server context manager."""

    def __call__(
        self,
        payload: bytes,
        path: str = "/data/file.bin",
        expected_path: str | None = None,
    ) -> AbstractContextManager[tuple[str, list[str]]]:
        """Serve ``payload`` at ``path``, requiring requests to hit ``expected_path``."""


@pytest.fixture(scope="session")
def requires_obstore() -> ModuleType:
    """Skip only native backend tests when the optional dependency is missing."""
    module: ModuleType = pytest.importorskip("obstore", minversion="0.12.1")
    return module


@pytest.fixture
def http_range_server() -> HttpRangeServerFactory:
    """Return a context manager serving bytes over loopback HTTP with Range recording."""

    @contextmanager
    def _serve(
        payload: bytes,
        path: str = "/data/file.bin",
        expected_path: str | None = None,
    ) -> Iterator[tuple[str, list[str]]]:
        wire_path = path if expected_path is None else expected_path
        recorded_ranges: list[str] = []
        lock = threading.Lock()

        class RangeHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                return

            def do_HEAD(self) -> None:  # noqa: N802
                if self.path != wire_path:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                if self.path != wire_path:
                    self.send_error(404)
                    return
                bounds = self.headers.get("Range")
                if not bounds:
                    self.do_HEAD()
                    self.wfile.write(payload)
                    return
                with lock:
                    recorded_ranges.append(bounds)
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
                yield f"http://127.0.0.1:{server.server_port}{path}", recorded_ranges
            finally:
                server.shutdown()
                thread.join()

    return _serve


@pytest.fixture(scope="session")
def mock_filesystem() -> MemoryFileSystem:
    """Return a mocked filesystem implementation in memory."""
    return MemoryFileSystem()


@pytest.fixture(scope="session")
def default_text() -> str:
    """Get the default text header to be used in comparisons downstream."""
    spec = get_segy_standard(1.0)
    spec.trace.data.samples = 101
    spec.trace.data.interval = 4000

    return get_default_text(spec)


@pytest.fixture
def basic_fields() -> list[HeaderField]:
    """Simple header fields to be used in HeaderSpec and HeaderField tests."""
    return [
        HeaderField(name="foo", format=ScalarType.INT32, byte=1),
        HeaderField(name="bar", format=ScalarType.INT16, byte=5),
        HeaderField(name="fizz", format=ScalarType.INT32, byte=17),
    ]


@pytest.fixture
def basic_header_spec(basic_fields: list[HeaderField]) -> HeaderSpec:
    """Mock HeaderSpec with basic fields used in HeaderSpec and HeaderField tests."""
    return HeaderSpec(fields=basic_fields)
