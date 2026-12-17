"""Shared test helpers."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from http.server import HTTPServer
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator


@contextmanager
def http_range_server(
    payload: bytes,
    path: str = "/data/file.bin",
    expected_path: str | None = None,
) -> Iterator[tuple[str, list[str]]]:
    """Serve bytes over loopback HTTP while recording Range headers."""
    wire_path = path if expected_path is None else expected_path
    recorded_ranges: list[str] = []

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
