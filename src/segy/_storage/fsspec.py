"""fsspec-backed StorageBackend implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

from fsspec.core import url_to_fs

from segy._storage.base import StorageBackend

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fsspec import AbstractFileSystem

    from segy._storage.base import Buffer


class FsspecStorage(StorageBackend):
    """Storage backend backed by an fsspec ``AbstractFileSystem``.

    Defers ``fs.info(url)`` until :attr:`size` is first accessed so wrapping an
    existing filesystem/URL pair performs zero metadata I/O.
    """

    def __init__(self, fs: AbstractFileSystem, url: str) -> None:
        self.fs = fs
        self.url = url
        self._info: dict[str, Any] | None = None

    @classmethod
    def from_url(
        cls,
        url: str,
        storage_options: dict[str, Any] | None = None,
    ) -> FsspecStorage:
        """Open a file using fsspec's ``url_to_fs``."""
        fs, resolved_url = url_to_fs(url, **(storage_options or {}))
        return cls(fs, resolved_url)

    @property
    def size(self) -> int:
        """Return total file size in bytes, querying ``fs.info`` lazily."""
        if self._info is None:
            self._info = self.fs.info(self.url)
        return int(self._info["size"])

    def _fetch_range(self, offset: int, length: int) -> bytes:
        data: bytes = self.fs.read_block(fn=self.url, offset=offset, length=length)
        return data

    def _fetch_range_buffers(
        self,
        starts: list[int],
        ends: list[int],
    ) -> Sequence[Buffer]:
        result: list[bytes] = self.fs.cat_ranges(
            paths=[self.url] * len(starts),
            starts=starts,
            ends=ends,
            on_error="raise",
        )
        return result

    def to_fsspec(self) -> AbstractFileSystem:
        """Return the underlying fsspec filesystem."""
        return self.fs
