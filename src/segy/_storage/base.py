"""Base storage backend interface, shared errors, and range-validation helpers."""

from __future__ import annotations

import os
import sys
from abc import ABC
from abc import abstractmethod
from typing import TYPE_CHECKING
from typing import Literal

from fsspec.utils import merge_offset_ranges

if sys.version_info >= (3, 12):
    from collections.abc import Buffer
else:
    from typing_extensions import Buffer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fsspec import AbstractFileSystem

__all__ = [
    "DEFAULT_BLOCK_SIZE",
    "Buffer",
    "ForkedObstoreError",
    "StorageBackend",
    "StorageBackendName",
    "check_obstore_process",
]

DEFAULT_BLOCK_SIZE = 8_388_608

StorageBackendName = Literal["fsspec", "obstore"]
# Best-effort guardrail: forking after obstore is loaded is unsupported (callers
# must use ``spawn``). ``register_at_fork`` cannot prevent deadlocks inside
# ``os.fork()`` on a multi-threaded parent, C-level ``fork()``, or forks that
# happen before this module is imported.
_FORKED_CHILD = False


class ForkedObstoreError(RuntimeError):
    """Raised when a forked child attempts to reuse a parent's native obstore runtime."""


def _after_fork() -> None:
    global _FORKED_CHILD  # noqa: PLW0603
    _FORKED_CHILD = _FORKED_CHILD or "obstore" in sys.modules


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def check_obstore_process() -> None:
    """Best-effort guard against reusing a parent's native thread pool after ``fork``.

    Forking after ``obstore`` is imported is unsupported; always use ``spawn``
    for multiprocessing.
    """
    if _FORKED_CHILD:
        msg = "Cannot reuse obstore after fork; use spawn or storage_backend='fsspec'."
        raise ForkedObstoreError(msg)


def _nonempty_ranges(starts: list[int], ends: list[int]) -> tuple[list[int], list[int]]:
    """Validate the whole request and skip empty ranges before planning or I/O."""
    if len(starts) != len(ends):
        msg = f"Mismatched range bounds: {len(starts)} starts vs {len(ends)} ends."
        raise ValueError(msg)
    has_empty = False
    for start, end in zip(starts, ends, strict=True):
        if start < 0 or end < start:
            msg = f"Invalid byte range [{start}, {end})."
            raise ValueError(msg)
        if start == end:
            has_empty = True
    if not has_empty:
        return starts, ends

    filtered_starts, filtered_ends = [], []
    for start, end in zip(starts, ends, strict=True):
        if start != end:
            filtered_starts.append(start)
            filtered_ends.append(end)
    return filtered_starts, filtered_ends


def _validate_buffer(url: str, buffer: Buffer, expected: int) -> None:
    """Require an exact byte count without copying the returned buffer."""
    actual = memoryview(buffer).nbytes
    if actual != expected:
        kind = "Short read" if actual < expected else "Overlong read"
        msg = f"{kind} from {url}: expected {expected} bytes, got {actual}."
        raise OSError(msg)


class StorageBackend(ABC):
    """Minimal read-only byte-range storage interface."""

    url: str

    @property
    @abstractmethod
    def size(self) -> int:
        """Return total file size in bytes."""

    @abstractmethod
    def _fetch_range(self, offset: int, length: int) -> bytes:
        """Fetch a single nonempty range."""

    @abstractmethod
    def _fetch_range_buffers(
        self, starts: list[int], ends: list[int]
    ) -> Sequence[Buffer]:
        """Fetch nonempty ranges in request order."""

    @abstractmethod
    def to_fsspec(self) -> AbstractFileSystem:
        """Return an fsspec-compatible filesystem for this backend."""

    def read_range(self, offset: int, length: int) -> bytes:
        """Read a single contiguous byte range.

        Args:
            offset: Non-negative starting byte offset.
            length: Non-negative number of bytes to read.

        Returns:
            Raw bytes for the requested range (empty bytes if ``length == 0``).

        Raises:
            ValueError: If ``offset < 0`` or ``length < 0``.
            OSError: If the returned byte count differs from ``length``.
        """
        if offset < 0 or length < 0:
            msg = f"Invalid byte range: offset={offset}, length={length}."
            raise ValueError(msg)
        if length == 0:
            return b""
        data = self._fetch_range(offset, length)
        _validate_buffer(self.url, data, length)
        return data

    def _read_buffers(self, starts: list[int], ends: list[int]) -> Sequence[Buffer]:
        """Fetch validated ranges and verify the response before reordering or joining."""
        if not starts:
            return []
        buffers = self._fetch_range_buffers(starts, ends)
        if len(buffers) != len(starts):
            msg = (
                f"Mismatched range count from {self.url}: "
                f"expected {len(starts)} buffers, got {len(buffers)}."
            )
            raise OSError(msg)
        for start, end, buffer in zip(starts, ends, buffers, strict=True):
            _validate_buffer(self.url, buffer, end - start)
        return buffers

    def _read_disjoint_buffers(
        self, starts: list[int], ends: list[int]
    ) -> Sequence[Buffer]:
        """Fetch ranges without letting the backend coalesce touching neighbors."""
        return self._read_buffers(starts, ends)

    def read_range_buffers(
        self,
        starts: list[int],
        ends: list[int],
        *,
        coalesce_adjacent: bool = True,
    ) -> Sequence[Buffer]:
        """Return exact buffers in request order, preserving overlaps and duplicates.

        Empty ranges return ``b""`` without I/O. Set ``coalesce_adjacent=False``
        to prevent obstore from merging distinct touching or overlapping ranges
        so explicit splits run concurrently; fsspec delegates to ``cat_ranges``
        unchanged.
        """
        nonempty_starts, nonempty_ends = _nonempty_ranges(starts, ends)
        if coalesce_adjacent:
            buffers = self._read_buffers(nonempty_starts, nonempty_ends)
        else:
            buffers = self._read_disjoint_buffers(nonempty_starts, nonempty_ends)
        if len(buffers) == len(starts):
            return buffers
        pending = iter(buffers)
        return [
            b"" if start == end else next(pending)
            for start, end in zip(starts, ends, strict=True)
        ]

    def read_ranges(
        self,
        starts: list[int],
        ends: list[int],
        block_size: int = DEFAULT_BLOCK_SIZE,
    ) -> bytearray:
        """Sort ranges by offset, merge adjacent or overlapping ranges, and fetch.

        As in fsspec, ``block_size`` limits merging, not individual requests.
        Overlapping ranges that cannot be merged contribute their shared bytes
        twice. Use ``read_range_buffers`` to preserve input order and duplicates.

        Args:
            starts: Inclusive starting byte offsets.
            ends: Exclusive ending byte offsets.
            block_size: Maximum merged range size in bytes.

        Returns:
            Concatenated bytes of the merged blocks in ascending offset order.
        """
        starts, ends = _nonempty_ranges(starts, ends)
        if not starts:
            return bytearray()

        _, merged_starts, merged_ends = merge_offset_ranges(
            [""] * len(starts), starts, ends, max_block=block_size, sort=True
        )
        return bytearray().join(self._read_disjoint_buffers(merged_starts, merged_ends))
