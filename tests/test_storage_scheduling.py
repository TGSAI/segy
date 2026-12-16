"""Native batch scheduling for exact and merged obstore reads."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import ANY
from unittest.mock import Mock
from unittest.mock import call

import pytest

from segy._storage import open_storage

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

    from segy._storage import StorageBackend

DATA = bytes(range(32))


@pytest.fixture
def native_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requires_obstore: ModuleType
) -> tuple[StorageBackend, Mock]:
    """Record native batches while reading real bytes from a local store."""
    obstore = requires_obstore
    path = tmp_path / "ranges.bin"
    path.write_bytes(DATA)
    backend = open_storage(path, backend="obstore")
    spy = Mock(wraps=obstore.get_ranges)
    monkeypatch.setattr(obstore, "get_ranges", spy)
    return backend, spy


def test_exact_adjacent_ranges_use_one_batch(
    native_reads: tuple[StorageBackend, Mock],
) -> None:
    """Unsorted neighbors stay together, and empty ranges never reach obstore."""
    backend, spy = native_reads
    buffers = backend.read_range_buffers([8, 0, 4, 4], [12, 4, 4, 8])

    spy.assert_called_once_with(ANY, ANY, starts=[8, 0, 4], ends=[12, 4, 8], coalesce=0)
    assert [bytes(buf) for buf in buffers] == [DATA[8:12], DATA[:4], b"", DATA[4:8]]


def test_sparse_merged_ranges_use_one_batch(
    native_reads: tuple[StorageBackend, Mock],
) -> None:
    """Sparse blocks use a single sorted native request."""
    backend, spy = native_reads
    result = backend.read_ranges([24, 0, 12], [28, 4, 16])

    spy.assert_called_once_with(
        ANY, ANY, starts=[0, 12, 24], ends=[4, 16, 28], coalesce=0
    )
    assert result == DATA[:4] + DATA[12:16] + DATA[24:28]


def test_merged_block_splits_use_two_disjoint_batches(
    native_reads: tuple[StorageBackend, Mock],
) -> None:
    """Keep touching blocks apart and include sparse blocks in the same two batches."""
    backend, spy = native_reads
    result = backend.read_ranges([24, 8, 0, 4, 2], [28, 12, 2, 8, 4], block_size=4)

    assert spy.call_count == 2
    spy.assert_has_calls(
        [
            call(ANY, ANY, starts=[0, 8], ends=[4, 12], coalesce=0),
            call(ANY, ANY, starts=[4, 24], ends=[8, 28], coalesce=0),
        ],
        any_order=True,
    )
    assert result == DATA[:12] + DATA[24:28]
