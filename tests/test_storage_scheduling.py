"""Native batch scheduling for exact and merged obstore reads."""

from __future__ import annotations

import threading
from importlib import import_module
from typing import TYPE_CHECKING
from unittest.mock import ANY
from unittest.mock import Mock
from unittest.mock import call

import pytest

from segy._storage import open_storage

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

    from conftest import HttpRangeServerFactory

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


def test_overlapping_merged_blocks_use_two_batches(
    native_reads: tuple[StorageBackend, Mock],
) -> None:
    """Keep overlapping unmerged blocks apart when block_size prevents merging."""
    backend, spy = native_reads
    result = backend.read_ranges([4, 0], [8, 6], block_size=6)

    assert spy.call_count == 2
    spy.assert_has_calls(
        [
            call(ANY, ANY, starts=[0], ends=[6], coalesce=0),
            call(ANY, ANY, starts=[4], ends=[8], coalesce=0),
        ],
        any_order=True,
    )
    assert result == DATA[:6] + DATA[4:8]


def test_disjoint_buffers_single_batch_fast_path(
    native_reads: tuple[StorageBackend, Mock],
) -> None:
    """Non-touching ranges with coalesce_adjacent=False stay in one native batch."""
    backend, spy = native_reads
    buffers = backend.read_range_buffers(
        [20, 0, 0], [24, 4, 4], coalesce_adjacent=False
    )

    spy.assert_called_once_with(
        ANY, ANY, starts=[20, 0, 0], ends=[24, 4, 4], coalesce=0
    )
    assert [bytes(buf) for buf in buffers] == [DATA[20:24], DATA[:4], DATA[:4]]


@pytest.mark.parametrize(
    ("starts", "ends", "coalesce_adjacent", "expected_headers"),
    [
        pytest.param(
            [0, 8, 16, 24],
            [8, 16, 24, 32],
            True,
            ["bytes=0-31"],
            id="default-coalesces-touching",
        ),
        pytest.param(
            [0, 8, 16, 24],
            [8, 16, 24, 32],
            False,
            ["bytes=0-7", "bytes=16-23", "bytes=24-31", "bytes=8-15"],
            id="sorted-touching-split",
        ),
        pytest.param(
            [16, 0, 24, 8],
            [24, 8, 32, 16],
            False,
            ["bytes=0-7", "bytes=16-23", "bytes=24-31", "bytes=8-15"],
            id="unsorted-touching-split",
        ),
        pytest.param(
            [8, 0, 4, 0, 8],
            [16, 8, 4, 8, 16],
            False,
            ["bytes=0-7", "bytes=8-15"],
            id="duplicates-and-empty",
        ),
        pytest.param(
            [0, 6, 4],
            [8, 14, 10],
            False,
            ["bytes=0-7", "bytes=4-9", "bytes=6-13"],
            id="overlapping-distinct",
        ),
    ],
)
def test_http_range_headers_default_vs_disjoint(  # noqa: PLR0913
    requires_obstore: ModuleType,  # noqa: ARG001
    http_range_server: HttpRangeServerFactory,
    starts: list[int],
    ends: list[int],
    coalesce_adjacent: bool,
    expected_headers: list[str],
) -> None:
    """Verify exact HTTP Range headers and output ordering for coalesced vs split reads."""
    with http_range_server(DATA, "/data/ranges.bin") as (url, recorded):
        backend = open_storage(
            url,
            {"client_options": {"allow_http": True}},
            backend="obstore",
        )
        buffers = backend.read_range_buffers(
            starts, ends, coalesce_adjacent=coalesce_adjacent
        )
        assert sorted(recorded) == expected_headers
        assert [bytes(buf) for buf in buffers] == [
            DATA[s:e] for s, e in zip(starts, ends, strict=True)
        ]


@pytest.mark.parametrize(
    ("failure_mode", "starts", "ends", "exc_type", "message"),
    [
        pytest.param(
            "primary",
            [0, 4],
            [4, 8],
            OSError,
            "primary batch failed",
            id="primary-batch-error",
        ),
        pytest.param(
            "second_submit",
            [0, 4, 6],
            [8, 10, 14],
            RuntimeError,
            "submit failed",
            id="partial-submit-error",
        ),
    ],
)
def test_disjoint_read_drains_running_worker_on_error(  # noqa: PLR0913
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requires_obstore: ModuleType,
    failure_mode: str,
    starts: list[int],
    ends: list[int],
    exc_type: type[Exception],
    message: str,
) -> None:
    """Deterministically drain in-flight workers before propagating batch/submit errors."""
    obstore = requires_obstore
    obstore_mod = import_module("segy._storage.obstore")
    path = tmp_path / f"drain_{failure_mode}.bin"
    path.write_bytes(DATA)
    backend = open_storage(path, backend="obstore")

    worker_started = threading.Event()
    release_worker = threading.Event()
    worker_finished = threading.Event()
    real_get_ranges = obstore.get_ranges
    real_wait = obstore_mod.wait

    def staged_get_ranges(
        store: object,
        key: str,
        *,
        starts: list[int],
        ends: list[int],
        coalesce: int,
    ) -> object:
        if failure_mode == "primary" and starts == [0]:
            assert worker_started.wait(timeout=5)
            raise exc_type(message)
        worker_started.set()
        assert release_worker.wait(timeout=5)
        result = real_get_ranges(
            store, key, starts=starts, ends=ends, coalesce=coalesce
        )
        worker_finished.set()
        return result

    def release_then_wait(fs: object) -> object:
        release_worker.set()
        return real_wait(fs)

    monkeypatch.setattr(obstore, "get_ranges", staged_get_ranges)
    monkeypatch.setattr(obstore_mod, "wait", release_then_wait)

    if failure_mode == "second_submit":
        real_submit = obstore_mod._MERGED_READ_EXECUTOR.submit
        submit_calls = 0

        def failing_second_submit(*args: object, **kwargs: object) -> object:
            nonlocal submit_calls
            submit_calls += 1
            if submit_calls == 2:
                assert worker_started.wait(timeout=5)
                raise exc_type(message)
            return real_submit(*args, **kwargs)

        monkeypatch.setattr(
            obstore_mod._MERGED_READ_EXECUTOR, "submit", failing_second_submit
        )

    with pytest.raises(exc_type, match=message):
        backend.read_range_buffers(starts, ends, coalesce_adjacent=False)

    assert worker_finished.is_set()
