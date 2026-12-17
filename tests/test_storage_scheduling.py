"""Loopback HTTP Range-header and scheduling tests for obstore."""

from __future__ import annotations

import threading
from importlib import import_module
from typing import TYPE_CHECKING
from unittest.mock import ANY
from unittest.mock import Mock

import pytest
from testing_helpers import http_range_server

from segy._storage import open_storage

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from types import ModuleType

    from segy._storage import StorageBackend

DATA = bytes(range(32))


@pytest.fixture
def local_obstore(
    tmp_path: Path,
    requires_obstore: ModuleType,  # noqa: ARG001
) -> StorageBackend:
    """Open a local obstore backend containing DATA."""
    path = tmp_path / "ranges.bin"
    path.write_bytes(DATA)
    return open_storage(path, backend="obstore")


@pytest.fixture
def http_obstore(
    requires_obstore: ModuleType,  # noqa: ARG001
) -> Iterator[tuple[StorageBackend, list[str]]]:
    """Serve DATA over loopback HTTP through an obstore backend."""
    with http_range_server(DATA, "/data/ranges.bin") as (url, recorded):
        backend = open_storage(
            url,
            {"client_options": {"allow_http": True}},
            backend="obstore",
        )
        yield backend, recorded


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
def test_http_range_headers_default_vs_disjoint(
    http_obstore: tuple[StorageBackend, list[str]],
    starts: list[int],
    ends: list[int],
    coalesce_adjacent: bool,
    expected_headers: list[str],
) -> None:
    """Verify exact HTTP Range headers and output ordering for coalesced vs split reads."""
    backend, recorded = http_obstore
    buffers = backend.read_range_buffers(
        starts, ends, coalesce_adjacent=coalesce_adjacent
    )
    assert sorted(recorded) == expected_headers
    assert [bytes(buf) for buf in buffers] == [
        DATA[s:e] for s, e in zip(starts, ends, strict=True)
    ]


@pytest.mark.parametrize(
    ("starts", "ends", "block_size", "expected_ranges"),
    [
        pytest.param(
            [24, 8, 0, 4, 2],
            [28, 12, 2, 8, 4],
            4,
            [(0, 4), (4, 8), (8, 12), (24, 28)],
            id="touching-and-sparse-blocks",
        ),
        pytest.param(
            [4, 0],
            [8, 6],
            6,
            [(0, 6), (4, 8)],
            id="overlapping-unmerged-blocks",
        ),
    ],
)
def test_http_range_headers_read_ranges_block_size_splits(
    http_obstore: tuple[StorageBackend, list[str]],
    starts: list[int],
    ends: list[int],
    block_size: int,
    expected_ranges: list[tuple[int, int]],
) -> None:
    """Verify read_ranges preserves block_size splits as separate HTTP Range requests."""
    backend, recorded = http_obstore
    result = backend.read_ranges(starts, ends, block_size=block_size)
    assert sorted(recorded) == sorted(f"bytes={s}-{e - 1}" for s, e in expected_ranges)
    assert result == b"".join(DATA[s:e] for s, e in expected_ranges)


def test_sparse_reads_use_single_batch_fast_path(
    local_obstore: StorageBackend,
    monkeypatch: pytest.MonkeyPatch,
    requires_obstore: ModuleType,
) -> None:
    """Non-touching disjoint reads stay in one native batch without executor fan-out."""
    obstore = requires_obstore
    spy = Mock(wraps=obstore.get_ranges)
    monkeypatch.setattr(obstore, "get_ranges", spy)

    buffers = local_obstore.read_range_buffers(
        [20, 0, 0], [24, 4, 4], coalesce_adjacent=False
    )
    spy.assert_called_once_with(
        ANY, ANY, starts=[20, 0, 0], ends=[24, 4, 4], coalesce=0
    )
    assert [bytes(buf) for buf in buffers] == [DATA[20:24], DATA[:4], DATA[:4]]

    spy.reset_mock()
    result = local_obstore.read_ranges([24, 0, 12], [28, 4, 16])
    spy.assert_called_once_with(
        ANY, ANY, starts=[0, 12, 24], ends=[4, 16, 28], coalesce=0
    )
    assert result == DATA[:4] + DATA[12:16] + DATA[24:28]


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
def test_disjoint_read_drains_running_worker_on_error(  # noqa: PLR0913, PLR0917
    local_obstore: StorageBackend,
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
        local_obstore.read_range_buffers(starts, ends, coalesce_adjacent=False)

    assert worker_finished.is_set()
