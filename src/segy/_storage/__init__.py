"""Select an explicit storage backend without importing optional native code."""

from __future__ import annotations

import os
from importlib import import_module
from typing import Any

from segy._storage.base import DEFAULT_BLOCK_SIZE
from segy._storage.base import Buffer
from segy._storage.base import ForkedObstoreError
from segy._storage.base import StorageBackend
from segy._storage.base import StorageBackendName
from segy._storage.base import check_obstore_process
from segy._storage.fsspec import FsspecStorage

__all__ = [
    "DEFAULT_BLOCK_SIZE",
    "Buffer",
    "ForkedObstoreError",
    "FsspecStorage",
    "StorageBackend",
    "StorageBackendName",
    "open_storage",
]


def open_storage(
    url: str | os.PathLike[str],
    storage_options: dict[str, Any] | None = None,
    *,
    backend: StorageBackendName = "fsspec",
) -> StorageBackend:
    """Pass the caller's options directly to the selected backend."""
    url = os.fspath(url)
    if backend not in ("fsspec", "obstore"):
        msg = "Expected storage backend 'fsspec' or 'obstore'."
        raise ValueError(msg)
    if backend == "fsspec":
        return FsspecStorage.from_url(url, storage_options)

    check_obstore_process()
    try:
        native = import_module("segy._storage.obstore")
    except ImportError as exc:
        msg = "Native storage requires obstore>=0.12.1. Install 'segy[obstore]'."
        raise ImportError(msg) from exc
    storage: StorageBackend = native.ObstoreStorage(url, storage_options or {})
    return storage
