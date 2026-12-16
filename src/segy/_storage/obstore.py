"""obstore-backed StorageBackend implementation (imported lazily by segy._storage)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from urllib.parse import urlsplit

import obstore
from fsspec.core import strip_protocol
from fsspec.implementations.local import LocalFileSystem
from obstore.fsspec import FsspecStore
from obstore.store import LocalStore
from obstore.store import from_url
from packaging.version import Version

from segy._storage.base import StorageBackend
from segy._storage.base import check_obstore_process

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from fsspec import AbstractFileSystem
    from obstore.store import ObjectStore

    from segy._storage.base import Buffer

if Version(obstore.__version__) < Version("0.12.1"):
    msg = "Range buffers require obstore>=0.12.1."
    raise ImportError(msg)

# Workers start only when a merged read needs a second native batch.
_MERGED_READ_EXECUTOR = ThreadPoolExecutor(
    max_workers=10, thread_name_prefix="segy-obstore"
)


@contextmanager
def _obstore_io() -> Iterator[None]:
    """Guard native calls and expose storage failures as Python I/O errors."""
    check_obstore_process()
    try:
        yield
    except obstore.exceptions.NotFoundError as exc:
        raise FileNotFoundError(str(exc)) from exc
    except obstore.exceptions.BaseError as exc:
        raise OSError(str(exc)) from exc


class ObstoreStorage(StorageBackend):
    """Storage backend backed by obstore's Rust ``object_store`` bindings."""

    def __init__(self, url: str, options: dict[str, Any]) -> None:
        parsed = urlsplit(url)
        self._protocol = (
            parsed.scheme if "://" in url and len(parsed.scheme) > 1 else "file"
        )
        self._options = dict(options)
        self._store: ObjectStore
        self.url = url
        self._fs: AbstractFileSystem | None = None
        with _obstore_io():
            if self._protocol == "file":
                self.url = strip_protocol(url)
                path = Path(self.url).resolve(strict=True)
                self._store = LocalStore(prefix=path.parent, **options)
                self._key = path.name
            else:
                rel_path = parsed.path.removeprefix("/")
                if (
                    not parsed.netloc
                    or not rel_path
                    or rel_path.endswith("/")
                    or parsed.query
                    or parsed.fragment
                ):
                    msg = "Expected an object URL without a query or fragment."
                    raise ValueError(msg)
                parent_url, self._key = url.rsplit("/", 1)
                self._store = from_url(parent_url, **options)
            self._size = int(obstore.head(self._store, self._key)["size"])

    @property
    def size(self) -> int:
        """Return total file size in bytes."""
        return self._size

    def _fetch_range(self, offset: int, length: int) -> bytes:
        with _obstore_io():
            return obstore.get_range(
                self._store, self._key, start=offset, length=length
            ).to_bytes()

    def _fetch_range_buffers(
        self,
        starts: list[int],
        ends: list[int],
    ) -> Sequence[Buffer]:
        with _obstore_io():
            return obstore.get_ranges(
                self._store, self._key, starts=starts, ends=ends, coalesce=0
            )

    def _read_merged_buffers(
        self, starts: list[int], ends: list[int]
    ) -> Sequence[Buffer]:
        """Keep touching planner blocks parallel: even coalesce=0 rejoins neighbors."""
        if not any(starts[i] == ends[i - 1] for i in range(1, len(starts))):
            return self._read_buffers(starts, ends)

        # Alternate sorted blocks across two native batches to separate neighbors.
        buffers: list[Buffer] = [b""] * len(starts)
        check_obstore_process()
        odd = _MERGED_READ_EXECUTOR.submit(self._read_buffers, starts[1::2], ends[1::2])
        try:
            buffers[::2] = self._read_buffers(starts[::2], ends[::2])
        except BaseException:
            odd.cancel()
            raise
        buffers[1::2] = odd.result()
        return buffers

    def to_fsspec(self) -> AbstractFileSystem:
        """Return an fsspec-compatible filesystem for this backend."""
        with _obstore_io():
            if self._fs is not None:
                return self._fs
            if self._protocol == "file":
                # FsspecStore treats Windows drives as URL schemes.
                self._fs = LocalFileSystem()
            else:
                fs = FsspecStore(self._protocol, **self._options)  # type: ignore[call-overload]
                self._fs = cast("AbstractFileSystem", fs)
            return self._fs
