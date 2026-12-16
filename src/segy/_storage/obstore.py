"""obstore-backed StorageBackend implementation (imported lazily by segy._storage)."""

from __future__ import annotations

import heapq
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from urllib.parse import SplitResult
from urllib.parse import unquote
from urllib.parse import urlsplit
from urllib.request import url2pathname

import obstore
from fsspec.core import strip_protocol
from fsspec.implementations.local import LocalFileSystem
from obstore.fsspec import FsspecStore
from obstore.store import AzureStore
from obstore.store import HTTPStore
from obstore.store import LocalStore
from obstore.store import S3Store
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

_LOCAL_PROTOCOLS = frozenset({"file", "local"})

if Version(obstore.__version__) < Version("0.12.1"):
    msg = "Range buffers require obstore>=0.12.1."
    raise ImportError(msg)

# Workers start only when a disjoint read needs multiple native batches.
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
    except obstore.exceptions.PermissionDeniedError as exc:
        raise PermissionError(str(exc)) from exc
    except obstore.exceptions.BaseError as exc:
        raise OSError(str(exc)) from exc


def _unquote_url_path(value: str) -> str:
    """Percent-decode a URL path with strict UTF-8 and reject encoded slashes."""
    if "%2f" in value.lower():
        msg = "Encoded path separator '%2F' is not supported in URLs."
        raise ValueError(msg)
    try:
        return unquote(value, errors="strict")
    except UnicodeDecodeError as exc:
        msg = f"Invalid percent-encoded UTF-8 sequence in URL: {value!r}."
        raise ValueError(msg) from exc


def _decode_remote_path(rel_path: str) -> str:
    """Decode a remote object path and reject empty or dot path segments."""
    decoded = _unquote_url_path(rel_path)
    if any(seg in ("", ".", "..") for seg in decoded.split("/")):
        msg = "Object URL path must not contain empty or dot segments."
        raise ValueError(msg)
    return decoded


def _resolve_local_url(url: str, parsed: SplitResult) -> str:
    """Resolve an ordinary filesystem path or ``file://``/``local://`` URI."""
    if "://" not in url or len(parsed.scheme) <= 1:
        return str(strip_protocol(url))
    if parsed.query or parsed.fragment:
        msg = "Expected a local file URI without a query or fragment."
        raise ValueError(msg)
    raw_path = (
        parsed.path
        if parsed.netloc.lower() in ("", "localhost")
        else f"{parsed.netloc}{parsed.path}"
    )
    _unquote_url_path(raw_path)
    return str(LocalFileSystem._strip_protocol(url2pathname(raw_path)))


def _plan_disjoint_batches(
    starts: list[int], ends: list[int]
) -> list[tuple[list[int], list[int], list[int]]]:
    """Partition ranges into minimum batches with no touching distinct ranges.

    Each returned batch is ``(original_indices, batch_starts, batch_ends)``.
    Exact duplicate ``(start, end)`` pairs stay in the same batch so obstore
    fetches them once.
    """
    n = len(starts)
    if n <= 1:
        return [(list(range(n)), starts, ends)]

    order = sorted(range(n), key=lambda i: (starts[i], ends[i]))
    batches: list[tuple[list[int], list[int], list[int]]] = []
    heap: list[tuple[int, int]] = []
    prev_range = (-1, -1)
    prev_batch_id = -1

    for idx in order:
        start, end = starts[idx], ends[idx]
        if (start, end) == prev_range:
            batch_id = prev_batch_id
        else:
            if heap and heap[0][0] < start:
                _, batch_id = heapq.heappop(heap)
            else:
                batch_id = len(batches)
                batches.append(([], [], []))
            heapq.heappush(heap, (end, batch_id))
            prev_range = (start, end)
            prev_batch_id = batch_id

        b_indices, b_starts, b_ends = batches[batch_id]
        b_indices.append(idx)
        b_starts.append(start)
        b_ends.append(end)

    if len(batches) == 1:
        return [(list(range(n)), starts, ends)]
    return batches


class _ObstoreFsspecStore(FsspecStore):
    """FsspecStore using ``urlsplit`` and strict percent-decoding consistent with obstore."""

    _path_bucket: bool = False

    def _split_path(self, path: str) -> tuple[str, str]:
        is_url = "://" in path
        if is_url:
            parsed = urlsplit(path)
            protocols = (
                (self.protocol,) if isinstance(self.protocol, str) else self.protocol
            )
            if parsed.scheme.lower() not in protocols:
                msg = f"Expected protocol to be {self.protocol}. Got {parsed.scheme}"
                raise ValueError(msg)
            if parsed.query or parsed.fragment:
                msg = "Expected an object URL without a query or fragment."
                raise ValueError(msg)
            bucket, key = parsed.netloc, parsed.path.lstrip("/")
        else:
            bucket, _, key = path.partition("/")

        if self._path_bucket and key:
            container, _, key = key.partition("/")
            if is_url:
                _unquote_url_path(container)
            bucket = f"{bucket}/{container}"
        if is_url:
            key = _unquote_url_path(key)
        return bucket, key


class _PathBucketFsspecStore(_ObstoreFsspecStore):
    """FsspecStore for HTTP(S) cloud stores whose bucket/container is the first path segment."""

    _path_bucket: bool = True


class ObstoreStorage(StorageBackend):
    """Storage backend backed by obstore's Rust ``object_store`` bindings."""

    def __init__(self, url: str, options: dict[str, Any]) -> None:
        parsed = urlsplit(url)
        raw_scheme = (
            parsed.scheme.lower() if "://" in url and len(parsed.scheme) > 1 else "file"
        )
        self._protocol = "file" if raw_scheme in _LOCAL_PROTOCOLS else raw_scheme
        self._options = dict(options)
        self._store: ObjectStore
        self._parent_rel_path = ""
        self.url = url
        self._fs: AbstractFileSystem | None = None
        with _obstore_io():
            if self._protocol == "file":
                self.url = _resolve_local_url(url, parsed)
                path = Path(self.url).resolve(strict=True)
                self._store = LocalStore(prefix=path.parent, **options)
                self._key = path.name
            else:
                rel_path = parsed.path.removeprefix("/")
                if not parsed.netloc or not rel_path or parsed.query or parsed.fragment:
                    msg = "Expected an object URL without a query or fragment."
                    raise ValueError(msg)
                decoded_rel_path = _decode_remote_path(rel_path)
                self._parent_rel_path, _, self._key = decoded_rel_path.rpartition("/")
                parent_url, _ = url.rsplit("/", 1)
                self._store = from_url(parent_url, **options)
                if isinstance(self._store, HTTPStore):
                    # Anchor HTTPStore at the origin so native reads and file.fs
                    # encode every path segment identically on the wire.
                    self._store = from_url(
                        f"{parsed.scheme}://{parsed.netloc}", **options
                    )
                    self._key = decoded_rel_path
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

    def _read_disjoint_buffers(
        self, starts: list[int], ends: list[int]
    ) -> Sequence[Buffer]:
        """Keep touching or overlapping distinct ranges parallel across native batches."""
        batches = _plan_disjoint_batches(starts, ends)
        if len(batches) <= 1:
            return self._read_buffers(starts, ends)

        check_obstore_process()
        futures: list[Future[Sequence[Buffer]]] = []
        try:
            for _, batch_starts, batch_ends in batches[1:]:
                futures.append(
                    _MERGED_READ_EXECUTOR.submit(
                        self._read_buffers, batch_starts, batch_ends
                    )
                )
            batch_results: list[Sequence[Buffer]] = [
                self._read_buffers(batches[0][1], batches[0][2])
            ]
            batch_results.extend(future.result() for future in futures)
        except BaseException:
            for future in futures:
                future.cancel()
            if futures:
                wait(futures)
            raise

        buffers: list[Buffer] = [b""] * len(starts)
        for (indices, _, _), result in zip(batches, batch_results, strict=True):
            for orig_idx, buf in zip(indices, result, strict=True):
                buffers[orig_idx] = buf
        return buffers

    def _uses_path_bucket(self) -> bool:
        """Return whether an HTTP(S) cloud store took its bucket/container from the URL path."""
        if (
            self._protocol not in ("http", "https")
            or not isinstance(self._store, (AzureStore, S3Store))
            or not self._parent_rel_path
        ):
            return False
        store_prefix = (self._store.prefix or "").strip("/")
        if store_prefix == self._parent_rel_path:
            return False
        _, _, remaining = self._parent_rel_path.partition("/")
        return remaining == store_prefix

    def to_fsspec(self) -> AbstractFileSystem:
        """Return an fsspec-compatible filesystem for this backend."""
        with _obstore_io():
            if self._fs is not None:
                return self._fs
            if self._protocol == "file":
                # FsspecStore treats Windows drives as URL schemes.
                self._fs = LocalFileSystem()
            else:
                store_cls = (
                    _PathBucketFsspecStore
                    if self._uses_path_bucket()
                    else _ObstoreFsspecStore
                )
                fs = store_cls(self._protocol, **self._options)  # type: ignore[call-overload]
                self._fs = cast("AbstractFileSystem", fs)
            return self._fs
