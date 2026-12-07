"""Internal storage backend abstraction with optional transparent obstore support."""

from __future__ import annotations

import logging
from abc import ABC
from abc import abstractmethod
from collections.abc import Mapping
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from urllib.parse import urlparse
from urllib.request import url2pathname

from fsspec.core import url_to_fs
from fsspec.utils import merge_offset_ranges

try:
    import obstore
    import obstore.store as obstore_store
    from obstore.fsspec import FsspecStore as ObstoreFsspecStore

    HAS_OBSTORE = True
except ImportError:  # pragma: no cover
    HAS_OBSTORE = False

if TYPE_CHECKING:
    from collections.abc import Buffer

    from fsspec import AbstractFileSystem
    from obstore.store import ObjectStore

logger = logging.getLogger(__name__)

DEFAULT_BLOCK_SIZE = 8_388_608
_MAX_CONCURRENT_RANGE_REQUESTS = 10

_S3_SCHEMES = frozenset({"s3", "s3a"})
_GCS_SCHEMES = frozenset({"gs", "gcs"})
_AZURE_SCHEMES = frozenset({"az", "abfs", "abfss", "adl", "azure"})
_HTTP_SCHEMES = frozenset({"http", "https"})
_SUPPORTED_REMOTE_SCHEMES = _S3_SCHEMES | _GCS_SCHEMES | _AZURE_SCHEMES | _HTTP_SCHEMES

_ALLOWED_S3_CLIENT_KWARGS = frozenset({"endpoint_url", "region_name", "verify"})
_ALLOWED_HTTP_OPTIONS = frozenset({"client_options", "retry_config"})
# fsspec / s3fs-specific options that have no effect on obstore and should not force fallback.
_IGNORED_FSSPEC_OPTIONS = frozenset(
    {"loop", "default_cache_type", "default_block_size", "config_kwargs"}
)


def _merge_ranges(
    starts: list[int],
    ends: list[int],
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> tuple[list[int], list[int]]:
    """Merge contiguous or overlapping byte ranges up to a maximum block size."""
    if not starts:
        return [], []

    _, merged_starts, merged_ends = merge_offset_ranges(
        [""] * len(starts),
        starts,
        ends,
        max_block=block_size,
        sort=True,
    )
    return merged_starts, merged_ends


class StorageBackend(ABC):
    """Minimal read-only byte-range storage interface."""

    url: str

    @property
    @abstractmethod
    def size(self) -> int:
        """Return total file size in bytes."""

    @abstractmethod
    def read_range(self, offset: int, length: int) -> bytes:
        """Read a single contiguous byte range."""

    @abstractmethod
    def read_ranges(
        self,
        starts: list[int],
        ends: list[int],
        block_size: int = DEFAULT_BLOCK_SIZE,
    ) -> bytearray:
        """Read and concatenate multiple byte ranges."""

    @abstractmethod
    def read_range_buffers(
        self,
        starts: list[int],
        ends: list[int],
    ) -> Sequence[Buffer]:
        """Read multiple byte ranges and return one buffer-protocol object per range."""

    @abstractmethod
    def to_fsspec(self) -> AbstractFileSystem:
        """Return an fsspec-compatible filesystem for this backend."""


class FsspecStorage(StorageBackend):
    """Storage backend backed by an fsspec AbstractFileSystem."""

    def __init__(self, fs: AbstractFileSystem, url: str) -> None:
        self.fs = fs
        self.url = url
        self._info: dict[str, Any] = fs.info(url)

    @classmethod
    def from_url(
        cls,
        url: str,
        storage_options: dict[str, Any] | None = None,
    ) -> FsspecStorage:
        """Open a file using fsspec's url_to_fs."""
        fs, resolved_url = url_to_fs(url, **(storage_options or {}))
        return cls(fs, resolved_url)

    @property
    def size(self) -> int:
        """Return total file size in bytes."""
        return int(self._info["size"])

    def read_range(self, offset: int, length: int) -> bytes:
        """Read a single contiguous byte range using fsspec."""
        if length <= 0:
            return b""
        data: bytes = self.fs.read_block(fn=self.url, offset=offset, length=length)
        return data

    def read_ranges(
        self,
        starts: list[int],
        ends: list[int],
        block_size: int = DEFAULT_BLOCK_SIZE,
    ) -> bytearray:
        """Merge sequential ranges and fetch them via fsspec cat_ranges."""
        if not starts:
            return bytearray()

        paths, merged_starts, merged_ends = merge_offset_ranges(
            [self.url] * len(starts),
            starts,
            ends,
            max_block=block_size,
            sort=True,
        )
        buffer_bytes = self.fs.cat_ranges(
            paths=paths,
            starts=merged_starts,
            ends=merged_ends,
        )
        return bytearray(b"".join(buffer_bytes))

    def read_range_buffers(
        self,
        starts: list[int],
        ends: list[int],
    ) -> Sequence[Buffer]:
        """Fetch multiple exact byte ranges via fsspec cat_ranges."""
        if not starts:
            return []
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


class ObstoreStorage(StorageBackend):
    """Storage backend backed by obstore's Rust object_store bindings."""

    def __init__(  # noqa: PLR0913
        self,
        store: ObjectStore,
        key: str,
        url: str,
        *,
        protocol: str,
        fsspec_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self._store = store
        self._key = key
        self.url = url
        self._protocol = protocol
        self._fsspec_kwargs = dict(fsspec_kwargs) if fsspec_kwargs else {}
        self._executor: ThreadPoolExecutor | None = None

        meta = obstore.head(store, key)
        self._size = int(meta["size"])

    @property
    def size(self) -> int:
        """Return total file size in bytes."""
        return self._size

    def read_range(self, offset: int, length: int) -> bytes:
        """Read a single contiguous byte range via obstore.get_range."""
        if length <= 0:
            return b""
        return obstore.get_range(
            self._store,
            self._key,
            start=offset,
            length=length,
        ).to_bytes()

    def _fetch_single_range(self, bounds: tuple[int, int]) -> obstore.Bytes:
        """Fetch one [start, end) range; used by reused thread-pool fanout."""
        return obstore.get_range(
            self._store,
            self._key,
            start=bounds[0],
            end=bounds[1],
        )

    def read_range_buffers(
        self,
        starts: list[int],
        ends: list[int],
    ) -> Sequence[Buffer]:
        """Fetch multiple exact byte ranges as zero-copy obstore.Bytes buffers."""
        if not starts:
            return []

        if len(starts) == 1:
            return [
                obstore.get_range(
                    self._store,
                    self._key,
                    start=starts[0],
                    end=ends[0],
                )
            ]

        has_adjacent = any(
            next_start == prev_end
            for prev_end, next_start in zip(ends, starts[1:], strict=False)
        )

        if has_adjacent:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=_MAX_CONCURRENT_RANGE_REQUESTS
                )
            return list(
                self._executor.map(
                    self._fetch_single_range,
                    zip(starts, ends, strict=True),
                )
            )

        return obstore.get_ranges(
            self._store,
            self._key,
            starts=starts,
            ends=ends,
            coalesce=0,
        )

    def read_ranges(
        self,
        starts: list[int],
        ends: list[int],
        block_size: int = DEFAULT_BLOCK_SIZE,
    ) -> bytearray:
        """Merge sequential ranges and fetch them concurrently via obstore."""
        if not starts:
            return bytearray()

        merged_starts, merged_ends = _merge_ranges(starts, ends, block_size=block_size)
        chunks = self.read_range_buffers(merged_starts, merged_ends)

        if len(chunks) == 1:
            return bytearray(chunks[0])

        total = sum(len(chunk) for chunk in chunks)
        result = bytearray(total)
        pos = 0
        for chunk in chunks:
            end_pos = pos + len(chunk)
            result[pos:end_pos] = memoryview(chunk)
            pos = end_pos
        return result

    def to_fsspec(self) -> AbstractFileSystem:
        """Lazily construct an obstore-backed fsspec filesystem."""
        store = ObstoreFsspecStore(
            self._protocol,  # type: ignore[call-overload]
            **self._fsspec_kwargs,
        )
        return cast("AbstractFileSystem", store)


def _ensure_allow_http(translated: dict[str, Any]) -> None:
    """Enable allow_http in client_options unless the caller explicitly set it."""
    raw_client_opts = translated.get("client_options")
    client_opts = dict(raw_client_opts) if isinstance(raw_client_opts, Mapping) else {}
    client_opts.setdefault("allow_http", True)
    translated["client_options"] = client_opts


def _apply_s3_client_kwargs(
    client_kwargs: object,
    translated: dict[str, Any],
    opts: dict[str, Any],
) -> None:
    """Validate and apply s3fs client_kwargs onto translated obstore options."""
    if not isinstance(client_kwargs, Mapping):
        msg = "S3 'client_kwargs' must be a mapping."
        raise ValueError(msg)

    unknown = set(client_kwargs) - _ALLOWED_S3_CLIENT_KWARGS
    if unknown:
        msg = f"Unsupported S3 client_kwargs for obstore: {sorted(unknown)}."
        raise ValueError(msg)

    if "endpoint_url" in client_kwargs and "endpoint" not in translated:
        translated["endpoint"] = client_kwargs["endpoint_url"]
    if "region_name" in client_kwargs and "region" not in translated:
        translated["region"] = client_kwargs["region_name"]
    if "verify" in client_kwargs:
        verify = client_kwargs["verify"]
        if verify is False:
            raw_client_opts = opts.get("client_options")
            client_opts = (
                dict(raw_client_opts) if isinstance(raw_client_opts, Mapping) else {}
            )
            client_opts.setdefault("allow_invalid_certificates", True)
            opts["client_options"] = client_opts
        elif verify is not True:
            msg = "Custom CA bundle paths in 'verify' are handled by fsspec."
            raise ValueError(msg)


def _strip_ignored_fsspec_options(storage_options: dict[str, Any]) -> dict[str, Any]:
    """Drop fsspec-only options that have no equivalent in obstore."""
    return {
        k: v for k, v in storage_options.items() if k not in _IGNORED_FSSPEC_OPTIONS
    }


def _translate_s3_options(storage_options: dict[str, Any]) -> dict[str, Any]:
    """Translate common s3fs storage_options into obstore S3Store kwargs."""
    opts = _strip_ignored_fsspec_options(storage_options)
    translated: dict[str, Any] = {}

    if "anon" in opts:
        anon = opts.pop("anon")
        if not isinstance(anon, bool):
            msg = f"Unsupported S3 'anon' option type: {type(anon).__name__}."
            raise ValueError(msg)
        translated["skip_signature"] = anon

    key_map = (
        ("key", "access_key_id"),
        ("secret", "secret_access_key"),
        ("token", "session_token"),
        ("endpoint_url", "endpoint"),
        ("requester_pays", "request_payer"),
    )
    for src_key, dst_key in key_map:
        if src_key in opts:
            translated[dst_key] = opts.pop(src_key)

    if "client_kwargs" in opts:
        _apply_s3_client_kwargs(opts.pop("client_kwargs"), translated, opts)

    translated.update(opts)

    endpoint = translated.get("endpoint")
    if isinstance(endpoint, str) and endpoint.lower().startswith("http://"):
        _ensure_allow_http(translated)

    return translated


def _translate_gcs_options(storage_options: dict[str, Any]) -> dict[str, Any]:
    """Translate common gcsfs storage_options into obstore GCSStore kwargs."""
    opts = _strip_ignored_fsspec_options(storage_options)
    if opts.get("token") == "anon":
        opts.pop("token")
        opts["skip_signature"] = True
    return opts


def _translate_azure_options(storage_options: dict[str, Any]) -> dict[str, Any]:
    """Translate common adlfs storage_options into obstore AzureStore kwargs."""
    opts = _strip_ignored_fsspec_options(storage_options)
    if "anon" in opts:
        anon = opts.pop("anon")
        if not isinstance(anon, bool):
            msg = f"Unsupported Azure 'anon' option type: {type(anon).__name__}."
            raise ValueError(msg)
        opts["skip_signature"] = anon
    if "sas_token" in opts:
        opts["sas_key"] = opts.pop("sas_token")
    return opts


def _translate_http_options(
    scheme: str,
    storage_options: dict[str, Any],
) -> dict[str, Any]:
    """Validate and translate HTTP storage_options for obstore HTTPStore."""
    unknown = set(storage_options) - _ALLOWED_HTTP_OPTIONS
    if unknown:
        msg = f"Unsupported HTTP storage_options for obstore: {sorted(unknown)}."
        raise ValueError(msg)

    translated = dict(storage_options)
    if scheme == "http":
        _ensure_allow_http(translated)
    return translated


def _translate_storage_options(
    scheme: str,
    storage_options: dict[str, Any],
) -> dict[str, Any]:
    """Translate fsspec-style storage_options into obstore kwargs by scheme."""
    if scheme in _S3_SCHEMES:
        return _translate_s3_options(storage_options)
    if scheme in _GCS_SCHEMES:
        return _translate_gcs_options(storage_options)
    if scheme in _AZURE_SCHEMES:
        return _translate_azure_options(storage_options)
    return _translate_http_options(scheme, storage_options)


def _extract_local_path(url: str) -> Path | None:
    """Return a local filesystem Path if url is a plain local path or file:// URI."""
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if len(scheme) <= 1:
        return Path(url)
    if scheme == "file":
        if parsed.netloc not in ("", "localhost"):
            return None
        return Path(url2pathname(parsed.path))
    return None


def _try_open_local_obstore(
    url: str,
    local_path: Path,
    storage_options: dict[str, Any],
) -> ObstoreStorage | None:
    """Open a local file via obstore.store.LocalStore if safe to do so."""
    if storage_options:
        return None
    resolved = local_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(url)
    if not resolved.is_file():
        return None
    store: ObjectStore = obstore_store.LocalStore(prefix=resolved.parent)
    return ObstoreStorage(
        store,
        key=resolved.name,
        url=str(resolved),
        protocol="file",
    )


def _try_open_obstore(
    url: str,
    storage_options: dict[str, Any],
) -> ObstoreStorage | None:
    """Attempt to open a URL with obstore; return None if unsupported."""
    if "::" in url:
        return None

    local_path = _extract_local_path(url)
    if local_path is not None:
        return _try_open_local_obstore(url, local_path, storage_options)

    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    key = parsed.path.lstrip("/")
    if (
        scheme not in _SUPPORTED_REMOTE_SCHEMES
        or parsed.query
        or parsed.fragment
        or not parsed.netloc
        or not key
    ):
        return None

    obstore_scheme = "gs" if scheme == "gcs" else scheme
    base_url = f"{obstore_scheme}://{parsed.netloc}"
    kwargs = _translate_storage_options(scheme, storage_options)
    if scheme in _HTTP_SCHEMES:
        remote_store: ObjectStore = obstore_store.HTTPStore.from_url(
            base_url,
            **kwargs,
        )
    else:
        remote_store = obstore_store.from_url(base_url, **kwargs)

    fsspec_url = url if scheme in _HTTP_SCHEMES else f"{parsed.netloc}/{key}"
    return ObstoreStorage(
        remote_store,
        key=key,
        url=fsspec_url,
        protocol=obstore_scheme,
        fsspec_kwargs=kwargs,
    )


def open_storage(
    url: str,
    storage_options: dict[str, Any] | None = None,
) -> StorageBackend:
    """Open a storage backend, transparently using obstore when available and safe.

    Falls back to fsspec for unsupported protocols, chained URLs, incompatible
    storage options, or store initialization/metadata errors.

    Args:
        url: Path or URI to the SEG-Y file.
        storage_options: Optional backend configuration dictionary.

    Returns:
        An initialized StorageBackend ready for byte-range reads.
    """
    opts = dict(storage_options) if storage_options else {}

    if HAS_OBSTORE:
        obstore_error: Exception | None = None
        try:
            backend = _try_open_obstore(url, opts)
            if backend is not None:
                return backend
        except FileNotFoundError:
            raise
        except Exception as exc:  # noqa: BLE001
            obstore_error = exc
            logger.debug(
                "obstore backend unavailable for %r (%s); falling back to fsspec.",
                url,
                exc,
            )

        try:
            return FsspecStorage.from_url(url, opts)
        except ImportError:
            if obstore_error is not None:
                raise obstore_error from None
            raise

    return FsspecStorage.from_url(url, opts)
