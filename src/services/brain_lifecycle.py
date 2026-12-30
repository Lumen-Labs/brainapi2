"""Profile-aware lifecycle operations for BrainAPI brains."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from typing import Any, Iterator, Protocol

from src.utils.tokens import generate_pat
from src.core.backups.errors import BackupError
from src.core.backups.locks import hold_brain_lock


logger = logging.getLogger(__name__)


class BrainLifecycleError(RuntimeError):
    """Base class for lifecycle failures safe to map at the API boundary."""


class InvalidBrainIdError(BrainLifecycleError):
    """Raised when a lifecycle target is invalid or reserved."""


class BrainNotFoundError(BrainLifecycleError):
    """Raised when a clear operation targets an unknown brain."""


class BrainLifecycleBusyError(BrainLifecycleError):
    """Raised when another lifecycle operation already owns the brain lock."""


class BrainCleanupError(BrainLifecycleError):
    """Raised after one or more storage backends fail to clear."""

    def __init__(self, brain_id: str, failed_backends: list[str]):
        self.brain_id = brain_id
        self.failed_backends = failed_backends
        super().__init__(
            "Could not clear every storage backend for brain "
            f'"{brain_id}": {", ".join(failed_backends)}'
        )


class DataLifecycleClient(Protocol):
    def get_brain(self, name_key: str) -> Any: ...

    def update_brain_pat(self, name_key: str, pat: str) -> Any: ...

    def clear_brain_data(self, brain_id: str) -> Any: ...

    def delete_brain_registry(self, brain_id: str) -> bool: ...


class StorageLifecycleClient(Protocol):
    def clear_brain_data(self, brain_id: str) -> Any: ...


class CacheLifecycleClient(StorageLifecycleClient, Protocol):
    client: Any

    def clear_brain_registry_cache(self, brain_id: str) -> Any: ...


@dataclass(frozen=True)
class BrainLifecycleResult:
    brain_id: str
    operation: str
    existed: bool
    cleared_backends: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": True,
            "brain_id": self.brain_id,
            "operation": self.operation,
            "existed": self.existed,
            "cleared_backends": self.cleared_backends,
        }


@dataclass(frozen=True)
class BrainPatRotation:
    id: str
    name_key: str
    pat: str = field(repr=False)
    rotated_at: datetime

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name_key": self.name_key,
            "pat": self.pat,
            "rotated_at": self.rotated_at.isoformat().replace("+00:00", "Z"),
        }


def validate_brain_id(brain_id: str) -> str:
    normalized = (brain_id or "").strip()
    if (
        not normalized
        or not normalized.isalnum()
        or not normalized[0].isalpha()
    ):
        raise InvalidBrainIdError(
            "brain_id must be alphanumeric and start with a letter"
        )
    if normalized.lower() == "system":
        raise InvalidBrainIdError('brain_id "system" is reserved')
    return normalized


class BrainLifecycleService:
    """Clear or delete one brain across the active storage profile."""

    def __init__(
        self,
        *,
        data_client: DataLifecycleClient,
        graph_client: StorageLifecycleClient,
        vector_client: StorageLifecycleClient,
        cache_client: CacheLifecycleClient,
    ) -> None:
        self._data = data_client
        self._graph = graph_client
        self._vector = vector_client
        self._cache = cache_client

    @contextmanager
    def _lock(self, brain_id: str) -> Iterator[None]:
        redis = getattr(self._cache, "client", None)
        if redis is None or not hasattr(redis, "lock"):
            yield
            return

        try:
            with hold_brain_lock(redis, brain_id):
                yield
        except BackupError as error:
            if error.code != "BRAIN_LIFECYCLE_BUSY":
                raise
            raise BrainLifecycleBusyError(
                f'Another lifecycle operation is running for brain "{brain_id}"'
            ) from error

    @contextmanager
    def lock_brains(self, *brain_ids: str) -> Iterator[None]:
        unique = sorted({validate_brain_id(brain_id) for brain_id in brain_ids})
        entered: list[Any] = []
        try:
            for brain_id in unique:
                context = self._lock(brain_id)
                context.__enter__()
                entered.append(context)
            yield
        finally:
            for context in reversed(entered):
                context.__exit__(None, None, None)

    def delete_unlocked(self, brain_id: str) -> BrainLifecycleResult:
        brain_id = validate_brain_id(brain_id)
        existed = self._data.get_brain(brain_id) is not None
        cleared = self._clear_backends(brain_id)
        try:
            self._cache.clear_brain_registry_cache(brain_id)
        except Exception:
            logger.exception(
                "Failed to clear registry cache for brain %s", brain_id
            )
            raise BrainCleanupError(brain_id, ["registry_cache"]) from None
        try:
            self._data.delete_brain_registry(brain_id)
        except Exception:
            logger.exception("Failed to delete registry for brain %s", brain_id)
            raise BrainCleanupError(brain_id, ["registry"]) from None
        return BrainLifecycleResult(
            brain_id=brain_id,
            operation="delete",
            existed=existed,
            cleared_backends=cleared,
        )

    def _clear_backends(self, brain_id: str) -> list[str]:
        backends = (
            ("data", self._data),
            ("graph", self._graph),
            ("vectors", self._vector),
            ("cache", self._cache),
        )
        cleared: list[str] = []
        failed: list[str] = []

        for name, backend in backends:
            try:
                backend.clear_brain_data(brain_id)
                cleared.append(name)
            except Exception:
                logger.exception(
                    "Failed to clear %s backend for brain %s",
                    name,
                    brain_id,
                )
                failed.append(name)

        try:
            from src.services.brain_merge.operations import forget_reports

            forget_reports(brain_id)
        except Exception:
            logger.exception("Failed to clear merged brain reports for %s", brain_id)
            failed.append("merge_reports")
        if failed:
            raise BrainCleanupError(brain_id, failed)
        return cleared

    def clear(self, brain_id: str) -> BrainLifecycleResult:
        brain_id = validate_brain_id(brain_id)
        with self._lock(brain_id):
            if self._data.get_brain(brain_id) is None:
                raise BrainNotFoundError(f'Brain "{brain_id}" was not found')
            cleared = self._clear_backends(brain_id)
        return BrainLifecycleResult(
            brain_id=brain_id,
            operation="clear",
            existed=True,
            cleared_backends=cleared,
        )

    def delete(self, brain_id: str) -> BrainLifecycleResult:
        brain_id = validate_brain_id(brain_id)
        with self._lock(brain_id):
            return self.delete_unlocked(brain_id)

    def delete_unlocked(self, brain_id: str) -> BrainLifecycleResult:
        existed = self._data.get_brain(brain_id) is not None
        cleared = self._clear_backends(brain_id)
        try:
            self._cache.clear_brain_registry_cache(brain_id)
        except Exception:
            logger.exception("Failed to clear registry cache for brain %s", brain_id)
            raise BrainCleanupError(brain_id, ["registry_cache"]) from None
        try:
            self._data.delete_brain_registry(brain_id)
        except Exception:
            logger.exception("Failed to delete registry for brain %s", brain_id)
            raise BrainCleanupError(brain_id, ["registry"]) from None

        return BrainLifecycleResult(
            brain_id=brain_id,
            operation="delete",
            existed=existed,
            cleared_backends=cleared,
        )

    def rotate_pat(self, brain_id: str) -> BrainPatRotation:
        brain_id = validate_brain_id(brain_id)
        with self._lock(brain_id):
            if self._data.get_brain(brain_id) is None:
                raise BrainNotFoundError(f'Brain "{brain_id}" was not found')
            updated = self._data.update_brain_pat(brain_id, generate_pat())
            if updated is None:
                raise BrainNotFoundError(f'Brain "{brain_id}" was not found')
            rotated_at = datetime.now(timezone.utc)
            try:
                self._cache.clear_brain_registry_cache(brain_id)
            except Exception:
                logger.error(
                    "Failed to clear credential cache after PAT rotation for brain %s",
                    brain_id,
                )
                raise BrainCleanupError(brain_id, ["registry_cache"]) from None
        logger.info("brain_pat_rotated brain_id=%s", brain_id)
        return BrainPatRotation(
            id=str(updated.id),
            name_key=updated.name_key,
            pat=updated.pat,
            rotated_at=rotated_at,
        )
