"""Process-level advisory locks for controlled research execution.

Kernel-managed ``flock`` is the source of truth. Lock-file metadata is
informational only and must never be treated as proof that a lock is active.
"""

from __future__ import annotations

import fcntl
import json
import os
import socket
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cortexroute.research.storage import _open_verified_dir_fd, _reject_symlink_path

DEFAULT_RESEARCH_LOCK_PATH = Path("/tmp/opencode/cortexroute-research.lock")
DEFAULT_LOCAL_INFERENCE_LOCK_PATH = Path("/tmp/opencode/cortexroute-verification.lock")

_HELD_LOCKS: set[tuple[int, int]] = set()


class ResearchLockError(RuntimeError):
    """Raised when a research lock cannot be acquired safely."""


@dataclass(frozen=True)
class LockOwnerMetadata:
    pid: int
    host: str
    acquired_at_utc: str
    lock_name: str
    experiment_id: str | None = None
    manifest_sha256: str | None = None

    def to_json(self) -> str:
        payload = {
            "pid": self.pid,
            "host": self.host,
            "acquired_at_utc": self.acquired_at_utc,
            "lock_name": self.lock_name,
            "experiment_id": self.experiment_id,
            "manifest_sha256": self.manifest_sha256,
        }
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _sanitize_metadata_text(value: str | None, *, max_length: int = 128) -> str | None:
    if value is None:
        return None
    text = "".join(ch for ch in value if ch.isprintable())
    text = text.strip()[:max_length]
    return text or None


def _read_metadata(fd: int) -> dict[str, Any] | None:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        raw = os.read(fd, 4096)
    except OSError:
        return None
    if not raw:
        return None
    try:
        obj = json.loads(raw.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None
    return obj if isinstance(obj, dict) else None


def revalidate_lock_identity(lock_info: dict[str, Any] | None) -> None:
    if not isinstance(lock_info, dict):
        raise ResearchLockError("Lock identity information missing")
    fd = lock_info.get("_lock_fd")
    path_str = lock_info.get("_lock_path")
    dev = lock_info.get("_lock_dev")
    ino = lock_info.get("_lock_ino")
    parent_dev = lock_info.get("_lock_parent_dev")
    parent_ino = lock_info.get("_lock_parent_ino")
    if not isinstance(fd, int) or not isinstance(path_str, str):
        raise ResearchLockError("Lock identity information incomplete")
    try:
        cur = os.fstat(fd)
    except OSError as exc:
        raise ResearchLockError("Unable to revalidate lock fd") from exc
    if cur.st_dev != dev or cur.st_ino != ino:
        raise ResearchLockError("Lock file identity changed before mutation")
    p = Path(path_str)
    try:
        pst = os.lstat(p)
    except OSError as exc:
        raise ResearchLockError("Lock path missing during revalidation") from exc
    import stat as stat_mod

    if stat_mod.S_ISLNK(pst.st_mode) or not stat_mod.S_ISREG(pst.st_mode):
        raise ResearchLockError("Lock path is not a regular file during revalidation")
    if pst.st_dev != dev or pst.st_ino != ino or pst.st_nlink > 1:
        raise ResearchLockError("Lock path identity changed before mutation")
    if isinstance(parent_dev, int) and isinstance(parent_ino, int):
        try:
            parent_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            parent_flags |= getattr(os, "O_NOFOLLOW", 0)
            parent_fd = os.open(p.parent, parent_flags)
        except OSError as exc:
            raise ResearchLockError("Lock parent directory missing during revalidation") from exc
        try:
            pst_parent = os.fstat(parent_fd)
        finally:
            os.close(parent_fd)
        if pst_parent.st_dev != parent_dev or pst_parent.st_ino != parent_ino:
            raise ResearchLockError("Lock parent directory identity changed before mutation")


@contextmanager
def advisory_lock(
    path: Path,
    *,
    lock_name: str,
    exclusive: bool = True,
    timeout_seconds: float = 0.0,
    poll_interval_seconds: float = 0.1,
    experiment_id: str | None = None,
    manifest_sha256: str | None = None,
) -> Iterator[dict[str, Any] | None]:
    """Acquire an advisory flock with bounded wait and sanitized metadata.

    Lock acquisition order must be documented by callers to avoid deadlocks.
    Recommended order when multiple locks are required: local_inference_lock
    before experiment lock before ledger/budget mutation lock, and always
    acquire in a consistent global order.
    """
    if timeout_seconds < 0:
        raise ResearchLockError("timeout_seconds must be non-negative")
    if poll_interval_seconds <= 0:
        raise ResearchLockError("poll_interval_seconds must be positive")
    if not path.is_absolute():
        raise ResearchLockError("Lock path must be absolute")
    _reject_symlink_path(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_path(path.parent)

    import stat as stat_mod

    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    acquired = False
    start = time.monotonic()
    lock_mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    fd = -1
    st_after: os.stat_result | None = None
    lock_key: tuple[int, int] | None = None
    try:
        while True:
            if fd != -1:
                try:
                    os.close(fd)
                except OSError:
                    pass
                fd = -1
                acquired = False
            parent_fd = -1
            try:
                try:
                    parent_fd = _open_verified_dir_fd(path.parent, fix_unsafe=True)
                except Exception as exc:
                    raise ResearchLockError(
                        f"Unable to verify lock parent: {path.parent}: {exc}"
                    ) from exc
                try:
                    fd = os.open(path.name, flags, 0o600, dir_fd=parent_fd)
                except IsADirectoryError as exc:
                    raise ResearchLockError(f"Lock path is not a regular file: {path}") from exc
                except OSError as exc:
                    raise ResearchLockError(f"Unable to open lock path {path}: {exc}") from exc
            finally:
                if parent_fd != -1:
                    try:
                        os.close(parent_fd)
                    except OSError:
                        pass

            st = os.fstat(fd)
            if not stat_mod.S_ISREG(st.st_mode):
                raise ResearchLockError(f"Lock path is not a regular file: {path}")
            if hasattr(os, "getuid") and st.st_uid != os.getuid():
                raise ResearchLockError(f"Lock file has unexpected owner: {path}")
            if st.st_nlink > 1:
                raise ResearchLockError(f"Lock file is hard-linked: {path}")
            if stat_mod.S_IMODE(st.st_mode) & 0o077:
                try:
                    os.fchmod(fd, 0o600)
                    st = os.fstat(fd)
                except OSError as exc:
                    raise ResearchLockError(f"Lock file permissions are unsafe: {path}") from exc
                if stat_mod.S_IMODE(st.st_mode) & 0o077:
                    raise ResearchLockError(f"Lock file permissions are unsafe: {path}")
            candidate_key = (st.st_dev, st.st_ino)
            if candidate_key in _HELD_LOCKS:
                existing = _read_metadata(fd)
                detail = ""
                if isinstance(existing, dict):
                    detail = f" owner_metadata={json.dumps(existing, sort_keys=True)}"
                raise ResearchLockError(
                    f"Lock busy: unsupported lock reacquisition: {lock_name}.{detail}"
                )

            try:
                fcntl.flock(fd, lock_mode | fcntl.LOCK_NB)
                acquired = True
            except BlockingIOError:
                if time.monotonic() - start >= timeout_seconds:
                    existing = _read_metadata(fd)
                    detail = ""
                    if isinstance(existing, dict):
                        detail = f" owner_metadata={json.dumps(existing, sort_keys=True)}"
                    raise ResearchLockError(f"Lock busy: {lock_name}.{detail}") from None
                time.sleep(min(poll_interval_seconds, 0.25))
                continue
            except OSError as exc:
                raise ResearchLockError(f"Unable to acquire lock {lock_name}: {exc}") from exc

            st_after = os.fstat(fd)
            if st_after.st_ino != st.st_ino or st_after.st_dev != st.st_dev:
                raise ResearchLockError("Lock file inode changed during acquisition")
            try:
                pst = os.lstat(path)
            except OSError as exc:
                raise ResearchLockError(f"Lock path changed during acquisition: {path}") from exc
            if stat_mod.S_ISLNK(pst.st_mode) or not stat_mod.S_ISREG(pst.st_mode):
                raise ResearchLockError(f"Lock path is not a regular file: {path}")
            if pst.st_ino != st_after.st_ino or pst.st_dev != st_after.st_dev:
                raise ResearchLockError(f"Lock path changed during acquisition: {path}")
            if pst.st_nlink > 1:
                raise ResearchLockError(f"Lock file is hard-linked: {path}")
            lock_key = (st_after.st_dev, st_after.st_ino)
            if lock_key in _HELD_LOCKS:
                existing = _read_metadata(fd)
                detail = ""
                if isinstance(existing, dict):
                    detail = f" owner_metadata={json.dumps(existing, sort_keys=True)}"
                fcntl.flock(fd, fcntl.LOCK_UN)
                acquired = False
                raise ResearchLockError(
                    f"Lock busy: unsupported lock reacquisition: {lock_name}.{detail}"
                )
            _HELD_LOCKS.add(lock_key)
            break

        metadata = LockOwnerMetadata(
            pid=os.getpid(),
            host=_sanitize_metadata_text(socket.gethostname(), max_length=64) or "unknown",
            acquired_at_utc=datetime.now(UTC).isoformat(),
            lock_name=_sanitize_metadata_text(lock_name, max_length=64) or "lock",
            experiment_id=_sanitize_metadata_text(experiment_id),
            manifest_sha256=_sanitize_metadata_text(manifest_sha256, max_length=64),
        )
        try:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, metadata.to_json().encode("utf-8"))
            os.fsync(fd)
        except OSError:
            # Metadata is informational; lock is still held by kernel.
            pass
        info = _read_metadata(fd) or {}
        info["_lock_fd"] = fd
        info["_lock_path"] = str(path)
        info["_lock_dev"] = st_after.st_dev
        info["_lock_ino"] = st_after.st_ino
        try:
            pflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
            pfd = os.open(path.parent, pflags)
            try:
                pst_parent = os.fstat(pfd)
                info["_lock_parent_dev"] = pst_parent.st_dev
                info["_lock_parent_ino"] = pst_parent.st_ino
            finally:
                os.close(pfd)
        except OSError:
            pass
        yield info
    finally:
        try:
            if acquired and st_after is not None:
                try:
                    cur = os.fstat(fd)
                    if cur.st_ino == st_after.st_ino and cur.st_dev == st_after.st_dev:
                        os.lseek(fd, 0, os.SEEK_SET)
                        os.ftruncate(fd, 0)
                        os.fsync(fd)
                except OSError:
                    pass
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            if lock_key is not None:
                _HELD_LOCKS.discard(lock_key)
            if fd != -1:
                try:
                    os.close(fd)
                except OSError:
                    pass


@contextmanager
def research_experiment_lock(
    evidence_root: Path,
    *,
    experiment_id: str | None = None,
    manifest_sha256: str | None = None,
    timeout_seconds: float = 0.0,
) -> Iterator[None]:
    lock_path = evidence_root / "locks" / "experiment.lock"
    with advisory_lock(
        lock_path,
        lock_name="research_experiment",
        exclusive=True,
        timeout_seconds=timeout_seconds,
        experiment_id=experiment_id,
        manifest_sha256=manifest_sha256,
    ):
        yield


@contextmanager
def local_inference_lock(*, timeout_seconds: float = 0.0) -> Iterator[None]:
    """Shared local-inference lock compatible with Stage 3B verification."""
    with advisory_lock(
        DEFAULT_LOCAL_INFERENCE_LOCK_PATH,
        lock_name="local_inference",
        exclusive=True,
        timeout_seconds=timeout_seconds,
    ):
        yield
