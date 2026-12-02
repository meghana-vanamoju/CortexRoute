"""External evidence storage safeguards for Stage 4B research.

This module enforces private-by-default storage boundaries. It does not
make a path safe merely because it is outside the repository, and it does
not claim protection against a malicious local administrator or an operator
controlling the repository and process.

Platform assumptions (POSIX/Linux): advisory ``flock``, ``O_NOFOLLOW``,
``O_DIRECTORY``, ``os.fsync`` on files/directories, and file-descriptor
operations are required for hardened paths. Operations fail closed when
required safeguards are unsupported.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SAFE_ARTIFACT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
DEFAULT_EVIDENCE_DIR = Path.home() / "Documents" / "CortexRoute-evidence" / "stage-4"


class EvidenceStorageError(ValueError):
    """Raised when evidence storage safeguards are violated."""


@dataclass(frozen=True)
class StoragePolicy:
    allowed_root: Path
    require_within_root: bool = True
    dir_mode: int = 0o700
    file_mode: int = 0o600


def _is_posix_hardened_fs() -> bool:
    return os.name == "posix" and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")


def _require_posix_hardened() -> None:
    if not _is_posix_hardened_fs():
        raise EvidenceStorageError("Required POSIX filesystem safeguards are unsupported")


def _lexists(path: Path) -> bool:
    try:
        os.lstat(path)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return True


def validate_safe_artifact_id(value: str, field: str = "artifact_id") -> str:
    if not isinstance(value, str) or not SAFE_ARTIFACT_ID.fullmatch(value.strip()):
        raise EvidenceStorageError(f"{field} is not a safe artifact identifier")
    return value.strip()


def _reject_symlink_path(path: Path) -> None:
    # Reject any symlink in existing path components.
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        try:
            if _lexists(current) and current.is_symlink():
                raise EvidenceStorageError(f"Symlinked path component is not allowed: {current}")
        except OSError as exc:
            raise EvidenceStorageError(f"Unable to inspect path component: {current}") from exc


def _assert_not_symlink(path: Path, field: str = "path") -> None:
    try:
        if _lexists(path) and path.is_symlink():
            raise EvidenceStorageError(f"{field} must not be a symlink: {path}")
    except OSError as exc:
        raise EvidenceStorageError(f"Unable to inspect {field}: {path}") from exc


def _fsync_dir(path: Path) -> None:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise EvidenceStorageError(f"Not a directory: {path}")
        os.fsync(fd)
    finally:
        os.close(fd)


def _validate_dir_stat(path: Path, *, mode: int) -> None:
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise EvidenceStorageError(f"Unable to stat directory: {path}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise EvidenceStorageError(f"Evidence directory must not be a symlink: {path}")
    if not stat.S_ISDIR(st.st_mode):
        raise EvidenceStorageError(f"Evidence path exists but is not a directory: {path}")
    # Best-effort ownership check: directory must be owned by current uid on POSIX.
    if hasattr(os, "getuid"):
        try:
            if st.st_uid != os.getuid():
                raise EvidenceStorageError(f"Evidence directory has unexpected owner: {path}")
        except OSError as exc:
            raise EvidenceStorageError(f"Unable to verify directory ownership: {path}") from exc
    # Enforce restrictive permissions (no group/other bits).
    if stat.S_IMODE(st.st_mode) & 0o077:
        try:
            os.chmod(path, mode)
            st = os.lstat(path)
        except OSError as exc:
            raise EvidenceStorageError(f"Unable to set directory permissions: {path}") from exc
    if stat.S_IMODE(st.st_mode) & 0o077:
        raise EvidenceStorageError(f"Evidence directory permissions are too permissive: {path}")


def validate_external_evidence_dir(
    path: Path,
    *,
    repo_root: Path | None = None,
    create: bool = False,
    mode: int = 0o700,
) -> Path:
    if not isinstance(path, Path):
        raise EvidenceStorageError("path must be a pathlib.Path")
    if not path.is_absolute():
        raise EvidenceStorageError("Evidence directory must be an absolute path")
    _require_posix_hardened()
    _reject_symlink_path(path)
    resolved = path.resolve(strict=False)
    _reject_symlink_path(resolved)
    if repo_root is not None:
        repo_resolved = repo_root.resolve()
        try:
            resolved.relative_to(repo_resolved)
        except ValueError:
            pass
        else:
            raise EvidenceStorageError("Evidence directory must be outside the repository")
    if create:
        if resolved.exists():
            _validate_dir_stat(resolved, mode=mode)
        else:
            # Create with restrictive mode; do not follow symlinks by pre-checking components.
            try:
                resolved.mkdir(parents=True, exist_ok=False, mode=mode)
            except FileExistsError:
                pass
            except OSError as exc:
                raise EvidenceStorageError(f"Unable to create evidence directory: {exc}") from exc
            try:
                os.chmod(resolved, mode)
            except OSError as exc:
                raise EvidenceStorageError(f"Unable to set directory permissions: {exc}") from exc
            _fsync_dir(resolved.parent)
    if resolved.exists():
        _validate_dir_stat(resolved, mode=mode)
    return resolved


def ensure_safe_child_path(root: Path, child: str | Path) -> Path:
    root_resolved = root.resolve(strict=True)
    _validate_dir_stat(root_resolved, mode=0o700)
    child_path = Path(child)
    if child_path.is_absolute():
        raise EvidenceStorageError("Child path must be relative to the evidence root")
    if not child_path.parts:
        raise EvidenceStorageError("Child path must not be empty")
    if any(part in {"..", ""} for part in child_path.parts):
        raise EvidenceStorageError("Path traversal components are not allowed")
    candidate = root_resolved / child_path
    _reject_symlink_path(candidate)
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise EvidenceStorageError("Resolved path escapes the evidence root") from exc
    _reject_symlink_path(resolved)
    return resolved


def _safe_tmp_path(target: Path) -> Path:
    token = secrets.token_hex(8)
    return target.with_name(f".{target.name}.{os.getpid()}.{token}.tmp")


def _open_parent_dir(path: Path) -> int:
    parent = path.parent
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(parent, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise EvidenceStorageError(f"Parent is not a directory: {parent}")
        return fd
    except Exception:
        os.close(fd)
        raise


def _verify_fd_path(fd: int, expected: Path) -> None:
    # Best-effort verification on Linux: /proc/self/fd/<fd> resolves to file.
    proc = Path(f"/proc/self/fd/{fd}")
    if proc.exists():
        try:
            actual = proc.resolve(strict=True)
            expected_resolved = expected.resolve(strict=False)
            if actual != expected_resolved:
                raise EvidenceStorageError("File descriptor path verification failed")
        except EvidenceStorageError:
            raise
        except Exception as exc:
            # Fail closed for hardened writes if we cannot verify.
            raise EvidenceStorageError("Unable to verify file descriptor path") from exc


def _write_fd_atomically(
    path: Path,
    data: str,
    *,
    file_mode: int,
    overwrite: bool,
) -> None:
    _require_posix_hardened()
    _reject_symlink_path(path.parent)
    _assert_not_symlink(path.parent, "parent directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_path(path.parent)
    _validate_dir_stat(path.parent, mode=0o700)

    if _lexists(path):
        if path.is_symlink():
            raise EvidenceStorageError("Refusing to write through symlink")
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode):
            raise EvidenceStorageError(f"Target is not a regular file: {path}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise EvidenceStorageError(f"Target has unexpected owner: {path}")
        if st.st_nlink > 1:
            raise EvidenceStorageError(f"Refusing to write hard-linked target: {path}")
        if not overwrite:
            raise EvidenceStorageError(f"Refusing to overwrite existing artifact: {path}")

    tmp = _safe_tmp_path(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(tmp, flags, file_mode)
    try:
        _verify_fd_path(fd, tmp)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = -1  # fd now owned by file object
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            try:
                st = os.fstat(f.fileno())
            except OSError as exc:
                raise EvidenceStorageError(f"Unable to stat temp file: {tmp}") from exc
            if not stat.S_ISREG(st.st_mode):
                raise EvidenceStorageError("Temporary file is not a regular file")
            if stat.S_IMODE(st.st_mode) & 0o077:
                os.fchmod(f.fileno(), file_mode)
        if overwrite:
            os.replace(tmp, path)
            published = path
        else:
            # Atomic no-overwrite: link fails with EEXIST if target exists.
            try:
                os.link(tmp, path)
            except FileExistsError as exc:
                raise EvidenceStorageError(
                    f"Refusing to overwrite existing artifact: {path}"
                ) from exc
            published = path
            try:
                tmp.unlink()
            except OSError:
                pass
        st = os.lstat(published)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise EvidenceStorageError(f"Published artifact has unsafe type: {published}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise EvidenceStorageError(f"Published artifact has unexpected owner: {published}")
        if stat.S_IMODE(st.st_mode) & 0o077:
            raise EvidenceStorageError(f"Published artifact permissions are unsafe: {published}")
        try:
            _fsync_dir(published.parent)
        except Exception as exc:
            raise EvidenceStorageError(
                f"Artifact published but directory fsync failed; durability uncertain: {published}"
            ) from exc
    except Exception:
        if fd != -1:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json_safe(
    path: Path,
    payload: dict[str, Any],
    *,
    file_mode: int = 0o600,
    overwrite: bool = True,
) -> None:
    data = json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
    _write_fd_atomically(path, data, file_mode=file_mode, overwrite=overwrite)


def atomic_write_text_safe(
    path: Path,
    text: str,
    *,
    file_mode: int = 0o600,
    overwrite: bool = True,
) -> None:
    if not isinstance(text, str):
        raise EvidenceStorageError("text must be a string")
    _write_fd_atomically(path, text, file_mode=file_mode, overwrite=overwrite)


def atomic_write_json_immutable(
    path: Path, payload: dict[str, Any], *, file_mode: int = 0o600
) -> None:
    atomic_write_json_safe(path, payload, file_mode=file_mode, overwrite=False)


def atomic_write_text_immutable(path: Path, text: str, *, file_mode: int = 0o600) -> None:
    atomic_write_text_safe(path, text, file_mode=file_mode, overwrite=False)


def append_jsonl_safe(path: Path, payload: dict[str, Any], *, file_mode: int = 0o600) -> None:
    """Append a JSON line with fsync. Caller should hold an external lock for concurrency."""
    _require_posix_hardened()
    _reject_symlink_path(path.parent)
    _assert_not_symlink(path.parent, "parent directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_path(path.parent)
    _validate_dir_stat(path.parent, mode=0o700)
    if _lexists(path) and path.is_symlink():
        raise EvidenceStorageError("Refusing to append through symlink")
    if path.exists():
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode):
            raise EvidenceStorageError(f"Ledger target is not a regular file: {path}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise EvidenceStorageError(f"Ledger target has unexpected owner: {path}")
        if st.st_nlink > 1:
            raise EvidenceStorageError(f"Refusing to append to hard-linked target: {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, file_mode)
    try:
        _verify_fd_path(fd, path)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise EvidenceStorageError(f"Ledger target is not a regular file: {path}")
        if st.st_nlink > 1:
            raise EvidenceStorageError(f"Refusing to append to hard-linked target: {path}")
        line = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        try:
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                fd = -1
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
        except Exception as exc:
            raise EvidenceStorageError(
                f"Append write/fsync failed; durability uncertain: {path}"
            ) from exc
        try:
            _fsync_dir(path.parent)
        except Exception as exc:
            raise EvidenceStorageError(
                f"Append written but directory fsync failed; durability uncertain: {path}"
            ) from exc
    except Exception:
        if fd != -1:
            try:
                os.close(fd)
            except OSError:
                pass
        raise


@contextmanager
def advisory_file_lock(lock_path: Path, *, exclusive: bool = True) -> Iterator[None]:
    """POSIX advisory flock. Kernel-managed; file existence is not proof of lock."""
    _require_posix_hardened()
    _assert_not_symlink(lock_path.parent, "parent directory")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    _validate_dir_stat(lock_path.parent, mode=0o700)
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(lock_path, flags, 0o600)
    try:
        import fcntl

        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(fd, mode)
        yield
    finally:
        try:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
