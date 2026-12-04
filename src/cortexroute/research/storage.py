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


def _validate_dir_stat(path: Path, *, mode: int, fix_unsafe: bool = False) -> None:
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise EvidenceStorageError(f"Unable to stat directory: {path}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise EvidenceStorageError(f"Evidence directory must not be a symlink: {path}")
    if not stat.S_ISDIR(st.st_mode):
        raise EvidenceStorageError(f"Evidence path exists but is not a directory: {path}")
    if hasattr(os, "getuid"):
        try:
            if st.st_uid != os.getuid():
                raise EvidenceStorageError(f"Evidence directory has unexpected owner: {path}")
        except OSError as exc:
            raise EvidenceStorageError(f"Unable to verify directory ownership: {path}") from exc
    if stat.S_IMODE(st.st_mode) & 0o077:
        if fix_unsafe:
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
            _validate_dir_stat(resolved, mode=mode, fix_unsafe=True)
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
        _validate_dir_stat(resolved, mode=mode, fix_unsafe=bool(create))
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


def _open_verified_dir_fd(path: Path, *, mode: int = 0o700, fix_unsafe: bool = False) -> int:
    """Open a directory by component-by-component dirfd-relative traversal.

    Read-only callers must keep fix_unsafe=False so inspection does not mutate permissions.
    """
    _require_posix_hardened()
    p = Path(path)
    if not p.is_absolute():
        raise EvidenceStorageError("Directory path must be absolute")
    flags = os.O_RDONLY | os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    cur_fd = os.open("/", flags)
    try:
        st = os.fstat(cur_fd)
        if not stat.S_ISDIR(st.st_mode):
            raise EvidenceStorageError("Filesystem root is not a directory")
        parts = [part for part in p.parts if part not in {p.anchor, "/"}]
        for i, part in enumerate(parts):
            if part in {".", ".."}:
                raise EvidenceStorageError("Invalid directory traversal component")
            next_fd = os.open(part, flags, dir_fd=cur_fd)
            try:
                nst = os.fstat(next_fd)
                if not stat.S_ISDIR(nst.st_mode) or stat.S_ISLNK(nst.st_mode):
                    raise EvidenceStorageError(f"Not a directory: {path}")
                if i == len(parts) - 1:
                    if hasattr(os, "getuid") and nst.st_uid != os.getuid():
                        raise EvidenceStorageError(f"Directory has unexpected owner: {path}")
                    if stat.S_IMODE(nst.st_mode) & 0o077:
                        if fix_unsafe:
                            try:
                                os.fchmod(next_fd, mode)
                                nst = os.fstat(next_fd)
                            except OSError as exc:
                                raise EvidenceStorageError(
                                    f"Directory permissions unsafe: {path}"
                                ) from exc
                        if stat.S_IMODE(nst.st_mode) & 0o077:
                            raise EvidenceStorageError(f"Directory permissions unsafe: {path}")
            except Exception:
                os.close(next_fd)
                raise
            os.close(cur_fd)
            cur_fd = next_fd
        st = os.fstat(cur_fd)
        if not stat.S_ISDIR(st.st_mode):
            raise EvidenceStorageError(f"Not a directory: {path}")
        if not parts:
            if hasattr(os, "getuid") and st.st_uid != os.getuid():
                raise EvidenceStorageError(f"Directory has unexpected owner: {path}")
            if stat.S_IMODE(st.st_mode) & 0o077:
                if fix_unsafe:
                    try:
                        os.fchmod(cur_fd, mode)
                        st = os.fstat(cur_fd)
                    except OSError as exc:
                        raise EvidenceStorageError(f"Directory permissions unsafe: {path}") from exc
                if stat.S_IMODE(st.st_mode) & 0o077:
                    raise EvidenceStorageError(f"Directory permissions unsafe: {path}")
        return cur_fd
    except Exception:
        try:
            os.close(cur_fd)
        except OSError:
            pass
        raise


def _open_dir_nofollow(parent_fd: int, name: str, *, mode: int = 0o700) -> int:
    """Open a directory component relative to a trusted parent dir fd."""
    _require_posix_hardened()
    if not isinstance(name, str) or not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise EvidenceStorageError("Invalid directory component")
    flags = os.O_RDONLY | os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(name, flags, dir_fd=parent_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise EvidenceStorageError(f"Not a directory component: {name}")
        if stat.S_ISLNK(st.st_mode):
            raise EvidenceStorageError(f"Symlinked directory component: {name}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise EvidenceStorageError(f"Directory has unexpected owner: {name}")
        if stat.S_IMODE(st.st_mode) & 0o077:
            raise EvidenceStorageError(f"Directory permissions unsafe: {name}")
        return fd
    except Exception:
        os.close(fd)
        raise


def _open_verified_dir_path(root: Path, rel_parts: tuple[str, ...], *, mode: int = 0o700) -> int:
    """Walk from a verified root directory to a child directory, component by component."""
    root_fd = _open_verified_dir_fd(root, mode=mode)
    cur_fd = root_fd
    try:
        for part in rel_parts:
            next_fd = _open_dir_nofollow(cur_fd, part, mode=mode)
            if cur_fd != root_fd:
                os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except Exception:
        if cur_fd != root_fd:
            try:
                os.close(cur_fd)
            except OSError:
                pass
        try:
            os.close(root_fd)
        except OSError:
            pass
        raise


def read_verified_bytes(path: Path, *, expected_root: Path | None = None) -> bytes:
    """Read a regular file through verified dir-fd relative traversal.

    Rejects symlinks, hard links, non-regular files, owner mismatch, and
    unsafe permissions. This is intended for critical ledger/anchor/evidence reads.
    """
    _require_posix_hardened()
    p = Path(path)
    if expected_root is not None:
        p = ensure_safe_child_path(
            expected_root, p.relative_to(expected_root) if p.is_absolute() else p
        )
    if not p.is_absolute():
        raise EvidenceStorageError("Critical reads require an absolute path")
    _reject_symlink_path(p.parent)
    _validate_dir_stat(p.parent, mode=0o700)
    dir_fd = _open_verified_dir_fd(p.parent)
    fd = -1
    try:
        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            fd = os.open(p.name, flags, dir_fd=dir_fd)
        except OSError as exc:
            raise EvidenceStorageError(f"Unable to open file for verified read: {p}") from exc
        _verify_fd_path(fd, p)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise EvidenceStorageError(f"Not a regular file: {p}")
        if st.st_nlink > 1:
            raise EvidenceStorageError(f"Refusing to read hard-linked file: {p}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise EvidenceStorageError(f"File has unexpected owner: {p}")
        if stat.S_IMODE(st.st_mode) & 0o002:
            raise EvidenceStorageError(f"File permissions are unsafe: {p}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        data = b"".join(chunks)
        st2 = os.lstat(p)
        if not stat.S_ISREG(st2.st_mode) or st2.st_nlink > 1:
            raise EvidenceStorageError(f"File identity changed during read: {p}")
        return data
    finally:
        if fd != -1:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.close(dir_fd)
        except OSError:
            pass


def _open_parent_dir(path: Path) -> int:
    return _open_verified_dir_fd(path.parent)


def _fsync_dir_fd(fd: int, path_hint: Path | None = None) -> None:
    try:
        os.fsync(fd)
    except OSError as exc:
        hint = f": {path_hint}" if path_hint else ""
        raise EvidenceStorageError(f"Directory fsync failed{hint}") from exc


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
    _validate_dir_stat(path.parent, mode=0o700, fix_unsafe=True)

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

    dir_fd = _open_verified_dir_fd(path.parent, fix_unsafe=True)
    tmp_name = _safe_tmp_path(path).name
    target_name = path.name
    fd = -1
    tmp_created = False
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(tmp_name, flags, file_mode, dir_fd=dir_fd)
        tmp_created = True
        _verify_fd_path(fd, path.parent / tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = -1  # fd now owned by file object
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise EvidenceStorageError("Temporary file is not a regular file")
            if st.st_nlink > 1:
                raise EvidenceStorageError("Temporary file is hard-linked")
            if hasattr(os, "getuid") and st.st_uid != os.getuid():
                raise EvidenceStorageError("Temporary file has unexpected owner")
            if stat.S_IMODE(st.st_mode) & 0o077:
                os.fchmod(f.fileno(), file_mode)

        if overwrite:
            os.replace(tmp_name, target_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        else:
            try:
                os.link(tmp_name, target_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            except FileExistsError as exc:
                raise EvidenceStorageError(
                    f"Refusing to overwrite existing artifact: {path}"
                ) from exc
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass

        # Verify published file through dir_fd.
        pflags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            pflags |= os.O_NOFOLLOW
        pfd = os.open(target_name, pflags, dir_fd=dir_fd)
        try:
            pst = os.fstat(pfd)
            if not stat.S_ISREG(pst.st_mode):
                raise EvidenceStorageError(f"Published artifact has unsafe type: {path}")
            if pst.st_nlink > 1:
                raise EvidenceStorageError(f"Published artifact is hard-linked: {path}")
            if hasattr(os, "getuid") and pst.st_uid != os.getuid():
                raise EvidenceStorageError(f"Published artifact has unexpected owner: {path}")
            if stat.S_IMODE(pst.st_mode) & 0o077:
                raise EvidenceStorageError(f"Published artifact permissions are unsafe: {path}")
        finally:
            os.close(pfd)

        try:
            _fsync_dir_fd(dir_fd, path.parent)
        except Exception as exc:
            raise EvidenceStorageError(
                f"Artifact published but directory fsync failed; durability uncertain: {path}"
            ) from exc
    except Exception as exc:
        if fd != -1:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_created:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        if isinstance(exc, EvidenceStorageError):
            raise
        if isinstance(exc, OSError):
            raise
        raise EvidenceStorageError(f"Atomic write failed: {path}") from exc
    finally:
        try:
            os.close(dir_fd)
        except OSError:
            pass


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
    _validate_dir_stat(path.parent, mode=0o700, fix_unsafe=True)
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
    dir_fd = _open_verified_dir_fd(path.parent, fix_unsafe=True)
    fd = -1
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(path.name, flags, file_mode, dir_fd=dir_fd)
        _verify_fd_path(fd, path)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise EvidenceStorageError(f"Ledger target is not a regular file: {path}")
        if st.st_nlink > 1:
            raise EvidenceStorageError(f"Refusing to append to hard-linked target: {path}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise EvidenceStorageError(f"Ledger target has unexpected owner: {path}")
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
            _fsync_dir_fd(dir_fd, path.parent)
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
    finally:
        try:
            os.close(dir_fd)
        except OSError:
            pass


@contextmanager
def advisory_file_lock(lock_path: Path, *, exclusive: bool = True) -> Iterator[None]:
    """POSIX advisory flock. Kernel-managed; file existence is not proof of lock."""
    _require_posix_hardened()
    _assert_not_symlink(lock_path.parent, "parent directory")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    _validate_dir_stat(lock_path.parent, mode=0o700, fix_unsafe=True)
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
