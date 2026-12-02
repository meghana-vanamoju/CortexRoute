"""External evidence storage safeguards for Stage 4B research.

This module enforces private-by-default storage boundaries. It does not
make a path safe merely because it is outside the repository.
"""

from __future__ import annotations

import json
import os
import re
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


def _reject_symlink_path(path: Path) -> None:
    # Reject any symlink in existing path components.
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        if current.exists() and current.is_symlink():
            raise EvidenceStorageError(f"Symlinked path component is not allowed: {current}")


def validate_safe_artifact_id(value: str, field: str = "artifact_id") -> str:
    if not isinstance(value, str) or not SAFE_ARTIFACT_ID.fullmatch(value.strip()):
        raise EvidenceStorageError(f"{field} is not a safe artifact identifier")
    return value.strip()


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
    _reject_symlink_path(path)
    resolved = path.resolve(strict=False)
    if repo_root is not None:
        repo_resolved = repo_root.resolve()
        try:
            resolved.relative_to(repo_resolved)
        except ValueError:
            pass
        else:
            raise EvidenceStorageError("Evidence directory must be outside the repository")
    if create:
        resolved.mkdir(parents=True, exist_ok=False) if not resolved.exists() else None
    if resolved.exists() and resolved.is_symlink():
        raise EvidenceStorageError("Evidence directory must not be a symlink")
    if resolved.exists() and not resolved.is_dir():
        raise EvidenceStorageError("Evidence path exists but is not a directory")
    if resolved.exists():
        try:
            os.chmod(resolved, mode)
        except OSError as exc:
            raise EvidenceStorageError(f"Unable to set directory permissions: {exc}") from exc
    return resolved


def ensure_safe_child_path(root: Path, child: str | Path) -> Path:
    root_resolved = root.resolve(strict=True)
    child_path = Path(child)
    if child_path.is_absolute():
        raise EvidenceStorageError("Child path must be relative to the evidence root")
    if any(part in {"..", ""} for part in child_path.parts):
        raise EvidenceStorageError("Path traversal components are not allowed")
    candidate = root_resolved / child_path
    _reject_symlink_path(candidate)
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise EvidenceStorageError("Resolved path escapes the evidence root") from exc
    return resolved


def atomic_write_json_safe(
    path: Path,
    payload: dict[str, Any],
    *,
    file_mode: int = 0o600,
) -> None:
    if path.exists() and path.is_symlink():
        raise EvidenceStorageError("Refusing to write through symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, file_mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        os.chmod(path, file_mode)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_text_safe(path: Path, text: str, *, file_mode: int = 0o600) -> None:
    if not isinstance(text, str):
        raise EvidenceStorageError("text must be a string")
    if path.exists() and path.is_symlink():
        raise EvidenceStorageError("Refusing to write through symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, file_mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        os.chmod(path, file_mode)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
