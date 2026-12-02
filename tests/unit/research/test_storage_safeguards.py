from pathlib import Path

import pytest

from cortexroute.research.storage import (
    EvidenceStorageError,
    atomic_write_text_immutable,
    atomic_write_text_safe,
    ensure_safe_child_path,
    validate_external_evidence_dir,
    validate_safe_artifact_id,
)


def test_validate_safe_artifact_id() -> None:
    assert validate_safe_artifact_id("obs-001.json") == "obs-001.json"
    with pytest.raises(EvidenceStorageError):
        validate_safe_artifact_id("../bad")
    with pytest.raises(EvidenceStorageError):
        validate_safe_artifact_id("bad/id")


def test_validate_external_evidence_dir_outside_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "evidence"
    outside.mkdir()
    resolved = validate_external_evidence_dir(outside, repo_root=repo)
    assert resolved == outside.resolve()


def test_validate_external_evidence_dir_rejects_repo_path(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    inside = repo / "data"
    inside.mkdir(parents=True)
    with pytest.raises(EvidenceStorageError):
        validate_external_evidence_dir(inside, repo_root=repo)


def test_ensure_safe_child_path_blocks_traversal(tmp_path: Path) -> None:
    root = tmp_path / "evidence"
    root.mkdir()
    with pytest.raises(EvidenceStorageError):
        ensure_safe_child_path(root, "../escape.json")
    safe = ensure_safe_child_path(root, "responses/obs.json")
    assert str(safe).startswith(str(root.resolve()))


def test_ensure_safe_child_path_blocks_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "evidence"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link = root / "link"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(EvidenceStorageError):
        ensure_safe_child_path(root, "link/secret.json")


def test_atomic_write_text_safe_refuses_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target.txt"
    target.write_text("x", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    with pytest.raises(EvidenceStorageError):
        atomic_write_text_safe(link, "y")


def test_atomic_write_text_immutable_refuses_overwrite(tmp_path: Path) -> None:
    p = tmp_path / "artifact.json"
    atomic_write_text_immutable(p, "one")
    with pytest.raises(EvidenceStorageError, match="overwrite"):
        atomic_write_text_immutable(p, "two")


def test_atomic_write_text_safe_sets_permissions(tmp_path: Path) -> None:
    p = tmp_path / "artifact.json"
    atomic_write_text_safe(p, "ok")
    assert (p.stat().st_mode & 0o777) == 0o600
