from pathlib import Path

import pytest

from cortexroute.research.harness.locks import ResearchLockError, advisory_lock


def test_advisory_lock_contention(tmp_path: Path) -> None:
    lock = tmp_path / "a.lock"
    with advisory_lock(lock, lock_name="t", exclusive=True, timeout_seconds=0):
        with pytest.raises(ResearchLockError, match="Lock busy"):
            with advisory_lock(lock, lock_name="t2", exclusive=True, timeout_seconds=0):
                pass


def test_advisory_lock_releases_on_exception(tmp_path: Path) -> None:
    lock = tmp_path / "a.lock"
    with pytest.raises(RuntimeError):
        with advisory_lock(lock, lock_name="t", exclusive=True, timeout_seconds=0):
            raise RuntimeError("boom")
    # should be acquirable again
    with advisory_lock(lock, lock_name="t", exclusive=True, timeout_seconds=0):
        pass
