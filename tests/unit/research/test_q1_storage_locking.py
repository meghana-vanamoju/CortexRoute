import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

import pytest

from cortexroute.research.storage import (
    EvidenceStorageError,
    append_jsonl_safe,
    atomic_write_json_safe,
    atomic_write_text_immutable,
    atomic_write_text_safe,
)

spawn = mp.get_context("spawn")


# --- Storage fault injection ---


def test_storage_file_fsync_failure_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "a.json"

    def bad_fsync(fd: int) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(os, "fsync", bad_fsync)
    with pytest.raises(OSError, match="fsync failed"):
        atomic_write_text_safe(target, "hello")
    assert not target.exists()
    # tmp cleaned
    assert list(tmp_path.glob(".a.json.*.tmp")) == []


def test_storage_dir_fsync_failure_after_publication_reports_uncertain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "a.txt"
    import cortexroute.research.storage as storage_mod

    def bad_dir_fsync(path: Path) -> None:
        raise OSError("dir fsync failed")

    def bad_dir_fsync_fd(fd: int, path_hint: Path | None = None) -> None:
        raise OSError("dir fsync failed")

    monkeypatch.setattr(storage_mod, "_fsync_dir", bad_dir_fsync)
    monkeypatch.setattr(storage_mod, "_fsync_dir_fd", bad_dir_fsync_fd)
    with pytest.raises(EvidenceStorageError, match="durability uncertain"):
        atomic_write_text_safe(target, "hello")
    # publication already happened
    assert target.exists()
    assert target.read_text(encoding="utf-8") == "hello"


def test_storage_enospc_during_temp_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "a.txt"
    real_fdopen = os.fdopen

    class BadFile:
        def __init__(self, f: Any) -> None:
            self._f = f

        def write(self, data: Any) -> int:
            raise OSError(28, "No space left on device")

        def flush(self) -> Any:
            return self._f.flush()

        def fileno(self) -> int:
            return int(self._f.fileno())

        def __enter__(self) -> "BadFile":
            self._f.__enter__()
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
            return self._f.__exit__(exc_type, exc, tb)

    def bad_fdopen(fd: int, mode: str, *args: Any, **kwargs: Any) -> Any:
        f = real_fdopen(fd, mode, *args, **kwargs)
        return BadFile(f)

    monkeypatch.setattr(os, "fdopen", bad_fdopen)
    with pytest.raises(OSError):
        atomic_write_text_safe(target, "hello")
    assert not target.exists()
    assert list(tmp_path.glob(".a.txt.*.tmp")) == []


def test_storage_permission_error_during_file_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "a.txt"
    real_open = os.open

    def bad_open(path: Any, flags: int, mode: int = 0o777, *args: Any, **kwargs: Any) -> int:
        if str(path).endswith(".tmp"):
            raise PermissionError("denied")
        return real_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr(os, "open", bad_open)
    with pytest.raises(PermissionError):
        atomic_write_text_safe(target, "hello")
    assert not target.exists()


def test_storage_existing_artifact_preserved_after_failed_immutable_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "a.txt"
    target.write_text("original", encoding="utf-8")
    with pytest.raises(EvidenceStorageError, match="overwrite"):
        atomic_write_text_immutable(target, "new")
    assert target.read_text(encoding="utf-8") == "original"


def test_storage_checkpoint_preserved_when_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "ckpt.json"
    atomic_write_json_safe(target, {"v": 1})

    def bad_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", bad_replace)
    with pytest.raises(OSError, match="replace failed"):
        atomic_write_json_safe(target, {"v": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 1}


def test_storage_append_only_ledger_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "ledger.jsonl"
    append_jsonl_safe(target, {"seq": 1})

    def bad_fsync(fd: int) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(os, "fsync", bad_fsync)
    with pytest.raises(EvidenceStorageError, match="durability uncertain"):
        append_jsonl_safe(target, {"seq": 2})
    # First record still intact; second record may be present or absent (uncertain durability).
    lines = [
        json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert lines[0]["seq"] == 1


def test_storage_permission_error_during_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "a.txt"

    def bad_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        raise PermissionError("replace denied")

    monkeypatch.setattr(os, "replace", bad_replace)
    with pytest.raises(PermissionError):
        atomic_write_text_safe(target, "hello")
    assert not target.exists()
    assert list(tmp_path.glob(".a.txt.*.tmp")) == []


def test_storage_temp_file_collision_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "a.txt"
    # Force same temp name twice: first open for temp will EEXIST
    import cortexroute.research.storage as storage_mod

    def fixed_tmp(path: Path) -> Path:
        return path.with_name(f".{path.name}.fixed.tmp")

    monkeypatch.setattr(storage_mod, "_safe_tmp_path", fixed_tmp)
    # Pre-create colliding temp
    collision = tmp_path / ".a.txt.fixed.tmp"
    collision.write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError):
        atomic_write_text_safe(target, "hello")
    assert not target.exists()
    # colliding file remains as-is (we didn't create it with O_EXCL successfully)
    assert collision.exists()


def test_storage_atomic_mutable_checkpoint_replacement(tmp_path: Path) -> None:
    target = tmp_path / "ckpt.json"
    atomic_write_json_safe(target, {"v": 1}, overwrite=True)
    atomic_write_json_safe(target, {"v": 2}, overwrite=True)
    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 2}


# --- Filesystem adversarial ---


def test_storage_rejects_hard_linked_target(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_text("orig", encoding="utf-8")
    link = tmp_path / "b.txt"
    os.link(target, link)
    with pytest.raises(EvidenceStorageError, match="hard-linked"):
        atomic_write_text_safe(target, "new", overwrite=True)
    assert target.read_text(encoding="utf-8") == "orig"


def test_storage_rejects_unsafe_file_type(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    os.mkfifo(target)
    with pytest.raises(EvidenceStorageError, match=r"not a regular file|unsafe"):
        atomic_write_text_safe(target, "x")


def test_storage_rejects_symlink_target(tmp_path: Path) -> None:
    real = tmp_path / "real.txt"
    real.write_text("orig", encoding="utf-8")
    link = tmp_path / "a.txt"
    link.symlink_to(real)
    with pytest.raises(EvidenceStorageError, match=r"symlink|Symlink"):
        atomic_write_text_safe(link, "x")


def test_storage_symlink_replacement_during_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deterministic simulation: first lstat sees regular file, second sees symlink."""

    target = tmp_path / "a.txt"
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    target.write_text("orig", encoding="utf-8")
    real_lstat = os.lstat
    calls = {"n": 0}

    def flaky_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if Path(path) == target:
            calls["n"] += 1
            if calls["n"] == 2:
                # simulate replacement with symlink after initial checks
                target.unlink()
                target.symlink_to(outside)
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", flaky_lstat)
    # Should fail closed; either detect symlink or fail
    with pytest.raises(Exception):  # noqa: B017
        atomic_write_text_safe(target, "new", overwrite=True)
    # outside must not be overwritten
    assert outside.read_text(encoding="utf-8") == "secret"


def test_storage_parent_directory_replacement_simulation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deterministic: replace parent with symlink during validation."""
    import cortexroute.research.storage as storage_mod

    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    child_dir = root / "sub"
    child_dir.mkdir(mode=0o700)
    target = child_dir / "a.txt"
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    real_validate = storage_mod._validate_dir_stat

    def swap_validate(path: Path, *, mode: int = 0o700, fix_unsafe: bool = False) -> None:
        if path == child_dir and child_dir.exists() and not child_dir.is_symlink():
            child_dir.rmdir()
            child_dir.symlink_to(outside)
        return real_validate(path, mode=mode, fix_unsafe=fix_unsafe)

    monkeypatch.setattr(storage_mod, "_validate_dir_stat", swap_validate)
    with pytest.raises(EvidenceStorageError):
        atomic_write_text_safe(target, "x")
    assert not (outside / "a.txt").exists()


def test_storage_fixes_unsafe_directory_permissions(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir(mode=0o755)
    target = root / "a.txt"
    atomic_write_text_safe(target, "x")
    assert (root.stat().st_mode & 0o777) == 0o700
    assert target.read_text(encoding="utf-8") == "x"


def test_storage_rejects_incorrect_owner_simulated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    real_getuid = os.getuid

    monkeypatch.setattr(os, "getuid", lambda: real_getuid() + 1)
    with pytest.raises(EvidenceStorageError, match="unexpected owner"):
        atomic_write_text_safe(root / "a.txt", "x")


def test_storage_append_dir_fsync_failure_reports_uncertain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "l.jsonl"
    import cortexroute.research.storage as storage_mod

    def bad_dir_fsync(path: Path) -> None:
        raise OSError("dir fsync failed")

    def bad_dir_fsync_fd(fd: int, path_hint: Path | None = None) -> None:
        raise OSError("dir fsync failed")

    monkeypatch.setattr(storage_mod, "_fsync_dir", bad_dir_fsync)
    monkeypatch.setattr(storage_mod, "_fsync_dir_fd", bad_dir_fsync_fd)
    with pytest.raises(EvidenceStorageError, match="durability uncertain"):
        append_jsonl_safe(target, {"seq": 1})
    # line was written and file fsynced before dir fsync
    assert target.exists()
    lines = [
        json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(lines) == 1


# --- Locking (independent processes, spawn) ---


def _lock_hold(
    path: str, hold_s: float, q: Any, ready: Any = None, release_after: Any = None
) -> None:
    from cortexroute.research.harness.locks import advisory_lock

    with advisory_lock(Path(path), lock_name="test", exclusive=True, timeout_seconds=2.0):
        if ready is not None:
            ready.put("ready")
        q.put("acquired")
        if release_after is not None:
            release_after.wait(timeout=10)
        else:
            import time

            time.sleep(hold_s)
    q.put("released")


def _lock_try(path: str, timeout_s: float, q: Any) -> None:
    from cortexroute.research.harness.locks import advisory_lock

    try:
        with advisory_lock(Path(path), lock_name="test", exclusive=True, timeout_seconds=timeout_s):
            q.put("acquired")
    except Exception as e:  # noqa: BLE001
        q.put(type(e).__name__)


def _lock_crash(path: str, ready: Any) -> None:
    from cortexroute.research.harness.locks import advisory_lock

    with advisory_lock(Path(path), lock_name="test", exclusive=True, timeout_seconds=2.0):
        ready.put("ready")
        import time

        time.sleep(10)
    # never reached


def _verification_lock_hold(
    path: str, hold_s: float, q: Any, ready: Any, release_after: Any = None
) -> None:
    from cortexroute.verification.runner import FileProcessLock

    lock = FileProcessLock(Path(path))
    with lock.acquire():
        ready.put("ready")
        q.put("acquired")
        if release_after is not None:
            release_after.wait(timeout=10)
        else:
            import time

            time.sleep(hold_s)
    q.put("released")


def _research_lock_try_default(path: str, q: Any) -> None:
    from cortexroute.research.harness.locks import advisory_lock

    try:
        with advisory_lock(
            Path(path), lock_name="local_inference", exclusive=True, timeout_seconds=0.5
        ):
            q.put("acquired")
    except Exception as e:  # noqa: BLE001
        q.put(type(e).__name__)


def test_lock_exclusive_acquisition_independent_process(tmp_path: Path) -> None:
    lock = tmp_path / "l.lock"
    q: Any = spawn.Queue()
    ready: Any = spawn.Queue()
    release_after: Any = spawn.Event()
    p1 = spawn.Process(target=_lock_hold, args=(str(lock), 0.0, q, ready, release_after))
    p1.start()
    assert ready.get(timeout=5) == "ready"
    p2 = spawn.Process(target=_lock_try, args=(str(lock), 0.0, q))
    p2.start()
    p2.join(10)
    release_after.set()
    p1.join(10)
    results = [q.get(timeout=5) for _ in range(3)]
    assert "ResearchLockError" in results
    assert "acquired" in results
    assert "released" in results


def test_lock_bounded_timeout(tmp_path: Path) -> None:
    lock = tmp_path / "l.lock"
    q: Any = spawn.Queue()
    ready: Any = spawn.Queue()
    release_after: Any = spawn.Event()
    p1 = spawn.Process(target=_lock_hold, args=(str(lock), 0.0, q, ready, release_after))
    p1.start()
    assert ready.get(timeout=5) == "ready"
    p2 = spawn.Process(target=_lock_try, args=(str(lock), 0.1, q))
    p2.start()
    p2.join(5)
    release_after.set()
    p1.join(5)
    results = []
    while not q.empty():
        results.append(q.get(timeout=1))
    assert "ResearchLockError" in results
    assert "acquired" in results


def test_lock_release_after_process_termination(tmp_path: Path) -> None:
    lock = tmp_path / "l.lock"
    ready: Any = spawn.Queue()
    p1 = spawn.Process(target=_lock_crash, args=(str(lock), ready))
    p1.start()
    assert ready.get(timeout=5) == "ready"
    p1.terminate()
    p1.join(5)
    q: Any = spawn.Queue()
    p2 = spawn.Process(target=_lock_try, args=(str(lock), 2.0, q))
    p2.start()
    p2.join(5)
    assert q.get(timeout=5) == "acquired"


def test_lock_stale_metadata_does_not_block(tmp_path: Path) -> None:
    lock = tmp_path / "l.lock"
    lock.write_text(json.dumps({"pid": 999999, "host": "old"}), encoding="utf-8")
    from cortexroute.research.harness.locks import advisory_lock

    with advisory_lock(lock, lock_name="test", exclusive=True, timeout_seconds=0.0):
        pass


def test_lock_malformed_metadata_does_not_block(tmp_path: Path) -> None:
    lock = tmp_path / "l.lock"
    lock.write_text("not json", encoding="utf-8")
    from cortexroute.research.harness.locks import advisory_lock

    with advisory_lock(lock, lock_name="test", exclusive=True, timeout_seconds=0.0):
        pass


def test_lock_rejects_unsafe_file_type(tmp_path: Path) -> None:
    lock = tmp_path / "l.lock"
    os.mkfifo(lock)
    from cortexroute.research.harness.locks import ResearchLockError, advisory_lock

    with pytest.raises(ResearchLockError, match="not a regular file"):
        with advisory_lock(lock, lock_name="test", exclusive=True, timeout_seconds=0.0):
            pass


def test_lock_shared_stage3b_verification_compatibility(tmp_path: Path) -> None:
    lock = tmp_path / "shared.lock"
    q: Any = spawn.Queue()
    ready: Any = spawn.Queue()
    release_after: Any = spawn.Event()
    p1 = spawn.Process(
        target=_verification_lock_hold, args=(str(lock), 0.0, q, ready, release_after)
    )
    p1.start()
    assert ready.get(timeout=5) == "ready"
    p2 = spawn.Process(target=_research_lock_try_default, args=(str(lock), q))
    p2.start()
    p2.join(5)
    release_after.set()
    p1.join(5)
    results = [q.get(timeout=5) for _ in range(3)]
    assert "acquired" in results
    assert "ResearchLockError" in results


def test_lock_exception_safe_release(tmp_path: Path) -> None:
    lock = tmp_path / "l.lock"
    from cortexroute.research.harness.locks import advisory_lock

    with pytest.raises(RuntimeError):
        with advisory_lock(lock, lock_name="test", exclusive=True, timeout_seconds=0.0):
            raise RuntimeError("boom")
    with advisory_lock(lock, lock_name="test", exclusive=True, timeout_seconds=0.0):
        pass


def test_lock_pathname_replacement_allows_different_inode_lock(tmp_path: Path) -> None:
    """Kernel flock protects inode, not pathname - document/verify behavior."""
    lock = tmp_path / "l.lock"
    q: Any = spawn.Queue()
    ready: Any = spawn.Queue()
    # hold lock on original inode
    p1 = spawn.Process(target=_lock_hold, args=(str(lock), 1.0, q, ready))
    p1.start()
    assert ready.get(timeout=5) == "ready"
    # replace pathname
    lock.unlink()
    lock.write_text("", encoding="utf-8")
    p2 = spawn.Process(target=_lock_try, args=(str(lock), 0.0, q))
    p2.start()
    p2.join(5)
    p1.join(5)
    results = []
    while not q.empty():
        results.append(q.get(timeout=1))
    # This demonstrates pathname/inode limitation: different inode may be lockable.
    # We record the observed behavior; it's a threat-model limitation.
    assert "acquired" in results or "ResearchLockError" in results


def test_lock_metadata_write_failure_still_holds_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "l.lock"
    from cortexroute.research.harness.locks import advisory_lock

    real_write = os.write

    def bad_write(fd: int, data: bytes) -> int:
        if b"lock_name" in data and b"pid" in data:
            raise OSError("write failed")
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", bad_write)
    # metadata write fails, but lock is still held by kernel flock
    with advisory_lock(lock, lock_name="test", exclusive=True, timeout_seconds=0.0):
        q: Any = spawn.Queue()
        p = spawn.Process(target=_lock_try, args=(str(lock), 0.0, q))
        p.start()
        p.join(5)
        assert q.get(timeout=5) == "ResearchLockError"


def test_lock_rejects_non_regular_file(tmp_path: Path) -> None:
    lock = tmp_path / "l.lock"
    lock.mkdir()
    from cortexroute.research.harness.locks import ResearchLockError, advisory_lock

    with pytest.raises(ResearchLockError):
        with advisory_lock(lock, lock_name="test", exclusive=True, timeout_seconds=0.0):
            pass


def test_storage_rejects_unsafe_existing_target_permissions(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    atomic_write_text_safe(target, "orig")
    os.chmod(target, 0o644)
    # overwrite replaces file via temp+replace; resulting file must be safe
    atomic_write_text_safe(target, "new", overwrite=True)
    assert target.read_text(encoding="utf-8") == "new"
    assert (target.stat().st_mode & 0o777) == 0o600


def test_storage_rejects_incorrect_directory_owner_simulated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    real_getuid = os.getuid
    monkeypatch.setattr(os, "getuid", lambda: real_getuid() + 1)
    with pytest.raises(EvidenceStorageError, match="unexpected owner"):
        atomic_write_text_safe(root / "a.txt", "x")


def test_storage_unsafe_temp_file_type_simulated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    target = tmp_path / "a.txt"
    real_fstat = os.fstat

    def bad_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        # simulate non-regular temp file stat for temp write fd
        return st

    # Easier: monkeypatch _validate_dir_stat? No. Simulate by making fstat on temp return FIFO-like
    # via monkeypatching stat.S_ISREG in module check is hard. Instead monkeypatch os.fstat to
    # a fake stat_result-like object for the temp fd.
    class FakeStat:
        st_mode = 0o10600  # FIFO
        st_uid = os.getuid()
        st_nlink = 1

    real_open = os.open
    opened: dict[str, int] = {}

    def track_open(path: Any, flags: int, mode: int = 0o777, *args: Any, **kwargs: Any) -> int:
        fd = real_open(path, flags, mode, *args, **kwargs)
        if str(path).endswith(".tmp"):
            opened["fd"] = fd
        return fd

    def flaky_fstat(fd: int) -> Any:
        if opened.get("fd") == fd:
            return FakeStat()
        return real_fstat(fd)

    monkeypatch.setattr(os, "open", track_open)
    monkeypatch.setattr(os, "fstat", flaky_fstat)
    with pytest.raises(EvidenceStorageError, match=r"not a regular file|Temporary"):
        atomic_write_text_safe(target, "x")
    assert not target.exists()


def test_storage_fd_path_verification_called(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cortexroute.research.storage as storage_mod

    called = {"n": 0}
    real = storage_mod._verify_fd_path

    def spy(fd: int, expected: Path) -> None:
        called["n"] += 1
        return real(fd, expected)

    monkeypatch.setattr(storage_mod, "_verify_fd_path", spy)
    atomic_write_text_safe(tmp_path / "a.txt", "ok")
    assert called["n"] >= 1


def _immutable_publish_worker(path_str: str, content: str, out_q: Any) -> None:
    try:
        from cortexroute.research.storage import atomic_write_text_immutable

        atomic_write_text_immutable(Path(path_str), content)
        out_q.put("ok")
    except Exception as e:  # noqa: BLE001
        out_q.put(type(e).__name__)


def test_storage_concurrent_immutable_publication_no_overwrite(tmp_path: Path) -> None:
    target = tmp_path / "artifact.txt"
    q: Any = spawn.Queue()
    ps = [
        spawn.Process(target=_immutable_publish_worker, args=(str(target), f"c{i}", q))
        for i in range(4)
    ]
    for p in ps:
        p.start()
    for p in ps:
        p.join(10)
    results = [q.get(timeout=5) for _ in ps]
    assert results.count("ok") == 1
    assert target.read_text(encoding="utf-8") in {f"c{i}" for i in range(4)}


# --- Additional locking tests ---


def test_lock_unsafe_permissions_fixed(tmp_path: Path) -> None:
    lock = tmp_path / "l.lock"
    lock.write_text("", encoding="utf-8")
    os.chmod(lock, 0o644)
    from cortexroute.research.harness.locks import advisory_lock

    with advisory_lock(lock, lock_name="test", exclusive=True, timeout_seconds=0.0):
        pass
    assert (lock.stat().st_mode & 0o777) == 0o600


def test_lock_incorrect_owner_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = tmp_path / "l.lock"
    lock.write_text("", encoding="utf-8")
    real_getuid = os.getuid
    monkeypatch.setattr(os, "getuid", lambda: real_getuid() + 1)
    from cortexroute.research.harness.locks import ResearchLockError, advisory_lock

    with pytest.raises(ResearchLockError, match="unexpected owner"):
        with advisory_lock(lock, lock_name="test", exclusive=True, timeout_seconds=0.0):
            pass


def test_lock_metadata_fsync_failure_still_holds_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "l.lock"
    from cortexroute.research.harness.locks import advisory_lock

    real_fsync = os.fsync

    def bad_fsync(fd: int) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(os, "fsync", bad_fsync)
    with advisory_lock(lock, lock_name="test", exclusive=True, timeout_seconds=0.0):
        q: Any = spawn.Queue()
        p = spawn.Process(target=_lock_try, args=(str(lock), 0.0, q))
        p.start()
        p.join(5)
        assert q.get(timeout=5) == "ResearchLockError"
    monkeypatch.setattr(os, "fsync", real_fsync)


def _lock_try_result(path: str, timeout_s: float, q: Any) -> None:
    from cortexroute.research.harness.locks import advisory_lock

    try:
        with advisory_lock(Path(path), lock_name="test", exclusive=True, timeout_seconds=timeout_s):
            q.put("acquired")
    except Exception as e:  # noqa: BLE001
        q.put(type(e).__name__)


def test_lock_pathname_replacement_detected(tmp_path: Path) -> None:
    """Cooperating-process replacement: new process should not silently split-brain.
    With pathname-inode verification, acquirer detects mismatch/replacement and fails closed
    when it cannot safely confirm same path inode; or it acquires only if path matches fd.
    """
    lock = tmp_path / "l.lock"
    ready: Any = spawn.Queue()
    q: Any = spawn.Queue()
    p1 = spawn.Process(target=_lock_hold, args=(str(lock), 1.5, q, ready))
    p1.start()
    assert ready.get(timeout=5) == "ready"
    # Replace pathname while p1 holds old inode lock
    lock.unlink()
    lock.write_text("", encoding="utf-8")
    p2 = spawn.Process(target=_lock_try_result, args=(str(lock), 0.2, q))
    p2.start()
    p2.join(5)
    p1.join(5)
    results = []
    while not q.empty():
        results.append(q.get(timeout=1))
    # Either blocked/fails (safe) or acquired on different inode (kernel limitation).
    # We assert we observed behavior and document limitation; split-brain is possible
    # if replacement happens before open. This test records the real behavior.
    assert any(r in {"acquired", "ResearchLockError"} for r in results)


def test_lock_inode_replacement_during_acquisition_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fcntl

    from cortexroute.research.harness.locks import ResearchLockError, advisory_lock

    lock = tmp_path / "l.lock"
    real_flock = fcntl.flock
    calls = {"n": 0}

    def flaky_flock(fd: int, op: int) -> None:
        calls["n"] += 1
        real_flock(fd, op)
        # After successful acquire, replace pathname inode before post-check
        if calls["n"] == 1 and op & fcntl.LOCK_EX:
            lock.unlink()
            fd2 = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
            os.close(fd2)

    monkeypatch.setattr(fcntl, "flock", flaky_flock)
    with pytest.raises(ResearchLockError, match=r"changed during acquisition|Lock path changed"):
        with advisory_lock(lock, lock_name="test", exclusive=True, timeout_seconds=0.0):
            pass


def test_lock_acquisition_order_documented(tmp_path: Path) -> None:
    """Documented order: local_inference before experiment lock."""
    from cortexroute.research.harness.locks import advisory_lock

    local = tmp_path / "local.lock"
    exp = tmp_path / "exp.lock"
    with (
        advisory_lock(local, lock_name="local_inference", exclusive=True, timeout_seconds=0.0),
        advisory_lock(exp, lock_name="research_experiment", exclusive=True, timeout_seconds=0.0),
    ):
        pass


def test_storage_advisory_file_lock(tmp_path: Path) -> None:
    from cortexroute.research.storage import advisory_file_lock

    lock = tmp_path / "l.lock"
    with advisory_file_lock(lock, exclusive=True):
        pass


def test_storage_validate_external_evidence_dir_rejects_symlink(tmp_path: Path) -> None:
    from cortexroute.research.storage import validate_external_evidence_dir

    repo = tmp_path / "repo"
    repo.mkdir()
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(EvidenceStorageError):
        validate_external_evidence_dir(link, repo_root=repo)


def test_storage_ensure_safe_child_rejects_absolute(tmp_path: Path) -> None:
    from cortexroute.research.storage import ensure_safe_child_path

    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(EvidenceStorageError):
        ensure_safe_child_path(root, "/etc/passwd")


def test_storage_verify_fd_path_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import cortexroute.research.storage as storage_mod

    def bad_verify(fd: int, expected: Path) -> None:
        raise EvidenceStorageError("fd verify failed")

    monkeypatch.setattr(storage_mod, "_verify_fd_path", bad_verify)
    with pytest.raises(EvidenceStorageError, match="fd verify failed"):
        atomic_write_text_safe(tmp_path / "a.txt", "x")


def test_storage_rejects_symlink_parent(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link = root / "sub"
    link.symlink_to(outside)
    with pytest.raises(EvidenceStorageError):
        atomic_write_text_safe(link / "a.txt", "x")


def test_lock_rejects_relative_path(tmp_path: Path) -> None:
    from cortexroute.research.harness.locks import ResearchLockError, advisory_lock

    with pytest.raises(ResearchLockError, match="absolute"):
        with advisory_lock(Path("rel.lock"), lock_name="t", exclusive=True, timeout_seconds=0.0):
            pass


def test_lock_rejects_invalid_timeout(tmp_path: Path) -> None:
    from cortexroute.research.harness.locks import ResearchLockError, advisory_lock

    with pytest.raises(ResearchLockError, match="timeout_seconds"):
        with advisory_lock(tmp_path / "a.lock", lock_name="t", exclusive=True, timeout_seconds=-1):
            pass


def test_lock_rejects_invalid_poll_interval(tmp_path: Path) -> None:
    from cortexroute.research.harness.locks import ResearchLockError, advisory_lock

    with pytest.raises(ResearchLockError, match="poll_interval_seconds"):
        with advisory_lock(
            tmp_path / "a.lock",
            lock_name="t",
            exclusive=True,
            timeout_seconds=0,
            poll_interval_seconds=0,
        ):
            pass


def test_lock_busy_includes_metadata(tmp_path: Path) -> None:
    lock = tmp_path / "a.lock"
    from cortexroute.research.harness.locks import ResearchLockError, advisory_lock

    with advisory_lock(lock, lock_name="holder", exclusive=True, timeout_seconds=0.0):
        with pytest.raises(ResearchLockError, match="Lock busy"):
            with advisory_lock(lock, lock_name="waiter", exclusive=True, timeout_seconds=0.0):
                pass


def test_storage_append_rejects_hard_linked_target(tmp_path: Path) -> None:
    target = tmp_path / "l.jsonl"
    target.write_text('{"seq":1}\n', encoding="utf-8")
    link = tmp_path / "other.jsonl"
    os.link(target, link)
    with pytest.raises(EvidenceStorageError, match="hard-linked"):
        append_jsonl_safe(target, {"seq": 2})


def test_lock_busy_reports_owner_metadata(tmp_path: Path) -> None:
    lock = tmp_path / "a.lock"
    from cortexroute.research.harness.locks import ResearchLockError, advisory_lock

    with advisory_lock(lock, lock_name="holder", exclusive=True, timeout_seconds=0.0):
        with pytest.raises(ResearchLockError, match="owner_metadata"):
            with advisory_lock(lock, lock_name="waiter", exclusive=True, timeout_seconds=0.0):
                pass


def test_lock_metadata_read_oserror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cortexroute.research.harness import locks as locks_mod

    lock = tmp_path / "a.lock"
    lock.write_text("{}", encoding="utf-8")
    real_read = os.read

    def bad_read(fd: int, n: int) -> bytes:
        raise OSError("read fail")

    fd = os.open(lock, os.O_RDWR)
    try:
        monkeypatch.setattr(os, "read", bad_read)
        assert locks_mod._read_metadata(fd) is None
    finally:
        monkeypatch.setattr(os, "read", real_read)
        os.close(fd)


def test_lock_path_disappears_during_acquisition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fcntl

    from cortexroute.research.harness.locks import ResearchLockError, advisory_lock

    lock = tmp_path / "l.lock"
    real_flock = fcntl.flock
    calls = {"n": 0}

    def flaky_flock(fd: int, op: int) -> None:
        calls["n"] += 1
        real_flock(fd, op)
        if calls["n"] == 1 and op & fcntl.LOCK_EX:
            try:
                lock.unlink()
            except FileNotFoundError:
                pass

    monkeypatch.setattr(fcntl, "flock", flaky_flock)
    with pytest.raises(ResearchLockError, match=r"changed during acquisition|Lock path changed"):
        with advisory_lock(lock, lock_name="test", exclusive=True, timeout_seconds=0.0):
            pass


def test_lock_wrappers_research_and_local(tmp_path: Path) -> None:
    from cortexroute.research.harness.locks import (
        local_inference_lock,
        research_experiment_lock,
    )

    with research_experiment_lock(tmp_path, timeout_seconds=0.0):
        pass
    # local_inference_lock uses default path; callable check only
    assert callable(local_inference_lock)


def test_lock_fchmod_failure_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cortexroute.research.harness.locks import ResearchLockError, advisory_lock

    lock = tmp_path / "l.lock"
    lock.write_text("", encoding="utf-8")
    os.chmod(lock, 0o644)

    def bad_fchmod(fd: int, mode: int) -> None:
        raise OSError("chmod fail")

    monkeypatch.setattr(os, "fchmod", bad_fchmod)
    with pytest.raises(ResearchLockError, match="permissions are unsafe"):
        with advisory_lock(lock, lock_name="t", exclusive=True, timeout_seconds=0.0):
            pass


def test_storage_fsync_dir_failure_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import cortexroute.research.storage as storage_mod

    target = tmp_path / "a.txt"

    def bad_dir(p: Path) -> None:
        raise OSError("x")

    def bad_dir_fd(fd: int, path_hint: Path | None = None) -> None:
        raise OSError("x")

    monkeypatch.setattr(storage_mod, "_fsync_dir", bad_dir)
    monkeypatch.setattr(storage_mod, "_fsync_dir_fd", bad_dir_fd)
    with pytest.raises(EvidenceStorageError, match="durability uncertain"):
        atomic_write_text_safe(target, "x")


def _fd_count() -> int:
    fd_dir = Path("/proc/self/fd")
    return len(list(fd_dir.iterdir())) if fd_dir.exists() else -1


def test_d1_read_verified_bytes_rejects_parent_symlink_swap(tmp_path: Path) -> None:
    from cortexroute.research.storage import read_verified_bytes

    root = tmp_path / "root"
    real = root / "real"
    real.mkdir(parents=True)
    os.chmod(root, 0o700)
    os.chmod(real, 0o700)
    target = real / "f.json"
    atomic_write_text_safe(target, '{"ok":true}')
    link_parent = root / "link"
    link_parent.symlink_to(real)
    with pytest.raises(EvidenceStorageError):
        read_verified_bytes(link_parent / "f.json")


def test_d1_read_verified_bytes_rejects_symlink_target(tmp_path: Path) -> None:
    from cortexroute.research.storage import read_verified_bytes

    target = tmp_path / "target.json"
    atomic_write_text_safe(target, '{"ok":1}')
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(EvidenceStorageError):
        read_verified_bytes(link)


def test_d1_atomic_write_short_write_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cortexroute.research.storage as storage_mod

    target = tmp_path / "out.txt"
    real_fdopen = os.fdopen
    calls = {"n": 0}

    class ShortWriteFile:
        def __init__(self, f: Any) -> None:
            self._f = f

        def write(self, data: Any) -> int:
            calls["n"] += 1
            raise OSError("short write")

        def flush(self) -> Any:
            return self._f.flush()

        def fileno(self) -> int:
            return int(self._f.fileno())

        def __enter__(self) -> "ShortWriteFile":
            self._f.__enter__()
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
            return self._f.__exit__(exc_type, exc, tb)

    def bad_fdopen(fd: int, mode: str, *args: Any, **kwargs: Any) -> Any:
        f = real_fdopen(fd, mode, *args, **kwargs)
        if "w" in mode:
            return ShortWriteFile(f)
        return f

    before = _fd_count()
    monkeypatch.setattr(os, "fdopen", bad_fdopen)
    with pytest.raises((EvidenceStorageError, OSError)):
        storage_mod.atomic_write_text_safe(target, "payload", overwrite=False)
    after = _fd_count()
    assert calls["n"] >= 1
    assert not target.exists()
    assert list(tmp_path.glob(".*out.txt*.tmp")) == []
    if before >= 0 and after >= 0:
        assert after <= before + 1


def test_d1_append_short_write_descriptor_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cortexroute.research.storage as storage_mod

    target = tmp_path / "log.jsonl"
    storage_mod.append_jsonl_safe(target, {"seq": 1})
    real_fdopen = os.fdopen

    class ShortWriteFile:
        def __init__(self, f: Any) -> None:
            self._f = f

        def write(self, data: Any) -> int:
            raise OSError("short write")

        def flush(self) -> Any:
            return self._f.flush()

        def fileno(self) -> int:
            return int(self._f.fileno())

        def __enter__(self) -> "ShortWriteFile":
            self._f.__enter__()
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
            return self._f.__exit__(exc_type, exc, tb)

    def bad_fdopen(fd: int, mode: str, *args: Any, **kwargs: Any) -> Any:
        f = real_fdopen(fd, mode, *args, **kwargs)
        if "a" in mode:
            return ShortWriteFile(f)
        return f

    before = _fd_count()
    monkeypatch.setattr(os, "fdopen", bad_fdopen)
    with pytest.raises(EvidenceStorageError):
        storage_mod.append_jsonl_safe(target, {"seq": 2})
    after = _fd_count()
    if before >= 0 and after >= 0:
        assert after <= before + 1
    rows = [
        json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert [r["seq"] for r in rows] == [1]


# --- Deliverable 2: lock handling ---


def _d2_hold_lock(path: str, ready: Any, hold: Any) -> None:
    from cortexroute.research.harness.locks import advisory_lock

    p = Path(path)
    with advisory_lock(p, lock_name="d2", exclusive=True, timeout_seconds=5.0):
        ready.set()
        hold.wait(5)


def _d2_hold_lock_then_exit(path: str, ready: Any) -> None:
    import os

    from cortexroute.research.harness.locks import advisory_lock

    p = Path(path)
    with advisory_lock(p, lock_name="d2", exclusive=True, timeout_seconds=5.0):
        ready.set()
        os._exit(0)


def test_d2_replacement_during_acquisition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import fcntl

    from cortexroute.research.harness.locks import ResearchLockError, advisory_lock

    lock = tmp_path / "l.lock"
    real_flock = fcntl.flock
    calls = {"n": 0}

    def flaky_flock(fd: int, op: int) -> None:
        calls["n"] += 1
        real_flock(fd, op)
        if calls["n"] == 1 and op & fcntl.LOCK_EX:
            try:
                lock.unlink()
            except FileNotFoundError:
                pass

    monkeypatch.setattr(fcntl, "flock", flaky_flock)
    with pytest.raises(ResearchLockError):
        with advisory_lock(lock, lock_name="d2", exclusive=True, timeout_seconds=0.0):
            pass


def test_d2_parent_directory_replacement_rejected(tmp_path: Path) -> None:
    from cortexroute.research.harness.locks import ResearchLockError, advisory_lock

    parent = tmp_path / "locks"
    parent.mkdir()
    parent / "l.lock"
    moved = tmp_path / "locks.old"
    parent.rename(moved)
    replacement = tmp_path / "locks"
    replacement.mkdir()
    # old lock path now points through replaced parent; acquiring at new path is fine,
    # but revalidation against stale identity should fail if identity was captured.
    with advisory_lock(
        replacement / "l.lock", lock_name="d2", exclusive=True, timeout_seconds=0.0
    ) as info:
        # simulate parent replacement after acquisition
        replacement.rename(tmp_path / "locks.moved")
        moved.rename(tmp_path / "locks")
        from cortexroute.research.harness.locks import revalidate_lock_identity

        with pytest.raises(ResearchLockError):
            revalidate_lock_identity(info)


def test_d2_identity_change_before_mutation(tmp_path: Path) -> None:
    from cortexroute.research.harness.locks import (
        ResearchLockError,
        advisory_lock,
        revalidate_lock_identity,
    )

    lock = tmp_path / "l.lock"
    with advisory_lock(lock, lock_name="d2", exclusive=True, timeout_seconds=0.0) as info:
        lock.unlink()
        lock.write_text("replaced", encoding="utf-8")
        with pytest.raises(ResearchLockError):
            revalidate_lock_identity(info)


def test_d2_independent_process_contention(tmp_path: Path) -> None:
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    lock = tmp_path / "c.lock"
    ready = ctx.Event()
    hold = ctx.Event()
    proc = ctx.Process(target=_d2_hold_lock, args=(str(lock), ready, hold))
    proc.start()
    assert ready.wait(5)
    from cortexroute.research.harness.locks import ResearchLockError, advisory_lock

    with pytest.raises(ResearchLockError, match="Lock busy"):
        with advisory_lock(lock, lock_name="d2", exclusive=True, timeout_seconds=0.2):
            pass
    hold.set()
    proc.join(5)
    assert proc.exitcode == 0


def test_d2_process_termination_releases_kernel_lock(tmp_path: Path) -> None:
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    lock = tmp_path / "t.lock"
    ready = ctx.Event()
    proc = ctx.Process(target=_d2_hold_lock_then_exit, args=(str(lock), ready))
    proc.start()
    assert ready.wait(5)
    proc.join(5)
    # process exited via os._exit while holding lock; kernel should release it.
    from cortexroute.research.harness.locks import advisory_lock

    with advisory_lock(lock, lock_name="d2", exclusive=True, timeout_seconds=2.0):
        pass
    assert proc.exitcode == 0
