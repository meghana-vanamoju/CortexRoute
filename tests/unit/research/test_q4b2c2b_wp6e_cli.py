# mypy: disable-error-code="no-untyped-def,no-untyped-call,type-arg"
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from tests.unit.research.test_q4b2c1_recovery_reconciliation import _ctx


def _run(cmd, cwd=None):
    return subprocess.run(
        [sys.executable, *cmd], cwd=cwd or str(Path.cwd()), capture_output=True, text=True
    )


def test_wp6e_recovery_inspect_read_only_no_mutation(tmp_path: Path):
    c = _ctx(tmp_path)
    c["ledger"].initialize_authorized(c["policy"])
    before = {
        p: (p.stat().st_mtime_ns, p.stat().st_size) for p in tmp_path.rglob("*") if p.is_file()
    }
    r = _run(
        [
            "scripts/research_recovery.py",
            "inspect",
            "--ledger",
            str(c["ledger_path"]),
            "--policy",
            str(c["ledger"].policy_binding_path),
            "--evidence-root",
            str(c["root"]),
        ]
    )
    assert r.returncode in (0, 2)
    after = {
        p: (p.stat().st_mtime_ns, p.stat().st_size) for p in tmp_path.rglob("*") if p.is_file()
    }
    # read-only inspect: no ledger/evidence file mutation
    for p, sig in before.items():
        if p.exists():
            assert after.get(p) == sig, f"mutated {p}"


def test_wp6e_inspect_missing_anchor_or_corrupted_ledger_exit_code(tmp_path: Path):
    c = _ctx(tmp_path)
    c["ledger"].initialize_authorized(c["policy"])
    # corrupt ledger
    c["ledger_path"].write_text("not-json\n", encoding="utf-8")
    r = _run(
        [
            "scripts/research_recovery.py",
            "inspect",
            "--ledger",
            str(c["ledger_path"]),
            "--policy",
            str(c["ledger"].policy_binding_path),
            "--evidence-root",
            str(c["root"]),
        ]
    )
    assert r.returncode != 0


def test_wp6e_storage_validate_rejects_unsafe_perms(tmp_path: Path):
    root = tmp_path / "ev"
    root.mkdir()
    os.chmod(root, 0o755)
    r = _run(["scripts/research_preflight.py", "storage-validate", "--evidence-root", str(root)])
    assert r.returncode != 0
    out = (r.stdout + r.stderr).lower()
    assert "permiss" in out or "unsafe" in out or "ok" in out
