#!/usr/bin/env python3
"""Offline recovery inspection and reconciliation CLI (Stage 4B.2C.1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cortexroute.research.harness.accounting import AccountingLedger, AccountingPolicyBinding
from cortexroute.research.harness.reconciliation import (
    OPERATOR_RECONCILE_CONFIRMATION,
    ReconciliationDecision,
    apply_reconciliation,
)
from cortexroute.research.harness.recovery import RecoveryInspector


def _load_policy(path: Path) -> AccountingPolicyBinding:
    return AccountingPolicyBinding.model_validate(json.loads(path.read_text(encoding="utf-8")))


def cmd_inspect(args: argparse.Namespace) -> int:
    policy = _load_policy(Path(args.policy))
    report = RecoveryInspector(
        ledger_path=Path(args.ledger),
        evidence_root=Path(args.evidence_root) if args.evidence_root else None,
        expected_policy=policy,
        experiment_id=args.experiment_id,
        anchor_path=Path(args.anchor) if getattr(args, "anchor", None) else None,
    ).inspect()
    payload = {
        "ok": report.ok,
        "blocked": report.blocked,
        "experiment_id": report.experiment_id,
        "policy_present": report.policy_present,
        "policy_valid": report.policy_valid,
        "ledger_present": report.ledger_present,
        "ledger_valid": report.ledger_valid,
        "findings": [f.__dict__ for f in report.findings],
        "attempts": [
            {
                "observation_key": a.observation_key,
                "reservation_id": a.reservation_id,
                "latest_state": a.latest_state.value if a.latest_state else None,
                "classification": a.classification.value,
                "blocked": a.blocked,
                "findings": [f.__dict__ for f in a.findings],
            }
            for a in report.attempts
        ],
    }
    print(json.dumps(payload, sort_keys=True))
    return 0 if report.ok else 2


def cmd_validate_decision(args: argparse.Namespace) -> int:
    decision = ReconciliationDecision.model_validate(
        json.loads(Path(args.decision).read_text(encoding="utf-8"))
    )
    decision.validate_integrity()
    print(
        json.dumps(
            {
                "ok": True,
                "decision_id": decision.decision_id,
                "checksum_sha256": decision.checksum_sha256,
            },
            sort_keys=True,
        )
    )
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    if not args.confirm:
        raise SystemExit("Explicit --confirm required for reconciliation mutation")
    policy = _load_policy(Path(args.policy))
    decision = ReconciliationDecision.model_validate(
        json.loads(Path(args.decision).read_text(encoding="utf-8"))
    )
    anchor = Path(args.anchor) if getattr(args, "anchor", None) else None
    ledger = AccountingLedger(Path(args.ledger), anchor_path=anchor)
    rec = apply_reconciliation(
        ledger=ledger,
        decision=decision,
        expected_policy=policy,
        evidence_root=Path(args.evidence_root) if args.evidence_root else None,
        operator_confirmation=OPERATOR_RECONCILE_CONFIRMATION if args.confirm else "",
    )
    print(
        json.dumps(
            {
                "ok": True,
                "seq": rec.seq,
                "to_state": rec.to_state.value,
                "transaction_id": rec.transaction_id,
            },
            sort_keys=True,
        )
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect")
    i.add_argument("--ledger", required=True)
    i.add_argument("--policy", required=True)
    i.add_argument("--evidence-root")
    i.add_argument("--experiment-id")
    i.add_argument("--anchor")
    i.set_defaults(func=cmd_inspect)

    v = sub.add_parser("validate-decision")
    v.add_argument("--decision", required=True)
    v.set_defaults(func=cmd_validate_decision)

    a = sub.add_parser("apply")
    a.add_argument("--ledger", required=True)
    a.add_argument("--policy", required=True)
    a.add_argument("--decision", required=True)
    a.add_argument("--evidence-root")
    a.add_argument("--anchor")
    a.add_argument("--confirm", action="store_true")
    a.set_defaults(func=cmd_apply)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
