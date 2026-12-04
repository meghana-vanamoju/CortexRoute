#!/usr/bin/env python3
"""Offline research preflight and safety inspection CLI (Stage 4B.2A).

Offline only. No provider authentication, HTTP requests, inference, run/resume,
or provider-dispatch commands.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cortexroute.research.harness.accounting import AccountingLedger
from cortexroute.research.harness.authorization import (
    ResearchExecutionAuthorization,
)
from cortexroute.research.harness.manifest_binding import ExperimentInputBinding
from cortexroute.research.harness.preflight import run_offline_preflight
from cortexroute.research.schemas.manifest import ExperimentManifest
from cortexroute.research.storage import EvidenceStorageError, validate_external_evidence_dir


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_manifest_validate(args: argparse.Namespace) -> int:
    manifest = ExperimentManifest.model_validate(_load_json(Path(args.manifest)))
    print(
        json.dumps(
            {
                "ok": True,
                "experiment_id": manifest.experiment_id,
                "checksum_sha256": manifest.checksum_sha256,
            },
            indent=2,
        )
    )
    return 0


def cmd_auth_inspect(args: argparse.Namespace) -> int:
    auth = ResearchExecutionAuthorization.model_validate(_load_json(Path(args.authorization)))
    print(
        json.dumps(
            {
                "ok": True,
                "approval_id": auth.approval_id,
                "expires_at_utc": auth.expires_at_utc.isoformat(),
                "manifest_sha256": auth.manifest_sha256,
                "binding_sha256": auth.binding_sha256,
                "query_dataset_sha256": auth.query_dataset_sha256,
                "annotation_dataset_sha256": auth.annotation_dataset_sha256,
                "approved_evidence_root": auth.approved_evidence_root,
                "allow_real_execution": auth.allow_real_execution,
                "execution_scope": auth.execution_scope,
                "max_total_requests": auth.max_total_requests,
                "approved_warmup_requests": auth.approved_warmup_requests,
            },
            indent=2,
        )
    )
    return 0


def cmd_storage_validate(args: argparse.Namespace) -> int:
    root = Path(args.evidence_root)
    repo = Path(args.repo_root) if args.repo_root else None
    try:
        resolved = validate_external_evidence_dir(root, repo_root=repo, create=False)
        print(
            json.dumps(
                {"ok": True, "evidence_root": str(resolved), "exists": resolved.exists()}, indent=2
            )
        )
        return 0
    except EvidenceStorageError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        return 2


def cmd_preflight(args: argparse.Namespace) -> int:
    manifest = ExperimentManifest.model_validate(_load_json(Path(args.manifest)))
    binding = ExperimentInputBinding.model_validate(_load_json(Path(args.binding)))
    auth = None
    if args.authorization:
        auth = ResearchExecutionAuthorization.model_validate(_load_json(Path(args.authorization)))
    result = run_offline_preflight(
        manifest=manifest,
        binding=binding,
        authorization=auth,
        dataset_base_dir=Path(args.dataset_base_dir),
        evidence_root=Path(args.evidence_root),
        repo_root=Path(args.repo_root) if args.repo_root else None,
        pricing_snapshot_path=args.pricing_snapshot,
        strict_empirical=bool(getattr(args, "strict_empirical", False)),
        ledger_path=Path(args.ledger) if getattr(args, "ledger", None) else None,
    )
    payload = {
        "ok": result.ok,
        "checked_at_utc": result.checked_at_utc.isoformat(),
        "issues": [i.__dict__ for i in result.issues],
        "cost_bounds": [
            {
                "provider": c.provider.value,
                "model_key": c.model_key,
                "kind": c.kind.value,
                "dispatch_allowed": c.dispatch_allowed,
                "reason": c.reason,
                "details": c.details,
            }
            for c in result.cost_bounds
        ],
    }
    print(json.dumps(payload, indent=2))
    return 0 if result.ok else 2


def cmd_ledger_inspect(args: argparse.Namespace) -> int:
    ledger = AccountingLedger(Path(args.ledger))
    records = ledger.load()
    print(
        json.dumps(
            {
                "ok": True,
                "records": len(records),
                "latest_seq": records[-1].seq if records else 0,
                "states_by_observation_key": {
                    k: v.value for k, v in ledger.latest_state_by_observation_key(records).items()
                },
            },
            indent=2,
        )
    )
    return 0


def cmd_budget_summary(args: argparse.Namespace) -> int:
    ledger = AccountingLedger(Path(args.ledger))
    summary = ledger.summary()
    print(json.dumps({"ok": True, "summary": summary.model_dump(mode="json")}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline research preflight/safety CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("manifest-validate")
    p.add_argument("--manifest", required=True)
    p.set_defaults(func=cmd_manifest_validate)

    p = sub.add_parser("auth-inspect")
    p.add_argument("--authorization", required=True)
    p.set_defaults(func=cmd_auth_inspect)

    p = sub.add_parser("storage-validate")
    p.add_argument("--evidence-root", required=True)
    p.add_argument("--repo-root")
    p.set_defaults(func=cmd_storage_validate)

    p = sub.add_parser("preflight")
    p.add_argument("--manifest", required=True)
    p.add_argument("--binding", required=True)
    p.add_argument("--authorization")
    p.add_argument("--dataset-base-dir", required=True)
    p.add_argument("--evidence-root", required=True)
    p.add_argument("--repo-root")
    p.add_argument("--pricing-snapshot")
    p.add_argument("--strict-empirical", action="store_true")
    p.add_argument("--ledger")
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("ledger-inspect")
    p.add_argument("--ledger", required=True)
    p.set_defaults(func=cmd_ledger_inspect)

    p = sub.add_parser("budget-summary")
    p.add_argument("--ledger", required=True)
    p.set_defaults(func=cmd_budget_summary)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
