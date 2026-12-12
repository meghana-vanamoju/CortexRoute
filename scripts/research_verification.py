#!/usr/bin/env python3
"""Controlled local verification workflow (prepare/preflight/execute).

Safety: prepare/preflight NEVER dispatch inference. Execute requires a valid
owner-approved real authorization artifact and explicit --allow-real-dispatch.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in os.sys.path:
    os.sys.path.insert(0, str(SRC))

from cortexroute.domain import ProviderName  # noqa: E402
from cortexroute.research.dataset.io_jsonl import read_jsonl, write_jsonl  # noqa: E402
from cortexroute.research.harness.manifest_binding import (  # noqa: E402
    DatasetProvenance,
    ExperimentInputBinding,
    canonical_jsonl_checksum,
    sha256_file,
)
from cortexroute.research.harness.preflight import run_offline_preflight  # noqa: E402
from cortexroute.research.harness.real_authorization import (  # noqa: E402
    ResearchRealExecutionAuthorization,
)
from cortexroute.research.harness.real_provider import (  # noqa: E402
    ALLOWED_REAL_PROVIDERS,
)
from cortexroute.research.harness.real_runner import RealEmpiricalRunner  # noqa: E402
from cortexroute.research.harness.real_transport import OllamaControlledTransport  # noqa: E402
from cortexroute.research.schemas.annotation import QueryAnnotation  # noqa: E402
from cortexroute.research.schemas.common import (  # noqa: E402
    DatasetSplit,
    EvidenceMode,
    ExperimentStatus,
    QueryComplexity,
    QueryIntent,
    SensitivityClass,
    SourceType,
)
from cortexroute.research.schemas.manifest import (  # noqa: E402
    AuthorizationScope,
    EnvironmentPolicy,
    ExperimentLimits,
    ExperimentManifest,
)
from cortexroute.research.schemas.query import BenchmarkQuery  # noqa: E402
from cortexroute.research.schemas.report import DatasetValidationReport  # noqa: E402
from cortexroute.research.storage import validate_external_evidence_dir  # noqa: E402

VERIFICATION_PROMPT = "Reply with the word OK only."
VERIFICATION_QUERY_ID = "q-verification-ok-001"
VERIFICATION_ANNOTATION_ID = "a-verification-ok-001"
SUPPORTED_MODELS = {"ollama/llama3.2:latest", "ollama/qwen3:8b"}


def _now() -> datetime:
    return datetime.now(UTC)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _normalize_model_key(value: str) -> str:
    key = value.strip()
    if key not in SUPPORTED_MODELS:
        raise SystemExit(f"Unsupported model_key (closed allowlist): {key}")
    return key


def _provider_name_for_model(model_key: str) -> ProviderName:
    allowed = ALLOWED_REAL_PROVIDERS.get(model_key)
    if allowed is None:
        raise SystemExit(f"Unsupported model_key: {model_key}")
    return allowed.provider


def _model_id_for_key(model_key: str) -> str:
    allowed = ALLOWED_REAL_PROVIDERS[model_key]
    return allowed.provider_model_id


def _endpoint_for_key(model_key: str) -> str:
    return ALLOWED_REAL_PROVIDERS[model_key].allowed_endpoint


def _limits_for_model(model_key: str) -> tuple[int, float, int, int]:
    # context, timeout, min_ram_mib, max_output_default
    if model_key == "ollama/llama3.2:latest":
        return 2048, 120.0, 4096, 32
    if model_key == "ollama/qwen3:8b":
        return 2048, 180.0, 8192, 64
    raise SystemExit(f"Unsupported model_key: {model_key}")


def cmd_prepare(args: argparse.Namespace) -> int:
    # NO DISPATCH. Creates verification-only dataset/manifest/binding in out dir.
    model_key = _normalize_model_key(args.model_key)
    ctx, timeout, min_ram_mib, default_out = _limits_for_model(model_key)
    max_output_tokens = args.max_output_tokens or default_out
    timeout_seconds = args.timeout_seconds or timeout
    if (
        args.max_output_tokens
        and args.max_output_tokens > default_out
        and not args.allow_larger_output
    ):
        raise SystemExit(
            "max_output_tokens exceeds recommended verification limit "
            f"({default_out}); pass --allow-larger-output only with explicit reason"
        )
    out = Path(args.out_dir)
    if out.exists():
        raise SystemExit(f"out_dir already exists: {out}")
    out.mkdir(parents=True)
    (out / "dataset").mkdir()
    (out / "evidence-plan").mkdir()

    # Verification-only single query/annotation (NOT frozen pilot query).
    q = BenchmarkQuery.build(
        query_id=VERIFICATION_QUERY_ID,
        dataset_version=args.dataset_version,
        split=DatasetSplit.DEV_FIXTURE,
        language="en",
        query_text=VERIFICATION_PROMPT,
        source_type=SourceType.SYNTHETIC_FIXTURE,
        content_policy="public_fixture",
        group_id="verification",
        created_by="verification-script",
        created_at_utc=_now(),
    )
    ann = QueryAnnotation.build(
        annotation_id=VERIFICATION_ANNOTATION_ID,
        query_id=VERIFICATION_QUERY_ID,
        dataset_version=args.dataset_version,
        annotation_version="v1",
        intent=QueryIntent.INSTRUCTION_FOLLOWING,
        complexity=QueryComplexity.SIMPLE,
        complexity_rationale="single fixed verification instruction",
        expected_answer_type="exact",
        evaluation_criteria=("exactness",),
        capability_requirements=("text",),
        sensitivity_class=SensitivityClass.LOW,
        annotator_id="verification-script",
        annotated_at_utc=_now(),
    )
    q_path = out / "dataset" / "queries.jsonl"
    a_path = out / "dataset" / "annotations.jsonl"
    write_jsonl(q_path, [q.model_dump(mode="json")], overwrite=False)
    write_jsonl(a_path, [ann.model_dump(mode="json")], overwrite=False)
    # Minimal pass report for binding (verification fixture only).
    report_obj = DatasetValidationReport.build(
        report_id=f"vr-{args.experiment_id}",
        dataset_version=args.dataset_version,
        generated_at_utc=_now(),
        status="pass",
        checks={"verification_fixture": True},
        counts={"queries": 1, "annotations": 1},
        issues=(),
        input_checksums={
            "query_dataset_sha256": sha256_file(q_path),
            "annotation_dataset_sha256": sha256_file(a_path),
        },
    )
    report_path = out / "dataset" / "validation-report.json"
    _write_json(report_path, report_obj.model_dump(mode="json"))

    qr = read_jsonl(q_path)
    ar = read_jsonl(a_path)
    provider = _provider_name_for_model(model_key)
    manifest = ExperimentManifest.build(
        experiment_id=args.experiment_id,
        git_commit=args.git_commit,
        dataset_version=args.dataset_version,
        query_manifest_ref="dataset/queries.jsonl",
        allowed_models=(model_key,),
        allowed_providers=(provider,),
        execution_mode=EvidenceMode.REAL,
        execution_purpose="verification",
        authorization=AuthorizationScope(
            approval_id=args.approval_id_placeholder,
            approver=args.approver_placeholder,
            scope="verification-only-no-dispatch",
            expires_at_utc=datetime(2099, 1, 1, tzinfo=UTC),
            dry_run=False,
        ),
        limits=ExperimentLimits(
            max_requests=1,
            max_requests_per_model={model_key: 1},
            max_estimated_cost_usd_per_request="0.00",
            max_estimated_cost_usd_aggregate="0.00",
            timeout_seconds=timeout_seconds,
            max_input_chars=4000,
            max_output_tokens=max_output_tokens,
            cloud_concurrency=1,
        ),
        random_seed=42,
        repetitions=1,
        environment_policy=EnvironmentPolicy(),
        created_at_utc=_now(),
        status=ExperimentStatus.PLANNED,
    )
    binding = ExperimentInputBinding.build(
        binding_id=args.binding_id,
        experiment_id=manifest.experiment_id,
        manifest_sha256=manifest.checksum_sha256,
        query_dataset_path="dataset/queries.jsonl",
        query_dataset_sha256=sha256_file(q_path),
        query_dataset_canonical_sha256=canonical_jsonl_checksum(qr),
        annotation_dataset_path="dataset/annotations.jsonl",
        annotation_dataset_sha256=sha256_file(a_path),
        annotation_dataset_canonical_sha256=canonical_jsonl_checksum(ar),
        validation_report_path="dataset/validation-report.json",
        validation_report_sha256=sha256_file(report_path),
        dataset_provenance=DatasetProvenance(
            declared_source_type=SourceType.SYNTHETIC_FIXTURE,
            human_authored=False,
            synthetic_fixture=True,
        ),
        provider_model_pairs=(model_key,),
        resource_policy_ref=args.resource_policy_ref,
        evaluation_protocol_ref="stage4b4-verification-v1",
        rubric_version="v1",
        repetitions=1,
        warmup_allowance=0,
        configured_warmup_requests=0,
        max_total_requests=1,
        max_requests_per_model={model_key: 1},
        per_request_cost_ceiling_usd="0.00",
        aggregate_cost_ceiling_usd="0.00",
        git_revision=args.git_commit,
        created_at_utc=_now(),
    )
    _write_json(out / "manifest.json", manifest.model_dump(mode="json"))
    _write_json(out / "binding.json", binding.model_dump(mode="json"))
    plan = {
        "model_key": model_key,
        "provider_model_id": _model_id_for_key(model_key),
        "endpoint": _endpoint_for_key(model_key),
        "model_digest": args.model_digest or "CAPTURE_AT_AUTH_TIME",
        "prompt": VERIFICATION_PROMPT,
        "max_requests": 1,
        "warmups": 0,
        "concurrency": 1,
        "max_context_tokens": ctx,
        "max_output_tokens": max_output_tokens,
        "timeout_seconds": timeout_seconds,
        "min_available_ram_mib": min_ram_mib,
        "max_swap_growth_mib": 512,
        "keep_alive": 0,
        "think": False if model_key == "ollama/qwen3:8b" else None,
        "retries": 0,
        "fallbacks": 0,
        "execution_purpose": "verification",
        "manifest_sha256": manifest.checksum_sha256,
        "binding_sha256": binding.checksum_sha256,
        "query_dataset_sha256": binding.query_dataset_sha256,
        "annotation_dataset_sha256": binding.annotation_dataset_sha256,
        "validation_report_sha256": binding.validation_report_sha256,
    }
    _write_json(out / "evidence-plan" / "verification-scope.json", plan)
    print(json.dumps(plan, indent=2))
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    # NO DISPATCH.
    manifest = ExperimentManifest.model_validate(_load_json(Path(args.manifest)))
    binding = ExperimentInputBinding.model_validate(_load_json(Path(args.binding)))
    auth = None
    if args.authorization:
        auth = ResearchRealExecutionAuthorization.model_validate(
            _load_json(Path(args.authorization))
        )
    result = run_offline_preflight(
        manifest=manifest,
        binding=binding,
        authorization=auth,
        dataset_base_dir=Path(args.dataset_dir),
        evidence_root=Path(args.evidence_root),
        repo_root=ROOT,
        strict_empirical=True,
    )
    print(
        json.dumps(
            {
                "ok": result.ok,
                "issues": [i.__dict__ for i in result.issues],
                "cost_bounds": [c.__dict__ for c in result.cost_bounds],
            },
            indent=2,
            default=str,
        )
    )
    return 0 if result.ok else 2


def cmd_execute(args: argparse.Namespace) -> int:
    # FAIL-CLOSED. Requires real authorization artifact + explicit dispatch flag.
    if not args.allow_real_dispatch:
        raise SystemExit("Refusing: --allow-real-dispatch required (and valid real authorization).")
    manifest = ExperimentManifest.model_validate(_load_json(Path(args.manifest)))
    binding = ExperimentInputBinding.model_validate(_load_json(Path(args.binding)))
    auth = ResearchRealExecutionAuthorization.model_validate(_load_json(Path(args.authorization)))

    # Safety: only one verification request allowed by this command.
    if manifest.limits.max_requests != 1 or binding.max_total_requests != 1:
        raise SystemExit("Verification execute supports exactly 1 request.")
    if manifest.execution_purpose != "verification":
        raise SystemExit("Verification execute requires execution_purpose=verification.")
    # Ensure bound dataset contains only the fixed verification prompt.
    qr = read_jsonl(Path(args.dataset_dir) / binding.query_dataset_path)
    if len(qr) != 1 or qr[0].get("query_text") != VERIFICATION_PROMPT:
        raise SystemExit("Verification execute requires the single fixed verification prompt.")

    evidence_root = Path(args.evidence_root)
    validate_external_evidence_dir(evidence_root, repo_root=ROOT, create=False)
    runner = RealEmpiricalRunner(
        manifest=manifest,
        binding=binding,
        authorization=auth,
        dataset_base_dir=Path(args.dataset_dir),
        evidence_root=evidence_root,
        repo_root=ROOT,
        ledger_path=Path(args.ledger),
        anchor_path=Path(args.anchor),
        transport=OllamaControlledTransport(),
        runner_code_identity=args.runner_code_identity,
        runner_config_identity=args.runner_config_identity,
        allow_real_dispatch=True,
    )
    summary = runner.run()
    print(json.dumps({"ok": summary.ok, "observations": len(summary.observations)}, indent=2))
    return 0 if summary.ok else 2


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare", help="Prepare verification manifest/binding (NO DISPATCH)")
    prep.add_argument("--out-dir", required=True)
    prep.add_argument("--experiment-id", required=True)
    prep.add_argument("--binding-id", required=True)
    prep.add_argument("--git-commit", required=True)
    prep.add_argument("--dataset-version", default="pilot-v1")
    prep.add_argument("--model-key", required=True, choices=sorted(SUPPORTED_MODELS))
    prep.add_argument("--model-digest", default=None)
    prep.add_argument("--max-output-tokens", type=int, default=None)
    prep.add_argument("--timeout-seconds", type=float, default=None)
    prep.add_argument("--allow-larger-output", action="store_true")
    prep.add_argument("--resource-policy-ref", required=True)
    prep.add_argument("--approval-id-placeholder", default="PENDING-OWNER-APPROVAL")
    prep.add_argument("--approver-placeholder", default="PENDING-OWNER")
    prep.set_defaults(func=cmd_prepare)

    pre = sub.add_parser("preflight", help="Offline preflight (NO DISPATCH)")
    pre.add_argument("--manifest", required=True)
    pre.add_argument("--binding", required=True)
    pre.add_argument("--dataset-dir", required=True)
    pre.add_argument("--evidence-root", required=True)
    pre.add_argument("--authorization")
    pre.set_defaults(func=cmd_preflight)

    ex = sub.add_parser("execute", help="Execute ONLY with valid real authorization (FAIL-CLOSED)")
    ex.add_argument("--manifest", required=True)
    ex.add_argument("--binding", required=True)
    ex.add_argument("--authorization", required=True)
    ex.add_argument("--dataset-dir", required=True)
    ex.add_argument("--evidence-root", required=True)
    ex.add_argument("--ledger", required=True)
    ex.add_argument("--anchor", required=True)
    ex.add_argument("--runner-code-identity", required=True)
    ex.add_argument("--runner-config-identity", required=True)
    ex.add_argument("--allow-real-dispatch", action="store_true")
    ex.set_defaults(func=cmd_execute)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
