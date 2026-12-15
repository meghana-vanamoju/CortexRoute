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
from cortexroute.research.harness.accounting import AccountingLedger, AccountingPolicyBinding  # noqa: E402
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
SUPPORTED_MODELS = {
    "ollama/llama3.2:latest",
    "ollama/qwen3:8b",
    "ollama/qwen2.5:0.5b",
    "ollama/llama3.2:1b",
    "ollama/qwen2.5:1.5b",
}
LOCAL_OLLAMA_ORIGIN = "http://127.0.0.1:11434"


def _normalize_digest(value: str) -> str:
    v = value.strip()
    if v.lower().startswith("sha256:"):
        v = v.split(":", 1)[1]
    if len(v) != 64 or any(c not in "0123456789abcdefABCDEF" for c in v):
        raise SystemExit(
            "model_digest must be a full sha256 hex digest (64 chars), optional sha256: prefix"
        )
    return v.lower()


def _identity_check(model_key: str, expected_digest: str) -> dict:
    """Read-only local metadata check. No inference, no model load."""
    import httpx

    allowed = ALLOWED_REAL_PROVIDERS[model_key]
    if allowed.allowed_endpoint != LOCAL_OLLAMA_ORIGIN:
        raise SystemExit("Only local Ollama identity checks are supported.")
    url = f"{LOCAL_OLLAMA_ORIGIN}/api/tags"
    try:
        with httpx.Client(timeout=10.0, follow_redirects=False, trust_env=False) as client:
            resp = client.get(url, headers={"Accept": "application/json"})
    except httpx.HTTPError as exc:
        raise SystemExit(f"identity_check_failed:{type(exc).__name__}") from exc
    if resp.status_code != 200:
        raise SystemExit(f"identity_check_http_{resp.status_code}")
    data = resp.json()
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        raise SystemExit("identity_check_invalid_response")
    expected = _normalize_digest(expected_digest)
    matches = []
    for m in models:
        if not isinstance(m, dict):
            continue
        name = m.get("name") or m.get("model")
        digest = m.get("digest")
        if name == allowed.provider_model_id:
            if not isinstance(digest, str):
                raise SystemExit("identity_check_missing_digest")
            matches.append((name, _normalize_digest(digest)))
    if not matches:
        raise SystemExit("identity_check_model_not_installed")
    if len(matches) != 1:
        raise SystemExit("identity_check_ambiguous_model_match")
    observed_name, observed_digest = matches[0]
    if observed_digest != expected:
        raise SystemExit("identity_check_digest_mismatch")
    return {
        "ok": True,
        "provider_model_id": observed_name,
        "expected_manifest_digest": expected,
        "observed_installed_digest": observed_digest,
        "served_model_name": None,
        "served_model_digest": None,
        "note": (
            "Observed digest is from local /api/tags (manifest digest). "
            "Served digest not independently attested."
        ),
    }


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
    if model_key in {"ollama/qwen2.5:0.5b", "ollama/llama3.2:1b"}:
        return 2048, 120.0, 4096, 32
    if model_key == "ollama/qwen2.5:1.5b":
        return 2048, 180.0, 4096, 32
    raise SystemExit(f"Unsupported model_key: {model_key}")


def cmd_prepare(args: argparse.Namespace) -> int:
    # NO DISPATCH. Creates verification-only dataset/manifest/binding in out dir.
    model_key = _normalize_model_key(args.model_key)
    expected_digest = _normalize_digest(args.model_digest)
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
            scope="inactive-proposed-verification-scope-no-authorization",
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
    frozen_ref_hashes: dict[str, str] = {}
    if args.frozen_pilot_queries and args.frozen_pilot_annotations:
        frozen_ref_hashes = {
            "frozen_pilot_queries_sha256": sha256_file(Path(args.frozen_pilot_queries)),
            "frozen_pilot_annotations_sha256": sha256_file(Path(args.frozen_pilot_annotations)),
        }
        if args.frozen_pilot_provenance:
            frozen_ref_hashes["frozen_pilot_provenance_sha256"] = sha256_file(
                Path(args.frozen_pilot_provenance)
            )
        if args.frozen_pilot_report:
            frozen_ref_hashes["frozen_pilot_report_sha256"] = sha256_file(
                Path(args.frozen_pilot_report)
            )
        if getattr(args, "frozen_pilot_duplicate_reviews", None):
            frozen_ref_hashes["frozen_pilot_duplicate_reviews_sha256"] = sha256_file(
                Path(getattr(args, "frozen_pilot_duplicate_reviews", None))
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
        schema_versions=frozen_ref_hashes,
        created_at_utc=_now(),
    )
    _write_json(out / "manifest.json", manifest.model_dump(mode="json"))
    _write_json(out / "binding.json", binding.model_dump(mode="json"))
    frozen_pilot_ref = None
    if args.frozen_pilot_queries and args.frozen_pilot_annotations:
        frozen_pilot_ref = {
            "queries_path": str(Path(args.frozen_pilot_queries)),
            "queries_sha256": sha256_file(Path(args.frozen_pilot_queries)),
            "annotations_path": str(Path(args.frozen_pilot_annotations)),
            "annotations_sha256": sha256_file(Path(args.frozen_pilot_annotations)),
            "provenance_path": str(Path(args.frozen_pilot_provenance))
            if args.frozen_pilot_provenance
            else None,
            "provenance_sha256": sha256_file(Path(args.frozen_pilot_provenance))
            if args.frozen_pilot_provenance
            else None,
            "validation_report_path": str(Path(args.frozen_pilot_report))
            if args.frozen_pilot_report
            else None,
            "validation_report_sha256": sha256_file(Path(args.frozen_pilot_report))
            if args.frozen_pilot_report
            else None,
            "duplicate_reviews_path": str(
                Path(getattr(args, "frozen_pilot_duplicate_reviews", None))
            )
            if getattr(args, "frozen_pilot_duplicate_reviews", None)
            else None,
            "duplicate_reviews_sha256": sha256_file(
                Path(getattr(args, "frozen_pilot_duplicate_reviews", None))
            )
            if getattr(args, "frozen_pilot_duplicate_reviews", None)
            else None,
            "note": (
                "Frozen pilot reference bound for context only; "
                "verification query is NOT a pilot item."
            ),
        }
        _write_json(out / "evidence-plan" / "frozen-pilot-reference.json", frozen_pilot_ref)

    plan = {
        "model_key": model_key,
        "provider_model_id": _model_id_for_key(model_key),
        "endpoint": _endpoint_for_key(model_key),
        "model_digest": f"sha256:{expected_digest}",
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
        "frozen_pilot_reference": frozen_pilot_ref,
        "authorization_status": "INACTIVE_PROPOSED_SCOPE_NO_OWNER_AUTHORIZATION",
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
    identity = None
    identity_error = None
    if args.model_key and args.expected_model_digest:
        try:
            identity = _identity_check(args.model_key, args.expected_model_digest)
        except SystemExit as exc:
            identity_error = str(exc)
    payload = {
        "ok": result.ok and identity_error is None,
        "issues": [i.__dict__ for i in result.issues],
        "cost_bounds": [c.__dict__ for c in result.cost_bounds],
        "identity_check": identity,
        "identity_error": identity_error,
    }
    print(json.dumps(payload, indent=2, default=str))
    return 0 if payload["ok"] else 2


def cmd_init_evidence(args: argparse.Namespace) -> int:
    # NO DISPATCH. Initializes private evidence root + policy + ledger + anchor safely.
    manifest = ExperimentManifest.model_validate(_load_json(Path(args.manifest)))
    binding = ExperimentInputBinding.model_validate(_load_json(Path(args.binding)))
    auth = ResearchRealExecutionAuthorization.model_validate(_load_json(Path(args.authorization)))
    if auth.manifest_sha256 != manifest.checksum_sha256:
        raise SystemExit("Authorization manifest hash mismatch.")
    if auth.binding_sha256 != binding.checksum_sha256:
        raise SystemExit("Authorization binding hash mismatch.")
    evidence_root = Path(args.evidence_root)
    validate_external_evidence_dir(evidence_root, repo_root=ROOT, create=True)
    ledger_path = Path(args.ledger)
    anchor_path = Path(args.anchor)
    # Ensure ledger/anchor are inside evidence root
    for pth in (ledger_path, anchor_path):
        rp = pth.resolve()
        er = evidence_root.resolve()
        if er not in rp.parents and rp != er:
            raise SystemExit("ledger/anchor must be inside evidence_root")
    policy = AccountingPolicyBinding.from_authorization(
        manifest=manifest, binding=binding, authorization=auth
    )
    if auth.accounting_policy_sha256 != policy.checksum_sha256:
        raise SystemExit("Authorization accounting policy hash mismatch.")
    # Fresh init or safe reuse (do not force strict integrity before init completes).
    ledger = AccountingLedger(path=ledger_path, anchor_path=anchor_path)
    existing = None
    try:
        if ledger.policy_binding_path.exists():
            ledger.strict_integrity = True
            ledger.integrity_mode = "local_external_limited"
            existing = ledger.load_policy_binding()
    except Exception as exc:
        raise SystemExit(f"Existing evidence state invalid/refusing overwrite: {exc}") from exc
    if existing is not None:
        if existing.model_dump(mode="json") != policy.model_dump(mode="json"):
            raise SystemExit("Existing policy binding mismatch; refusing overwrite.")
        # existing state must be complete; do not overwrite
        if (
            not ledger_path.exists()
            or not anchor_path.exists()
            or not ledger.integrity_policy_path.exists()
        ):
            raise SystemExit("Existing evidence state incomplete; refusing unsafe reuse.")
        # verify readable
        ledger.load_integrity_policy()
        ledger.load()
    else:
        if ledger_path.exists() or anchor_path.exists() or ledger.integrity_policy_path.exists():
            raise SystemExit("Partial existing evidence state; refusing unsafe init.")
        ledger.initialize_authorized(policy)
        ledger.initialize_integrity(
            binding=policy,
            anchor_path=anchor_path,
            integrity_mode="local_external_limited",
            operator_confirmation="I_CONFIRM_INTEGRITY_INITIALIZATION",
        )
    print(
        json.dumps(
            {
                "ok": True,
                "evidence_root": str(evidence_root),
                "ledger": str(ledger_path),
                "anchor": str(anchor_path),
                "policy_sha256": policy.checksum_sha256,
            },
            indent=2,
        )
    )
    return 0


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
    # Explicit auth binding checks.
    if auth.manifest_sha256 != manifest.checksum_sha256:
        raise SystemExit("Authorization manifest hash mismatch.")
    if auth.binding_sha256 != binding.checksum_sha256:
        raise SystemExit("Authorization binding hash mismatch.")
    if auth.max_total_requests != 1 or auth.configured_warmup_requests != 0:
        raise SystemExit(
            "Verification execute requires 1 total request and 0 warmups in authorization."
        )
    if args.runner_code_identity != auth.runner_code_identity:
        raise SystemExit("Runner code identity mismatch.")
    if args.runner_config_identity != auth.runner_config_identity:
        raise SystemExit("Runner config identity mismatch.")

    # Read-only local identity check before dispatch (no inference).
    model_key = manifest.allowed_models[0]
    pin = None
    for p in auth.allowed_provider_model_pairs:
        if p.model_key == model_key:
            pin = p
            break
    if pin is None:
        raise SystemExit("Authorization missing model pin.")
    identity = _identity_check(model_key, pin.model_digest)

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
    post_identity = None
    post_identity_error = None
    try:
        post_identity = _identity_check(model_key, pin.model_digest)
    except SystemExit as exc:
        post_identity_error = str(exc)
    ok = summary.ok and post_identity_error is None
    print(
        json.dumps(
            {
                "ok": ok,
                "observations": len(summary.observations),
                "identity_check": identity,
                "post_dispatch_identity_check": post_identity,
                "post_dispatch_identity_error": post_identity_error,
            },
            indent=2,
        )
    )
    return 0 if ok else 2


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
    prep.add_argument("--model-digest", required=True)
    prep.add_argument("--max-output-tokens", type=int, default=None)
    prep.add_argument("--timeout-seconds", type=float, default=None)
    prep.add_argument("--allow-larger-output", action="store_true")
    prep.add_argument("--resource-policy-ref", required=True)
    prep.add_argument("--approval-id-placeholder", default="PENDING-OWNER-APPROVAL")
    prep.add_argument("--approver-placeholder", default="PENDING-OWNER")
    prep.add_argument("--frozen-pilot-queries", default=None)
    prep.add_argument("--frozen-pilot-annotations", default=None)
    prep.add_argument("--frozen-pilot-provenance", default=None)
    prep.add_argument("--frozen-pilot-report", default=None)
    prep.add_argument("--frozen-pilot-duplicate-reviews", default=None)
    prep.set_defaults(func=cmd_prepare)

    pre = sub.add_parser("preflight", help="Offline preflight (NO DISPATCH)")
    pre.add_argument("--manifest", required=True)
    pre.add_argument("--binding", required=True)
    pre.add_argument("--dataset-dir", required=True)
    pre.add_argument("--evidence-root", required=True)
    pre.add_argument("--authorization")
    pre.add_argument("--model-key", choices=sorted(SUPPORTED_MODELS))
    pre.add_argument("--expected-model-digest")
    pre.set_defaults(func=cmd_preflight)

    ini = sub.add_parser(
        "init-evidence", help="Initialize private evidence root/ledger/anchor (NO DISPATCH)"
    )
    ini.add_argument("--manifest", required=True)
    ini.add_argument("--binding", required=True)
    ini.add_argument("--authorization", required=True)
    ini.add_argument("--evidence-root", required=True)
    ini.add_argument("--ledger", required=True)
    ini.add_argument("--anchor", required=True)
    ini.set_defaults(func=cmd_init_evidence)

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
