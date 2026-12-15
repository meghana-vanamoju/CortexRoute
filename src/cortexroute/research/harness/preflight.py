"""Offline preflight validation for controlled research execution (Stage 4B.2A).

Offline preflight performs no provider authentication, no HTTP requests, and
no inference. It does not report a provider as currently available based solely
on historical evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any

from cortexroute.domain import ProviderName
from cortexroute.registry.pricing import PricingSnapshot, load_pricing_snapshot
from cortexroute.research.harness.accounting import (
    AccountingError,
    AccountingLedger,
    AccountingPolicyBinding,
)
from cortexroute.research.harness.authorization import (
    AuthorizationError,
    ResearchExecutionAuthorization,
    validate_authorization_for_manifest,
)
from cortexroute.research.harness.manifest_binding import (
    ExperimentInputBinding,
    ManifestBindingError,
    load_and_validate_bound_inputs,
    sha256_file,
)
from cortexroute.research.harness.real_authorization import (
    RealAuthorizationError,
    ResearchRealExecutionAuthorization,
    validate_real_authorization_for_manifest,
)
from cortexroute.research.schemas.common import SensitivityClass
from cortexroute.research.schemas.manifest import ExperimentManifest
from cortexroute.research.storage import EvidenceStorageError, validate_external_evidence_dir

INITIAL_RESEARCH_ALLOWLIST: frozenset[str] = frozenset(
    {
        "ollama/llama3.2:latest",
        "ollama/phi4-mini:latest",
        "ollama/qwen3:8b",
        # Owner-authorized lightweight cohort (2026-12-15 scope revision).
        "ollama/qwen2.5:0.5b",
        "ollama/llama3.2:1b",
        "ollama/qwen2.5:1.5b",
        "groq/openai/gpt-oss-20b",
    }
)
DEFERRED_MODELS: frozenset[str] = frozenset(
    {
        "gemini/gemini-3.5-flash-lite",
        "openrouter/google/gemma-4-26b-a4b-it:free",
    }
)


class CostBoundKind(StrEnum):
    DOCUMENTED_UPPER_BOUND = "documented_upper_bound"
    CONSERVATIVE_ENGINEERING_ESTIMATE = "conservative_engineering_estimate"
    PROVIDER_ENFORCED_FINANCIAL_LIMIT = "provider_enforced_financial_limit"
    UNKNOWN_OR_UNRESOLVED = "unknown_or_unresolved"
    NOT_APPLICABLE_LOCAL_API_BILLING = "not_applicable_local_api_billing"


@dataclass(frozen=True)
class CostBoundAssessment:
    provider: ProviderName
    model_key: str
    kind: CostBoundKind
    dispatch_allowed: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreflightIssue:
    severity: str  # error|warning
    code: str
    message: str


@dataclass(frozen=True)
class OfflinePreflightResult:
    ok: bool
    issues: tuple[PreflightIssue, ...]
    cost_bounds: tuple[CostBoundAssessment, ...]
    checked_at_utc: datetime


def assess_cost_bound(*, provider: ProviderName, model_key: str) -> CostBoundAssessment:
    if provider is ProviderName.OLLAMA:
        return CostBoundAssessment(
            provider=provider,
            model_key=model_key,
            kind=CostBoundKind.NOT_APPLICABLE_LOCAL_API_BILLING,
            dispatch_allowed=False,  # real execution not enabled in this milestone
            reason=(
                "Local Ollama API billing is not applicable; "
                "local compute cost is tracked separately."
            ),
            details={"real_execution_enabled": False},
        )
    if provider is ProviderName.GROQ and model_key == "groq/openai/gpt-oss-20b":
        return CostBoundAssessment(
            provider=provider,
            model_key=model_key,
            kind=CostBoundKind.CONSERVATIVE_ENGINEERING_ESTIMATE,
            dispatch_allowed=False,
            reason=(
                "Groq cost can be estimated from documented per-token pricing and "
                "enforced max_output_tokens, but this is a conservative engineering "
                "estimate only (not a provider-enforced per-request cap; monthly spend "
                "limits are delayed/org-wide and may allow small overrun). Defensible "
                "provider-enforced per-request financial bound is unresolved. Fail closed."
            ),
            details={
                "blocker": "groq_financial_bound_unresolved",
                "pricing_usd_per_million_input": "0.17",
                "pricing_usd_per_million_output": "0.36",
                "cached_input_usd_per_million": "0.09",
                "pricing_source": (
                    "https://console.groq.com/docs/models (openai/gpt-oss-20b, verified 2026-12-12)"
                ),
            },
        )
    return CostBoundAssessment(
        provider=provider,
        model_key=model_key,
        kind=CostBoundKind.UNKNOWN_OR_UNRESOLVED,
        dispatch_allowed=False,
        reason="No approved cost bound for provider/model.",
    )


def _issue(severity: str, code: str, message: str) -> PreflightIssue:
    return PreflightIssue(severity=severity, code=code, message=message)


def run_offline_preflight(
    *,
    manifest: ExperimentManifest,
    binding: ExperimentInputBinding,
    authorization: ResearchExecutionAuthorization | ResearchRealExecutionAuthorization | None,
    dataset_base_dir: Path,
    evidence_root: Path,
    repo_root: Path | None = None,
    pricing_snapshot: PricingSnapshot | None = None,
    pricing_snapshot_path: str | Path | None = None,
    now_utc: datetime | None = None,
    strict_empirical: bool = False,
    ledger_path: Path | None = None,
    expected_accounting_policy: AccountingPolicyBinding | None = None,
    anchor_path: Path | None = None,
    strict_integrity: bool = False,
) -> OfflinePreflightResult:
    now = now_utc or datetime.now(UTC)
    issues: list[PreflightIssue] = []
    cost_bounds: list[CostBoundAssessment] = []

    # Manifest integrity
    try:
        ExperimentManifest.model_validate(manifest.model_dump(mode="json"))
    except Exception as exc:  # noqa: BLE001
        issues.append(
            _issue("error", "manifest_invalid", f"Manifest integrity check failed: {exc}")
        )

    # Binding and actual content validation
    snapshot = None
    try:
        snapshot = load_and_validate_bound_inputs(
            manifest=manifest,
            binding=binding,
            base_dir=dataset_base_dir,
            strict_report_binding=strict_empirical,
            allow_human_approved_ai=(
                binding.dataset_provenance.declared_source_type.value == "human_approved"
            ),
        )
    except ManifestBindingError as exc:
        issues.append(_issue("error", "binding_invalid", str(exc)))
    except Exception as exc:  # noqa: BLE001
        issues.append(_issue("error", "binding_load_failed", f"Failed to load bound inputs: {exc}"))

    # Authorization
    if authorization is None:
        issues.append(_issue("error", "authorization_missing", "Authorization is required"))
    else:
        try:
            if isinstance(authorization, ResearchRealExecutionAuthorization):
                if binding.validation_report_sha256 is None:
                    raise RealAuthorizationError(
                        "Binding validation_report_sha256 is required for real authorization"
                    )
                validate_real_authorization_for_manifest(
                    authorization,
                    manifest,
                    binding_sha256=binding.checksum_sha256,
                    query_dataset_sha256=binding.query_dataset_sha256,
                    annotation_dataset_sha256=binding.annotation_dataset_sha256,
                    validation_report_sha256=binding.validation_report_sha256,
                    accounting_policy_sha256=getattr(authorization, "accounting_policy_sha256", ""),
                    approved_evidence_root=evidence_root,
                    now_utc=now,
                )
            else:
                validate_authorization_for_manifest(
                    authorization,
                    manifest,
                    binding_sha256=binding.checksum_sha256,
                    query_dataset_sha256=binding.query_dataset_sha256,
                    annotation_dataset_sha256=binding.annotation_dataset_sha256,
                    approved_evidence_root=evidence_root,
                    now_utc=now,
                )
        except (AuthorizationError, RealAuthorizationError) as exc:
            issues.append(_issue("error", "authorization_invalid", str(exc)))
        except Exception as exc:  # noqa: BLE001
            issues.append(_issue("error", "authorization_check_failed", str(exc)))

    # Allowlist
    for model in manifest.allowed_models:
        if model not in INITIAL_RESEARCH_ALLOWLIST:
            issues.append(
                _issue(
                    "error",
                    "model_not_allowlisted",
                    f"Model not in initial research allowlist: {model}",
                )
            )
        if model in DEFERRED_MODELS:
            issues.append(_issue("error", "model_deferred", f"Model deferred: {model}"))

    # Provider/model pair consistency
    for model in manifest.allowed_models:
        if "/" not in model:
            issues.append(_issue("error", "model_key_invalid", f"Invalid model key: {model}"))
            continue
        provider = model.split("/", 1)[0]
        try:
            ProviderName(provider)
        except Exception:  # noqa: BLE001
            issues.append(
                _issue("error", "provider_unknown", f"Unknown provider in model key: {model}")
            )

    # Cost bounds
    for model in manifest.allowed_models:
        provider_name = model.split("/", 1)[0]
        try:
            provider = ProviderName(provider_name)
        except Exception:  # noqa: BLE001
            provider = ProviderName.OLLAMA
        assessment = assess_cost_bound(provider=provider, model_key=model)
        cost_bounds.append(assessment)
        if assessment.kind == CostBoundKind.UNKNOWN_OR_UNRESOLVED:
            issues.append(
                _issue(
                    "error",
                    "cost_bound_unresolved",
                    f"{model}: {assessment.reason}",
                )
            )
        if assessment.kind == CostBoundKind.CONSERVATIVE_ENGINEERING_ESTIMATE:
            # Conservative estimate is not a defensible provider-enforced per-request cap.
            issues.append(
                _issue(
                    "error",
                    "cost_bound_unresolved",
                    f"{model}: {assessment.reason}",
                )
            )
        if assessment.kind == CostBoundKind.NOT_APPLICABLE_LOCAL_API_BILLING:
            # Local billing not applicable; real execution still disabled in this milestone.
            pass

    # Pricing snapshot
    try:
        if pricing_snapshot is not None:
            snap = pricing_snapshot
        elif pricing_snapshot_path is not None:
            ppath = Path(pricing_snapshot_path)
            actual_sha = sha256_file(ppath)
            if not binding.pricing_snapshot_sha256:
                raise ValueError(
                    "External pricing snapshot path not allowed without "
                    "bound pricing_snapshot_sha256"
                )
            if actual_sha != binding.pricing_snapshot_sha256:
                raise ValueError("Pricing snapshot checksum does not match binding")
            snap = load_pricing_snapshot(ppath)
        else:
            snap = load_pricing_snapshot()
    except Exception as exc:  # noqa: BLE001
        issues.append(
            _issue("error", "pricing_snapshot_invalid", f"Pricing snapshot invalid: {exc}")
        )
        snap = None
    if snap is not None:
        # Basic freshness/usability checks for cloud models.
        for model in manifest.allowed_models:
            provider_name = model.split("/", 1)[0]
            if provider_name == ProviderName.OLLAMA.value:
                continue
            entry = snap.get(provider_name, model)
            if entry is None:
                issues.append(_issue("error", "pricing_missing", f"Missing pricing entry: {model}"))
                continue
            if not snap.is_usable(entry, today=now.date()):
                issues.append(
                    _issue("error", "pricing_unusable", f"Pricing unusable/stale: {model}")
                )

    # Evidence storage eligibility
    try:
        resolved_root = validate_external_evidence_dir(
            evidence_root, repo_root=repo_root, create=False
        )
        if not resolved_root.exists():
            issues.append(
                _issue("error", "evidence_storage_missing", "Evidence root does not exist")
            )
    except EvidenceStorageError as exc:
        issues.append(_issue("error", "evidence_storage_ineligible", str(exc)))
    except Exception as exc:  # noqa: BLE001
        issues.append(_issue("error", "evidence_storage_check_failed", str(exc)))

    # Budget / request limits
    if manifest.limits.max_requests < 1:
        issues.append(_issue("error", "budget_invalid", "max_requests must be >= 1"))
    try:
        per_req = Decimal(manifest.limits.max_estimated_cost_usd_per_request)
        agg = Decimal(manifest.limits.max_estimated_cost_usd_aggregate)
        if per_req < 0 or agg < 0 or per_req > agg:
            issues.append(_issue("error", "budget_invalid", "Invalid budget limits"))
    except Exception:  # noqa: BLE001
        issues.append(_issue("error", "budget_invalid", "Budget limits not parseable"))

    # Warm-up allowance
    approved_warmups = getattr(authorization, "approved_warmup_requests", None)
    if approved_warmups is None and authorization is not None:
        approved_warmups = getattr(authorization, "configured_warmup_requests", 0)
    if authorization is not None and (approved_warmups or 0) > 0:
        if "warmup" not in authorization.execution_scope.lower():
            issues.append(
                _issue("error", "warmup_unapproved", "Warm-up requests not in authorized scope")
            )

    # Duplicate review decisions
    if binding.duplicate_reviews_path is None:
        issues.append(
            _issue("warning", "duplicate_reviews_missing", "No duplicate review artifact bound")
        )
    if snapshot is not None and snapshot.validation_report is not None:
        if snapshot.validation_report.status != "pass":
            issues.append(
                _issue("error", "validation_report_not_pass", "Bound validation report is not pass")
            )

    # Data sensitivity metadata
    if snapshot is not None:
        for ann in snapshot.annotations:
            if ann.sensitivity_class not in {
                SensitivityClass.LOW,
                SensitivityClass.MODERATE,
                SensitivityClass.HIGH,
            }:
                issues.append(
                    _issue(
                        "error", "sensitivity_invalid", f"Invalid sensitivity for {ann.query_id}"
                    )
                )
            # Cloud candidates must remain low sensitivity unless explicitly approved.
            if ann.sensitivity_class != SensitivityClass.LOW:
                issues.append(
                    _issue(
                        "warning",
                        "sensitivity_requires_review",
                        f"{ann.query_id} has {ann.sensitivity_class.value} sensitivity; "
                        "cloud execution requires explicit approval",
                    )
                )

    # Locking prerequisites / resource policy config - static checks only
    if manifest.environment_policy.retries_enabled or manifest.environment_policy.fallback_enabled:
        issues.append(_issue("error", "policy_invalid", "Retries/fallback must be disabled"))
    if manifest.limits.cloud_concurrency != 1:
        issues.append(
            _issue("warning", "concurrency_unexpected", "Cloud concurrency should be 1 for pilot")
        )

    # Accounting / ledger readiness (offline only)
    if ledger_path is not None:
        try:
            lp = Path(ledger_path)
            ap = Path(anchor_path) if anchor_path is not None else None
            if ap is None:
                # Try conventional anchor path from integrity policy.
                ip = lp.with_name(lp.name + ".integrity.json")
                if ip.exists():
                    try:
                        import json as _json

                        ip_payload = _json.loads(ip.read_text(encoding="utf-8"))
                        ap_ref = ip_payload.get("anchor_path_ref")
                        if isinstance(ap_ref, str) and ap_ref:
                            ap = Path(ap_ref)
                    except Exception:  # noqa: BLE001
                        pass
            strict = bool(strict_integrity) or ap is not None
            ledger = AccountingLedger(lp, anchor_path=ap, strict_integrity=strict)
            if expected_accounting_policy is not None:
                ledger.require_authorized_binding(expected_accounting_policy)
            elif ledger.policy_binding_path.exists():
                loaded = ledger.load_policy_binding()
                if authorization is not None:
                    expected = AccountingPolicyBinding.from_authorization(
                        manifest=manifest, binding=binding, authorization=authorization
                    )
                    if loaded is None or loaded.model_dump(mode="json") != expected.model_dump(
                        mode="json"
                    ):
                        issues.append(
                            _issue(
                                "error",
                                "accounting_policy_mismatch",
                                "Accounting policy binding mismatch",
                            )
                        )
            # Strict preflight: reject missing required integrity/anchor/policy metadata.
            if strict:
                if not ledger.policy_binding_path.exists():
                    issues.append(
                        _issue(
                            "error",
                            "accounting_policy_missing",
                            "Missing accounting policy binding",
                        )
                    )
                if not ledger.integrity_policy_path.exists():
                    issues.append(
                        _issue("error", "integrity_policy_missing", "Missing integrity policy")
                    )
                if ap is None or not Path(ap).exists():
                    issues.append(_issue("error", "anchor_missing", "Missing required anchor"))
            recs = ledger.load()
            summary = ledger.summary(recs)
            if summary.total_requests >= manifest.limits.max_requests:
                issues.append(
                    _issue("error", "budget_exhausted", "Total request allowance exhausted")
                )
            for model, used in summary.per_model_requests.items():
                limit = manifest.limits.max_requests_per_model.get(model)
                if limit is not None and used >= limit:
                    issues.append(
                        _issue(
                            "error",
                            "budget_exhausted",
                            f"Per-model request allowance exhausted: {model}",
                        )
                    )
            from decimal import Decimal as _D

            if _D(summary.total_reserved_usd) >= _D(
                manifest.limits.max_estimated_cost_usd_aggregate
            ):
                issues.append(_issue("error", "budget_exhausted", "Aggregate budget exhausted"))
            if summary.uncertain_reservations > 0:
                issues.append(
                    _issue(
                        "error",
                        "durability_uncertainty",
                        "Unresolved uncertain reservations in ledger",
                    )
                )
        except AccountingError as exc:
            msg = str(exc)
            code = "ledger_invalid"
            if "Missing initialized ledger" in msg:
                code = "ledger_missing"
            elif "policy binding mismatch" in msg.lower():
                code = "accounting_policy_mismatch"
            issues.append(_issue("error", code, msg))
        except Exception as exc:  # noqa: BLE001
            issues.append(_issue("error", "ledger_check_failed", str(exc)))

    ok = not any(i.severity == "error" for i in issues)
    return OfflinePreflightResult(
        ok=ok, issues=tuple(issues), cost_bounds=tuple(cost_bounds), checked_at_utc=now
    )
