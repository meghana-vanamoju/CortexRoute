"""Immutable experiment input binding for controlled research execution.

Bindings validate actual loaded content against checksums. Caller-supplied
checksum strings alone are not sufficient.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationInfo, field_validator, model_validator

from cortexroute.research.dataset.io_jsonl import read_jsonl
from cortexroute.research.dataset.validation import validate_annotations, validate_queries
from cortexroute.research.ids import record_checksum, validate_identifier, validate_sha256
from cortexroute.research.schemas.annotation import QueryAnnotation
from cortexroute.research.schemas.common import (
    HashedRecord,
    ResearchStrictModel,
    SchemaVersion,
    SourceType,
    bounded_text,
    deep_freeze,
    finite_decimal,
    utc_datetime,
)
from cortexroute.research.schemas.manifest import ExperimentManifest
from cortexroute.research.schemas.query import BenchmarkQuery
from cortexroute.research.schemas.report import DatasetValidationReport


class ManifestBindingError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_jsonl_checksum(records: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for rec in records:
        line = json.dumps(rec, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


@dataclass(frozen=True)
class ValidatedInputSnapshot:
    manifest: ExperimentManifest
    queries: tuple[BenchmarkQuery, ...]
    annotations: tuple[QueryAnnotation, ...]
    validation_report: DatasetValidationReport | None
    duplicate_reviews: tuple[dict[str, Any], ...]
    query_file_sha256: str
    annotation_file_sha256: str
    validation_report_file_sha256: str | None
    duplicate_reviews_file_sha256: str | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "duplicate_reviews",
            tuple(deep_freeze(r) for r in self.duplicate_reviews),
        )


class DatasetProvenance(ResearchStrictModel):
    declared_source_type: SourceType
    human_authored: bool
    synthetic_fixture: bool
    notes: str | None = None

    @field_validator("notes")
    @classmethod
    def _notes(cls, value: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, "notes", min_length=1, max_length=500)

    @model_validator(mode="after")
    def _validate(self) -> DatasetProvenance:
        if self.human_authored and self.synthetic_fixture:
            raise ValueError("Dataset cannot be both human_authored and synthetic_fixture")
        if self.declared_source_type is SourceType.SYNTHETIC_FIXTURE and not self.synthetic_fixture:
            raise ValueError("synthetic_fixture provenance must be marked synthetic_fixture")
        if self.declared_source_type is SourceType.HUMAN_AUTHORED and not self.human_authored:
            raise ValueError("human_authored provenance must be marked human_authored")
        # Reciprocal flags: a provenance declaration may not be paired with a
        # contradictory boolean. AI-assisted drafts and human-approved
        # AI-assisted content are never human-authored or synthetic fixtures.
        if self.synthetic_fixture and self.declared_source_type is not (
            SourceType.SYNTHETIC_FIXTURE
        ):
            raise ValueError("synthetic_fixture flag requires synthetic_fixture provenance")
        if self.human_authored and self.declared_source_type is not SourceType.HUMAN_AUTHORED:
            raise ValueError("human_authored flag requires human_authored provenance")
        if self.declared_source_type in (
            SourceType.AI_ASSISTED_DRAFT,
            SourceType.HUMAN_APPROVED,
        ) and (self.human_authored or self.synthetic_fixture):
            raise ValueError("AI-assisted provenance cannot be human-authored or synthetic")
        return self


class ExperimentInputBinding(HashedRecord):
    """Versioned immutable binding of all inputs required before future execution."""

    schema_version: SchemaVersion = SchemaVersion.V1_0
    binding_id: str
    experiment_id: str
    manifest_sha256: str
    query_dataset_path: str
    query_dataset_sha256: str
    query_dataset_canonical_sha256: str
    annotation_dataset_path: str
    annotation_dataset_sha256: str
    annotation_dataset_canonical_sha256: str
    validation_report_path: str | None = None
    validation_report_sha256: str | None = None
    duplicate_reviews_path: str | None = None
    duplicate_reviews_sha256: str | None = None
    duplicate_review_decisions: dict[str, str] = Field(default_factory=dict)
    dataset_provenance: DatasetProvenance
    provider_model_pairs: tuple[str, ...] = Field(min_length=1)
    model_configuration: dict[str, Any] = Field(default_factory=dict)
    pricing_snapshot_ref: str | None = None
    pricing_snapshot_sha256: str | None = None
    resource_policy_ref: str
    evaluation_protocol_ref: str
    rubric_version: str
    repetitions: int = Field(ge=1, le=10)
    warmup_allowance: int = Field(ge=0, le=100)
    configured_warmup_requests: int = Field(default=0, ge=0, le=100)
    deterministic_execution_order_ref: str | None = None
    deterministic_execution_order_sha256: str | None = None
    max_total_requests: int = Field(ge=1, le=10_000)
    max_requests_per_model: dict[str, int] = Field(default_factory=dict)
    per_request_cost_ceiling_usd: str
    aggregate_cost_ceiling_usd: str
    git_revision: str
    schema_versions: dict[str, str] = Field(default_factory=dict)
    config_versions: dict[str, str] = Field(default_factory=dict)
    created_at_utc: datetime

    @field_validator(
        "binding_id",
        "experiment_id",
        "resource_policy_ref",
        "evaluation_protocol_ref",
        "rubric_version",
        "git_revision",
    )
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return validate_identifier(value, info.field_name)

    @field_validator(
        "manifest_sha256",
        "query_dataset_sha256",
        "query_dataset_canonical_sha256",
        "annotation_dataset_sha256",
        "annotation_dataset_canonical_sha256",
    )
    @classmethod
    def _sha(cls, value: Any, info: Any) -> str:
        return validate_sha256(value, info.field_name)

    @field_validator(
        "validation_report_sha256",
        "duplicate_reviews_sha256",
        "pricing_snapshot_sha256",
        "deterministic_execution_order_sha256",
    )
    @classmethod
    def _opt_sha(cls, value: Any, info: Any) -> str | None:
        if value is None:
            return None
        return validate_sha256(value, info.field_name)

    @field_validator(
        "query_dataset_path",
        "annotation_dataset_path",
        "validation_report_path",
        "duplicate_reviews_path",
        "pricing_snapshot_ref",
        "deterministic_execution_order_ref",
    )
    @classmethod
    def _paths(cls, value: Any, info: Any) -> str | None:
        if value is None:
            return None
        text = bounded_text(value, info.field_name, min_length=1, max_length=1024)
        if ".." in Path(text).parts:
            raise ValueError(f"{info.field_name} must not contain path traversal")
        return text

    @field_validator("provider_model_pairs")
    @classmethod
    def _pairs(cls, value: Any) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("provider_model_pairs must be a sequence")
        items = [
            bounded_text(v, "provider_model_pair", min_length=1, max_length=128) for v in value
        ]
        if len(set(items)) != len(items):
            raise ValueError("provider_model_pairs must be unique")
        return tuple(items)

    @field_validator("per_request_cost_ceiling_usd", "aggregate_cost_ceiling_usd")
    @classmethod
    def _cost(cls, value: Any, info: Any) -> str:
        return format(finite_decimal(value, info.field_name), "f")

    @field_validator("created_at_utc")
    @classmethod
    def _ts(cls, value: Any) -> datetime:
        return utc_datetime(value, "created_at_utc")

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> ExperimentInputBinding:
        for name in (
            "duplicate_review_decisions",
            "max_requests_per_model",
            "model_configuration",
            "schema_versions",
            "config_versions",
        ):
            object.__setattr__(self, name, deep_freeze(getattr(self, name)))
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        if finite_decimal(
            self.per_request_cost_ceiling_usd, "per_request_cost_ceiling_usd"
        ) > finite_decimal(self.aggregate_cost_ceiling_usd, "aggregate_cost_ceiling_usd"):
            raise ValueError("per-request cost ceiling cannot exceed aggregate")
        if self.configured_warmup_requests > self.warmup_allowance:
            raise ValueError("configured_warmup_requests cannot exceed warmup_allowance")
        dumped = self.model_dump(mode="json")
        expected = record_checksum(dumped)
        if self.checksum_sha256 != expected:
            legacy = {k: v for k, v in dumped.items() if k != "configured_warmup_requests"}
            if self.checksum_sha256 != record_checksum(legacy):
                raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> ExperimentInputBinding:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)


def _load_duplicate_reviews(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ManifestBindingError("duplicate reviews must be a JSON list")
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ManifestBindingError("duplicate review entry must be object")
        out.append(item)
    return out


def _validate_authorship_approval(
    *,
    report: DatasetValidationReport,
    q_file_sha: str,
    a_file_sha: str,
) -> None:
    """Require content-bound human approval evidence for HUMAN_APPROVED data."""

    checks = report.checks or {}
    status = checks.get("authorship_status")
    if status == "unapproved_ai_assisted_draft":
        raise ManifestBindingError("AI-assisted draft is not approved for empirical execution")
    approval = checks.get("authorship_approval")
    if not isinstance(approval, dict):
        raise ManifestBindingError("Human-approved dataset requires authorship approval evidence")
    if approval.get("decision") != "approved":
        raise ManifestBindingError("Authorship approval decision is not approved")
    if approval.get("ai_assisted") is not True:
        raise ManifestBindingError("Authorship approval must identify AI-assisted content")
    if approval.get("human_authored") is not False:
        raise ManifestBindingError("AI-assisted content must not claim human authorship")
    if not str(approval.get("reviewer") or "").strip():
        raise ManifestBindingError("Authorship approval requires a reviewer identifier")
    for field in ("reviewed_at_utc", "approved_at_utc"):
        raw = approval.get(field)
        if not isinstance(raw, str) or not raw.strip():
            raise ManifestBindingError(f"Authorship approval requires {field}")
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ManifestBindingError(f"Authorship approval {field} is malformed") from exc
        if parsed.utcoffset() is None:
            raise ManifestBindingError(f"Authorship approval {field} must be timezone-aware")
    if approval.get("query_dataset_sha256") != q_file_sha:
        raise ManifestBindingError("Authorship approval does not bind the query dataset")
    if approval.get("annotation_dataset_sha256") != a_file_sha:
        raise ManifestBindingError("Authorship approval does not bind the annotation dataset")


def _validate_strict_report_binding(
    *,
    report: DatasetValidationReport,
    manifest: ExperimentManifest,
    binding: ExperimentInputBinding,
    q_file_sha: str,
    a_file_sha: str,
) -> None:
    from cortexroute.research.ids import validate_sha256

    checksums = report.input_checksums or {}
    canonical_q = "query_dataset_sha256"
    canonical_a = "annotation_dataset_sha256"
    q_aliases = ("query_sha256", "queries_sha256")
    a_aliases = ("annotation_sha256", "annotations_sha256")

    missing: list[str] = []
    if canonical_q not in checksums:
        missing.append(canonical_q)
    if canonical_a not in checksums:
        missing.append(canonical_a)
    if missing:
        raise ManifestBindingError(
            "Validation report missing required input checksums: " + ", ".join(missing)
        )

    # Validate canonical checksums are well-formed and match actual bound inputs.
    try:
        q_declared = validate_sha256(checksums[canonical_q], canonical_q)
        a_declared = validate_sha256(checksums[canonical_a], canonical_a)
    except Exception as exc:
        raise ManifestBindingError(f"Validation report checksum malformed: {exc}") from exc
    if q_declared != q_file_sha:
        raise ManifestBindingError("Validation report query checksum mismatch")
    if a_declared != a_file_sha:
        raise ManifestBindingError("Validation report annotation checksum mismatch")

    # Reject conflicting aliases if present.
    for k in q_aliases:
        if k in checksums:
            try:
                v = validate_sha256(checksums[k], k)
            except Exception as exc:
                raise ManifestBindingError(f"Validation report checksum malformed: {exc}") from exc
            if v != q_declared:
                raise ManifestBindingError("Validation report conflicting query checksum alias")
    for k in a_aliases:
        if k in checksums:
            try:
                v = validate_sha256(checksums[k], k)
            except Exception as exc:
                raise ManifestBindingError(f"Validation report checksum malformed: {exc}") from exc
            if v != a_declared:
                raise ManifestBindingError(
                    "Validation report conflicting annotation checksum alias"
                )

    # Dataset version binding
    if report.dataset_version != manifest.dataset_version:
        raise ManifestBindingError("Validation report dataset_version mismatch")

    # The report must not declare pass if it contains error issues.
    if any(i.severity == "error" for i in report.issues):
        raise ManifestBindingError("Validation report declares pass but contains error issues")
    if report.status == "pass":
        failed_checks = [k for k, v in (report.checks or {}).items() if v is False]
        if failed_checks:
            raise ManifestBindingError("Validation report declares pass despite failed checks")

    # Optional consistency checks when report carries binding metadata.
    report_checks = report.checks or {}
    dr_decisions = report_checks.get("duplicate_review_decisions")
    if isinstance(dr_decisions, dict) and binding.duplicate_review_decisions:
        if dict(dr_decisions) != dict(binding.duplicate_review_decisions):
            raise ManifestBindingError("Validation report duplicate-review decisions mismatch")
    prov = report_checks.get("dataset_provenance")
    if isinstance(prov, dict):
        if prov.get("synthetic_fixture") is not None and bool(
            prov.get("synthetic_fixture")
        ) != bool(binding.dataset_provenance.synthetic_fixture):
            raise ManifestBindingError("Validation report provenance metadata mismatch")
        if prov.get("human_authored") is not None and bool(prov.get("human_authored")) != bool(
            binding.dataset_provenance.human_authored
        ):
            raise ManifestBindingError("Validation report provenance metadata mismatch")
        declared = prov.get("declared_source_type")
        if declared is not None and str(declared) != (
            binding.dataset_provenance.declared_source_type.value
        ):
            raise ManifestBindingError("Validation report declared source type mismatch")
    if report_checks.get("authorship_status") == "unapproved_ai_assisted_draft":
        raise ManifestBindingError("Validation report describes an unapproved AI-assisted draft")
    sens = report_checks.get("sensitivity_review")
    if isinstance(sens, dict) and sens.get("status") == "fail":
        raise ManifestBindingError("Validation report sensitivity review inconsistent")


def load_and_validate_bound_inputs(
    *,
    manifest: ExperimentManifest,
    binding: ExperimentInputBinding,
    base_dir: Path,
    strict_report_binding: bool = False,
    allow_ai_assisted_draft: bool = False,
    allow_human_approved_ai: bool = False,
) -> ValidatedInputSnapshot:
    if binding.manifest_sha256 != manifest.checksum_sha256:
        raise ManifestBindingError("Manifest checksum mismatch")
    if binding.experiment_id != manifest.experiment_id:
        raise ManifestBindingError("Experiment id mismatch")

    q_path = (base_dir / binding.query_dataset_path).resolve()
    a_path = (base_dir / binding.annotation_dataset_path).resolve()
    if not q_path.exists() or not a_path.exists():
        raise ManifestBindingError("Dataset files missing")
    q_file_sha = sha256_file(q_path)
    a_file_sha = sha256_file(a_path)
    if q_file_sha != binding.query_dataset_sha256:
        raise ManifestBindingError("Query dataset checksum mismatch")
    if a_file_sha != binding.annotation_dataset_sha256:
        raise ManifestBindingError("Annotation dataset checksum mismatch")

    q_records = read_jsonl(q_path)
    a_records = read_jsonl(a_path)
    q_canon = canonical_jsonl_checksum(q_records)
    a_canon = canonical_jsonl_checksum(a_records)
    if q_canon != binding.query_dataset_canonical_sha256:
        raise ManifestBindingError("Query dataset canonical checksum mismatch")
    if a_canon != binding.annotation_dataset_canonical_sha256:
        raise ManifestBindingError("Annotation dataset canonical checksum mismatch")

    queries, q_issues = validate_queries(q_records)
    query_ids = {q.query_id for q in queries}
    annotations, a_issues = validate_annotations(a_records, query_ids)
    if q_issues or a_issues:
        raise ManifestBindingError("Dataset validation failed for bound inputs")

    # Provenance checks: synthetic fixtures must remain distinguishable.
    if binding.dataset_provenance.synthetic_fixture:
        if any(q.source_type is not SourceType.SYNTHETIC_FIXTURE for q in queries):
            raise ManifestBindingError("Synthetic fixture binding contains non-synthetic query")
    if binding.dataset_provenance.human_authored:
        if any(q.source_type is not SourceType.HUMAN_AUTHORED for q in queries):
            raise ManifestBindingError("Human-authored binding contains non-human-authored query")

    declared_source = binding.dataset_provenance.declared_source_type
    if declared_source is SourceType.AI_ASSISTED_DRAFT:
        if not allow_ai_assisted_draft:
            raise ManifestBindingError(
                "AI-assisted drafts are not eligible for empirical execution"
            )
        if any(q.source_type is not SourceType.AI_ASSISTED_DRAFT for q in queries):
            raise ManifestBindingError("AI-assisted draft binding contains non-draft query")
    if declared_source is SourceType.HUMAN_APPROVED:
        if not allow_human_approved_ai:
            raise ManifestBindingError(
                "Human-approved AI-assisted data requires an explicit approval binding"
            )
        if any(q.source_type is not SourceType.HUMAN_APPROVED for q in queries):
            raise ManifestBindingError(
                "Human-approved binding contains unapproved query source type"
            )
        if not binding.validation_report_path:
            raise ManifestBindingError(
                "Human-approved AI-assisted dataset requires a bound validation report"
            )

    report: DatasetValidationReport | None = None
    report_sha: str | None = None
    if binding.validation_report_path:
        r_path = (base_dir / binding.validation_report_path).resolve()
        report_sha = sha256_file(r_path)
        if binding.validation_report_sha256 and report_sha != binding.validation_report_sha256:
            raise ManifestBindingError("Validation report checksum mismatch")
        payload = json.loads(r_path.read_text(encoding="utf-8"))
        report = DatasetValidationReport.model_validate(payload)
        if report.status != "pass":
            raise ManifestBindingError("Bound validation report status is not pass")
        checksums = report.input_checksums or {}
        q_keys = ("query_dataset_sha256", "query_sha256", "queries_sha256")
        a_keys = ("annotation_dataset_sha256", "annotation_sha256", "annotations_sha256")
        if strict_report_binding:
            _validate_strict_report_binding(
                report=report,
                manifest=manifest,
                binding=binding,
                q_file_sha=q_file_sha,
                a_file_sha=a_file_sha,
            )
        else:
            for k in q_keys:
                if k in checksums and checksums[k] != q_file_sha:
                    raise ManifestBindingError("Validation report query checksum mismatch")
            for k in a_keys:
                if k in checksums and checksums[k] != a_file_sha:
                    raise ManifestBindingError("Validation report annotation checksum mismatch")
    elif strict_report_binding:
        raise ManifestBindingError("Validation report required for strict empirical preflight")

    if report is not None:
        if (report.checks or {}).get("authorship_status") == "unapproved_ai_assisted_draft":
            raise ManifestBindingError(
                "Validation report describes an unapproved AI-assisted draft"
            )
        if declared_source is SourceType.HUMAN_APPROVED:
            _validate_authorship_approval(
                report=report, q_file_sha=q_file_sha, a_file_sha=a_file_sha
            )

    reviews: tuple[dict[str, Any], ...] = ()
    reviews_sha: str | None = None
    if binding.duplicate_reviews_path:
        dr_path = (base_dir / binding.duplicate_reviews_path).resolve()
        reviews_sha = sha256_file(dr_path)
        if binding.duplicate_reviews_sha256 and reviews_sha != binding.duplicate_reviews_sha256:
            raise ManifestBindingError("Duplicate reviews checksum mismatch")
        reviews_list = _load_duplicate_reviews(dr_path)
        # Check decisions match binding if provided
        for item in reviews_list:
            qids = item.get("query_ids")
            status = item.get("review_status")
            if isinstance(qids, list):
                key = ",".join(str(x) for x in qids)
                bound = binding.duplicate_review_decisions.get(key)
                if bound is not None and bound != status:
                    raise ManifestBindingError("Duplicate review decision mismatch")
        reviews = tuple(reviews_list)

    return ValidatedInputSnapshot(
        manifest=manifest,
        queries=tuple(queries),
        annotations=tuple(annotations),
        validation_report=report,
        duplicate_reviews=reviews,
        query_file_sha256=q_file_sha,
        annotation_file_sha256=a_file_sha,
        validation_report_file_sha256=report_sha,
        duplicate_reviews_file_sha256=reviews_sha,
    )
