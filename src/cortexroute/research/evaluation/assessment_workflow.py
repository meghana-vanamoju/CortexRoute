"""Blinded human assessment packet and import workflow (Stage 4B.1, offline)."""

from __future__ import annotations

import csv
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cortexroute.research.dataset.io_jsonl import write_jsonl
from cortexroute.research.evaluation.rubric import Rubric, aggregate_scores
from cortexroute.research.ids import validate_identifier
from cortexroute.research.schemas.assessment import (
    CriterionEvidenceState,
    CriterionScore,
    QualityAssessment,
)
from cortexroute.research.schemas.common import AssessmentType


class AssessmentWorkflowError(ValueError):
    pass


def load_rubric(path: Path) -> Rubric:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise AssessmentWorkflowError("Rubric file must be a JSON object")
    return Rubric.model_validate(data)


def criteria_for_intent(rubric: Rubric, intent: str) -> list[dict[str, Any]]:
    out = []
    for c in rubric.criteria:
        applicable = (not c.applicable_intents) or (intent in c.applicable_intents)
        if applicable:
            out.append(
                {
                    "criterion_id": c.criterion_id,
                    "description": c.description,
                    "max_score": c.max_score,
                    "required": c.required,
                }
            )
    return out


def build_blinded_packets(
    *,
    observations: list[dict[str, Any]],
    queries_by_id: dict[str, dict[str, Any]],
    annotations_by_query_id: dict[str, dict[str, Any]],
    rubric: Rubric,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (assessor_packets, private_mapping). Assessor packets exclude model identity."""
    items = []
    for obs in observations:
        # Only successful empirical real-inference observations enter quality-assessment packets.
        # Verification/sim/mock/offline-transport evidence is excluded.
        if str(obs.get("execution_purpose", "empirical")) != "empirical":
            continue
        if str(obs.get("evidence_class", "")) != "inference_observed":
            continue
        qid = str(obs.get("query_id", ""))
        obs_id = str(obs.get("observation_id", ""))
        ann = annotations_by_query_id.get(qid, {})
        query = queries_by_id.get(qid, {})
        intent = str(ann.get("intent", "unknown"))
        items.append(
            {
                "observation_id": obs_id,
                "query_id": qid,
                "intent": intent,
                "query_text": query.get("query_text", ""),
                "language": query.get("language", ""),
                "expected_answer_type": ann.get("expected_answer_type", ""),
                "evaluation_criteria": ann.get("evaluation_criteria", []),
                "deterministic_checks": ann.get("deterministic_checks", []),
                "response_artifact_ref": obs.get("response_artifact_ref"),
                "response_sha256": obs.get("response_sha256"),
                "status": obs.get("status"),
                "failure_code": obs.get("failure_code"),
            }
        )
    rng = random.Random(seed)
    rng.shuffle(items)

    packets: list[dict[str, Any]] = []
    mapping: list[dict[str, Any]] = []
    for i, item in enumerate(items, start=1):
        blinded_id = f"blind-{seed}-{i:04d}"
        packets.append(
            {
                "blinded_id": blinded_id,
                "query_id": item["query_id"],
                "intent": item["intent"],
                "query_text": item["query_text"],
                "language": item["language"],
                "expected_answer_type": item["expected_answer_type"],
                "evaluation_criteria": item["evaluation_criteria"],
                "deterministic_checks": item["deterministic_checks"],
                "response_artifact_ref": item["response_artifact_ref"],
                "response_sha256": item["response_sha256"],
                "observation_status": item["status"],
                "observation_failure_code": item["failure_code"],
                "rubric_criteria": criteria_for_intent(rubric, item["intent"]),
                "blinding_notice": (
                    "Model identity, provider, latency, and cost are intentionally omitted. "
                    "Response content may still reveal model identity; "
                    "perfect blinding cannot be guaranteed. "
                    "Do not alter substantive model response content."
                ),
            }
        )
        mapping.append(
            {
                "blinded_id": blinded_id,
                "observation_id": item["observation_id"],
                "query_id": item["query_id"],
                "seed": seed,
                "order": i,
            }
        )
    return packets, mapping


def write_packets_jsonl(
    path: Path, packets: list[dict[str, Any]], *, overwrite: bool = False
) -> int:
    return write_jsonl(path, packets, overwrite=overwrite)


def write_private_mapping(
    path: Path, mapping: list[dict[str, Any]], *, overwrite: bool = False
) -> None:
    if path.exists() and not overwrite:
        raise AssessmentWorkflowError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_assessment_template_csv(
    path: Path, packets: list[dict[str, Any]], *, overwrite: bool = False
) -> None:
    if path.exists() and not overwrite:
        raise AssessmentWorkflowError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "blinded_id",
        "assessor_id",
        "assessment_type",
        "criterion_id",
        "evidence_state",
        "score",
        "max_score",
        "hard_fail_reason",
        "notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for packet in packets:
            for c in packet.get("rubric_criteria", []):
                writer.writerow(
                    {
                        "blinded_id": packet["blinded_id"],
                        "assessor_id": "",
                        "assessment_type": AssessmentType.HUMAN_BLINDED.value,
                        "criterion_id": c["criterion_id"],
                        "evidence_state": CriterionEvidenceState.SCORED.value,
                        "score": "",
                        "max_score": c["max_score"],
                        "hard_fail_reason": "",
                        "notes": "",
                    }
                )


def load_private_mapping(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise AssessmentWorkflowError("Private mapping must be a JSON list")
    out: dict[str, dict[str, Any]] = {}
    for row in data:
        if isinstance(row, dict) and row.get("blinded_id"):
            out[str(row["blinded_id"])] = row
    return out


def import_assessments_csv(
    *,
    csv_path: Path,
    mapping_path: Path,
    rubric: Rubric,
    rubric_version: str,
    assessed_at_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    mapping = load_private_mapping(mapping_path)
    assessed_at = assessed_at_utc or datetime.now(UTC)
    rows_by_blinded: dict[str, list[dict[str, str]]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            bid = str(row.get("blinded_id", "")).strip()
            if not bid:
                continue
            rows_by_blinded.setdefault(bid, []).append(
                {k: (v or "").strip() for k, v in row.items()}
            )

    assessments: list[dict[str, Any]] = []
    seen_obs_assessor: set[tuple[str, str, str]] = set()
    for blinded_id, rows in rows_by_blinded.items():
        map_row = mapping.get(blinded_id)
        if map_row is None:
            raise AssessmentWorkflowError(f"Unknown blinded_id in CSV: {blinded_id}")
        observation_id = str(map_row["observation_id"])
        query_id = str(map_row["query_id"])
        assessor_id = rows[0].get("assessor_id") or ""
        assessment_type = rows[0].get("assessment_type") or AssessmentType.HUMAN_BLINDED.value
        if not assessor_id:
            raise AssessmentWorkflowError(f"Missing assessor_id for {blinded_id}")
        key = (observation_id, assessor_id, rubric_version)
        if key in seen_obs_assessor:
            raise AssessmentWorkflowError(
                f"Duplicate assessment for observation/assessor/rubric: {key}"
            )
        seen_obs_assessor.add(key)

        scores: list[CriterionScore] = []
        hard_fail_reasons: list[str] = []
        seen_criteria: set[str] = set()
        for row in rows:
            criterion = row.get("criterion_id", "").strip()
            if not criterion:
                continue
            if criterion in seen_criteria:
                raise AssessmentWorkflowError(
                    f"Duplicate criterion score for {blinded_id}: {criterion}"
                )
            seen_criteria.add(criterion)
            evidence_state = CriterionEvidenceState(row.get("evidence_state") or "scored")
            max_score = float(row.get("max_score") or 0)
            score_raw = row.get("score", "")
            score_val = float(score_raw) if score_raw != "" else None
            notes = row.get("notes") or None
            hard_fail = row.get("hard_fail_reason") or ""
            if hard_fail:
                hard_fail_reasons.append(hard_fail)
            applicable = evidence_state != CriterionEvidenceState.NOT_APPLICABLE
            if evidence_state == CriterionEvidenceState.MISSING_EVIDENCE:
                score_val = None
            if evidence_state == CriterionEvidenceState.NOT_APPLICABLE:
                score_val = None
                applicable = False
            scores.append(
                CriterionScore(
                    criterion=criterion,
                    applicable=applicable,
                    score=score_val,
                    max_score=max_score,
                    evidence_state=evidence_state,
                    notes=notes,
                )
            )
        if not scores:
            raise AssessmentWorkflowError(f"No criterion scores for {blinded_id}")

        agg = aggregate_scores(rubric, tuple(scores), hard_fail_reasons=tuple(hard_fail_reasons))
        assessment = QualityAssessment.build(
            assessment_id=(
                f"asm-{observation_id}-"
                f"{validate_identifier(assessor_id, 'assessor_id')}-{rubric_version}"
            ),
            observation_id=observation_id,
            query_id=query_id,
            rubric_version=rubric_version,
            assessment_type=AssessmentType(assessment_type),
            assessor_id=assessor_id,
            assessed_at_utc=assessed_at,
            scores=tuple(scores),
            hard_fail_reasons=agg.hard_fail_reasons,
            overall_quality_score=agg.overall_quality_score,
            meets_minimum_quality=agg.meets_minimum_quality,
            notes_ref=None,
            blind_review=True,
        )
        assessments.append(assessment.model_dump(mode="json"))
    return assessments


def write_assessments_jsonl(
    path: Path, assessments: list[dict[str, Any]], *, overwrite: bool = False
) -> int:
    return write_jsonl(path, assessments, overwrite=overwrite)
