from __future__ import annotations

from datetime import UTC, datetime

from cortexroute.research.dataset.validation import validate_annotations, validate_queries
from cortexroute.research.schemas.annotation import QueryAnnotation
from cortexroute.research.schemas.common import (
    ContentPolicy,
    DatasetSplit,
    ExpectedAnswerType,
    QueryComplexity,
    QueryIntent,
    SensitivityClass,
    SourceType,
)
from cortexroute.research.schemas.query import BenchmarkQuery
from cortexroute.research.splitting.group_split import split_queries
from cortexroute.research.splitting.leakage import find_duplicates, find_split_leakage


def _q(qid: str, gid: str, text: str) -> BenchmarkQuery:
    return BenchmarkQuery.build(
        query_id=qid,
        group_id=gid,
        dataset_version="fixture-v1",
        split=DatasetSplit.DEV_FIXTURE,
        language="en",
        query_text=text,
        source_type=SourceType.SYNTHETIC_FIXTURE,
        created_by="tester",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        content_policy=ContentPolicy.PUBLIC_FIXTURE,
    )


def test_validate_queries_detects_duplicates() -> None:
    q1 = _q("q1", "g1", "Hello")
    q2 = _q("q1", "g2", "World")
    _valid, issues = validate_queries([q1.model_dump(mode="json"), q2.model_dump(mode="json")])
    assert any(i.code == "duplicate_query_id" for i in issues)


def test_validate_annotations_broken_reference() -> None:
    a = QueryAnnotation.build(
        annotation_id="a1",
        query_id="missing",
        dataset_version="fixture-v1",
        annotation_version="v1",
        intent=QueryIntent.GENERAL_KNOWLEDGE,
        complexity=QueryComplexity.SIMPLE,
        complexity_rationale="simple",
        expected_answer_type=ExpectedAnswerType.RUBRIC,
        evaluation_criteria=["relevance"],
        capability_requirements=["text"],
        sensitivity_class=SensitivityClass.LOW,
        annotator_id="tester",
        annotated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    _, issues = validate_annotations([a.model_dump(mode="json")], {"q1"})
    assert any(i.code == "broken_reference" for i in issues)


def test_leakage_detects_exact_normalized_near() -> None:
    qs = [
        _q("q1", "g1", "What is 2+2?"),
        _q("q2", "g2", "what is 2 + 2 ?"),
        _q("q3", "g3", "What is 2+3?"),
    ]
    findings = find_duplicates(qs, near_threshold=0.8)
    kinds = {f.kind for f in findings}
    assert "normalized_duplicate" in kinds
    assert "near_duplicate_candidate" in kinds


def test_split_group_integrity() -> None:
    qs = [_q(f"q{i}", f"g{i % 3}", f"text {i}") for i in range(9)]
    manifest = split_queries(qs, dataset_version="fixture-v1", split_id="s1", seed=42)
    issues = find_split_leakage(manifest)
    assert issues == []
    groups: dict[str, set[str]] = {}
    for a in manifest.assignments:
        groups.setdefault(a.group_id, set()).add(a.split.value)
    assert all(len(v) == 1 for v in groups.values())
