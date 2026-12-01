from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from cortexroute.research.dataset.io_jsonl import read_jsonl, write_jsonl
from cortexroute.research.ids import record_checksum, verify_record_checksum
from cortexroute.research.schemas import (
    BenchmarkQuery,
    QueryAnnotation,
)
from cortexroute.research.schemas.common import (
    ContentPolicy,
    DatasetSplit,
    ExpectedAnswerType,
    QueryComplexity,
    QueryIntent,
    SensitivityClass,
    SourceType,
)


def test_benchmark_query_build_and_checksum() -> None:
    q = BenchmarkQuery.build(
        query_id="q-001",
        group_id="g-001",
        dataset_version="fixture-v1",
        split=DatasetSplit.DEV_FIXTURE,
        language="en",
        query_text="What is 2+2?",
        source_type=SourceType.SYNTHETIC_FIXTURE,
        source_ref=None,
        created_by="tester",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        content_policy=ContentPolicy.PUBLIC_FIXTURE,
    )
    assert verify_record_checksum(q.model_dump(mode="json"))
    dumped = q.model_dump(mode="json")
    assert record_checksum(dumped) == q.checksum_sha256


def test_benchmark_query_rejects_bad_checksum() -> None:
    q = BenchmarkQuery.build(
        query_id="q-001",
        group_id="g-001",
        dataset_version="fixture-v1",
        split=DatasetSplit.DEV_FIXTURE,
        language="en",
        query_text="What is 2+2?",
        source_type=SourceType.SYNTHETIC_FIXTURE,
        source_ref=None,
        created_by="tester",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        content_policy=ContentPolicy.PUBLIC_FIXTURE,
    )
    bad = q.model_dump(mode="json")
    bad["checksum_sha256"] = "0" * 64
    with pytest.raises(ValidationError):
        BenchmarkQuery.model_validate(bad)


def test_query_rejects_negative_or_invalid_fields() -> None:
    with pytest.raises(ValidationError):
        BenchmarkQuery.build(
            query_id="q-001",
            group_id="g-001",
            dataset_version="fixture-v1",
            split=DatasetSplit.DEV_FIXTURE,
            language="english",  # invalid bcp47
            query_text="x",
            source_type=SourceType.SYNTHETIC_FIXTURE,
            created_by="tester",
            created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
            content_policy=ContentPolicy.PUBLIC_FIXTURE,
        )


def test_annotation_build() -> None:
    a = QueryAnnotation.build(
        annotation_id="a-001",
        query_id="q-001",
        dataset_version="fixture-v1",
        annotation_version="rubric-v1",
        intent=QueryIntent.MATH_REASONING,
        complexity=QueryComplexity.SIMPLE,
        complexity_rationale="Single-step arithmetic.",
        expected_answer_type=ExpectedAnswerType.EXACT,
        evaluation_criteria=["correctness"],
        deterministic_checks=["exact_match"],
        capability_requirements=["text"],
        sensitivity_class=SensitivityClass.LOW,
        annotator_id="tester",
        annotated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert a.intent == QueryIntent.MATH_REASONING


def test_jsonl_round_trip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "q.jsonl"
    recs = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
    n = write_jsonl(path, recs)
    assert n == 2
    assert read_jsonl(path) == recs
