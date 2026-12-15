import json
from pathlib import Path

from cortexroute.research.dataset.io_jsonl import read_jsonl
from cortexroute.research.evaluation.assessment_workflow import (
    build_blinded_packets,
    import_assessments_csv,
    load_rubric,
    write_assessment_template_csv,
    write_private_mapping,
)


def test_blinded_packets_exclude_model_identity(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    queries = read_jsonl(root / "data/research/fixtures/benchmark-queries.v1.jsonl")
    annotations = read_jsonl(root / "data/research/fixtures/query-annotations.v1.jsonl")
    # synthetic mock observations
    observations = []
    for i, q in enumerate(queries[:2], start=1):
        observations.append(
            {
                "observation_id": f"obs-{i}",
                "query_id": q["query_id"],
                "requested_model_key": "ollama/llama3.2:latest",
                "requested_provider": "ollama",
                "status": "success",
                "evidence_class": "inference_observed",
                "execution_purpose": "empirical",
                "end_to_end_latency_ms": 123.0,
                "estimated_cost": {"amount": "0.001", "currency": "USD"},
            }
        )
    rubric = load_rubric(root / "configs/research/rubric.v1.json")
    packets, mapping = build_blinded_packets(
        observations=observations,
        queries_by_id={q["query_id"]: q for q in queries},
        annotations_by_query_id={a["query_id"]: a for a in annotations},
        rubric=rubric,
        seed=42,
    )
    assert len(packets) == 2
    assert len(mapping) == 2
    forbidden_values = {"ollama", "llama3.2", "groq", "123.0", "0.001"}
    for pkt in packets:
        redacted = {k: v for k, v in pkt.items() if k != "blinding_notice"}
        blob = json.dumps(redacted).lower()
        for f in forbidden_values:
            assert f not in blob
    assert {m["observation_id"] for m in mapping} == {"obs-1", "obs-2"}


def test_import_assessments_and_missing_evidence(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    queries = read_jsonl(root / "data/research/fixtures/benchmark-queries.v1.jsonl")
    annotations = read_jsonl(root / "data/research/fixtures/query-annotations.v1.jsonl")
    observations = [
        {
            "observation_id": "obs-1",
            "query_id": queries[0]["query_id"],
            "status": "success",
            "evidence_class": "inference_observed",
            "execution_purpose": "empirical",
        }
    ]
    rubric = load_rubric(root / "configs/research/rubric.v1.json")
    packets, mapping = build_blinded_packets(
        observations=observations,
        queries_by_id={q["query_id"]: q for q in queries},
        annotations_by_query_id={a["query_id"]: a for a in annotations},
        rubric=rubric,
        seed=1,
    )
    mapping_path = tmp_path / "mapping.json"
    write_private_mapping(mapping_path, mapping, overwrite=True)
    template_path = tmp_path / "template.csv"
    write_assessment_template_csv(template_path, packets, overwrite=True)

    # fill template: mark required criteria as missing evidence
    import csv

    rows = list(csv.DictReader(template_path.open(encoding="utf-8")))
    for r in rows:
        r["assessor_id"] = "assessor1"
        r["evidence_state"] = "missing_evidence"
        r["score"] = ""
    with template_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    assessments = import_assessments_csv(
        csv_path=template_path,
        mapping_path=mapping_path,
        rubric=rubric,
        rubric_version="v1",
    )
    assert len(assessments) == 1
    assert assessments[0]["meets_minimum_quality"] is None


def test_import_detects_duplicate_assessment(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    queries = read_jsonl(root / "data/research/fixtures/benchmark-queries.v1.jsonl")
    annotations = read_jsonl(root / "data/research/fixtures/query-annotations.v1.jsonl")
    observations = [
        {
            "observation_id": "obs-1",
            "query_id": queries[0]["query_id"],
            "status": "success",
            "evidence_class": "inference_observed",
            "execution_purpose": "empirical",
        }
    ]
    rubric = load_rubric(root / "configs/research/rubric.v1.json")
    packets, mapping = build_blinded_packets(
        observations=observations,
        queries_by_id={q["query_id"]: q for q in queries},
        annotations_by_query_id={a["query_id"]: a for a in annotations},
        rubric=rubric,
        seed=1,
    )
    mapping_path = tmp_path / "mapping.json"
    write_private_mapping(mapping_path, mapping, overwrite=True)
    template_path = tmp_path / "template.csv"
    write_assessment_template_csv(template_path, packets, overwrite=True)
    import csv

    rows = list(csv.DictReader(template_path.open(encoding="utf-8")))
    for r in rows:
        r["assessor_id"] = "assessor1"
        r["evidence_state"] = "scored"
        r["score"] = "1"
    # duplicate rows by repeating the same blinded block
    dup = rows + rows
    with template_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(dup)
    import pytest

    from cortexroute.research.evaluation.assessment_workflow import AssessmentWorkflowError

    with pytest.raises(AssessmentWorkflowError, match="Duplicate"):
        import_assessments_csv(
            csv_path=template_path,
            mapping_path=mapping_path,
            rubric=rubric,
            rubric_version="v1",
        )
