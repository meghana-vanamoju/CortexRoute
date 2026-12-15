import csv
import json
from pathlib import Path

from cortexroute.research.dataset.io_jsonl import write_jsonl
from cortexroute.research.dataset.tooling import (
    build_split,
    import_csv_to_records,
    validate_dataset,
    write_template_csv,
    write_validation_outputs,
)
from cortexroute.research.evaluation.assessment_workflow import (
    build_blinded_packets,
    import_assessments_csv,
    load_rubric,
    write_assessment_template_csv,
    write_private_mapping,
)
from cortexroute.research.harness.runner import ResearchRunner
from cortexroute.research.schemas.common import EvidenceMode
from cortexroute.research.schemas.manifest import ExperimentManifest


def _fill_template(path: Path) -> None:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    for i, row in enumerate(rows, start=1):
        row["query_text"] = (
            f"Synthetic test fixture query {i} for {row['intent']} {row['complexity']}."
        )
        row["created_by"] = "test-fixture"
        row["annotator_id"] = "test-fixture"
        row["source_type"] = "synthetic_fixture"
        row["content_policy"] = "public_fixture"
        row["complexity_rationale"] = "Synthetic fixture rationale."
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def test_stage4b1_offline_workflow(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    # 1) template
    tpl = tmp_path / "template.csv"
    write_template_csv(tpl, dataset_version="pilot-v1", overwrite=True)
    _fill_template(tpl)

    # 2) import
    queries, annotations = import_csv_to_records(tpl)
    q_path = tmp_path / "queries.jsonl"
    a_path = tmp_path / "annotations.jsonl"
    write_jsonl(q_path, queries, overwrite=True)
    write_jsonl(a_path, annotations, overwrite=True)

    # 3) validate + duplicate review
    report, findings, _ = validate_dataset(
        queries_path=q_path, annotations_path=a_path, dataset_version="pilot-v1"
    )
    review_path = tmp_path / "dup_reviews.json"
    write_validation_outputs(
        report=report,
        findings=findings,
        report_path=tmp_path / "report.json",
        duplicate_review_path=review_path,
        overwrite=True,
    )
    reviews = json.loads(review_path.read_text(encoding="utf-8"))
    for r in reviews:
        r["review_status"] = "accepted"
        r["reviewer"] = "test-fixture-reviewer"
    review_path.write_text(json.dumps(reviews), encoding="utf-8")
    report2, _, _ = validate_dataset(
        queries_path=q_path,
        annotations_path=a_path,
        dataset_version="pilot-v1",
        duplicate_reviews_path=review_path,
    )
    assert report2.status == "pass"

    # 4) manifest/split
    split = build_split(
        queries_path=q_path,
        annotations_path=a_path,
        dataset_version="pilot-v1",
        split_id="split-v1",
        seed=42,
    )
    assert len(split["assignments"]) == 24

    # 5) mock/simulated observations (offline only)
    manifest = ExperimentManifest.build(
        experiment_id="exp-stage4b1-demo",
        git_commit="aaf4eb4",
        dataset_version="pilot-v1",
        query_manifest_ref="data/research/fixtures/benchmark-queries.v1.jsonl",
        allowed_models=("ollama/llama3.2:latest", "groq/openai/gpt-oss-20b"),
        allowed_providers=("ollama", "groq"),
        execution_mode=EvidenceMode.SIMULATION,
        authorization={
            "approval_id": "test-fixture",
            "approver": "test-fixture",
            "scope": "offline-simulation",
            "expires_at_utc": "2099-01-01T00:00:00Z",
            "dry_run": True,
        },
        limits={
            "max_requests": 10,
            "max_requests_per_model": {},
            "max_estimated_cost_usd_per_request": "0",
            "max_estimated_cost_usd_aggregate": "1",
            "timeout_seconds": 30,
            "max_input_chars": 20000,
            "max_output_tokens": 512,
            "cloud_concurrency": 1,
        },
        pricing_snapshot_ref=None,
        random_seed=42,
        repetitions=1,
        environment_policy={
            "local_execution_sequential": True,
            "warm_cold_policy": "documented",
            "quota_checks_required": True,
            "retries_enabled": False,
            "fallback_enabled": False,
        },
        created_at_utc="2026-01-01T00:00:00Z",
        status="planned",
    )
    runner = ResearchRunner(manifest, workspace=tmp_path / "ws")
    observations = []
    for q in queries[:2]:
        obs = runner.run_simulation(
            query_id=q["query_id"],
            model_key="ollama/llama3.2:latest",
            repetition=1,
            config_hash="cfg-test-1",
            input_text=q["query_text"],
            estimated_cost_usd="0",
        )
        observations.append(obs.model_dump(mode="json"))
    obs_path = tmp_path / "observations.jsonl"
    write_jsonl(obs_path, observations, overwrite=True)

    # 6) blinded assessment packets (test fixture records; not real research evidence)
    rubric = load_rubric(root / "configs/research/rubric.v1.json")
    packet_obs = []
    for i, q in enumerate(queries[:2], start=1):
        packet_obs.append(
            {
                "observation_id": f"obs-{i}",
                "query_id": q["query_id"],
                "requested_model_key": "ollama/llama3.2:latest",
                "status": "success",
                "execution_purpose": "empirical",
                "evidence_class": "inference_observed",
            }
        )
    packets, mapping = build_blinded_packets(
        observations=packet_obs,
        queries_by_id={q["query_id"]: q for q in queries},
        annotations_by_query_id={a["query_id"]: a for a in annotations},
        rubric=rubric,
        seed=42,
    )
    mapping_path = tmp_path / "mapping.json"
    write_private_mapping(mapping_path, mapping, overwrite=True)
    template_path = tmp_path / "assess_template.csv"
    write_assessment_template_csv(template_path, packets, overwrite=True)

    # 7) assessment import (automated test fixture evidence - explicitly not human empirical)
    rows = list(csv.DictReader(template_path.open(encoding="utf-8")))
    for r in rows:
        r["assessor_id"] = "test-fixture-assessor"
        r["assessment_type"] = "deterministic"
        r["evidence_state"] = "scored"
        r["score"] = str(min(1.0, float(r["max_score"])))
    with template_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    assessments = import_assessments_csv(
        csv_path=template_path, mapping_path=mapping_path, rubric=rubric, rubric_version="v1"
    )
    assert len(assessments) == 2
    assert all(a["assessment_type"] == "deterministic" for a in assessments)
