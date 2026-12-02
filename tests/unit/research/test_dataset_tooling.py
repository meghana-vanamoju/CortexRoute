import json
from pathlib import Path

import pytest

from cortexroute.research.dataset.io_jsonl import read_jsonl, write_jsonl
from cortexroute.research.dataset.tooling import (
    DatasetToolingError,
    build_split,
    import_csv_to_records,
    validate_dataset,
    write_template_csv,
    write_validation_outputs,
)


def _write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    import csv

    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_template_import_validate_and_split(tmp_path: Path) -> None:
    tpl = tmp_path / "tpl.csv"
    write_template_csv(tpl, dataset_version="pilot-v1")
    # Fill all rows minimally
    import csv

    rows = list(csv.DictReader(tpl.open(encoding="utf-8")))
    for i, row in enumerate(rows, start=1):
        row["query_text"] = f"Human authored query {i} about {row['intent']} {row['complexity']}."
        row["created_by"] = "researcher"
        row["annotator_id"] = "researcher"
        row["complexity_rationale"] = "Decision-time observable rationale."
    _write_csv(tpl, rows, list(rows[0].keys()))

    queries, annotations = import_csv_to_records(tpl)
    q_path = tmp_path / "queries.jsonl"
    a_path = tmp_path / "annotations.jsonl"
    write_jsonl(q_path, queries, overwrite=True)
    write_jsonl(a_path, annotations, overwrite=True)

    report, findings, _cov = validate_dataset(
        queries_path=q_path, annotations_path=a_path, dataset_version="pilot-v1"
    )
    # near-duplicate candidates may be warnings but our text is similar; handle by review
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
        r["reviewer"] = "tester"
    review_path.write_text(json.dumps(reviews), encoding="utf-8")

    report2, _, cov2 = validate_dataset(
        queries_path=q_path,
        annotations_path=a_path,
        dataset_version="pilot-v1",
        duplicate_reviews_path=review_path,
    )
    assert cov2["complete_8x3"] is True
    assert report2.status == "pass"

    split = build_split(
        queries_path=q_path,
        annotations_path=a_path,
        dataset_version="pilot-v1",
        split_id="split-pilot-v1",
        seed=42,
    )
    assert split["split_id"] == "split-pilot-v1"
    assert len(split["assignments"]) == 24


def test_import_rejects_malformed_csv(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("query_id,query_text\n1,hello\n", encoding="utf-8")
    with pytest.raises(DatasetToolingError):
        import_csv_to_records(bad)


def test_validate_reports_missing_annotations(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    src_q = root / "data/research/fixtures/benchmark-queries.v1.jsonl"
    src_a = root / "data/research/fixtures/query-annotations.v1.jsonl"
    q = read_jsonl(src_q)
    a = read_jsonl(src_a)
    a.pop()  # remove one
    q_path = tmp_path / "q.jsonl"
    a_path = tmp_path / "a.jsonl"
    write_jsonl(q_path, q, overwrite=True)
    write_jsonl(a_path, a, overwrite=True)
    report, _, cov = validate_dataset(
        queries_path=q_path, annotations_path=a_path, dataset_version="pilot-v1"
    )
    assert report.status == "fail"
    assert cov["missing_annotations"] or report.counts["annotations"] == 23


def test_validate_flags_near_duplicate_review_required(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    q = read_jsonl(root / "data/research/fixtures/benchmark-queries.v1.jsonl")
    a = read_jsonl(root / "data/research/fixtures/query-annotations.v1.jsonl")
    # create near duplicate by copying text (long enough for n-gram threshold)
    from cortexroute.research.schemas.query import BenchmarkQuery

    base = (
        "Explain the main differences between supervised and unsupervised learning "
        "in machine learning, including one practical example for each approach."
    )
    q[0]["query_text"] = base
    q[0] = BenchmarkQuery.build(
        **{k: v for k, v in q[0].items() if k != "checksum_sha256"}
    ).model_dump(mode="json")
    q[1]["query_text"] = base.replace("practical example", "practical sample")
    q[1] = BenchmarkQuery.build(
        **{k: v for k, v in q[1].items() if k != "checksum_sha256"}
    ).model_dump(mode="json")
    q_path = tmp_path / "q.jsonl"
    a_path = tmp_path / "a.jsonl"
    write_jsonl(q_path, q, overwrite=True)
    write_jsonl(a_path, a, overwrite=True)
    report, findings, _ = validate_dataset(
        queries_path=q_path, annotations_path=a_path, dataset_version="pilot-v1"
    )
    assert any(f.kind == "near_duplicate_candidate" for f in findings)
    assert report.status == "fail"


def test_validate_flags_incomplete_coverage(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    q = read_jsonl(root / "data/research/fixtures/benchmark-queries.v1.jsonl")
    a = read_jsonl(root / "data/research/fixtures/query-annotations.v1.jsonl")
    # remove one query+annotation
    q = q[:-1]
    a = a[:-1]
    write_jsonl(tmp_path / "q.jsonl", q, overwrite=True)
    write_jsonl(tmp_path / "a.jsonl", a, overwrite=True)
    _report, _, cov = validate_dataset(
        queries_path=tmp_path / "q.jsonl",
        annotations_path=tmp_path / "a.jsonl",
        dataset_version="pilot-v1",
    )
    assert cov["complete_8x3"] is False


def test_validate_flags_sensitivity_policy_violation(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    q = read_jsonl(root / "data/research/fixtures/benchmark-queries.v1.jsonl")
    a = read_jsonl(root / "data/research/fixtures/query-annotations.v1.jsonl")
    from cortexroute.research.schemas.annotation import QueryAnnotation
    from cortexroute.research.schemas.query import BenchmarkQuery

    q0 = dict(q[0])
    q0["content_policy"] = "public_fixture"
    q[0] = BenchmarkQuery.build(
        **{k: v for k, v in q0.items() if k != "checksum_sha256"}
    ).model_dump(mode="json")
    a0 = dict(a[0])
    a0["sensitivity_class"] = "high"
    a[0] = QueryAnnotation.build(
        **{k: v for k, v in a0.items() if k != "checksum_sha256"}
    ).model_dump(mode="json")
    write_jsonl(tmp_path / "q.jsonl", q, overwrite=True)
    write_jsonl(tmp_path / "a.jsonl", a, overwrite=True)
    report, _, _ = validate_dataset(
        queries_path=tmp_path / "q.jsonl",
        annotations_path=tmp_path / "a.jsonl",
        dataset_version="pilot-v1",
    )
    assert report.status == "fail"
    assert any(i.code == "sensitivity_policy_violation" for i in report.issues)


def test_validate_detects_duplicate_query_ids(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    q = read_jsonl(root / "data/research/fixtures/benchmark-queries.v1.jsonl")
    a = read_jsonl(root / "data/research/fixtures/query-annotations.v1.jsonl")
    q.append(q[0])  # duplicate
    write_jsonl(tmp_path / "q.jsonl", q, overwrite=True)
    write_jsonl(tmp_path / "a.jsonl", a, overwrite=True)
    report, _, _ = validate_dataset(
        queries_path=tmp_path / "q.jsonl",
        annotations_path=tmp_path / "a.jsonl",
        dataset_version="pilot-v1",
    )
    assert report.status == "fail"
    assert any(i.code == "duplicate_query_id" for i in report.issues)
