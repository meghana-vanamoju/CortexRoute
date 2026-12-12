#!/usr/bin/env python3
"""Offline dataset authoring, validation, and split tooling (Stage 4B.1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cortexroute.research.dataset.io_jsonl import write_jsonl  # noqa: E402
from cortexroute.research.dataset.tooling import (  # noqa: E402
    build_split,
    import_csv_to_records,
    validate_dataset,
    write_template_csv,
    write_validation_outputs,
)
from cortexroute.research.schemas.provenance import PilotProvenanceMode  # noqa: E402


def cmd_template(args: argparse.Namespace) -> int:
    path = Path(args.output)
    write_template_csv(path, dataset_version=args.dataset_version, overwrite=args.overwrite)
    print(path)
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    queries, annotations = import_csv_to_records(Path(args.csv))
    q_path = Path(args.queries_out)
    a_path = Path(args.annotations_out)
    write_jsonl(q_path, queries, overwrite=args.overwrite)
    write_jsonl(a_path, annotations, overwrite=args.overwrite)
    print(f"queries={q_path} count={len(queries)}")
    print(f"annotations={a_path} count={len(annotations)}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    report, findings, coverage = validate_dataset(
        queries_path=Path(args.queries),
        annotations_path=Path(args.annotations),
        dataset_version=args.dataset_version,
        duplicate_reviews_path=Path(args.duplicate_reviews) if args.duplicate_reviews else None,
        strict_pilot=args.strict_pilot,
        pilot_provenance=(
            PilotProvenanceMode(args.pilot_provenance) if args.pilot_provenance else None
        ),
        provenance_record_path=(Path(args.provenance_record) if args.provenance_record else None),
    )
    report_path = Path(args.report_out)
    review_path = Path(args.duplicate_reviews_out) if args.duplicate_reviews_out else None
    write_validation_outputs(
        report=report,
        findings=findings,
        report_path=report_path,
        duplicate_review_path=review_path,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {"status": report.status, "counts": report.counts, "coverage": coverage}, indent=2
        )
    )
    print(f"report={report_path}")
    if review_path:
        print(f"duplicate_reviews={review_path}")
    return 0 if report.status == "pass" else 2


def cmd_split(args: argparse.Namespace) -> int:
    manifest = build_split(
        queries_path=Path(args.queries),
        annotations_path=Path(args.annotations),
        dataset_version=args.dataset_version,
        split_id=args.split_id,
        seed=args.seed,
    )
    out = Path(args.output)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("template", help="Write blank CSV authoring template")
    p.add_argument("--output", required=True)
    p.add_argument("--dataset-version", default="pilot-v1")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_template)

    p = sub.add_parser("import", help="Import completed CSV to validated JSONL")
    p.add_argument("--csv", required=True)
    p.add_argument("--queries-out", required=True)
    p.add_argument("--annotations-out", required=True)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("validate", help="Validate dataset and emit report")
    p.add_argument("--queries", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--dataset-version", required=True)
    p.add_argument("--report-out", required=True)
    p.add_argument("--duplicate-reviews", default=None)
    p.add_argument("--duplicate-reviews-out", default=None)
    p.add_argument(
        "--strict-pilot",
        action="store_true",
        help="Enforce the fixed 8x3 pilot dataset contract (human-authored by default)",
    )
    p.add_argument(
        "--pilot-provenance",
        choices=[m.value for m in PilotProvenanceMode],
        default=None,
        help="Declared pilot authorship mode; requires --strict-pilot",
    )
    p.add_argument(
        "--provenance-record",
        default=None,
        help="Path to the explicit AI-assisted provenance record (JSON)",
    )
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("split", help="Generate group-aware split manifest")
    p.add_argument("--queries", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--dataset-version", required=True)
    p.add_argument("--split-id", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_split)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
