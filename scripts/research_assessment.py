#!/usr/bin/env python3
"""Blinded assessment packet generation and import (Stage 4B.1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cortexroute.research.dataset.io_jsonl import read_jsonl  # noqa: E402
from cortexroute.research.evaluation.assessment_workflow import (  # noqa: E402
    build_blinded_packets,
    import_assessments_csv,
    load_rubric,
    write_assessment_template_csv,
    write_assessments_jsonl,
    write_packets_jsonl,
    write_private_mapping,
)


def _index_by(rows: list[dict], key: str) -> dict[str, dict]:
    return {str(r.get(key)): r for r in rows if r.get(key)}


def cmd_packets(args: argparse.Namespace) -> int:
    observations = read_jsonl(Path(args.observations))
    queries = read_jsonl(Path(args.queries))
    annotations = read_jsonl(Path(args.annotations))
    rubric = load_rubric(Path(args.rubric))
    packets, mapping = build_blinded_packets(
        observations=observations,
        queries_by_id=_index_by(queries, "query_id"),
        annotations_by_query_id=_index_by(annotations, "query_id"),
        rubric=rubric,
        seed=args.seed,
    )
    write_packets_jsonl(Path(args.packets_out), packets, overwrite=args.overwrite)
    write_private_mapping(Path(args.mapping_out), mapping, overwrite=args.overwrite)
    if args.template_out:
        write_assessment_template_csv(Path(args.template_out), packets, overwrite=args.overwrite)
    print(json.dumps({"packets": len(packets), "mapping": len(mapping)}, indent=2))
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    rubric = load_rubric(Path(args.rubric))
    assessments = import_assessments_csv(
        csv_path=Path(args.csv),
        mapping_path=Path(args.mapping),
        rubric=rubric,
        rubric_version=args.rubric_version,
    )
    out = Path(args.assessments_out)
    write_assessments_jsonl(out, assessments, overwrite=args.overwrite)
    print(json.dumps({"assessments": len(assessments), "output": str(out)}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("packets", help="Generate blinded assessment packets")
    p.add_argument("--observations", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--rubric", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--packets-out", required=True)
    p.add_argument("--mapping-out", required=True)
    p.add_argument("--template-out", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_packets)

    p = sub.add_parser("import", help="Import completed assessment CSV")
    p.add_argument("--csv", required=True)
    p.add_argument("--mapping", required=True)
    p.add_argument("--rubric", required=True)
    p.add_argument("--rubric-version", required=True)
    p.add_argument("--assessments-out", required=True)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_import)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
