#!/usr/bin/env python3
"""Stage 4B.6 objective deterministic assessment CLI (offline, no inference).

Reads preserved empirical observations and frozen annotations, evaluates only the
objectively assessable checks defined in an audited definition file, and emits
blinded objective results plus a separate blinded human-review queue for the
subjective checks. No model scores or quality labels are produced here.

Blinding contract: the emitted review artifacts contain only ``blinded_id``,
``query_id``, ``response_sha256`` and check outcomes/response text. They never
contain observation ids, response artifact paths, provider names, model names,
latency or cost. The blinded-id to observation-id join is written to a separate
explicitly private index file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cortexroute.research.dataset.io_jsonl import read_jsonl  # noqa: E402
from cortexroute.research.evaluation.check_definitions import CheckDefinitions  # noqa: E402
from cortexroute.research.evaluation.objective_checks import evaluate_checks  # noqa: E402
from cortexroute.research.harness.manifest_binding import sha256_file  # noqa: E402

IDENTITY_FIELDS = (
    "observation_id",
    "response_artifact_ref",
    "requested_model_key",
    "requested_provider",
    "actual_provider",
    "actual_served_model_id",
    "model_digest",
    "model_revision",
    "experiment_id",
    "end_to_end_latency_ms",
    "estimated_cost",
    "provider_reported_cost",
    "pricing_snapshot_ref",
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    body = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(f"{body}\n" if body else "", encoding="utf-8")


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_mapping(path: Path) -> list[dict]:
    """Accept either a JSON array of mapping records or JSONL mapping records."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return list(read_jsonl(path))
    if isinstance(payload, list):
        return [dict(row) for row in payload]
    if isinstance(payload, dict):
        return [dict(payload)]
    raise SystemExit("Refusing: mapping file must be a list of records or JSONL")


def _build_mapping(rows: list[dict]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    blinded_seen: dict[str, str] = {}
    for row in rows:
        if "observation_id" not in row or "blinded_id" not in row:
            raise SystemExit("Refusing: mapping rows require observation_id and blinded_id")
        observation_id = str(row["observation_id"])
        blinded_id = str(row["blinded_id"])
        if observation_id in mapping:
            raise SystemExit(f"Refusing: duplicate mapping observation_id: {observation_id}")
        if blinded_id in blinded_seen:
            raise SystemExit(f"Refusing: duplicate blinded_id in mapping: {blinded_id}")
        mapping[observation_id] = blinded_id
        blinded_seen[blinded_id] = observation_id
    return mapping


def _resolve_response_artifact(observation: dict, roots: list[Path]) -> Path:
    ref = observation.get("response_artifact_ref")
    if not isinstance(ref, str) or not ref:
        observation_id = observation.get("observation_id")
        raise SystemExit(f"Refusing: observation without response_artifact_ref: {observation_id}")
    for root in roots:
        candidate = root / ref
        if candidate.is_file():
            return candidate
    raise SystemExit(f"Refusing: response artifact not found under supplied roots: {ref}")


def _verify_response_artifact(observation: dict, roots: list[Path]) -> dict:
    """Fail closed unless the preserved artifact matches the aggregated observation."""
    artifact_path = _resolve_response_artifact(observation, roots)
    expected_sha = observation.get("response_sha256")
    actual_sha = sha256_file(artifact_path)
    if not isinstance(expected_sha, str) or actual_sha != expected_sha:
        raise SystemExit(f"Refusing: response artifact checksum mismatch: {artifact_path.name}")
    try:
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Refusing: unreadable response artifact: {artifact_path.name}") from exc
    if str(artifact.get("observation_id")) != str(observation.get("observation_id")):
        raise SystemExit(f"Refusing: response artifact observation mismatch: {artifact_path.name}")
    if artifact.get("response_text") != observation.get("response_text"):
        raise SystemExit(f"Refusing: response artifact text mismatch: {artifact_path.name}")
    if str(artifact.get("execution_purpose")) != str(observation.get("execution_purpose")):
        raise SystemExit(f"Refusing: response artifact purpose mismatch: {artifact_path.name}")
    if str(artifact.get("evidence_provenance")) != str(observation.get("evidence_class")):
        raise SystemExit(
            f"Refusing: response artifact evidence class mismatch: {artifact_path.name}"
        )
    if artifact.get("success") is not True:
        raise SystemExit(
            f"Refusing: response artifact is not a success record: {artifact_path.name}"
        )
    return artifact


def cmd_evaluate(args: argparse.Namespace) -> int:
    definitions = CheckDefinitions.load(Path(args.definitions))
    annotations_path = Path(args.annotations)
    if definitions.source_annotations_sha256 != sha256_file(annotations_path):
        raise SystemExit(
            "Refusing: check definitions are not bound to the supplied annotations file"
        )
    annotations = {str(a["query_id"]): a for a in read_jsonl(annotations_path)}
    observations = read_jsonl(Path(args.observations))
    mapping = _build_mapping(_load_mapping(Path(args.mapping)))
    response_roots = [Path(p) for p in (getattr(args, "response_root", None) or [])]
    if not response_roots:
        raise SystemExit(
            "Refusing: at least one --response-root is required for integrity checking"
        )

    objective_rows: list[dict] = []
    subjective_rows: list[dict] = []
    private_rows: list[dict] = []
    skipped: dict[str, int] = {}
    assessed = 0
    for obs in observations:
        skip_reason = _skip_reason(obs)
        if skip_reason is not None:
            skipped[skip_reason] = skipped.get(skip_reason, 0) + 1
            continue
        obs_id = str(obs["observation_id"])
        blinded_id = mapping.get(obs_id)
        if blinded_id is None:
            raise SystemExit(f"Missing blinded id for observation: {obs_id}")
        query_id = str(obs["query_id"])
        annotation = annotations.get(query_id)
        if annotation is None:
            raise SystemExit(f"Missing frozen annotation for query: {query_id}")
        _verify_response_artifact(obs, response_roots)
        checks = [str(c) for c in annotation.get("deterministic_checks", [])]
        text = str(obs.get("response_text", ""))
        outcomes = evaluate_checks(text=text, check_ids=checks, definitions=definitions)
        assessed += 1
        private_rows.append(
            {
                "blinded_id": blinded_id,
                "observation_id": obs_id,
                "query_id": query_id,
                "response_artifact_ref": obs.get("response_artifact_ref"),
                "response_sha256": obs.get("response_sha256"),
            }
        )
        for outcome in outcomes:
            if outcome.assessability == "objective":
                objective_rows.append(
                    {
                        "blinded_id": blinded_id,
                        "query_id": query_id,
                        "response_sha256": obs.get("response_sha256"),
                        **outcome.as_dict(),
                    }
                )
            else:
                subjective_rows.append(
                    {
                        "blinded_id": blinded_id,
                        "query_id": query_id,
                        "response_sha256": obs.get("response_sha256"),
                        "check_id": outcome.check_id,
                        "reason": outcome.detail,
                        "response_text": text,
                    }
                )

    _assert_blinded(objective_rows, "objective-results")
    _assert_blinded(subjective_rows, "subjective-review")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)
    results_path = out_dir / "objective-results.jsonl"
    subjective_path = out_dir / "subjective-review.jsonl"
    private_index_path = out_dir / "private-observation-index.json"
    manifest_path = out_dir / "deterministic-assessment-manifest.json"
    _write_jsonl(results_path, objective_rows)
    _write_jsonl(subjective_path, subjective_rows)
    _write_json(
        private_index_path,
        {
            "schema_version": "1.0",
            "classification": "private_identifier_index",
            "note": (
                "Private join between blinded ids and preserved observations. "
                "Must not be shared with reviewers."
            ),
            "rows": private_rows,
        },
    )
    _write_json(
        manifest_path,
        {
            "schema_version": "1.0",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "definitions_path": str(Path(args.definitions).resolve()),
            "definitions_version": definitions.definitions_version,
            "definitions_sha256": sha256_file(Path(args.definitions)),
            "observations_path": str(Path(args.observations).resolve()),
            "observations_sha256": sha256_file(Path(args.observations)),
            "annotations_path": str(Path(args.annotations).resolve()),
            "annotations_sha256": sha256_file(annotations_path),
            "mapping_path": str(Path(args.mapping).resolve()),
            "mapping_sha256": sha256_file(Path(args.mapping)),
            "response_roots": [str(p.resolve()) for p in response_roots],
            "response_artifact_verification": "passed_for_all_assessed_observations",
            "observations_total": len(observations),
            "observations_assessed": assessed,
            "observations_skipped": skipped,
            "objective_results": len(objective_rows),
            "subjective_items": len(subjective_rows),
            "artifacts": {
                "objective-results.jsonl": "blinded",
                "subjective-review.jsonl": "blinded",
                "private-observation-index.json": "private",
                "deterministic-assessment-manifest.json": "private",
            },
            "note": (
                "Objective results are deterministic text/structure outcomes only; "
                "no quality score, assessment rating or suitability label is produced. "
                "Subjective items require owner/human review."
            ),
        },
    )
    for path in (results_path, subjective_path, private_index_path, manifest_path):
        os.chmod(path, 0o600)
    print(
        json.dumps(
            {
                "objective_results": len(objective_rows),
                "subjective_items": len(subjective_rows),
                "observations_assessed": assessed,
                "observations_skipped": skipped,
                "output_dir": str(out_dir),
            },
            indent=2,
        )
    )
    return 0


def _skip_reason(observation: dict) -> str | None:
    if str(observation.get("execution_purpose", "")) != "empirical":
        return "not_empirical_purpose"
    if str(observation.get("evidence_class", "")) != "inference_observed":
        return "not_inference_observed"
    if str(observation.get("status", "")) != "success":
        return "not_success"
    return None


def _assert_blinded(rows: list[dict], label: str) -> None:
    for row in rows:
        for field in IDENTITY_FIELDS:
            if field in row:
                raise SystemExit(f"Refusing: {label} row leaks identity field: {field}")
        serialized = json.dumps(row, ensure_ascii=False).casefold()
        for token in ("ollama", "qwen", "llama", "gemma", "mistral"):
            if token in serialized:
                raise SystemExit(f"Refusing: {label} row leaks model/provider token: {token}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("evaluate", help="Run objective deterministic checks (offline)")
    p.add_argument("--observations", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--mapping", required=True)
    p.add_argument("--definitions", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--response-root",
        action="append",
        required=True,
        help="Evidence root containing the preserved response artifacts (repeatable)",
    )
    p.set_defaults(func=cmd_evaluate)
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
