"""Load machine-readable deterministic check definitions (Stage 4B.6).

Definitions are frozen configuration, not evidence. They never execute model-generated
code and never produce assessment scores; objective checks only inspect text/structure.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OBJECTIVE_KINDS = frozenset(
    {
        "contains_any",
        "contains_all",
        "all_groups",
        "regex",
        "forbidden",
        "word_count",
        "sentence_count",
        "line_count",
        "char_count",
        "bullet_count",
        "each_nonempty_line_regex",
        "table_columns",
        "table_sorted_desc",
        "numeric_present",
    }
)
ASSESSABILITIES = frozenset({"objective", "subjective"})


class CheckDefinitionError(ValueError):
    pass


@dataclass(frozen=True)
class CheckDefinition:
    check_id: str
    assessability: str
    kind: str
    spec: dict[str, Any]

    @classmethod
    def from_mapping(cls, check_id: str, payload: Any) -> CheckDefinition:
        if not isinstance(check_id, str) or not check_id.strip():
            raise CheckDefinitionError("invalid check id")
        if not isinstance(payload, dict):
            raise CheckDefinitionError(f"check definition must be an object: {check_id}")
        assessability = payload.get("assessability")
        kind = payload.get("kind")
        if assessability not in ASSESSABILITIES:
            raise CheckDefinitionError(f"invalid assessability: {check_id}")
        if kind not in OBJECTIVE_KINDS | {"human_review"}:
            raise CheckDefinitionError(f"invalid check kind: {check_id}")
        if assessability == "objective" and kind not in OBJECTIVE_KINDS:
            raise CheckDefinitionError(f"objective check has non-objective kind: {check_id}")
        if assessability == "subjective" and kind != "human_review":
            raise CheckDefinitionError(f"subjective check must use human_review: {check_id}")
        spec = {k: v for k, v in payload.items() if k not in {"assessability", "kind"}}
        return cls(check_id=check_id, assessability=assessability, kind=kind, spec=spec)


@dataclass(frozen=True)
class CheckDefinitions:
    schema_version: str
    definitions_version: str
    generated_at_utc: str
    source_annotations_sha256: str
    notes: str
    evaluation_semantics: dict[str, Any]
    checks: dict[str, CheckDefinition]

    @classmethod
    def load(cls, path: Path) -> CheckDefinitions:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CheckDefinitionError(f"cannot read check definitions: {exc}") from exc
        if not isinstance(raw, dict):
            raise CheckDefinitionError("check definitions must be an object")
        required = {
            "schema_version",
            "definitions_version",
            "generated_at_utc",
            "source_annotations_sha256",
            "notes",
            "evaluation_semantics",
            "checks",
        }
        if set(raw) != required:
            raise CheckDefinitionError("unexpected check definition top-level keys")
        if raw["schema_version"] != "1.0":
            raise CheckDefinitionError("unsupported schema_version")
        checks_raw = raw["checks"]
        if not isinstance(checks_raw, dict) or not checks_raw:
            raise CheckDefinitionError("checks must be a non-empty mapping")
        checks = {
            key: CheckDefinition.from_mapping(key, value) for key, value in checks_raw.items()
        }
        return cls(
            schema_version=str(raw["schema_version"]),
            definitions_version=str(raw["definitions_version"]),
            generated_at_utc=str(raw["generated_at_utc"]),
            source_annotations_sha256=str(raw["source_annotations_sha256"]),
            notes=str(raw["notes"]),
            evaluation_semantics=dict(raw["evaluation_semantics"]),
            checks=checks,
        )

    def get(self, check_id: str) -> CheckDefinition:
        try:
            return self.checks[check_id]
        except KeyError as exc:
            raise CheckDefinitionError(f"unknown deterministic check: {check_id}") from exc
