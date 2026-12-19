"""Safe deterministic evaluation for objectively assessable pilot checks.

No model-generated code is executed. Only bounded string, regex and table-structure
operations are supported. Subjective checks are never scored here; they are returned
as human-review items.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from cortexroute.research.evaluation.check_definitions import CheckDefinition, CheckDefinitions


@dataclass(frozen=True)
class CheckOutcome:
    check_id: str
    assessability: str
    kind: str
    passed: bool | None
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "assessability": self.assessability,
            "kind": self.kind,
            "passed": self.passed,
            "detail": self.detail,
        }


def _flag_regex(spec: dict[str, Any]) -> int:
    flags = 0
    if "ignore_case" in spec.get("flags", []):
        flags |= re.IGNORECASE
    return flags


def _has(text: str, term: str, ignore_case: bool, *, word: bool = False) -> bool:
    if word:
        pattern = r"(?<![\w])" + re.escape(term) + r"(?![\w])"
        return re.search(pattern, text, re.IGNORECASE if ignore_case else 0) is not None
    if ignore_case:
        return term.casefold() in text.casefold()
    return term in text


def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text, flags=re.UNICODE))


def _sentence_count(text: str) -> int:
    return len(re.findall(r"[.!?।](?=\s|$)", text))


def _nonempty_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


def _bullet_lines(text: str) -> list[str]:
    return [line for line in _nonempty_lines(text) if re.match(r"^\s*[-*]\s+", line)]


def _table_rows(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    after_separator = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if cells and all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells):
            after_separator = True
            continue
        if after_separator and cells:
            rows.append(cells)
    return rows


def _evaluate_objective(definition: CheckDefinition, text: str) -> tuple[bool, str]:
    spec = definition.spec
    kind = definition.kind
    ignore_case = "ignore_case" in spec.get("flags", [])
    if kind == "contains_any":
        terms = spec.get("terms")
        if not isinstance(terms, list) or not terms:
            raise ValueError("contains_any requires terms")
        word = spec.get("matching") == "word"
        hit = next((t for t in terms if _has(text, str(t), ignore_case, word=word)), None)
        return hit is not None, f"matched={hit!r}" if hit else "no term matched"
    if kind == "contains_all":
        terms = spec.get("terms")
        if not isinstance(terms, list) or not terms:
            raise ValueError("contains_all requires terms")
        word = spec.get("matching") == "word"
        missing = [t for t in terms if not _has(text, str(t), ignore_case, word=word)]
        return not missing, "all present" if not missing else f"missing={missing[:5]}"
    if kind == "all_groups":
        groups = spec.get("groups")
        if not isinstance(groups, list) or not groups:
            raise ValueError("all_groups requires groups")
        flags = _flag_regex(spec)
        failures = []
        for group in groups:
            if not isinstance(group, list) or not group:
                raise ValueError("all_groups group must be a non-empty list")
            if not any(re.search(str(p), text, flags) for p in group):
                failures.append(group)
        return (
            not failures,
            "all groups matched" if not failures else f"unmatched_groups={failures}",
        )
    if kind == "regex":
        pattern = spec.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("regex requires pattern")
        matched = re.search(pattern, text, _flag_regex(spec)) is not None
        return matched, "matched" if matched else "no_match"
    if kind == "forbidden":
        terms = spec.get("terms")
        if not isinstance(terms, list) or not terms:
            raise ValueError("forbidden requires terms")
        found = [
            t
            for t in terms
            if re.search(
                r"(?<![\w])" + re.escape(str(t)) + r"(?![\w])",
                text,
                re.IGNORECASE if ignore_case else 0,
            )
        ]
        return not found, "none present" if not found else f"found={found[:5]}"
    if kind == "numeric_present":
        values = spec.get("values")
        if not isinstance(values, list) or not values:
            raise ValueError("numeric_present requires values")
        found = []
        for value in values:
            escaped = re.escape(str(value)).replace(r"\ ", r"\s+")
            pattern = r"(?<![\d./])" + escaped + r"(?![\d])(?![./]\d)"
            if re.search(pattern, text) is not None:
                found.append(value)
        return bool(found), f"found={found}" if found else "no expected value present"
    if kind == "word_count":
        count = _word_count(text)
        lo = spec.get("min", 0)
        hi = spec.get("max")
        passed = int(lo) <= count and (hi is None or count <= int(hi))
        return passed, f"word_count={count}"
    if kind == "sentence_count":
        count = _sentence_count(text)
        lo = spec.get("min", 0)
        hi = spec.get("max")
        passed = int(lo) <= count and (hi is None or count <= int(hi))
        return passed, f"sentence_count={count}"
    if kind == "line_count":
        count = len(_nonempty_lines(text))
        lo = spec.get("min", 0)
        hi = spec.get("max")
        passed = int(lo) <= count and (hi is None or count <= int(hi))
        return passed, f"line_count={count}"
    if kind == "char_count":
        char = spec.get("char")
        if not isinstance(char, str) or len(char) != 1:
            raise ValueError("char_count requires a single character")
        count = text.count(char)
        lo = spec.get("min", 0)
        hi = spec.get("max")
        passed = int(lo) <= count and (hi is None or count <= int(hi))
        return passed, f"count={count}"
    if kind == "bullet_count":
        count = len(_bullet_lines(text))
        lo = spec.get("min", 0)
        hi = spec.get("max")
        passed = int(lo) <= count and (hi is None or count <= int(hi))
        return passed, f"bullet_count={count}"
    if kind == "each_nonempty_line_regex":
        pattern = spec.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("each_nonempty_line_regex requires pattern")
        lines = _nonempty_lines(text)
        bad = [line for line in lines if re.search(pattern, line) is None]
        return bool(
            lines
        ) and not bad, "all lines matched" if not bad else f"unmatched_lines={bad[:3]}"
    if kind == "table_columns":
        rows = _table_rows(text)
        if not rows:
            return False, "no_table_rows"
        expected = int(spec["count"])
        counts = [len(row) for row in rows]
        return all(c == expected for c in counts), f"columns={counts}"
    if kind == "table_sorted_desc":
        rows = _table_rows(text)
        raw_idx = spec.get("numeric_column")
        idx = int(raw_idx) if raw_idx is not None else 1
        nums: list[float] = []
        for row in rows:
            if len(row) <= idx:
                return False, "missing_column"
            try:
                nums.append(float(row[idx]))
            except ValueError:
                return False, "non_numeric_value"
        if len(nums) < 2:
            return False, "insufficient_rows"
        passed = all(a >= b for a, b in itertools.pairwise(nums))
        return passed, f"values={nums}"
    raise ValueError(f"unsupported objective check kind: {kind}")


def evaluate_checks(
    *, text: str, check_ids: Sequence[str], definitions: CheckDefinitions
) -> list[CheckOutcome]:
    outcomes: list[CheckOutcome] = []
    for check_id in check_ids:
        definition = definitions.get(check_id)
        if definition.assessability == "subjective":
            outcomes.append(
                CheckOutcome(
                    check_id=check_id,
                    assessability="subjective",
                    kind="human_review",
                    passed=None,
                    detail=str(definition.spec.get("reason", "subjective")),
                )
            )
            continue
        passed, detail = _evaluate_objective(definition, text)
        outcomes.append(
            CheckOutcome(
                check_id=check_id,
                assessability="objective",
                kind=definition.kind,
                passed=bool(passed),
                detail=detail,
            )
        )
    return outcomes
