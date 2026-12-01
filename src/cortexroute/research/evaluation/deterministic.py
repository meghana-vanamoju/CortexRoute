"""Deterministic evaluation checks. No arbitrary code execution."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class CheckResult:
    check_id: str
    passed: bool
    detail: str


def exact_match(expected: str, actual: str) -> CheckResult:
    ok = expected.strip() == actual.strip()
    return CheckResult("exact_match", ok, "exact match" if ok else "mismatch")


def contains_required_terms(actual: str, terms: list[str]) -> CheckResult:
    missing = [t for t in terms if t.lower() not in actual.lower()]
    ok = not missing
    return CheckResult("required_terms", ok, "ok" if ok else f"missing:{','.join(missing[:5])}")


def length_bounds(actual: str, *, min_chars: int = 0, max_chars: int = 100_000) -> CheckResult:
    n = len(actual)
    ok = min_chars <= n <= max_chars
    return CheckResult("length_bounds", ok, f"length={n}")


def json_valid(actual: str) -> CheckResult:
    try:
        json.loads(actual)
        return CheckResult("json_valid", True, "valid json")
    except Exception as exc:  # noqa: BLE001
        return CheckResult("json_valid", False, f"invalid_json:{type(exc).__name__}")


def regex_match(actual: str, pattern: str) -> CheckResult:
    try:
        ok = re.search(pattern, actual, flags=re.MULTILINE) is not None
        return CheckResult("regex_match", ok, "matched" if ok else "no_match")
    except re.error as exc:
        return CheckResult("regex_match", False, f"invalid_pattern:{exc}")


def python_syntax_valid(actual: str) -> CheckResult:
    """Safe syntax-only check. Does not execute code."""
    try:
        ast.parse(actual)
        return CheckResult("python_syntax_valid", True, "syntax_ok")
    except SyntaxError as exc:
        return CheckResult("python_syntax_valid", False, f"syntax_error:{exc.lineno}")


def run_deterministic_checks(
    *,
    actual: str,
    expected: str | None = None,
    required_terms: list[str] | None = None,
    min_chars: int | None = None,
    max_chars: int | None = None,
    json_required: bool = False,
    regex_pattern: str | None = None,
    python_syntax: bool = False,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    if expected is not None:
        results.append(exact_match(expected, actual))
    if required_terms:
        results.append(contains_required_terms(actual, required_terms))
    if min_chars is not None or max_chars is not None:
        results.append(
            length_bounds(actual, min_chars=min_chars or 0, max_chars=max_chars or 100_000)
        )
    if json_required:
        results.append(json_valid(actual))
    if regex_pattern:
        results.append(regex_match(actual, regex_pattern))
    if python_syntax:
        results.append(python_syntax_valid(actual))
    return results
