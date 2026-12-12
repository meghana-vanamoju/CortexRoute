"""Leakage and duplicate detection."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass

from cortexroute.research.schemas.query import BenchmarkQuery
from cortexroute.research.schemas.split import DatasetSplitManifest


@dataclass(frozen=True)
class LeakageFinding:
    kind: str
    severity: str
    message: str
    query_ids: tuple[str, ...] = ()
    # Content-bound identity for review decisions. ``None`` for findings that
    # cannot be bound to query text (for example split-level leakage).
    fingerprint: str | None = None


def _finding_fingerprint(kind: str, query_ids: tuple[str, ...], texts: dict[str, str]) -> str:
    h = hashlib.sha256()
    h.update(kind.encode("utf-8"))
    for query_id in sorted(query_ids):
        h.update(b"\0")
        h.update(query_id.encode("utf-8"))
        h.update(b"\0")
        h.update(
            hashlib.sha256(texts.get(query_id, "").encode("utf-8")).hexdigest().encode("ascii")
        )
    return h.hexdigest()


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def char_ngrams(text: str, n: int = 3) -> set[str]:
    norm = normalize_text(text)
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def find_duplicates(
    queries: list[BenchmarkQuery], *, near_threshold: float = 0.9
) -> list[LeakageFinding]:
    findings: list[LeakageFinding] = []
    texts = {q.query_id: q.query_text for q in queries}
    by_exact: dict[str, list[str]] = defaultdict(list)
    by_norm: dict[str, list[str]] = defaultdict(list)
    for q in queries:
        by_exact[hashlib.sha256(q.query_text.encode("utf-8")).hexdigest()].append(q.query_id)
        by_norm[normalize_text(q.query_text)].append(q.query_id)
    for ids in by_exact.values():
        if len(ids) > 1:
            sorted_ids = tuple(sorted(ids))
            findings.append(
                LeakageFinding(
                    "exact_duplicate",
                    "error",
                    "Exact duplicate query text",
                    sorted_ids,
                    _finding_fingerprint("exact_duplicate", sorted_ids, texts),
                )
            )
    for ids in by_norm.values():
        if len(ids) > 1:
            sorted_ids = tuple(sorted(set(ids)))
            findings.append(
                LeakageFinding(
                    "normalized_duplicate",
                    "error",
                    "Normalized duplicate query text",
                    sorted_ids,
                    _finding_fingerprint("normalized_duplicate", sorted_ids, texts),
                )
            )

    # near-duplicate candidate reporting (heuristic, not proof)
    ngrams = {q.query_id: char_ngrams(q.query_text, 3) for q in queries}
    ids = sorted(ngrams)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            sim = jaccard(ngrams[a], ngrams[b])
            if sim >= near_threshold:
                pair = (a, b)
                findings.append(
                    LeakageFinding(
                        "near_duplicate_candidate",
                        "warning",
                        f"High n-gram similarity {sim:.3f}; researcher review required",
                        pair,
                        _finding_fingerprint("near_duplicate_candidate", pair, texts),
                    )
                )
    return findings


def find_split_leakage(manifest: DatasetSplitManifest) -> list[LeakageFinding]:
    findings: list[LeakageFinding] = []
    group_splits: dict[str, set[str]] = defaultdict(set)
    for a in manifest.assignments:
        group_splits[a.group_id].add(a.split.value)
    for gid, splits in group_splits.items():
        if len(splits) > 1:
            findings.append(
                LeakageFinding("group_split_overlap", "error", f"Group {gid} spans splits", (gid,))
            )
    return findings
