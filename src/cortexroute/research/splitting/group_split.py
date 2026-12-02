"""Deterministic group-aware splitting."""

from __future__ import annotations

import random
from collections import defaultdict
from datetime import UTC, datetime

from cortexroute.research.schemas.common import DatasetSplit
from cortexroute.research.schemas.query import BenchmarkQuery
from cortexroute.research.schemas.split import DatasetSplitManifest, SplitAssignment


def split_queries(
    queries: list[BenchmarkQuery],
    *,
    dataset_version: str,
    split_id: str,
    seed: int,
    ratios: dict[str, float] | None = None,
) -> DatasetSplitManifest:
    ratios = ratios or {"train": 0.7, "validation": 0.15, "test": 0.15}
    if set(ratios) != {"train", "validation", "test"}:
        raise ValueError("ratios must define train/validation/test")
    if any(r < 0 for r in ratios.values()) or abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("ratios must be non-negative and sum to 1")

    groups: dict[str, list[BenchmarkQuery]] = defaultdict(list)
    for q in queries:
        groups[q.group_id].append(q)
    group_ids = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    total = len(queries)
    targets = {k: ratios[k] * total for k in ratios}
    counts = {"train": 0, "validation": 0, "test": 0}
    assignments: list[SplitAssignment] = []

    ordered_groups = sorted(group_ids, key=lambda g: (-len(groups[g]), g))
    group_split: dict[str, DatasetSplit] = {}
    for gid in ordered_groups:
        gsize = len(groups[gid])
        split_name = max(
            ["train", "validation", "test"],
            key=lambda s: (targets[s] - counts[s], -{"train": 3, "validation": 2, "test": 1}[s], s),
        )
        group_split[gid] = DatasetSplit(split_name)
        counts[split_name] += gsize

    for q in sorted(queries, key=lambda x: x.query_id):
        assignments.append(
            SplitAssignment(
                query_id=q.query_id,
                group_id=q.group_id,
                split=group_split[q.group_id],
                intent="unknown",
                complexity="unknown",
            )
        )

    return DatasetSplitManifest.build(
        split_id=split_id,
        dataset_version=dataset_version,
        seed=seed,
        strategy="group_aware_deterministic",
        created_at_utc=datetime.now(UTC),
        assignments=tuple(assignments),
        ratios={k: float(v) for k, v in ratios.items()},
        notes="Achieved ratios depend on group constraints; report actual distribution.",
    )
