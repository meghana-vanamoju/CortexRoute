"""Unit tests for the trusted versioned pricing snapshot loader."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from cortexroute.domain import RegistryError
from cortexroute.registry import (
    load_pricing_snapshot,
)
from cortexroute.registry.pricing import USABLE_EVIDENCE_CLASSES


def test_packaged_snapshot_loads() -> None:
    snap = load_pricing_snapshot()
    assert snap.source == "packaged"
    assert snap.schema_version == "1.0"
    assert snap.max_age_days > 0
    assert len(snap.entries) >= 1


def test_missing_entry_is_not_usable() -> None:
    snap = load_pricing_snapshot()
    assert snap.get("groq", "nope/model") is None
    assert snap.is_usable(snap.get("groq", "nope/model")) is False


def test_historical_llama_entry_is_not_usable() -> None:
    snap = load_pricing_snapshot()
    entry = snap.get("groq", "groq/llama-3.1-8b-instant")
    assert entry is not None
    assert snap.is_usable(entry) is False


def test_gpt_oss_20b_entry_is_usable() -> None:
    snap = load_pricing_snapshot()
    entry = snap.get("groq", "groq/openai/gpt-oss-20b")
    assert entry is not None
    assert snap.is_usable(entry) is True
    assert entry.input_price_per_1m_usd == Decimal("0.075")
    assert entry.output_price_per_1m_usd == Decimal("0.30")
    assert entry.evidence_class in USABLE_EVIDENCE_CLASSES


def test_stale_entry_is_not_usable(tmp_path: Path) -> None:
    snap = load_pricing_snapshot()
    entry = snap.get("groq", "groq/openai/gpt-oss-20b")
    assert entry is not None
    from dataclasses import replace

    stale = replace(entry, verified_at=date(2020, 1, 1))
    assert snap.is_usable(stale) is False


def test_future_verified_at_is_rejected(tmp_path: Path) -> None:

    base = json.loads(
        (
            Path(__import__("importlib").resources.files("cortexroute.registry.resources"))
            / "pricing-snapshot.v1.json"
        ).read_text()
    )
    base["entries"][1]["verified_at"] = "2099-01-01"
    p = tmp_path / "pricing-snapshot.v1.json"
    p.write_text(json.dumps(base))
    with pytest.raises(RegistryError):
        load_pricing_snapshot(p)


def test_malformed_json_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "pricing-snapshot.v1.json"
    p.write_text("{not json")
    with pytest.raises(RegistryError):
        load_pricing_snapshot(p)


def test_missing_entry_keys_rejected(tmp_path: Path) -> None:
    import importlib.resources as r

    base = json.loads(
        (r.files("cortexroute.registry.resources") / "pricing-snapshot.v1.json").read_text()
    )
    del base["entries"][1]["source_url"]
    p = tmp_path / "pricing-snapshot.v1.json"
    p.write_text(json.dumps(base))
    with pytest.raises(RegistryError):
        load_pricing_snapshot(p)


def test_unknown_evidence_class_still_loads_but_not_usable(tmp_path: Path) -> None:
    import importlib.resources as r

    base = json.loads(
        (r.files("cortexroute.registry.resources") / "pricing-snapshot.v1.json").read_text()
    )
    for e in base["entries"]:
        if e["model_key"] == "groq/openai/gpt-oss-20b":
            e["evidence_class"] = "made-up"
    p = tmp_path / "pricing-snapshot.v1.json"
    p.write_text(json.dumps(base))
    snap = load_pricing_snapshot(p)
    entry = snap.get("groq", "groq/openai/gpt-oss-20b")
    assert entry is not None
    assert snap.is_usable(entry) is False


def test_negative_price_rejected(tmp_path: Path) -> None:
    import importlib.resources as r

    base = json.loads(
        (r.files("cortexroute.registry.resources") / "pricing-snapshot.v1.json").read_text()
    )
    base["entries"][1]["input_price_per_1m_usd"] = "-1"
    p = tmp_path / "pricing-snapshot.v1.json"
    p.write_text(json.dumps(base))
    with pytest.raises(RegistryError):
        load_pricing_snapshot(p)


def test_inconsistent_prices_rejected(tmp_path: Path) -> None:
    import importlib.resources as r

    base = json.loads(
        (r.files("cortexroute.registry.resources") / "pricing-snapshot.v1.json").read_text()
    )
    base["entries"][1]["output_price_per_1m_usd"] = None
    p = tmp_path / "pricing-snapshot.v1.json"
    p.write_text(json.dumps(base))
    with pytest.raises(RegistryError):
        load_pricing_snapshot(p)


def test_duplicate_entry_rejected(tmp_path: Path) -> None:
    import importlib.resources as r

    base = json.loads(
        (r.files("cortexroute.registry.resources") / "pricing-snapshot.v1.json").read_text()
    )
    base["entries"].append(base["entries"][1])
    p = tmp_path / "pricing-snapshot.v1.json"
    p.write_text(json.dumps(base))
    with pytest.raises(RegistryError):
        load_pricing_snapshot(p)


def test_non_https_source_url_rejected(tmp_path: Path) -> None:
    import importlib.resources as r

    base = json.loads(
        (r.files("cortexroute.registry.resources") / "pricing-snapshot.v1.json").read_text()
    )
    base["entries"][1]["source_url"] = "http://example.com/pricing"
    p = tmp_path / "pricing-snapshot.v1.json"
    p.write_text(json.dumps(base))
    with pytest.raises(RegistryError):
        load_pricing_snapshot(p)
