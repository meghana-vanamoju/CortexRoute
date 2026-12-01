"""Load and validate the trusted versioned pricing snapshot.

Pricing metadata is never accepted from the CLI or from arbitrary runtime input;
it must come from this reviewed, versioned resource. Cloud execution fails
closed when an entry is missing, malformed, stale, or lacks a verified price.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from importlib import resources
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from cortexroute.domain import RegistryError

DEFAULT_PRICING_SNAPSHOT_RESOURCE = "pricing-snapshot.v1.json"
_RESOURCE_PACKAGE = "cortexroute.registry.resources"
_MAX_FILE_BYTES = 1_000_000
_REQUIRED_SNAPSHOT_KEYS = frozenset(
    {"schema_version", "snapshot_version", "generated_at", "max_age_days", "entries"}
)
_REQUIRED_ENTRY_KEYS = frozenset(
    {
        "provider",
        "model_key",
        "currency",
        "units",
        "input_price_per_1m_usd",
        "output_price_per_1m_usd",
        "price_status",
        "source_url",
        "verified_at",
        "evidence_class",
    }
)
# Evidence classes that carry a verified, usable price.
USABLE_EVIDENCE_CLASSES = frozenset(
    {"documentation-verified", "archived-documentation", "account-observed"}
)
# Evidence classes that never carry a usable price (fail closed).
NON_USABLE_EVIDENCE_CLASSES = frozenset({"documentation-unavailable", "not-publicly-priced"})


@dataclass(frozen=True, slots=True)
class PricingEntry:
    provider: str
    model_key: str
    currency: str
    units: str
    input_price_per_1m_usd: Decimal | None
    output_price_per_1m_usd: Decimal | None
    price_status: str
    source_url: str
    verified_at: date
    evidence_class: str
    notes: str | None = None

    @property
    def has_verified_price(self) -> bool:
        return (
            self.input_price_per_1m_usd is not None
            and self.output_price_per_1m_usd is not None
            and self.input_price_per_1m_usd >= 0
            and self.output_price_per_1m_usd >= 0
            and self.evidence_class in USABLE_EVIDENCE_CLASSES
        )


@dataclass(frozen=True, slots=True)
class PricingSnapshot:
    schema_version: str
    snapshot_version: str
    generated_at: date
    max_age_days: int
    entries: tuple[PricingEntry, ...]
    source: Literal["packaged", "explicit_path"]

    def get(self, provider: str, model_key: str) -> PricingEntry | None:
        for entry in self.entries:
            if entry.provider == provider and entry.model_key == model_key:
                return entry
        return None

    def is_fresh(self, entry: PricingEntry, *, today: date | None = None) -> bool:
        today = today or datetime.now(UTC).date()
        age = (today - entry.verified_at).days
        return 0 <= age <= self.max_age_days

    def is_usable(self, entry: PricingEntry | None, *, today: date | None = None) -> bool:
        if entry is None:
            return False
        if not entry.has_verified_price:
            return False
        if not self.is_fresh(entry, today=today):
            return False
        parsed = urlsplit(entry.source_url)
        if parsed.scheme != "https" or not parsed.netloc:
            return False
        return True


def _load_packaged_json(resource_name: str) -> dict[str, Any]:
    try:
        ref = resources.files(_RESOURCE_PACKAGE).joinpath(resource_name)
    except (ModuleNotFoundError, AttributeError) as exc:  # pragma: no cover - defensive
        raise RegistryError.single("pricing_snapshot", "resource_missing") from exc
    if not ref.is_file():
        raise RegistryError.single("pricing_snapshot", "resource_missing")
    try:
        with ref.open("r", encoding="utf-8") as handle:
            raw = handle.read()
    except OSError as exc:
        raise RegistryError.single("pricing_snapshot", "unreadable") from exc
    if len(raw.encode("utf-8")) > _MAX_FILE_BYTES:
        raise RegistryError.single("pricing_snapshot", "too_large")
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RegistryError.single("pricing_snapshot", "malformed_json") from exc
    if not isinstance(document, dict):
        raise RegistryError.single("pricing_snapshot", "malformed_structure")
    return document


def _load_path_json(path: Path) -> dict[str, Any]:
    if not path.is_absolute():
        raise RegistryError.single("pricing_snapshot_path", "relative_path_not_allowed")
    if path.is_symlink():
        raise RegistryError.single("pricing_snapshot_path", "symlink_not_allowed")
    if not path.is_file():
        raise RegistryError.single("pricing_snapshot_path", "not_a_file")
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RegistryError.single("pricing_snapshot_path", "unreadable") from exc
    if len(raw.encode("utf-8")) > _MAX_FILE_BYTES:
        raise RegistryError.single("pricing_snapshot_path", "too_large")
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RegistryError.single("pricing_snapshot_path", "malformed_json") from exc
    if not isinstance(document, dict):
        raise RegistryError.single("pricing_snapshot_path", "malformed_structure")
    return document


def _parse_decimal(value: Any, field: str) -> Decimal | None:
    if value is None:
        return None
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise RegistryError.single(field, "invalid_decimal") from exc
    if not result.is_finite():
        raise RegistryError.single(field, "invalid_decimal")
    return result


def _parse_date(value: Any, field: str) -> date:
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise RegistryError.single(field, "invalid_date") from exc
    if isinstance(value, datetime):
        return value.date()
    raise RegistryError.single(field, "invalid_date")


def _validate_snapshot(
    document: dict[str, Any],
) -> tuple[str, str, date, int, tuple[PricingEntry, ...]]:
    if set(document.keys()) != _REQUIRED_SNAPSHOT_KEYS:
        raise RegistryError.single("pricing_snapshot", "invalid_keys")
    schema_version = document["schema_version"]
    snapshot_version = document["snapshot_version"]
    if not isinstance(schema_version, str) or not schema_version.strip():
        raise RegistryError.single("schema_version", "invalid")
    if not isinstance(snapshot_version, str) or not snapshot_version.strip():
        raise RegistryError.single("snapshot_version", "invalid")
    generated_at = _parse_date(document["generated_at"], "generated_at")
    max_age_days = document["max_age_days"]
    if not isinstance(max_age_days, int) or isinstance(max_age_days, bool) or max_age_days <= 0:
        raise RegistryError.single("max_age_days", "invalid")
    entries_raw = document["entries"]
    if not isinstance(entries_raw, list):
        raise RegistryError.single("entries", "invalid")
    entries: list[PricingEntry] = []
    seen: set[tuple[str, str]] = set()
    for item in entries_raw:
        if not isinstance(item, dict):
            raise RegistryError.single("pricing_entry", "invalid_keys")
        keys = set(item.keys())
        valid_keys = _REQUIRED_ENTRY_KEYS | {"notes"}
        if not _REQUIRED_ENTRY_KEYS.issubset(keys) or not keys.issubset(valid_keys):
            raise RegistryError.single("pricing_entry", "invalid_keys")
        key = (str(item["provider"]), str(item["model_key"]))
        if key in seen:
            raise RegistryError.single("pricing_entry", "duplicate")
        seen.add(key)
        provider = item["provider"]
        model_key = item["model_key"]
        currency = item["currency"]
        units = item["units"]
        price_status = item["price_status"]
        source_url = item["source_url"]
        evidence_class = item["evidence_class"]
        if not isinstance(provider, str) or not provider.strip():
            raise RegistryError.single("provider", "invalid")
        if not isinstance(model_key, str) or not model_key.strip():
            raise RegistryError.single("model_key", "invalid")
        if not isinstance(currency, str) or not currency.strip():
            raise RegistryError.single("currency", "invalid")
        if not isinstance(units, str) or not units.strip():
            raise RegistryError.single("units", "invalid")
        if not isinstance(price_status, str) or not price_status.strip():
            raise RegistryError.single("price_status", "invalid")
        if not isinstance(source_url, str) or not source_url.strip():
            raise RegistryError.single("source_url", "invalid")
        parsed_url = urlsplit(source_url)
        if parsed_url.scheme != "https" or not parsed_url.netloc:
            raise RegistryError.single("source_url", "invalid_scheme")
        if not isinstance(evidence_class, str) or not evidence_class.strip():
            raise RegistryError.single("evidence_class", "invalid")
        input_price = _parse_decimal(item["input_price_per_1m_usd"], "input_price_per_1m_usd")
        output_price = _parse_decimal(item["output_price_per_1m_usd"], "output_price_per_1m_usd")
        if (input_price is None) != (output_price is None):
            raise RegistryError.single("pricing_entry", "inconsistent_prices")
        if input_price is not None and input_price < 0:
            raise RegistryError.single("input_price_per_1m_usd", "negative")
        if output_price is not None and output_price < 0:
            raise RegistryError.single("output_price_per_1m_usd", "negative")
        verified_at = _parse_date(item["verified_at"], "verified_at")
        if verified_at > datetime.now(UTC).date():
            raise RegistryError.single("verified_at", "future")
        notes = item.get("notes") if "notes" in item else None
        if notes is not None and not isinstance(notes, str):
            raise RegistryError.single("notes", "invalid")
        entries.append(
            PricingEntry(
                provider=provider,
                model_key=model_key,
                currency=currency,
                units=units,
                input_price_per_1m_usd=input_price,
                output_price_per_1m_usd=output_price,
                price_status=price_status,
                source_url=source_url,
                verified_at=verified_at,
                evidence_class=evidence_class,
                notes=notes,
            )
        )
    return schema_version, snapshot_version, generated_at, max_age_days, tuple(entries)


def load_pricing_snapshot(path: str | Path | None = None) -> PricingSnapshot:
    if path is None:
        document = _load_packaged_json(DEFAULT_PRICING_SNAPSHOT_RESOURCE)
        source: Literal["packaged", "explicit_path"] = "packaged"
    else:
        p = Path(path)
        document = _load_path_json(p)
        source = "explicit_path"
    schema_version, snapshot_version, generated_at, max_age_days, entries = _validate_snapshot(
        document
    )
    return PricingSnapshot(
        schema_version=schema_version,
        snapshot_version=snapshot_version,
        generated_at=generated_at,
        max_age_days=max_age_days,
        entries=entries,
        source=source,
    )
