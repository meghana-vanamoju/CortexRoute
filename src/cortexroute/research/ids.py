"""Stable identifiers and canonical checksum helpers for research records."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any

_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_HEX_SHA256 = re.compile(r"^[a-f0-9]{64}$")


def validate_identifier(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    text = value.strip()
    if not text or not _IDENTIFIER.fullmatch(text):
        raise ValueError(f"{field} is not a valid identifier")
    return text


def validate_sha256(value: Any, field: str = "checksum_sha256") -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    text = value.strip().lower()
    if not _HEX_SHA256.fullmatch(text):
        raise ValueError(f"{field} must be a 64-char lowercase sha256 hex digest")
    return text


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize to deterministic JSON bytes for checksums/manifests."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_hex(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def record_checksum(record: Mapping[str, Any], *, checksum_field: str = "checksum_sha256") -> str:
    """Compute checksum over canonical record content excluding the checksum field."""

    payload = {k: v for k, v in record.items() if k != checksum_field}
    return sha256_hex(payload)


def verify_record_checksum(
    record: Mapping[str, Any], *, checksum_field: str = "checksum_sha256"
) -> bool:
    expected = record.get(checksum_field)
    if not isinstance(expected, str):
        return False
    return validate_sha256(expected, checksum_field) == record_checksum(
        record, checksum_field=checksum_field
    )
