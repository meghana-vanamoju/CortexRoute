"""Bounded JSONL serialization for research records."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

MAX_JSONL_BYTES = 5_000_000
MAX_JSONL_LINE_BYTES = 500_000


class JsonlError(ValueError):
    pass


def read_jsonl(path: Path, *, max_bytes: int = MAX_JSONL_BYTES) -> list[dict[str, Any]]:
    return list(iter_jsonl(path, max_bytes=max_bytes))


def iter_jsonl(path: Path, *, max_bytes: int = MAX_JSONL_BYTES) -> Iterator[dict[str, Any]]:
    if not path.exists():
        raise JsonlError(f"JSONL file not found: {path.name}")
    if path.is_symlink():
        raise JsonlError("JSONL path must not be a symlink")
    size = path.stat().st_size
    if size > max_bytes:
        raise JsonlError("JSONL file exceeds size limit")
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if len(line.encode("utf-8")) > MAX_JSONL_LINE_BYTES:
                raise JsonlError(f"JSONL line {i} exceeds size limit")
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise JsonlError(f"Invalid JSON at line {i}") from exc
            if not isinstance(obj, dict):
                raise JsonlError(f"JSONL line {i} must be an object")
            yield obj


def write_jsonl(
    path: Path,
    records: Iterable[dict[str, Any]],
    *,
    overwrite: bool = False,
    max_bytes: int = MAX_JSONL_BYTES,
) -> int:
    if path.exists() and not overwrite:
        raise JsonlError(f"Refusing to overwrite existing file: {path.name}")
    if path.exists() and path.is_symlink():
        raise JsonlError("JSONL path must not be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    total = 0
    count = 0
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            if not isinstance(rec, dict):
                raise JsonlError("JSONL record must be an object")
            line = json.dumps(rec, sort_keys=True, ensure_ascii=False, allow_nan=False)
            encoded = (line + "\n").encode("utf-8")
            if len(encoded) > MAX_JSONL_LINE_BYTES:
                raise JsonlError("JSONL record exceeds line size limit")
            total += len(encoded)
            if total > max_bytes:
                raise JsonlError("JSONL output exceeds size limit")
            f.write(line + "\n")
            count += 1
    tmp.replace(path)
    return count
