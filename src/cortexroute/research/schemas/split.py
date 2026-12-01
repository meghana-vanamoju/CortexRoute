"""Dataset split manifest schema."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field, ValidationInfo, field_validator, model_validator

from cortexroute.research.ids import record_checksum
from cortexroute.research.schemas.common import (
    DatasetSplit,
    HashedRecord,
    ResearchStrictModel,
    SchemaVersion,
    bounded_text,
    check_identifier,
    utc_datetime,
)


class SplitAssignment(ResearchStrictModel):
    query_id: str
    group_id: str
    split: DatasetSplit
    intent: str
    complexity: str

    @field_validator("query_id", "group_id")
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return check_identifier(value, info.field_name)

    @field_validator("intent", "complexity")
    @classmethod
    def _text(cls, value: Any, info: Any) -> str:
        return bounded_text(value, info.field_name, min_length=1, max_length=64)


class DatasetSplitManifest(HashedRecord):
    schema_version: SchemaVersion = SchemaVersion.V1_0
    split_id: str
    dataset_version: str
    seed: int
    strategy: str = "group_aware_stratified"
    created_at_utc: datetime
    assignments: tuple[SplitAssignment, ...] = Field(min_length=1)
    ratios: dict[str, float] = Field(
        default_factory=lambda: {"train": 0.7, "validation": 0.15, "test": 0.15}
    )
    notes: str | None = None

    @field_validator("split_id", "dataset_version", "strategy")
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return check_identifier(value, info.field_name)

    @field_validator("seed")
    @classmethod
    def _seed(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("seed must be an integer")
        return value

    @field_validator("created_at_utc")
    @classmethod
    def _ts(cls, value: Any) -> datetime:
        return utc_datetime(value, "created_at_utc")

    @field_validator("notes")
    @classmethod
    def _notes(cls, value: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, "notes", min_length=1, max_length=2000)

    @model_validator(mode="after")
    def _validate(self, info: ValidationInfo) -> DatasetSplitManifest:
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        seen_q = set()
        group_splits: dict[str, set[DatasetSplit]] = {}
        for a in self.assignments:
            if a.query_id in seen_q:
                raise ValueError("duplicate query_id in split assignments")
            seen_q.add(a.query_id)
            group_splits.setdefault(a.group_id, set()).add(a.split)
        for gid, splits in group_splits.items():
            if len(splits) > 1:
                raise ValueError(f"group {gid} assigned to multiple splits")
        expected = record_checksum(self.model_dump(mode="json"))
        if self.checksum_sha256 != expected:
            raise ValueError("checksum_sha256 does not match canonical record content")
        return self

    @classmethod
    def build(cls, **data: Any) -> DatasetSplitManifest:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        payload["checksum_sha256"] = record_checksum(obj.model_dump(mode="json"))
        return cls.model_validate(payload)
