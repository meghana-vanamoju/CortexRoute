"""Benchmark query schema."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import ValidationInfo, field_validator, model_validator

from cortexroute.research.ids import record_checksum
from cortexroute.research.schemas.common import (
    ContentPolicy,
    DatasetSplit,
    HashedRecord,
    SchemaVersion,
    SourceType,
    bcp47_tag,
    bounded_text,
    check_identifier,
    utc_datetime,
)


class BenchmarkQuery(HashedRecord):
    schema_version: SchemaVersion = SchemaVersion.V1_0
    query_id: str
    group_id: str
    dataset_version: str
    split: DatasetSplit
    language: str
    query_text: str
    source_type: SourceType
    source_ref: str | None = None
    created_by: str
    created_at_utc: datetime
    content_policy: ContentPolicy

    @field_validator("query_id", "group_id", "dataset_version", "created_by")
    @classmethod
    def _ids(cls, value: Any, info: Any) -> str:
        return check_identifier(value, info.field_name)

    @field_validator("language")
    @classmethod
    def _language(cls, value: Any) -> str:
        return bcp47_tag(value)

    @field_validator("query_text")
    @classmethod
    def _query_text(cls, value: Any) -> str:
        return bounded_text(value, "query_text", min_length=1, max_length=20_000)

    @field_validator("source_ref")
    @classmethod
    def _source_ref(cls, value: Any) -> str | None:
        if value is None:
            return None
        return bounded_text(value, "source_ref", min_length=1, max_length=256)

    @field_validator("created_at_utc")
    @classmethod
    def _created_at(cls, value: Any) -> datetime:
        return utc_datetime(value, "created_at_utc")

    @model_validator(mode="after")
    def _validate_query_record(self, info: ValidationInfo) -> BenchmarkQuery:
        ctx = info.context
        if isinstance(ctx, dict) and ctx.get("skip_checksum"):
            return self
        expected = record_checksum(self.model_dump(mode="json"))
        if self.checksum_sha256 != expected:
            raise ValueError("checksum_sha256 does not match canonical record content")
        if self.source_type is SourceType.SYNTHETIC_FIXTURE and self.content_policy != (
            ContentPolicy.PUBLIC_FIXTURE
        ):
            raise ValueError("synthetic fixtures must use public_fixture content_policy")
        return self

    @classmethod
    def build(cls, **data: Any) -> BenchmarkQuery:
        payload = dict(data)
        payload["checksum_sha256"] = "0" * 64
        # validate fields except checksum by skipping checksum check
        obj = cls.model_validate(payload, context={"skip_checksum": True})
        dumped = obj.model_dump(mode="json")
        payload["checksum_sha256"] = record_checksum(dumped)
        return cls.model_validate(payload)
