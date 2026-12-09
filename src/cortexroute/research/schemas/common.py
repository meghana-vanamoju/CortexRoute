"""Common types and validators for research schemas."""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cortexroute.research.ids import validate_identifier, validate_sha256

_BCP47 = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")
_BOUNDED_TEXT = re.compile(r"^[^\x00-\x08\x0b\x0c\x0e-\x1f\x7f]*$")


class FrozenDict(dict[str, Any]):
    """Read-only dict that preserves isinstance(dict) and JSON serialization."""

    def __readonly(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError("FrozenDict is immutable")

    __setitem__ = __readonly
    __delitem__ = __readonly
    clear = __readonly
    pop = __readonly
    popitem = __readonly
    setdefault = __readonly
    update = __readonly

    def __reduce__(self) -> tuple[Any, ...]:
        return (dict, (dict(self),))


def deep_freeze(value: Any) -> Any:
    """Recursively freeze mutable containers for immutable snapshots."""
    if isinstance(value, FrozenDict):
        return FrozenDict({k: deep_freeze(v) for k, v in value.items()})
    if isinstance(value, dict):
        return FrozenDict({k: deep_freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(deep_freeze(v) for v in value)
    if isinstance(value, tuple):
        return tuple(deep_freeze(v) for v in value)
    if isinstance(value, set):
        return frozenset(deep_freeze(v) for v in value)
    return value


class ResearchStrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_assignment=True,
        populate_by_name=True,
    )


class SchemaVersion(StrEnum):
    V1_0 = "1.0"


class DatasetSplit(StrEnum):
    DEV_FIXTURE = "dev_fixture"
    PILOT = "pilot"
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    UNASSIGNED = "unassigned"


class QueryIntent(StrEnum):
    GENERAL_KNOWLEDGE = "general_knowledge"
    MATH_REASONING = "math_reasoning"
    PROGRAMMING_DEBUGGING = "programming_debugging"
    LOGICAL_REASONING = "logical_reasoning"
    SUMMARIZATION = "summarization"
    LANGUAGE_TRANSLATION = "language_translation"
    CREATIVE_WRITING = "creative_writing"
    INSTRUCTION_FOLLOWING = "instruction_following"


class QueryComplexity(StrEnum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class SourceType(StrEnum):
    SYNTHETIC_FIXTURE = "synthetic_fixture"
    HUMAN_AUTHORED = "human_authored"
    HUMAN_APPROVED = "human_approved"
    AI_ASSISTED_DRAFT = "ai_assisted_draft"


class ContentPolicy(StrEnum):
    PUBLIC_FIXTURE = "public_fixture"
    APPROVED_RESEARCH_PRIVATE = "approved_research_private"


class ExpectedAnswerType(StrEnum):
    EXACT = "exact"
    STRUCTURED = "structured"
    RUBRIC = "rubric"
    CODE = "code"
    TRANSLATION = "translation"
    SUMMARY = "summary"
    CREATIVE = "creative"


class SensitivityClass(StrEnum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class EvidenceMode(StrEnum):
    SIMULATION = "simulation"
    MOCK = "mock"
    REAL = "real"


class ObservationEvidenceClass(StrEnum):
    SIMULATED = "simulated"
    MOCK_VERIFIED = "mock_verified"
    OFFLINE_TRANSPORT_TEST = "offline_transport_test"
    NOT_EXECUTED = "not_executed"
    FAILED_REAL_ATTEMPT = "failed_real_attempt"
    INFERENCE_OBSERVED = "inference_observed"


class ObservationStatus(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"
    NOT_EXECUTED = "not_executed"


class AssessmentType(StrEnum):
    DETERMINISTIC = "deterministic"
    HUMAN_BLINDED = "human_blinded"
    ADJUDICATED = "adjudicated"


class LabelStatus(StrEnum):
    LABELED = "labeled"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    NO_SUITABLE_MODEL = "no_suitable_model"


class ExperimentStatus(StrEnum):
    PLANNED = "planned"
    AUTHORIZED = "authorized"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ABORTED = "aborted"
    FAILED = "failed"


class AttemptReservationState(StrEnum):
    RESERVED = "reserved"
    DISPATCHED = "dispatched"
    COMPLETED = "completed"
    FAILED = "failed"
    UNCERTAIN = "uncertain"
    RECONCILED = "reconciled"


def utc_datetime(value: Any, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError(f"{field} must be a datetime")
    if value.tzinfo is None:
        raise ValueError(f"{field} must be timezone-aware UTC")
    if value.utcoffset() != timedelta(0):
        raise ValueError(f"{field} must be UTC")
    return value


def bounded_text(value: Any, field: str, *, max_length: int, min_length: int = 1) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    text = value.strip()
    if len(text) < min_length or len(text) > max_length:
        raise ValueError(f"{field} has invalid length")
    if not _BOUNDED_TEXT.fullmatch(text):
        raise ValueError(f"{field} contains control characters")
    return text


def bcp47_tag(value: Any, field: str = "language") -> str:
    text = bounded_text(value, field, max_length=35)
    if not _BCP47.fullmatch(text):
        raise ValueError(f"{field} must be a valid BCP-47 tag")
    return text.lower()


def finite_non_negative_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite non-negative number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return number


def non_negative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be a non-negative integer")
    if value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def positive_int(value: Any, field: str) -> int:
    value_int = non_negative_int(value, field)
    if value_int < 1:
        raise ValueError(f"{field} must be >= 1")
    return value_int


def finite_decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, str, Decimal)):
        raise ValueError(f"{field} must be a decimal value")
    try:
        amount = Decimal(str(value)) if not isinstance(value, Decimal) else value
    except Exception as exc:
        raise ValueError(f"{field} must be a valid decimal") from exc
    if not amount.is_finite() or amount < 0:
        raise ValueError(f"{field} must be a finite non-negative decimal")
    return amount


class HashedRecord(ResearchStrictModel):
    checksum_sha256: str = Field(min_length=64, max_length=64)

    @field_validator("checksum_sha256")
    @classmethod
    def _validate_checksum(cls, value: Any) -> str:
        return validate_sha256(value, "checksum_sha256")


def check_identifier(value: Any, field: str) -> str:
    return validate_identifier(value, field)
