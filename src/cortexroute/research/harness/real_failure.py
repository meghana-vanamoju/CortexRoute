"""Typed failure classifications for controlled empirical execution."""

from __future__ import annotations

from enum import StrEnum


class RealExecutionFailureClass(StrEnum):
    CONNECTION_FAILURE = "connection_failure"
    TIMEOUT = "timeout"
    AUTHENTICATION_FAILURE = "authentication_failure"
    RATE_LIMITING = "rate_limiting"
    INVALID_RESPONSE = "invalid_response"
    EMPTY_RESPONSE = "empty_response"
    PROVIDER_MODEL_IDENTITY_MISMATCH = "provider_model_identity_mismatch"
    MISSING_USAGE = "missing_usage"
    UNKNOWN_COST = "unknown_cost"
    RESOURCE_PRESSURE_VIOLATION = "resource_pressure_violation"
    RESOURCE_MONITOR_FAILURE = "resource_monitor_failure"
    CANCELLATION = "cancellation"
    RESPONSE_PUBLICATION_FAILURE = "response_publication_failure"
    OBSERVATION_PUBLICATION_FAILURE = "observation_publication_failure"
    ACCOUNTING_FINALIZATION_FAILURE = "accounting_finalization_failure"
    ANCHOR_ADVANCEMENT_FAILURE = "anchor_advancement_failure"
    PROCESS_INTERRUPTION = "process_interruption"


class InvocationProvenanceState(StrEnum):
    CONFIRMED_NO_TRANSPORT_INVOCATION = "confirmed_no_transport_invocation"
    TRANSPORT_INVOCATION_OBSERVED = "transport_invocation_observed"
    RESPONSE_OBSERVED = "response_observed"
    INVOCATION_OUTCOME_UNKNOWN = "invocation_outcome_unknown"
