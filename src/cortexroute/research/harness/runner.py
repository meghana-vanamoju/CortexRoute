"""Offline research harness (simulation + HTTPX mock only)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from cortexroute.domain import CostEstimate, FailureCode, TokenUsage
from cortexroute.research.harness.policy import (
    CostAccounting,
    HarnessPolicyViolation,
    check_budget_before_request,
    enforce_input_bounds,
    validate_execution_mode_allowed,
    validate_manifest_allowlist,
)
from cortexroute.research.harness.resume import (
    ReservationLedger,
    atomic_write_json,
    observation_key,
)
from cortexroute.research.schemas.common import (
    AttemptReservationState,
    EvidenceMode,
    ObservationEvidenceClass,
    ObservationStatus,
)
from cortexroute.research.schemas.manifest import AttemptReservation, ExperimentManifest
from cortexroute.research.schemas.observation import ExecutionObservation


@dataclass(frozen=True)
class MockExecutionResult:
    success: bool
    failure_code: FailureCode | None = None
    diagnostic_reason: str | None = None
    http_status_code: int | None = None
    usage_prompt: int | None = None
    usage_completion: int | None = None


class ResearchRunner:
    """Runs simulation/mock experiments. Real mode is always blocked."""

    def __init__(
        self,
        manifest: ExperimentManifest,
        *,
        workspace: Path,
        resource_sampler: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        validate_manifest_allowlist(manifest)
        validate_execution_mode_allowed(manifest)
        self.manifest = manifest
        self.workspace = workspace
        self.resource_sampler = resource_sampler or (lambda: {"mock": True})
        self.ledger = ReservationLedger(workspace / "reservations.jsonl")
        self.checkpoint_path = workspace / "checkpoint.json"
        self._accounting = CostAccounting(estimated_usd_spent=Decimal("0"), requests_used=0)

    @property
    def accounting(self) -> CostAccounting:
        return self._accounting

    def _write_checkpoint(self, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "experiment_id": self.manifest.experiment_id,
            "requests_used": self._accounting.requests_used,
            "estimated_usd_spent": format(self._accounting.estimated_usd_spent, "f"),
            "updated_at_utc": datetime.now(UTC).isoformat(),
        }
        if extra:
            payload.update(extra)
        atomic_write_json(self.checkpoint_path, payload)

    def mark_uncertain(
        self,
        *,
        query_id: str,
        model_key: str,
        repetition: int,
        config_hash: str,
        note: str = "in-flight uncertain",
    ) -> None:
        """Mark in-flight attempt uncertain.

        Do not auto-repeat; preserve budget reservation until reconciled.
        """
        res_key = observation_key(
            self.manifest.experiment_id, query_id, model_key, repetition, config_hash
        )
        now = datetime.now(UTC)
        self.ledger.append(
            AttemptReservation.build(
                reservation_id=f"res-{res_key[:16]}-u",
                experiment_id=self.manifest.experiment_id,
                query_id=query_id,
                model_key=model_key,
                repetition=repetition,
                config_hash=config_hash,
                state=AttemptReservationState.UNCERTAIN,
                created_at_utc=now,
                updated_at_utc=now,
                note=note,
            )
        )
        self._write_checkpoint({"last_uncertain": res_key})

    def run_simulation(
        self,
        *,
        query_id: str,
        model_key: str,
        repetition: int,
        config_hash: str,
        input_text: str,
        estimated_cost_usd: str = "0",
    ) -> ExecutionObservation:
        enforce_input_bounds(input_text, self.manifest)
        est = Decimal(estimated_cost_usd)
        check_budget_before_request(self.manifest, self._accounting, est)
        res_key = observation_key(
            self.manifest.experiment_id, query_id, model_key, repetition, config_hash
        )
        # Check for existing non-uncertain completed state to avoid duplicate dispatch
        existing = self.ledger.latest_state_by_key()
        if existing.get(res_key) in {
            AttemptReservationState.COMPLETED,
            AttemptReservationState.FAILED,
            AttemptReservationState.DISPATCHED,
            AttemptReservationState.UNCERTAIN,
        }:
            raise HarnessPolicyViolation(
                "Attempt already recorded/in-flight/uncertain; refusing duplicate until reconciled"
            )

        # Persist reservation before dispatch
        now = datetime.now(UTC)
        self.ledger.append(
            AttemptReservation.build(
                reservation_id=f"res-{res_key[:16]}",
                experiment_id=self.manifest.experiment_id,
                query_id=query_id,
                model_key=model_key,
                repetition=repetition,
                config_hash=config_hash,
                state=AttemptReservationState.RESERVED,
                created_at_utc=now,
                updated_at_utc=now,
                note="pre-dispatch reservation",
            )
        )
        self.ledger.append(
            AttemptReservation.build(
                reservation_id=f"res-{res_key[:16]}-d",
                experiment_id=self.manifest.experiment_id,
                query_id=query_id,
                model_key=model_key,
                repetition=repetition,
                config_hash=config_hash,
                state=AttemptReservationState.DISPATCHED,
                created_at_utc=now,
                updated_at_utc=datetime.now(UTC),
                note="dispatched (simulation)",
            )
        )

        # Simulated result (development-only evidence)
        obs = ExecutionObservation.build(
            observation_id=f"obs-{res_key[:16]}",
            experiment_id=self.manifest.experiment_id,
            query_id=query_id,
            repetition=repetition,
            requested_model_key=model_key,
            requested_provider=self.manifest.allowed_providers[0],
            execution_mode=EvidenceMode.SIMULATION,
            evidence_class=ObservationEvidenceClass.SIMULATED,
            started_at_utc=now,
            ended_at_utc=datetime.now(UTC),
            end_to_end_latency_ms=1.0,
            usage=TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0),
            estimated_cost=CostEstimate(
                amount=Decimal(estimated_cost_usd),
                currency="USD",
                source="estimated",
                basis="simulation",
            ),
            status=ObservationStatus.SUCCESS,
            config_hash=config_hash,
            response_artifact_ref=None,
        )
        self._accounting = CostAccounting(
            estimated_usd_spent=self._accounting.estimated_usd_spent + est,
            requests_used=self._accounting.requests_used + 1,
        )
        self.ledger.append(
            AttemptReservation.build(
                reservation_id=f"res-{res_key[:16]}-c",
                experiment_id=self.manifest.experiment_id,
                query_id=query_id,
                model_key=model_key,
                repetition=repetition,
                config_hash=config_hash,
                state=AttemptReservationState.COMPLETED,
                created_at_utc=now,
                updated_at_utc=datetime.now(UTC),
            )
        )
        self._write_checkpoint()
        return obs

    def record_mock_result(
        self,
        *,
        query_id: str,
        model_key: str,
        repetition: int,
        config_hash: str,
        input_text: str,
        result: MockExecutionResult,
        estimated_cost_usd: str = "0",
    ) -> ExecutionObservation:
        if self.manifest.execution_mode is not EvidenceMode.MOCK:
            raise HarnessPolicyViolation("record_mock_result requires mock execution mode")
        enforce_input_bounds(input_text, self.manifest)
        est = Decimal(estimated_cost_usd)
        check_budget_before_request(self.manifest, self._accounting, est)
        res_key = observation_key(
            self.manifest.experiment_id, query_id, model_key, repetition, config_hash
        )
        existing = self.ledger.latest_state_by_key()
        if existing.get(res_key) in {
            AttemptReservationState.COMPLETED,
            AttemptReservationState.FAILED,
            AttemptReservationState.DISPATCHED,
        }:
            raise HarnessPolicyViolation(
                "Attempt already recorded/dispatch in progress; refusing duplicate"
            )

        now = datetime.now(UTC)
        self.ledger.append(
            AttemptReservation.build(
                reservation_id=f"res-{res_key[:16]}",
                experiment_id=self.manifest.experiment_id,
                query_id=query_id,
                model_key=model_key,
                repetition=repetition,
                config_hash=config_hash,
                state=AttemptReservationState.RESERVED,
                created_at_utc=now,
                updated_at_utc=now,
            )
        )
        self.ledger.append(
            AttemptReservation.build(
                reservation_id=f"res-{res_key[:16]}-d",
                experiment_id=self.manifest.experiment_id,
                query_id=query_id,
                model_key=model_key,
                repetition=repetition,
                config_hash=config_hash,
                state=AttemptReservationState.DISPATCHED,
                created_at_utc=now,
                updated_at_utc=datetime.now(UTC),
                note="dispatched (mock)",
            )
        )

        if result.success:
            obs = ExecutionObservation.build(
                observation_id=f"obs-{res_key[:16]}",
                experiment_id=self.manifest.experiment_id,
                query_id=query_id,
                repetition=repetition,
                requested_model_key=model_key,
                requested_provider=self.manifest.allowed_providers[0],
                execution_mode=EvidenceMode.MOCK,
                evidence_class=ObservationEvidenceClass.MOCK_VERIFIED,
                started_at_utc=now,
                ended_at_utc=datetime.now(UTC),
                end_to_end_latency_ms=1.0,
                usage=TokenUsage(
                    input_tokens=result.usage_prompt,
                    output_tokens=result.usage_completion,
                    total_tokens=(
                        (result.usage_prompt or 0) + (result.usage_completion or 0)
                        if result.usage_prompt is not None and result.usage_completion is not None
                        else None
                    ),
                ),
                estimated_cost=CostEstimate(
                    amount=Decimal(estimated_cost_usd),
                    currency="USD",
                    source="estimated",
                    basis="mock",
                ),
                status=ObservationStatus.SUCCESS,
                config_hash=config_hash,
                http_status_code=result.http_status_code,
            )
            self.ledger.append(
                AttemptReservation.build(
                    reservation_id=f"res-{res_key[:16]}-c",
                    experiment_id=self.manifest.experiment_id,
                    query_id=query_id,
                    model_key=model_key,
                    repetition=repetition,
                    config_hash=config_hash,
                    state=AttemptReservationState.COMPLETED,
                    created_at_utc=now,
                    updated_at_utc=datetime.now(UTC),
                )
            )
        else:
            obs = ExecutionObservation.build(
                observation_id=f"obs-{res_key[:16]}",
                experiment_id=self.manifest.experiment_id,
                query_id=query_id,
                repetition=repetition,
                requested_model_key=model_key,
                requested_provider=self.manifest.allowed_providers[0],
                execution_mode=EvidenceMode.MOCK,
                evidence_class=ObservationEvidenceClass.MOCK_VERIFIED,
                started_at_utc=now,
                ended_at_utc=datetime.now(UTC),
                end_to_end_latency_ms=None,
                usage=TokenUsage(),
                estimated_cost=None,
                status=ObservationStatus.FAILURE,
                failure_code=result.failure_code or FailureCode.INTERNAL_ADAPTER_ERROR,
                diagnostic_reason=result.diagnostic_reason,
                http_status_code=result.http_status_code,
                config_hash=config_hash,
            )
            self.ledger.append(
                AttemptReservation.build(
                    reservation_id=f"res-{res_key[:16]}-f",
                    experiment_id=self.manifest.experiment_id,
                    query_id=query_id,
                    model_key=model_key,
                    repetition=repetition,
                    config_hash=config_hash,
                    state=AttemptReservationState.FAILED,
                    created_at_utc=now,
                    updated_at_utc=datetime.now(UTC),
                )
            )
        self._accounting = CostAccounting(
            estimated_usd_spent=self._accounting.estimated_usd_spent + est,
            requests_used=self._accounting.requests_used + 1,
        )
        self._write_checkpoint()
        return obs
