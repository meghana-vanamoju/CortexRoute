from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from cortexroute.research.harness.accounting import (
    AccountingError,
    AccountingLedger,
    AccountingLimits,
    AccountingRecord,
)
from cortexroute.research.harness.authorization import (
    OPERATOR_CONFIRMATION_TOKEN,
    ResearchExecutionAuthorization,
)
from cortexroute.research.schemas.common import (
    AttemptReservationState,
    EvidenceMode,
    ExperimentStatus,
)
from cortexroute.research.schemas.manifest import (
    AuthorizationScope,
    EnvironmentPolicy,
    ExperimentLimits,
    ExperimentManifest,
)


def _manifest() -> ExperimentManifest:
    return ExperimentManifest.build(
        experiment_id="exp1",
        git_commit="abc1234",
        dataset_version="pilot-v1",
        query_manifest_ref="q.jsonl",
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=("ollama",),
        execution_mode=EvidenceMode.SIMULATION,
        authorization=AuthorizationScope(
            approval_id="appr-1",
            approver="owner",
            scope="offline-test",
            expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
            dry_run=True,
        ),
        limits=ExperimentLimits(
            max_requests=10,
            max_requests_per_model={"ollama/llama3.2:latest": 10},
            max_estimated_cost_usd_per_request="1.00",
            max_estimated_cost_usd_aggregate="2.00",
            timeout_seconds=30.0,
            max_input_chars=4000,
            max_output_tokens=256,
            cloud_concurrency=1,
        ),
        random_seed=42,
        repetitions=1,
        environment_policy=EnvironmentPolicy(),
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status=ExperimentStatus.PLANNED,
    )


def _auth(m: ExperimentManifest) -> ResearchExecutionAuthorization:
    return ResearchExecutionAuthorization.build(
        approval_id="ra-001",
        approved_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
        approver="owner",
        operator_confirmation=OPERATOR_CONFIRMATION_TOKEN,
        manifest_sha256=m.checksum_sha256,
        binding_sha256="c" * 64,
        query_dataset_sha256="a" * 64,
        annotation_dataset_sha256="b" * 64,
        allowed_provider_model_pairs=[
            {"provider": "ollama", "model_key": "ollama/llama3.2:latest"}
        ],
        approved_evidence_root="/tmp/opencode/cortexroute-evidence-test",
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        max_input_chars=4000,
        max_output_tokens=256,
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="2.00",
        approved_warmup_requests=1,
        execution_scope="offline-test-warmup",
        allow_real_execution=False,
    )


def _rec(
    seq: int,
    tx: str,
    obs: str,
    from_state: AttemptReservationState | None,
    to_state: AttemptReservationState,
    **kw: object,
) -> AccountingRecord:
    base = dict(
        seq=seq,
        transaction_id=tx,
        experiment_id="exp1",
        reservation_id=f"res-{seq}",
        observation_key=obs,
        query_id="q1",
        model_key="ollama/llama3.2:latest",
        repetition=1,
        is_warmup=False,
        is_evaluation=True,
        from_state=from_state,
        to_state=to_state,
        reserved_cost_usd="0.010000",
        committed_estimated_cost_usd="0.000000",
        cost_known=True,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    base.update(kw)
    return AccountingRecord.build(**base)


def test_wp3_limits_derived_from_authorization(tmp_path: Path) -> None:
    auth = _auth(_manifest())
    limits = AccountingLimits.from_authorization(auth)
    assert limits.max_total_requests == 10
    assert limits.max_warmup_requests == 1
    assert limits.aggregate_cost_ceiling_usd == Decimal("2.00")


def test_wp3_bound_ledger_rejects_more_permissive_limits(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    bound = AccountingLimits(
        max_total_requests=1,
        max_requests_per_model={"ollama/llama3.2:latest": 1},
        per_request_cost_ceiling_usd=Decimal("1"),
        aggregate_cost_ceiling_usd=Decimal("1"),
    )
    ledger.bind(experiment_id="exp1", limits=bound)
    permissive = AccountingLimits(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd=Decimal("1"),
        aggregate_cost_ceiling_usd=Decimal("10"),
    )
    with pytest.raises(AccountingError, match="do not match bound authorization limits"):
        ledger.append_checked(
            _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED), limits=permissive
        )


def test_wp3_bound_ledger_rejects_different_experiment(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    bound = AccountingLimits(
        max_total_requests=10,
        max_requests_per_model={"ollama/llama3.2:latest": 10},
        per_request_cost_ceiling_usd=Decimal("1"),
        aggregate_cost_ceiling_usd=Decimal("10"),
    )
    ledger.bind(experiment_id="exp1", limits=bound)
    rec = _rec(1, "tx1", "obs1", None, AttemptReservationState.RESERVED, experiment_id="exp2")
    with pytest.raises(AccountingError, match="experiment_id does not match"):
        ledger.append_checked(rec, limits=bound)


def test_wp3_ledger_cannot_rebind_to_different_limits(tmp_path: Path) -> None:
    ledger = AccountingLedger(tmp_path / "l.jsonl")
    bound = AccountingLimits(
        max_total_requests=1,
        max_requests_per_model={"ollama/llama3.2:latest": 1},
        per_request_cost_ceiling_usd=Decimal("1"),
        aggregate_cost_ceiling_usd=Decimal("1"),
    )
    ledger.bind(experiment_id="exp1", limits=bound)
    other = AccountingLimits(
        max_total_requests=2,
        max_requests_per_model={"ollama/llama3.2:latest": 2},
        per_request_cost_ceiling_usd=Decimal("1"),
        aggregate_cost_ceiling_usd=Decimal("2"),
    )
    with pytest.raises(AccountingError, match="already bound"):
        ledger.bind(experiment_id="exp1", limits=other)
