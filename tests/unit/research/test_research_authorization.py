from datetime import UTC, datetime
from pathlib import Path

import pytest

from cortexroute.research.harness.authorization import (
    OPERATOR_CONFIRMATION_TOKEN,
    AuthorizationError,
    ResearchExecutionAuthorization,
    validate_authorization_for_manifest,
)
from cortexroute.research.schemas.common import EvidenceMode, ExperimentStatus
from cortexroute.research.schemas.manifest import (
    AuthorizationScope,
    EnvironmentPolicy,
    ExperimentLimits,
    ExperimentManifest,
)


def _manifest() -> ExperimentManifest:
    return ExperimentManifest.build(
        experiment_id="exp-auth",
        git_commit="abc1234",
        dataset_version="pilot-v1",
        query_manifest_ref="data/research/fixtures/queries.v1.jsonl",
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


def _auth(manifest: ExperimentManifest, **overrides: object) -> ResearchExecutionAuthorization:
    base = dict(
        approval_id="ra-001",
        approved_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
        approver="owner",
        operator_confirmation=OPERATOR_CONFIRMATION_TOKEN,
        manifest_sha256=manifest.checksum_sha256,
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
        approved_warmup_requests=0,
        execution_scope="offline-test",
        allow_real_execution=False,
    )
    base.update(overrides)
    return ResearchExecutionAuthorization.build(**base)


def test_authorization_validates_for_manifest(tmp_path: Path) -> None:
    m = _manifest()
    auth = _auth(m)
    validate_authorization_for_manifest(
        auth,
        m,
        binding_sha256="c" * 64,
        query_dataset_sha256="a" * 64,
        annotation_dataset_sha256="b" * 64,
        approved_evidence_root=Path("/tmp/opencode/cortexroute-evidence-test"),
        now_utc=datetime(2026, 6, 1, tzinfo=UTC),
    )


def test_authorization_rejects_expired() -> None:
    m = _manifest()
    auth = _auth(m, expires_at_utc=datetime(2026, 1, 2, tzinfo=UTC))
    with pytest.raises(AuthorizationError, match="expired"):
        validate_authorization_for_manifest(
            auth,
            m,
            binding_sha256="c" * 64,
            query_dataset_sha256="a" * 64,
            annotation_dataset_sha256="b" * 64,
            approved_evidence_root=Path("/tmp/opencode/cortexroute-evidence-test"),
            now_utc=datetime(2026, 6, 1, tzinfo=UTC),
        )


def test_authorization_rejects_manifest_checksum_mismatch() -> None:
    m = _manifest()
    auth = _auth(m, manifest_sha256="0" * 64)
    with pytest.raises(AuthorizationError, match="Manifest checksum mismatch"):
        validate_authorization_for_manifest(
            auth,
            m,
            binding_sha256="c" * 64,
            query_dataset_sha256="a" * 64,
            annotation_dataset_sha256="b" * 64,
            approved_evidence_root=Path("/tmp/opencode/cortexroute-evidence-test"),
            now_utc=datetime(2026, 6, 1, tzinfo=UTC),
        )


def test_authorization_rejects_wrong_evidence_root() -> None:
    m = _manifest()
    auth = _auth(m)
    with pytest.raises(AuthorizationError, match="evidence root mismatch"):
        validate_authorization_for_manifest(
            auth,
            m,
            binding_sha256="c" * 64,
            query_dataset_sha256="a" * 64,
            annotation_dataset_sha256="b" * 64,
            approved_evidence_root=Path("/tmp/opencode/other"),
            now_utc=datetime(2026, 6, 1, tzinfo=UTC),
        )


def test_authorization_rejects_limits_exceeding_manifest() -> None:
    m = _manifest()
    with pytest.raises(AuthorizationError, match="exceeds manifest limit"):
        auth = _auth(m, max_total_requests=999)
        validate_authorization_for_manifest(
            auth,
            m,
            binding_sha256="c" * 64,
            query_dataset_sha256="a" * 64,
            annotation_dataset_sha256="b" * 64,
            approved_evidence_root=Path("/tmp/opencode/cortexroute-evidence-test"),
            now_utc=datetime(2026, 6, 1, tzinfo=UTC),
        )


def test_authorization_rejects_unapproved_warmups() -> None:
    m = _manifest()
    auth = _auth(m, approved_warmup_requests=1, execution_scope="offline-test")
    with pytest.raises(AuthorizationError, match="Unapproved warm-up"):
        validate_authorization_for_manifest(
            auth,
            m,
            binding_sha256="c" * 64,
            query_dataset_sha256="a" * 64,
            annotation_dataset_sha256="b" * 64,
            approved_evidence_root=Path("/tmp/opencode/cortexroute-evidence-test"),
            now_utc=datetime(2026, 6, 1, tzinfo=UTC),
        )


def test_authorization_requires_explicit_confirmation() -> None:
    m = _manifest()
    with pytest.raises(Exception, match="operator_confirmation"):
        _auth(m, operator_confirmation="yes")


def test_authorization_exact_expiry_boundary_is_expired() -> None:
    m = _manifest()
    expires = datetime(2026, 6, 1, tzinfo=UTC)
    auth = _auth(m, expires_at_utc=expires)
    with pytest.raises(AuthorizationError, match="expired"):
        validate_authorization_for_manifest(
            auth,
            m,
            binding_sha256="c" * 64,
            query_dataset_sha256="a" * 64,
            annotation_dataset_sha256="b" * 64,
            approved_evidence_root=Path("/tmp/opencode/cortexroute-evidence-test"),
            now_utc=expires,
        )


def test_authorization_future_dated_rejected() -> None:
    m = _manifest()
    auth = _auth(
        m,
        approved_at_utc=datetime(2026, 6, 1, tzinfo=UTC),
        expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
    )
    with pytest.raises(AuthorizationError, match="not yet valid"):
        validate_authorization_for_manifest(
            auth,
            m,
            binding_sha256="c" * 64,
            query_dataset_sha256="a" * 64,
            annotation_dataset_sha256="b" * 64,
            approved_evidence_root=Path("/tmp/opencode/cortexroute-evidence-test"),
            now_utc=datetime(2026, 1, 1, tzinfo=UTC),
        )


def test_authorization_rejects_binding_checksum_mismatch() -> None:
    m = _manifest()
    auth = _auth(m)
    with pytest.raises(AuthorizationError, match="Binding checksum mismatch"):
        validate_authorization_for_manifest(
            auth,
            m,
            binding_sha256="0" * 64,
            query_dataset_sha256="a" * 64,
            annotation_dataset_sha256="b" * 64,
            approved_evidence_root=Path("/tmp/opencode/cortexroute-evidence-test"),
            now_utc=datetime(2026, 6, 1, tzinfo=UTC),
        )


def test_authorization_rejects_dataset_checksum_mismatch() -> None:
    m = _manifest()
    auth = _auth(m)
    with pytest.raises(AuthorizationError, match="Query dataset checksum mismatch"):
        validate_authorization_for_manifest(
            auth,
            m,
            binding_sha256="c" * 64,
            query_dataset_sha256="0" * 64,
            annotation_dataset_sha256="b" * 64,
            approved_evidence_root=Path("/tmp/opencode/cortexroute-evidence-test"),
            now_utc=datetime(2026, 6, 1, tzinfo=UTC),
        )
    with pytest.raises(AuthorizationError, match="Annotation dataset checksum mismatch"):
        validate_authorization_for_manifest(
            auth,
            m,
            binding_sha256="c" * 64,
            query_dataset_sha256="a" * 64,
            annotation_dataset_sha256="0" * 64,
            approved_evidence_root=Path("/tmp/opencode/cortexroute-evidence-test"),
            now_utc=datetime(2026, 6, 1, tzinfo=UTC),
        )


def test_authorization_rejects_invalid_provider_model_pair() -> None:
    m = _manifest()
    auth = _auth(
        m,
        allowed_provider_model_pairs=[{"provider": "groq", "model_key": "groq/openai/gpt-oss-20b"}],
        max_requests_per_model={"groq/openai/gpt-oss-20b": 10},
    )
    with pytest.raises(AuthorizationError, match="Invalid or unapproved provider/model pair"):
        validate_authorization_for_manifest(
            auth,
            m,
            binding_sha256="c" * 64,
            query_dataset_sha256="a" * 64,
            annotation_dataset_sha256="b" * 64,
            approved_evidence_root=Path("/tmp/opencode/cortexroute-evidence-test"),
            now_utc=datetime(2026, 6, 1, tzinfo=UTC),
        )


def test_authorization_rejects_contradictory_cost_limits() -> None:
    m = _manifest()
    with pytest.raises(Exception, match="cannot exceed aggregate"):
        _auth(m, per_request_cost_ceiling_usd="5.00", aggregate_cost_ceiling_usd="1.00")


def test_authorization_rejects_revalidation_after_manifest_change() -> None:
    m = _manifest()
    auth = _auth(m)
    m2 = ExperimentManifest.build(
        **{**m.model_dump(mode="json"), "checksum_sha256": "0" * 64, "random_seed": 43}
    )
    with pytest.raises(AuthorizationError, match="Manifest checksum mismatch"):
        validate_authorization_for_manifest(
            auth,
            m2,
            binding_sha256="c" * 64,
            query_dataset_sha256="a" * 64,
            annotation_dataset_sha256="b" * 64,
            approved_evidence_root=Path("/tmp/opencode/cortexroute-evidence-test"),
            now_utc=datetime(2026, 6, 1, tzinfo=UTC),
        )


def test_authorization_deep_immutability_max_requests_per_model() -> None:
    m = _manifest()
    auth = _auth(m)
    with pytest.raises(TypeError):
        auth.max_requests_per_model["ollama/llama3.2:latest"] = 999
