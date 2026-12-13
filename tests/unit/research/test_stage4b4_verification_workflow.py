# mypy: ignore-errors
from __future__ import annotations

import json
from pathlib import Path

from cortexroute.research.dataset.io_jsonl import read_jsonl
from cortexroute.research.harness.real_runner import (
    OfflineTestTransportBase,
    RealEmpiricalRunner,
    RealTransportRequest,
    RealTransportResponse,
)
from cortexroute.research.schemas.manifest import ExperimentManifest


def _run_prepare(tmp_path: Path, model_key: str = "ollama/llama3.2:latest"):
    import sys

    from scripts.research_verification import main

    out = tmp_path / "out"
    argv = [
        "research_verification.py",
        "prepare",
        "--out-dir",
        str(out),
        "--experiment-id",
        "verify-exp-1",
        "--binding-id",
        "verify-bind-1",
        "--git-commit",
        "abc1234",
        "--dataset-version",
        "pilot-v1",
        "--model-key",
        model_key,
        "--resource-policy-ref",
        "policy-v1",
    ]
    old = sys.argv
    try:
        sys.argv = argv
        rc = main()
    finally:
        sys.argv = old
    return rc, out


def test_prepare_creates_verification_only_scope_no_dispatch(tmp_path):
    import subprocess
    import sys

    out = tmp_path / "out"
    cmd = [
        sys.executable,
        "scripts/research_verification.py",
        "prepare",
        "--out-dir",
        str(out),
        "--experiment-id",
        "verify-exp-1",
        "--binding-id",
        "verify-bind-1",
        "--git-commit",
        "abc1234",
        "--dataset-version",
        "pilot-v1",
        "--model-key",
        "ollama/llama3.2:latest",
        "--resource-policy-ref",
        "policy-v1",
    ]
    r = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    scope = json.loads((out / "evidence-plan" / "verification-scope.json").read_text())
    assert manifest["execution_purpose"] == "verification"
    assert manifest["limits"]["max_requests"] == 1
    assert scope["prompt"] == "Reply with the word OK only."
    qs = read_jsonl(out / "dataset" / "queries.jsonl")
    assert len(qs) == 1
    assert qs[0]["query_text"] == "Reply with the word OK only."


def test_verification_purpose_propagated_to_observation(tmp_path):
    # Use offline transport (no real dispatch) and verify purpose is recorded.
    from datetime import UTC, datetime

    from cortexroute.domain import ProviderName
    from cortexroute.research.dataset.io_jsonl import write_jsonl
    from cortexroute.research.harness.accounting import AccountingLedger, AccountingPolicyBinding
    from cortexroute.research.harness.manifest_binding import (
        DatasetProvenance,
        ExperimentInputBinding,
        canonical_jsonl_checksum,
        sha256_file,
    )
    from cortexroute.research.harness.real_authorization import (
        REAL_OPERATOR_CONFIRMATION_TOKEN,
        RealProviderModelPin,
        ResearchRealExecutionAuthorization,
    )
    from cortexroute.research.schemas.annotation import QueryAnnotation
    from cortexroute.research.schemas.common import (
        ContentPolicy,
        DatasetSplit,
        EvidenceMode,
        ExpectedAnswerType,
        ExperimentStatus,
        QueryComplexity,
        QueryIntent,
        SensitivityClass,
        SourceType,
    )
    from cortexroute.research.schemas.manifest import (
        AuthorizationScope,
        EnvironmentPolicy,
        ExperimentLimits,
    )
    from cortexroute.research.schemas.query import BenchmarkQuery
    from cortexroute.research.schemas.report import DatasetValidationReport

    m = ExperimentManifest.build(
        experiment_id="exp-v",
        git_commit="abc1234",
        dataset_version="pilot-v1",
        query_manifest_ref="q.jsonl",
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=(ProviderName.OLLAMA,),
        execution_mode=EvidenceMode.REAL,
        execution_purpose="verification",
        authorization=AuthorizationScope(
            approval_id="a",
            approver="o",
            scope="verification",
            expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
            dry_run=False,
        ),
        limits=ExperimentLimits(
            max_requests=1,
            max_requests_per_model={"ollama/llama3.2:latest": 1},
            max_estimated_cost_usd_per_request="0",
            max_estimated_cost_usd_aggregate="0",
            timeout_seconds=120.0,
            max_input_chars=4000,
            max_output_tokens=32,
            cloud_concurrency=1,
        ),
        random_seed=1,
        repetitions=1,
        environment_policy=EnvironmentPolicy(),
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status=ExperimentStatus.PLANNED,
    )
    q = BenchmarkQuery.build(
        query_id="q1",
        dataset_version="pilot-v1",
        split=DatasetSplit.DEV_FIXTURE,
        language="en",
        query_text="Reply with the word OK only.",
        source_type=SourceType.SYNTHETIC_FIXTURE,
        content_policy=ContentPolicy.PUBLIC_FIXTURE,
        group_id="g1",
        created_by="t",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    ).model_dump(mode="json")
    a = QueryAnnotation.build(
        annotation_id="a1",
        query_id="q1",
        dataset_version="pilot-v1",
        annotation_version="v1",
        intent=QueryIntent.INSTRUCTION_FOLLOWING,
        complexity=QueryComplexity.SIMPLE,
        complexity_rationale="single-step verification instruction",
        expected_answer_type=ExpectedAnswerType.EXACT,
        evaluation_criteria=("ok",),
        capability_requirements=("text",),
        sensitivity_class=SensitivityClass.LOW,
        annotator_id="t",
        annotated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    ).model_dump(mode="json")
    qf = tmp_path / "q.jsonl"
    af = tmp_path / "a.jsonl"
    write_jsonl(qf, [q], overwrite=True)
    write_jsonl(af, [a], overwrite=True)
    rep = DatasetValidationReport.build(
        report_id="r1",
        dataset_version="pilot-v1",
        generated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status="pass",
        checks={},
        counts={},
        issues=(),
        input_checksums={
            "query_dataset_sha256": sha256_file(qf),
            "annotation_dataset_sha256": sha256_file(af),
        },
    )
    rp = tmp_path / "r.json"
    rp.write_text(json.dumps(rep.model_dump(mode="json")))
    qr = read_jsonl(qf)
    ar = read_jsonl(af)
    b = ExperimentInputBinding.build(
        binding_id="b1",
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        query_dataset_path=qf.name,
        query_dataset_sha256=sha256_file(qf),
        query_dataset_canonical_sha256=canonical_jsonl_checksum(qr),
        annotation_dataset_path=af.name,
        annotation_dataset_sha256=sha256_file(af),
        annotation_dataset_canonical_sha256=canonical_jsonl_checksum(ar),
        validation_report_path=rp.name,
        validation_report_sha256=sha256_file(rp),
        dataset_provenance=DatasetProvenance(
            declared_source_type=SourceType.SYNTHETIC_FIXTURE,
            human_authored=False,
            synthetic_fixture=True,
        ),
        provider_model_pairs=("ollama/llama3.2:latest",),
        resource_policy_ref="p",
        evaluation_protocol_ref="e",
        rubric_version="v1",
        repetitions=1,
        warmup_allowance=0,
        configured_warmup_requests=0,
        max_total_requests=1,
        max_requests_per_model={"ollama/llama3.2:latest": 1},
        per_request_cost_ceiling_usd="0",
        aggregate_cost_ceiling_usd="0",
        git_revision=m.git_commit,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    root = tmp_path / "ev"
    root.mkdir()
    root.chmod(0o700)
    repo = tmp_path / "repo"
    repo.mkdir()
    ledger = root / "l.jsonl"
    anchor = root / "a.json"
    placeholder = AccountingPolicyBinding.build(
        authorization_id="ra1",
        authorization_sha256="0" * 64,
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        manifest_binding_sha256=b.checksum_sha256,
        max_total_requests=1,
        max_requests_per_model={"ollama/llama3.2:latest": 1},
        max_warmup_requests=0,
        per_request_cost_ceiling_usd="0",
        aggregate_cost_ceiling_usd="0",
        allowed_provider_model_pairs=("ollama/llama3.2:latest",),
    )
    auth = ResearchRealExecutionAuthorization.build(
        approval_id="ra1",
        approved_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
        approver="o",
        operator_confirmation=REAL_OPERATOR_CONFIRMATION_TOKEN,
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        binding_sha256=b.checksum_sha256,
        query_dataset_sha256=b.query_dataset_sha256,
        annotation_dataset_sha256=b.annotation_dataset_sha256,
        validation_report_sha256=b.validation_report_sha256,
        allowed_provider_model_pairs=[
            RealProviderModelPin(
                provider=ProviderName.OLLAMA,
                model_key="ollama/llama3.2:latest",
                provider_model_id="llama3.2:latest",
                endpoint="http://127.0.0.1:11434",
                model_digest="sha256:d",
            )
        ],
        allowed_endpoints=("http://127.0.0.1:11434",),
        endpoint_model_digests={"http://127.0.0.1:11434": "sha256:d"},
        configured_repetitions=1,
        configured_warmup_requests=0,
        request_ordering=("q1:ollama/llama3.2:latest:1",),
        max_total_requests=1,
        max_requests_per_model={"ollama/llama3.2:latest": 1},
        per_request_cost_ceiling_usd="0",
        aggregate_cost_ceiling_usd="0",
        financial_bounds_applicable=False,
        resource_policy_ref="p",
        resource_min_available_ram_bytes=4 * 1024**3,
        resource_max_swap_growth_bytes=512 * 1024**2,
        resource_local_concurrency=1,
        timeout_seconds=120.0,
        max_context_tokens=2048,
        max_output_tokens=32,
        approved_evidence_root=str(root.resolve()),
        accounting_policy_sha256=placeholder.checksum_sha256,
        required_integrity_mode="anchored",
        integrity_trust_acceptance="owner-accepted-local-private-root",
        runner_code_identity="r",
        runner_config_identity="c",
        execution_scope="verification",
        no_retries=True,
        no_fallback=True,
        allow_real_execution=True,
        mock_execution_only=False,
    )
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=auth)
    auth = ResearchRealExecutionAuthorization.build(
        approval_id="ra1",
        approved_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
        approver="o",
        operator_confirmation=REAL_OPERATOR_CONFIRMATION_TOKEN,
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        binding_sha256=b.checksum_sha256,
        query_dataset_sha256=b.query_dataset_sha256,
        annotation_dataset_sha256=b.annotation_dataset_sha256,
        validation_report_sha256=b.validation_report_sha256,
        allowed_provider_model_pairs=[
            RealProviderModelPin(
                provider=ProviderName.OLLAMA,
                model_key="ollama/llama3.2:latest",
                provider_model_id="llama3.2:latest",
                endpoint="http://127.0.0.1:11434",
                model_digest="sha256:d",
            )
        ],
        allowed_endpoints=("http://127.0.0.1:11434",),
        endpoint_model_digests={"http://127.0.0.1:11434": "sha256:d"},
        configured_repetitions=1,
        configured_warmup_requests=0,
        request_ordering=("q1:ollama/llama3.2:latest:1",),
        max_total_requests=1,
        max_requests_per_model={"ollama/llama3.2:latest": 1},
        per_request_cost_ceiling_usd="0",
        aggregate_cost_ceiling_usd="0",
        financial_bounds_applicable=False,
        resource_policy_ref="p",
        resource_min_available_ram_bytes=4 * 1024**3,
        resource_max_swap_growth_bytes=512 * 1024**2,
        resource_local_concurrency=1,
        timeout_seconds=120.0,
        max_context_tokens=2048,
        max_output_tokens=32,
        approved_evidence_root=str(root.resolve()),
        accounting_policy_sha256=policy.checksum_sha256,
        required_integrity_mode="anchored",
        integrity_trust_acceptance="owner-accepted-local-private-root",
        runner_code_identity="r",
        runner_config_identity="c",
        execution_scope="verification",
        no_retries=True,
        no_fallback=True,
        allow_real_execution=True,
        mock_execution_only=False,
    )
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=auth)
    led = AccountingLedger(ledger)
    led.initialize_authorized(policy)
    led.initialize_integrity(
        binding=policy,
        anchor_path=anchor,
        integrity_mode="local_external_limited",
        operator_confirmation="I_CONFIRM_INTEGRITY_INITIALIZATION",
    )

    class _T(OfflineTestTransportBase):
        def send(self, request: RealTransportRequest):
            return RealTransportResponse(
                success=True,
                response_text="OK",
                actual_model_id=request.provider_model_id,
                usage_prompt=1,
                usage_completion=1,
            )

    class _M:
        minimum_available_ram_bytes = 16 * 1024**3
        maximum_swap_growth_bytes = 0
        triggering_reason = None

        def sample(self):
            return type("S", (), {"available_ram_bytes": 16 * 1024**3, "swap_used_bytes": 0})()

        def check(self, snap):
            return None

        async def monitor(self, stop_event, poll_seconds=0.25):
            await stop_event.wait()

    runner = RealEmpiricalRunner(
        manifest=m,
        binding=b,
        authorization=auth,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger,
        anchor_path=anchor,
        transport=_T(),
        runner_code_identity="r",
        runner_config_identity="c",
        resource_monitor=_M(),
    )
    summary = runner.run()
    obs = summary.observations[0]
    assert obs.execution_purpose == "verification"
    # must not be mislabeled as empirical measurement; purpose is explicit
    resp_files = list(root.rglob("*.json"))
    # observation/response payloads should carry execution_purpose=verification
    payloads = [json.loads(x.read_text()) for x in resp_files]
    assert any(p.get("execution_purpose") == "verification" for p in payloads)


def test_verification_observations_excluded_from_empirical_labeling():
    from datetime import UTC, datetime

    from cortexroute.domain import ProviderName
    from cortexroute.research.labeling.derive import derive_label
    from cortexroute.research.labeling.policy import LabelPolicy
    from cortexroute.research.schemas.common import (
        DatasetSplit,
        EvidenceMode,
        ObservationEvidenceClass,
        ObservationStatus,
    )
    from cortexroute.research.schemas.observation import ExecutionObservation

    obs = ExecutionObservation.build(
        observation_id="obs-v",
        experiment_id="exp-v",
        query_id="q1",
        repetition=1,
        requested_model_key="ollama/llama3.2:latest",
        requested_provider=ProviderName.OLLAMA,
        execution_mode=EvidenceMode.REAL,
        execution_purpose="verification",
        evidence_class=ObservationEvidenceClass.INFERENCE_OBSERVED,
        started_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        ended_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status=ObservationStatus.SUCCESS,
        config_hash="0" * 64,
    )
    label = derive_label(
        query_id="q1",
        dataset_version="pilot-v1",
        split=DatasetSplit.TRAIN,
        label_policy=LabelPolicy(policy_id="p1", version="v1"),
        observations=[obs],
        assessments=[],
        eligible_models=["ollama/llama3.2:latest"],
    )
    d = label.model_dump(mode="json")
    # verification must not count as empirical evidence
    assert d.get("label_status") == "insufficient_evidence"
    assert d.get("empirical") is False
    assert d.get("suitable_models") == []
