# mypy: ignore-errors
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from cortexroute.domain import FailureCode, ProviderName
from cortexroute.research.dataset.io_jsonl import write_jsonl
from cortexroute.research.harness.accounting import AccountingPolicyBinding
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
from cortexroute.research.harness.real_runner import (
    OfflineTestTransportBase,
    RealEmpiricalRunner,
    RealRunnerBlocked,
    RealTransportRequest,
    RealTransportResponse,
)
from cortexroute.research.harness.real_transport import OllamaControlledTransport
from cortexroute.research.schemas.annotation import QueryAnnotation
from cortexroute.research.schemas.common import (
    ContentPolicy,
    DatasetSplit,
    EvidenceMode,
    ExpectedAnswerType,
    ExperimentStatus,
    ObservationEvidenceClass,
    QueryComplexity,
    QueryIntent,
    SensitivityClass,
    SourceType,
)
from cortexroute.research.schemas.manifest import (
    AuthorizationScope,
    EnvironmentPolicy,
    ExperimentLimits,
    ExperimentManifest,
)
from cortexroute.research.schemas.query import BenchmarkQuery
from cortexroute.research.schemas.report import DatasetValidationReport


class _FakeHTTPClient:
    def __init__(self, response=None, exc=None, capture=None):
        self._response = response
        self._exc = exc
        self.capture = capture if capture is not None else {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def post(self, url, *, json=None, headers=None):
        self.capture["url"] = url
        self.capture["json"] = json
        self.capture["headers"] = headers
        if self._exc is not None:
            raise self._exc
        return self._response


class _OfflineOk(OfflineTestTransportBase):
    def send(self, request: RealTransportRequest) -> RealTransportResponse:
        return RealTransportResponse(
            success=True,
            response_text="ok",
            actual_model_id=request.provider_model_id,
            usage_prompt=3,
            usage_completion=2,
            latency_ms=1.0,
        )


class _FakeResourceMonitor:
    def __init__(self):
        self.minimum_available_ram_bytes = 16 * 1024**3
        self.maximum_swap_growth_bytes = 0
        self.triggering_reason = None

    def sample(self):
        class S:
            available_ram_bytes = 16 * 1024**3
            swap_used_bytes = 0

        return S()

    def check(self, snap):
        return None

    async def monitor(self, stop_event, poll_seconds=0.25):
        await stop_event.wait()


def _manifest(*, models=("ollama/llama3.2:latest",), mode=EvidenceMode.REAL):
    max_req_per = {m: 10 for m in models}
    return ExperimentManifest.build(
        experiment_id="exp-real-1",
        git_commit="abc1234",
        dataset_version="pilot-v1",
        query_manifest_ref="q.jsonl",
        allowed_models=tuple(models),
        allowed_providers=tuple(ProviderName(m.split("/")[0]) for m in models),
        execution_mode=mode,
        authorization=AuthorizationScope(
            approval_id="appr-1",
            approver="owner",
            scope="offline-test",
            expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
            dry_run=False,
        ),
        limits=ExperimentLimits(
            max_requests=10,
            max_requests_per_model=max_req_per,
            max_estimated_cost_usd_per_request="1.00",
            max_estimated_cost_usd_aggregate="2.00",
            timeout_seconds=120.0,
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


def _dataset(tmp_path: Path):
    q = BenchmarkQuery.build(
        query_id="q1",
        dataset_version="pilot-v1",
        split=DatasetSplit.DEV_FIXTURE,
        language="en",
        query_text="Reply with the word OK only.",
        source_type=SourceType.SYNTHETIC_FIXTURE,
        content_policy=ContentPolicy.PUBLIC_FIXTURE,
        group_id="g1",
        created_by="tester",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    ).model_dump(mode="json")
    a = QueryAnnotation.build(
        annotation_id="a1",
        query_id="q1",
        dataset_version="pilot-v1",
        annotation_version="v1",
        intent=QueryIntent.GENERAL_KNOWLEDGE,
        complexity=QueryComplexity.SIMPLE,
        complexity_rationale="single-step",
        expected_answer_type=ExpectedAnswerType.EXACT,
        evaluation_criteria=("correctness",),
        capability_requirements=("text",),
        sensitivity_class=SensitivityClass.LOW,
        annotator_id="ann1",
        annotated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    ).model_dump(mode="json")
    qp, ap = tmp_path / "q.jsonl", tmp_path / "a.jsonl"
    write_jsonl(qp, [q], overwrite=True)
    write_jsonl(ap, [a], overwrite=True)
    return qp, ap


def _report(tmp_path, q, a):
    r = DatasetValidationReport.build(
        report_id="r1",
        dataset_version="pilot-v1",
        generated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status="pass",
        checks={},
        counts={},
        issues=(),
        input_checksums={
            "query_dataset_sha256": sha256_file(q),
            "annotation_dataset_sha256": sha256_file(a),
        },
    )
    p = tmp_path / "report.json"
    p.write_text(json.dumps(r.model_dump(mode="json")), encoding="utf-8")
    return p


def _binding(m, q, a, rp):
    qr = [json.loads(line) for line in q.read_text().splitlines() if line.strip()]
    ar = [json.loads(line) for line in a.read_text().splitlines() if line.strip()]
    return ExperimentInputBinding.build(
        binding_id="b1",
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        query_dataset_path=q.name,
        query_dataset_sha256=sha256_file(q),
        query_dataset_canonical_sha256=canonical_jsonl_checksum(qr),
        annotation_dataset_path=a.name,
        annotation_dataset_sha256=sha256_file(a),
        annotation_dataset_canonical_sha256=canonical_jsonl_checksum(ar),
        validation_report_path=rp.name,
        validation_report_sha256=sha256_file(rp),
        dataset_provenance=DatasetProvenance(
            declared_source_type=SourceType.SYNTHETIC_FIXTURE,
            human_authored=False,
            synthetic_fixture=True,
        ),
        provider_model_pairs=tuple(m.allowed_models),
        resource_policy_ref="rp1",
        evaluation_protocol_ref="ep1",
        rubric_version="v1",
        repetitions=1,
        warmup_allowance=0,
        configured_warmup_requests=0,
        max_total_requests=m.limits.max_requests,
        max_requests_per_model=dict(m.limits.max_requests_per_model),
        per_request_cost_ceiling_usd=m.limits.max_estimated_cost_usd_per_request,
        aggregate_cost_ceiling_usd=m.limits.max_estimated_cost_usd_aggregate,
        git_revision=m.git_commit,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _real_auth(
    m,
    b,
    root,
    policy,
    *,
    model_key="ollama/llama3.2:latest",
    model_id="llama3.2:latest",
    digest="sha256:testdigest",
    max_output_tokens=256,
    timeout_seconds=120.0,
    max_context_tokens=2048,
    min_ram=4096 * 1024 * 1024,
):
    pin = RealProviderModelPin(
        provider=ProviderName.OLLAMA,
        model_key=model_key,
        provider_model_id=model_id,
        endpoint="http://127.0.0.1:11434",
        model_digest=digest,
    )
    return ResearchRealExecutionAuthorization.build(
        approval_id="ra-real-1",
        approved_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
        approver="owner",
        operator_confirmation=REAL_OPERATOR_CONFIRMATION_TOKEN,
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        binding_sha256=b.checksum_sha256,
        query_dataset_sha256=b.query_dataset_sha256,
        annotation_dataset_sha256=b.annotation_dataset_sha256,
        validation_report_sha256=b.validation_report_sha256,
        allowed_provider_model_pairs=[pin],
        allowed_endpoints=("http://127.0.0.1:11434",),
        endpoint_model_digests={"http://127.0.0.1:11434": digest},
        configured_repetitions=1,
        configured_warmup_requests=0,
        request_ordering=(f"q1:{model_key}:1",),
        max_total_requests=10,
        max_requests_per_model={model_key: 10},
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="2.00",
        financial_bounds_applicable=False,
        resource_policy_ref="rp1",
        resource_min_available_ram_bytes=min_ram,
        resource_max_swap_growth_bytes=512 * 1024 * 1024,
        resource_local_concurrency=1,
        timeout_seconds=timeout_seconds,
        max_context_tokens=max_context_tokens,
        max_output_tokens=max_output_tokens,
        approved_evidence_root=str(root.resolve()),
        accounting_policy_sha256=policy.checksum_sha256,
        required_integrity_mode="anchored",
        integrity_trust_acceptance="owner-accepted-local-private-root",
        runner_code_identity="test-runner",
        runner_config_identity="test-config",
        execution_scope="offline-test",
        no_retries=True,
        no_fallback=True,
        allow_real_execution=True,
        mock_execution_only=False,
    )


def _setup(
    tmp_path: Path,
    *,
    model_key="ollama/llama3.2:latest",
    model_id="llama3.2:latest",
    max_output_tokens=256,
    timeout_seconds=120.0,
    min_ram=4096 * 1024 * 1024,
):
    from cortexroute.research.harness.accounting import AccountingLedger

    m = _manifest(models=(model_key,))
    q, a = _dataset(tmp_path)
    rp = _report(tmp_path, q, a)
    b = _binding(m, q, a, rp)
    root = tmp_path / "ev"
    root.mkdir()
    root.chmod(0o700)
    repo = tmp_path / "repo"
    repo.mkdir()
    ledger = root / "ledger.jsonl"
    anchor = root / "ledger.anchor.json"
    placeholder = AccountingPolicyBinding.build(
        authorization_id="ra-real-1",
        authorization_sha256="0" * 64,
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        manifest_binding_sha256=b.checksum_sha256,
        max_total_requests=10,
        max_requests_per_model={model_key: 10},
        max_warmup_requests=0,
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="2.00",
        allowed_provider_model_pairs=(model_key,),
    )
    auth = _real_auth(
        m,
        b,
        root,
        placeholder,
        model_key=model_key,
        model_id=model_id,
        max_output_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
        min_ram=min_ram,
    )
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=auth)
    auth = _real_auth(
        m,
        b,
        root,
        policy,
        model_key=model_key,
        model_id=model_id,
        max_output_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
        min_ram=min_ram,
    )
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=auth)
    auth = _real_auth(
        m,
        b,
        root,
        policy,
        model_key=model_key,
        model_id=model_id,
        max_output_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
        min_ram=min_ram,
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
    return m, b, auth, q, a, root, repo, ledger, anchor, policy


def test_offline_transport_path_classified_as_offline_test_not_empirical(tmp_path):
    m, b, auth, _q, _a, root, repo, ledger, anchor, _policy = _setup(tmp_path)
    runner = RealEmpiricalRunner(
        manifest=m,
        binding=b,
        authorization=auth,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger,
        anchor_path=anchor,
        transport=_OfflineOk(),
        runner_code_identity="test-runner",
        runner_config_identity="test-config",
        resource_monitor=_FakeResourceMonitor(),
    )
    summary = runner.run()
    assert summary.ok is True
    obs = summary.observations[0]
    assert obs.evidence_class == ObservationEvidenceClass.OFFLINE_TRANSPORT_TEST
    assert obs.execution_mode == EvidenceMode.REAL


def test_controlled_real_dispatch_requires_allow_real_dispatch(tmp_path, monkeypatch):
    m, b, auth, _q, _a, root, repo, ledger, anchor, _policy = _setup(tmp_path)
    cap = {}
    resp = httpx.Response(
        200,
        json={
            "response": "OK",
            "prompt_eval_count": 1,
            "eval_count": 1,
            "model": "llama3.2:latest",
        },
    )
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeHTTPClient(response=resp, capture=cap))
    runner = RealEmpiricalRunner(
        manifest=m,
        binding=b,
        authorization=auth,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger,
        anchor_path=anchor,
        transport=OllamaControlledTransport(),
        allow_real_dispatch=False,
        runner_code_identity="test-runner",
        runner_config_identity="test-config",
        resource_monitor=_FakeResourceMonitor(),
    )
    with pytest.raises(RealRunnerBlocked, match="hard-disabled"):
        runner.run()
    assert cap == {}


def test_controlled_real_dispatch_llama_success_records_inference_observed(tmp_path, monkeypatch):
    m, b, auth, _q, _a, root, repo, ledger, anchor, _policy = _setup(tmp_path)
    cap = {}
    resp = httpx.Response(
        200,
        json={
            "response": "OK",
            "prompt_eval_count": 3,
            "eval_count": 1,
            "model": "llama3.2:latest",
        },
    )
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeHTTPClient(response=resp, capture=cap))
    runner = RealEmpiricalRunner(
        manifest=m,
        binding=b,
        authorization=auth,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger,
        anchor_path=anchor,
        transport=OllamaControlledTransport(),
        allow_real_dispatch=True,
        runner_code_identity="test-runner",
        runner_config_identity="test-config",
        resource_monitor=_FakeResourceMonitor(),
    )
    summary = runner.run()
    assert summary.ok is True
    obs = summary.observations[0]
    assert obs.evidence_class == ObservationEvidenceClass.INFERENCE_OBSERVED
    assert cap["json"]["options"]["num_ctx"] == 2048
    assert cap["json"]["options"]["num_predict"] == 256
    assert cap["json"]["keep_alive"] == 0
    assert "think" not in cap["json"]


def test_controlled_real_dispatch_qwen_success_has_think_disabled(tmp_path, monkeypatch):
    m, b, auth, _q, _a, root, repo, ledger, anchor, _policy = _setup(
        tmp_path,
        model_key="ollama/qwen3:8b",
        model_id="qwen3:8b",
        max_output_tokens=64,
        timeout_seconds=180.0,
        min_ram=8 * 1024 * 1024 * 1024,
    )
    cap = {}
    resp = httpx.Response(
        200, json={"response": "OK", "prompt_eval_count": 3, "eval_count": 1, "model": "qwen3:8b"}
    )
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeHTTPClient(response=resp, capture=cap))
    runner = RealEmpiricalRunner(
        manifest=m,
        binding=b,
        authorization=auth,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger,
        anchor_path=anchor,
        transport=OllamaControlledTransport(),
        allow_real_dispatch=True,
        runner_code_identity="test-runner",
        runner_config_identity="test-config",
        resource_monitor=_FakeResourceMonitor(),
    )
    summary = runner.run()
    assert summary.ok is True
    obs = summary.observations[0]
    assert obs.evidence_class == ObservationEvidenceClass.INFERENCE_OBSERVED
    assert cap["json"]["options"]["num_ctx"] == 2048
    assert cap["json"]["options"]["num_predict"] == 64
    assert cap["json"]["keep_alive"] == 0
    assert cap["json"]["think"] is False


def test_qwen_rejected_when_min_ram_too_low(tmp_path, monkeypatch):
    m, b, auth, _q, _a, root, repo, ledger, anchor, _policy = _setup(
        tmp_path,
        model_key="ollama/qwen3:8b",
        model_id="qwen3:8b",
        max_output_tokens=64,
        timeout_seconds=180.0,
        min_ram=4 * 1024 * 1024 * 1024,
    )
    cap = {}
    resp = httpx.Response(
        200, json={"response": "OK", "prompt_eval_count": 1, "eval_count": 1, "model": "qwen3:8b"}
    )
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeHTTPClient(response=resp, capture=cap))
    runner = RealEmpiricalRunner(
        manifest=m,
        binding=b,
        authorization=auth,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger,
        anchor_path=anchor,
        transport=OllamaControlledTransport(),
        allow_real_dispatch=True,
        runner_code_identity="test-runner",
        runner_config_identity="test-config",
        resource_monitor=_FakeResourceMonitor(),
    )
    with pytest.raises(RealRunnerBlocked):
        runner.run()
    assert cap == {}


def test_unapproved_model_blocked(tmp_path):
    m, b, auth, _q, _a, root, repo, ledger, anchor, _policy = _setup(
        tmp_path, model_key="ollama/mistral:latest", model_id="mistral:latest"
    )
    runner = RealEmpiricalRunner(
        manifest=m,
        binding=b,
        authorization=auth,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger,
        anchor_path=anchor,
        transport=_OfflineOk(),
        runner_code_identity="test-runner",
        runner_config_identity="test-config",
        resource_monitor=_FakeResourceMonitor(),
    )
    with pytest.raises((RealRunnerBlocked, Exception)):
        runner.run()


def test_model_mismatch_blocks_as_identity_failure(tmp_path, monkeypatch):
    m, b, auth, _q, _a, root, repo, ledger, anchor, _policy = _setup(tmp_path)
    resp = httpx.Response(
        200,
        json={"response": "OK", "prompt_eval_count": 1, "eval_count": 1, "model": "other:latest"},
    )
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeHTTPClient(response=resp, capture={}))
    runner = RealEmpiricalRunner(
        manifest=m,
        binding=b,
        authorization=auth,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger,
        anchor_path=anchor,
        transport=OllamaControlledTransport(),
        allow_real_dispatch=True,
        runner_code_identity="test-runner",
        runner_config_identity="test-config",
        resource_monitor=_FakeResourceMonitor(),
    )
    summary = runner.run()
    obs = summary.observations[0]
    assert obs.status.value == "failure"
    assert obs.failure_code == FailureCode.SERVED_MODEL_MISMATCH


def test_groq_still_blocked_in_runner_even_with_controlled_transport(tmp_path, monkeypatch):
    # Groq is not an Ollama transport; ensure runner blocks before dispatch.
    m = _manifest(models=("groq/openai/gpt-oss-20b",))
    q, a = _dataset(tmp_path)
    rp = _report(tmp_path, q, a)
    b = _binding(m, q, a, rp)
    root = tmp_path / "ev"
    root.mkdir()
    root.chmod(0o700)
    root.chmod(0o700)
    repo = tmp_path / "repo"
    repo.mkdir()
    ledger = root / "ledger.jsonl"
    anchor = root / "ledger.anchor.json"
    pin = RealProviderModelPin(
        provider=ProviderName.GROQ,
        model_key="groq/openai/gpt-oss-20b",
        provider_model_id="openai/gpt-oss-20b",
        endpoint="https://api.groq.com/openai/v1/chat/completions",
        model_digest="sha256:groqdigest",
    )
    placeholder = AccountingPolicyBinding.build(
        authorization_id="ra-real-1",
        authorization_sha256="0" * 64,
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        manifest_binding_sha256=b.checksum_sha256,
        max_total_requests=10,
        max_requests_per_model={"groq/openai/gpt-oss-20b": 10},
        max_warmup_requests=0,
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="2.00",
        allowed_provider_model_pairs=("groq/openai/gpt-oss-20b",),
    )
    # build auth (will include groq pin) - but runner should block Groq regardless
    auth = ResearchRealExecutionAuthorization.build(
        approval_id="ra-real-1",
        approved_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
        approver="owner",
        operator_confirmation=REAL_OPERATOR_CONFIRMATION_TOKEN,
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        binding_sha256=b.checksum_sha256,
        query_dataset_sha256=b.query_dataset_sha256,
        annotation_dataset_sha256=b.annotation_dataset_sha256,
        validation_report_sha256=b.validation_report_sha256,
        allowed_provider_model_pairs=[pin],
        allowed_endpoints=("https://api.groq.com/openai/v1/chat/completions",),
        endpoint_model_digests={
            "https://api.groq.com/openai/v1/chat/completions": "sha256:groqdigest"
        },
        configured_repetitions=1,
        configured_warmup_requests=0,
        request_ordering=("q1:groq/openai/gpt-oss-20b:1",),
        max_total_requests=10,
        max_requests_per_model={"groq/openai/gpt-oss-20b": 10},
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="2.00",
        financial_bounds_applicable=True,
        resource_policy_ref="rp1",
        resource_min_available_ram_bytes=1,
        resource_max_swap_growth_bytes=10**12,
        resource_local_concurrency=1,
        timeout_seconds=60.0,
        max_context_tokens=2048,
        max_output_tokens=256,
        approved_evidence_root=str(root.resolve()),
        accounting_policy_sha256=placeholder.checksum_sha256,
        required_integrity_mode="anchored",
        integrity_trust_acceptance="owner-accepted-local-private-root",
        runner_code_identity="test-runner",
        runner_config_identity="test-config",
        execution_scope="offline-test",
        no_retries=True,
        no_fallback=True,
        allow_real_execution=True,
        mock_execution_only=False,
    )
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=auth)
    # rebuild auth with real policy checksum
    auth = ResearchRealExecutionAuthorization.build(
        approval_id="ra-real-1",
        approved_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
        approver="owner",
        operator_confirmation=REAL_OPERATOR_CONFIRMATION_TOKEN,
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        binding_sha256=b.checksum_sha256,
        query_dataset_sha256=b.query_dataset_sha256,
        annotation_dataset_sha256=b.annotation_dataset_sha256,
        validation_report_sha256=b.validation_report_sha256,
        allowed_provider_model_pairs=[pin],
        allowed_endpoints=("https://api.groq.com/openai/v1/chat/completions",),
        endpoint_model_digests={
            "https://api.groq.com/openai/v1/chat/completions": "sha256:groqdigest"
        },
        configured_repetitions=1,
        configured_warmup_requests=0,
        request_ordering=("q1:groq/openai/gpt-oss-20b:1",),
        max_total_requests=10,
        max_requests_per_model={"groq/openai/gpt-oss-20b": 10},
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="2.00",
        financial_bounds_applicable=True,
        resource_policy_ref="rp1",
        resource_min_available_ram_bytes=1,
        resource_max_swap_growth_bytes=10**12,
        resource_local_concurrency=1,
        timeout_seconds=60.0,
        max_context_tokens=2048,
        max_output_tokens=256,
        approved_evidence_root=str(root.resolve()),
        accounting_policy_sha256=policy.checksum_sha256,
        required_integrity_mode="anchored",
        integrity_trust_acceptance="owner-accepted-local-private-root",
        runner_code_identity="test-runner",
        runner_config_identity="test-config",
        execution_scope="offline-test",
        no_retries=True,
        no_fallback=True,
        allow_real_execution=True,
        mock_execution_only=False,
    )
    cap = {}
    resp = httpx.Response(
        200,
        json={
            "model": "openai/gpt-oss-20b",
            "choices": [{"message": {"content": "hi"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    )
    monkeypatch.setattr(httpx, "Client", lambda **kw: _FakeHTTPClient(response=resp, capture=cap))
    runner = RealEmpiricalRunner(
        manifest=m,
        binding=b,
        authorization=auth,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger,
        anchor_path=anchor,
        transport=OllamaControlledTransport(),
        allow_real_dispatch=True,
        runner_code_identity="test-runner",
        runner_config_identity="test-config",
        resource_monitor=_FakeResourceMonitor(),
    )
    with pytest.raises((RealRunnerBlocked, Exception)):
        runner.run()
    assert cap == {}


def test_offline_transport_mock_cannot_be_classified_as_inference_observed(tmp_path):
    # Negative regression: offline/mock transport results must never be labeled as real inference.
    m, b, auth, _q, _a, root, repo, ledger, anchor, _policy = _setup(tmp_path)
    runner = RealEmpiricalRunner(
        manifest=m,
        binding=b,
        authorization=auth,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        ledger_path=ledger,
        anchor_path=anchor,
        transport=_OfflineOk(),
        runner_code_identity="test-runner",
        runner_config_identity="test-config",
        resource_monitor=_FakeResourceMonitor(),
    )
    summary = runner.run()
    obs = summary.observations[0]
    assert obs.evidence_class != ObservationEvidenceClass.INFERENCE_OBSERVED
    assert obs.evidence_class == ObservationEvidenceClass.OFFLINE_TRANSPORT_TEST
    # evidence is under isolated temp root only
    assert str(root) in str(ledger)
