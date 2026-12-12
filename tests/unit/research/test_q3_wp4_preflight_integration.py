# mypy: disable-error-code="no-untyped-def,no-untyped-call,type-arg"
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cortexroute.domain import ProviderName
from cortexroute.research.dataset.io_jsonl import write_jsonl
from cortexroute.research.harness.accounting import (
    AccountingLedger,
    AccountingPolicyBinding,
)
from cortexroute.research.harness.authorization import (
    OPERATOR_CONFIRMATION_TOKEN,
    ResearchExecutionAuthorization,
)
from cortexroute.research.harness.manifest_binding import (
    DatasetProvenance,
    ExperimentInputBinding,
    canonical_jsonl_checksum,
    sha256_file,
)
from cortexroute.research.harness.preflight import run_offline_preflight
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
    ExperimentManifest,
)
from cortexroute.research.schemas.query import BenchmarkQuery
from cortexroute.research.schemas.report import DatasetValidationReport


def _manifest(**kw):
    base = dict(
        experiment_id="exp-q3",
        git_commit="abc1234",
        dataset_version="pilot-v1",
        query_manifest_ref="q.jsonl",
        allowed_models=("ollama/llama3.2:latest",),
        allowed_providers=(ProviderName.OLLAMA,),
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
    base.update(kw)
    return ExperimentManifest.build(**base)


def _dataset(tmp_path: Path):
    q = BenchmarkQuery.build(
        query_id="q1",
        dataset_version="pilot-v1",
        split=DatasetSplit.DEV_FIXTURE,
        language="en",
        query_text="What is 2+2?",
        source_type=SourceType.SYNTHETIC_FIXTURE,
        content_policy=ContentPolicy.PUBLIC_FIXTURE,
        group_id="g1",
        created_by="tester",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    a = QueryAnnotation.build(
        annotation_id="a1",
        query_id="q1",
        dataset_version="pilot-v1",
        annotation_version="v1",
        intent=QueryIntent.MATH_REASONING,
        complexity=QueryComplexity.SIMPLE,
        complexity_rationale="single-step arithmetic",
        expected_answer_type=ExpectedAnswerType.EXACT,
        evaluation_criteria=("correctness",),
        capability_requirements=("text",),
        sensitivity_class=SensitivityClass.LOW,
        annotator_id="ann1",
        annotated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    qp, ap = tmp_path / "q.jsonl", tmp_path / "a.jsonl"
    write_jsonl(qp, [q.model_dump(mode="json")], overwrite=True)
    write_jsonl(ap, [a.model_dump(mode="json")], overwrite=True)
    return qp, ap


def _report(tmp_path, q_path, a_path, **kw):
    base = dict(
        report_id="r1",
        dataset_version="pilot-v1",
        generated_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status="pass",
        checks={},
        counts={},
        issues=(),
        input_checksums={
            "query_dataset_sha256": sha256_file(q_path),
            "annotation_dataset_sha256": sha256_file(a_path),
        },
    )
    base.update(kw)
    r = DatasetValidationReport.build(**base)
    p = tmp_path / "report.json"
    p.write_text(json.dumps(r.model_dump(mode="json")), encoding="utf-8")
    return p


def _binding(m, q, a, report_path=None, **kw):
    qr = [json.loads(line) for line in q.read_text().splitlines() if line.strip()]
    ar = [json.loads(line) for line in a.read_text().splitlines() if line.strip()]
    base = dict(
        binding_id="b1",
        experiment_id=m.experiment_id,
        manifest_sha256=m.checksum_sha256,
        query_dataset_path=q.name,
        query_dataset_sha256=sha256_file(q),
        query_dataset_canonical_sha256=canonical_jsonl_checksum(qr),
        annotation_dataset_path=a.name,
        annotation_dataset_sha256=sha256_file(a),
        annotation_dataset_canonical_sha256=canonical_jsonl_checksum(ar),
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
        max_total_requests=m.limits.max_requests,
        max_requests_per_model=dict(m.limits.max_requests_per_model),
        per_request_cost_ceiling_usd=m.limits.max_estimated_cost_usd_per_request,
        aggregate_cost_ceiling_usd=m.limits.max_estimated_cost_usd_aggregate,
        git_revision=m.git_commit,
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    if report_path is not None:
        base["validation_report_path"] = report_path.name
        base["validation_report_sha256"] = sha256_file(report_path)
    base.update(kw)
    return ExperimentInputBinding.build(**base)


def _auth(m, b, root, **kw):
    base = dict(
        approval_id="ra-001",
        approved_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        expires_at_utc=datetime(2030, 1, 1, tzinfo=UTC),
        approver="owner",
        operator_confirmation=OPERATOR_CONFIRMATION_TOKEN,
        manifest_sha256=m.checksum_sha256,
        binding_sha256=b.checksum_sha256,
        query_dataset_sha256=b.query_dataset_sha256,
        annotation_dataset_sha256=b.annotation_dataset_sha256,
        allowed_provider_model_pairs=[
            {"provider": "ollama", "model_key": "ollama/llama3.2:latest"}
        ],
        approved_evidence_root=str(root),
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
    base.update(kw)
    return ResearchExecutionAuthorization.build(**base)


def _valid_package(tmp_path: Path):
    q, a = _dataset(tmp_path)
    m = _manifest()
    rp = _report(tmp_path, q, a)
    b = _binding(m, q, a, report_path=rp)
    root = tmp_path / "evidence"
    root.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    auth = _auth(m, b, root)
    ledger = AccountingLedger(tmp_path / "ledger.jsonl")
    policy = AccountingPolicyBinding.from_authorization(manifest=m, binding=b, authorization=auth)
    ledger.initialize_authorized(policy)
    return dict(
        q=q, a=a, m=m, rp=rp, b=b, root=root, repo=repo, auth=auth, ledger=ledger, policy=policy
    )


def _run(pkg, **kw):
    base = dict(
        manifest=pkg["m"],
        binding=pkg["b"],
        authorization=pkg["auth"],
        dataset_base_dir=pkg["q"].parent,
        evidence_root=pkg["root"],
        repo_root=pkg["repo"],
        strict_empirical=True,
        ledger_path=pkg["ledger"].path,
        expected_accounting_policy=pkg["policy"],
    )
    base.update(kw)
    return run_offline_preflight(**base)


@pytest.fixture(autouse=True)
def _fix_tmp_perms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    import os as _os

    _os.chmod(tmp_path, 0o700)
    orig_mkdir = Path.mkdir
    orig_makedirs = _os.makedirs

    def _mkdir(
        self: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        orig_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)
        try:
            _os.chmod(self, 0o700)
        except Exception:  # noqa: BLE001
            pass

    def _makedirs(name: str | Path, mode: int = 0o777, exist_ok: bool = False) -> None:
        orig_makedirs(name, mode=mode, exist_ok=exist_ok)
        try:
            _os.chmod(name, 0o700)
        except Exception:  # noqa: BLE001
            pass

    monkeypatch.setattr(Path, "mkdir", _mkdir)
    monkeypatch.setattr(_os, "makedirs", _makedirs)
    yield


def test_wp4_valid_offline_package(tmp_path: Path) -> None:
    pkg = _valid_package(tmp_path)
    r = _run(pkg)
    assert r.ok, r.issues


def test_wp4_missing_authorization(tmp_path: Path) -> None:
    pkg = _valid_package(tmp_path)
    r = _run(pkg, authorization=None)
    assert any(i.code == "authorization_missing" for i in r.issues)


def test_wp4_expired_authorization(tmp_path: Path) -> None:
    pkg = _valid_package(tmp_path)
    pkg["auth"] = _auth(
        pkg["m"], pkg["b"], pkg["root"], expires_at_utc=datetime(2026, 1, 2, tzinfo=UTC)
    )
    r = _run(pkg, now_utc=datetime(2026, 6, 1, tzinfo=UTC))
    assert any(i.code == "authorization_invalid" for i in r.issues)


def test_wp4_manifest_checksum_mismatch(tmp_path: Path) -> None:
    pkg = _valid_package(tmp_path)
    # tamper manifest by creating different manifest
    m2 = _manifest(git_commit="def5678")
    r = _run(pkg, manifest=m2)
    assert not r.ok


def test_wp4_binding_checksum_mismatch(tmp_path: Path) -> None:
    pkg = _valid_package(tmp_path)
    pkg["auth"] = _auth(pkg["m"], pkg["b"], pkg["root"], binding_sha256="0" * 64)
    r = _run(pkg)
    assert any(i.code == "authorization_invalid" for i in r.issues)


def test_wp4_query_dataset_checksum_mismatch(tmp_path: Path) -> None:
    pkg = _valid_package(tmp_path)
    pkg["q"].write_text(pkg["q"].read_text().replace("2+2", "3+3"), encoding="utf-8")
    r = _run(pkg)
    assert not r.ok


def test_wp4_missing_required_validation_report_checksums(tmp_path: Path) -> None:
    pkg = _valid_package(tmp_path)
    rp = _report(pkg["q"].parent, pkg["q"], pkg["a"], input_checksums={})
    pkg["b"] = _binding(pkg["m"], pkg["q"], pkg["a"], report_path=rp)
    pkg["auth"] = _auth(pkg["m"], pkg["b"], pkg["root"])
    pkg["policy"] = AccountingPolicyBinding.from_authorization(
        manifest=pkg["m"], binding=pkg["b"], authorization=pkg["auth"]
    )
    # reinit ledger binding for new policy? easier to just pass no ledger
    r = _run(pkg, ledger_path=None, expected_accounting_policy=None)
    assert not r.ok
    assert any(
        "missing required input checksums" in i.message.lower() or i.code == "binding_invalid"
        for i in r.issues
    )


def test_wp4_missing_initialized_ledger(tmp_path: Path) -> None:
    pkg = _valid_package(tmp_path)
    pkg["ledger"].path.unlink()
    r = _run(pkg)
    assert any(i.code == "ledger_missing" for i in r.issues)


def test_wp4_corrupted_ledger(tmp_path: Path) -> None:
    pkg = _valid_package(tmp_path)
    pkg["ledger"].path.write_text("{bad", encoding="utf-8")
    r = _run(pkg)
    assert any(i.code == "ledger_invalid" for i in r.issues)


def test_wp4_accounting_policy_binding_mismatch(tmp_path: Path) -> None:
    pkg = _valid_package(tmp_path)
    auth2 = _auth(pkg["m"], pkg["b"], pkg["root"], aggregate_cost_ceiling_usd="9.00")
    policy2 = AccountingPolicyBinding.from_authorization(
        manifest=pkg["m"], binding=pkg["b"], authorization=auth2
    )
    r = _run(pkg, expected_accounting_policy=policy2)
    assert any(i.code == "accounting_policy_mismatch" for i in r.issues)


def test_wp4_unknown_cost_bound_groq(tmp_path: Path) -> None:
    q, a = _dataset(tmp_path)
    m = _manifest(
        allowed_models=("groq/openai/gpt-oss-20b",),
        allowed_providers=(ProviderName.GROQ,),
        limits=ExperimentLimits(
            max_requests=1,
            max_requests_per_model={"groq/openai/gpt-oss-20b": 1},
            max_estimated_cost_usd_per_request="1.00",
            max_estimated_cost_usd_aggregate="1.00",
            timeout_seconds=30.0,
            max_input_chars=4000,
            max_output_tokens=256,
            cloud_concurrency=1,
        ),
    )
    rp = _report(tmp_path, q, a)
    b = _binding(m, q, a, report_path=rp)
    root = tmp_path / "ev"
    root.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    auth = _auth(
        m,
        b,
        root,
        allowed_provider_model_pairs=[{"provider": "groq", "model_key": "groq/openai/gpt-oss-20b"}],
        max_requests_per_model={"groq/openai/gpt-oss-20b": 1},
        max_total_requests=1,
        per_request_cost_ceiling_usd="1.00",
        aggregate_cost_ceiling_usd="1.00",
    )
    r = run_offline_preflight(
        manifest=m,
        binding=b,
        authorization=auth,
        dataset_base_dir=tmp_path,
        evidence_root=root,
        repo_root=repo,
        strict_empirical=True,
    )
    assert any(i.code == "financial_bounds_not_authorized" for i in r.issues)
    assert all(cb.dispatch_allowed is False for cb in r.cost_bounds)
