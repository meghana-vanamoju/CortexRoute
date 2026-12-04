# Stage 4B.2 Consolidated Offline Assurance Matrix (4B.2C.2B)

Scope: offline-only, mock/simulated, fail-closed. No real provider execution, no credentials/auth, no network inference, no empirical dataset fabrication, no ML training, no adaptive routing, no Stage 4B.2C.3.

## Claims boundary

- No independent operational trust claim.
- No complete TOCTOU elimination claim.
- No cryptographic authenticity claim.
- No exactly-once claim.
- No atomicity across independent files claim.
- No production-grade tamper resistance claim.
- Cooperative-process threat model only for mock network guard; **not** a sandbox.

## Matrix

| Area | Implemented behavior | Source | Behavioral test(s) | Result | Remaining limitation | Offline acceptance | Real-execution eligibility impact |
|---|---|---|---|---|---|---|---|
| WP6.A Mock boundary | Declarative `MockExecutionResult` outcomes only; exact internal `DeterministicMockExecutor`; arbitrary adapter/executor injection rejected at construction; `mock_execution_authorized=True` required; REAL/missing/incompatible auth rejected; cooperative socket block during mock execution. | `src/cortexroute/research/harness/authorized_runner.py` | `tests/unit/research/test_q4b2c2b_wp6a_mock_boundary.py` (7 tests) | pass | Cooperative guard, not sandbox; in-process Python can be bypassed by malicious code. | accepted (offline mock-only) | Blocks real execution; no real-execution eligibility granted. |
| WP6.B Scheduling/evidence | Configured warm-up count separated from max authorized warm-up allowance; zero configured => zero warm-up invocations; manifest order/repetitions/deterministic observation identities preserved; immutable synthetic response artifact + normalized observation + accounting finalization record linked by refs/identities; response preserved if observation publish fails and continuation blocked as uncertain; mock/simulated excluded from empirical labels. | `authorized_runner.py`, `manifest_binding.py`, `labeling/derive.py` | `tests/unit/research/test_q4b2c2b_wp6b_scheduling_evidence.py`; `test_q4b2b_authorized_runner.py` | pass | Evidence linkage is file/ref/checksum based, not cryptographically signed. | accepted | No empirical training eligibility from mock/simulated evidence. |
| WP6.C Reconciliation | Transition-specific evidence validation; required identity/checksum/outcome checks; rejects unsupported/contradictory/missing/stale/duplicate/terminal reopen; missing response artifact not proof of non-invocation; no auto redispatch/uncertain budget release; accounting invariants preserved; single authoritative anchored ledger. | `reconciliation.py`, `accounting.py` | `tests/unit/research/test_q4b2c2b_wp6c_reconciliation.py`; `test_q4b2c1_recovery_reconciliation.py` | pass | Operator/evidence trust is local and limited; no external attestation. | accepted | Reconciliation does not authorize real execution. |
| WP6.D Concurrency/interruption | Lock lifecycle/revalidation, anchored runner exact invocation/count/state assertions, restart blocks on inconsistent anchor/ledger, no auto anchor repair/appends through inconsistent state, fsync/append failure handling marks uncertain/fail-closed. | `locks.py`, `accounting.py`, `authorized_runner.py`, `recovery.py` | `tests/unit/research/test_q4b2c2a_durability.py`; selected `test_q4b2c1_recovery_reconciliation.py` | pass | No atomicity across independent files; residual TOCTOU window remains. | accepted with limitation | Real execution remains blocked until dedicated control. |
| WP6.E CLI/read-only inspection | Read-only inspection commands avoid mutation/repair/permission changes; unsafe perms rejected on inspection; explicit confirmation required for reconciliation apply; sanitized JSON output; offline only. | `scripts/research_preflight.py`, `scripts/research_recovery.py`, `storage.py` | `tests/unit/research/test_q4b2c2b_wp6e_cli.py`; existing preflight/recovery tests | pass | CLI is local operator interface; not hardened multi-user security boundary. | accepted | No real-execution command path. |

## Confirmed functional defects (fixed in 4B.2C.2B)

- Arbitrary mock adapter/executor injection path replaced by exact internal declarative executor.
- Warm-up configured count separated from max allowance.
- Reconciliation strengthened with transition-specific evidence validation and contradiction checks.
- Read-only inspection rejects unsafe directory permissions without silent fix.

## Residual threat-model limitations

- Cooperative-process only; no Python sandbox.
- Local file integrity is limited by filesystem/OS/process trust boundary.
- No independent operational trust, complete TOCTOU elimination, cryptographic authenticity, exactly-once, atomicity across independent files, or production-grade tamper resistance.

## Stage 4B.2C.3 Addendum (Offline Implementation Readiness)

| Requirement | Implemented behavior | Source | Behavioral test(s) | Result | Remaining limitation | Offline readiness | Operational readiness | Real-execution eligibility |
|---|---|---|---|---|---|---|---|---|
| WP-A Real auth schema | Separate versioned `ResearchRealExecutionAuthorization` (`4b2c3.real.v1`) with distinct confirmation, bound checksums, pins, limits, no-retry/no-fallback, integrity trust acceptance. Legacy mock auth cannot activate real runner. | `src/cortexroute/research/harness/real_authorization.py`, `real_runner.py` | `tests/unit/research/test_q4b2c3_stage.py::test_wpa_legacy_mock_authorization_cannot_activate_real_runner`, `test_wpa_real_auth_rejects_missing_real_only_fields`, `test_wpa_expired_real_authorization_rejected` | pass (targeted) | No operational auth artifact issued; schema is offline-validated only. | ready | blocked (owner auth/prereqs) | not eligible |
| WP-A Readiness classification | Typed `ReadinessClass` assessments; Groq financial bound unresolved, Qwen3 hardware deferred, Gemini financial bound unresolved, Gemma availability deferred, Ollama llama3.2 offline-implementation ready only. | `src/cortexroute/research/harness/readiness.py` | `test_wpa_readiness_groq_unresolved_and_deferred_models` | pass | Historical smoke tests never grant eligibility. | ready | blocked | not eligible |
| WP-B Closed provider selection | Only `ollama/llama3.2:latest@http://127.0.0.1:11434` allowed in offline-tested architecture; deferred/unknown/arbitrary endpoint/model digest mismatch rejected. | `src/cortexroute/research/harness/real_provider.py` | `test_wpb_deferred_provider_rejected`, `test_wpc_groq_blocked_zero_invocations` | pass | No real endpoint contact; Groq/all deferred blocked. | ready | blocked | not eligible |
| WP-B Resource monitoring | Linux `/proc/meminfo` monitor, min available/swap-growth thresholds, fail-closed unavailable. Defaults: 4GiB min, 512MiB swap growth, 2048 ctx, 256 out, 120s, concurrency 1. | `src/cortexroute/research/harness/resource_monitor.py` | `test_wpb_resource_monitor_memory_threshold`, `test_wpb_resource_monitor_swap_growth`, `test_wpc_exact_zero_invocations_on_missing_resource_monitor` | pass | Best-effort local monitor; not OS isolation; no model execution. | ready | host/resource review required | not eligible |
| WP-C Dedicated real runner | Separate `RealEmpiricalRunner`; hard-disabled normal runtime dispatch; only `is_offline_test_transport` allowed; reservation/dispatch/finalization anchor sequence; pre-transport revalidation; no auto retry/redispatch/budget release. | `src/cortexroute/research/harness/real_runner.py` | `test_wpc_no_transport_no_dispatch`, `test_wpc_non_offline_transport_rejected`, `test_wpc_reservation_anchor_advance_failure_zero_invocations`, `test_wpc_dispatch_intent_anchor_advance_failure_zero_invocations`, `test_wpc_finalization_anchor_failure_prevents_subsequent`, `test_wpc_normal_runtime_dispatch_hard_disabled` | pass | No real transport implemented; continuous in-invocation monitor is best-effort/offline test; no exactly-once. | ready | blocked | not eligible |
| WP-D/E Evidence/provenance | Immutable response+observation+accounting records; `OFFLINE_TRANSPORT_TEST` evidence class excluded from empirical labels; model/digest mismatch fails; response preserved on observation publish failure. | `real_runner.py`, `schemas/common.py`, `schemas/observation.py`, `labeling/derive.py` | `test_wpc_offline_transport_produces_test_only_evidence`, `test_wpc_mock_transport_evidence_excluded_from_empirical_labels`, `test_wpc_model_identity_mismatch`, `test_wpc_response_published_observation_publish_fails` | pass | No genuine `INFERENCE_OBSERVED` produced in this stage. | ready | blocked | not eligible |
| Carry-forward | Restart inconsistent anchored state blocks; successful restart no repeat completed observations. | `real_runner.py`, existing accounting/integrity/recovery | `test_wpc_restart_inconsistent_anchored_state_blocks`, `test_wpc_successful_restart_does_not_repeat_completed` | pass | Broader reconciliation/ack-failure matrix still needs full explicit named coverage per prompt section 8. | partial | blocked | not eligible |

## Consolidated offline acceptance

- Offline implementation readiness: **Accepted for controlled offline/mock-transport architecture** (this stage).
- Operational readiness: **Not accepted** (no owner-approved real auth, no private evidence root/budget, no trust acceptance, Groq bounds unresolved).
- Real empirical execution: **Not authorized**.
