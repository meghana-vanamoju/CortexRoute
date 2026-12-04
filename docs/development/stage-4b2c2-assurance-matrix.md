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
