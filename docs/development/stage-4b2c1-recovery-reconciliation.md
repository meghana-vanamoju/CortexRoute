# Stage 4B.2C.1 — Durable Recovery and Reconciliation

## Status

Offline/mock-only development. No real provider dispatch, authentication, credentials, API spending, or model downloads. REAL execution remains rejected.

## Recovery architecture

- `src/cortexroute/research/harness/recovery.py`: read-only `RecoveryInspector` reconstructs attempt state from authoritative accounting ledger + policy binding + evidence root. No adapter invocation, no ledger/evidence mutation.
- `src/cortexroute/research/harness/reconciliation.py`: typed `ReconciliationDecision` (HashedRecord), append-only auditability, operator-confirmed application appends ledger record under lock after revalidation.
- `scripts/research_recovery.py`: offline inspect/validate-decision/apply CLI. Apply requires explicit `--confirm`.

## State classification

Classifications: `never_reserved`, `reserved_no_dispatch_intent`, `dispatch_intent_recorded`, `invocation_outcome_unknown`, `evidence_persisted_accounting_not_finalized`, `completed`, `failed`, `uncertain`, `reconciled`, `corrupted_or_inconsistent`, `missing_initialized_ledger`, `missing_or_mismatched_accounting_policy`.

Dispatch intent is not proof of adapter invocation. Missing evidence is not proof of no invocation. Authoritative ledger records override derived checkpoints.

## Evidence consistency rules

Recovery checks referenced evidence presence, readability, JSON integrity, checksum, and experiment identity. Orphaned evidence reported. Corrupted/missing/mismatched evidence blocks execution. No silent repair/truncation/overwrite/discard.

## Reconciliation lifecycle

- Decision binds experiment, reservation, observation, expected current state, target state, accounting policy identity, mandatory ledger checksum, evidence checksums, reason, supporting evidence refs, operator id, UTC timestamp, and decision checksum. Checksums provide integrity, not cryptographic authentication.
- Apply requires explicit operator confirmation and revalidates under ledger lock: policy match, experiment/reservation identity, expected state, mandatory ledger checksum, supporting-evidence checksums, evidence payload identity checks (best-effort), duplicate tx, legal transition.
- Terminal observations cannot be reopened. Stale decisions rejected. No automatic redispatch or uncertain budget release. Missing/insufficient evidence keeps attempts unresolved/blocked.

## Budget preservation

Reserved/committed/uncertain amounts remain conservatively accounted. Unknown cost never becomes zero automatically. Reconciliation does not restore request allowances or authorize invocation.

## Restart behavior

Recovery inspector is read-only and can be run after restart. Blocked/unresolved/inconsistent states prevent runner dispatch.

## Mock runner integration

`AuthorizedResearchRunner` runs recovery inspection before scheduling; blocked recovery raises `AuthorizedRunnerError` with zero additional adapter invocations.

## Threat model and limitations

Python dependency injection/name checks are not security sandboxes. Recovery is operational, not cryptographic. No real provider reconciliation calls.

## Unresolved real-execution blockers (retained)

- Trusted integrity anchor and suffix-truncation detection.
- Storage pathname TOCTOU mitigation.
- Advisory lock pathname replacement mitigation.
- Real-provider resource monitoring.
- Defensible provider cost bounds.
- Real dispatch-time authorization enforcement.

These are not resolved by Stage 4B.2C.1.

## 4B.2C.2 update

Stage 4B.2C.2 adds an explicit integrity anchor/policy, anchored accounting append verification, recovery anchor checks, and affirmative mock authorization enforcement. See `docs/development/stage-4b2c2-durable-integrity.md`. Remaining gaps are documented there honestly; 4B.2C.1 carry-forward and real-execution blockers remain unless explicitly closed.
