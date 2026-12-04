# Stage 4B.2C.2 — Durable Storage, Ledger Integrity, and Trusted Integrity Anchoring

## Status

Offline/mock-only development. No real provider dispatch, authentication, credentials, API spending, or model downloads. REAL execution remains rejected unconditionally in both research runners. Groq remains fail-closed. No automatic redispatch. No automatic uncertain-budget release. No Stage 4B.2C.3 implementation.

## Implementation baseline

- Branch: `feature/controlled-empirical-execution`
- Starting HEAD: `6074fb72a45018d5f9a93d7e5a8699ab493a566c`
- Protected release: `v1.0.0` = `e56d3834affdaf0ab2cb2f15fbe653fe870ca8ca` (unchanged)

## Actual integrity architecture

- `src/cortexroute/research/harness/integrity.py`: `LedgerIntegrityAnchor` (HashedRecord), `LedgerIntegrityPolicy`, `IntegrityAnchorStore`, `compute_ledger_head`, typed `AnchorVerificationResult`/codes, trust modes.
- `AccountingLedger` supports `anchor_path` and `integrity_mode` (`legacy_unanchored` default for backward compat; anchored mode via integrity policy).
- Every authoritative accounting mutation through `append_checked` / `_append_validated_under_lock`: verify anchor before append, append JSONL durably, compute head, advance anchor, verify anchor agreement. If anchor advancement fails/uncertain, raises `AccountingError` and blocks further operations.
- Reconciliation apply uses ledger anchored append under lock; it does not bypass anchor enforcement.
- Recovery inspector reports anchor presence/validity/mismatch as blocking findings.

## Trust model

| Mode | Meaning | Guarantees | Not guaranteed |
|---|---|---|---|
| `local_external_limited` | Anchor stored at operator-configured path outside ledger/repo as configured; same-user processes may still have authority depending on local permissions. | Detects accidental/local corruption, checksum mismatch, ledger-ahead/anchor-ahead, suffix truncation/complete deletion when anchor survives and is not modified together. | No cryptographic authenticity. No protection against malicious same-user process, admin/root, or compromised filesystem. Not independently trusted by path alone. |
| `independently_protected_attested` | Only when an actual independent trust boundary is attested/reviewed by project owner. | Conditional on that boundary. | Not established by this implementation; do not claim it exists. |
| `legacy_unanchored` | Existing offline inspection/dev fixtures without integrity policy. | Existing seq/checksum/transition checks only. | No suffix truncation/complete deletion detection. Not real-execution eligible. |

Checksums are integrity signals, not cryptographic authenticity. No blockchain, no cloud service, no signing keys, no sudo.

## Initialization and migration

- Anchor initialization is explicit: `AccountingLedger.initialize_integrity(..., operator_confirmation="I_CONFIRM_INTEGRITY_INITIALIZATION")`.
- Never auto-initialize missing anchor during ordinary runner startup, recovery inspection, or reconciliation.
- Missing anchor on an already-anchored experiment is not regenerated; initialization attempt fails closed.
- Migration from legacy unanchored to anchored creates a new integrity baseline; it does **not** retrospectively prove historical completeness.
- Original ledger records are preserved; no historical evidence migration.

## Integrity-mode downgrade prevention

- `*.integrity.json` binds integrity mode and anchor path ref. If present, `AccountingLedger` loads it and requires anchor verification.
- Anchor path cannot be silently redirected to a different path than policy.
- Missing anchor file in anchored mode fails closed. Omitted anchor arg does not downgrade anchored experiment.

## Detection guarantees and limitations

Detected (when anchor survives and is verified): missing required anchor, corrupted anchor, anchor checksum mismatch, anchor experiment/policy/ledger identity mismatch, suffix truncation (ledger behind anchor), complete ledger deletion (ledger missing while anchor exists), ledger ahead of anchor, anchor ahead of ledger / rollback to older ledger with surviving newer anchor, attempted downgrade/reinit.

Not reliably detectable: deletion/rollback of all relevant files and anchors together under same authority; malicious same-user/admin rewriting ledger+anchor; filesystem lying about durability; compromised OS/filesystem.

All inconsistent/unverifiable states: fail closed, no mutation, no auto-repair, no auto-redispatch, no uncertain budget release.

## Durable ledger/anchor publication sequence (4B.2C.2A update)

For each authoritative accounting mutation under ledger lock:
1. Acquire lock and revalidate lock identity.
2. Validate policy/binding and anchor state.
3. Validate intended record/transition.
4. Verify anchor against current ledger head.
5. Append ledger record with fsync (`append_jsonl_safe`).
6. Compute new ledger head and advance anchor (atomic write+fsync+dir fsync).
7. Verify ledger and anchor agreement.
8. Only then permit next eligible operation.

If append succeeds and anchor advancement fails/uncertain: raise blocking `AccountingError`; ledger-ahead-of-anchor state is preserved for recovery. Runner catch paths do not append additional uncertainty records through inconsistent anchored ledger; they return blocking `anchor_integrity_error`. No atomicity claimed across independent files.

## Storage and locking (4B.2C.2A update)

- `storage.py` critical directory traversal hardening: `_open_verified_dir_fd` walks absolute directory paths component-by-component from `/` using `O_RDONLY|O_DIRECTORY|O_NOFOLLOW` and `dir_fd`-relative opens; final target owner/permission checks are enforced (ancestor components are validated as directories/non-symlinks). `read_verified_bytes` reads critical files via verified parent dir fd + `O_NOFOLLOW`, verifies fd path/regular-file/hard-link/owner/unsafe world-writable perms, and reads through the fd. Critical harness reads (ledger, integrity policy, anchor, recovery evidence, reconciliation decisions/evidence checks) use verified reads. Atomic writes/appends remain dir-fd-relative with `O_NOFOLLOW` opens, dir-fd `replace/link/unlink`, published-file verification, and dir fsync. This improves WP3 but does not claim complete TOCTOU elimination for all filesystem races.
- `locks.py` hardened with dir-fd-verified parent open for lock file creation/open, nlink rejection, fail-closed on unexpected pathname/inode replacement during acquisition, in-process reacquisition guard, owner-metadata on busy/reacquisition errors, and lock identity revalidation helper (`revalidate_lock_identity`). Accounting/reconciliation revalidate lock identity before critical mutations. No automatic lock-file deletion.
- Lock order preserved: local inference lock -> experiment lock -> ledger/accounting lock.

## Reconciliation behavior

- Reconciliation decisions require mandatory bindings/checksums and explicit confirmation.
- Evidence for terminal transitions requires supporting refs, checksums, and required identity fields (`experiment_id`, `reservation_id`, observation identifier).
- Apply validates policy, identity, expected state, ledger checksum, evidence checksums/identity, duplicate/stale/unsupported transitions under lock.
- Reconciliation append uses anchored accounting append path.

## Offline CLI usage

- `scripts/research_recovery.py inspect --ledger ... --policy ... [--evidence-root ...] [--experiment-id ...] [--anchor ...]`
- `scripts/research_recovery.py validate-decision --decision ...`
- `scripts/research_recovery.py apply --ledger ... --policy ... --decision ... [--evidence-root ...] [--anchor ...] --confirm`
- Read-only operations remain read-only. Apply requires explicit `--confirm`. No real-dispatch commands.

## 4B.2C.2A completion (offline/mock-only)

Completed in this stage on `feature/controlled-empirical-execution`:
- **D1 Storage traversal hardening:** `storage.py` uses component-by-component dir-fd traversal for verified directory opens and `read_verified_bytes` for critical anchored/harness reads; critical accounting/integrity/recovery/reconciliation reads use verified fd-based reads.
- **D2 Lock handling:** `locks.py` uses dir-fd-verified parent open, in-process reacquisition guard, busy owner metadata, inode/nlink/symlink/owner checks, and `revalidate_lock_identity`; accounting/reconciliation critical mutation paths revalidate lock identity under lock.
- **D3 Integrity downgrade gaps:** `AccountingLedger` supports strict integrity loading and rejects missing integrity policy/anchor mismatches in strict/anchored contexts; `run_offline_preflight` accepts `anchor_path`/`strict_integrity` and rejects missing required integrity/anchor/policy metadata in strict mode; authorized runner passes anchor/strict integrity.
- **D4 Anchored mutation durability:** 10 deterministic fault-injection cases added in `tests/unit/research/test_q4b2c2a_durability.py` covering anchor missing/corrupt/checksum mismatch, failed anchor advance blocking, anchor write fsync failure, ledger append fsync failure, missing policy binding, missing integrity policy with anchor present, lock identity change blocking mutation, and no-silent-success on anchor advancement failure.
- **D5 Anchored runner/reconciliation integration:** anchored runner integration test verifies exact mock invocation count and persisted ledger/anchor state, including restart/idempotent no-extra-invocation behavior.

## Remaining real-execution blockers

- Trusted external integrity anchor with actual independent trust boundary not established/reviewed.
- Storage pathname TOCTOU and complete component-by-component hardening still not proven across every filesystem edge case.
- Advisory lock same-user/admin residual risks remain; kernel flock is process-lifetime only.
- Real-provider resource monitoring.
- Defensible provider cost bounds (Groq unresolved).
- Real dispatch-time authorization enforcement.
- Complete WP6 carry-forward: conflicting reconciliation decisions across independent processes, lock termination/restart/interruption fsync-failure matrix, CLI exit-code/safe-output exhaustive matrix, transition-specific evidence justification completeness.
- No cryptographic authenticity / no protection against malicious local admin.

## Limitations

This stage improves offline/mock-only integrity and fail-closed behavior. It does not claim independently trusted storage, cryptographic authenticity, complete tamper resistance, or exactly-once execution.


## 4B.2C.2B completion

Stage 4B.2C.2B completes WP6.A-E and WP7 on `feature/controlled-empirical-execution`.

- **WP6.A**: Marker-based mock eligibility replaced by exact internal `DeterministicMockExecutor` and declarative `MockExecutionResult` outcomes. Arbitrary adapter/executor injection rejected. Cooperative-process network guard documented (not a sandbox).
- **WP6.B**: Configured warm-up count separated from max authorized warm-up allowance. Separate immutable synthetic response artifact, normalized observation, and accounting finalization records linked by validated identities/refs. Mock/simulated evidence excluded from empirical training labels.
- **WP6.C**: Transition-specific reconciliation evidence validation, contradiction/stale/duplicate/terminal-reopen rejection, durable decision provenance, no auto redispatch/uncertain budget release, single authoritative anchored ledger.
- **WP6.D**: Essential concurrency/interruption/anchored-runner/reconciliation/integrity-downgrade validation with deterministic tests and exact invocation/persisted-state assertions.
- **WP6.E**: Read-only CLI inspection hardened; unsafe permissions rejected without silent change; explicit confirmation required for reconciliation mutation.
- **WP7**: Consolidated assurance matrix: `docs/development/stage-4b2c2-assurance-matrix.md`.

Residual limitations remain: no independent operational trust, no complete TOCTOU elimination, no cryptographic authenticity, no exactly-once, no atomicity across independent files, no production-grade tamper resistance. Cooperative-process threat model only.
