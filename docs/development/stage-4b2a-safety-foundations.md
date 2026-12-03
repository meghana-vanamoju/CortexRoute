# Stage 4B.2A — Controlled Research Execution Safety Foundations

## Status

Offline safety-foundation milestone implemented. **Controlled empirical execution runner is not complete.** No provider dispatch, no real inference, no credentials, no API spending.

## Scope

- WP3a: Hardened external evidence storage and process locking.
- WP3b: Research authorization contract and immutable experiment input binding.
- WP4b: Offline preflight and persistent authoritative accounting foundations.
- Groq unresolved cost-bound restriction documented and enforced fail-closed.

Deferred: Stage 4B.2B (authorized runner, reconciliation/resume orchestration, dispatch state machine execution), Stage 4B.2C (runtime provider readiness, controlled live execution after explicit authorization and unresolved blockers addressed).

## Storage hardening

Module: `src/cortexroute/research/storage.py`

- Absolute external evidence-root validation; repo containment rejected.
- POSIX hardening required (`O_NOFOLLOW`, `O_DIRECTORY`, fsync); fails closed when unsupported.
- Safe artifact IDs, path traversal rejection, symlink component rejection.
- Restrictive permissions: dirs 0700, files 0600; ownership checks on POSIX.
- Atomic writes: exclusive temp file, fsync file, `os.replace`, fsync parent directory; symlink/unsafe type checks.
- Immutable artifact creation refuses overwrite (`atomic_write_*_immutable`).
- Append-only JSONL helper with fsync and lock expectation.
- Platform assumptions are Linux/POSIX; no claim of protection against malicious local admin/root.

## Locking architecture

Module: `src/cortexroute/research/harness/locks.py`

- Kernel-managed advisory `flock` locks. Lock file existence/metadata is not proof of active lock.
- Bounded acquisition timeout; safe release on exception/cancellation.
- Sanitized owner metadata written after acquisition (informational).
- Shared local-inference lock path compatible with Stage 3B verification: `/tmp/opencode/cortexroute-verification.lock`.
- Recommended lock order: local inference lock -> experiment lock -> ledger/budget mutation lock (consistent global order to avoid deadlocks).

Limitations: advisory locks only; local admin/process can bypass; stale metadata may exist.

## Authorization contract

Module: `src/cortexroute/research/harness/authorization.py`

`ResearchExecutionAuthorization` (immutable, versioned, checksummed) binds approval identity/timestamps/expiry, manifest checksum, binding checksum, dataset checksums, approved provider/model pairs, approved evidence root, request/input/output/cost limits, warm-up allowance, operator confirmation, and execution scope.

Validation rejects missing/malformed/expired/not-yet-valid auth, checksum mismatches, invalid pairs, evidence root mismatch, limits exceeding manifest, invalid/contradictory budgets, unapproved warm-ups, missing confirmation. Revalidate immediately before every future dispatch.

Limitations: operational authorization only, not cryptographic identity verification or protection against malicious local admin. Credentials/env/CLI/manifest flags alone do not authorize execution. No real authorization records granting execution are included.

## Manifest binding

Module: `src/cortexroute/research/harness/manifest_binding.py`

`ExperimentInputBinding` (immutable, checksummed) binds manifest, query/annotation file and canonical checksums, validation report checksum/status, duplicate review decisions, dataset provenance, provider/model pairs, model config, pricing snapshot checksum, resource policy, evaluation protocol/rubric version, repetitions/warm-ups, deterministic order ref, request/budget limits, git revision, schema/config versions.

`load_and_validate_bound_inputs` validates actual loaded content against checksums; does not trust caller-supplied checksums or report status alone. Returns validated in-memory snapshot for future runner consumption. Synthetic fixtures remain distinguishable from human-authored research data.

## Persistent accounting architecture

Module: `src/cortexroute/research/harness/accounting.py`

Authoritative append-only JSONL ledger (`AccountingRecord`, checksummed, monotonic `seq`, unique `transaction_id`). Locked read-modify-append with durable fsync.

Records capture reservation transitions, request counts, monetary reservation deltas, committed estimated API cost, actual billed cost (only with evidence ref), local compute cost (separate, not API billing), warm-up/evaluation flags, per-model/request accounting.

Budget summary is derived from authoritative records; restart reconstruction via `load()`/`summary()`. Corruption/duplicate/gap/illegal transition detection fails closed.

Monetary rules: Decimal only, conservative quantization, reject invalid/non-finite/negative/out-of-range, unknown cost is not zero. Uncertain reservations are not auto-released. App-side estimates do not guarantee provider actual bills.

## Reservation transition rules

Legal transitions (foundations): `RESERVED -> DISPATCHED|FAILED|UNCERTAIN`; `DISPATCHED -> COMPLETED|FAILED|UNCERTAIN`; `UNCERTAIN -> RECONCILED|COMPLETED|FAILED`; terminal states have no outgoing transitions.

Semantics: dispatch intent must be persisted before any future provider call. Durable dispatch-intent record is not proof provider received request. Uncertain attempts require reconciliation; no auto-repeat dispatch.

## Offline preflight

Module: `src/cortexroute/research/harness/preflight.py`

Validates manifest/binding/authorization integrity and scope, dataset/duplicate-review/validation report, provider/model allowlist, sensitivity metadata, pricing snapshot validity/freshness/usability, cost-bound availability, evidence storage eligibility, request/budget/warm-up limits, and static policy/lock prerequisites.

No provider auth, no HTTP, no inference. Does not report provider currently available from historical evidence. External pricing snapshot paths are accepted only when their SHA-256 matches the bound `pricing_snapshot_sha256`. Initial allowlist: `ollama/llama3.2:latest`, `groq/openai/gpt-oss-20b`; Qwen3/Gemini/OpenRouter deferred.

## Groq cost-bound restriction

`assess_cost_bound` returns typed `CostBoundAssessment`. Groq `groq/openai/gpt-oss-20b` is `UNKNOWN_OR_UNRESOLVED` and `dispatch_allowed=False`. Character-to-token heuristics and low reasoning effort are not guaranteed upper bounds. No provider billing/message-framing guarantees are invented. Operator confirmation cannot override. Real Groq research execution remains fail-closed until a defensible bound/policy is approved.

Ollama local API billing is `NOT_APPLICABLE_LOCAL_API_BILLING`; local compute is tracked separately.

## Exact offline CLI commands

```bash
# Manifest validation
uv run python scripts/research_preflight.py manifest-validate --manifest <manifest.json>

# Authorization inspection (no secrets)
uv run python scripts/research_preflight.py auth-inspect --authorization <authorization.json>

# Storage eligibility validation
uv run python scripts/research_preflight.py storage-validate --evidence-root /absolute/path --repo-root .

# Offline preflight (no network/inference)
uv run python scripts/research_preflight.py preflight \
  --manifest <manifest.json> --binding <binding.json> --authorization <authorization.json> \
  --dataset-base-dir <base-dir> --evidence-root /absolute/path --repo-root . \
  --pricing-snapshot <optional-snapshot.json>

# Accounting ledger inspection
uv run python scripts/research_preflight.py ledger-inspect --ledger <ledger.jsonl>

# Budget summary
uv run python scripts/research_preflight.py budget-summary --ledger <ledger.jsonl>
```

No run/resume/provider-dispatch commands are exposed.

## Stage 4B.2A acceptance criteria

- Storage hardening and locking primitives implemented and tested.
- Authorization and manifest binding contracts implemented and fail closed on invalid scope.
- Authoritative accounting ledger implemented with durable append, checksum/sequence validation, legal transitions, Decimal accounting, restart reconstruction.
- Offline preflight enforces fail-closed cost-bound and configuration checks.
- Groq cost bound remains unresolved and Groq real execution fail-closed.
- `ResearchRunner` still rejects `EvidenceMode.REAL`; general app simulation-only.
- No real provider dispatch, no credentials, no API spend, no historical evidence/v1.0.0 modification.

## Deferred

- **Stage 4B.2B:** AuthorizedResearchRunner execution wiring (mock/injected first), reservation/dispatch/observation runtime state machine, reconciliation workflow, resume/status/export runtime commands, artifact capture.
- **Stage 4B.2C:** Runtime provider readiness checks, explicit authorized controlled execution, Groq bound resolution/policy approval, empirical pilot execution after owner authorization.

## Q1 storage and locking quality gate (focused)

Focused Q1 validation added deterministic fault-injection and independent-process locking tests for `research/storage.py` and `research/harness/locks.py`.

### Storage assurance limits

- Atomic no-overwrite publication uses `os.link(tmp, path)` and fails closed on `EEXIST`.
- Temp writes use `O_CREAT|O_EXCL|O_NOFOLLOW`, file fsync, then publish and directory fsync. Directory-fsync failure after publication is reported as `EvidenceStorageError` with "durability uncertain"; the artifact may already be published.
- Append-only JSONL writes fsync the file and directory. File write/fsync or directory fsync failures are reported as durability-uncertain `EvidenceStorageError`; callers must treat append outcome cautiously.
- Hard-linked existing regular-file targets are rejected for safe overwrite/append paths.
- Symlink, unsafe file type, owner, and permission checks are applied, but path-based operations still have TOCTOU windows; code fails closed where checks detect unsafe state.
- Not a guarantee against malicious local admin/root/same-user attacker, filesystem replacement attacks outside the supported cooperative threat model, or all crash/power-loss durability scenarios.

### Locking assurance limits

- `advisory_lock` uses kernel `flock` as source of truth; metadata is informational only.
- Acquisition verifies regular-file type, owner, safe permissions (0600), and pathname inode match after lock acquisition. Pathname/inode mismatch fails closed.
- A lock pathname can be replaced before open with a different inode; because `flock` is inode-based, cooperating processes may accidentally acquire separate locks if replacement occurs and both processes lock different inodes. This is an inherent advisory-lock/pathname limitation. Do not replace active lock files.
- Advisory locks provide no protection against malicious local admin/root or non-cooperating same-user processes.
- Stage 3B `FileProcessLock` and research `advisory_lock` are compatible when targeting the same lock path, but `FileProcessLock` has weaker pre/post validation; shared-lock use should prefer the hardened research lock for new research paths.

## Q2 authorization, binding, accounting quality gate (focused)

### Authorization integrity guarantees
- `ResearchExecutionAuthorization` is immutable, versioned, checksummed, and validated against manifest/binding/dataset checksums, evidence root, provider/model scope, and request/cost/warm-up limits.
- Expiry boundary is fail-closed (`now >= expires_at_utc` rejected). Future-dated auth is rejected. Missing/invalid confirmation is rejected.
- Revalidation must occur immediately before any future dispatch. CLI flags/env vars/manifest mutation cannot extend an approved authorization.

### Deep-immutability guarantees and limitations
- Frozen Pydantic models prevent field reassignment; nested dict/list containers are deep-frozen (FrozenDict/tuples) in authorization/binding snapshots to prevent in-place mutation.
- `ValidatedInputSnapshot` deep-freezes duplicate-review dicts. Python object.__setattr__ on frozen dataclasses remains a language-level escape hatch; code must not use it outside controlled constructors.

### Accounting invariants
- Authoritative append-only JSONL ledger; records checksummed, monotonic seq, unique transaction id. Reservation appends require `AccountingLimits` and are checked atomically under the ledger lock.
- Unknown monetary cost is not zero. Decimal-only accounting; non-finite/negative/invalid monetary values rejected. Actual billed cost requires evidence ref.
- Uncertain reservations remain reserved until explicit evidence-backed reconciliation; no auto-release.

### Concurrent reservation behavior
- `append_checked` performs load/validate/limit-check/append inside one advisory lock. Concurrent spawn-process reservations competing for final budget/request/model/warm-up allowance allow at most the permitted reservations to succeed.
- Public reservation appends without limits fail closed.

### Ledger corruption detection and durability uncertainty
- Load fails closed on invalid JSON, checksum mismatch, sequence gap/duplicate/non-monotonic, duplicate tx, and illegal transitions.
- Sequence/checksum validation does not prove absence of valid suffix truncation without a trusted external anchor.
- Append write/fsync/dir-fsync failures are reported as durability uncertain; callers must not blindly retry uncertain reservations.

### Reconciliation and reservation-release contract
- `RESERVED -> DISPATCHED|FAILED|UNCERTAIN`; `DISPATCHED -> COMPLETED|FAILED|UNCERTAIN`; `UNCERTAIN -> RECONCILED|COMPLETED|FAILED`; terminal states have no outgoing transitions.
- Durable dispatch intent is not proof of provider receipt. Uncertain reservations require explicit reconciliation evidence before releasing financial reservation.

### Remaining real-execution blockers
- Groq cost bound remains `UNKNOWN_OR_UNRESOLVED`; Groq real execution fail-closed.
- No authorized Stage 4B.2B runner/dispatch/reconciliation runtime implemented.
- Authorization remains operational, not cryptographic. Advisory locks and storage are not protection against malicious local admin/same-user attacker.
- Coverage targets for auth/binding/accounting not fully met in this pass; see Q2 report for uncovered branches.

## Q2B critical accounting and integrity closure (focused)

- **WP1 fault injection/recovery:** deterministic tests cover append-before-failure, partial JSONL append, ENOSPC, file fsync failure, directory fsync failure, ack-after-append failure, process termination after append, restart reconstruction, and corrupted derived checkpoint with intact authoritative ledger. Durability-uncertain outcomes fail closed; blind retry of uncertain transactions is rejected when duplicate tx is detected.
- **WP2 independent-process concurrency:** spawn/barrier tests exercise final aggregate budget, total request allowance, per-model allowance, warm-up allowance, same observation key, duplicate transaction id, concurrent reservation modification, and restart reconstruction. Tested scenarios showed no overspend/duplication.
- **WP3 authorization-bound limits:** `AccountingLimits.from_authorization` derives limits from authorization; `AccountingLedger.bind` binds experiment identity/limits and rejects mismatched limits or cross-experiment records. Ledgers auto-bind to first observed experiment id to prevent mixing. Real-execution blocker: binding must be performed with validated immutable authorization/binding in the execution path; unbound legacy callers remain possible.
- **WP4 monetary/reservation invariants:** Decimal 6dp quantization, negative/non-finite rejection, unknown cost != 0, actual billed cost requires evidence, per-request/aggregate exhaustion, uncertain reservations not auto-released, terminal-state transitions rejected at model/ledger level. No exactly-once claim.
- **WP5 manifest/report integrity:** bound validation reports are checked for pass status, report checksum, and query/annotation input checksums when present. Tamper tests cover report input mismatch, modified query/annotation files, manifest checksum mismatch, binding experiment-id mismatch, report fail status, report sha mismatch, annotation report checksum mismatch, and binding deep immutability. Full 16-scenario tamper matrix and all report-input binding cases remain incomplete; real-execution blocker.
- **WP6 ledger integrity/initialization:** corrupted JSON, seq gaps, duplicate seq, duplicate tx, and reservation_id reuse across observations fail closed. Empty-new vs missing-initialized ledger distinction is not enforced; no trusted external integrity anchor for suffix truncation detection. Real-execution blocker.

Q1/Q2 residual disclosures remain in force: advisory lock pathname pre-open replacement split-brain possible; storage TOCTOU/fd-relative gaps; Groq cost bound unresolved/fail-closed; no execution runner/reconciliation runtime; no real provider execution enabled.

## Q3 offline preflight integration and final safety closure (focused)

### Strict empirical validation-report requirements
- Authorized empirical preflight (`strict_report_binding=True`) requires a bound validation report with canonical, unambiguous `query_dataset_sha256` and `annotation_dataset_sha256` checksums matching bound inputs.
- Conflicting/malformed/missing required input checksums fail closed. Report dataset_version must match manifest dataset version. Reports declaring pass with error issues or failed checks are rejected.
- Legacy reports may remain readable in non-strict contexts but do not qualify for strict empirical preflight without required binding.

### Durable accounting-policy binding
- `AccountingPolicyBinding` persists authorized experiment/manifest/binding/authorization identity, provider/model pairs, request/warmup allowances, and cost ceilings next to the ledger (`*.policy.json`).
- `bind_authorized`/`initialize_authorized` fail closed on mismatches. Restart cannot silently replace policy with more permissive limits.
- Binding checksums provide integrity, not cryptographic operator authenticity. No real execution enabled.

### Ledger initialization semantics
- If policy binding exists, missing ledger file is fail closed (`Missing initialized ledger`). Empty initialized ledger is valid. Corrupted/invalid metadata fails closed.
- Legacy ledgers without initialization metadata remain readable (no automatic migration/rewrite). Initialization metadata alone does not detect every valid suffix truncation/deletion of all related files; trusted integrity anchor and full reconciliation remain Stage 4B.2C.

### Offline preflight contract
- `run_offline_preflight(..., strict_empirical=False, ledger_path=None, expected_accounting_policy=None)` performs offline structural/policy checks only: no provider auth, no HTTP, no inference, no dispatch.
- Q3 may establish offline structural/policy readiness but does not authorize actual provider dispatch.

### Consolidated safety assurance matrix

| Safety requirement | Mechanism | Evidence (Q3/previous) | Status | Remaining limitation | Future milestone | Blocks offline dev | Blocks real execution |
|---|---|---|---|---|---|---:|---:|
| Storage durability uncertainty | fsync + fail-closed uncertainty errors | Q1/Q2B tests | partial | fsync not full durability guarantee | 4B.2C | No | Yes |
| Storage pathname TOCTOU | safe path checks, O_NOFOLLOW, fd checks | Q1 tests | partial | fd-relative gaps remain | 4B.2C | No | Yes |
| Advisory lock pathname replacement | inode/dev/owner/perm checks | Q1 tests | partial | pre-open replacement split-brain possible | 4B.2C | No | Yes |
| Lock ownership/permissions | owner/perm checks | Q1 tests | partial | cooperative same-user only | 4B.2C | No | Yes |
| Authorization immutability | deep-freeze/HashedRecord | Q2 tests | partial | operational, not cryptographic | 4B.2C | No | Yes |
| Authorization expiry/scope | validate_authorization_for_manifest | Q2/Q3 preflight tests | partial | runtime dispatch-time revalidation needed | 4B.2C | No | Yes |
| Manifest/dataset binding | sha256/canonical checks | Q1/Q2/Q3 tests | partial | not all tamper cases covered | 4B.2C | No | Yes |
| Validation-report input binding | strict canonical query/annotation checksums | Q3 WP1 tests | partial | missing checksums accepted in non-strict mode; report authenticity not proven | 4B.2C | No | Yes |
| Accounting-policy persistence | durable policy binding file | Q3 WP2 tests | partial | not cryptographic; execution path must require binding | 4B.2B/4B.2C | No | Yes |
| Ledger initialization | initialize/bind fail-closed on missing ledger | Q3 WP3 tests | partial | no trusted integrity anchor; suffix truncation possible | 4B.2C | No | Yes |
| Concurrent budget enforcement | advisory lock + sequence/tx checks | Q2B/WP2 tests | partial | cooperative lock limits | 4B.2C | No | Yes |
| Duplicate reservation protection | tx/observation/reservation checks | Q2/Q2B tests | partial | no exactly-once claim | 4B.2C | No | Yes |
| Uncertain reservation accounting | UNCERTAIN state, no auto-release | Q2B tests | partial | reconciliation runtime missing | 4B.2C | No | Yes |
| Ledger corruption handling | fail-closed load/parse | Q2B/WP3 tests | partial | no trusted anchor/suffix truncation detection | 4B.2C | No | Yes |
| Trusted integrity anchor | not implemented | documented | missing | required for full tamper detection | 4B.2C | No | Yes |
| Provider cost-bound policy | Groq UNKNOWN_OR_UNRESOLVED fail-closed | Q2/Q3 preflight tests | partial | Groq bound unresolved | 4B.2C | No | Yes |
| Offline preflight integration | run_offline_preflight + CLI | Q3 WP4/WP6 tests | partial | not exhaustive; no dispatch auth | 4B.2B | No | Yes |
| Network isolation | no network in preflight, socket-block tests | Q3/WP5 tests | partial | runtime dispatch controls future | 4B.2B | No | Yes |
| Future dispatch-time revalidation | not implemented | N/A | missing | required before any real dispatch | 4B.2B/4B.2C | No | Yes |
| Future reconciliation requirements | not implemented | N/A | missing | required for uncertain/cost outcomes | 4B.2C | No | Yes |

### Remaining real-execution blockers
- Groq cost bound unresolved/fail-closed; no real execution dispatch path.
- No trusted external integrity anchor; suffix truncation not detectable.
- Validation report authenticity not cryptographically proven; missing checksums accepted outside strict empirical mode.
- Accounting-policy binding and ledger initialization must be enforced by real execution runtime; no runtime exists.
- Durability uncertainty, lock/storage TOCTOU/replacement limitations remain.
- Reconciliation/runtime dispatch-time revalidation not implemented.

No production readiness, exactly-once execution, guaranteed provider billing limits, or complete security is claimed.

## Stage 4B.2B update (mock-only runner)

- Implemented (mock-only): `AuthorizedResearchRunner` with strict preflight, deterministic scheduling, reservation/dispatch-intent accounting records, deterministic mock adapter boundary, mock evidence persistence, conservative uncertain/fail-closed behavior, and no-network/REAL-rejection tests.
- Still deferred: real execution, real provider auth/dispatch, reconciliation runtime, trusted integrity anchor, full suffix truncation detection, dispatch-time resource monitoring, exhaustive preflight/CLI rejection matrices, and cryptographic authorization/authenticity.
