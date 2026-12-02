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
