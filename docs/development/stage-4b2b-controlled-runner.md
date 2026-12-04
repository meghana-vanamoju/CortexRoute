# Stage 4B.2B — Controlled Empirical Execution Runner (Mock-Only)

## Status

Stage 4B.2A is conditionally accepted for offline/mock-only development. This milestone implements an internal mock-only `AuthorizedResearchRunner`. **No real provider dispatch, authentication, inference, API spending, credentials, or model downloads are enabled.**

## Runner architecture

- `src/cortexroute/research/harness/authorized_runner.py`
  - `AuthorizedResearchRunner`: validates context, builds deterministic schedule, reserves accounting, records durable dispatch intent, invokes deterministic mock adapter, persists mock evidence, finalizes accounting.
  - `MockAdapter` protocol + `MockExecutionRequest`/`MockExecutionResult`: dependency-injected deterministic mock boundary.
  - `RunnerSummary`/`RunnerStopReason`: conservative execution outcome.

Reused components: `run_offline_preflight` (strict), `load_and_validate_bound_inputs`, authorization validation, `AccountingLedger`/`AccountingPolicyBinding`, storage primitives, resume observation key.

## Mock-only execution boundary

- Rejects `EvidenceMode.REAL` unconditionally.
- Rejects unsupported execution modes and live/real provider adapters by name/class/provider_name heuristics.
- Rejects authorizations with `allow_real_execution=True` for mock runner.
- Never uses provider factory, never accesses credentials, never makes provider network calls.
- Mock observations are `SIMULATED` or `MOCK_VERIFIED` development evidence only; never empirical training evidence.

## Strict preflight and authorization

- Runs `run_offline_preflight(..., strict_empirical=True, ledger_path=..., expected_accounting_policy=...)` before scheduling.
- Revalidates bound inputs/authorization/ledger binding before reservation/dispatch.
- Distinguishes valid offline inputs, valid mock execution context, provider cost-bound eligibility, and actual dispatch authorization. Groq real cost eligibility remains `UNKNOWN_OR_UNRESOLVED`, `dispatch_allowed=False`.

## Deterministic scheduling

- Deterministic order from validated manifest/binding: optional warm-up attempts (from `warmup_allowance`), then repetitions × models × queries.
- Stable observation keys/config hashes include manifest/binding checksums and warmup flag.
- Completed observations are skipped on rerun; uncertain/inflight observations fail closed.

## Reservation and dispatch-intent lifecycle

For each attempt: preflight/context revalidation → reserve (`RESERVED`) → durable dispatch intent (`DISPATCHED`, note `stage:dispatch_intent_recorded`) → mock adapter invocation → evidence persistence → accounting finalization (`COMPLETED`/`FAILED`). Adapter exceptions after intent are marked `UNCERTAIN` conservatively. No exactly-once claim.

```mermaid
sequenceDiagram
  participant R as AuthorizedResearchRunner
  participant P as Strict Preflight
  participant L as AccountingLedger
  participant A as MockAdapter
  participant E as Evidence Storage
  R->>P: validate strict context
  R->>L: bind_authorized policy
  loop each scheduled attempt
    R->>P: revalidate before dispatch
    R->>L: append RESERVED
    R->>L: append DISPATCHED (dispatch intent)
    R->>A: execute mock request
    A-->>R: mock result / exception
    R->>E: persist observation artifact
    R->>L: append COMPLETED/FAILED or UNCERTAIN
  end
```

## Lifecycle state diagram

```mermaid
stateDiagram-v2
  [*] --> Reserved
  Reserved --> DispatchIntentRecorded
  DispatchIntentRecorded --> MockInvoked
  MockInvoked --> EvidencePersisted
  EvidencePersisted --> AccountingFinalized
  DispatchIntentRecorded --> Uncertain: adapter/intent failure
  MockInvoked --> Uncertain: adapter exception/cancel
  EvidencePersisted --> Uncertain: accounting finalize failure
  AccountingFinalized --> [*]
  Uncertain --> [*]: stop, operator reconciliation required
```

## Failure handling and restart

- Fail closed on preflight failure, context invalidation, uncertain/inflight observations, reservation/intent/evidence/accounting failures.
- No automatic retry, no fallback, no uncertain auto-release, no automatic redispatch.
- Cancellation before invocation stops; cancellation during mock invocation marks uncertain and stops.

## Remaining blockers (real execution)

- Groq cost bound unresolved/fail-closed.
- No trusted integrity anchor; suffix truncation/deletion detection incomplete.
- Storage TOCTOU and lock pathname replacement limitations remain.
- Operational reconciliation runtime not implemented (Stage 4B.2C).
- Dispatch-time real-provider revalidation/resource monitoring not implemented.
- Strict report metadata/provenance validation not exhaustive.
- Preflight/CLI rejection matrices incomplete.

Mock-only development does not resolve these blockers.

## Implementation completion (current)

- Added explicit `mock_execution_only` authorization field (default true) and runner enforcement; real-execution authorizations rejected.
- Strengthened adapter restrictions: rejects real provider names/modules, requires mock/sim/fake/deterministic/stub class/name/module.
- Added dispatch-time revalidation tests (expired auth, modified bound inputs) and conservative stop behavior.
- Added synthetic outcome coverage (timeout, rate limit, provider error, invalid response, empty response, cancellation, missing usage, unknown synthetic cost).
- Added failure-injection/restart tests for reservation/intent/evidence/accounting failures, cancellation during invocation, missing/corrupted ledger, policy mismatch, exhaustion, and rerun no-repeat.
- Added multi-model/multi-query/multi-repetition end-to-end mock workflow with rerun and artifact verification.
- Runner coverage: 92% branch-inclusive for `authorized_runner.py`.
