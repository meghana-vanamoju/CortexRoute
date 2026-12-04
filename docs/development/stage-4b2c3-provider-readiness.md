# Stage 4B.2C.3 — Provider Readiness and Controlled Real-Execution Architecture

## Status

Offline implementation and final functional completion pass for WP1-WP7 on `feature/controlled-empirical-execution`. **No real provider requests, no real inference, no credentials, no spending, no operational real-execution authorization.** General application remains simulation-only. Existing mock runner continues to reject `REAL` unconditionally. `v1.0.0` (`e56d3834affdaf0ab2cb2f15fbe653fe870ca8ca`) unchanged.

## Architecture

- **Dedicated real runner**: `src/cortexroute/research/harness/real_runner.py` (`RealEmpiricalRunner`) is separate from `authorized_runner.py`. It reuses manifest/binding validation, accounting, integrity, locks, recovery, storage, and evidence patterns. It is not wired into ordinary application execution settings.
- **Real authorization schema**: `src/cortexroute/research/harness/real_authorization.py` defines versioned `ResearchRealExecutionAuthorization` (`real_auth_version=4b2c3.real.v1`) with distinct confirmation token `I_AUTHORIZE_THIS_EXACT_REAL_RUN`. Legacy mock authorizations are not eligible. Canonical non-circular identity excludes checksum and `accounting_policy_sha256`.
- **Readiness policy**: `src/cortexroute/research/harness/readiness.py` defines typed readiness classifications. Historical smoke tests do not grant eligibility.
- **Closed provider selection**: `src/cortexroute/research/harness/real_provider.py` allows only `ollama/llama3.2:latest` at `http://127.0.0.1:11434` in offline-tested architecture. Groq/Qwen3/Gemini/OpenRouter deferred/blocked.
- **Resource monitor**: `src/cortexroute/research/harness/resource_monitor.py` reuses Stage 3B `/proc/meminfo` semantics (MemAvailable, swap growth, fail-closed). Offline-tested policy: min 4 GiB available, max 512 MiB swap growth, 2048 context, 256 output, 120s timeout, concurrency 1, no retries/fallback.
- **Failure classification**: `src/cortexroute/research/harness/real_failure.py` defines typed failure and provenance states and is integrated into runner decision paths/evidence payloads.
- **Offline transport boundary**: only internally controlled `OfflineTestTransportBase` subclasses are accepted. Marker-spoofed/arbitrary transports are rejected. No HTTP/provider factory/env/config bypass; cooperative-process threat model only.

## Operational activation restriction

Normal runtime actual provider dispatch is **hard-disabled**. `RealEmpiricalRunner` requires an `OfflineTestTransportBase` subclass and rejects marker-spoofed transports. No environment variable, ordinary flag, or config setting bypasses this. Operational activation requires a separately reviewed future step.

## Dispatch validation sequence

1. Validate real authorization and bound inputs.
2. Validate runtime runner code/config identity against authorization.
3. Validate provider readiness (closed allowlist, deferred/unknown blocked).
4. Validate required financial/resource policies and no-retry/no-fallback.
5. Validate private evidence storage.
6. Acquire applicable locks (`local_inference_lock` → `research_experiment_lock` → accounting lock inside ledger).
7. Verify accounting policy/integrity state and recovery not blocked.
8. Record durable reservation; advance/verify anchor.
9. Record durable dispatch intent; advance/verify anchor.
10. Revalidate auth/expiry/bound inputs/schedule/identity/resource/limits immediately before transport; final validation failure => exactly zero invocations.
11. Invoke offline transport only if every applicable gate passes; continuous resource monitoring during invocation lifecycle; cancellation/timeout/pressure/monitor-unavailable fail closed.
12. Persist immutable response evidence with failure class/provenance.
13. Persist normalized observation.
14. Finalize accounting; advance/verify anchor.
15. Verify completed evidence linkage.

Dispatch intent is not proof of actual invocation. No automatic redispatch, no uncertain-budget release, no automatic anchor repair.

## Evidence provenance and empirical eligibility

- Offline test transport observations are recorded as `EvidenceMode.REAL` with evidence class `OFFLINE_TRANSPORT_TEST` and are **development-only**, excluded from empirical label derivation.
- Mock/simulated/offline transport-test observations remain non-empirical. Genuine `INFERENCE_OBSERVED` empirical eligibility requires genuine authorized transport evidence and finalized validated records (not produced in this stage).
- Missing usage/unknown cost is preserved as unknown; not fabricated or silently zeroed.

## Financial semantics

- Ollama local API billing is not applicable; local API billing is not zero total economic/computational cost. Resource/latency recorded separately.
- Groq remains `UNKNOWN_OR_UNRESOLVED` and dispatch-blocked.
- Monetary calculation where applicable: `request_cost = (input_tokens × input_rate_per_million + output_tokens × output_rate_per_million) / 1,000,000`, Decimal arithmetic, conservative final rounding; do not round token counts into whole millions.

## WP-F Groq deferred evidence checklist

Do not activate Groq until evidence is documented/reviewed:
- Documented provider-enforced input bounds.
- Output-token cap behavior.
- Reasoning-token accounting.
- Message-framing overhead.
- Applicable pricing and evidence freshness.
- Provider-enforced financial controls (if any).
- Owner-approved budget.
- Exact model identity/pin.
- Usage metadata semantics.
- Separate real-execution authorization and operational activation review.

## Trust and limitations

- `local_external_limited` integrity trust only; no independent operational trust, no cryptographic authenticity, no complete TOCTOU elimination, no cross-file atomicity, no exactly-once, no production-grade tamper resistance.
- Cooperative-process threat model for offline transport boundary; not a sandbox.
- Client cancellation does not guarantee server-side termination; uncertain side effects block further local dispatch until separately verified safe recovery.
- This stage is offline implementation readiness only, not permission to execute actual experiments.

## Consolidated Stage 4B.2 offline acceptance

| Field | Status |
|---|---|
| Offline mock-only acceptance | Accepted (existing 4B.2A/4B.2B/4B.2C.1/4B.2C.2/4B.2C.2A/4B.2C.2B scope preserved) |
| Offline real-execution-architecture readiness | Accepted for controlled offline/mock-transport architecture only |
| Controlled empirical execution authorization | Not authorized |
| Trust level (`local_external_limited` / `independently_protected_attested`) | `local_external_limited` only |
| Remaining blocker summary | Independent operational trust/attestation absent; residual TOCTOU/same-user-admin/compromised-fs risk; lock pathname replacement/split-brain residual risk; no cryptographic authenticity/cross-file atomicity/exactly-once/production-grade tamper resistance; Groq financial bounds unresolved; real dispatch-time authorization/resource/cost enforcement not operationally reviewed; broader WP3-WP5 fault-injection/termination/CLI matrices remain carry-forward where not explicitly closed |
| Explicit next step | Owner review of 4B.2C.3 offline acceptance artifacts; no PR/merge/operational execution |
