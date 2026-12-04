# Stage 4B.2C.3 — Provider Readiness and Controlled Real-Execution Architecture

## Status

Offline implementation complete for WP-A through WP-E on `feature/controlled-empirical-execution`. **No real provider requests, no real inference, no credentials, no spending, no operational real-execution authorization.** General application remains simulation-only. Existing mock runner continues to reject `REAL` unconditionally.

## Architecture

- **Dedicated real runner**: `src/cortexroute/research/harness/real_runner.py` (`RealEmpiricalRunner`) is separate from `authorized_runner.py`. It reuses manifest/binding validation, accounting, integrity, locks, recovery, storage, and evidence patterns. It is not wired into ordinary application execution settings.
- **Real authorization schema**: `src/cortexroute/research/harness/real_authorization.py` defines versioned `ResearchRealExecutionAuthorization` (`real_auth_version=4b2c3.real.v1`) with distinct confirmation token `I_AUTHORIZE_THIS_EXACT_REAL_RUN`. Legacy mock authorizations are not eligible.
- **Readiness policy**: `src/cortexroute/research/harness/readiness.py` defines typed readiness classifications. Historical smoke tests do not grant eligibility.
- **Closed provider selection**: `src/cortexroute/research/harness/real_provider.py` allows only `ollama/llama3.2:latest` at `http://127.0.0.1:11434` in offline-tested architecture. Groq/Qwen3/Gemini/OpenRouter deferred/blocked.
- **Resource monitor**: `src/cortexroute/research/harness/resource_monitor.py` reuses Stage 3B `/proc/meminfo` semantics (MemAvailable, swap growth, fail-closed). Default offline-tested policy: min 4 GiB available, max 512 MiB swap growth, 2048 context, 256 output, 120s timeout, concurrency 1, no retries/fallback.
- **Failure classification**: `src/cortexroute/research/harness/real_failure.py` defines typed failure and provenance states.

## Operational activation restriction

Normal runtime actual provider dispatch is **hard-disabled**. `RealEmpiricalRunner` requires `transport.is_offline_test_transport == True`; non-offline transports are rejected. No environment variable, ordinary flag, or config setting bypasses this. Operational activation requires a separately reviewed future step.

## Dispatch validation sequence

1. Validate real authorization and bound inputs.
2. Validate provider readiness (closed allowlist, deferred/unknown blocked).
3. Validate required financial/resource policies and no-retry/no-fallback.
4. Validate private evidence storage.
5. Acquire applicable locks (`local_inference_lock` → `research_experiment_lock` → accounting lock inside ledger).
6. Verify accounting policy/integrity state and recovery not blocked.
7. Record durable reservation; advance/verify anchor.
8. Record durable dispatch intent; advance/verify anchor.
9. Revalidate auth/expiry/bound inputs/schedule/identity/resource/limits immediately before transport.
10. Invoke transport only if every applicable gate passes (offline test transport only).
11. Persist immutable response evidence.
12. Persist normalized observation.
13. Finalize accounting; advance/verify anchor.
14. Verify completed evidence linkage.

Dispatch intent is not proof of actual invocation. No automatic redispatch, no uncertain-budget release, no automatic anchor repair.

## Evidence provenance and empirical eligibility

- Offline test transport observations are recorded as `EvidenceMode.REAL` with evidence class `OFFLINE_TRANSPORT_TEST` and are **development-only**, excluded from empirical label derivation.
- Mock/simulated/offline transport-test observations remain non-empirical. Genuine `INFERENCE_OBSERVED` empirical eligibility requires genuine authorized transport evidence and finalized validated records (not produced in this stage).
- Missing usage/cost is preserved as unknown; not fabricated or silently zeroed.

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
- Client cancellation does not guarantee server-side termination; uncertain side effects block further local dispatch until separately verified safe recovery.
- This stage is offline implementation readiness only, not permission to execute actual experiments.
