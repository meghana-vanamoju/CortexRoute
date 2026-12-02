# ADR 0003 — Execution and Privacy

> **Status:** `[Accepted]` in Stage 1. Several policy items remain `[Pending Decision]`.
>
> **Date:** 2026-11-29.
>
> **Evidence:** [risks-and-limitations.md](../feasibility/risks-and-limitations.md).

## Context

- No credentials exist in the observed environment, and no `.env` was created.
- Local model execution is CPU-only with bounded available memory.
- Provider privacy, retention, pricing, and entitlement terms are not fully resolved for this project.
- Routing research requires a clear boundary between decisions, execution, and evaluation.

## Decision

1. **Simulation mode is the default** execution mode. Local or cloud execution requires an explicit mode change.
2. **Adaptive routing is disabled by default** and restricted to offline experiments.
3. **Raw prompt/response logging is disabled by default.** Only approved derived summaries are promoted into version control.
4. **Local-only network binding is the default** for any service. External deployment requires a separate security review.
5. **PII redaction defaults apply** to logs, telemetry, and stored evidence.
6. **Explicit approval is required** before live provider calls or paid experiments, including pilot calls.
7. **FastAPI is authoritative** for application state, metrics, and decision records; the dashboard is read-only.
8. **Offline training, online routing, and experimental evaluation are separate contexts.**
9. **Provider-neutral interfaces and normalized telemetry** are required; provider errors map to a shared failure taxonomy.
10. **Bounded execution:** conservative context lengths, bounded output tokens, sequential local models by default, bounded concurrency, and memory-aware scheduling.
11. **Separate latency accounting** for local and cloud providers; no unverified performance claims.

## Consequences

Positive:

- Safe default operation without credentials or network exposure.
- Reproducible and auditable decision records.
- Research comparisons are not contaminated by adaptive behavior or raw-data exposure.

Negative or open:

- Additional configuration and approval steps are needed for live experiments.
- Some provider-specific diagnostics may be unavailable under redaction defaults.
- External deployment, authentication, and multi-tenant policy remain `[Pending Decision]`.

## Alternatives rejected

- Live-by-default execution.
- Unbounded automatic fallback or retries.
- Storing raw provider responses or personal data in version control.
- Binding services to public interfaces by default.

## Verification criteria

- Default configuration starts in simulation mode with no credentials.
- No raw prompt/response artifacts are tracked by Git.
- All service bindings are local by default.
- Live execution requires an explicit, recorded configuration change and approval.
