# ADR 0006 — Stage 3B Controlled Verification Infrastructure

> **Status:** `[Accepted]` for Phase 1 implementation. Real inference remains `[Not Authorized]`.
>
> **Date:** 2026-11-30.
>
> **Evidence:** [Stage 3 development record](../development/stage-3.md), [Stage 3B development record](../development/stage-3b.md), ADR 0002, ADR 0003, ADR 0004, and ADR 0005.

## Context

Stage 3A added versioned registry metadata, provider-neutral contracts, deterministic simulation, mock-tested HTTPX adapters, an internal-only execution manager, and bounded in-memory telemetry. It deliberately did not execute real inference.

Stage 3B Phase 1 adds controlled verification infrastructure only. It must preserve the simulation-first runtime, keep real execution opt-in, and avoid public inference endpoints, retries, fallback, automatic model selection, cloud access, and real provider calls during automated tests.

## Decision

1. Add a dedicated `cortexroute.verification` package instead of enabling general live runtime execution.
2. Keep `ProviderAdapterFactory` and `ExecutionManager` simulation-only.
3. Use invocation-scoped verification authorization. Credentials or environment variables alone never authorize execution.
4. Restrict future local verification to the existing Ollama models: `ollama/llama3.2:latest` and `ollama/qwen3:8b`.
5. Block cloud providers unconditionally in Phase 1.
6. Limit authorized local verification to one request per invocation.
7. Enforce conservative resource policies with hard upper bounds and fail-closed resource monitoring.
8. Add an injectable Ollama model inspection capability for digest and loaded-model checks without performing inference.
9. Record only sanitized, allowlisted verification metadata. Raw prompts, completions, credentials, hashes, and provider payloads are never stored.
10. Keep dry-run and simulation as the default behavior.
11. Use no new dependencies in Phase 1.
12. Preserve `.env.example` and all five baseline README Mermaid diagrams byte-identically.

## Consequences

Positive:

- Real inference becomes explicitly authorized, bounded, and auditable.
- Automated tests remain offline, deterministic, and credential-free.
- Existing Stage 3A behavior remains unchanged.

Negative:

- Additional verification code and tests increase maintenance surface.
- Live verification remains manual and separately approved.
- Resource limits are provisional engineering safeguards, not empirical model requirements.

## Verification criteria

- All existing tests remain passing.
- New verification tests pass offline.
- Ruff, strict mypy, locked dependency checks, build, and audit remain clean.
- No real inference, cloud access, model download, or credential configuration occurs in Phase 1.
## Amendment (2026-12-01, Stage 3 final quality gate)

- Controlled real inference observations were recorded for local Ollama `llama3.2:latest` and Groq `groq/openai/gpt-oss-20b`; they are verification observations, not formal benchmarks.
- OpenRouter Gemma 4 had one pre-dispatch rejection (adapter identity bug, fixed) and one failed real attempt (`rate_limiting`, `failed-real-attempt`).
- Gemini Flash-Lite remains deferred/fail-closed on thinking-token cost bound; Qwen 3 8B remains deferred on hardware constraints.
- No further real inference is authorized. MockTransport production-wiring tests must be classified as `mock-verified`.
