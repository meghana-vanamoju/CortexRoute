# ADR 0007 — Stage 3B Phase 3A Controlled Groq Cloud Inference (Offline)

> **Status:** `[Accepted]` for offline implementation. Real inference and credential configuration remain `[Not Authorized]`.
>
> **Date:** 2026-12-01.
>
> **Evidence:** [Stage 3B development record](../development/stage-3b.md), ADR 0006, official Groq docs verified 2026-12-01.

## Context

Stage 3B Phase 2A completed local Llama verification. Phase 3A adds the *controlled* cloud inference path, limited to the Groq provider and a single allowlisted model, with strict cost/privacy/evidence bounds. No real inference, credentials, or network access occurs in this phase.

## Decision

1. Only `groq/llama-3.1-8b-instant` is allowlisted for cloud execution; all other providers and models remain blocked.
2. Cloud authorization is invocation-scoped (`cloud_authorized`); credentials and env vars never authorize execution by themselves.
3. Credentials are read only from `Settings.groq_api_key` / `GROQ_API_KEY` in the authorized cloud path; synthetic keys only in tests; no `.env` creation.
4. Trusted versioned pricing metadata lives in `pricing-snapshot.v1.json`, loaded by `load_pricing_snapshot()`; the CLI cannot supply arbitrary prices (price flags removed).
5. Cloud execution fails closed on missing/stale/malformed/unknown pricing.
6. Pre-execution estimated max cost is recorded separately from post-execution cost (usage x verified price).
7. Evidence provenance: real success = `inference-verified` (provider-reported), MockTransport = `mock-verified`, simulation = `simulated`, dry-run/early rejection = `not-executed`, failed real attempt = `failed-real-attempt`.
8. Exact HTTPS `api.groq.com`, exact endpoint, redirects disabled, env proxies disabled, sanitized errors.
9. One request per invocation, concurrency 1, timeout <= 30s (cloud), input <= 512 chars, output <= 64 tokens (cloud).
10. Offline tests only; no new dependencies, branches, force-push, PR, merge, or Stage 4.

## Blockers (verified 2026-12-01, unauthenticated)

1. `llama-3.1-8b-instant` is **deprecated for free and developer tiers** as of 2026-08-16 (Enterprise-only; committed-spend contracts unaffected). Recommended replacement `openai/gpt-oss-20b`.
2. No public per-token price is published (Enterprise / "Contact Sales"); trusted pricing snapshot is fail-closed until a verified price is committed.
3. Not listed in the Free/Developer rate-limit tables; account entitlement unverified.

## Consequences

- Real Groq inference remains blocked until separate authorization plus verified pricing/entitlement.
- The cloud harness is fully implemented and unit-tested offline.
EOF
echo done