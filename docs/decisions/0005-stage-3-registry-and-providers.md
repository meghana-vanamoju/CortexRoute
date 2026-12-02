# ADR 0005 — Stage 3 Model Registry and Provider Integrations

> **Status:** `[Accepted]` for Stage 3A implementation. Live verification remains `[Not Started]` and requires Stage 3B approval.
>
> **Date:** 2026-11-29.
>
> **Evidence:** [Stage 3 development record](../development/stage-3.md), [provider feasibility](../feasibility/providers-and-models.md), ADR 0002, ADR 0003, and ADR 0004.

## Context

Stage 2 established a locked Python 3.13.5 application foundation with typed settings, sanitized configuration errors, allowlisted structured logs, request IDs, a loopback-only entry point, a minimal FastAPI factory, `/health`, consistent error envelopes, and strict CI. It deliberately excluded providers, registry metadata, execution, telemetry persistence, routing, datasets, dashboards, and inference.

Stage 3A is authorized to add the provider-facing foundation needed by later experimental stages while preserving all Stage 2 safety guarantees. No provider credential, account entitlement, successful inference, confirmed quota, confirmed billed price, dataset, downloaded model, or measured performance claim exists for this project.

The following official sources were consulted on 2026-11-29:

- Ollama:
  - `https://docs.ollama.com/llms.txt`
  - `https://docs.ollama.com/api/chat.md`
  - `https://docs.ollama.com/api/tags.md`
  - `https://docs.ollama.com/api-reference/show-model-details.md`
  - `https://docs.ollama.com/api/usage.md`
  - `https://docs.ollama.com/api/errors.md`
  - `https://docs.ollama.com/api/authentication.md`
- Groq:
  - `https://console.groq.com/docs/quickstart.md`
  - `https://console.groq.com/docs/api-reference.md`
  - `https://console.groq.com/docs/text-chat.md`
  - `https://console.groq.com/docs/models.md`
  - `https://console.groq.com/docs/errors.md`
  - `https://console.groq.com/docs/rate-limits.md`
  - `https://console.groq.com/docs/spend-limits.md`
  - `https://console.groq.com/docs/your-data.md`
- Gemini:
  - `https://aistudio.google.com/llms.txt`
  - `https://aistudio.google.com/docs/api-key.md`
  - `https://aistudio.google.com/api-reference/generate-content/generate-content.md?api-version=v1`
  - `https://aistudio.google.com/docs/models.md`
  - `https://aistudio.google.com/docs/rate-limits.md`
  - `https://aistudio.google.com/docs/pricing.md`
  - `https://aistudio.google.com/docs/tokens.md`
  - `https://aistudio.google.com/docs/logs-policy.md`
- OpenRouter:
  - `https://openrouter.ai/docs/llms.txt`
  - `https://openrouter.ai/docs/api_reference/authentication.md`
  - `https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion.md`
  - `https://openrouter.ai/docs/api_reference/models.md`
  - `https://openrouter.ai/docs/guides/routing/provider-selection.md`
  - `https://openrouter.ai/docs/guides/routing/model-fallbacks.md`
  - `https://openrouter.ai/docs/guides/routing/routers/router-metadata.md`
  - `https://openrouter.ai/docs/api_reference/errors-and-debugging.md`
  - `https://openrouter.ai/docs/api_reference/limits.md`
  - `https://openrouter.ai/docs/guides/privacy/data-collection.md`
  - `https://openrouter.ai/api/v1/models`

## Decision

1. Promote the already locked HTTPX dependency from the development group to runtime dependencies, without introducing provider SDKs, ML libraries, persistence libraries, or dashboard packages.
2. Add a versioned JSON registry and provider metadata snapshots packaged with the installable module and also loadable from an explicitly validated path. Registry loading must not depend on the current working directory.
3. Use provider-neutral typed contracts for requests, responses, token usage, capabilities, failures, and telemetry. Provider-specific raw objects must not cross the domain boundary.
4. Implement one deterministic simulation adapter and HTTPX-based Ollama, Groq, Gemini, and OpenRouter adapters. Real adapters are mock-tested only in Stage 3A.
5. Keep the supported runtime factory simulation-only. It must not construct or invoke real-provider adapters while `EXECUTION_MODE=simulation`.
6. Use an internal-only asynchronous execution manager. No public FastAPI execution endpoint is added.
7. Perform one provider invocation per execution request. Retry orchestration, backoff, cross-model fallback, intelligent routing, and adaptive behavior remain deferred. Retryability metadata is retained for later stages.
8. Preserve `simulation` as the only accepted execution mode. `live`, `offline_replay`, adaptive routing, raw I/O logging, and disabled PII redaction remain rejected.
9. Keep `.env.example` and the five baseline Mermaid diagrams byte-identical to commit `c15d15162321587f484ca636c5d4b3accdbf5214`.
10. Use bounded in-memory telemetry. Do not add database persistence, raw prompt/response storage, prompt hashes, raw provider payloads, or production billing enforcement.
11. Represent money with `Decimal`. Unknown cost remains unknown, not zero. Numeric catalog prices are deferred; synthetic pricing fixtures may be used in tests.
12. Require explicit OpenRouter provider selection controls before any future live execution. Disable fallback model arrays and provider fallbacks, avoid automatic routers and cost/latency/throughput sorting, and opt into allowlisted routing metadata.
13. Distinguish configured, catalog-listed, locally observed, account-accessible, and inference-verified states. Quality and reliability evidence references remain unset until empirical evidence exists.
14. Separate Stage 3A implementation from Stage 3B authorized real-inference verification.

## Consequences

Positive:

- Later stages can consume provider-neutral execution records without depending on vendor SDK classes.
- Automated tests remain deterministic, offline, credential-free, and paid-service-free.
- Evidence classes prevent simulated or catalog metadata from being mistaken for measured results.
- Explicit destination, credential, and client-lifecycle rules reduce transport-level risk.
- Internal-only execution avoids adding an unauthenticated provider-call surface.

Negative or open:

- More adapter code is required than using provider SDKs directly.
- Provider catalog drift requires explicit snapshot dates and source URLs.
- Cloud entitlement, pricing, quota, latency, reliability, and inference remain unverified.
- In-memory telemetry and cost accounting are not production-grade persistence or billing controls.
- Stage 3B requires a separate approval record and explicit live-call policy before any real inference.

## Verification criteria

Stage 3A is verified when:

- Registry schema, uniqueness, provider references, identifiers, and evidence states are validated by tests.
- Registry resources load from the installed package and from an explicit validated path without relying on the current working directory.
- All provider adapters satisfy the contract through injected HTTPX `MockTransport` clients.
- Simulation output is deterministic across repeated calls and independent processes.
- Runtime factory cannot construct or invoke real adapters in simulation mode.
- Execution manager enforces validation, policy, output bounds, bounded concurrency, a single attempt, timeout, cancellation propagation, and cleanup.
- Failure taxonomy distinguishes documented categories without inferring ambiguous causes.
- Telemetry is bounded and contains no raw prompts, completions, prompt hashes, or raw provider payloads.
- Ruff, strict mypy, locked tests, coverage, package consistency, package build, and dependency audit pass.
- `.env.example` and all five baseline Mermaid diagrams match commit `c15d15162321587f484ca636c5d4b3accdbf5214`.

Stage 3B remains unstarted until explicitly approved.
