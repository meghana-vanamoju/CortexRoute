# ADR 0002 — Provider Architecture

> **Status:** `[Accepted]` in Stage 1. Activation of any cloud provider requires explicit approval.
>
> **Date:** 2026-11-29.
>
> **Evidence:** [providers-and-models.md](../feasibility/providers-and-models.md).

## Context

- Ollama 0.32.0 is reachable locally with `llama3.2:latest` and `qwen3:8b` installed; no inference was executed.
- Groq, Gemini, and OpenRouter have official documentation and public catalogs, but no credentials, entitlement, or successful inference exists in this project.
- OpenRouter documents automatic fallback and cost-based routing as provider behavior, which can change the served model without the application's knowledge.
- Provider SDKs are not installed; HTTPX 0.28.1 is available.

## Decision

1. Adopt a **hybrid local/cloud architecture** with simulation-first development.
2. Use **Ollama as the primary local development provider**; its observed models are development artifacts, not performance-verified models.
3. Treat **Groq, Gemini, and OpenRouter as candidate cloud providers** only.
4. Use **HTTPX-based provider adapters** initially, behind a provider-neutral interface with normalized responses and a shared failure taxonomy.
5. Require **exact served-model and provider metadata** in every comparative experiment, including catalog snapshots.
6. **Prevent uncontrolled provider-side routing**: explicitly name models, disable automatic fallback where the API permits, and reject responses whose reported model differs from the request.
7. **Separate routing decisions from provider execution**; routing logic must not depend on provider SDK classes.
8. Report **local and cloud latency separately**; no performance claim before experiments.
9. Classify model tiers from **measured quality, latency, cost, reliability, and verified capabilities**, never from parameter count alone.
10. Require **explicit approval** before live calls or paid experiments.

## Consequences

Positive:

- Development and tests proceed without credentials or network dependence.
- Experiments are comparable because the served model is recorded and controlled.
- Adding or removing a provider does not change routing algorithms.

Negative or open:

- More adapter code is required than using vendor SDKs directly.
- Cloud feasibility remains `[Unverified]` until credentials, entitlement, and approvals exist.
- Provider catalog drift requires snapshot discipline.

## Alternatives rejected

- Cloud-only development.
- Assuming free-tier access or account entitlement from documentation.
- Relying on provider "auto" routing or automatic fallback for research runs.
- Ranking models by parameter count.

## Verification criteria

- Mock provider tests pass without network access.
- Local Ollama adapter can be exercised in an explicitly approved later stage.
- Every recorded run includes exact provider, model, request parameters, and response metadata.
- No run silently changes the served model.
