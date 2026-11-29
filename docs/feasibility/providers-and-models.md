# Provider and Model Feasibility

> **Evidence status:** `[Implemented]` Stage 1 provider assessment, dated 2026-11-29.
>
> **Method:** official provider documentation and public model catalogs were read; local Ollama CLI/API were inspected read-only. No credential was used, no live or paid inference was executed, and no model or dataset was downloaded.

## Architecture decision

Adopt a **hybrid local/cloud architecture with simulation-first development**:

- Ollama is the primary local development provider.
- Groq, Gemini, and OpenRouter are candidate cloud providers, not approved production dependencies.
- Simulation with mock providers is the default execution mode for all early development and tests.
- Routing decisions and provider execution remain separate components (see the architecture decision records).
- Provider adapters use HTTPX initially; SDKs are optional and deferred, as recorded in [technology-stack.md](technology-stack.md).

## Evidence ladder

| State | Meaning | Stage 1 status |
|---|---|---|
| Catalog availability | A model ID appears in an official catalog or provider docs. | `[Documentation-Verified]` for selected IDs below. |
| Account entitlement | This project's account can access that model under its current plan, region, and quota. | `[Unverified]`; no credentials or accounts inspected. |
| Successful inference | An authenticated request returned a recorded response. | `[Unverified]`; no request executed. |

A catalog listing is **not** evidence of entitlement, quality, latency, or price actually charged. No free-tier access, quota, credential, or pricing entitlement is assumed.

## Local provider: Ollama

| Item | Observation | Evidence status |
|---|---|---|
| CLI and API | `ollama` 0.32.0; `GET http://127.0.0.1:11434/api/version` returned HTTP 200. | `[Observed]` |
| `llama3.2:latest` | ID `a80c4f17acd5`, 2.0 GB, modified four months before assessment. | `[Observed]` installation only |
| `qwen3:8b` | ID `500a1f067a9f`, 5.2 GB, modified four months before assessment. | `[Observed]` installation only |
| Inference behavior | No generation request was executed. | `[Unverified]` |

These two locally observed models are development artifacts, **not performance-verified models**. Their quality, latency, effective context, and memory footprint under load remain `[Unverified]`. Local runs must use conservative context and bounded output, execute sequentially by default, and be measured separately from cloud runs.

## Cloud candidates and official sources

All sources below were consulted on **2026-11-29**. Only catalog facts explicitly seen in those sources are marked `[Documentation-Verified]`; all account and runtime claims remain `[Unverified]`.

### Groq

| Source | What was verified |
|---|---|
| `https://console.groq.com/docs/quickstart` | API-key authentication and a documented getting-started flow. |
| `https://console.groq.com/docs/models` | A live model catalog. IDs observed include `llama-3.1-8b-instant`, `llama-3.3-70b-versatile`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3-32b`, `meta-llama/llama-4-scout-17b-16e-instruct`, and `moonshotai/kimi-k2-instruct`. `[Documentation-Verified]` as catalog listings only. |
| `https://console.groq.com/docs/openai` | OpenAI-compatible interface is documented. |
| `https://console.groq.com/docs/rate-limits` | Rate limits are documented per model/account; no numeric limit is asserted here. |
| `https://console.groq.com/docs/your-data` | Data handling and retention controls are documented. |
| `https://console.groq.com/docs/spend-limits` | Spend caps and usage alerts are documented. |

Catalog IDs must be re-read from the live catalog immediately before implementation; aliases and served revisions can change. Any claim about account access, speed, or cost is `[Unverified]`.

### Gemini API

| Source | What was verified |
|---|---|
| `https://ai.google.dev/gemini-api/docs/api-key` | API keys are required; standard keys are associated with a Google Cloud project for billing and quota, while authorization keys are bound to a service account. |
| `https://ai.google.dev/gemini-api/docs/models` | The catalog lists the Gemini 4 family. The `gemini-4-carbon` entry shows model code `gemini-4-carbon`, 1M-token context, max output `64K / 1M tokens`, and text/image/audio/video/PDF modalities. `[Documentation-Verified]` as catalog metadata only. |
| `https://ai.google.dev/gemini-api/docs/rate-limits`, `/pricing`, `/tokens`, `/logs-policy`, `/terms` | Dedicated rate-limit, pricing, token, logging-policy, and terms pages exist and were consulted. No numeric price, quota, or entitlement is asserted. |

Model codes, output limits, and modalities are catalog metadata, not measured project results. Plan/account entitlement and billed cost require explicit verification later.

### OpenRouter

| Source | What was verified |
|---|---|
| `https://openrouter.ai/docs/quick-start` | A single API endpoint is documented. The provider states that it handles fallbacks automatically and selects cost-effective options; this is a **provider claim**, not an independently measured result. |
| `https://openrouter.ai/docs/faq`, `/api_reference/limits`, `/guides/privacy/data-collection` | Rate-limit, FAQ, and data-collection guidance pages were consulted. |
| `https://openrouter.ai/api/v1/models` | Public catalog returned 475 model entries on 2026-11-29. |

Selected catalog entries (`[Documentation-Verified]` as catalog metadata only):

| Model ID | Context length | Listed input price (USD/token) | Listed output price (USD/token) |
|---|---:|---:|---:|
| `meta-llama/llama-3.1-8b-instruct` | 131072 | 0.00000005 | 0.00000008 |
| `openai/gpt-oss-20b` | 131072 | 0.000000075 | 0.0000003 |
| `google/gemini-3.5-flash-lite` | 1048576 | 0.0000003 | 0.0000025 |
| `meta-llama/llama-3.3-70b-instruct` | 131072 | 0.00000059 | 0.00000079 |

Catalog prices are third-party listings at one point in time, not quotes, invoices, or confirmed account prices. Any cost projection derived from them is `[Estimated]` and must be labelled as such.

## Claims explicitly not made

- No model is claimed to be fast, accurate, cheap, or superior on the basis of these sources.
- No provider is claimed to be accessible, free, or within quota for this project.
- No parameter count is used as a proxy for quality or suitability.
- No legacy or unsupported model name is carried forward as verified.
- No inference latency, token throughput, or measured response quality is asserted.
- No research novelty or provider capability claim is inferred from marketing text.

## Requirements for comparative experiments

Every experiment record must capture exact provider and model metadata:

| Field | Requirement |
|---|---|
| Provider identifier | Stable name such as `ollama`, `groq`, `gemini`, `openrouter`. |
| Served model ID | Exact string used in the request, including namespace and suffix. |
| Model revision or alias | Digest, version, or alias resolution recorded where the provider exposes it. |
| Catalog snapshot | Source URL, retrieval date, and relevant catalog entry. |
| Request parameters | Temperature, max output tokens, context settings, and tool usage. |
| Response metadata | Provider-reported model, usage, finish reason, and request ID where available. |
| Execution mode | `simulation`, `local`, or `cloud`, with separate latency accounting. |
| Credential scope | Named configuration profile only; never the secret value. |

## Preventing routing confounds

- Send requests to an explicitly named model; do not use provider "auto" selection for research runs.
- Disable provider-side fallback and automatic replacement where the API permits it; record the setting in the run config.
- Do not rely on OpenRouter's advertised automatic fallback or cost-based routing for comparative experiments.
- Normalize responses through a provider-neutral adapter and map provider errors to a shared failure taxonomy.
- Record the provider-reported model in every response and reject runs where it differs from the requested model.
- Keep cloud and local latency measurements separate; never aggregate them into a single performance claim.
- Require explicit approval before any live provider call or paid experiment, including pilot calls.

## Model tier classification

Final tiers (for example, fast/economical, balanced, or high-capability) must be assigned from **measured quality, latency, cost, reliability, and verified capabilities** on the benchmark. Parameter count alone is not an acceptable criterion. Until experiments exist, all candidate models are `[Unverified]` for suitability and no tier assignment is approved.

## Unresolved decisions

- Whether project credentials will be provisioned for any cloud provider, and under which account and billing controls.
- Which catalog revisions and model IDs will be frozen for the benchmark.
- Whether privacy, retention, and logging policies of each provider are acceptable for the chosen dataset.
- Whether any paid experiment is authorized, and under what spending cap.
