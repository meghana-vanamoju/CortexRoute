# Stage 3B Phase 1 Development and Validation

> **Document type:** Engineering implementation and validation record for Stage 3B Phase 1.
>
> **Status:** `[Validated]`; Phase 1 implementation is complete, locally validated, committed, and pushed.
>
> **Scope boundary:** Phase 1 implements controlled verification infrastructure, invocation-scoped authorization, resource safeguards, mock-tested verification, and documentation. It does not execute real local or cloud inference, load models, configure credentials, or begin Phase 2.

## Baseline

| Item | Required value | Observed value |
|---|---|---|
| Branch | `feature/model-registry-providers` | `feature/model-registry-providers` |
| Stage 3A HEAD | `6b2dfefde268b95387130cbf09e7cf021575c652` | `6b2dfefde268b95387130cbf09e7cf021575c652` |
| Original baseline | `c15d15162321587f484ca636c5d4b3accdbf5214` | `c15d15162321587f484ca636c5d4b3accdbf5214` |
| Stage 3A tests | 354 passing, 91% coverage | Preserved and extended |
| Execution mode | `simulation` only | Unchanged |
| Protected files | `.env.example` and five README Mermaid diagrams | Verified identical |

## Phase 1 components

- Invocation-scoped verification policy.
- Conservative local resource policy with hard upper bounds.
- Dedicated verification runner separate from simulation-only `ExecutionManager`.
- Injectable resource monitoring and Ollama model inspection.
- Process-level local verification lock.
- Sanitized verification records.
- Operator-invoked CLI with simulation, dry-run, and authorized local modes.
- Offline tests using injected mocks.

## Authorization policy

- Simulation and dry-run are the defaults.
- Local execution requires explicit invocation-scoped authorization.
- Only `ollama/llama3.2:latest` and `ollama/qwen3:8b` are future local candidates.
- No wildcards.
- Credentials and environment variables alone never authorize execution.
- Cloud providers are unconditionally blocked in Phase 1.
- Request count is limited to one per authorized invocation.
- Invalid or contradictory authorization fails closed.

## Resource policy

Provisional engineering safety limits:

| Model | Context | Output | Timeout | Min RAM | Max swap growth |
|---|---:|---:|---:|---:|---:|
| `llama3.2:latest` | 2048 | 64 | 120s | 4 GiB | 512 MiB |
| `qwen3:8b` | 2048 | 64 | 180s | 8 GiB | 512 MiB |

These are not empirically established requirements. Concurrency is limited to one request per invocation. Hard upper bounds are enforced in `ResourcePolicy`.

## Model lifecycle

- Exact loopback destination is enforced by the existing adapter.
- Model digest and loaded-model metadata are checked through `OllamaProvider.inspect_model`.
- If unrelated models are already loaded, verification fails closed.
- No model download or pull is performed.
- `keep_alive` is documented as a retention control, not a guarantee.
- Closing an HTTP client is not represented as guaranteed server-side cancellation or unloading.

## CLI

```bash
python -m cortexroute.verification.cli --help
python -m cortexroute.verification.cli --mode simulation
python -m cortexroute.verification.cli --mode dry-run --provider ollama --model ollama/llama3.2:latest
python -m cortexroute.verification.cli --mode local --local-authorized --model ollama/llama3.2:latest
```

Authorized local execution requires explicit `--local-authorized`. Dry-run and simulation do not execute inference. Phase 1 authorized local execution remains fail-closed because adapter wiring is deferred to Phase 2.

## Validation results

| Check | Result |
|---|---|
| `uv lock --check` | Passed |
| `UV_PYTHON_DOWNLOADS=never uv sync --locked --python /usr/bin/python3.13` | Passed |
| `uv run --locked ruff format --check .` | Passed |
| `uv run --locked ruff check .` | Passed |
| `uv run --locked mypy src tests` | Passed |
| `uv run --locked pytest --cov=cortexroute --cov-report=term-missing --cov-report=xml` | 389 passed; 88% total coverage |
| `uv run --locked cortexroute --check` | Passed |
| `uv run --locked python -m cortexroute --check` | Passed |
| Verification CLI help and offline dry-run | Passed |
| `uv pip check --python .venv/bin/python` | Passed |
| `uv audit --locked --output-format json` | 0 vulnerabilities |
| `uv build` | Passed |
| `.env.example` comparison to baseline | Identical |
| README Mermaid blocks versus baseline | 5/5 identical |

Coverage of new modules: `verification/policy.py` 91%, `verification/cli.py` 86%, `verification/records.py` 83%, `verification/runner.py` 64%. The lower runner coverage reflects fail-closed branches that are not activated in offline Phase 1 tests.

## Pushed Phase 1 commits

| Commit | Description |
|---|---|
| `f4bb789` | `docs: add stage 3b authorization and verification design` |
| `a1fe18e` | `feat: add invocation-scoped verification policy` |
| `d466040` | `feat: add controlled provider verification harness` |
| `b57af50` | `feat: enforce local verification resource safeguards and CLI` |

The final commit hash for this validation record is the commit that adds this file update.

## Phase 2 prerequisites

- Explicit approval for the first local Ollama inference request.
- Confirm authorization flags and allowlists.
- Run read-only digest and version checks.
- Preflight memory and swap.
- Execute one Llama smoke request at a time.
- Record sanitized results.
- Qwen verification only after successful Llama verification.

No real inference, cloud access, model loading, credential configuration, or model download occurred in Phase 1.
## Phase 2A corrections

The first authorized Llama attempt failed before inference with `policy_rejection`.

Root cause: the verification CLI constructed `VerificationRunner` without `adapter_builder` or `model_inspector`.

Corrections implemented:

- The CLI now wires the real `OllamaProvider` and its `inspect_model` method only when `policy.executes` is true.
- Simulation and dry-run do not construct provider dependencies.
- CLI `invoked` output now uses the runner's explicit `outcome.invoked` flag.
- The record now includes adapter invocation, HTTP dispatch, response receipt, successful inference, and diagnostic reason fields.
- Failed real attempts are classified as `not-executed`, not `mock-verified`.
- Diagnostic reason codes identify the rejection stage without exposing sensitive details.
- Ollama requests now include `keep_alive: 0` and `options.num_ctx` from the configured context limit.

The production CLI wiring path is now covered by an HTTPX `MockTransport` integration test that verifies one `/api/chat` request and the required payload.

## Phase 2A corrections

The second authorized Llama attempt failed with `policy_rejection` and `unknown_provider_error`.

The exact monitor trigger was not recorded because the original `ResourcePressureError` was normalized before its diagnostic reason was extracted. The corrected runner preserves the diagnostic reason and records bounded resource measurements when available.

Corrected evidence semantics:

- `simulated`: actual simulated execution.
- `dry-run`/`not-executed`: no inference execution attempted.
- `mock-verified`: actual mocked execution.
- `failed-real-attempt`: authorized real execution attempted without successful validated inference.
- `inference-verified`: successful validated real inference.

The CLI now reports `http_request_dispatched`, `response_received`, `successful_inference`, and `diagnostic_reason`.

Resource-policy semantics are documented: the configured memory threshold applies to both preflight and continuous monitoring. The configured swap-growth threshold applies to growth observed during continuous monitoring. Model loading may therefore be rejected despite adequate initial resources if swap growth exceeds the configured bound.

No resource thresholds, timeouts, authorization rules or safety controls were changed.

## Successful local inference evidence

Historical run ID: `verify-958fd437eeb34758975c15b20426279c`.

Original record: `/tmp/cortexroute-verification.Lr9evG/llama-verification.json`.

External preserved copy: `~/Documents/CortexRoute-evidence/stage-3b/llama-attempt-03-original.json`.

SHA-256 of both copies: `6867d6b54b6c4b5ac9f8a372f8f09c8f91ef1c03d603998c8757ec9a757ef08e`.

The third authorized attempt completed successfully according to the execution record. Its evidence classification was initially incorrect and was corrected in later commits. Independent Ollama service-log corroboration is unavailable.

Measurements from the original record:

- End-to-end latency: `9902.956781996181 ms`.
- Provider-reported load duration: `8101.755012 ms`.
- Provider-reported evaluation duration: `90.503 ms`.
- Provider-reported total duration: `9859.731353 ms`.
- Software duration: `9862.295989 ms`.
- Input tokens: `30`.
- Output tokens: `2`.
- Total tokens: `32`.
- Finish reason: `stop`.
- Initial available RAM: `10769518592` bytes, approximately `10.03 GiB`.
- Final recorded available RAM: `8610463744` bytes, approximately `8.02 GiB`.
- Initial swap used: `2575826944` bytes.
- Final swap used: `2571108352` bytes.

The two resource snapshots are point-in-time observations, not continuous minimum or peak measurements.

The record does not contain generated response text. The smoke test establishes successful normalized inference, provider/model identity and execution bounds. It does not establish exact response compliance, model quality, reliability or routing suitability.

No quality, reliability or routing conclusion should be drawn from this single smoke test.

---

# Stage 3B Phase 3A — Controlled Groq Cloud Inference (Offline Implementation)

> **Status:** Implemented offline (no credentials, no real inference, no network in tests). Awaiting separate authorization for credential configuration and real Groq inference.

## Verified Groq Documentation (2026-12-01, unauthenticated)

| Item | Value | Source |
|---|---|---|
| API base URL | `https://api.groq.com/openai/v1` | console.groq.com/docs/quickstart.md |
| Chat completions endpoint | `POST /openai/v1/chat/completions` | console.groq.com/docs/models.md (OpenAI-compatible) |
| Auth | `Authorization: Bearer $GROQ_API_KEY` (env var `GROQ_API_KEY`) | quickstart.md |
| Model `groq/openai/gpt-oss-20b` | Developer plan available, ~1000 tps, context window 131,072, max completion 65,536, tool use + JSON object/schema + reasoning | docs/model/openai/gpt-oss-20b.md |
| Pricing (GPT-OSS 20B) | $0.075 input / $0.30 output per 1M tokens (developer plan) | docs/models.md |
| Pricing (GPT-OSS 120B) | $0.15 input / $0.60 output per 1M tokens (developer plan) | docs/models.md |
| Rate limits (developer plan) | 30 RPM / 1K RPD / 8K TPM / 200K TPD | docs/rate-limits.md |
| Historical model `llama-3.1-8b-instant` | Retired for free/developer tiers 2026-08-16 (Enterprise-only, Contact Sales); preserved as historical evidence | docs/deprecations.md, docs/models.md |
| Deprecation | Deprecated 2026-08-16 for free and developer tiers; enterprise committed-spend contracts unaffected; recommended replacement `openai/gpt-oss-20b` | docs/deprecations.md |
| Errors | 400/401/403/404/413/422/424/429/498/499/500/502/503; error object `{"error":{"message","type"}}` | docs/errors.md |
| Rate-limit headers | `retry-after`, `x-ratelimit-limit-requests`, `x-ratelimit-limit-tokens`, `x-ratelimit-remaining-*`, `x-ratelimit-reset-*` | docs/rate-limits.md |
| Data retention | By default Groq does not retain customer data for inference requests; usage metadata always retained | docs/your-data.md |
| Billing | Free tier exists; progressive thresholds $1/$10/$100/$500/$1000; spend limits available | docs/billing-faqs.md |
| Service tiers | performance (enterprise), on_demand (default), flex, auto | docs/service-tiers.md |
| groq.com/pricing | 308 redirect to `/` (no public pricing page) | observed 2026-12-01 |

## Cloud Authorization Invariants (Phase 3A)

- Provider: `groq` only; model: `groq/openai/gpt-oss-20b` only; 1 request, concurrency 1, timeout <= 30s (cloud), input <= 512 chars, output <= 64 tokens (cloud), prompt id `exact-ok` (`"Reply with exactly: OK"`).
- Reasoning effort set to `low` (GPT-OSS reasoning token accounting); external tools disabled.
- `cloud_authorized` forced False outside CLOUD mode; `local_authorized` forced False in CLOUD and in SIMULATION.
- CLOUD mode requires `cloud_authorized=True` at construction, cloud allowlist pair, `resource_policy=None`, valid cloud bounds, credential present, and full pricing validation (nonnegative, tz-aware non-future nonblank URL).
- Credentials only via `Settings.groq_api_key` / `GROQ_API_KEY`, read only in the authorized cloud path; synthetic keys only in tests; no `.env` creation.
- Trusted pricing via versioned resource `pricing-snapshot.v1.json` loaded by `load_pricing_snapshot()`; CLI cannot supply arbitrary prices (price flags removed).
- Pre-execution estimated max cost recorded separately from post-execution cost (usage x verified price, source `estimated`).
- Evidence provenance: real success = `inference-verified` (provider-reported), MockTransport = `mock-verified`, simulation = `simulated`, dry-run/early rejection = `not-executed`, failed real attempt = `failed-real-attempt`.
- Exact HTTPS `api.groq.com`, exact endpoint, redirects disabled, env proxies disabled, sanitized errors.

## Trusted Pricing Snapshot

- Resource: `src/cortexroute/registry/resources/pricing-snapshot.v1.json`.
- Loader: `cortexroute.registry.pricing.load_pricing_snapshot()` with strict schema validation (Decimal, provider/model identity, currency, units, HTTPS source URL, tz-aware non-future verification date, evidence class, staleness).
- The committed entry for `groq/openai/gpt-oss-20b` carries verified prices ($0.075 in / $0.30 out per 1M) with `evidence_class: documentation-verified`; `is_usable` returns True. Historical `groq/llama-3.1-8b-instant` entry remains fail-closed (not-publicly-listed).

## Known Blockers for Real Groq Inference (to be resolved before separate authorization)

1. **Account entitlement**: a standard developer-plan API key must be confirmed to access `groq/openai/gpt-oss-20b` (account accessibility not yet verified, `account_accessible: false`).
2. **Rate limits**: developer-plan limits apply (30 RPM / 1K RPD / 8K TPM / 200K TPD) — sufficient for the single-request verification.
3. Historical `groq/llama-3.1-8b-instant` remains retired/Enterprise-only and is rejected by the cloud allowlist.

## Cloud CLI Usage (offline, fail-closed today)

```
python -m cortexroute.verification.cli --mode cloud --cloud-authorized --max-authorized-cost-usd 0.01
# -> verification_error=PolicyRejectionError (pricing unverified) until a trusted price is committed
```

Credential setup (future, user-side, temporary env var):
```
read -rs GROQ_API_KEY; export GROQ_API_KEY
# cleanup: unset GROQ_API_KEY
```

## Evidence Schema

- `execution_authorization`: `local_authorized` | `cloud_authorized` | `simulation` | `dry_run` | `not_authorized`.
- `evidence_classification`: `inference-verified` | `mock-verified` | `simulated` | `not-executed` | `failed-real-attempt`.
- `http_request_dispatched`: True only when a real request was dispatched; None when unknown.
- `estimated_max_cost`: pre-execution upper bound (separate from post-execution `cost`).
- Cloud record fields: `cloud_authorized`, `pricing_source_url`, `pricing_verified_at`, `estimated_max_cost`.

---

# Stage 3 Final Quality Gate

> **Status:** `[Validated - quality gate complete]` on 2026-12-01 (local/CI validation), with bounded real-inference evidence limited to previously authorized runs. No further real inference was performed.

## Provider verification matrix

| Provider / model | Status | Evidence class | Notes |
|---|---|---|---|
| Ollama `ollama/llama3.2:latest` | Inference-verified (local) | `inference-verified` (historical record; external service-log corroboration unavailable) | Successful controlled smoke check. Single observation, not a formal benchmark. |
| Groq `groq/openai/gpt-oss-20b` | Inference-verified (cloud) | `inference-verified` | Successful controlled smoke check with provider-reported usage. Cost recorded as estimated from usage × trusted pricing; not provider-reported billed cost. |
| Ollama `ollama/qwen3:8b` | Deferred | `not-executed` | Hardware/resource constraints; no weakening of resource limits. |
| Gemini `gemini/gemini-3.5-flash-lite` | Deferred | `not-executed` / fail-closed | Unresolved thinking-token cost bound; cloud execution remains fail-closed. |
| OpenRouter `openrouter/google/gemma-4-26b-a4b-it:free` | Failed real attempt | `failed-real-attempt` | Attempt 1 rejected pre-dispatch by internal adapter identity bug (`adapter_initialization_failed`). Bug fixed. Attempt 2 dispatched real request and failed with `rate_limiting`; run `verify-97649d9fd65143f19784173d4e87a136`. No automatic retry. |

## Corrections completed

- **Evidence provenance**: CLI-injected MockTransport execution is classified as `mock-verified`, not `inference-verified`. Production wiring coverage remains through real `cli.main()` + `MockTransport`.
- **Cost provenance**: post-execution usage×trusted-price costs are recorded as `source="estimated"` with `cost_evidence_source="estimated"`. Provider-reported usage is preserved separately. Unknown cost remains null. Zero published pricing does not establish billed cost.
- **Execution telemetry**: `http_request_dispatched` is `false` for confirmed no-dispatch, `true` when an HTTP response/status was observed, and `null` when dispatch/response status cannot be established. `response_received` is true for HTTP error responses and successful inference responses. Failed-request latency is preserved when measured. Sanitized HTTP status is recorded.
- **Provider timing**: Groq `usage.prompt_time`/`completion_time`/`total_time` are mapped to provider-reported prompt/completion/total timing fields; prompt processing is not classified as model-load time. Software latency remains separate.
- **Record schema**: bumped to `1.2` with optional `http_status_code` and `prompt_compliance` fields. Old records remain readable; historical evidence files unchanged.
- **Exact-ok compliance**: future verifications may record a safe boolean `prompt_compliance`; historical records are not retrospectively inferred.

## Remaining limitations

- No formal research benchmark claims; current successes are verification observations only.
- OpenRouter real-inference success not established.
- Gemini cloud inference deferred until thinking-token cost bound is resolved.
- Qwen 3 8B local inference deferred on hardware constraints.
- Cloud cost accounting is estimated from observed usage and trusted pricing; not provider billing.
- Groq/OpenRouter successful observations do not establish entitlement, quality, reliability, or routing suitability.
