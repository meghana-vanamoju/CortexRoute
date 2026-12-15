# Stage 4B.5 fair pilot generation policy (frozen before measured pilot)

Status: **frozen generation/fairness policy v2.0 for the lightweight cohort** (owner scope revision 2026-12-15). It does not authorize execution by itself; every run still requires standing-authorization runtime gates (validated manifest/binding/auth, identity/resource/integrity checks, explicit dispatch) to pass.

## Scope
- Applies to Stage 4B.5 measured pilot only: approved frozen pilot-v1 (24 queries, unchanged) × eligible verified lightweight models = 24 × N measured attempts.
- Active lightweight cohort (owner-authorized, CPU-compatible): `ollama/qwen2.5:0.5b`, `ollama/llama3.2:1b`, `ollama/qwen2.5:1.5b`. Target all 3 if operational verification succeeds; continue with at least 2 verified models where feasible.
- Deferred (not deleted): `ollama/llama3.2:latest` (3B) and `ollama/qwen3:8b`. The failed 3B pilot attempt and its uncertain accounting state are historical evidence and are not redispatched or included in the lightweight cohort.
- Verification runs are excluded (separate verification scope/purpose).
- No cloud providers, no paid API billing, no external spending. No interference with the owner's other projects, browsers, development servers, OpenCode sessions, or MCP services.

## Eligible local models
| Model key | Provider model | Observed manifest digest (recapture at authorization; mismatch stops) | Quantization | License |
|---|---|---|---|---|
| `ollama/qwen2.5:0.5b` | `qwen2.5:0.5b` | `sha256:a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67` | Q4_K_M | Apache-2.0 |
| `ollama/llama3.2:1b` | `llama3.2:1b` | `sha256:baf6a787fdffd633537aa2eb51cfd54cb93ff08e28040095462bb63daf552878` | Q8_0 | Llama 3.2 Community License |
| `ollama/qwen2.5:1.5b` | `qwen2.5:1.5b` | `sha256:65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b` | Q4_K_M | Apache-2.0 |

Endpoint: `http://127.0.0.1:11434/api/generate` only (local, no redirects/env proxies). Digests above are observed 2026-12-15 metadata, not authority to skip recapture.

## Fairness / fixed controls (common across eligible models)
- Same prompt source: approved frozen pilot-v1 query text/annotation record (no mutation).
- Same request ordering: manifest-defined ordering; sequential execution; concurrency 1; only one model resident at a time.
- Warmups: 0 unless separately specified and authorized by methodology; warmups never counted as measured observations.
- Retries/fallback: **none**. Uncertain/partial dispatch is not redispatched.
- Context: `num_ctx=2048` common cap (within all model ceilings); do not raise silently.
- Sampling: temperature 0, top_p 1, seed fixed in manifest; no per-model silent tuning. Any compatibility exception must be recorded in the manifest before execution.
- Thinking: not enabled (`think=false` where the option exists); no model-specific reasoning mode for pilot fairness.
- Output budget: `max_output_tokens=256` common cap (within all lightweight model ceilings). No silent truncation beyond declared cap; truncation/finish reason must be recorded.
- `keep_alive=0`.
- Resource limits: RAM floor 4096MiB and max swap growth 512MiB enforced for all cohort models; do not lower floors to force execution. Timeout 120s for 0.5B/1B, 180s for 1.5B (defense-in-depth ceilings, not threshold weakening).
- Model residency: load/unload through controlled execution only; no parallel model load; no system/service changes.

## Evidence / accounting
- Durable reservation + dispatch intent before inference; immutable response/observation publication.
- Record actual usage/timing/resource/identity/digest checks, failures, and uncertainty; measure memory/swap growth per run.
- Verification evidence is not pilot evidence. Failed real attempts remain in denominators where applicable.
- Historical failed 3B pilot ledger/anchor/observation evidence remains preserved and untouched; no reset/bypass/redispatch.
- Raw evidence stored under private `~/Documents/CortexRoute-evidence/` (owner-only perms); no secrets in repo/logs.

## Stop conditions
- Identity digest mismatch/ambiguity/missing model, hash/binding mismatch, auth expiry, resource breach (including swap growth >512MiB), integrity/accounting failure, uncertainty/unsafe continuation, or missing validation/dispatch guard.
