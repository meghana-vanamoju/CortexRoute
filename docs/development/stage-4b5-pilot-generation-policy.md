# Stage 4B.5 fair pilot generation policy (frozen before measured pilot)

Status: **draft policy for owner-reviewed pilot execution**. This does not authorize execution by itself; execution requires standing-authorization runtime gates (validated manifest/binding/auth, identity/resource/integrity checks, explicit dispatch) to pass.

## Scope
- Applies to Stage 4B.5 measured pilot only (approved frozen pilot-v1, 24 queries x 2 eligible local models = 48 measured attempts).
- Verification runs are excluded (separate verification scope/purpose).
- No cloud providers, no paid API billing, no external spending.

## Models (eligible local pair)
- `ollama/llama3.2:latest` (provider model `llama3.2:latest`, manifest digest recaptured at authorization/dispatch; mismatch stops).
- `ollama/qwen3:8b` (provider model `qwen3:8b`, manifest digest recaptured at authorization/dispatch; mismatch stops).
- Endpoint: `http://127.0.0.1:11434/api/generate` only (local, no redirects/env proxies).

## Fairness / fixed controls
- Same prompt source: approved frozen pilot-v1 query text/annotation record (no mutation).
- Same request ordering: manifest-defined ordering; sequential execution; concurrency 1.
- Warmups: 0 unless separately specified and authorized by methodology; warmups never counted as measured observations.
- Retries/fallback: **none**. Uncertain/partial dispatch is not redispatched.
- Context: fixed per manifest (default 2048 unless a separately justified manifest sets otherwise; do not raise caps silently).
- Sampling/temperature: use provider/model default only when explicitly recorded in manifest; if set, same value across models unless a model requires a documented compatibility exception (must be recorded; no silent per-model tuning).
- Thinking: disabled/`false` where supported (Qwen `think=false`); not enabled for pilot fairness.
- Output budget (common cap within model safety ceilings): `max_output_tokens=256` for pilot requests (within Llama 512 / Qwen 256 safety ceilings). No silent truncation beyond declared cap; truncation/finish reason must be recorded.
- `keep_alive=0`.
- Resource limits: per-manifest RAM floor and max swap growth enforced; do not lower floors to force execution. Qwen floor 8192MiB remains a hard floor unless a separately reviewed defensible policy changes it.

## Evidence / accounting
- Durable reservation + dispatch intent before inference; immutable response/observation publication.
- Record actual usage/timing/resource/identity/digest checks, failures, and uncertainty.
- Verification evidence is not pilot evidence. Failed real attempts remain in denominators where applicable.
- Raw evidence stored under private `~/Documents/CortexRoute-evidence/` (owner-only perms); no secrets in repo/logs.

## Stop conditions
- Identity digest mismatch/ambiguity/missing model, hash/binding mismatch, auth expiry, resource breach, integrity/accounting failure, uncertainty/unsafe continuation, or missing validation/dispatch guard.
