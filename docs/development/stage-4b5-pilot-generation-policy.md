# Stage 4B.5 fair pilot generation policy (frozen before measured pilot)

Status: **draft policy for pilot execution**. This does not authorize execution by itself; execution requires standing-authorization runtime gates (validated manifest/binding/auth, identity/resource/integrity checks, explicit dispatch) to pass.

## Scope
- Applies to Stage 4B.5 measured pilot only (approved frozen pilot-v1, 24 queries x 1 eligible local model = 24 measured attempts).
- Current scope (owner revision 2026-12-15): **Llama 3.2 only**. `qwen3:8b` is deferred due to available-hardware memory requirements (no dispatch/warmup/init; do not wait for RAM; do not lower memory safety thresholds; existing Qwen prep evidence preserved).
- Verification runs are excluded (separate verification scope/purpose).
- No cloud providers, no paid API billing, no external spending.

## Model (eligible local)
- `ollama/llama3.2:latest` (provider model `llama3.2:latest`, manifest digest recaptured at authorization/dispatch; mismatch stops).
- Endpoint: `http://127.0.0.1:11434/api/generate` only (local, no redirects/env proxies).

## Fairness / fixed controls
- Same prompt source: approved frozen pilot-v1 query text/annotation record (no mutation).
- Request ordering: manifest-defined ordering; sequential execution; concurrency 1.
- Warmups: 0 unless separately specified and authorized by methodology; warmups never counted as measured observations.
- Retries/fallback: **none**. Uncertain/partial dispatch is not redispatched.
- Context: fixed per manifest (default 2048 unless a separately justified manifest sets otherwise; do not raise caps silently).
- Sampling/temperature: use provider/model default only when explicitly recorded in manifest; if set, record value (no silent tuning).
- Thinking: not enabled for pilot fairness.
- Output budget (within model safety ceiling): `max_output_tokens=256` for pilot requests (within Llama 512 safety ceiling). No silent truncation beyond declared cap; truncation/finish reason must be recorded.
- `keep_alive=0`.
- Resource limits: per-manifest RAM floor and max swap growth enforced; do not lower floors to force execution. Llama floor 4096MiB.

## Evidence / accounting
- Durable reservation + dispatch intent before inference; immutable response/observation publication.
- Record actual usage/timing/resource/identity/digest checks, failures, and uncertainty.
- Verification evidence is not pilot evidence. Failed real attempts remain in denominators where applicable.
- Raw evidence stored under private `~/Documents/CortexRoute-evidence/` (owner-only perms); no secrets in repo/logs.

## Stop conditions
- Identity digest mismatch/ambiguity/missing model, hash/binding mismatch, auth expiry, resource breach, integrity/accounting failure, uncertainty/unsafe continuation, or missing validation/dispatch guard.
