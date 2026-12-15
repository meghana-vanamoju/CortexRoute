# Stage 4B.4 Local Verification Readiness (Engineering)

Status: engineering readiness + operational workflow artifact. Historical Llama 3B verification evidence and failed/uncertain pilot attempt are preserved separately; active cohort is the lightweight inventory below. This document does not authorize execution by itself.

## Active lightweight cohort (owner scope revision 2026-12-15)

- `ollama/qwen2.5:0.5b` (local Ollama, no API billing)
- `ollama/llama3.2:1b` (local Ollama, no API billing)
- `ollama/qwen2.5:1.5b` (local Ollama, no API billing)

Deferred (not deleted): `ollama/llama3.2:latest` (3B), `ollama/qwen3:8b`. Sequential execution only (`concurrency=1`). One model at a time. No parallel model load, no interference with other running projects/services.

Cloud providers remain fail-closed: Groq (financial bound unresolved), Gemini (deferred/financial bound unresolved), OpenRouter (availability deferred).

## Comparative methodology (local-only)

Record per observation: response text/ref, query intent/complexity, wall/transport latency, prompt/completion token usage (when reported), resource-min-available-RAM and max-swap-growth, failure/uncertainty class, served model identity, config hash.

Both models have no external API billing. Do **not** claim zero computational/electricity cost, measured energy savings, or cloud API cost savings from local-only evidence.

Verification requests are not measured pilot observations.

## Model-specific execution ceilings (code-enforced)

| Field | qwen2.5:0.5b | llama3.2:1b | qwen2.5:1.5b | (deferred) llama3.2:latest | (deferred) qwen3:8b |
|---|---:|---:|---:|---:|---:|
| Endpoint | `http://127.0.0.1:11434/api/generate` | same | same | same | same |
| max context (`num_ctx`) | <= 2048 | <= 2048 | <= 2048 | <= 2048 | <= 2048 |
| max output (`num_predict`) | <= 256 | <= 256 | <= 256 | <= 512 | <= 256 |
| timeout | <= 120s | <= 120s | <= 180s | <= 120s | <= 180s |
| min available RAM | >= 4096 MiB | >= 4096 MiB | >= 4096 MiB | >= 4096 MiB | >= 8192 MiB |
| max swap growth | <= 512 MiB | <= 512 MiB | <= 512 MiB | <= 512 MiB | <= 512 MiB |
| keep_alive | 0 | 0 | 0 | 0 | 0 |
| think | not sent | not sent | not sent | not sent | false (explicit) |

Safety ceilings are not pilot generation budgets.

## Proposed verification scopes (not authorized)

### Scope A — llama3.2:latest
- 1 request, 0 warmup, prompt: `Reply with the word OK only.`
- context 2048, output 32, timeout 120s, min RAM 4096 MiB, max swap growth 512 MiB, concurrency 1, keep_alive 0.
- Pin exact model digest at authorization time.

### Scope B — qwen3:8b (deferred; historical)
- 1 request, 0 warmup, prompt: `Reply with the word OK only.`
- context 2048, output 64, timeout 180s, min RAM 8192 MiB, max swap growth 512 MiB, concurrency 1, keep_alive 0, think=false.
- Not dispatched in current scope; prep evidence preserved.

### Scope C — lightweight cohort (active)
- Per model: 1 request, 0 warmup, prompt: `Reply with the word OK only.`
- context 2048, output 32, timeout 120s (180s for 1.5B), min RAM 4096 MiB, max swap growth 512 MiB, concurrency 1, keep_alive 0.
- Record actual memory/swap/latency/usage; run sequentially; recapture digest at authorization.

For both: approved private evidence root; manifest/binding/report/accounting SHA pins; runner code/config identity; anchored integrity acceptance; short expiry; stop on mismatch/timeout/resource pressure/uncertainty/missing usage.

## Exact supported workflow (programmatic/CLI; no active auth created)

1. Freeze/identify approved dataset refs and compute SHA256s (`sha256_file` / binding checksums).
2. Build `ExperimentManifest` (REAL mode, allowlisted model, limits, no retries/fallback).
3. Build `ExperimentInputBinding` for approved dataset/report and verify with `load_and_validate_bound_inputs`.
4. Build `AccountingPolicyBinding` from authorization fields; initialize ledger+integrity anchor in approved private evidence root.
5. Build `ResearchRealExecutionAuthorization` (exact hashes/root/digest/endpoint/model caps/expiry/operator confirmation token) — requires genuine owner approval; do not create without it.
6. Run offline preflight (`run_offline_preflight`) with the real manifest/binding/root/pricing/ledger refs as applicable; require `ok=True`.
7. Construct `RealEmpiricalRunner` with `OllamaControlledTransport()`, `allow_real_dispatch=True` (only after auth), runner identities, and approved evidence root.
8. Execute only after owner authorization is present and preconditions pass. Treat any uncertain state as blocking.

CLI wrapper (no dispatch in prepare/preflight): `scripts/research_verification.py`.

- Prepare (NO DISPATCH): `uv run python scripts/research_verification.py prepare --out-dir <dir> --experiment-id <id> --binding-id <id> --git-commit <sha> --dataset-version pilot-v1 --model-key ollama/llama3.2:latest --model-digest sha256:<64-hex-manifest-digest> --max-output-tokens 32 --timeout-seconds 120 --resource-policy-ref <ref> --frozen-pilot-queries <path> --frozen-pilot-annotations <path> [--frozen-pilot-provenance <path>] [--frozen-pilot-report <path>]`
- Preflight (NO DISPATCH; optional local read-only identity check): `uv run python scripts/research_verification.py preflight --manifest <dir>/manifest.json --binding <dir>/binding.json --dataset-dir <dir> --evidence-root <approved-private-root> [--authorization <auth.json>] [--model-key ollama/llama3.2:latest --expected-model-digest <64-hex>]`
- Init evidence (NO DISPATCH; requires real/test authorization artifact): `uv run python scripts/research_verification.py init-evidence --manifest <dir>/manifest.json --binding <dir>/binding.json --authorization <auth.json> --evidence-root <approved-private-root> --ledger <approved-private-root>/ledger.jsonl --anchor <approved-private-root>/ledger.anchor.json`
- Execute (FAIL-CLOSED; requires real owner-approved auth + explicit dispatch): `uv run python scripts/research_verification.py execute --manifest <dir>/manifest.json --binding <dir>/binding.json --authorization <owner-approved-real-auth.json> --dataset-dir <dir> --evidence-root <approved-private-root> --ledger <approved-private-root>/ledger.jsonl --anchor <approved-private-root>/ledger.anchor.json --runner-code-identity <id> --runner-config-identity <id> --allow-real-dispatch`

Identity check is read-only (`GET /api/tags`, no redirects, no env proxies) and compares the local manifest digest; it does not load models or run inference. CLI performs pre-dispatch and post-dispatch identity checks and fails if post-dispatch drift is detected. Served digest is not independently attested unless separately captured.

Evidence inspection (after authorized run): inspect `<evidence-root>/ledger.jsonl`, `<evidence-root>/ledger.anchor.json`, policy/integrity json files, and runner-produced observation/response records; confirm `execution_purpose=verification` and do not treat as empirical pilot evidence.

## Known limitations / blockers

- Runner-integration test matrix is not exhaustive (timeout/cancel/resource-pressure/uncertain/publish-failure/auth-mismatch matrix incomplete).
- Resource monitor uses configured min-available-RAM threshold as both admission and runtime floor; for qwen on 15GiB machines this may fail-closed during loading (safe, but may block verification). Do not lower without measured evidence.
- Comparative pilot generation budget (common output cap / truncation policy) not finalized; unequal safety ceilings (512 vs 256) may bias task completion and must be resolved before measured pilot.
- No actual model verification/inference evidence exists.
