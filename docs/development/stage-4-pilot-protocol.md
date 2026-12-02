# Stage 4 Pilot Experiment Protocol (Stage 4B.1 Updated)

## Status
Planning/implementation protocol. **No real provider inference is authorized by this document.** Real research execution requires separate explicit authorization.

## Approved pilot design (planning)
- **Dataset:** 24 original human-authored queries, 8 existing intent categories x 3 complexity levels (1 query per cell). 24-query pilot is a feasibility dataset, not sufficient final ML training data.
- **Expanded target:** 240 queries, subject to pilot acceptance.
- **Initial candidate models (subject to future feasibility verification):** `ollama/llama3.2:latest`, `groq/openai/gpt-oss-20b`.
- **Planned evaluation requests:** 24 queries x 2 models x 1 baseline repetition = 48 evaluation requests.
- **Warm-up requests:** Up to 2 separately approved warm-up requests total (or as explicitly authorized) may be used for warm/cold handling; warm-ups remain within experiment authorization and budget accounting even when excluded from evaluation metrics.
- **Repetitions:** 1 baseline repetition; optional second repetition only with explicit approval.

## Pre-conditions
- Stage 4A offline infrastructure validated.
- Researcher-approved human-authored query set and provenance (synthetic fixtures are not research data).
- Explicit experiment authorization and safety review.
- External evidence storage approved and validated.
- Conservative cost bound resolved (Groq unresolved blocker documented).
- Provider/model feasibility reverified at execution time.

## Controls
- Fixed prompt template/decoding/bounds/config hash.
- Sequential local Ollama; bounded cloud concurrency (default 1).
- No retries/fallback. Record failures and rate limits.
- Record warm/cold policy and model digest/revision when available.
- Pre-dispatch reservation and append-only observation ledger.
- Uncertain attempts preserved; no auto-repeat.

## Human assessment
- Blinded review. Response content may reveal model identity; perfect blinding cannot be guaranteed.
- Single-evaluator limitations must be explicitly documented.
- Automated scores are not human assessments. Missing quality scores are not silently imputed.

## Stop conditions
Budget exhausted, timeout/rate-limit/failure threshold, resource pressure, sensitive-data risk, manual abort. Preserve uncertain attempts.

## Outputs
Execution observations, quality assessments, validation report, pilot analysis. No empirical claims beyond observed scope. Single-repetition pilot results do not establish production reliability.
