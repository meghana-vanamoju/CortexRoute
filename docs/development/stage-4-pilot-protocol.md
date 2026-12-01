# Stage 4 Pilot Experiment Protocol

## Pre-conditions
- Stage 4A offline infrastructure validated.
- Researcher-approved query set and provenance.
- Explicit experiment authorization and safety review.
- External evidence storage approved.

## Pilot scope
- 30 queries stratified across 8 intents and 3 complexities.
- Models: `ollama/llama3.2:latest`, `groq/openai/gpt-oss-20b` only.
- 1 baseline repetition; optional second repetition only with approval.
- Simulation/mock harness validation before any real authorization.

## Controls
- Fixed prompt template/decoding/bounds/config hash.
- Sequential local Ollama; bounded cloud concurrency (default 1).
- No retries/fallback. Record failures and rate limits.
- Record warm/cold policy and model digest/revision when available.

## Stop conditions
Budget exhausted, timeout/rate-limit/failure threshold, resource pressure, manual abort.
Preserve uncertain attempts; do not auto-repeat.

## Outputs
Execution observations, quality assessments, validation report, pilot analysis. No empirical claims beyond observed scope.
