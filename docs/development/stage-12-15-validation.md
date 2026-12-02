# Stages 12, 14, 15 — Benchmarking, Experimental Evaluation, Functional Validation

## Status
Implemented on `feature/benchmarking-validation` (simulation-only). Stage 4B empirical research remains pending. Stage 13 adaptive routing intentionally deferred.

## Stage 12 — Comparative benchmarking
- Module: `src/cortexroute/benchmarking/runner.py`, config: `configs/benchmarks/default.json`.
- Script: `scripts/run_benchmarks.py --use-fixtures --out docs/experiments/artifacts`.
- Compares fixed local (Ollama Llama 3.2), fixed cloud (Groq GPT-OSS 20B, simulated), rule-based, ML, multi-objective.
- Uses identical development queries and equivalent simulation conditions; reuses 24 synthetic research fixtures and 45 routing dev samples where appropriate.
- Outputs: per-query observations, strategy aggregation, model selection distributions, success/failure/fallback counts, avg/median/p95 latency, estimated total/avg cost, token usage, relative deltas vs fixed baseline, duration, JSON+CSV exports, evidence/provenance metadata.
- Simulated provider latency separated from software execution time where available; unknowns not converted to zero. No real-world cost savings/inference acceleration claims. No fabricated quality scores.

## Optimization preference investigation
- Preferences produce measurably different routing decisions: speed_optimized and balanced favor groq/openai/gpt-oss-20b; cost_optimized favors ollama/llama3.2:latest. Earlier '24 identical' report was a stale artifact; corrected to 0 identical / 24 different.

## Stage 14 — Experimental evaluation
Script: `scripts/run_experiments.py` (outputs `docs/experiments/stage-12-15-results.json`, `stage-12-15-summary.md`, artifacts).

- **EXP-1 Feature extraction:** 24 fixture queries, 8 intents, 3 complexity levels; actual feature distributions and representative examples.
- **EXP-2 Strategy comparison:** fixed/rule/ML/multi-objective over 24 fixtures, simulated; model selection, latency, estimated cost, success, fallback.
- **EXP-3 ML development evaluation:** Logistic Regression + Random Forest, identical stratified dev split (31/7/7), seed 42. Reports accuracy, macro precision/recall/F1, confusion matrix, class distribution, provenance. No test-set tuning. Synthetic rule-derived labels; not empirical routing accuracy. Split not group-aware by query group IDs.
- **EXP-4 Optimization preferences:** speed/cost/balanced over 24 fixtures; actual selection distributions and identical-vs-different decisions.
- **EXP-5 Failure resilience:** successful execution, retry followed by success, primary failure followed by successful fallback, retry exhaustion, fallback exhaustion, unavailable models, deadline exceeded, invalid provider response. Deterministic simulation-only injection.
- **EXP-6 Application performance:** feature extraction, routing, ML prediction, SQLite persistence, end-to-end simulated execution; warmup/measured iterations, hardware/env metadata, ms units. Local software time separated from simulated provider latency.
- **EXP-7 Historical real provider evidence:** Stage 3 smoke evidence only (Ollama success, Groq success, OpenRouter rate-limited, Gemini deferred, Qwen deferred). No new real requests; no aggregation into statistical distributions.

## Stage 15 — Functional/security/performance validation
- Functional: routing strategies, execution/retry/fallback recovery/exhaustion, API validation, SQLite persistence, history, analytics, benchmarks/exports, ML metadata, dashboard API integrations.
- Security/privacy: simulation-only default, unauthorized live-mode rejected, loopback default, bounded sizes, parameterized SQL, safe concurrency, sanitized errors, no raw prompt/response persistence, no credentials, no unsafe model artifact loading, no arbitrary code execution, no external provider calls in automated tests.
- Performance: ML training cached per seed in `RoutingEngine`; shared routing engine in app state; benchmark execution bounded.

## Reproduction
```bash
uv sync --locked --all-extras --dev
uv run python scripts/run_benchmarks.py --use-fixtures --out docs/experiments/artifacts
uv run python scripts/run_experiments.py
uv run pytest --cov=cortexroute --cov-branch --cov-report=term-missing -q
```

## Evidence boundaries
1. Measured local software performance (EXP-6).
2. Simulated provider performance (benchmarks/EXP-2/4/5).
3. Synthetic ML development evaluation (EXP-3).
4. Historical real inference smoke tests (EXP-7/Stage 3).
5. Uncompleted empirical research (Stage 4B).
