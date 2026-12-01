# Stages 5–8 — Intelligent Routing Engine (Simulation/Development)

## Status
Implemented on `feature/intelligent-routing-engine` as an integrated simulation-only routing engine.
Stage 4B empirical collection remains **pending**; no empirical routing labels/accuracy are claimed.

## Stage 5 — Query feature extraction
- Module: `src/cortexroute/routing/features.py`
- Deterministic, pre-execution only. No reference answers, model responses, measured outcomes, manual labels, or held-out eval info.
- Features: character/word/sentence counts, average word length, question/math/programming/reasoning/instruction/language indicators, context length, estimated query complexity.
- Stable order/version: `FEATURE_VERSION=v1`, `FEATURE_ORDER` in `routing/types.py`.

## Stage 6 — Rule-based routing
- Module: `src/cortexroute/routing/rule_based.py`
- Interpretable baseline with intent detection, complexity, capability matching, availability, context constraints, cost/latency preference, explicit explanations.
- Strategies: fixed-model and rule-based.
- Initially prioritizes inference-verified models: `ollama/llama3.2:latest`, `groq/openai/gpt-oss-20b`. Neither assumed universally superior. Other registered models only in explicitly simulated scenarios and never presented as verified live options.

## Stage 7 — ML routing
- Module: `src/cortexroute/routing/ml.py`
- scikit-learn LogisticRegression (RandomForest comparison feasible in code path); reproducible seed; train/validation/test split; accuracy/precision/recall/F1/confusion matrix; versioned metadata; confidence; safe missing-artifact fallback to rule-based.
- Training data: `data/routing/routing-dev-synthetic-v1.json` and bundled `src/cortexroute/routing/resources/routing-dev-synthetic-v1.json`. Clearly labeled `synthetic_development_only_rule_derived`, `evidence_mode=simulated`, `empirical=false`.
- No fabricated empirical labels. No arbitrary untrusted serialized model artifact loading.

## Stage 8 — Multi-objective routing
- Module: `src/cortexroute/routing/multi_objective.py`
- Considers predicted suitability, complexity, capabilities, estimated latency/cost, availability, reliability evidence, user preference.
- Preferences: `speed_optimized`, `cost_optimized`, `balanced`.
- Capability/safety constraints before ranking. Unknown cost/latency/reliability handled explicitly; missing values never treated as zero. Synthetic metrics documented and separate from actual measurements.

## Demo
- CLI: `uv run cortexroute route --query "..." --preference balanced`
- Uses existing simulation execution infrastructure (`SimulationProvider`) and displays routing explanation + simulated result.
- Routing engine reusable by upcoming FastAPI/dashboard (`RoutingEngine`).

## Boundaries
- No real provider requests/API keys/paid inference. Simulation default preserved. General live execution disabled.
- No fabricated empirical results. Stage 4B pending.
