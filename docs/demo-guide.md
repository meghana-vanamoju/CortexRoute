# CortexRoute Demo Guide

## Startup
```bash
uv sync --locked --all-extras --dev
uv run uvicorn cortexroute.api.app:create_app --factory --host 127.0.0.1 --port 8000
uv run streamlit run src/cortexroute/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```
Backend: http://127.0.0.1:8000 (Swagger: /docs). Dashboard: http://127.0.0.1:8501.

## Dashboard pages (7)
1. **Overview** — total/success/success rate/avg latency/est. cost, model usage pie, strategy bar, recent activity, health.
2. **AI Playground** — query input, strategy/fixed-model/preference, execute, simulated response, latency/cost/tokens, routing explanation, fallback history.
3. **Routing Inspector** — extracted features, candidate/exclusion/scores, ML prediction/confidence, final explanation.
4. **Model Registry** — providers/models, capabilities, context limits, availability, pricing, evidence/verification status.
5. **Benchmark Lab** — bounded simulation comparison (fixed_local, fixed_cloud, rule_based, ml, multi_objective), latency/cost/success/fallbacks, artifact download.
6. **Analytics** — latency/cost distributions, model/strategy frequency, ML dev metrics/confusion matrix.
7. **Request History** — paginated/filterable history, request details, attempts, fallback events, sanitized errors.

## Example queries
- General knowledge: "What is the capital of France?"
- Programming: "Write a Python function to reverse a string"
- Mathematical reasoning: "What is 17 * 6?"
- Complex reasoning: "Compare REST and GraphQL trade-offs for a mobile app"
- Fixed-model routing: select "fixed" strategy, choose model
- Rule-based routing: select "rule_based" strategy
- ML routing: select "ml" strategy
- Multi-objective routing: select "multi_objective" strategy
- Retry/fallback: use optional simulated failure "timeout" in Playground
- Benchmark comparison: Benchmark Lab with 2-10 queries
- Analytics/history: Analytics and Request History pages

## Theme
Sidebar toggle switches light/dark; persisted via ?theme= query param.
