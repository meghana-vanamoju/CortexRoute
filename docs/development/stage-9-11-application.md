# Stages 9–11 — Application Integration (Simulation MVP)

## Status
Implemented on `feature/application-integration` as a local simulation-only MVP. Stage 4B empirical research remains pending.

## Stage 9 — Execution and fallback
- `src/cortexroute/execution/service.py`: `RoutingExecutionService` integrates `RoutingEngine` with simulation execution.
- Pipeline: query -> feature extraction/routing decision -> selected model execution -> bounded retries/fallbacks.
- Bounded retries for retryable failures (`timeout`, `rate_limited`, `unknown_provider_error`).
- Max 2 fallback attempts, capability-aware eligible-candidate ordering, repeated failed candidate prevention.
- Overall request deadline, timeout/cancellation handling, request correlation IDs, attempt-level telemetry, response normalization, status/failure explanations, fallback history.
- Deterministic simulated failure scenarios via `simulated_failure` (simulation only).

## Stage 10A — SQLite persistence
- `src/cortexroute/storage/db.py`: stdlib `sqlite3`, WAL, foreign keys, busy timeout, schema versioning (`schema_meta`).
- Stores sanitized metadata only: request IDs/timestamps, routing strategy/preference, selected model/provider, feature/decision summaries, execution mode/evidence, attempts/fallback events, status, token usage, latency, estimated cost, sanitized error codes, benchmark summaries.
- No raw prompts/responses/credentials/query hashes. Gitignored runtime DB: `data/runtime/cortexroute.db`.

## Stage 10B — FastAPI backend
- `src/cortexroute/api/app.py`, `routes.py`. Loopback default, simulation-only enforcement, request ID middleware, typed validation.
- Endpoints: `/health`, `/api/v1/models`, `/api/v1/route`, `/api/v1/execute`, `/api/v1/history`, `/api/v1/history/{request_id}`, `/api/v1/analytics/summary`, `/api/v1/analytics/models`, `/api/v1/analytics/strategies`, `/api/v1/benchmarks/run`, `/api/v1/benchmarks/results`, `/api/v1/ml/status`.

## Stage 11 — Streamlit dashboard
- `src/cortexroute/dashboard/app.py` + `api_client.py` typed reusable client. No duplicated routing/ML logic.
- Pages: Overview, AI Playground, Routing Inspector, Model Registry, Benchmark Lab, Analytics, Request History.
- Simulation/development-only indicators visible; no fabricated empirical claims.

## Startup
```bash
uv sync --locked --all-extras --dev
uv run uvicorn cortexroute.api.app:create_app --factory --host 127.0.0.1 --port 8000
uv run streamlit run src/cortexroute/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```
Or `./scripts/start_backend.sh` and `./scripts/start_dashboard.sh`.

## Limitations
- Simulation-only; no real provider requests/API keys/paid inference.
- Stage 4B empirical research pending. ML metrics are synthetic dev-only, small test set, not group-aware split.
- No adaptive routing/contextual bandits. No cloud deployment.
