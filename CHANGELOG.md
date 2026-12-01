# Changelog

## v1.0.0 (2026-12-01)

### Added
- CortexRoute MVP: intelligent model routing with simulation-only execution
- Query feature extraction (deterministic, pre-execution, versioned)
- Fixed-model, rule-based, ML (Logistic Regression), and multi-objective routing strategies
- Multi-objective optimization with speed/cost/balanced preferences
- Execution engine with bounded retries and model fallback
- SQLite persistence (privacy-safe, parameterized queries, schema versioning)
- FastAPI backend with 12 typed endpoints and Swagger docs
- Streamlit dashboard with 7 pages (Overview, AI Playground, Routing Inspector, Model Registry, Benchmark Lab, Analytics, Request History)
- Comparative benchmarking (5 configurations: fixed_local, fixed_cloud, rule_based, ml, multi_objective)
- 7 development experiments with JSON/CSV artifacts
- Regression tests for theme tokens, contrast, routing explanation, benchmark runner

### Security
- Simulation-only default execution; live mode rejected
- Loopback-only binding by default
- Parameterized SQL, bounded inputs, sanitized errors
- No raw prompt/response persistence, no credentials tracked
- Zero known vulnerabilities (64 packages audited)

### Known limitations
- Stage 4B empirical research pending
- ML results synthetic/dev-only (45 samples, 7-sample test set, non-group-aware split)
- General live execution disabled
- Stage 13 adaptive routing deferred
- No full WCAG compliance claimed
