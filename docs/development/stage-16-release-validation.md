# Stage 16 — Release Validation

## Status
Completed on `release/v1.0.0`. Final quality gate for v1.0.0 MVP.

## Validation cycle
- `uv sync --locked --all-extras --dev`: pass
- `uv run ruff format --check .`: pass
- `uv run ruff check .`: pass
- `uv run mypy src tests`: pass (141 source files)
- `uv run pytest --cov=cortexroute --cov-branch --cov-report=term-missing --cov-report=xml -q`: 573 passed, 1 warning, 79% coverage
- `uv lock --check`: pass
- `uv build`: pass
- `uv audit --locked`: 0 vulnerabilities (64 packages)
- `git diff --check`: pass
- Benchmark reproduction: pass (5 configurations)
- Experiment reproduction: pass (7 experiments)

## Benchmark fix
- Root cause: single FIXED strategy using only local model → 4 rows instead of 5
- Fix: runner and API now run FIXED twice (fixed_local + fixed_cloud) with distinct IDs
- Backward compat: single fixed_model defaults to fixed_local or fixed_cloud based on model name
- All 5 configurations verified with identical queries

## Preference investigation
- Preferences produce different decisions (speed→groq, cost→ollama, balanced→mostly groq)
- Earlier "24 identical" was stale artifact; corrected to 0 identical / 24 different
- No implementation defect found

## Version consistency
- pyproject.toml: 1.0.0
- src/cortexroute/__init__.py: 1.0.0
- uv.lock: 1.0.0
- Health endpoint and dashboard display from __version__

## Security verification
- Simulation-only default, live mode rejected
- Loopback-only binding
- Parameterized SQL, bounded inputs, sanitized errors
- No raw prompt/response persistence
- No credentials tracked
- No unsafe HTML interpolation
- No unsafe model artifact loading
- Zero known vulnerabilities

## Limitations
- CI does not auto-trigger on release branches (workflow filter: main, develop, feature/**)
- No browser visual QA in CLI environment
- Stage 4B empirical research pending
- Stage 13 adaptive routing deferred
