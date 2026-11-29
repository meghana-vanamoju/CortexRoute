# ADR 0004 — Stage 2 Foundation Tooling and Application Boundary

> **Status:** `[Accepted]` and `[Implemented]` in Stage 2 on 2026-11-29.
>
> **Evidence:** [Stage 2 development record](../development/README.md), `pyproject.toml`, `uv.lock`, and [CI workflow](../../.github/workflows/ci.yml).
>
> **Supersedes:** the pending Stage 2 verification items in [ADR 0001](0001-dependency-management.md).

## Context

Stage 1 established Python 3.13.5 as a provisional baseline and required an isolated, reproducible environment before implementation. The global interpreter contains a NumPy/SciPy version conflict and must not be modified. A uv-managed Python 3.14.6 interpreter is also present and must not be selected accidentally.

Stage 2 needed a minimal application foundation while preserving the research boundary: no provider calls, no model or dataset downloads, no persistence, no dashboard, no adaptive routing, and no academic report. PyPI metadata checked on 2026-11-29 showed that `pydantic-settings 2.16.3` has no `dotenv` extra and that `python-dotenv` is a core dependency.

## Decision

1. Use Hatchling with a `src/cortexroute` package layout and a typed `py.typed` marker.
2. Restrict the project to `requires-python = ">=3.13.5,<3.14"`. Local commands use `/usr/bin/python3.13` explicitly with `UV_PYTHON_DOWNLOADS=never`; CI installs pinned Python 3.13.5 before verification.
3. Track `pyproject.toml` and `uv.lock`. All synchronization and execution use `--locked`; no generated environment or build artifact is tracked.
4. Declare runtime dependencies only for FastAPI, Uvicorn, Pydantic, and pydantic-settings. Keep HTTPX in the development group until Stage 3 provider adapters are authorized. Do not add ML, persistence, provider SDK, or dashboard dependencies.
5. Preserve every `.env.example` variable name and default through typed settings. Use `SecretStr` for provider keys, sanitize configuration errors, accept only `simulation` execution, reject adaptive routing and raw I/O logging, require PII redaction, and enforce loopback binding.
6. Use the standard library for structured logging. Allowlist events and fields, redact free-form diagnostic text, make logging initialization idempotent, and never log request bodies, query strings, authorization headers, full settings, exception text, or tracebacks from application code.
7. Build the application through a factory with a side-effect-free lifespan, an allowlisted `/health` endpoint, and consistent generic error envelopes for validation errors, HTTP errors including 404 and 405, and unexpected exceptions. Propagate bounded request IDs into logs and errors.
8. Validate with Ruff, strict mypy, pytest with coverage, `uv pip check`, `uv audit`, and `uv build`. Run the same checks in GitHub Actions with `contents: read`, pinned actions, pinned Python and uv, and no credentials or paid services.
9. Treat `uv audit` as report-only for non-actionable findings. Fail on an unauditable run and stop for review on serious actionable `CRITICAL` or `HIGH` advisories.

## Consequences

Positive:

- The local and CI environments resolve the same lockfile under Python 3.13.5.
- The global NumPy/SciPy conflict remains isolated and untouched.
- The application can be exercised without credentials, network access, provider readiness, or generated artifacts.
- Errors and logs have a consistent, bounded, value-free shape suitable for later telemetry work.
- The repository retains a clear boundary between the implemented foundation and deferred research components.

Negative or open:

- `offline_replay` and `live` are explicitly rejected until their execution paths are implemented and approved.
- HTTPX is present only for tests; no provider adapter exists.
- No registry, model, dataset, feature, routing, execution telemetry, persistence, dashboard, or benchmark implementation exists.
- `uv audit` is experimental, and its JSON schema may change.
- Pinned GitHub Actions currently produce a Node.js 20 deprecation annotation.

## Alternatives rejected

- Global Python modification or repair.
- Selecting the available Python 3.14.6 interpreter.
- A `[dotenv]` extra for pydantic-settings.
- Adding NumPy, SciPy, Streamlit, provider SDKs, SQLAlchemy, or dashboard packages before they are required.
- Allowing non-loopback binding through a direct Uvicorn invocation.
- Logging raw prompts, responses, query strings, auth headers, settings, exceptions, or tracebacks.
- Silently ignoring dependency advisories.

## Verification criteria

The decision is verified when:

```bash
uv lock --check
UV_PYTHON_DOWNLOADS=never uv sync --locked --python /usr/bin/python3.13
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked mypy src tests
uv run --locked pytest --cov=cortexroute --cov-report=term-missing --cov-report=xml
uv run --locked cortexroute --check
uv pip check --python .venv/bin/python
uv audit --locked --output-format json
uv build
```

Observed Stage 2 result: lock unchanged, environment isolated on Python 3.13.5, format and lint clean, strict mypy clean, 40 tests passing with 90% coverage, loopback check output `127.0.0.1:8000`, all installed packages compatible, 0 audit vulnerabilities and 0 adverse statuses, and successful wheel/sdist build. The CI workflow completed successfully after adding the explicit pinned-Python installation step.
