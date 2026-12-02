# Stage 2 Development and Validation

> **Document type:** Reproducible development record for the Stage 2 project foundation.
>
> **Status:** `[Implemented]` and locally validated on 2026-11-29.
>
> **Scope boundary:** This document describes the application foundation only. It does not claim provider adapters, inference, a model registry, datasets, persistence, dashboards, ML training, live execution, or offline replay.

## Supported local environment

| Item | Required value |
|---|---|
| Python | 3.13.5 (`requires-python = ">=3.13.5,<3.14"`) |
| Project interpreter | Repository-local `.venv`; never the global interpreter |
| uv | 0.11.29 |
| Lockfile | `uv.lock`, synchronized with `--locked` |
| Bind address | Loopback only: `127.0.0.1`, `localhost`, or `::1` |

The host also has a uv-managed Python 3.14.6 installation. It must not be selected for this project. Local commands therefore use the explicit system interpreter `/usr/bin/python3.13` and set `UV_PYTHON_DOWNLOADS=never`. CI installs the pinned 3.13.5 interpreter explicitly.

## Create the isolated environment

Run from the repository root:

```bash
python3 --version
uv --version
UV_PYTHON_DOWNLOADS=never uv venv --python /usr/bin/python3.13 .venv
UV_PYTHON_DOWNLOADS=never uv sync --locked --python /usr/bin/python3.13
```

Observed values before synchronization:

```text
Python 3.13.5
uv 0.11.29 (x86_64-unknown-linux-gnu)
```

After synchronization, the interpreter reported:

```text
3.13.5
/home/meghana/Documents/CortexRoute/.venv/bin/python
/home/meghana/Documents/CortexRoute/.venv
/usr
enable_site False
```

`sys.prefix` was `/home/meghana/Documents/CortexRoute/.venv`, `sys.base_prefix` was `/usr`, and `system_site_packages` was `False`. No global package was installed, upgraded, or repaired. No `.env` file was created.

## Validation commands

Run these commands after every dependency or source change:

```bash
uv lock --check
UV_PYTHON_DOWNLOADS=never uv sync --locked --python /usr/bin/python3.13
uv run --locked python -c 'import sys; print(sys.version.split()[0]); print(sys.prefix)'
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked mypy src tests
uv run --locked pytest --cov=cortexroute --cov-report=term-missing --cov-report=xml
uv run --locked cortexroute --check
uv run --locked python -m cortexroute --check
uv pip check --python .venv/bin/python
uv audit --locked --output-format json
uv build
```

Observed Stage 2 results:

| Check | Result |
|---|---|
| `uv lock --check` | Resolved 34 packages; lock unchanged. |
| `uv pip check --python .venv/bin/python` | Checked 33 packages; all installed packages are compatible. |
| `ruff format --check .` | 35 files already formatted. |
| `ruff check .` | All checks passed. |
| `mypy src tests` | Success; no issues in 22 source files. |
| `pytest --cov=cortexroute --cov-report=term-missing --cov-report=xml` | 40 passed; total coverage 90%. |
| `cortexroute --check` | `127.0.0.1:8000`. |
| `python -m cortexroute --check` | `127.0.0.1:8000`. |
| `uv audit --locked --output-format json` | 33 packages audited; 0 vulnerabilities; 0 adverse statuses. |
| `uv build` | Wheel and source distribution built successfully. |

`uv audit` is experimental and emits an experimental-schema warning for JSON output. CI treats a non-auditable run as a failure. A valid report with serious, actionable `CRITICAL` or `HIGH` advisories stops for review; other valid findings are reported without being silently ignored.

## Resolved versions

The lockfile is authoritative. These versions were observed in the synchronized environment on 2026-11-29:

| Package | Version |
|---|---:|
| annotated-doc | 0.0.7 |
| annotated-types | 0.8.0 |
| anyio | 4.16.0 |
| ast-serialize | 0.13.1 |
| certifi | 2026.11.20 |
| click | 8.5.1 |
| cortexroute | 0.1.0 |
| coverage | 7.17.5 |
| fastapi | 0.165.0 |
| h11 | 0.16.0 |
| httpcore | 1.0.9 |
| httpx | 0.29.0 |
| idna | 3.20 |
| iniconfig | 2.3.1 |
| librt | 0.17.0 |
| mypy | 2.4.1 |
| mypy-extensions | 1.2.0 |
| opentelemetry-api | 1.45.2 |
| packaging | 26.4 |
| pathspec | 1.1.1 |
| pluggy | 1.7.0 |
| pydantic | 2.14.4 |
| pydantic-core | 2.50.5 |
| pydantic-settings | 2.16.3 |
| pygments | 2.21.0 |
| pytest | 9.2.0 |
| pytest-cov | 7.1.0 |
| python-dotenv | 1.2.4 |
| ruff | 0.17.6 |
| starlette | 1.10.0 |
| typing-extensions | 4.16.0 |
| typing-inspection | 0.4.5 |
| uvicorn | 0.55.0 |

## Compatibility findings

1. All declared runtime and development dependencies resolve under Python 3.13.5 in the isolated environment.
2. `pydantic-settings 2.16.3` has no `dotenv` extra. `python-dotenv 1.2.4` is a core dependency and is present through that dependency; the project does not request a nonexistent `[dotenv]` extra.
3. The global NumPy/SciPy conflict (`numpy 2.5.2` versus `scipy 1.15.3` requiring `numpy<2.5`) is untouched. Neither NumPy nor SciPy is in the project environment; SciPy remains optional and deferred.
4. NumPy, SciPy, pandas, scikit-learn, Streamlit, Plotly, SQLAlchemy, Groq, Ollama, and OpenAI packages are absent from the project environment. HTTPX is development-only until provider adapters are authorized in Stage 3.
5. The CI workflow initially failed because `setup-uv` set `UV_PYTHON=3.13.5` without installing that interpreter. It now runs `uv python install 3.13.5` before verification. The subsequent CI run completed successfully.
6. GitHub Actions annotates that its pinned actions target Node.js 20, which is deprecated. This is an infrastructure warning, not a project dependency conflict.

## Application surface

The supported entry point is:

```bash
uv run --locked cortexroute
# equivalently
uv run --locked python -m cortexroute
```

It validates settings, enforces loopback binding, and starts Uvicorn with the application factory, no Uvicorn access log, and no replacement logging configuration. Use `--check` to validate and print the bind address without starting a server.

Starting `uvicorn` directly with a different `--host` bypasses the project entry point and is outside the supported safe startup path. `API_HOST` must be loopback; non-loopback values are rejected before startup.

`GET /health` reports only application configuration state:

```json
{
  "status": "ok",
  "service": "cortexroute",
  "version": "0.1.0",
  "environment": "dev",
  "execution_mode": "simulation",
  "adaptive_routing_enabled": false,
  "raw_io_logging_enabled": false,
  "pii_redaction_enabled": true,
  "checks": {"configuration": "ok"}
}
```

The response includes an `X-Request-ID` header. It does not report provider, credential, model, dataset, or inference readiness.

Validation, HTTP, and unexpected errors use the same envelope:

```json
{
  "error": {
    "code": "internal_error",
    "message": "Internal server error.",
    "request_id": "failure.42"
  }
}
```

The original status code and relevant protocol headers, such as `Allow` on HTTP 405, are preserved. Request IDs are bounded to `[A-Za-z0-9._-]{1,64}` or regenerated; invalid inbound values are never echoed.

## Configuration and logging safety

- All variable names from the baseline `.env.example` are preserved. Values are parsed as typed fields with `SecretStr` for provider keys.
- Only `simulation` execution is accepted. `offline_replay` and `live` are rejected. Adaptive routing and raw prompt/response logging are rejected, and PII redaction cannot be disabled.
- Configuration errors include field names and issue codes only; submitted values and raw Pydantic error text are not exposed.
- Structured logging uses an allowlist of events and fields. Request bodies, query strings, authorization headers, full settings, exception text, and tracebacks are not emitted by application code.
- Logging configuration is idempotent, and the request-ID `ContextVar` is reset in `finally` after every HTTP request.
- `random_seed` and `dataset_seed` are typed settings only. No random-number service or seed application is initialized in Stage 2.

## Stage 2 file surface

```text
.github/workflows/ci.yml
pyproject.toml
uv.lock
src/cortexroute/
├── __init__.py
├── __main__.py
├── py.typed
├── api/
│   ├── __init__.py
│   ├── app.py
│   ├── context.py
│   ├── errors.py
│   ├── health.py
│   └── middleware.py
├── config/
│   ├── __init__.py
│   └── settings.py
└── logging/
    ├── __init__.py
    └── configure.py
tests/
├── conftest.py
├── integration/
│   ├── test_errors.py
│   ├── test_health.py
│   ├── test_lifespan.py
│   ├── test_request_id.py
│   └── test_safety.py
└── unit/
    ├── test_entrypoint.py
    ├── test_environment.py
    ├── test_logging.py
    └── test_settings.py
```

Generated `.venv`, caches, `coverage.xml`, `.coverage`, and `dist/` artifacts are ignored and are not part of the source surface.
