# Stage 3A Development and Validation

> **Document type:** Engineering implementation and validation record for Stage 3A.
>
> **Status:** `[Design Record]`; implementation results are added after each accepted commit.
>
> **Scope boundary:** Stage 3A covers the versioned model registry, provider-neutral contracts, deterministic simulation, mock-tested HTTPX adapters, internal-only execution, bounded in-memory telemetry, and associated documentation. It does not cover real inference, offline replay, live execution, intelligent routing, ML training, datasets, persistence, dashboards, or academic reporting.

## Baseline

| Item | Required value |
|---|---|
| Branch | `feature/model-registry-providers` |
| Baseline commit | `c15d15162321587f484ca636c5d4b3accdbf5214` |
| Python | `3.13.5` |
| uv | `0.11.29` |
| Environment | Repository-local `.venv`, isolated from global site packages |
| Execution mode | `simulation` only |
| Protected files | `.env.example` and the five README Mermaid diagrams remain byte-identical to the baseline commit |

## Stage 3A components

The intended component boundaries are:

```text
src/cortexroute/
├── domain/
├── providers/
├── execution/
└── telemetry/

configs/registries/
```

Registry and provider metadata are versioned JSON resources. Runtime loading uses packaged resources or an explicitly validated path and does not depend on the current working directory.

## Evidence status

Stage 3A records four distinct provider states:

- `[Mock-Verified]`: adapter contract tested with HTTPX `MockTransport`.
- `[Locally Observed]`: local service or installed model metadata observed read-only.
- `[Catalog-Listed]`: model identifier appeared in an official catalog at the recorded retrieval date.
- `[Live-Verified]`: reserved for Stage 3B and not used in Stage 3A.

Account entitlement, successful inference, confirmed quota, and confirmed billed price remain `[Unverified]` in Stage 3A.

## Provider contracts

Provider adapters are injectable asynchronous HTTPX-based implementations behind a provider-neutral interface. They expose normalized text responses, token usage, capabilities, provider-reported identifiers where available, and sanitized failures. They do not expose raw provider objects.

Real adapters are implemented and mock-tested but are not constructed by the supported runtime factory while simulation mode is active.

## Simulation

Simulation is deterministic from a request, seed, and configuration. It uses stable hashing or local seeded generation, never Python's randomized built-in `hash()` and never global random state. Synthetic latency, token counts, and cost values are labelled simulated and are not empirical inference measurements.

## Execution and telemetry

The internal execution manager resolves explicit model keys through the registry, validates requests, enforces simulation-only execution and output bounds, applies bounded concurrency and timeout, and performs exactly one provider invocation. Retry and cross-model fallback orchestration are deferred.

Telemetry is bounded and in-memory. It records execution metadata and evidence source but never raw prompts, completions, prompt hashes, or raw provider payloads. Telemetry failures must not obscure execution outcomes or expose sensitive content.

## Validation commands

The final Stage 3A record will report results from these commands:

```bash
uv lock --check
UV_PYTHON_DOWNLOADS=never uv sync --locked --python /usr/bin/python3.13
uv run --locked python -c 'import sys; print(sys.version.split()[0]); print(sys.prefix); print(sys.base_prefix)'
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

Protected-file checks compare against the fixed baseline commit:

```bash
git diff --exit-code c15d15162321587f484ca636c5d4b3accdbf5214 -- .env.example
```

README Mermaid blocks are compared by extracting fenced `mermaid` blocks from the baseline `README.md` and the working tree copy.

## Results

Implementation results, test counts, coverage, commit hashes, push status, and CI status are appended after the final validation commit.
