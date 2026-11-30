# Stage 3A Development and Validation

> **Document type:** Engineering implementation and validation record for Stage 3A.
>
> **Status:** `[Validated]`; all Stage 3A implementation commits were locally validated and pushed.
>
> **Scope boundary:** Stage 3A covers the versioned model registry, provider-neutral contracts, deterministic simulation, mock-tested HTTPX adapters, an internal-only execution manager, bounded in-memory telemetry, and associated documentation. It does not cover real inference, offline replay, live execution, intelligent routing, ML training, datasets, persistence, dashboards, or academic reporting.

## Baseline

| Item | Required value | Observed value |
|---|---|---|
| Branch | `feature/model-registry-providers` | `feature/model-registry-providers` |
| Baseline commit | `c15d15162321587f484ca636c5d4b3accdbf5214` | `c15d15162321587f484ca636c5d4b3accdbf5214` |
| Python | `3.13.5` | `3.13.5` |
| uv | `0.11.29` | `0.11.29` |
| Environment | Repository-local `.venv`, isolated from global site packages | `.venv`, `base_prefix=/usr`, `ENABLE_USER_SITE=False` |
| Execution mode | `simulation` only | `simulation` only |
| Protected files | `.env.example` and the five README Mermaid diagrams remain byte-identical to the baseline commit | Verified identical |

## Stage 3A components

The implemented component boundaries are:

```text
src/cortexroute/
├── domain/
├── providers/
├── execution/
├── registry/
└── telemetry/

configs/registries/
```

Registry and provider metadata are versioned JSON resources. Runtime loading uses packaged resources or an explicitly validated absolute path and does not depend on the current working directory.

## Evidence status

Stage 3A records four distinct provider states:

- `[Mock-Verified]`: adapter contract tested with HTTPX `MockTransport`.
- `[Locally Observed]`: local service or installed model metadata observed read-only.
- `[Catalog-Listed]`: model identifier appeared in an official catalog at the recorded retrieval date.
- `[Live-Verified]`: reserved for Stage 3B and not used in Stage 3A.

Account entitlement, successful inference, confirmed quota, and confirmed billed price remain `[Unverified]` in Stage 3A. The `429` responses tested for Gemini and OpenAI-compatible providers are classified as rate limiting; they are not evidence of confirmed quota exhaustion.

## Provider contracts

Provider adapters are injectable asynchronous HTTPX-based implementations behind a provider-neutral interface. They expose normalized text responses, token usage, capabilities, provider-reported identifiers where available, and sanitized failures. They do not expose raw provider objects.

Real adapters are implemented and mock-tested but are not constructed by the supported runtime factory while simulation mode is active. The factory only builds `SimulationProvider`; real adapters remain blocked even if a builder is registered. No provider SDK, model download, dataset, database, or dashboard dependency was added.

## Simulation

Simulation is deterministic from a request, seed, and configuration. It uses SHA-256 over canonical values, never Python's randomized built-in `hash()` and never global random state. Synthetic latency, token counts, and cost values are labelled simulated and are not empirical inference measurements.

## Execution and telemetry

The internal execution manager resolves explicit model keys through the registry, validates requests, enforces simulation-only execution and output bounds, applies bounded concurrency and timeout, and performs exactly one provider invocation. Retry and cross-model fallback orchestration are deferred; retryability is retained as metadata only. No FastAPI execution endpoint was added.

Request input ceilings are checked with a conservative character-count ceiling, not an exact or estimated token count. Output ceilings are checked against the request, configured ceiling, declared model capability, and normalized response token count when that optional count is present.

Budget enforcement is explicitly non-production:

- Cost is represented as `Decimal`; unknown or unavailable cost remains `None`, never zero.
- Only a synthetic cost already labelled `simulation` is eligible for the per-request ceiling check.
- The daily ceiling is not enforced because Stage 3A has no persistence or cross-process accounting.
- No catalog prices, free-tier assumptions, entitlement claims, confirmed quotas, or measured prices are used.

Telemetry is bounded and in-memory. It records allowlisted execution metadata and evidence source but never raw prompts, completions, prompt-derived simulation request IDs, prompt hashes, or raw provider payloads. Telemetry and adapter cleanup failures never obscure an execution outcome.

## Validation commands and results

Final local validation was run from the repository root with `UV_PYTHON_DOWNLOADS=never` where applicable.

| Check | Result |
|---|---|
| `uv lock --check` | Passed; 34 packages resolved |
| `UV_PYTHON_DOWNLOADS=never uv sync --locked --python /usr/bin/python3.13` | Passed; 33 packages checked |
| `uv run --locked python -c 'import sys, site; ...'` | `3.13.5`, `.venv`, `/usr`, `ENABLE_USER_SITE=False` |
| `uv run --locked ruff format --check .` | Passed; 75 files already formatted |
| `uv run --locked ruff check .` | Passed |
| `uv run --locked mypy src tests` | Passed; 60 source files |
| `uv run --locked pytest --cov=cortexroute --cov-report=term-missing --cov-report=xml` | 354 passed; 91% total coverage |
| `uv run --locked cortexroute --check` | Passed; `127.0.0.1:8000` |
| `uv run --locked python -m cortexroute --check` | Passed; `127.0.0.1:8000` |
| `uv pip check --python .venv/bin/python` | Passed; 33 packages compatible |
| `uv audit --locked --output-format json` | 33 audited packages; 0 vulnerabilities; 0 adverse statuses |
| `uv build` | Built `cortexroute-0.1.0.tar.gz` and `cortexroute-0.1.0-py3-none-any.whl` |
| Packaged registry resources in wheel | Both `model-registry.v1.json` and `provider-metadata.v1.json` present |
| `.env.example` byte comparison to baseline | Identical |
| README Mermaid blocks versus baseline | 5/5 identical |

Coverage of newly added Stage 3A modules: `execution/manager.py` 96%, `execution/policy.py` 92%, `providers/gemini.py` 93%, `providers/groq.py` 89%, `providers/openrouter.py` 85%, and `providers/factory.py` 74%. The lower factory coverage reflects deliberate blocked live-adapter branches that are not activated in Stage 3A.

## Pushed implementation commits

| Commit | Description |
|---|---|
| `f8705a6c53ae26051f0f2dfec94f97fadcb70633` | `docs: add stage 3 evidence and design record` |
| `ceaef78c73ec20d399f381b4c7969ee9ae45d307` | `chore: promote httpx to runtime dependency` |
| `ae2dead9a687a022b2fb2bd63abbab16098e677c` | `feat: add provider-neutral execution contracts` |
| `74a073d4858d73a366c6523ac481ba42076749fa` | `feat: add versioned model registry loader` |
| `232207fcf84a5a15938930d9c5ba61c61a38263f` | `feat: add simulation provider and telemetry sink` |
| `70f7c6571b77c3b2b8c90318d9879817c1c5cb84` | `feat: add http adapter utilities and contract harness` |
| `e8fc1ff6236f978f1d6f850aaaf0edabfb72f53c` | `feat: add ollama provider adapter` |
| `cd47d13d175d7908e4198f1d31cc0f6d8c93c546` | `feat: add groq provider adapter` |
| `760229b870fe56a98f6b91630a19f1a0ca6c3ad5` | `feat: add gemini provider adapter` |
| `89ab449ea03c8b0fd81ebe0665d8e9fe235e4436` | `feat: add openrouter provider adapter with fallbacks disabled` |
| `e32e170fdcbfe8ada2980e2602ba143330bd6f48` | `feat: add bounded execution manager and policy gates` |

Each implementation commit was pushed to `origin/feature/model-registry-providers`. Before each commit, the full diff was reviewed, a credential pattern scan was run, `git diff --check` and `git diff --cached --check` passed, only task files were staged, and generated artifacts were excluded.

## Risks and Stage 3B prerequisites

Real provider behavior, account entitlement, confirmed quota, billed price, response quality, latency under load, and reliability remain unverified. Stage 3B requires separate explicit approval, credential handling rules, a live-inference allowlist, a bounded verification plan, and recorded run evidence before any real call. PR creation, merging, offline replay, intelligent routing, ML training, dashboards, Stage 4, and academic reporting remain out of scope.

Remote CI status is evaluated by GitHub for each pushed commit and is reported in the final acceptance record rather than frozen in this engineering document.
