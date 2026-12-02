# ADR 0001 — Dependency Management

> **Status:** `[Accepted]` in Stage 1. Stage 2 verification is recorded in [ADR 0004](0004-stage-2-foundation.md).
>
> **Date:** 2026-11-29.
>
> **Evidence:** local read-only inspection recorded in [environment.md](../feasibility/environment.md) and [technology-stack.md](../feasibility/technology-stack.md); Stage 2 results in [development/README.md](../development/README.md).

## Context

- Python 3.13.5 is installed at `/usr/bin/python3`; `venv` and `ensurepip` 25.1.1 are available.
- `uv` 0.11.29 is already installed and can create isolated environments and lock dependencies.
- The global interpreter contains conflicting packages: `scipy 1.15.3` requires `numpy<2.5`, but `numpy 2.5.2` is installed. `python3 -m pip check` exits `1` with additional unrelated warnings.
- Several planned packages (`scikit-learn`, `streamlit`, `alembic`, `joblib`, provider SDKs) are not installed.
- Installing or repairing packages globally would affect unrelated user projects and is out of scope.

## Decision

1. Use Python 3.13.5 as the **provisional** project baseline.
2. Use `uv` as the **preferred** dependency-management tool, subject to Stage 2 validation of environment creation and locking.
3. Require an **isolated virtual environment** for all project dependencies. Never modify the global Python environment.
4. Require a **reproducible lock artifact** with exact resolved versions and hashes.
5. **Defer final dependency pins** until isolated compatibility testing and a mock-only test suite pass.
6. Treat **SciPy as an optional direct dependency** unless a concrete verified requirement appears.
7. Keep **Streamlit provisional** until Python 3.13.5 compatibility is verified.
8. Prefer **HTTPX-based provider adapters** initially; defer provider SDK dependencies.

## Consequences

Positive:

- Reproducible installs and clear separation from the conflicting global environment.
- Explicit evidence status for every dependency decision.
- Reduced dependency surface for provider integration.

Negative or open:

- Stage 2 must perform compatibility work before pins can be finalized.
- Some experiments (for example, gradient-boosted classifiers) may be delayed if their dependencies cannot be resolved in isolation.
- The exact lock format and command sequence remain `[Pending Decision]` until validated.

## Alternatives rejected

- Installing, upgrading, or repairing packages in the global interpreter.
- Using `pip install` without a lock artifact.
- Pinning versions directly from global observations.
- Adding provider SDKs before a thin HTTPX adapter is proven insufficient.

## Verification criteria

- A fresh isolated environment can be created from the project metadata.
- The lock artifact restores identical resolved versions.
- Imports and a mock-only test suite succeed with no network access or credentials.
- The SciPy/NumPy conflict is resolved explicitly or SciPy is excluded.

Stage 2 result: all four criteria were verified in an isolated Python 3.13.5 environment; SciPy and NumPy were excluded from the project environment. Details are in [ADR 0004](0004-stage-2-foundation.md).
