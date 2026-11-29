# Technology Stack and Dependency Compatibility

> **Evidence status:** `[Implemented]` Stage 1 decision record. Package versions are those observed on 2026-11-29 and are documented in [environment.md](environment.md).
>
> **Important:** Global-interpreter import success is not proof of compatibility in an isolated project environment. Final pins are deferred to Stage 2.

## Decision summary

| Component | Proposed use | Evidence status | Stage 1 decision |
|---|---|---|---|
| Python 3.13.5 | Primary implementation language. | `[Observed]` interpreter; `[Provisionally Compatible]` for the stack. | Provisional baseline. |
| uv 0.11.29 | Dependency and virtual-environment management. | `[Observed]` binary available. | Preferred tool, `[Pending Verification]` of lock workflow in Stage 2. |
| `venv` / `ensurepip` 25.1.1 | Isolated environment bootstrap. | `[Observed]` | Required; global environment must never be modified. |
| FastAPI 0.143.1 | Backend API and authoritative application state. | `[Import-Verified]` | Provisional; role retained. |
| Uvicorn 0.54.0 | ASGI server for local binding. | `[Import-Verified]` | Provisional. |
| Pydantic 2.13.4 | Typed request/response schemas and config models. | `[Import-Verified]` | Provisional. |
| HTTPX 0.28.1 | Provider HTTP adapters. | `[Import-Verified]` | Preferred initial transport; SDK dependencies deferred. |
| requests 2.34.2 | Alternative HTTP client. | `[Import-Verified]` | Optional; HTTPX is preferred for async-capable adapters. |
| SQLite 3.46.1 (module and CLI) | Local state, metrics, run metadata. | `[Import-Verified]` module and `[Observed]` CLI. | Provisional; no database file created in Stage 1. |
| SQLAlchemy 2.1.8 | Persistence abstraction. | `[Import-Verified]` | Provisional. |
| Alembic | Schema migrations. | `[Unverified]` not installed. | Optional / deferred until schema work begins. |
| NumPy 2.5.2 | Numerical operations. | `[Import-Verified]`; conflict observed. | Provisional; pin only after isolated test. |
| pandas 3.0.5 | Tabular dataset work. | `[Import-Verified]` | Provisional. |
| scikit-learn | Lightweight candidate classifiers. | `[Unverified]` not installed. | Provisional candidate; required only if experiments proceed. |
| SciPy 1.15.3 | Numerical routines used by some ML utilities. | `[Import-Verified]`; incompatible with observed NumPy. | Optional direct dependency unless a verified need arises. |
| Streamlit | Research analytics dashboard. | `[Unverified]` not installed. | Provisional only; compatibility must be verified before use. |
| Plotly 5.20.0 | Dashboard charts. | `[Import-Verified]` | Provisional. |
| matplotlib 3.10.1+dfsg1 | Static analysis plots. | `[Import-Verified]` | Optional. |
| PyYAML 6.0.3 | Configuration file parsing. | `[Import-Verified]` | Provisional. |
| pytest 9.1.1 | Automated tests. | `[Import-Verified]` | Provisional. |
| python-dotenv | `.env` loading. | `[Unverified]` not installed. | Optional; configuration strategy is a Stage 2 decision. |
| Ollama CLI / API 0.32.0 | Local development provider. | `[Observed]` service reachable. | Primary local provider; no inference measured. |
| Groq, Gemini, OpenRouter | Candidate cloud providers. | `[Documentation-Verified]` catalog/docs only. | Optional; see [providers-and-models.md](providers-and-models.md). |
| Provider SDKs (`groq`, `google-generativeai`, `openai`, `ollama`) | Convenience clients. | `[Unverified]` not installed. | Optional later; not required for initial HTTPX adapters. |
| Docker / Podman | Containerization. | `[Unverified]` runtime not validated. | Deferred / optional. |
| Node.js / npm / pnpm | JavaScript tooling. | `[Observed]` Node and npm; pnpm absent. | Not required for this Python stack. |
| CUDA / GPU acceleration | Faster local inference. | `[Observed]` `nvidia-smi` not found. | Rejected as an assumption; CPU-only baseline. |

## Dependency management policy

1. **Never modify the global Python environment.** The observed global interpreter contains unrelated packages and a failing dependency check; it is evidence, not a project target.
2. **Use an isolated virtual environment for every project install.** `uv` 0.11.29 is the preferred tool because it is already available and can create isolated environments and lock dependencies; the workflow must be validated in Stage 2.
3. **Require reproducible dependency locking.** Stage 2 must produce a lock artifact that records exact resolved versions and hashes, so the environment can be recreated deterministically.
4. **Defer final dependency pins.** The versions above are observations, not approved project pins. Pins are approved only after isolated compatibility testing and a successful mock-only test suite.
5. **Treat SciPy as optional.** The observed SciPy 1.15.3 requires `numpy<2.5`, while NumPy 2.5.2 is installed. Either a compatible NumPy/SciPy pair is selected in the isolated environment, or SciPy is omitted unless a concrete experiment requires it.
6. **Keep Streamlit provisional.** It is not installed and has not been tested with Python 3.13.5. Dashboard work must not begin until compatibility is verified; Plotly can be evaluated independently.
7. **Prefer HTTPX-based provider adapters initially.** A small provider-neutral client avoids unnecessary SDK dependency surface. SDKs may be added later if they provide a measured benefit.
8. **Introduce infrastructure only with evidence.** Migrations, embeddings, vector stores, orchestration, containers, and deployment tooling remain `[Pending Decision]` until a stage-specific need is documented.

## Rejected assumptions

- Installing, upgrading, or "repairing" packages in the global interpreter.
- Treating import success in the global environment as isolated-environment compatibility.
- Assuming any provider SDK, credential, quota, or free tier is available.
- Assuming CUDA or verified GPU acceleration for local inference.
- Pinning final dependency versions before compatibility testing.
- Adding a heavyweight SDK or orchestration dependency before a thin HTTP adapter is proven insufficient.

## Stage 2 prerequisites

- Create an isolated environment with the provisional Python 3.13.5 baseline.
- Resolve and lock a known-compatible set; explicitly resolve or exclude SciPy.
- Verify imports and a mock-only test suite without network access or credentials.
- Record exact resolved versions in project metadata before implementation depends on them.
