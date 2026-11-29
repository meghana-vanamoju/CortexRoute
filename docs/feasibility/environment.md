# Local Environment and Capabilities

> **Evidence status:** `[Observed]` unless another label is stated.
>
> **Assessment date:** 2026-11-29.
>
> **Method:** read-only local inspection. No installs, upgrades, downloads, inference calls, or file modifications outside the documentation scope.

## Host and kernel

| Item | Observed value |
|---|---|
| Operating system | Debian GNU/Linux 13.7 (trixie), `VERSION_ID=13`, `DEBIAN_VERSION_FULL=13.7` |
| Kernel | `Linux debian 6.12.117+deb13-amd64 #1 SMP PREEMPT_DYNAMIC Debian 6.12.117-1 (2026-11-12) x86_64 GNU/Linux` |
| Architecture | `x86_64`, 32-bit and 64-bit op modes |

## Compute and memory

| Item | Observed value | Evidence status |
|---|---|---|
| CPU | AMD Ryzen 5 3500U with Radeon Vega Mobile Gfx; 4 cores, 8 threads; family 23, model 24; 1400–2100 MHz; boost enabled. | `[Observed]` |
| Memory | 15 GiB total; 11 GiB used; 808 MiB free; 3.5 GiB buff/cache; 3.7 GiB available at assessment time. | `[Observed]` |
| Swap | 15 GiB total; 6.4 GiB used; 9.3 GiB free, reported by `free -h`. `swapon` was not available in `PATH`, so per-device swap details were not inspected. | `[Observed]` |
| Disk | Root filesystem `/dev/nvme0n1p2`: 453 GB size, 179 GB used, 251 GB available, 42% used. `/tmp` is tmpfs: 7.7 GB size, 542 MB used, 7.2 GB available. | `[Observed]` |
| GPU display device | PCI `04:00.0` VGA compatible controller: AMD/ATI Picasso/Raven 2 [Radeon Vega Series / Radeon Vega Mobile Series] (rev c2). | `[Observed]` |
| CUDA / `nvidia-smi` | `nvidia-smi: not found`. No CUDA runtime or verified GPU acceleration path was established. | `[Observed]` |

Consequences for planning:

- Do not assume CUDA or verified GPU acceleration. CPU-only execution is the conservative baseline.
- Available memory was 3.7 GiB at assessment time; local model execution must be memory-aware.
- Use conservative context lengths and bounded output lengths for local providers.
- Run local models sequentially by default, with bounded concurrency for any later parallel work.
- Local and cloud latency must be measured and reported separately; they are not interchangeable.

## Python and tooling

| Tool | Observed value | Evidence status |
|---|---|---|
| `python3` | `/usr/bin/python3`, Python 3.13.5 | `[Observed]` |
| `venv` module | Available (`python3 -m venv --help` succeeded) | `[Observed]` |
| `ensurepip` | Available, version 25.1.1 | `[Observed]` |
| `pip` | 26.2.1 from `/home/meghana/.local/lib/python3.13/site-packages` | `[Observed]` |
| `uv` | `/home/meghana/.local/bin/uv`, version 0.11.29 (x86_64-unknown-linux-gnu) | `[Observed]` |
| `git` | 2.55.0 | `[Observed]` |
| `curl` | 8.14.1 (x86_64-pc-linux-gnu) | `[Observed]` |
| `node` / `npm` | v26.13.1 / 11.20.0 | `[Observed]` |
| `sqlite3` CLI | `/usr/bin/sqlite3`; Python `sqlite3` module reports SQLite 3.46.1 | `[Observed]` |
| `jq` | `/usr/bin/jq` | `[Observed]` |
| `make`, `gcc`, `g++` | Available at `/usr/bin` | `[Observed]` |
| `docker`, `podman` | Both binaries present at `/usr/bin`; no daemon or runtime validation performed | `[Unverified]` |
| `pnpm`, `pipx`, `nvidia-smi`, `swapon` | Not found in `PATH` | `[Observed]` |

Python 3.13.5 is the **provisional project baseline**. It is not a final compatibility guarantee: final dependency pins are deferred until isolated compatibility testing in Stage 2. The global Python environment must never be modified by project work.

## Package evidence

The following were observed in the global interpreter. Import verification was performed read-only; no package was installed, upgraded, or removed.

| Package | Observed version | Evidence status | Notes |
|---|---|---|---|
| numpy | 2.5.2 | `[Import-Verified]` | Imports, but conflicts with observed SciPy version. |
| scipy | 1.15.3 | `[Import-Verified]` | Import emits a NumPy version warning; compatibility conflict documented below. |
| pandas | 3.0.5 | `[Import-Verified]` | Imports successfully. |
| fastapi | 0.143.1 | `[Import-Verified]` | Imports successfully. |
| uvicorn | 0.54.0 | `[Import-Verified]` | Imports successfully. |
| pydantic | 2.13.4 | `[Import-Verified]` | Imports successfully. |
| httpx | 0.28.1 | `[Import-Verified]` | Imports successfully. |
| requests | 2.34.2 | `[Import-Verified]` | Imports successfully. |
| plotly | 5.20.0 | `[Import-Verified]` | Imports successfully. |
| pytest | 9.1.1 | `[Import-Verified]` | Imports successfully. |
| sqlalchemy | 2.1.8 | `[Import-Verified]` | Imports successfully. |
| matplotlib | 3.10.1+dfsg1 | `[Import-Verified]` | Imports successfully. |
| PyYAML | 6.0.3 | `[Import-Verified]` | Imports successfully. |
| scikit-learn | not installed | `[Unverified]` | Provisional candidate; no isolated test performed. |
| streamlit | not installed | `[Unverified]` | Provisional only until compatibility is verified. |
| alembic | not installed | `[Unverified]` | Migration tooling deferred. |
| joblib | not installed | `[Unverified]` | May be needed by future classifier work. |
| python-dotenv | not installed | `[Unverified]` | Configuration loading remains a Stage 2 decision. |
| ollama (Python SDK) | not installed | `[Unverified]` | HTTPX adapter preferred initially. |
| groq, google-generativeai, openai SDKs | not installed | `[Unverified]` | No SDK dependency is required for initial adapters. |

`python3 -m pip check` exited `1`. Relevant reported conflicts and missing requirements:

- `scipy 1.15.3 has requirement numpy<2.5,>=1.23.5, but you have numpy 2.5.2.` This is the blocking project-relevant conflict.
- `h2 4.2.0` requires `hpack<5,>=4.1` (observed `4.0.0`) and `hyperframe<7,>=6.1` (observed `6.0.0`).
- `mechanize`, `types-tree-sitter-languages`, `types-flask-migrate`, `types-seaborn`, `types-flask-cors`, `brotlicffi`, and `apt-listchanges` report missing requirements in the global environment.

These conflicts are evidence about the **global** environment only. They are not resolved here and must not be "fixed" globally.

## Ollama availability

| Item | Observed value | Evidence status |
|---|---|---|
| CLI | `/usr/local/bin/ollama`, `ollama version is 0.32.0` | `[Observed]` |
| Local API | `GET http://127.0.0.1:11434/api/version` returned HTTP 200 with `{"version":"0.32.0"}` | `[Observed]` |
| Local model | `llama3.2:latest`, ID `a80c4f17acd5`, 2.0 GB | `[Observed]` installation only |
| Local model | `qwen3:8b`, ID `500a1f067a9f`, 5.2 GB | `[Observed]` installation only |

No inference request was executed. Model quality, latency, context behavior, and resource consumption are `[Unverified]`; the models are recorded as locally observed artifacts, not validated performers.

## Credentials and configuration

| Check | Result |
|---|---|
| `GROQ_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `OLLAMA_API_KEY` | unset |
| `GROQ_MODEL`, `GEMINI_MODEL`, `OPENROUTER_MODEL`, `EXECUTION_MODE`, `ENABLED_PROVIDERS` | unset |
| Repository `.env` | absent |
| `.env.example` | present with safe placeholders |

No provider credential, quota, entitlement, or free-tier access is assumed. No `.env` was created during Stage 1.

## Summary of environment-derived constraints

1. Python 3.13.5 provisional baseline; no global environment modification.
2. Isolated virtual environment and reproducible dependency locking required before implementation.
3. Final pins deferred until isolated compatibility testing; SciPy treated as optional unless required.
4. CPU-only, memory-aware, sequential-by-default local execution with conservative context and bounded output.
5. Local and cloud latency reported separately; no performance claims before experiments.
6. Ollama is the primary local development provider, subject to later quality and latency measurement.
7. Cloud provider availability is documentation-level only until credentials and approvals exist.
