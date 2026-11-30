# Stage 3B Phase 1 Development and Validation

> **Document type:** Engineering implementation and validation record for Stage 3B Phase 1.
>
> **Status:** `[Validated]`; Phase 1 implementation is complete, locally validated, committed, and pushed.
>
> **Scope boundary:** Phase 1 implements controlled verification infrastructure, invocation-scoped authorization, resource safeguards, mock-tested verification, and documentation. It does not execute real local or cloud inference, load models, configure credentials, or begin Phase 2.

## Baseline

| Item | Required value | Observed value |
|---|---|---|
| Branch | `feature/model-registry-providers` | `feature/model-registry-providers` |
| Stage 3A HEAD | `6b2dfefde268b95387130cbf09e7cf021575c652` | `6b2dfefde268b95387130cbf09e7cf021575c652` |
| Original baseline | `c15d15162321587f484ca636c5d4b3accdbf5214` | `c15d15162321587f484ca636c5d4b3accdbf5214` |
| Stage 3A tests | 354 passing, 91% coverage | Preserved and extended |
| Execution mode | `simulation` only | Unchanged |
| Protected files | `.env.example` and five README Mermaid diagrams | Verified identical |

## Phase 1 components

- Invocation-scoped verification policy.
- Conservative local resource policy with hard upper bounds.
- Dedicated verification runner separate from simulation-only `ExecutionManager`.
- Injectable resource monitoring and Ollama model inspection.
- Process-level local verification lock.
- Sanitized verification records.
- Operator-invoked CLI with simulation, dry-run, and authorized local modes.
- Offline tests using injected mocks.

## Authorization policy

- Simulation and dry-run are the defaults.
- Local execution requires explicit invocation-scoped authorization.
- Only `ollama/llama3.2:latest` and `ollama/qwen3:8b` are future local candidates.
- No wildcards.
- Credentials and environment variables alone never authorize execution.
- Cloud providers are unconditionally blocked in Phase 1.
- Request count is limited to one per authorized invocation.
- Invalid or contradictory authorization fails closed.

## Resource policy

Provisional engineering safety limits:

| Model | Context | Output | Timeout | Min RAM | Max swap growth |
|---|---:|---:|---:|---:|---:|
| `llama3.2:latest` | 2048 | 64 | 120s | 4 GiB | 512 MiB |
| `qwen3:8b` | 2048 | 64 | 180s | 8 GiB | 512 MiB |

These are not empirically established requirements. Concurrency is limited to one request per invocation. Hard upper bounds are enforced in `ResourcePolicy`.

## Model lifecycle

- Exact loopback destination is enforced by the existing adapter.
- Model digest and loaded-model metadata are checked through `OllamaProvider.inspect_model`.
- If unrelated models are already loaded, verification fails closed.
- No model download or pull is performed.
- `keep_alive` is documented as a retention control, not a guarantee.
- Closing an HTTP client is not represented as guaranteed server-side cancellation or unloading.

## CLI

```bash
python -m cortexroute.verification.cli --help
python -m cortexroute.verification.cli --mode simulation
python -m cortexroute.verification.cli --mode dry-run --provider ollama --model ollama/llama3.2:latest
python -m cortexroute.verification.cli --mode local --local-authorized --model ollama/llama3.2:latest
```

Authorized local execution requires explicit `--local-authorized`. Dry-run and simulation do not execute inference. Phase 1 authorized local execution remains fail-closed because adapter wiring is deferred to Phase 2.

## Validation results

| Check | Result |
|---|---|
| `uv lock --check` | Passed |
| `UV_PYTHON_DOWNLOADS=never uv sync --locked --python /usr/bin/python3.13` | Passed |
| `uv run --locked ruff format --check .` | Passed |
| `uv run --locked ruff check .` | Passed |
| `uv run --locked mypy src tests` | Passed |
| `uv run --locked pytest --cov=cortexroute --cov-report=term-missing --cov-report=xml` | 389 passed; 88% total coverage |
| `uv run --locked cortexroute --check` | Passed |
| `uv run --locked python -m cortexroute --check` | Passed |
| Verification CLI help and offline dry-run | Passed |
| `uv pip check --python .venv/bin/python` | Passed |
| `uv audit --locked --output-format json` | 0 vulnerabilities |
| `uv build` | Passed |
| `.env.example` comparison to baseline | Identical |
| README Mermaid blocks versus baseline | 5/5 identical |

Coverage of new modules: `verification/policy.py` 91%, `verification/cli.py` 86%, `verification/records.py` 83%, `verification/runner.py` 64%. The lower runner coverage reflects fail-closed branches that are not activated in offline Phase 1 tests.

## Pushed Phase 1 commits

| Commit | Description |
|---|---|
| `f4bb789` | `docs: add stage 3b authorization and verification design` |
| `a1fe18e` | `feat: add invocation-scoped verification policy` |
| `d466040` | `feat: add controlled provider verification harness` |
| `b57af50` | `feat: enforce local verification resource safeguards and CLI` |

The final commit hash for this validation record is the commit that adds this file update.

## Phase 2 prerequisites

- Explicit approval for the first local Ollama inference request.
- Confirm authorization flags and allowlists.
- Run read-only digest and version checks.
- Preflight memory and swap.
- Execute one Llama smoke request at a time.
- Record sanitized results.
- Qwen verification only after successful Llama verification.

No real inference, cloud access, model loading, credential configuration, or model download occurred in Phase 1.
## Phase 2A corrections

The first authorized Llama attempt failed before inference with `policy_rejection`.

Root cause: the verification CLI constructed `VerificationRunner` without `adapter_builder` or `model_inspector`.

Corrections implemented:

- The CLI now wires the real `OllamaProvider` and its `inspect_model` method only when `policy.executes` is true.
- Simulation and dry-run do not construct provider dependencies.
- CLI `invoked` output now uses the runner's explicit `outcome.invoked` flag.
- The record now includes adapter invocation, HTTP dispatch, response receipt, successful inference, and diagnostic reason fields.
- Failed real attempts are classified as `not-executed`, not `mock-verified`.
- Diagnostic reason codes identify the rejection stage without exposing sensitive details.
- Ollama requests now include `keep_alive: 0` and `options.num_ctx` from the configured context limit.

The production CLI wiring path is now covered by an HTTPX `MockTransport` integration test that verifies one `/api/chat` request and the required payload.

## Phase 2A corrections

The second authorized Llama attempt failed with `policy_rejection` and `unknown_provider_error`.

The exact monitor trigger was not recorded because the original `ResourcePressureError` was normalized before its diagnostic reason was extracted. The corrected runner preserves the diagnostic reason and records bounded resource measurements when available.

Corrected evidence semantics:

- `simulated`: actual simulated execution.
- `dry-run`/`not-executed`: no inference execution attempted.
- `mock-verified`: actual mocked execution.
- `failed-real-attempt`: authorized real execution attempted without successful validated inference.
- `inference-verified`: successful validated real inference.

The CLI now reports `http_request_dispatched`, `response_received`, `successful_inference`, and `diagnostic_reason`.

Resource-policy semantics are documented: the configured memory threshold applies to both preflight and continuous monitoring. The configured swap-growth threshold applies to growth observed during continuous monitoring. Model loading may therefore be rejected despite adequate initial resources if swap growth exceeds the configured bound.

No resource thresholds, timeouts, authorization rules or safety controls were changed.

## Successful local inference evidence

Historical run ID: `verify-958fd437eeb34758975c15b20426279c`.

Original record: `/tmp/cortexroute-verification.Lr9evG/llama-verification.json`.

External preserved copy: `~/Documents/CortexRoute-evidence/stage-3b/llama-attempt-03-original.json`.

SHA-256 of both copies: `6867d6b54b6c4b5ac9f8a372f8f09c8f91ef1c03d603998c8757ec9a757ef08e`.

The third authorized attempt completed successfully according to the execution record. Its evidence classification was initially incorrect and was corrected in later commits. Independent Ollama service-log corroboration is unavailable.

Measurements from the original record:

- End-to-end latency: `9902.956781996181 ms`.
- Provider-reported load duration: `8101.755012 ms`.
- Provider-reported evaluation duration: `90.503 ms`.
- Provider-reported total duration: `9859.731353 ms`.
- Software duration: `9862.295989 ms`.
- Input tokens: `30`.
- Output tokens: `2`.
- Total tokens: `32`.
- Finish reason: `stop`.
- Initial available RAM: `10769518592` bytes, approximately `10.03 GiB`.
- Final recorded available RAM: `8610463744` bytes, approximately `8.02 GiB`.
- Initial swap used: `2575826944` bytes.
- Final swap used: `2571108352` bytes.

The two resource snapshots are point-in-time observations, not continuous minimum or peak measurements.

The record does not contain generated response text. The smoke test establishes successful normalized inference, provider/model identity and execution bounds. It does not establish exact response compliance, model quality, reliability or routing suitability.

No quality, reliability or routing conclusion should be drawn from this single smoke test.
