# Stage 3B Phase 1 Development and Validation

> **Document type:** Engineering implementation and validation record for Stage 3B Phase 1.
>
> **Status:** `[In Progress]`; Phase 1 implementation results are added after each accepted commit.
>
> **Scope boundary:** Phase 1 implements controlled verification infrastructure, invocation-scoped authorization, resource safeguards, mock-tested verification, and documentation. It does not execute real local or cloud inference, load models, configure credentials, or begin Phase 2.

## Baseline

| Item | Required value | Observed value |
|---|---|---|
| Branch | `feature/model-registry-providers` | `feature/model-registry-providers` |
| Stage 3A HEAD | `6b2dfefde268b95387130cbf09e7cf021575c652` | `6b2dfefde268b95387130cbf09e7cf021575c652` |
| Original baseline | `c15d15162321587f484ca636c5d4b3accdbf5214` | `c15d15162321587f484ca636c5d4b3accdbf5214` |
| Stage 3A tests | 354 passing, 91% coverage | Preserved baseline |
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

These are not empirically established requirements. Concurrency is limited to one request per invocation.

## Model lifecycle

- Exact loopback destination is enforced by the existing adapter.
- Model digest and loaded-model metadata are checked through an injectable inspector.
- If unrelated models are already loaded, verification fails closed.
- No model download or pull is performed.
- `keep_alive` is documented as a retention control, not a guarantee.
- Closing an HTTP client is not represented as guaranteed server-side cancellation or unloading.

## CLI

```bash
python -m cortexroute.verification.cli --help
python -m cortexroute.verification.cli --mode simulation
python -m cortexroute.verification.cli --mode dry-run --provider ollama --model ollama/llama3.2:latest
```

Authorized local execution requires explicit `--local-authorized`. Dry-run and simulation do not execute inference.

## Validation

Phase 1 validation results are recorded after implementation commits. Real inference, cloud access, model loading, credential configuration, and model downloads remain out of scope.