# Architecture Decision Records

> **Document type:** Engineering decision log for Stage 1 and later stages.
>
> **Policy:** each record captures context, decision, consequences, and verification criteria. A record must not claim implementation that has not occurred.

## Accepted in Stage 1

| ADR | Title | Status |
|---|---|---|
| [0001 — Dependency management](0001-dependency-management.md) | Isolated environment, uv as preferred tool, deferred pins. | `[Accepted]`; Stage 2 verification recorded in ADR 0004. |
| [0002 — Provider architecture](0002-provider-architecture.md) | Hybrid local/cloud, simulation-first, HTTPX adapters, controlled routing. | `[Accepted]`; provider activation requires approval. |
| [0003 — Execution and privacy](0003-execution-and-privacy.md) | Mode defaults, approval gates, local binding, redaction. | `[Accepted]`; unresolved policy items listed in the record. |

## Accepted in Stage 2

| ADR | Title | Status |
|---|---|---|
| [0004 — Stage 2 foundation tooling and application boundary](0004-stage-2-foundation.md) | Isolated locked tooling, typed settings, safe logging, minimal FastAPI foundation, and reproducible CI. | `[Accepted]` and `[Implemented]`; provider and research components remain out of scope. |

## Accepted in Stage 3

| ADR | Title | Status |
|---|---|---|
| [0005 — Stage 3 model registry and provider integrations](0005-stage-3-registry-and-providers.md) | Versioned registry, provider-neutral contracts, mock-tested HTTPX adapters, internal-only execution, bounded telemetry. | `[Accepted]` for Stage 3A; live verification requires Stage 3B approval. |
| [0006 — Stage 3B controlled verification infrastructure](0006-stage-3b-controlled-verification.md) | Invocation-scoped authorization, dedicated verification harness, conservative resource policy, mock-tested verification. | `[Accepted]` for Phase 1; real inference remains `[Not Authorized]`. |
| [0007 — Stage 3B Phase 3A controlled Groq cloud inference (offline)](0007-stage-3b-groq-cloud-verification.md) | Groq-only cloud harness, trusted pricing snapshot, fail-closed bounds; offline only. | `[Accepted]` for offline implementation; real inference and credentials `[Not Authorized]`. |
| [0008 — Stage 4 dataset engineering and research infrastructure](0008-stage-4-dataset-engineering.md) | Offline-first research schemas, validation, labeling, splitting, simulation/mock-only harness. | `[Accepted]`; Stage 4A implemented, empirical 4B pending. |
| [0009 — Stage 4B empirical research governance and offline preparation](0009-stage-4b-empirical-research-governance.md) | Governance, 24-query pilot, private evidence storage, blinded assessment, explicit authorization for real execution. | `[Accepted]` for Stage 4B.1 offline implementation; real inference `[Not Authorized]`. |
| [0010 — Stage 4B.2A controlled execution safety foundations](0010-stage-4b2a-controlled-execution-safety-foundations.md) | Storage hardening, locking, authorization/binding, accounting, offline preflight, Groq fail-closed cost bound. | `[Accepted]` for Stage 4B.2A offline foundation; controlled execution runner `[Not Implemented]`; real inference `[Not Authorized]`. |

## Evidence labels

`[Accepted]` means the engineering decision is approved for planning. It does not mean the tooling has been implemented, validated in isolation, or authorized for live use. `[Pending Verification]` and `[Pending Decision]` items inside each record remain open.
