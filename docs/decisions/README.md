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

## Evidence labels

`[Accepted]` means the engineering decision is approved for planning. It does not mean the tooling has been implemented, validated in isolation, or authorized for live use. `[Pending Verification]` and `[Pending Decision]` items inside each record remain open.
