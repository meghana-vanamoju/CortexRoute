# ADR 0010: Stage 4B.2A Controlled Execution Safety Foundations

- Status: Accepted (offline safety foundation milestone)
- Date: 2026-12-02
- Related: ADR 0009, Stage 4B.2 plan

## Context

Stage 4B.2 requires controlled empirical execution infrastructure. Before any provider dispatch, we need hardened evidence storage, process locking, invocation-scoped authorization, immutable input binding, authoritative accounting, and offline preflight with fail-closed cost-bound handling.

## Decision

Implement Stage 4B.2A as an offline-only foundation:

- Harden external evidence storage (safe paths, symlink/traversal rejection, restricted permissions, atomic/durable writes, immutable artifacts, safe append).
- Add kernel-managed advisory process locks with bounded acquisition and sanitized metadata; share local-inference lock namespace with Stage 3B verification.
- Add strict immutable `ResearchExecutionAuthorization` contract bound to manifest/dataset checksums, scope, limits, and explicit operator confirmation.
- Add `ExperimentInputBinding` for immutable dataset/validation/review/pricing/config checksums and actual-content validation.
- Add authoritative append-only accounting ledger with checksummed monotonic records, validated reservation transitions, Decimal monetary accounting, and restart reconstruction.
- Add offline preflight and typed cost-bound assessment. Groq real execution remains fail-closed while cost bound is unresolved.
- Expose offline CLI inspection/validation commands only; no run/resume/provider-dispatch commands.

## Consequences

- No real provider dispatch is enabled.
- `ResearchRunner` still rejects `EvidenceMode.REAL`; general app remains simulation-only.
- Groq cost-bound blocker remains unresolved; Groq real research execution is fail-closed.
- Stage 4B.2B (authorized runner/reconciliation) and 4B.2C (runtime provider readiness/controlled execution) remain deferred.

## Limitations

- Authorization/locks/storage are operational controls, not protection against a malicious local administrator or compromised host.
- Application-side budget/cost accounting does not guarantee provider actual billed amount.
