# ADR 0008 — Stage 4 Dataset Engineering and Research Infrastructure

## Status
Accepted (Stage 4A implementation complete; empirical research pending)

## Context
CortexRoute needs reproducible, evidence-based dataset engineering before feature extraction,
rule-based routing, supervised ML, or multi-objective routing. Stage 3 provides controlled
verification infrastructure but not research-grade dataset/labeling pipelines.

## Decision
Implement an offline-first research package under `src/cortexroute/research/` with:
- strict versioned Pydantic schemas and canonical checksums;
- synthetic dev fixtures only in-repo;
- deterministic evaluation and quality-gated multi-objective labeling;
- group-aware splitting/leakage checks;
- simulation/mock-only harness with explicit real-execution boundary.

## Consequences
- Enables reproducible offline validation and future empirical research after approval.
- Real research remains blocked pending authorization, cost-bound resolution, and privacy controls.
- Existing simulation default and Stage 3 evidence remain unchanged.
