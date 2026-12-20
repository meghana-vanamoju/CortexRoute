# Stage 4B.8 expanded-dataset preparation (prep only)

Status: **preparation only**. This document does not freeze a dataset, does not approve content, and does not authorize empirical execution by itself.

## Scope boundary (owner-controlled)

- Roadmap target: provisional 240 queries (8 intents × 3 complexities × 10), versioned separately from `pilot-v1`.
- Owner-only actions remain required: dataset-content review, provenance/originality/sensitivity/duplicate review, and explicit freeze/approval. No AI-generated content may be represented as human-authored.
- Pilot `pilot-v1` remains frozen/read-only. No pilot held-out overlap.

## Scope reconciliation note

`IMPLEMENTATION.md` 4B.8 still contains stale text from the 2026-12-15 Llama-only revision ("240 measured attempts for 1 eligible model (Llama 3.2 only) + 24 pilot = 264 total; Qwen deferred"). The later persistent owner scope revision (recorded in `AGENTS.md`, `.project-local/GOAL.md`, `.project-local/ACCEPTANCE_CRITERIA.md`, `.project-local/PROGRESS.md`) sets the active lightweight cohort to `qwen2.5:0.5b`, `llama3.2:1b`, `qwen2.5:1.5b` (deferred: `llama3.2:latest` 3B, `qwen3:8b`). Expanded-dataset execution count must be recomputed from the approved active cohort at freeze time; do not silently assume 1 model or 3 models without an explicit owner-approved frozen manifest.

## Required prep before any freeze

1. **Authoring workspace (private, outside repo).** Create a new owner-only directory under `~/Documents/CortexRoute-evidence/stage-4b8/` (0700/0600). Do not commit queries/answers/annotations/reviews.
2. **Provenance mode.** Choose and record one mode up front (`human_authored` or AI-assisted with human review path) per Stage 4B.3 rules. Record actual timestamps/actor ids; never fabricate review.
3. **Template/import.** Use `scripts/research_dataset.py template/import/validate` for structure checks. Existing template tooling is pilot-sized (24 rows); expanded authoring may require a tooling extension PR (tested/audited) before bulk authoring.
4. **Validation.** Run strict schema/reference/coverage/duplicate/sensitivity checks. Resolve duplicate-review decisions explicitly; keep review JSON private.
5. **Split.** Produce group-aware provisional 70/15/15 split before execution; report actual group counts. Ensure no pilot held-out leakage.
6. **Freeze package (owner-approved).** Checksums, manifest inputs, validation report, provenance record, duplicate review, frozen copy, and explicit owner approval record. Any post-approval change requires a new version.
7. **Execution policy.** Freeze fair generation policy/schedule/model identities/resource limits before measured runs. Under standing authorization, agent may prepare/activate exact local run artifacts only after all runtime validations pass; no paid APIs/new credentials/model downloads beyond approved lightweight cohort.

## Current blockers

- Owner review/approval/freeze of expanded dataset content (human-only gate).
- Owner human assessment of Stage 4B.6 subjective queue and subsequent 4B.7 labeling decisions (human-only gate).
- Expanded-dataset template/tooling extension not yet implemented/reviewed for 240-row authoring.
- PR #23 (Stage 4B.6 deterministic assessment) awaiting owner merge.

## Evidence/provenance rules

- No fabricated responses, labels, scores, approvals, timestamps, or citations.
- Keep raw evidence private under `~/Documents/CortexRoute-evidence/` with owner-only permissions.
- Do not count verification/simulation/offline tests as empirical evidence.
