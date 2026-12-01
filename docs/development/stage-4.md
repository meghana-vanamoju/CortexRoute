# Stage 4 — Dataset Engineering and Research Infrastructure (Stage 4A)

## Status

Stage 4A implements **offline dataset engineering and research infrastructure only**.
It does **not** complete empirical research. Real research execution remains disabled
at the implementation boundary until separate authorization and safety review.

## Scope implemented

- Versioned Pydantic v2 schemas for queries, annotations, manifests, observations,
  assessments, suitability labels, split manifests, and validation reports.
- Bounded JSONL IO, canonical checksums (excluding checksum field), deterministic IDs.
- Referential integrity and schema validation.
- 24 synthetic development fixtures (`data/research/fixtures/`) covering 8 intents x 3 complexities.
- Deterministic evaluation checks (exact/required terms/length/JSON/regex/Python syntax-only).
- Versioned rubric aggregation with hard-fail and missing-evidence handling.
- Deterministic group-aware splitting and leakage detection (exact, normalized,
  n-gram near-duplicate candidates). Near-duplicate heuristics are not proof of paraphrase absence.
- Empirical suitability labeling with quality gate, Pareto/ties, no-suitable,
  insufficient-evidence, and development-only vs empirical evidence separation.
- Offline research harness supporting simulation and mock flows only. Real mode blocked.

## Safety boundaries

- No real provider requests, no API keys, no billing activation, no paid credits.
- No actual research query generation, no fabricated empirical observations/labels.
- Real execution disabled by `HarnessPolicyViolation` in harness policy.
- Allowed Stage 4A model pairs only: `ollama/llama3.2:latest`, `groq/openai/gpt-oss-20b`.
- No retries/fallback. Attempt reservations persisted before dispatch.
- Uncertain in-flight attempts are not auto-repeated; uncertain budget reservations preserved until reconciled.
- No exactly-once provider execution claim across crashes.
- Raw responses/prompts must not be committed; external storage only with approval.

## Storage policy

Tracked in public repo: synthetic fixtures, schemas, configs/templates, code, tests, docs,
explicitly approved non-sensitive summaries.

Not tracked: actual research queries/reference answers/raw responses/held-out datasets/private assessments/private evidence.
Proposed external evidence path: `~/Documents/CortexRoute-evidence/stage-4` (approval required).

## Known unresolved blocker

Groq character/framing cost-bound assumptions remain unresolved for real research execution.
Real research execution remains blocked until defensible bounds, pricing, quotas, and authorization are established.

## Researcher actions before Stage 4B

1. Approve query storage policy and external evidence storage.
2. Author/approve pilot queries with provenance (do not use synthetic fixtures as research data).
3. Approve human evaluation process and rubric calibration.
4. Review near-duplicate candidates manually.
5. Provide explicit experiment authorization/safety review before any real run.
