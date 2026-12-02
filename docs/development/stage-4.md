# Stage 4 — Dataset Engineering and Research Infrastructure

## Status

- **Stage 4A:** Implemented (offline dataset engineering and research infrastructure). Validated in prior work.
- **Stage 4B planning:** Reviewed and conditionally approved.
- **Stage 4B.1 (this milestone):** Offline governance, dataset engineering, and blinded human assessment infrastructure. **No real provider inference enabled.**
- **Stage 4B.2+:** Authorized empirical execution, preflight/cost bounds, label reporting, ML bridge - outside this milestone.

## Stage 4A scope (implemented)

- Versioned Pydantic v2 schemas for queries, annotations, manifests, observations, assessments, suitability labels, split manifests, and validation reports.
- Bounded JSONL IO, canonical checksums (excluding checksum field), deterministic IDs.
- Referential integrity and schema validation.
- 24 synthetic development fixtures (`data/research/fixtures/`) covering 8 intents x 3 complexities. **Synthetic fixtures are software testing fixtures only, not research data.**
- Deterministic evaluation checks (exact/required terms/length/JSON/regex/Python syntax-only AST parse). No arbitrary generated code execution.
- Versioned rubric aggregation with hard-fail and missing-evidence handling.
- Deterministic group-aware splitting and leakage detection (exact, normalized, n-gram near-duplicate candidates). Near-duplicate heuristics are not proof of paraphrase absence.
- Empirical suitability labeling with quality gate, Pareto/ties, no-suitable, insufficient-evidence, and development-only vs empirical evidence separation.
- Offline research harness supporting simulation and mock flows only. Real mode blocked by `HarnessPolicyViolation` in existing runner.

## Stage 4B.1 scope (implemented in this milestone)

- Governance docs, ADR updates, and README reconciliation.
- External evidence storage safeguards: absolute-path validation, outside-repo requirement, symlink/path traversal prevention, safe artifact IDs, restricted permissions, atomic writes.
- Dataset authoring/validation workflow: CSV/spreadsheet-compatible template, import to validated JSONL, schema/checksum validation, referential integrity, intent/complexity coverage, exact/normalized/near-duplicate detection, human duplicate review records, group-aware split manifests, validation reports.
- Blinded human assessment workflow: rubric loading, deterministic prechecks, blinded packet generation, private identity mapping, human-readable templates, structured import/validation, duplicate detection, missing-evidence/hard-fail handling, provenance, optional adjudication.
- Offline end-to-end demo using clearly labeled synthetic fixtures/mock observations only.

## Safety boundaries

- No real provider requests, no API keys, no billing activation, no paid credits.
- No actual research query generation, no fabricated empirical observations/labels.
- Existing runner real execution remains disabled (`HarnessPolicyViolation`); `EvidenceMode.REAL` not enabled in existing runner.
- General application remains simulation-only.
- Real research execution requires separate explicit authorization.
- Allowed Stage 4A harness model pairs remain `ollama/llama3.2:latest`, `groq/openai/gpt-oss-20b`.
- No retries/fallback in research harness. Uncertain in-flight attempts are not auto-repeated.
- No exactly-once provider execution claim across crashes.
- Raw responses/prompts/private assessments/credentials must not be committed; external storage only with approval.

## Known unresolved blockers

- Groq conservative cost-bound assumptions remain unresolved for real research execution (character/framing/reasoning-token accounting and pre-dispatch bound policy). Real research execution remains blocked until defensible bounds, pricing, quotas, and authorization are established.
- Historical Llama verification records must be interpreted carefully: an earlier ~9.9s attempt had evidence-classification issues; a later verified inference attempt was ~51.78s. Neither measurement is representative; original historical evidence is unchanged.

## Researcher actions before real Stage 4B execution

1. Approve query storage policy and external evidence storage.
2. Author/approve 24 original human-authored pilot queries with provenance (do not use synthetic fixtures as research data).
3. Approve human evaluation process and rubric calibration; document single-evaluator limitations.
4. Review near-duplicate candidates manually.
5. Resolve Groq conservative cost-bound assumptions and verify current provider feasibility.
6. Provide explicit experiment authorization/safety review before any real run.
