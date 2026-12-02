# Stage 4 Query Authoring Instructions (Stage 4B.1)

## Purpose
Researchers author/approve actual pilot and research queries. Synthetic fixtures in `data/research/fixtures/` are software testing fixtures only and must never be represented as empirical research data.

## Approved pilot design
- **Pilot:** 24 original human-authored queries, 8 existing intent categories x 3 complexity levels.
- **Expanded target:** 240 queries, subject to pilot acceptance.
- **Primary research dataset:** genuinely human-authored queries only.
- **Human-approved AI-generated queries:** may be considered only as separate, explicitly labeled non-primary material; they **must not** be classified as human-authored.

## Requirements
- Human-authored or human-approved with provenance (`source_type`, `created_by`, `source_ref`).
- No copyrighted dataset scraping without explicit approval and license review.
- No AI-generated fixtures misrepresented as human original research.
- Assign stable `query_id`, `group_id` (shared for paraphrases/templates), `dataset_version`.
- Provide language (BCP-47), complexity rationale, intent, expected answer type, evaluation criteria.
- Mark sensitivity; exclude sensitive queries from cloud execution unless explicitly approved.
- Compute `checksum_sha256` over canonical record content excluding checksum field.
- Validate with schema/validation tooling before use.
- Run exact/normalized/near-duplicate detection and record human review decisions for flagged candidates.
- Ensure pilot coverage: 8 intents x 3 complexities for 24-query pilot.

## Privacy and storage
- Private-by-default. Actual research queries/reference answers/raw responses/private assessments stay outside the public repository in approved external evidence storage: `~/Documents/CortexRoute-evidence/stage-4/`.
- A path outside the repository is not sufficient protection by itself; use storage safeguards (restricted permissions, symlink/path traversal prevention, safe IDs, atomic writes).
- Publish sanitized summaries only after explicit approval.

## Template and workflow
- Use `scripts/research_dataset.py template` to generate a blank CSV/spreadsheet-compatible authoring template.
- Use `scripts/research_dataset.py import` to convert completed CSV into validated JSONL records.
- Use `scripts/research_dataset.py validate` to run schema, checksum, referential integrity, coverage, duplicate, and leakage checks.
- Use existing `BenchmarkQuery` and `QueryAnnotation` schemas in `src/cortexroute/research/schemas/`.
