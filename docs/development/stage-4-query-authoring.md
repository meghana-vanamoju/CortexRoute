# Stage 4 Query Authoring Instructions

## Purpose
Researchers author/approve actual pilot and research queries. Synthetic fixtures in
`data/research/fixtures/` are software testing fixtures only.

## Requirements
- Human-authored or human-approved with provenance (`source_type`, `created_by`, `source_ref`).
- No copyrighted dataset scraping without explicit approval.
- No AI-generated fixtures misrepresented as human original research.
- Assign stable `query_id`, `group_id` (shared for paraphrases/templates), `dataset_version`.
- Provide language, complexity rationale, intent, expected answer type, evaluation criteria.
- Mark sensitivity; exclude sensitive queries from cloud execution unless explicitly approved.
- Compute `checksum_sha256` over canonical record content excluding checksum field.
- Validate with schema/validation tooling before use.

## Template
Use `BenchmarkQuery` and `QueryAnnotation` schemas in `src/cortexroute/research/schemas/`.
