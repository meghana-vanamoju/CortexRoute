# Stage 4B.1 Offline Preparation Workflow

This workflow is offline-only. It uses synthetic fixtures/mock or simulated observations for development validation. No real provider inference, no credentials, no `EvidenceMode.REAL` in existing runner.

## 1. Dataset authoring template

```bash
uv run python scripts/research_dataset.py template \
  --output ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/authoring-template.csv \
  --dataset-version pilot-v1
```

Fill the CSV with genuinely human-authored queries (24 rows for pilot: 8 intents x 3 complexities). Do not represent AI-generated queries as human-authored.

## 2. Import CSV to validated JSONL

```bash
uv run python scripts/research_dataset.py import \
  --csv ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/authoring-template.csv \
  --queries-out ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/queries.jsonl \
  --annotations-out ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/annotations.jsonl \
  --overwrite
```

## 3. Validate dataset

```bash
uv run python scripts/research_dataset.py validate \
  --queries ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/queries.jsonl \
  --annotations ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/annotations.jsonl \
  --dataset-version pilot-v1 \
  --report-out ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/validation-report.json \
  --duplicate-reviews-out ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/duplicate-reviews.json \
  --overwrite
```

If duplicates/near-duplicates are flagged, review `duplicate-reviews.json`, set `review_status` to `accepted|rejected|merged`, then rerun validation with `--duplicate-reviews`.

## 4. Group-aware split manifest

```bash
uv run python scripts/research_dataset.py split \
  --queries ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/queries.jsonl \
  --annotations ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/annotations.jsonl \
  --dataset-version pilot-v1 \
  --split-id split-pilot-v1 \
  --seed 42 \
  --output ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/split-manifest.json \
  --overwrite
```

## 5. Blinded assessment packets (after observations exist)

Observations must be produced by an approved offline/mock/simulated workflow in this milestone. No real provider inference.

```bash
uv run python scripts/research_assessment.py packets \
  --observations ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/observations.jsonl \
  --queries ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/queries.jsonl \
  --annotations ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/annotations.jsonl \
  --rubric configs/research/rubric.v1.json \
  --seed 42 \
  --packets-out ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/assessor-packets.jsonl \
  --mapping-out ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/private-mapping.json \
  --template-out ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/assessment-template.csv \
  --overwrite
```

`private-mapping.json` is sensitive and must remain outside public repo. Assessor receives packets/template only (no model IDs/latency/cost).

## 6. Import completed assessments

```bash
uv run python scripts/research_assessment.py import \
  --csv ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/assessment-template.csv \
  --mapping ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/private-mapping.json \
  --rubric configs/research/rubric.v1.json \
  --rubric-version v1 \
  --assessments-out ~/Documents/CortexRoute-evidence/stage-4/pilot-v1/assessments.jsonl \
  --overwrite
```

## Evidence rules
- Synthetic fixtures/mock/simulated observations are development-only, not empirical evidence.
- Automated assessments must not be represented as human assessments.
- Missing quality scores must not be silently imputed.
- Raw responses/queries/private notes stay outside public repo.
