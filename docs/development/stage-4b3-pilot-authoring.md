# Stage 4B.3 pilot dataset authoring guide

This guide prepares the original 24-query pilot for CortexRoute. It supports a
strict human-authored pilot and an explicitly declared AI-assisted pilot that
stays ineligible for empirical execution until a real human reviewer approves
the exact content. It documents the tooling and the private workspace
conventions. It does not contain research questions, reference answers, or
completed annotations.

## Purpose and scope

The `pilot-v1` dataset exists to validate the research methodology and the
authoring, validation, and review workflow. It is not a generalizable benchmark.

- Exactly 24 queries: one per canonical intent and complexity combination
  (8 intents x 3 complexities).
- Exactly one annotation per query.
- Every record keeps `split = pilot`.
- The pilot is development-only. No `train`, `validation`, or `test` split is
  produced in this stage, and no performance claim may be made from it.
- Expanded evaluation data must be authored or curated independently later, with
  group-aware splits designed for that dataset.

Limitations:

- 24 queries cannot support generalizable routing-performance estimates.
- A four-query "test" subset would not be statistically meaningful.
- The pilot can validate process quality and surface tooling gaps. It cannot
  establish model superiority, ranking, or production readiness.
- Single-author annotation is a known limitation and must be disclosed.

## Canonical identifiers

Intents (`QueryIntent`):

1. `general_knowledge`
2. `math_reasoning`
3. `programming_debugging`
4. `logical_reasoning`
5. `summarization`
6. `language_translation`
7. `creative_writing`
8. `instruction_following`

Complexities (`QueryComplexity`): `simple`, `moderate`, `complex`.

Dataset version: `pilot-v1`. Split: `pilot`.

## Private workspace

Approved candidate location:

```text
~/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/
```

The workspace is created outside the repository with directory mode `0700`.
Files use mode `0600`. Existing evidence must never be overwritten. The
workspace contents are private and must not be committed.

Expected private files:

| File | Purpose |
|---|---|
| `authoring-template.csv` | Immutable blank 24-row template. |
| `authoring-completed.csv` | Owner-editable copy. Never overwrite an existing copy. |
| `authoring-log.md` | Per-query authoring, verification, and calibration notes. |
| `sensitivity-review.md` | Manual sensitivity review record. |
| `provenance.md` | Authorship declaration and tooling record. |
| `queries.jsonl` | Imported query records (after authoring). |
| `annotations.jsonl` | Imported annotation records (after authoring). |
| `duplicate-reviews.json` | Duplicate review decisions (after validation). |
| `validation-report.*.json` | Validation reports (after validation). |
| `checksums.sha256` | SHA-256 file checksums (after final validation). |
| `frozen/` | Read-only frozen copies. |

The repository must not contain raw pilot queries, reference answers,
annotations, review notes, or private identities.

## Required and optional CSV fields

The template has 24 columns. Keep the header, column order, and all 24 rows
intact.

| Field | Required | Notes |
|---|---|---|
| `query_id` | yes | Keep the generated canonical ID. |
| `group_id` | yes | Defaults to `grp-<query_id>`. Use a shared group for genuinely related queries. |
| `dataset_version` | yes | Must remain `pilot-v1`. |
| `split` | yes | Must remain `pilot`. |
| `language` | yes | BCP-47 tag. `en` unless the owner authors another language. |
| `query_text` | yes | Original human-authored query. Do not copy from benchmarks or websites. |
| `source_type` | yes | `human_authored` for the human pilot; `ai_assisted_draft` for an unreviewed AI-assisted draft; `human_approved` only after genuine human review. This is a declaration, not proof. |
| `source_ref` | no | Private authoring-log reference only. Do not put public URLs or benchmark names here. |
| `created_by` | yes | Stable owner identity or pseudonym. |
| `created_at_utc` | yes | Actual owner authoring timestamp in UTC. The template leaves this blank deliberately. |
| `content_policy` | yes | Must be `approved_research_private`. |
| `annotation_id` | yes | Keep the generated canonical ID. |
| `annotation_version` | yes | `ann-v1`. |
| `intent` | yes | Pre-filled canonical intent. |
| `complexity` | yes | Pre-filled canonical complexity. |
| `complexity_rationale` | yes | 3-2000 characters. Describe observable task properties, not model performance. |
| `expected_answer_type` | yes | `exact`, `structured`, `rubric`, `code`, `translation`, `summary`, or `creative`. |
| `reference_answer` | no | Required only when the task has a verifiable answer. Must be authored independently. |
| `evaluation_criteria` | yes | Pipe-separated list, at least one item. Prefer rubric-aligned names. |
| `deterministic_checks` | no | Pipe-separated descriptive labels. These are not executed by the current tooling. |
| `capability_requirements` | yes | Pipe-separated list; defaults to `text`. |
| `sensitivity_class` | no | `low`, `moderate`, or `high`; defaults to `low`. |
| `annotator_id` | yes | Owner or documented reviewer identity/pseudonym. |
| `annotated_at_utc` | yes | Actual annotation timestamp in UTC. The template leaves this blank deliberately. |

`source_type = human_authored` and `content_policy = approved_research_private`
are the human-authored template defaults. They are declared metadata. They do
not prove authorship, originality, or safety.

## AI-assisted pilot provenance

The default strict pilot remains human-authored only. AI-generated content must
never be represented as exclusively human-authored. To prepare an AI-assisted
pilot, declare the mode explicitly and keep the provenance record truthful.

Allowed `source_type` transitions for an AI-assisted pilot:

1. `ai_assisted_draft`: generated by a named tool or model. It requires
   `human_review_status = pending`, contains no reviewer or approval evidence,
   and is ineligible for empirical execution.
2. `human_approved`: promoted only after a real human reviews the exact content.
   It requires a reviewer, review and approval timestamps, an approval
   statement, and the exact query and annotation dataset SHA-256 checksums.

The repository's `--pilot-provenance` and `--provenance-record` options enforce
this:

- `--pilot-provenance human_authored` requires no provenance record and keeps
  the historical human-authored contract.
- `--pilot-provenance ai_assisted_draft` requires a matching provenance record
  with `status = draft` and reports `authorship_status =
  unapproved_ai_assisted_draft`.
- `--pilot-provenance human_approved` requires a matching approved provenance
  record whose checksums match the current dataset files. The report carries
  content-bound `authorship_approval` evidence.

Any dataset edit after approval changes the file checksums and invalidates the
approval. Re-run `import` and `validate` and obtain fresh approval for the new
content. Drafts and approved AI-assisted content remain rejected by
`load_and_validate_bound_inputs` unless the caller passes the explicit
`allow_ai_assisted_draft=True` (drafts only, non-empirical) or
`allow_human_approved_ai=True` (approved content with a bound report) opt-in.
The provenance record does not prove the reviewer's identity and cannot replace
institutional review.

## Authoring workflow

1. Confirm the institution's originality and AI-assistance policy. Do not assume
   that AI-generated research content is permitted.
2. Work from `authoring-completed.csv`, never from `authoring-template.csv`.
3. Author one query per cell. Do not add, remove, or reorder rows.
4. Fill `query_text`, `created_by`, `created_at_utc`, `complexity_rationale`,
   `annotator_id`, and `annotated_at_utc`.
5. Choose `expected_answer_type` and, where appropriate, author a reference
   answer independently.
6. Set evaluation criteria and capability requirements.
7. Classify sensitivity honestly.
8. Group related queries with a shared `group_id`.
9. Record per-query decisions and verification methods in `authoring-log.md`.
10. Complete `sensitivity-review.md` manually.
11. Import, validate with `--strict-pilot`, review duplicates, and re-import
    after any edit.
12. Complete `provenance.md` personally. No tool can attest authorship for you.

### AI-assisted draft workflow

1. Confirm the institution permits AI-assisted drafting for this research.
2. Record the generating tool or model, timestamp, and generation method in
   `provenance.md` and `authoring-log.md`.
3. Set every row to `source_type = ai_assisted_draft` and create a matching
   private provenance record with `status = draft`, `human_review_status =
   pending`, and the current dataset checksums.
4. Run draft validation with `--pilot-provenance ai_assisted_draft`. The report
   must show `authorship_status = unapproved_ai_assisted_draft`.
5. Keep the draft ineligible for empirical execution until a real human reviewer
   checks the exact queries, answers, rationales, and any translation.
6. Only after genuine review, create a separate approved provenance record with
   reviewer, timestamps, approval statement, and matching checksums. Change the
   rows to `source_type = human_approved` and re-import.
7. Validate with `--pilot-provenance human_approved`. Any later edit to the CSV
   or JSONL invalidates the approval and requires fresh review.

## Editing CSV safely

Use a spreadsheet application (for example LibreOffice Calc) or a CSV-aware
editor already installed on the machine. Do not install additional software.

- Open the CSV as comma-separated UTF-8 and keep the header row.
- Do not reorder, rename, add, or delete columns.
- Do not add or delete the 24 data rows.
- Keep pipe-separated multi-value fields on one line, using `|` with no spaces
  required around it.
- For queries or code snippets that contain commas, quotes, or newlines, use the
  spreadsheet's normal cell editing. It will quote the field correctly.
- Do not edit the raw CSV with naive find-and-replace or line-based tools: that
  can break quoted multiline query text, embedded commas, and code snippets.
- Save as CSV (UTF-8). Re-open the file and confirm exactly 24 data rows before
  importing.
- After import, confirm `queries` and `annotations` each report `count=24`.

## Category guidance

These are authoring dimensions, not example questions.

| Intent | What to vary | Typical verifiable evidence |
|---|---|---|
| `general_knowledge` | Breadth of explanation, number of linked facts | Key-fact rubric or canonical short answer verified from a reliable source. |
| `math_reasoning` | Number of steps, units, multi-part conditions | Independently derived final answer and concise derivation, re-checked by another method. |
| `programming_debugging` | Number of interacting defects, state/concurrency, tests | Corrected code, explanation, and tests verified in the owner's own environment. |
| `logical_reasoning` | Number of constraints, elimination depth, consistency proof | Step-by-step derivation or case enumeration. |
| `summarization` | Source length, number of key points, format/length constraint | Required-point list and length bounds, not one exact summary. |
| `language_translation` | Register, terminology, ambiguity, format | Independently authored translation; qualified reviewer for unfamiliar language pairs. |
| `creative_writing` | Form, audience, tone, structure, explicit constraints | Required-elements checklist and rubric; no single exact answer. |
| `instruction_following` | Number and interaction of checkable constraints | Expected structure/checklist, format checks, length bounds. |

Avoid unstable trivia, ambiguous rounding, copyrighted source text without
permission, personal data, secrets, and imitation of a specific living author.

## Complexity definitions

Define complexity by observable task properties, not by whether a particular
model solves it.

| Level | Reasoning steps | Input | Constraints | Verification |
|---|---|---|---|---|
| `simple` | 1 step or a single fact | Short | 0-1 | One easy check |
| `moderate` | 2-4 steps | Moderate | 2-4 | Domain knowledge or several checks |
| `complex` | 5+ steps or multi-part | Long or structured | 5+ interacting | Expert judgment or multiple independent checks |

Calibrate all 24 rationales side by side before import and record the calibration
in `authoring-log.md`.

## Independent reference-answer verification

- Math: derive the answer independently, record the final answer and derivation,
  and re-check with an alternative method.
- Programming: verify the corrected code and tests in the owner's own
  environment. The repository's deterministic checker is syntax-only and does
  not execute code.
- Translation: use a qualified reviewer for language pairs the owner cannot
  verify. Record that provenance privately.
- General knowledge, logical reasoning, structured tasks: use a reliable source
  or independent derivation. Record the method privately.
- Summarization: define required points and length bounds instead of one exact
  summary.
- Creative writing: define required elements and rubric criteria; set
  `correctness` to `not_applicable` during later assessment.
- Never derive reference answers from the models being evaluated.
- Never put private verification sources or reference answers in tracked files.

## Query grouping and leakage

The template creates one group per query (`grp-<query_id>`). This is safe for
unrelated queries but not for related variants.

- If two queries test the same underlying task, share a `group_id`.
- If a near-duplicate pair is retained after review, strict validation requires
  the pair to share a `group_id`.
- If a duplicate is merged, edit or remove the redundant query and re-import.
- Do not rely on automatic grouping. The dataset tooling does not infer groups
  from similarity.

## Strict pilot validation

Strict mode is enabled with `--strict-pilot`. It enforces:

- exactly 24 query records and 24 annotation records;
- exactly one annotation per query;
- all 8 intents and all 3 complexities;
- exactly one query per intent-complexity cell;
- no missing or duplicated coverage cells;
- no duplicate query or annotation IDs;
- no broken annotation-to-query references;
- `source_type` matches the declared provenance mode: `human_authored` by
  default, or `ai_assisted_draft` / `human_approved` when
  `--pilot-provenance` and `--provenance-record` are supplied;
- `content_policy = approved_research_private`;
- `dataset_version = pilot-v1`;
- `split = pilot` on queries and annotations;
- query/annotation version and split consistency;
- valid annotation relationships;
- review metadata and content-bound fingerprints for near-duplicates;
- shared `group_id` for retained near-duplicate pairs.

In strict mode, exact and normalized duplicates remain errors even if a review
status was assigned. A `merged` decision is only valid after the duplicate
content has actually been changed or removed and re-imported.

Strict mode does not prove authorship or originality. It checks declared
metadata and internal consistency only.

## Duplicate review

1. Run validation with `--duplicate-reviews-out` to emit a review template.
2. Inspect every `exact_duplicate`, `normalized_duplicate`, and
   `near_duplicate_candidate` finding.
3. Keep `finding_fingerprint` unchanged. It binds the decision to the reviewed
   query content.
4. Set `review_status` to `accepted`, `rejected`, or `merged`.
5. For strict mode, provide `reviewer`, `reviewed_at_utc`, and `notes`.
6. Re-run validation with `--duplicate-reviews`.
7. Fix duplicates by editing the CSV, re-importing, and re-validating. Do not
   hand-edit JSONL records unless the tooling explicitly requires it.

Review semantics:

- `rejected`: false positive; the queries are genuinely distinct.
- `accepted`: similarity is intentional; both queries are retained. In strict
  mode, retained near-duplicates must share a `group_id`.
- `merged`: variants consolidated. The finding must disappear after re-import.

## Sensitivity review

Complete `sensitivity-review.md` manually for every query:

- declared sensitivity class;
- personal-data review;
- copyrighted or third-party text review;
- harmful or unsafe content review;
- credential/secret review;
- content-policy decision;
- reviewer, timestamp, and notes.

High-sensitivity content must remain private. If it cannot be handled safely,
revise or replace it. Do not mark a review complete without a written rationale.

## Supported commands

Run from the repository root.

Generate the blank template:

```bash
uv run python scripts/research_dataset.py template \
  --output "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/authoring-template.csv" \
  --dataset-version pilot-v1
```

Import the completed CSV:

```bash
uv run python scripts/research_dataset.py import \
  --csv "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/authoring-completed.csv" \
  --queries-out "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/queries.jsonl" \
  --annotations-out "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/annotations.jsonl"
```

First strict validation and duplicate-review template:

```bash
uv run python scripts/research_dataset.py validate \
  --queries "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/queries.jsonl" \
  --annotations "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/annotations.jsonl" \
  --dataset-version pilot-v1 \
  --report-out "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/validation-report.initial.json" \
  --duplicate-reviews-out "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/duplicate-reviews.json" \
  --strict-pilot
```

Final strict validation with completed duplicate reviews:

```bash
uv run python scripts/research_dataset.py validate \
  --queries "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/queries.jsonl" \
  --annotations "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/annotations.jsonl" \
  --dataset-version pilot-v1 \
  --report-out "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/validation-report.final.json" \
  --duplicate-reviews "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/duplicate-reviews.json" \
  --strict-pilot
```

Unapproved AI-assisted draft validation (non-empirical, human review pending):

```bash
uv run python scripts/research_dataset.py validate \
  --queries "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/queries.jsonl" \
  --annotations "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/annotations.jsonl" \
  --dataset-version pilot-v1 \
  --report-out "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/validation-report-draft.json" \
  --strict-pilot \
  --pilot-provenance ai_assisted_draft \
  --provenance-record "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/provenance.json"
```

Human-approved AI-assisted validation (only after genuine review of the exact
content):

```bash
uv run python scripts/research_dataset.py validate \
  --queries "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/queries.jsonl" \
  --annotations "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/annotations.jsonl" \
  --dataset-version pilot-v1 \
  --report-out "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/validation-report-approved.json" \
  --strict-pilot \
  --pilot-provenance human_approved \
  --provenance-record "$HOME/Documents/CortexRoute-evidence/stage-4b3/pilot-v1/provenance-approved.json"
```

Exit code `0` means pass; exit code `2` means validation failed. Do not
auto-repair or ignore a failure.

## Versioning and freezing

- `pilot-v1` is immutable once frozen.
- Any content change after freeze creates `pilot-v2`. Never overwrite `pilot-v1`.
- Record SHA-256 checksums for the completed CSV, imported JSONL, review files,
  validation reports, and any other private evidence.
- Copy frozen files to `frozen/` and make them read-only.
- Record the repository commit used for tooling in `provenance.md`.
- Only sanitized metadata may be committed, and only with explicit owner
  approval. Raw queries, reference answers, annotations, review notes, and
  identities must never be committed.

## What not to do

- Do not generate research questions or reference answers with an AI assistant.
- Do not fabricate authorship, timestamps, reviewer identities, or review
  decisions.
- Do not copy public benchmark questions.
- Do not add a `train`/`validation`/`test` split or a provisional split manifest
  in this stage.
- Do not weaken validation, skip duplicate review, or publish private evidence.
- Do not expose private query text in ordinary terminal output or logs.
