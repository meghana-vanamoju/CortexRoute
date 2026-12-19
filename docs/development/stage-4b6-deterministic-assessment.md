# Stage 4B.6 deterministic assessment (objective checks, blinded outputs)

Status: **objective deterministic assessment tooling and definitions v2** for the Stage 4B.5 lightweight-cohort pilot (72 empirical observations: 24 queries × 3 verified lightweight models). This stage produces **text/structure facts only**. It does not produce quality scores, rubric ratings, suitability labels, or any claim of human review.

## Why this exists

The approved frozen pilot (`pilot-v1`, 24 items) names its deterministic checks, e.g. `mentions_chlorophyll`, but the frozen dataset contains **no machine-readable definitions** for those names — they are bare strings. Stage 4B.6 therefore had to supply an audited, versioned definition file before any check could be executed mechanically. The definitions are agent-authored, bound to the frozen annotation file by SHA-256, and independently audited; they are configuration, not evidence.

Human assessment remains owner-only. Subjective checks are **never auto-scored**: they are emitted as a blinded review queue with `passed=None` semantics (`assessability="subjective"`).

## Artifacts

| Path | Role |
|---|---|
| `configs/research/deterministic-checks.v1.json` | Frozen check definitions (73 distinct names = 42 objective + 31 subjective) bound to the frozen annotations by SHA-256, plus an explicit `evaluation_semantics` section. |
| `src/cortexroute/research/evaluation/check_definitions.py` | Loader/validator. Rejects unknown assessability/kind combinations, non-objective kinds for objective checks, subjective checks that are not `human_review`, and unexpected top-level keys. |
| `src/cortexroute/research/evaluation/objective_checks.py` | Safe evaluator. Bounded string/regex/table-structure operations only. |
| `scripts/research_deterministic_assessment.py` | Offline CLI (`evaluate`). No inference, no network. |
| `tests/unit/research/test_stage4b6_objective_checks.py` | Unit and CLI tests, including adversarial fixtures. |

## Safety properties

- **No code execution.** There is no `eval`, `exec`, `subprocess`, or `import` of model-generated code anywhere in the evaluator. Generated code correctness checks (`corrected_function_returns_expected_sum`, `corrected_function_passes_assertions`) are **subjective** precisely because verifying them would require executing generated code.
- **No scoring.** The evaluator returns `passed=True`/`False` for objective checks and `passed=None` for subjective checks. It never produces a rating, a percentage, a label, or a rank.
- **Frozen annotation binding.** The CLI refuses to run if `definitions.source_annotations_sha256` does not equal the SHA-256 of the annotations file it was given.
- **Response-artifact integrity.** Every assessed observation is re-verified against the preserved response artifact before its text is assessed: the artifact file checksum must equal the recorded `response_sha256`, the artifact's `response_text` must equal the aggregated text, and the artifact's `observation_id`, `execution_purpose`, `evidence_provenance` and `success` flag must agree. Any mismatch aborts the run.
- **Eligibility filtering.** Only observations with `execution_purpose=empirical`, `evidence_class=inference_observed` and `status=success` are assessed. Verification, simulation, mock and offline-test records are excluded by construction; skipped counts are recorded in the manifest rather than silently dropped.

## Blinding contract

The emitted review artifacts contain only `blinded_id`, `query_id`, `response_sha256` and check outcomes (plus response text for subjective review items). They contain **no** observation id, response artifact path, provider name, model name, digest, latency, usage or cost. The CLI asserts this before writing, and the assertion also scans for provider/model name tokens.

The `blinded_id` → `observation_id` join is written to a separate, explicitly classified private file (`private-observation-index.json`, mode 0600) inside the private output directory (mode 0700). The join file must not be shared with reviewers.

`query_id` is model-independent by construction (frozen pilot query ids), so retaining it in blinded outputs does not disclose which model produced a response.

## Evaluation semantics (authoritative)

The `evaluation_semantics` block in the definition file is normative; the evaluator implements it.

| Kind | Semantics |
|---|---|
| `contains_any` / `contains_all` | Literal case-fold-aware substring match, unless `matching=word` (word-boundary regex). |
| `all_groups` | Each group entry is a **regular expression** evaluated with `re.search`; `flags` apply to all entries. Groups are AND-ed, entries within a group OR-ed. Plain literals are valid regexes. |
| `regex` | `re.search` with the configured pattern and flags. |
| `forbidden` | Word-boundary regex; the check passes when none of the listed words/phrases occurs as a whole word. |
| `numeric_present` | Boundary-aware literal match: a value matches only when not adjacent to another digit, and not followed by `.`/`/` plus a digit. Supports spaced fractions and Unicode fraction glyphs as literal alternatives. |
| `word_count` | Unicode word tokens matching `\b[\w'-]+\b`. |
| `sentence_count` | Terminators `[.!?।]` followed by whitespace or end of text. |
| `line_count` | Non-empty lines after splitting on line breaks. |
| `bullet_count` | Non-empty lines beginning with optional whitespace then `-` or `*` followed by whitespace. |
| `char_count` | Occurrence count of the configured single character. |
| `each_nonempty_line_regex` | Every non-empty line must match the configured pattern. |
| `table_columns` | Pipe-delimited rows after the Markdown separator row; outer empty cells ignored. |
| `table_sorted_desc` | `numeric_column` is a **0-based** index into parsed rows; values parsed as floats and checked non-increasing. |

Supported flags: `ignore_case` (applied to `regex`, `all_groups`, `forbidden`, `contains_any`, `contains_all`).

## Usage

```bash
uv run python scripts/research_deterministic_assessment.py evaluate \
  --observations <observations.jsonl> \
  --annotations <frozen>/annotations.jsonl \
  --mapping <private-mapping.json> \
  --definitions configs/research/deterministic-checks.v1.json \
  --response-root <scope>/evidence-root \
  --out-dir <private-output-dir>
```

`--response-root` is required and repeatable: it points at the evidence roots that contain the preserved `responses/` artifacts referenced by `response_artifact_ref`. The mapping file may be a JSON array (as produced by the Stage 4B.1 assessment workflow) or JSONL.

## Known limitations

- The 42 objective checks are **text/structure proxies** for the frozen annotation's named checks. A passing check does not mean the answer is correct, complete or relevant; only the owner/human review of the subjective queue can establish rubric-level judgements.
- Definitions are agent-authored from the frozen check names and reference answers. They were independently audited and corrected twice, but they remain a curated artifact, not an owner-approved rubric.
- The `mentions_*` family is presence-based. Co-occurrence checks that cannot distinguish assertion from negation or question were reclassified as subjective rather than approximated with looser patterns.
- One pilot query has 24 answered attempts per model; the pilot is exploratory and cannot establish generalization.
- Local Ollama API billing is "not applicable", not zero compute cost. No latency/cost metadata is emitted by this stage at all.
