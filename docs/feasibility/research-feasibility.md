# Research and Dataset Feasibility

> **Evidence status:** `[Implemented]` Stage 1 research feasibility assessment, dated 2026-11-29.
>
> **Document type:** Engineering feasibility record, not an academic report chapter. No result, citation, novelty claim, or measured finding is asserted here.

## Feasibility conclusion

Research is **conditionally feasible** with simulation-first development and locally observed Ollama models. Empirical conclusions are blocked until an approved dataset, quality protocol, provider access, and preserved experiments exist. No suitability label, model ranking, or routing improvement is established at this stage.

## Research questions and hypotheses

The study retains the questions and hypotheses in the root blueprint (sections 7 and 8). They remain questions, not results:

| ID | Question |
|---|---|
| RQ1 | Which decision-time query features are useful for predicting task type and complexity? |
| RQ2 | Can model-suitability labels be derived from measured provider behavior and documented quality judgments with acceptable consistency? |
| RQ3 | How do candidate ML classifiers compare under leakage-safe validation? |
| RQ4 | Does ML routing outperform fixed and rule-based baselines on held-out queries? |
| RQ5 | How do strategies differ across cost, quality, latency, reliability, and fallback rate? |
| RQ6 | Do bounded retries and fallback improve completion without unacceptable cost or latency? |
| RQ7 | Can offline contextual bandit experiments justify adaptive routing without live-traffic risk? |

Hypotheses H1–H7 are defined with null forms, alternative forms, and primary metrics in the blueprint. Each requires a held-out test set and a predefined metric. No hypothesis is accepted or rejected in Stage 1.

## Original benchmark query preparation

- The benchmark should be built primarily from **original queries authored for this project** under a documented protocol: author instructions, task-type intent, complexity intent, decision-time context, and expected evaluation method.
- Original queries must be versioned with author date, author role, source description, and content hash.
- Any externally sourced query set must be recorded separately with its source, license, retrieval date, and permitted uses.
- Synthetic or template-generated queries are `[Simulated]`; they are acceptable for pipeline tests and pilot dry runs, but not for final evaluation.
- No dataset was downloaded or generated during Stage 1.

## Dataset sourcing, licensing, and redistribution

| Requirement | Decision |
|---|---|
| License register | Every source must have a recorded license, attribution requirement, and redistribution permission before inclusion. |
| Redistribution | No query text, model output, or derived dataset may be committed unless redistribution is explicitly permitted. |
| Controlled storage | Raw responses and source datasets stay in ignored local evidence storage; only approved manifests and derived summaries enter version control. |
| PII handling | Queries are screened for personal data; redaction defaults apply before storage or logging. |
| Provenance | Dataset version, creation date, source descriptions, checksums, and transformation steps are recorded in a manifest. |
| Stage 1 status | `[Pending Decision]` for concrete datasets and licenses; none selected or downloaded. |

## Task and complexity taxonomy

A taxonomy must be fixed before labeling and versioned with the rubric. Proposed dimensions `[Proposed]`:

- **Task type:** factual question answering, summarization, reasoning, instruction following, extraction/classification, code-related tasks, and creative/open-ended generation.
- **Complexity:** simple, moderate, and hard, defined by decision-time observable properties such as required reasoning depth, input length bands, domain specificity, output constraints, and ambiguity.
- **Capability tags:** text-only versus multimodal needs, structured-output needs, and long-context needs, recorded as catalog capabilities and verified only when measured.

Taxonomy definitions must be applied by documented annotator instructions. Complexity labels must not depend on post-execution outcomes.

## Experiment-derived suitability labels

- Suitability labels should be derived from executed runs with complete metadata: provider, exact served model, parameters, response, quality score, latency, cost basis, and failure status.
- A label derived from a routing rule or a catalog claim is a **proxy label**, not ground truth, and must be marked `[Estimated]` or `[Simulated]` accordingly.
- Failed and timed-out requests are retained as reliability evidence, not silently dropped.
- Automated judge scores are `[Automated Score]` until human validation is documented.
- Simulated or rule-generated labels must never be substituted for empirical evidence in the final research evaluation.

## Evidence and score taxonomy

| Class | Permitted use | Final-evaluation use |
|---|---|---|
| `[Measured]` | Preserved execution outcomes and latencies. | Allowed with complete run metadata. |
| `[Estimated]` | Planning inputs, catalog-derived cost projections. | Must be labelled; not a measured result. |
| `[Automated Score]` | Rubric implementation or judge-model score with documented method. | Allowed only with method, version, and limitation record. |
| `[Human Validated]` | Human-reviewed score under a documented rubric. | Preferred where feasible. |
| `[Simulated]` | Mock providers, synthetic queries, pipeline tests. | Never used as final evidence. |

## Quality rubrics and human-validation feasibility

- One rubric version per evaluation phase, with criteria, scoring scale, annotator instructions, and examples.
- Feasibility checks required before committing to human validation: annotator availability, time budget, blind review procedure, and agreement measurement (for example, Cohen's kappa or Krippendorff's alpha where applicable).
- If human validation is not feasible, the limitation must be stated explicitly and automated scores must remain labelled `[Automated Score]`.
- Human scores must not be claimed until a documented review has actually occurred.

## Independent group-aware splits

- Assign queries to duplicate groups by content hash and near-duplicate similarity before splitting.
- Split by **group**, never by individual row, so paraphrases and templates cannot cross boundaries.
- Training: fitting and cross-validation. Validation: model selection, thresholds, and utility calibration. Test: final evaluation only.
- Freeze the held-out test set before pilot results are promoted into final evaluation; the test set must not be used for iterative debugging or rubric changes.
- Record split seed, group IDs, dataset version, and checksum in the manifest.

## Duplicate and near-duplicate detection

- Canonicalize whitespace, casing, and punctuation before exact hashing.
- Apply near-duplicate detection (for example, normalized similarity thresholds) and assign group IDs; the threshold is `[Pending Decision]` until validated on the actual dataset.
- Re-run checks after every dataset revision and record the revision in the manifest.
- Near-duplicates detected across external sources and original queries must share a group.

## Leakage prevention

- Features must be available at decision time; no post-execution field may be an input feature.
- Historical performance features use as-of timestamps and only outcomes that existed before the decision.
- Outcome-derived quality, cost, latency, failure, and fallback fields are excluded from training features for the decision being evaluated.
- Rubric changes and utility weights are calibrated on training/validation data only.
- Leakage checks are repeated after feature or dataset changes.

## Candidate lightweight classifiers

Candidates `[Proposed]`, all `[Unverified]` until installed and tested in isolation:

| Candidate | Use | Status |
|---|---|---|
| Logistic regression | Interpretable multiclass baseline for task/complexity prediction. | `[Proposed]` |
| Linear SVM | Tabular text-feature baseline. | `[Proposed]` |
| Decision tree | Interpretable rule-like comparator. | `[Proposed]` |
| Random forest | Nonlinear comparator with modest tuning. | `[Proposed]` |
| Gradient-boosted trees | Strong tabular comparator if compatible and affordable. | `[Proposed]` |
| Naive Bayes | Simple text-feature baseline. | `[Proposed]` |

Selection must be based on leakage-safe validation performance and resource cost, not library popularity. `scikit-learn` is not installed in the observed environment, so classifier feasibility depends on Stage 2 isolated compatibility testing.

## Baselines and routing strategies

| Strategy | Definition | Status |
|---|---|---|
| Fixed model | One named model for all queries; several fixed models compared separately. | `[Planned]` |
| Rule based | Deterministic task/complexity rules mapped to models. | `[Planned]` |
| ML routing | Classifier-selected model from training/validation evidence. | `[Planned]` |
| Multi-objective routing | Utility-constrained selection calibrated on validation data. | `[Planned]` |
| Offline bandit | Optional offline-adaptive policy using logged or simulated feedback. | `[Planned]` / `[Pending Decision]` |

Rule-derived labels used to train an ML router are proxy labels for pilot work only; the final comparison must use evidence-derived labels.

## Multi-objective calibration

- Define utility weights, normalization bounds, and constraints in versioned configuration files.
- Calibrate weights and thresholds on training and validation evidence only.
- Report Pareto trade-offs alongside scalar utility; never hide a latency or cost regression inside a single score.
- Freeze the utility configuration before held-out evaluation.

## Metrics

- **Quality:** rubric score, automated score, and human-validated score reported separately with their versions.
- **Latency:** mean, median, and P95, with local and cloud timings separated.
- **Cost:** catalog-derived estimates labelled `[Estimated]`; actual billing only if verified and approved.
- **Reliability:** success rate, timeout rate, failure taxonomy counts, and fallback rate.
- **Classification:** accuracy, macro-F1, confusion matrices, and agreement measures where applicable.
- **Routing utility:** predefined utility under constraints, with confidence intervals.

Failed requests are included in reliability and utility analysis; they are not excluded to improve apparent quality.

## Pilot experiments and held-out evaluation

- Pilot experiments use simulation and, if explicitly approved, a small local-only run; they validate instrumentation, schemas, and rubric application.
- Pilot results are `[Simulated]` or preliminary `[Measured]` evidence for pipeline validation only.
- The independent held-out test set is evaluated once after models, rubric, and utility configuration are frozen.
- No pilot query or derived label may be reused as held-out evidence.

## Reproducibility

Required artifacts per run: run ID, config snapshot, dataset version and checksum, split seed, global and experiment seeds, provider/model metadata, rubric version, utility config version, code revision, artifact manifest, and result summaries. Artifacts must be preserved in ignored local evidence storage with approved summaries promoted to version control.

## Statistical analysis requirements and limitations

- Use paired comparisons where the same queries are evaluated by multiple strategies.
- Report confidence intervals and effect sizes, not only point estimates.
- Predefine primary metrics and handle multiple comparisons explicitly to avoid selective reporting.
- Treat provider catalogs, model revisions, and pricing as non-stationary; record snapshots for every run.
- Acknowledge small-sample limits, judge bias, annotator disagreement, and local CPU-only variability.
- Statistical significance does not establish research novelty or generalizability beyond the benchmark.

## Integrity constraints

1. No fabricated results, citations, provider capabilities, or research novelty.
2. No simulated or rule-generated labels as a substitute for empirical evidence in final evaluation.
3. No measured claim without preserved artifacts.
4. No academic report chapters generated from these engineering records.
5. AI-assisted implementation and documentation permissions remain `[Pending Decision]` under the mentor's originality requirements.
