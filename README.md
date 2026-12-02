# CortexRoute — Intelligent AI Model Routing and Inference Optimization Platform

> **Document type:** Master engineering blueprint. This README is not an academic report, literature review, or experimental results paper.
>
> **Current stage:** `[Implemented]` Stage 0 repository initialization, Stage 1 requirements/technical feasibility, Stage 2 project foundation, Stage 3A/3B verification infrastructure, and Stage 4A offline research infrastructure. Stage 3B real-inference evidence is limited to controlled verification observations (Ollama Llama 3.2 and Groq GPT-OSS 20B successful; OpenRouter failed real attempt rate-limited; Gemini/Qwen deferred). No further real inference is authorized. Stage 4B empirical research remains pending; Stage 4B.1 adds offline governance, dataset engineering, and blinded assessment tooling only.
>
> **Repository state:** Stage 0 files and Stage 1 records are committed. Stage 2 contains the isolated locked environment, typed configuration, structured logging, minimal FastAPI foundation, quality checks, and CI workflow. Findings are recorded in [docs/feasibility/README.md](docs/feasibility/README.md), [docs/decisions/README.md](docs/decisions/README.md), and [docs/development/README.md](docs/development/README.md). No `.env` was created, no dataset or model was downloaded, no credential was configured, and no inference was executed.

## Document conventions

This document uses explicit status labels to avoid presenting planned work as completed:

| Label | Meaning |
|---|---|
| `[Proposed]` | Intended architecture or design; not implemented. |
| `[Planned]` | Scheduled work in a later stage. |
| `[Pending Decision]` | Unresolved technical, research, or policy choice. |
| `[Implemented]` | Completed work. Used only where work is actually complete. |
| `[Measured]` | Actual experimental observation with preserved run artifacts. |
| `[Estimated]` | Value derived from documented assumptions or metadata. |
| `[Automated Score]` | Machine-generated quality or suitability score. |
| `[Human Validated]` | Score or label confirmed by a documented human review process. |
| `[Simulated]` | Synthetic data or mock-provider output used only for pipeline validation. |
| `[Not Started]` | Planned but not yet implemented. |

Stage 1 evidence labels (`[Observed]`, `[Documentation-Verified]`, `[Import-Verified]`, `[Estimated]`, `[Simulated]`) are defined in [docs/feasibility/README.md](docs/feasibility/README.md).

Research integrity rule: no result, citation, novelty claim, comparison, or improvement is asserted in this README unless it has been independently validated and preserved as an experiment artifact. At present, no such results exist.

## Table of contents

1. [Project overview](#1-project-overview)
2. [Project motivation](#2-project-motivation)
3. [Problem statement](#3-problem-statement)
4. [Project objectives](#4-project-objectives)
5. [Existing approaches and limitations](#5-existing-approaches-and-limitations)
6. [Proposed system](#6-proposed-system)
7. [Research questions](#7-research-questions)
8. [Testable research hypotheses](#8-testable-research-hypotheses)
9. [Project scope and exclusions](#9-project-scope-and-exclusions)
10. [Functional requirements](#10-functional-requirements)
11. [Non-functional requirements](#11-non-functional-requirements)
12. [Proposed technology stack and rationale](#12-proposed-technology-stack-and-rationale)
13. [Complete system architecture](#13-complete-system-architecture)
14. [Component-level architecture](#14-component-level-architecture)
15. [End-to-end request and data flow](#15-end-to-end-request-and-data-flow)
16. [AI/ML routing algorithms](#16-aiml-routing-algorithms)
17. [Multi-objective routing methodology](#17-multi-objective-routing-methodology)
18. [Dataset preparation and labeling strategy](#18-dataset-preparation-and-labeling-strategy)
19. [Feature engineering methodology](#19-feature-engineering-methodology)
20. [Model training and validation strategy](#20-model-training-and-validation-strategy)
21. [Model registry and provider integration](#21-model-registry-and-provider-integration)
22. [Model execution and fallback mechanism](#22-model-execution-and-fallback-mechanism)
23. [Database architecture and proposed schema](#23-database-architecture-and-proposed-schema)
24. [Backend API architecture](#24-backend-api-architecture)
25. [Frontend and dashboard architecture](#25-frontend-and-dashboard-architecture)
26. [Evaluation metrics and mathematical definitions](#26-evaluation-metrics-and-mathematical-definitions)
27. [Experimental methodology and baseline comparisons](#27-experimental-methodology-and-baseline-comparisons)
28. [Testing and validation strategy](#28-testing-and-validation-strategy)
29. [Security and privacy considerations](#29-security-and-privacy-considerations)
30. [Reproducibility and research integrity](#30-reproducibility-and-research-integrity)
31. [Proposed repository directory structure](#31-proposed-repository-directory-structure)
32. [Detailed stage-wise implementation roadmap](#32-detailed-stage-wise-implementation-roadmap)
33. [Git branching and commit strategy](#33-git-branching-and-commit-strategy)
34. [Risks, dependencies and limitations](#34-risks-dependencies-and-limitations)
35. [Expected deliverables](#35-expected-deliverables)
36. [Acceptance criteria and definition of completion](#36-acceptance-criteria-and-definition-of-completion)
37. [Future enhancements](#37-future-enhancements)
38. [Current project status](#38-current-project-status)

---

## Current MVP quick start (simulation-only)

Dashboard redesign (feature/ui-redesign): shared design system in `src/cortexroute/dashboard/design.py`, light/dark themes via sidebar toggle + `?theme=` query param, theme-aware charts/tables/controls. See `docs/development/stage-ui-redesign-validation.md`.

> **Simulation default.** No real provider requests, no API keys, no paid inference, no model downloads required.

```bash
uv sync --locked --all-extras --dev

# Terminal 1 - FastAPI backend (http://127.0.0.1:8000, docs at /docs)
uv run uvicorn cortexroute.api.app:create_app --factory --host 127.0.0.1 --port 8000

# Terminal 2 - Streamlit dashboard (http://127.0.0.1:8501)
uv run streamlit run src/cortexroute/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Convenience scripts: `./scripts/start_backend.sh`, `./scripts/start_dashboard.sh`.

Runtime SQLite DB (gitignored): `data/runtime/cortexroute.db`.

The dashboard opens in dark mode. Use the sidebar theme switch to change appearance;
the selection is retained in the browser URL and across Streamlit reruns/navigation.
The seven pages are Overview, AI Playground, Routing Inspector, Model Registry,
Benchmark Lab, Analytics, and Request History.

## 1. Project overview

CortexRoute is a research-driven platform for selecting suitable AI models for incoming queries. Instead of treating model choice as a fixed configuration or a simple API wrapper, the project studies how routing decisions can be informed by:

- Query complexity and task type.
- Model capability metadata.
- Expected or measured response quality.
- Inference cost.
- Latency, including mean, median, and P95.
- Reliability, including failed requests and timeouts.
- Availability and provider constraints.
- Fallback behavior after retries or failures.

The proposed system separates **routing decisions** from **provider execution**. The routing engine chooses a model or ranked candidate set. The execution layer performs provider calls, applies timeouts and retries, normalizes responses, and records telemetry. The FastAPI backend is the authoritative source of application state and metrics; the dashboard reads from that state rather than maintaining an independent source of truth.

All architecture in this section is `[Proposed]`.

---

## 2. Project motivation

AI model selection is becoming a system-design problem rather than a single-model choice. Different models vary in capability, price, latency, reliability, context handling, and provider availability. A routing platform can potentially match queries to models that are sufficient for the task instead of sending every request to the largest or most expensive model.

The motivation for CortexRoute is to study this problem as an AI/ML systems project:

- Build a reproducible benchmark rather than relying on anecdotes.
- Engineer query features that are available at decision time.
- Derive model-suitability labels from experimental evidence wherever feasible.
- Compare fixed, rule-based, machine learning, and multi-objective routing strategies.
- Measure quality, cost, latency, reliability, and fallback behavior under controlled conditions.
- Explain routing decisions so they can be audited.

No novelty or research-gap claim is made here. Claims about the state of the field require a separately conducted academic literature review and must not be copied into this engineering blueprint as established findings.

---

## 3. Problem statement

Given an incoming query `q`, a set of candidate models `M`, provider capability metadata, and operational constraints, the platform must select an execution plan that includes:

1. A selected model `m ∈ M`, or a ranked candidate list.
2. A routing rationale that identifies the dominant decision factors.
3. Execution parameters such as timeout, retry budget, and fallback order.
4. Telemetry sufficient to evaluate the decision later.

The routing objective is not assumed to be a single scalar target. It is a multi-objective decision problem involving predicted quality, estimated or measured cost, expected latency, reliability, availability, and task-specific constraints.

Formal framing `[Proposed]`:

- `Qhat(q, m)` = predicted or measured quality score for query `q` on model `m`.
- `Chat(q, m)` = estimated or measured cost.
- `Lhat(q, m)` = predicted or measured latency.
- `Rhat(q, m)` = predicted reliability.
- `Cap(q, m)` = capability compatibility indicator.
- `U(q, m)` = utility score computed from these factors under a versioned configuration.

The platform must select `argmax U(q, m)` among feasible candidates, subject to explicit constraints such as maximum cost, maximum latency, provider availability, and safety rules. The exact utility formula is `[Pending Decision]` and will be calibrated using training and validation evidence only.

---

## 4. Project objectives

### Engineering objectives

1. Implement an extensible model registry with provider-neutral model metadata.
2. Implement adapters for local and cloud providers behind a common interface.
3. Separate routing logic from execution and fallback logic.
4. Build request history, decision logs, execution logs, and inference metrics.
5. Provide a FastAPI backend as the authoritative application service.
6. Provide a Streamlit dashboard for interactive analysis.
7. Implement bounded retries, timeouts, fallback, and failure classification.
8. Maintain reproducible experiment configuration and artifact checksums.
9. Add automated tests for routing, data handling, execution, metrics, and leakage checks.

### Research objectives

1. Create a documented benchmark dataset with independent training, validation, and test partitions.
2. Build query complexity and task classification models.
3. Derive suitability labels from experimental evidence where feasible.
4. Compare multiple ML algorithms before selecting a final classifier.
5. Evaluate fixed-model, rule-based, ML-based, and multi-objective routing strategies.
6. Measure response quality, cost, latency, suitability, reliability, and fallback performance.
7. Investigate cost-quality-latency trade-offs using held-out queries.
8. Preserve reproducibility through versioned configurations, seeds, provider metadata, rubrics, run IDs, and artifact checksums.
9. Keep academic reporting separate from engineering documentation.

---

## 5. Existing approaches and limitations

This section records generic engineering categories to be investigated later. It is not a literature review and does not claim originality.

| Approach category | Common characteristics `[Proposed characterization]` | Limitations to verify experimentally `[Hypotheses, not findings]` |
|---|---|---|
| Fixed-model routing | Every query is sent to one default model. | May overpay for simple queries or underperform on complex queries. |
| Keyword or rule routing | Handwritten conditions select a model. | Rules may be brittle, hard to maintain, and difficult to calibrate across objectives. |
| Single-provider wrapper | Application is tied to one provider SDK. | Provider outages, pricing changes, and capability differences become tightly coupled to application code. |
| Cost-minimizing selection | Cheapest available model is preferred. | May reduce quality or increase retries and fallback costs. |
| Quality-only selection | Strongest available model is preferred. | May increase cost and latency unnecessarily. |
| LLM-as-router | A model chooses the model. | Adds latency and cost, may be nondeterministic, and requires its own evaluation. |

These limitations are testable within CortexRoute. They must not be stated as proven research gaps until an independent literature review and controlled experiments support them.

---

## 6. Proposed system

The system consists of three intentionally separated pipelines.

| Pipeline | Purpose | Status |
|---|---|---|
| Offline training pipeline | Prepare datasets, collect evidence, engineer features, train and validate classifiers, calibrate routing utilities. | `[Planned]` |
| Online inference pipeline | Accept a query, extract features, make a routing decision, execute through a provider adapter, normalize the response, and log telemetry. | `[Planned]` |
| Experimental evaluation pipeline | Run controlled comparisons on independent held-out queries and produce validated summaries. | `[Planned]` |

Design principles:

- The backend owns application state and metrics.
- Routing decisions do not perform provider calls directly.
- Provider adapters do not make routing decisions.
- Execution telemetry is collected as early as Stage 3, not deferred until after ML training.
- Stack decisions are recorded after Stage 1 verification; remaining items are provisional until isolated testing in Stage 2. See [docs/feasibility/technology-stack.md](docs/feasibility/technology-stack.md).
- Live provider calls, adaptive routing, and raw request/response logging are disabled by default.

---

## 7. Research questions

The study is organized around the following research questions. They are questions, not results.

1. **RQ1 — Feature feasibility:** Which query features available at decision time are useful for predicting task type and complexity?
2. **RQ2 — Label quality:** Can model-suitability labels be derived from measured provider behavior and documented quality judgments with acceptable consistency?
3. **RQ3 — Classification performance:** How do candidate ML classifiers compare for task and complexity prediction under leakage-safe validation?
4. **RQ4 — Routing utility:** Does ML-based routing outperform fixed and rule-based baselines on the defined utility metric using held-out queries?
5. **RQ5 — Trade-offs:** How do routing strategies differ across cost, quality, latency, reliability, and fallback rate?
6. **RQ6 — Reliability and fallback:** How much do bounded retries and fallback improve successful completion without unacceptable cost or latency penalties?
7. **RQ7 — Adaptivity:** Can offline contextual bandit experiments provide evidence that adaptive routing is worthwhile without live-traffic risk?

---

## 8. Testable research hypotheses

Each hypothesis will be evaluated with a predefined metric and held-out test set. No outcome is assumed.

| Hypothesis | Null form | Alternative form | Primary metrics |
|---|---|---|---|
| H1 | Query features do not predict task type better than a majority-class baseline. | Query features improve macro-F1 over the baseline. | Accuracy, macro-F1, confusion matrix. |
| H2 | Query features do not predict complexity better than a majority-class baseline. | Query features improve macro-F1 or ordinal agreement. | Macro-F1, Cohen's kappa if applicable. |
| H3 | ML-based routing has no higher utility than the best fixed-model baseline. | ML-based routing achieves higher utility on held-out queries. | Mean utility, median utility, confidence interval. |
| H4 | Multi-objective routing has no better cost-quality-latency trade-off than rule routing. | Multi-objective routing improves the constrained objective. | Utility under constraints, Pareto dominance, P95 latency. |
| H5 | Fallback does not improve completion rate compared with no fallback. | Fallback improves successful completion rate. | Success rate, fallback rate, cost, latency. |
| H6 | Reliability-aware routing does not change provider failure exposure. | Reliability-aware routing reduces failed requests and timeout impact. | Failure rate, timeout rate, reliability score. |
| H7 | Offline bandit policies show no improvement over the selected non-adaptive router. | Offline bandit policies improve reward under simulated or logged feedback. | Offline reward estimate with uncertainty. |

---

## 9. Project scope and exclusions

### In scope

- Query normalization, feature engineering, task classification, and complexity classification.
- Model registry and capability metadata.
- Provider-neutral interfaces and local/cloud adapters.
- Fixed, rule-based, ML-based, and multi-objective routing strategies.
- Basic provider execution, response normalization, bounded retries, fallback, and telemetry.
- SQLite-backed request history and metrics.
- Benchmark dataset creation, evidence tiers, rubric versioning, and leakage-safe splits.
- FastAPI backend and Streamlit analytics dashboard.
- Reproducible benchmarking and result analysis.
- Optional offline contextual bandit experiments.

### Excluded

- Building a general-purpose chatbot product.
- Fine-tuning foundation models.
- Guaranteeing availability or free access of any external provider.
- Depending on GPU acceleration.
- Production multi-tenant deployment.
- Claiming state-of-the-art performance.
- Writing academic report chapters, fabricated citations, literature-review conclusions, or final research claims in this repository README.
- Committing sensitive datasets, raw provider responses, credentials, model weights, or local databases.

---

## 10. Functional requirements

| ID | Requirement | Priority | Status |
|---|---|---|---|
| FR-01 | Accept a query through a local API endpoint. | High | `[Planned]` |
| FR-02 | Validate and redact incoming request content according to configuration. | High | `[Planned]` |
| FR-03 | Extract decision-time query features. | High | `[Planned]` |
| FR-04 | Predict task type and complexity. | High | `[Planned]` |
| FR-05 | Generate candidate models from the registry. | High | `[Planned]` |
| FR-06 | Apply fixed, rule-based, ML, or multi-objective routing strategies. | High | `[Planned]` |
| FR-07 | Produce an explainable routing decision. | High | `[Planned]` |
| FR-08 | Execute the selected model through a provider-neutral adapter. | High | `[Planned]` |
| FR-09 | Normalize provider responses into a common internal schema. | High | `[Planned]` |
| FR-10 | Apply timeouts, bounded retries, and fallback. | High | `[Planned]` |
| FR-11 | Record routing decisions, executions, failures, metrics, and run IDs. | High | `[Planned]` |
| FR-12 | Support benchmark dataset manifests and independent splits. | High | `[Planned]` |
| FR-13 | Run comparative experiments on held-out queries. | High | `[Planned]` |
| FR-14 | Display analytics in a Streamlit dashboard. | Medium | `[Planned]` |
| FR-15 | Support optional offline adaptive-routing experiments. | Low | `[Planned]` |
| FR-16 | Export approved result summaries with checksums. | Medium | `[Planned]` |

---

## 11. Non-functional requirements

| ID | Requirement | Target or rule | Status |
|---|---|---|---|
| NFR-01 | Reproducibility | Every experiment must record config version, seeds, dataset manifest, rubric, provider metadata, run ID, and artifact checksums. | `[Planned]` |
| NFR-02 | Leakage prevention | Training, validation, and test data must be independent; held-out results must not guide selection or calibration. | `[Planned]` |
| NFR-03 | Latency observability | Record mean, median, and P95 routing and execution latency separately. | `[Planned]` |
| NFR-04 | Reliability | Failed requests, timeouts, and fallback attempts must be included in reliability analysis. | `[Planned]` |
| NFR-05 | Cost control | Live mode must enforce per-request and daily cost limits; live calls are off by default. | `[Planned]` |
| NFR-06 | Safety | Simulation mode must not perform real provider calls. | `[Planned]` |
| NFR-07 | Privacy | Raw prompt and response logging is disabled by default. | `[Planned]` |
| NFR-08 | Portability | No GPU requirement; CPU-only operation must be possible. | `[Planned]` |
| NFR-09 | Maintainability | Provider-specific code must stay inside adapters. | `[Planned]` |
| NFR-10 | Testability | Core routing, execution, and data logic must be testable without network access. | `[Planned]` |
| NFR-11 | Determinism | Routing decisions should be deterministic for a fixed config and evidence snapshot unless an experiment explicitly studies randomness. | `[Planned]` |
| NFR-12 | Environment safety | Local-only API binding by default; credentials never committed. | `[Planned]` |

Numeric latency and accuracy thresholds are `[Pending Decision]` and will be set after Stage 1 feasibility checks and pilot measurements.

---

## 12. Proposed technology stack and rationale

Stage 1 recorded the observed host, package versions, and compatibility status in [docs/feasibility/environment.md](docs/feasibility/environment.md) and [docs/feasibility/technology-stack.md](docs/feasibility/technology-stack.md). No dependency was installed by this project. Versions below are observations from the global interpreter, not approved project pins; final pins are deferred until isolated compatibility testing.

| Technology | Proposed use | Rationale | Stage 1 status |
|---|---|---|---|
| Python 3.13.5 | Primary implementation language. | Confirmed available in the current environment. | `[Observed]`; provisional baseline, isolated compatibility `[Pending Verification]` |
| uv 0.11.29 | Dependency management and locking. | Already available; isolated environments and lockfiles. | `[Observed]`; preferred tool, workflow `[Pending Verification]` |
| FastAPI 0.143.1 | Backend API. | Lightweight, typed request models, suitable for local service and testing. | `[Import-Verified]`; role provisional |
| scikit-learn | Classical ML classifiers, preprocessing, metrics. | Appropriate for tabular query features and algorithm comparison. | `[Unverified]` not installed; provisional |
| NumPy 2.5.2 / pandas 3.0.5 | Data manipulation and numerical operations. | Common baseline for dataset and feature work. | `[Import-Verified]`; NumPy conflicts with observed SciPy |
| SciPy 1.15.3 | Optional numerical routines. | Sometimes required by ML utilities. | `[Import-Verified]`; incompatible with NumPy 2.5.2, optional |
| SQLite 3.46.1 | Local application state, metrics, and run metadata. | Simple, file-based, no separate server required. | `[Import-Verified]` module and `[Observed]` CLI |
| Streamlit | Interactive dashboard. | Fast development for research analytics. | `[Unverified]` not installed; provisional |
| Plotly 5.20.0 | Dashboard charts. | Interactive plots for trade-off analysis. | `[Import-Verified]` |
| pytest 9.1.1 | Automated tests. | Clear, widely used Python test framework. | `[Import-Verified]` |
| Ollama 0.32.0 | Primary local development provider. | Local API reachable; two models installed. | `[Observed]`; performance `[Unverified]` |
| Groq / Gemini / OpenRouter | Optional cloud providers. | Potential provider diversity; credentials, pricing, and access are not assumed. | `[Documentation-Verified]` catalogs only; entitlement `[Unverified]` |
| Git / GitHub | Version control and collaboration. | Repository already configured remotely. | In use |

Premature commitments are avoided. Migration tooling, semantic embeddings, vector stores, orchestration systems, containerization, and deployment infrastructure are `[Pending Decision]`; Stage 1 did not approve them and later stages must justify them.

---

## 13. Complete system architecture

```mermaid
flowchart LR
  subgraph Clients
    UI["Streamlit Dashboard"]
    CLI["Benchmark CLI"]
  end

  subgraph Backend
    API["FastAPI Service"]
    VAL["Request Validation"]
    FEAT["Feature Engineering"]
    ROUTE["Routing Engine"]
    EXEC["Execution Manager"]
    FALL["Fallback Manager"]
  end

  subgraph Intelligence
    REG["Model Registry"]
    CLF["Task and Complexity Models"]
    SCORE["Multi Objective Scorer"]
    EXPL["Explanation Builder"]
  end

  subgraph Providers
    MOCK["Mock Provider"]
    OLLAMA["Ollama Adapter"]
    CLOUD["Cloud Provider Adapters"]
  end

  subgraph Persistence
    DB["SQLite Store"]
    ART["Experiment Artifact Store"]
  end

  UI --> API
  CLI --> API
  API --> VAL
  VAL --> FEAT
  FEAT --> CLF
  CLF --> ROUTE
  REG --> ROUTE
  SCORE --> ROUTE
  ROUTE --> EXPL
  ROUTE --> EXEC
  EXEC --> FALL
  EXEC --> MOCK
  EXEC --> OLLAMA
  EXEC --> CLOUD
  API --> DB
  EXEC --> DB
  CLI --> ART
```

Architecture notes `[Proposed]`:

- The backend is the authoritative source of application state and metrics.
- The dashboard is a consumer of backend data and approved summaries.
- The routing engine returns a decision; it does not call providers directly.
- The execution manager calls providers and emits telemetry.
- The fallback manager handles retries and alternate-model execution.
- The experiment artifact store holds excluded-from-Git evidence such as raw responses and large run outputs.
- Only manifests, schemas, rubrics, scripts, approved summaries, and checksums are eligible for version control.

---

## 14. Component-level architecture

| Component | Responsibility | Interfaces or data | Status |
|---|---|---|---|
| Configuration | Load `EXECUTION_MODE`, limits, seeds, paths, and provider settings. | `.env` template and versioned config files. | `[Planned]` |
| Domain models | Typed request, decision, execution, and metric structures. | Internal schemas. | `[Planned]` |
| Feature engineering | Convert a query into decision-time features. | Feature vector with schema version. | `[Planned]` |
| Classification | Predict task type and complexity. | Model artifacts and prediction API. | `[Planned]` |
| Model registry | Store capability, provider, version, and constraint metadata. | Shared model spec schema. | `[Planned]` |
| Routing engine | Select a model or ranked candidate list. | Routing decision object. | `[Planned]` |
| Explanation builder | Produce human-readable reasons for a decision. | Explanation fields in decision log. | `[Planned]` |
| Provider adapter interface | Normalize provider-specific calls and responses. | `execute`, `health`, `capabilities` methods. | `[Planned]` |
| Execution manager | Apply timeouts, retries, cost caps, and call adapters. | Execution result and telemetry. | `[Planned]` |
| Fallback manager | Rank and attempt fallback models after failure. | Fallback trace. | `[Planned]` |
| Persistence layer | Store decisions, executions, failures, metrics, and run metadata. | SQLite schema and migrations. | `[Planned]` |
| Experiment runner | Execute reproducible benchmark campaigns. | Run ID, config snapshot, artifact manifest. | `[Planned]` |
| Evaluation engine | Compute metrics and comparisons from run artifacts. | Metric summaries and approved result summaries. | `[Planned]` |
| Dashboard | Visualize state, metrics, trade-offs, and explanations. | Read-only views. | `[Planned]` |

Provider-neutral interface requirement `[Proposed]`:

- Routing logic must depend on model capability metadata, not provider SDK classes.
- Provider adapters must return a common normalized response schema.
- Provider-specific errors must be mapped to a shared failure taxonomy.
- Adding a provider must not require changes to the routing algorithms.

---

## 15. End-to-end request and data flow

Online inference flow `[Proposed]`:

1. Client sends a query to the FastAPI endpoint.
2. Backend validates the request and applies configured redaction.
3. Backend creates a request ID and records minimal request metadata.
4. Feature engineering extracts decision-time features.
5. Task and complexity classifiers produce predictions with confidence or scores.
6. Routing engine consults the registry and generates candidate models.
7. Multi-objective scorer ranks candidates using current configuration.
8. Explanation builder records dominant factors.
9. Routing decision is persisted before execution.
10. Execution manager calls the selected provider adapter under timeout and cost limits.
11. Provider response is normalized into the common schema.
12. On success, backend returns the response and records telemetry.
13. On failure, fallback manager applies bounded retries and ranked fallbacks.
14. Final outcome, including failures, is persisted.
15. Dashboard reads metrics from the backend-owned store.

Offline training flow `[Proposed]`:

1. Dataset manifest identifies versioned query records and splits.
2. Quality protocol and rubric version are loaded.
3. Evidence tables are assembled from measured runs, automated scores, human validation, estimates, or clearly marked simulations.
4. Feature transformers are fitted on training data only.
5. Candidate classifiers are evaluated using training and validation partitions.
6. Final classifier is selected and registered with a model card.
7. Utility calibration uses training and validation evidence only.

Experimental evaluation flow `[Proposed]`:

1. Independent held-out queries are frozen before final experiments.
2. Strategies are executed with identical query sets and versioned configurations.
3. Raw artifacts are stored outside Git under controlled paths.
4. Metrics are computed from artifacts.
5. Approved summaries are promoted into version-controlled result files with checksums.

---

## 16. AI/ML routing algorithms

The routing layer will support multiple strategies behind a common decision interface.

| Strategy | Description | Training or calibration needs | Status |
|---|---|---|---|
| Fixed model | Always select one configured model. Acts as baseline. | None beyond registry entry. | `[Planned]` |
| Random within feasible set | Select randomly among allowed models. Optional exploratory baseline. | Seed and candidate constraints. | `[Planned]` |
| Rule-based | Use explicit rules over task, complexity, and capability flags. | Documented rule version. | `[Planned]` |
| ML classifier-based | Map predicted task/complexity and features to a suitability label or ranked model. | Leakage-safe labels from experimental evidence. | `[Planned]` |
| Multi-objective scorer | Rank candidates with a utility function using quality, cost, latency, reliability, and constraints. | Calibration on training/validation evidence only. | `[Planned]` |
| Contextual bandit | Optional adaptive policy using logged or simulated feedback. | Offline evaluation first; live use disabled by default. | `[Planned]` |

```mermaid
flowchart TD
  A["Incoming query"] --> B["Validate and redact"]
  B --> C["Extract decision time features"]
  C --> D["Predict task type"]
  C --> E["Predict complexity"]
  D --> F["Generate candidate models"]
  E --> F
  REG["Model Registry"] --> F
  F --> G["Apply routing strategy"]
  G --> H["Score quality cost latency reliability"]
  H --> I["Select model and build explanation"]
  I --> J["Persist routing decision"]
  J --> K["Send decision to execution layer"]
```

Explainability requirement `[Proposed]`:

Every routing decision must record:

- Selected strategy and strategy version.
- Candidate models considered.
- Predicted task and complexity.
- Feature values or feature IDs used.
- Dominant utility terms or rules.
- Constraints that filtered candidates.
- Whether inputs were measured, estimated, automated, human validated, or simulated.

---

## 17. Multi-objective routing methodology

The objective is to rank feasible models rather than assume one universal best model.

Proposed factors:

| Factor | Symbol | Source types |
|---|---|---|
| Quality | `Qhat(q, m)` | Measured response quality, automated score, human-validated score. |
| Cost | `Chat(q, m)` | Estimated from token counts and versioned pricing; measured billing-equivalent cost if available. |
| Latency | `Lhat(q, m)` | Measured execution latency, estimated latency, or simulated latency for tests only. |
| Reliability | `Rhat(q, m)` | Measured success, timeout, and failure history. Failed requests are included. |
| Capability fit | `Cap(q, m)` | Registry metadata and task requirements. |
| Availability | `Avail(m)` | Provider health or recorded availability. |

A possible normalized utility form `[Proposed; formula not fixed]`:

`U(q, m) = wq * Qnorm + wc * (1 - Cnorm) + wl * (1 - Lnorm) + wr * Rnorm + wcap * Cap`

Constraints `[Proposed]` may include:

- Maximum cost per request.
- Maximum expected or observed latency.
- Minimum required quality.
- Required capability flags.
- Provider allowlist.
- Live-mode credential availability.
- Maximum retry budget.

Calibration rules:

1. Weight selection must use training and validation evidence only.
2. Held-out test queries must not influence weights, thresholds, or normalization bounds.
3. Normalization parameters must be versioned with the utility configuration.
4. Utility variants must be compared as experiments, not asserted as better in advance.
5. Pareto or constraint-first alternatives remain `[Pending Decision]`.

---

## 18. Dataset preparation and labeling strategy

The benchmark dataset must be documented, versioned, and independently split.

### Evidence and score taxonomy

| Class | Meaning | Allowed use |
|---|---|---|
| `[Measured]` | Actually observed execution outcome or latency from a preserved run. | Final evaluation and evidence-derived labels when run metadata is complete. |
| `[Estimated]` | Derived from assumptions such as pricing metadata or capability estimates. | Planning and routing inputs; must not be presented as measured. |
| `[Automated Score]` | Quality or suitability score produced by a metric, rubric implementation, or judge model. | May support labels if the scoring method and limitations are documented. |
| `[Human Validated]` | Reviewed or confirmed by a human under a documented rubric. | Preferred basis for quality labels where feasible. |
| `[Simulated]` | Synthetic query, mock provider output, or synthetic metric. | Pipeline and unit testing only; never used as final evidence. |

### Labeling principles

1. Task-type and complexity labels may begin as curated annotations but must be documented.
2. Model-suitability labels should be derived from actual execution evidence wherever feasible.
3. If a suitability label is derived from routing rules, it must be marked as a proxy label, not ground truth.
4. Quality labels must identify their source: automated or human validated.
5. Failed requests are retained as evidence and contribute to reliability analysis.
6. Raw provider responses are stored in controlled local evidence storage and excluded from Git.
7. Only approved derived summaries and manifests are promoted into version control.

### Duplicate and leakage prevention

- Canonicalize whitespace, casing, and punctuation before duplicate checks.
- Use exact hashes and near-duplicate detection or group IDs for similar queries.
- Keep paraphrases, templates, and near-duplicates in the same split group.
- Assign split by group, not by individual row.
- Prevent future-information leakage: features must be available at decision time.
- Historical performance features must use as-of timestamps and only prior outcomes.
- Outcome-derived fields, post-execution quality, cost, latency, and failure information must not be used as input features for the decision being evaluated.
- Re-run leakage checks after every dataset revision.

### Split policy

| Split | Purpose | Use restriction |
|---|---|---|
| Training | Fit classifiers, feature transformers, and initial utility parameters. | May be used for model fitting and cross-validation. |
| Validation | Select among models, tune thresholds, and calibrate utility weights. | May be used for selection and calibration. |
| Test | Final independent evaluation. | Must not be used for model selection, weight calibration, rubric changes, or iterative debugging. |

Dataset manifest fields `[Proposed]`:

- Dataset version and creation date.
- Manifest checksum.
- Source description and license status.
- Query record IDs and content hashes.
- Duplicate group IDs.
- Split assignment and split seed.
- Label definitions and rubric version.
- Evidence class per label.
- Known limitations.

---

## 19. Feature engineering methodology

Feature families `[Proposed]`:

| Family | Examples | Availability |
|---|---|---|
| Length and structure | Character count, token estimate, sentence count, code-block presence. | Decision time. |
| Lexical | Keyword indicators, special symbols, question form. | Decision time. |
| Task signals | Summarization, classification, extraction, reasoning, coding, translation indicators. | Decision time. |
| Complexity signals | Multi-step markers, constraint count, domain terms, context length. | Decision time. |
| Capability signals | Required output format, tool-use indication, context-window need. | Decision time. |
| Historical context | Prior success rate for similar task groups using as-of data only. | Decision time if timestamped. |
| Semantic features | Embeddings or similarity features. | `[Pending Decision]`; may be deferred. |

Rules:

1. Feature schema version must be recorded with every dataset, model, and routing run.
2. Transformers are fitted on training data only.
3. Validation data may be used for tuning only after training-fit transformations.
4. Test data is transformed using frozen parameters.
5. Historical features must use only outcomes available before the request timestamp.
6. Features derived from the target model's answer must not be used for routing to that answer.
7. Missing-value handling must be deterministic and documented.

---

## 20. Model training and validation strategy

The ML pipeline will compare multiple algorithms before selecting a final classifier.

```mermaid
flowchart TD
  A["Versioned benchmark dataset"] --> B["Deduplicate and assign groups"]
  B --> C["Create train validation test splits"]
  C --> D["Build evidence backed label tables"]
  D --> E["Fit feature transformers on train only"]
  E --> F["Compare candidate algorithms"]
  F --> G["Cross validate on training split"]
  G --> H["Tune and select on validation split"]
  H --> I["Single final test evaluation"]
  I --> J["Model card and registration"]
  C --> K["Leakage and duplicate checks"]
  K --> F
```

Candidate algorithms `[Proposed]`:

- Majority or uniform baseline.
- Logistic regression.
- Linear SVM.
- Random forest.
- Gradient boosting, if compatible and feasible.
- Simple multiclass or ordinal variants depending on label structure.

Training protocol:

1. Use only training data for fitting and cross-validation.
2. Use validation data for model selection and hyperparameter tuning.
3. Freeze the selected model and preprocessing pipeline before touching the test set.
4. Evaluate the test set once for final reporting.
5. Record seeds, library versions, parameter grids, split manifest, and feature version.
6. Report macro-F1, accuracy, per-class metrics, confusion matrices, and uncertainty where appropriate.
7. Reject any candidate that depends on leakage-prone features.

Stage 7 trains and validates classifiers using experimental evidence collected in earlier stages. Simulated labels may be used only to test code paths and must never be reported as final classifier evidence.

---

## 21. Model registry and provider integration

The registry is the authoritative catalog of models and their capabilities. It is metadata, not executable provider code.

Registry fields `[Proposed]`:

- Stable model key.
- Provider name.
- Provider model identifier.
- Model version or snapshot, when available.
- Context window.
- Supported modalities.
- Task capability flags.
- Cost metadata reference and pricing snapshot ID.
- Region or availability constraints.
- Reliability metadata reference.
- Quality evidence reference.
- Registry schema version.
- Last verified timestamp.

Provider-neutral interfaces `[Proposed]`:

- `ProviderAdapter.execute(request)` performs a normalized execution call.
- `ProviderAdapter.health()` returns availability status.
- `ProviderAdapter.capabilities()` returns provider-reported capabilities.
- `NormalizedResponse` wraps provider output, token usage, latency, and status.
- `ProviderError` maps provider-specific failures into a shared taxonomy.

Stage 3 requirement `[Mandatory correction]`: provider integration includes basic execution, response normalization, and minimal telemetry collection. This allows later ML and multi-objective work to use real evidence without deferring measurement until after training.

No provider credential, model availability, free tier, or paid access is assumed. Live mode is disabled by default and provider keys are blank in the template.

---

## 22. Model execution and fallback mechanism

Execution and routing are separate. The routing engine chooses; the execution manager performs.

```mermaid
flowchart TD
  A["Execute selected model"] --> B{"Within timeout?"}
  B -->|No| C["Classify timeout failure"]
  B -->|Yes| D{"Valid response?"}
  D -->|Yes| E["Normalize response"]
  D -->|No| F["Classify invalid response"]
  C --> G["Apply retry policy"]
  F --> G
  G --> H{"Retries remaining?"}
  H -->|Yes| A
  H -->|No| I["Select fallback from ranked candidates"]
  I --> J{"Fallback available?"}
  J -->|Yes| A
  J -->|No| K["Return controlled failure"]
  E --> L["Persist success telemetry"]
  K --> M["Persist failure telemetry"]
```

Execution requirements `[Proposed]`:

- Every execution attempt has a timeout.
- Retries are bounded by configuration.
- Backoff is deterministic and recorded.
- Cost limits apply before each live attempt.
- Provider responses are normalized before use.
- Raw prompt and response logging is disabled by default.
- Failure categories include timeout, provider error, invalid response, policy rejection, cost-limit breach, and missing credential.
- Failed requests are included in reliability analysis and benchmark summaries.
- Fallback attempts are logged with their own latency, cost, and outcome.

Fallback policy is `[Pending Decision]` with candidate policies:

- Next-best utility candidate.
- Same-provider fallback.
- Capability-preserving fallback.
- Lowest-cost feasible fallback.
- Highest-quality feasible fallback.

---

## 23. Database architecture and proposed schema

SQLite is proposed as the local authoritative store. No database file is created in Stage 0.

Proposed tables `[Proposed]`:

| Table | Purpose |
|---|---|
| `dataset_items` | Versioned query records, content hashes, duplicate group IDs, and metadata. |
| `dataset_splits` | Split assignment, seed, manifest version, and leakage-check status. |
| `labels` | Task, complexity, quality, and suitability labels with evidence class and rubric version. |
| `feature_sets` | Feature schema version and feature vector references. |
| `model_registry` | Model metadata, provider identifier, capabilities, and version references. |
| `provider_metadata` | Provider identity, snapshot date, availability notes, and metadata version. |
| `pricing_snapshots` | Versioned pricing inputs used for estimated cost. |
| `routing_decisions` | Strategy, candidate list, selected model, scores, explanation, and config version. |
| `executions` | Provider calls, timeouts, retries, normalized result status, token usage, and latency. |
| `fallback_events` | Fallback trigger, source model, target model, attempt number, and outcome. |
| `request_events` | Minimal request metadata with redaction status; raw I/O stored separately only when explicitly enabled. |
| `metric_summaries` | Computed metrics for runs or time windows. |
| `benchmark_runs` | Run ID, config snapshot, seeds, dataset version, rubric version, and status. |
| `benchmark_results` | Per-query results for each strategy and run. |
| `run_artifacts` | Paths, checksums, artifact type, and evidence class for external artifacts. |
| `config_snapshots` | Serialized effective configuration with version and checksum. |
| `rubric_versions` | Quality rubric definitions and validation notes. |

Operational notes:

- Use SQLite WAL mode in later implementation to reduce contention.
- Keep transactions short.
- Store raw provider responses, sensitive datasets, and large artifacts outside Git.
- Store checksums and approved summaries in Git.
- Migrations approach is `[Pending Decision]`: raw SQL migrations or Alembic after feasibility verification.

---

## 24. Backend API architecture

The FastAPI backend is planned as the single authoritative service for application state.

Proposed endpoints `[Planned]`:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service and configuration status without secrets. |
| `POST` | `/v1/query` | Submit a query for routing and execution. |
| `POST` | `/v1/route` | Produce a routing decision without provider execution. |
| `GET` | `/v1/models` | List registered models and capabilities. |
| `GET` | `/v1/requests/{request_id}` | Retrieve request and decision summary. |
| `GET` | `/v1/metrics` | Retrieve current metric summaries. |
| `GET` | `/v1/benchmarks/{run_id}` | Retrieve benchmark status and approved summary. |
| `POST` | `/v1/experiments` | Register an experiment configuration. |
| `GET` | `/v1/explanations/{decision_id}` | Retrieve explanation data. |

API rules:

- Bind to `127.0.0.1` by default.
- Do not return secrets or raw provider payloads by default.
- Use typed request and response models.
- Record run IDs and decision IDs for traceability.
- Separate routing-only endpoints from execution endpoints.
- Authentication requirements are `[Pending Decision]` for any non-local deployment.

---

## 25. Frontend and dashboard architecture

Streamlit and Plotly provide a research and observability dashboard. Operational
metrics and execution records are read from the backend; model-development
comparisons are shown separately from simulated execution telemetry.

Implemented pages:

| Page | Purpose |
|---|---|
| Overview | Request totals, latency, estimated cost, recent token/fallback data, model/strategy distributions, and backend status. |
| AI Playground | Simulation-only query execution with routing metadata and retry/fallback history. |
| Routing Inspector | Query features, eligible/excluded candidates, scores, confidence when supplied, and decision explanation. |
| Model Registry | Provider-grouped model catalog, declared capabilities, verification provenance, and pricing references. |
| Benchmark Lab | Bounded simulated strategy comparisons, retained benchmark runs, and downloadable JSON artifacts. |
| Analytics | Persisted execution telemetry and separately labeled synthetic ML-development metrics/confusion matrices. |
| Request History | Privacy-safe persisted request records, server-side filters, pagination, and execution details. |

The saved EXP-3 Logistic Regression and Random Forest metrics are synthetic
development evaluation only; they are not empirical routing accuracy or production
performance evidence. The theme palette is defined centrally in the dashboard
design components; `.streamlit/config.toml` only sets Streamlit's default
baseline. The sidebar switch applies the selected palette to native controls,
explanations, tables, and Plotly charts. Interactive control boundaries use a
separate higher-contrast token; the subtler palette border remains for surfaces.

Display rules:

- Every chart must label evidence class where mixed data appears.
- Simulated data must be visually and textually marked.
- Estimated costs must never be labeled as measured billing.
- Automated scores and human-validated scores must be separated.
- Test-set results must not be used in interactive iterative tuning views without an explicit warning.

---

## 26. Evaluation metrics and mathematical definitions

All definitions below are `[Proposed]`. No values are reported.

### Quality

- Automated quality score: `AQS(q, r) ∈ [0, 1]` from a documented rubric implementation or judge.
- Human-validated score: `HQS(q, r) ∈ [0, 1]` from reviewed annotations.
- Aggregated quality: mean `Qbar = (1/N) Σ Q_i`, reported with score source.

### Cost

For estimated cost with token prices:

`Cost_est(q, m) = input_tokens * price_in + output_tokens * price_out`

All pricing inputs must reference a `pricing_snapshot_id`. Estimated cost must not be presented as measured billing unless billing data is actually available.

### Latency

For latency samples `L_1 ... L_N`:

- Mean: `L_mean = (1/N) Σ L_i`
- Median: `L_50 = quantile(L, 0.50)`
- P95: `L_95 = quantile(L, 0.95)`

Routing latency and execution latency must be reported separately. Failed requests and timeouts must be included in reliability metrics and either included with a documented timeout convention or reported separately for latency aggregates.

### Reliability

`Reliability = successful_completed_requests / total_attempted_requests`

Additional required rates:

- Failure rate: `failures / total_attempted_requests`
- Timeout rate: `timeouts / total_attempted_requests`
- Fallback rate: `requests_with_fallback / total_requests`
- Fallback success rate: `successful_fallbacks / fallback_attempts`

### Classification metrics

- Accuracy.
- Macro-F1.
- Per-class precision, recall, and F1.
- Confusion matrix.
- Cohen's kappa where ordinal or agreement evaluation is applicable.

### Routing metrics

- Mean and median utility.
- Regret against an oracle computed only from documented evidence.
- Suitability rate: fraction of decisions whose selected model matches accepted suitability labels.
- Constraint violation rate.
- Test-set performance must be final and must not guide tuning.

### Statistical reporting

- Confidence intervals for key comparisons.
- Number of queries and number of runs.
- Random seeds.
- Versioned dataset and rubric identifiers.
- Clear distinction between measurement, estimate, automated score, human validation, and simulation.

---

## 27. Experimental methodology and baseline comparisons

```mermaid
flowchart LR
  A["Independent held out queries"] --> B["Strategy registry"]
  B --> C["Fixed model runs"]
  B --> D["Rule based runs"]
  B --> E["ML router runs"]
  B --> F["Multi objective runs"]
  C --> G["Raw artifacts outside Git"]
  D --> G
  E --> G
  F --> G
  G --> H["Compute metrics and failures"]
  H --> I["Statistical comparison"]
  I --> J["Cost quality latency analysis"]
  J --> K["Approved result summary"]
  K --> L["Dashboard and academic inputs"]
```

Comparison protocol `[Planned]`:

1. Freeze the held-out test set before final Stage 12 experiments.
2. Run all strategies on identical queries with identical execution limits.
3. Record provider mode: simulation, offline replay, or live.
4. Record model versions, provider metadata, pricing snapshot, rubric version, dataset manifest, seeds, and run ID.
5. Include failed requests, timeouts, and fallback attempts in analysis.
6. Compute mean, median, and P95 latency.
7. Compare quality, cost, latency, reliability, and utility.
8. Report uncertainty and limitations.
9. Promote only approved summaries into Git; keep raw evidence in controlled local storage.

Baselines `[Planned]`:

- Fixed smallest capable model.
- Fixed strongest available model.
- Fixed model chosen by pilot evidence, with pilot/test separation documented.
- Rule-based router.
- Random feasible router, if useful for calibration.

Stage 4 includes a pilot benchmark harness for evidence collection and labeling. Stage 12 conducts full comparative benchmarking on independent held-out queries. Pilot evidence must not be reused as the final test set.

---

## 28. Testing and validation strategy

Test layers `[Planned]`:

| Layer | Scope |
|---|---|
| Unit tests | Feature extraction, utility math, rule evaluation, schema validation, error mapping. |
| Contract tests | Provider adapters satisfy the common interface. |
| Integration tests | API to routing to execution using a mock provider. |
| Data tests | Duplicate detection, split independence, schema validity, label evidence class. |
| Leakage tests | No post-decision field used as input feature; historical features respect timestamps. |
| Reproducibility tests | Same config and seed produce the same routing decision and metric computation. |
| Failure-path tests | Timeout, invalid response, credential missing, cost breach, fallback exhaustion. |
| Security tests | Secret redaction, local binding, disabled raw logging in default mode. |
| Performance tests | Routing overhead measurement separate from provider latency. |

Validation requirements:

- Tests must not require live provider credentials.
- Simulation mode must be sufficient for the full test suite.
- Benchmark results must be validated against preserved artifacts.
- No test may overwrite held-out test data or mutate frozen manifests.

---

## 29. Security and privacy considerations

Security requirements `[Proposed]`:

- Real credentials are never committed.
- `.env.example` contains placeholders only.
- Real `.env` files are ignored.
- `EXECUTION_MODE=simulation` is the default and blocks live provider calls.
- Live mode requires explicit configuration and enabled providers.
- Adaptive routing is disabled by default.
- Raw prompt and response logging is disabled by default.
- API binds to `127.0.0.1` by default.
- Sensitive datasets and raw provider responses are stored outside Git.
- Logs must redact secrets and sensitive content.
- Provider API keys are read only by provider adapters.
- Raw evidence storage must have restricted local permissions.
- Prompt-injection and malicious query risks must be considered during execution design.
- Provider terms, data retention policies, and pricing rules must be reviewed before live use.

If any non-local deployment is considered, authentication, authorization, TLS, rate limiting, and audit logging become mandatory and are `[Pending Decision]`.

---

## 30. Reproducibility and research integrity

Every experiment must preserve `[Planned]`:

- Effective configuration snapshot.
- Execution mode.
- Random seeds.
- Dataset manifest and checksum.
- Split definitions.
- Feature schema version.
- Rubric version.
- Model registry version.
- Provider metadata snapshot.
- Pricing snapshot ID.
- Run ID.
- Raw artifact paths and checksums.
- Derived metric files.
- Approval status for promoted summaries.

Integrity rules:

1. Never fabricate results, citations, novelty claims, or research findings.
2. Never label simulated data as measured.
3. Never label estimated cost as measured billing.
4. Never present automated scores as human validated.
5. Never use held-out test results for model selection or utility-weight calibration.
6. Include failed requests in reliability analysis.
7. Preserve negative and inconclusive results.
8. Document changes to datasets, rubrics, features, and utility functions.
9. Keep repository engineering documentation separate from the academic submission.
10. Do not generate academic report chapters or fabricated literature-review findings.

Academic originality restrictions `[Planned]`:

- The final academic report must be independently written and subject to the institution's originality process.
- This README does not claim originality, novelty, or research contribution.
- Pending clarification: how AI-assisted implementation and AI-assisted writing must be disclosed in the academic submission. The repository must not assert human-only authorship or generate originality certificates.

Artifact management strategy `[Planned]`:

| Artifact class | Git policy | Controlled location |
|---|---|---|
| Source code, schemas, manifests, rubrics, scripts | Track | Repository source paths |
| Approved result summaries | Track after review | `results/summaries/approved/` |
| Dataset manifests and split definitions | Track | `data/manifests/` |
| Sensitive datasets | Do not track | `data/private/` |
| Raw provider responses | Do not track | `evidence/raw/` or `results/raw/` |
| Local databases | Do not track | `data/*.db`, `data/*.sqlite*` |
| Model weights and trained binaries | Do not track | `models/weights/`, `models/artifacts/` |
| Large generated outputs | Do not track | `artifacts/` |
| Logs containing potentially sensitive data | Do not track | `logs/` |

Promotion rule: only checksummed manifests, approved summaries, and metadata are promoted into Git. Raw evidence remains in controlled local or institutional storage referenced by checksum and run ID.

---

## 31. Proposed repository directory structure

This is a proposed structure only. These directories are not created in Stage 0.

```text
CortexRoute/
├── README.md
├── .gitignore
├── .env.example
├── pyproject.toml                  # Stage 2+
├── src/
│   └── cortexroute/
│       ├── api/
│       ├── config/
│       ├── domain/
│       ├── features/
│       ├── models/
│       ├── routing/
│       ├── providers/
│       ├── execution/
│       ├── persistence/
│       ├── evaluation/
│       └── dashboard/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── contract/
│   ├── data/
│   └── reproducibility/
├── configs/
│   ├── experiments/
│   ├── routing/
│   └── registries/
├── data/
│   ├── manifests/                  # tracked
│   ├── reference/                  # tracked if licensed and non-sensitive
│   ├── private/                    # ignored
│   ├── raw/                        # ignored
│   └── cache/                      # ignored
├── docs/
│   ├── decisions/
│   ├── rubrics/
│   └── schemas/
├── models/
│   ├── registry/                   # tracked metadata
│   ├── weights/                    # ignored
│   ├── artifacts/                  # ignored
│   └── cache/                      # ignored
├── evidence/
│   ├── raw/                        # ignored
│   └── private/                    # ignored
├── results/
│   ├── raw/                        # ignored
│   ├── generated/                  # ignored
│   └── summaries/
│       └── approved/               # tracked after review
├── scripts/
│   ├── benchmarks/
│   └── validation/
└── logs/                           # ignored
```

Stage 0 initialization files are committed; Stage 1 feasibility records are committed under `docs/feasibility/` and `docs/decisions/`. Stage 2 currently tracks only the `src/cortexroute/` foundation, `tests/`, `pyproject.toml`, `uv.lock`, and the CI workflow shown above. The remaining directories are proposed for later stages and are not created as source directories in Stage 2.

---

## 32. Detailed stage-wise implementation roadmap

Dependency corrections applied while retaining Stage 0–17 numbering:

- Stage 3 includes provider execution, response normalization, telemetry, and controlled verification infrastructure. Real-inference evidence is limited to the documented verification observations; it is not complete across all providers/models.
- Stage 4 now includes the quality protocol, pilot benchmark harness, evidence collection, and experiment-driven suitability labeling.
- Stage 7 trains and validates ML classifiers using appropriate experimental evidence from earlier stages.
- Stage 8 calibrates multi-objective routing using training and validation evidence only.
- Stage 12 conducts full comparative benchmarking on independent held-out queries.
- Measurement capability begins early and is not deferred until after ML training.

### Stage 0 — Repository initialization and documentation

- **Objectives:** Establish the repository blueprint and safe initialization files.
- **Implementation tasks:** Create `README.md`, `.gitignore`, and `.env.example`. Validate structure, secrets, ignore rules, and Markdown consistency.
- **Dependencies:** None.
- **Deliverables:** Three approved initialization files.
- **Validation checks:** 38 sections present, five Mermaid diagrams present, no credentials, `.env.example` trackable, representative generated artifacts ignored, representative metadata trackable.
- **Acceptance criteria:** No other files, directories, branches, commits, installs, or implementation work are created. User approval is required before the first commit.

### Stage 1 — Requirements and technical feasibility

- **Status:** `[Implemented]` on 2026-11-29. Records: [docs/feasibility/README.md](docs/feasibility/README.md) and [docs/decisions/README.md](docs/decisions/README.md).
- **Objectives:** Verify that the provisional stack and provider assumptions are feasible.
- **Implementation tasks completed:** Inspected the host, Python tooling and installed packages; checked provider documentation and model catalogs; verified local Ollama availability; recorded credential policy, dataset and licensing constraints, CPU-only limits, and local binding defaults.
- **Dependencies:** Stage 0.
- **Deliverables:** Five feasibility documents and three architecture decision records.
- **Validation checks:** Each stack item marked verified, provisional, optional, or rejected. No provider credential assumed. No inference, install, download, or application source change performed.
- **Acceptance criteria:** Findings and provider feasibility are documented before implementation depends on them. Final dependency pins remain deferred to Stage 2; cloud feasibility remains `[Unverified]` pending credentials and approval.

### Stage 2 — Project foundation and environment setup

- **Status:** `[Implemented]` on 2026-11-29. Records: [docs/development/README.md](docs/development/README.md) and [ADR 0004](docs/decisions/0004-stage-2-foundation.md).
- **Objectives:** Create the minimal, reproducible software foundation without starting deferred research components.
- **Implementation tasks completed:** Defined the `src/cortexroute` package, Hatchling metadata and locked dependencies, typed settings preserving all `.env.example` variables, allowlisted structured logging and request context, a FastAPI factory with safe lifespan and `/health`, generic error envelopes, a loopback-only entry point, tests, and CI.
- **Dependencies:** Stage 1 feasibility decisions.
- **Deliverables:** `pyproject.toml`, `uv.lock`, source foundation, 40 tests, and `.github/workflows/ci.yml`.
- **Validation checks:** `uv lock --check`, locked sync, Ruff formatting/lint, strict mypy, pytest with 90% coverage, `uv pip check`, `uv audit`, `uv build`, loopback `--check`, and CI all passed.
- **Acceptance criteria:** The mock-only test suite runs without network access or credentials; only simulation execution is accepted; no provider, model, dataset, persistence, dashboard, or inference component was added.
- **Deferred:** Provider adapters, model registry, shared domain schemas, seed application, persistence, dashboard, offline replay, live execution, ML training, and benchmarking remain `[Not Started]`.

### Stage 3 — Model registry and provider integrations `[Implemented/In Progress - controlled verification]`

- **Objectives:** Establish provider-neutral model metadata and basic execution capability.
- **Implementation tasks:** Implement registry schema, provider adapter interface, mock provider, normalized response schema, failure taxonomy, basic provider execution, and minimal telemetry collection.
- **Dependencies:** Stage 2.
- **Deliverables:** Registry metadata, adapter contracts, mock and optional real adapters, telemetry records.
- **Validation checks:** Contract tests pass; mock execution returns normalized responses; timeouts and failures emit telemetry; no real provider call occurs in simulation mode.
- **Acceptance criteria:** Adding a provider does not change routing code; basic execution evidence is available for Stage 4.

### Stage 4 — Research dataset preparation

- **Objectives:** Build the benchmark foundation and evidence protocol.
- **Implementation tasks:** Define dataset schema, evidence classes, quality evaluation protocol, rubric versioning, duplicate checks, group-aware splits, pilot benchmark harness, evidence collection, and experiment-driven suitability labeling.
- **Dependencies:** Stages 2 and 3.
- **Deliverables:** Dataset manifest, split manifest, rubric files, labeling protocol, pilot harness, evidence records.
- **Validation checks:** Duplicate and leakage checks pass; training, validation, and test groups are independent; evidence classes are recorded; failed pilot requests are retained.
- **Acceptance criteria:** Pilot evidence is sufficient to train and validate models without using held-out test data; simulated evidence is clearly marked and excluded from final claims.

### Stage 5 — Query analysis and feature engineering

- **Objectives:** Convert queries into decision-time features.
- **Implementation tasks:** Implement length, lexical, structural, task, complexity, capability, and optional semantic features; define feature schema versioning.
- **Dependencies:** Stages 2 and 4.
- **Deliverables:** Feature extractors, feature schema, feature tests.
- **Validation checks:** Deterministic extraction; no post-decision fields; as-of correctness for historical features; transformers fit on training data only.
- **Acceptance criteria:** A query can be converted into a versioned feature vector reproducible from the dataset manifest.

### Stage 6 — Baseline and rule-based routing

- **Objectives:** Implement interpretable baselines.
- **Implementation tasks:** Fixed-model strategies, rule engine, rule versioning, explanation output, and baseline tests.
- **Dependencies:** Stages 3, 4, and 5.
- **Deliverables:** Fixed and rule-based router modules, rule documentation.
- **Validation checks:** Deterministic decisions; explanations identify matched rules; candidates respect capability and cost constraints.
- **Acceptance criteria:** Baselines can be benchmarked under the same interface as later routers.

### Stage 7 — ML model training and evaluation

- **Objectives:** Train and validate task, complexity, and suitability classifiers.
- **Implementation tasks:** Compare candidate algorithms, cross-validate on training data, tune on validation data, evaluate final test only after freezing choices, register selected models with model cards.
- **Dependencies:** Stages 3, 4, 5, and 6, using measured, automated, human-validated, or clearly marked evidence from the pilot harness.
- **Deliverables:** Training scripts, comparison tables, selected model artifacts, model cards.
- **Validation checks:** Leakage checks pass; test data not used for selection; metrics include macro-F1 and per-class results; seeds recorded.
- **Acceptance criteria:** Algorithm choice is justified from validation evidence and no simulated result is reported as final.

### Stage 8 — Multi-objective intelligent routing

- **Objectives:** Build and calibrate utility-based routing.
- **Implementation tasks:** Implement candidate ranking, normalization, constraints, utility variants, explanation terms, and weight calibration.
- **Dependencies:** Stages 6 and 7, plus training and validation evidence from Stages 3 and 4.
- **Deliverables:** Multi-objective scorer, calibration protocol, utility config versions.
- **Validation checks:** Calibration uses training and validation evidence only; held-out queries remain untouched; deterministic scoring tests pass.
- **Acceptance criteria:** Utility weights, normalization bounds, and constraints are traceable to approved evidence and versioned configs.

### Stage 9 — Model execution and fallback management

- **Objectives:** Harden execution behavior.
- **Implementation tasks:** Timeouts, bounded retries, backoff, cost checks, ranked fallback, failure classification, and telemetry expansion.
- **Dependencies:** Stages 3 and 8.
- **Deliverables:** Execution manager, fallback manager, fault-injection tests.
- **Validation checks:** No unbounded retries; failed requests counted; fallback trace complete; cost checks occur before live calls.
- **Acceptance criteria:** Execution completes, degrades, or fails in a controlled and fully logged manner.

### Stage 10 — Backend API and database

- **Objectives:** Expose application functionality through an authoritative backend.
- **Implementation tasks:** Implement SQLite schema, config snapshots, API endpoints, request history, metrics endpoints, and run registration.
- **Dependencies:** Stages 2, 3, 8, and 9.
- **Deliverables:** FastAPI service, database schema, API tests.
- **Validation checks:** API integration tests pass with mock provider; no secrets returned; local-only binding default.
- **Acceptance criteria:** Backend is the sole source of application state and metrics.

### Stage 11 — Frontend and analytics dashboard

- **Objectives:** Provide interactive research analytics.
- **Implementation tasks:** Build Streamlit pages using Plotly, decision explorer, model comparison, trade-off views, reliability views, and data-integrity views.
- **Dependencies:** Stage 10.
- **Deliverables:** Dashboard pages and smoke tests.
- **Validation checks:** Evidence classes displayed; simulated data clearly marked; no raw logging enabled by default.
- **Acceptance criteria:** Dashboard reads backend-owned data and does not introduce independent state.

### Stage 12 — Benchmarking and quality evaluation

- **Objectives:** Conduct full comparative benchmarking.
- **Implementation tasks:** Freeze independent held-out queries, run fixed, rule, ML, and multi-objective strategies, collect raw artifacts, compute quality, cost, latency, reliability, suitability, and fallback metrics.
- **Dependencies:** Stages 4, 9, and 10.
- **Deliverables:** Benchmark run IDs, artifact manifests, metric files, approved summaries.
- **Validation checks:** Held-out test queries were not used in training or calibration; mean/median/P95 latency computed; failed requests included; checksums verified.
- **Acceptance criteria:** All final comparisons are reproducible from preserved configurations and artifacts.

### Stage 13 — Optional adaptive routing experiments

- **Objectives:** Explore adaptive routing without live-traffic risk.
- **Implementation tasks:** Offline contextual bandit simulation, logged-feedback replay, safety constraints, and reward analysis.
- **Dependencies:** Stages 10, 11, and 12.
- **Deliverables:** Offline bandit harness and analysis.
- **Validation checks:** Live adaptation disabled by default; offline reward estimates include uncertainty; no test-set leakage.
- **Acceptance criteria:** Live adaptive routing requires separate explicit approval and is not part of default operation.

### Stage 14 — Research experiments and result analysis

- **Objectives:** Analyze validated experimental outcomes.
- **Implementation tasks:** Statistical comparisons, ablation studies, cost-quality-latency trade-off analysis, reliability analysis, and limitation documentation.
- **Dependencies:** Stage 12 and optional Stage 13.
- **Deliverables:** Analysis scripts, result summaries, figures, limitations list.
- **Validation checks:** Every claim maps to run IDs and approved artifacts; no fabricated findings; negative results preserved.
- **Acceptance criteria:** Conclusions are supported only by validated evidence.

### Stage 15 — Testing, security and performance optimization

- **Objectives:** Harden the complete system.
- **Implementation tasks:** Expand test coverage, secret scanning, dependency audit, latency overhead profiling, redaction tests, and performance fixes.
- **Dependencies:** Stages 2 through 14 as applicable.
- **Deliverables:** Final test suite, security notes, performance report.
- **Validation checks:** Agreed coverage thresholds pass; no critical secret exposure; routing overhead measured separately from provider latency.
- **Acceptance criteria:** Security and performance gates are documented and satisfied.

### Stage 16 — Final validation and release

- **Objectives:** Reproduce and freeze a stable release.
- **Implementation tasks:** Clean-environment reproduction, version pinning, release notes, final artifact checks, and tag preparation.
- **Dependencies:** Stage 15.
- **Deliverables:** Validated release state, changelog, release tag after approval.
- **Validation checks:** Clean reproduction succeeds; checksums match; `main` contains only validated state.
- **Acceptance criteria:** Release is reproducible and all unresolved limitations are documented.

### Stage 17 — Academic report, presentation and demonstration

- **Objectives:** Prepare academic submission materials outside the engineering blueprint.
- **Implementation tasks:** Write independently authored report chapters, prepare presentation, demonstrate system behavior, and complete originality checks.
- **Dependencies:** Stages 14 and 16.
- **Deliverables:** Academic report, slides, demo evidence.
- **Validation checks:** No fabricated citations or conclusions; AI-assistance disclosure requirements clarified; results trace to approved run artifacts.
- **Acceptance criteria:** Academic artifacts satisfy institutional rules and remain distinct from repository engineering documentation.

---

## 33. Git branching and commit strategy

Branch model:

| Branch | Purpose |
|---|---|
| `main` | Stable and validated versions. |
| `develop` | Active development integration. |
| `feature/*` | Individual implementation features. |
| `experiment/*` | Research experiments and analysis variants. |
| `fix/*` | Bug fixes. |
| `docs/*` | Documentation improvements. |

Examples:

- `docs/stage-0-blueprint`
- `feature/query-feature-extractor`
- `experiment/ml-router-comparison`
- `fix/fallback-timeout-handling`

Conventional Commit formats:

- `docs: add Stage 0 engineering blueprint`
- `chore: add environment configuration template`
- `feat: implement query feature extractor`
- `test: add routing strategy contract tests`
- `experiment: add benchmark run manifest`
- `fix: correct fallback retry accounting`
- `refactor: isolate provider adapter interface`
- `security: redact sensitive request fields from logs`

Commit policy:

- Commit frequently in logically scoped units.
- Validate before committing.
- Avoid large unrelated commits.
- Avoid force-pushing.
- Never commit credentials, local databases, raw provider responses, sensitive datasets, or model weights.
- Do not commit generated experiment artifacts except approved result summaries and checksummed metadata.

---

## 34. Risks, dependencies and limitations

| Risk or limitation | Impact | Mitigation | Status |
|---|---|---|---|
| Python 3.13 package compatibility | Some libraries may lack compatible wheels. | Isolated environment and lockfile; defer pins until compatibility tests pass. | `[Verified]` for Stage 2 dependencies on Python 3.13.5 |
| SciPy / NumPy conflict | Observed global versions are incompatible (`scipy 1.15.3`, `numpy 2.5.2`). | Treat SciPy as optional; resolve explicitly in the isolated environment. | `[Observed]` global conflict; `[Verified]` exclusion from Stage 2 environment |
| No provider credentials assumed | Cloud experiments may be blocked. | Simulation first; mock and offline replay; record blocked experiments honestly. | `[Observed]` no credentials; `[Planned]` mitigation |
| Ollama may be unavailable or CPU-only | Local execution may be slow or infeasible. | Primary local provider with CPU-only baseline, bounded sequential runs, latency measured separately from cloud. | `[Observed]` service and models; performance `[Unverified]` |
| Provider API and pricing drift | Results may become stale. | Version provider metadata and pricing snapshots. | `[Planned]` |
| Data leakage | Inflated ML performance. | Group-aware splits, as-of features, frozen preprocessing, leakage tests. | `[Planned]` |
| Small or narrow dataset | Weak generalization. | Document limitations, use uncertainty estimates, avoid overclaims. | `[Planned]` |
| Quality label subjectivity | Suitability labels may be inconsistent. | Version rubric, separate automated and human-validated scores. | `[Planned]` |
| Nondeterministic generation | Benchmarks may vary. | Control temperature where supported, repeat trials, preserve raw artifacts. | `[Planned]` |
| SQLite concurrency | Benchmark timing may be affected. | WAL mode, short transactions, separate artifact files. | `[Planned]` |
| Cost overrun | Live experiments may incur charges. | Simulation default, zero-cost-limit default, explicit live-mode approval. | `[Planned]` |
| Academic-integrity risk | Invalid claims or originality issues. | Keep engineering and academic artifacts separate; no fabricated citations or findings. | `[Planned]` |

---

## 35. Expected deliverables

Engineering deliverables `[Planned]`:

- Versioned source code for routing, features, providers, execution, persistence, API, and dashboard.
- Automated test suite.
- Model registry metadata and provider adapter contracts.
- Dataset manifests, split manifests, rubric versions, and leakage-check records.
- Training scripts, model cards, and utility calibration records.
- Benchmark harness, run IDs, artifact manifests, and approved result summaries.
- Security and reproducibility documentation.

Research deliverables `[Planned]`:

- Documented benchmark dataset and labeling protocol.
- Classifier comparison results.
- Fixed, rule-based, ML, and multi-objective routing comparisons.
- Quality, cost, latency, reliability, suitability, and fallback analysis.
- Cost-quality-latency trade-off study.
- Optional offline adaptive-routing analysis.

Academic deliverables `[Planned; outside this README]`:

- Independently authored report.
- Presentation.
- Demonstration artifacts.
- Originality and AI-assistance disclosures as required by the institution.

---

## 36. Acceptance criteria and definition of completion

The project is complete when:

1. All planned modules are implemented and tested.
2. The repository contains no credentials, sensitive datasets, local databases, raw provider responses, or model weights.
3. The backend owns all application state and metrics.
4. Routing decisions are separable from provider execution.
5. Provider adapters satisfy a common interface.
6. Training, validation, and test datasets are independent and documented.
7. Duplicate, leakage, and future-information checks pass.
8. Held-out test data was not used for model selection or utility calibration.
9. Fixed, rule-based, ML, and multi-objective strategies are benchmarked with held-out queries.
10. Mean, median, and P95 latency are reported.
11. Failed requests are included in reliability analysis.
12. Measured, estimated, automated, human-validated, and simulated evidence are clearly distinguished.
13. Experiments are reproducible from versioned configs, seeds, manifests, rubrics, provider metadata, run IDs, and checksums.
14. No result, citation, novelty claim, or research finding is fabricated.
15. The dashboard reports backend-owned data and preserves evidence labels.
16. Live provider calls, adaptive routing, and raw logging remain disabled by default unless explicitly changed and documented.
17. Academic submission materials are separate from this engineering README.

---

## 37. Future enhancements

Possible later extensions `[Planned or Pending Decision]`:

- Additional provider adapters after feasibility approval.
- Better semantic features using local embeddings.
- More sophisticated annotator agreement analysis.
- Learned utility weights with strict offline evaluation.
- Safe online contextual bandit deployment after explicit approval.
- Multi-tenant API with authentication and quotas.
- Containerized local deployment.
- Improved cost forecasting.
- Richer model capability benchmarks.
- Dashboard alerting for reliability regressions.
- Longitudinal drift monitoring.

No future enhancement is assumed to be feasible or beneficial without evidence.

---

## 38. Current project status

Current status after Stage 2 project foundation:

- `[Implemented]` Stage 0 initialization: `README.md`, `.gitignore`, and `.env.example` are committed.
- `[Implemented]` Stage 0 Mermaid diagram rendering fix is merged; all five baseline diagrams are preserved.
- `[Implemented]` Stage 1 feasibility records in [docs/feasibility/README.md](docs/feasibility/README.md): environment, technology stack, providers and models, research feasibility, and risks/limitations.
- `[Implemented]` Stage 1 decision log in [docs/decisions/README.md](docs/decisions/README.md): dependency management, provider architecture, and execution/privacy.
- `[Implemented]` Stage 2 foundation in [docs/development/README.md](docs/development/README.md): isolated Python 3.13.5 environment, locked dependencies, typed settings, structured logging, request context, minimal FastAPI application, tests, and CI.
- `[Implemented]` Stage 2 decision record in [ADR 0004](docs/decisions/0004-stage-2-foundation.md), with verification recorded from local and CI runs.
- `[Implemented]` Application foundation source under `src/cortexroute/`; dedicated 40-test suite at 90% coverage.
- `[Implemented]` Backend health endpoint only; no database or persistence layer.
- `[Not Started]` Model registry implementation.
- `[Not Started]` Provider adapters, execution, and telemetry.
- `[Not Started]` Dataset collection and manifests.
- `[Not Started]` Feature engineering.
- `[Not Started]` Routing strategies.
- `[Not Started]` ML training.
- `[Not Started]` Utility calibration.
- `[Not Started]` Dashboard.
- `[Not Started]` Benchmarks.
- `[Not Started]` Adaptive routing.
- `[Not Started]` Offline replay and live execution.
- `[Not Started]` Academic report and presentation.

There are no trained models, downloaded datasets, downloaded weights, configured credentials in the repository, or validated research findings at this time. Stage 3B produced limited controlled verification observations: successful local Ollama `llama3.2:latest` and Groq `openai/gpt-oss-20b` inference-verified smoke checks, one failed real OpenRouter Gemma 4 attempt (rate-limited, `failed-real-attempt`), and deferred Gemini/Qwen paths. These are verification observations, not formal research benchmarks. Stage 4A offline research infrastructure is implemented; Stage 4B empirical dataset collection, real inference execution, and empirical ML training remain pending separate approval.
