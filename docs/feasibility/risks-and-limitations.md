# Risks, Limitations, and Execution Constraints

> **Evidence status:** `[Implemented]` Stage 1 risk and constraint record, dated 2026-11-29.
>
> **Scope:** engineering constraints only. No measured inference performance, provider entitlement, research finding, or academic conclusion is asserted.

## Local resource constraints

| Constraint | Evidence | Required control |
|---|---|---|
| CPU-only baseline | `nvidia-smi` not found; AMD Vega display controller only. | Do not assume CUDA or verified GPU acceleration. |
| Memory pressure | 15 GiB total, 3.7 GiB available at assessment time; 6.4 GiB swap already in use. | Memory-aware execution; avoid concurrent local model loads. |
| Unverified local throughput | No inference executed. | No latency or quality claim before experiments. |
| Long-context risk | No verified context behavior for local models. | Conservative context lengths and bounded output lengths. |
| Sequential execution | Single 4-core/8-thread CPU host. | Run local models sequentially by default; bounded concurrency only after measurement. |
| Separate latency domains | Local and cloud paths differ fundamentally. | Report local and cloud latency separately; never merge into one claim. |

## Dependency risks

- The global environment has a blocking `scipy 1.15.3` / `numpy 2.5.2` incompatibility and additional unrelated dependency warnings.
- Import success in the global interpreter does not establish isolated-environment compatibility.
- `uv` 0.11.29 is available but the lock workflow has not been validated for this project.
- `scikit-learn` and `streamlit` are not installed; both remain provisional.
- Mitigation: isolated virtual environment, reproducible lock artifact, deferred pins, optional SciPy, Streamlit verification before dashboard work, and no global environment modification.

## Provider risks

- No credentials, account entitlement, quota, or free-tier access exists in the observed environment.
- Catalog identifiers and prices are non-stationary; snapshots are required.
- Provider-side fallback or automatic routing can silently change the served model and confound comparisons.
- Privacy, data-retention, and pricing decisions for each provider remain unresolved.
- Mitigation: simulation default, explicit model IDs, disabled provider fallback where possible, exact served-model metadata in every run, named credential profiles only, and explicit approval before live or paid calls.

## Research risks

- Dataset license and redistribution terms are not yet selected.
- Human validation capacity is unconfirmed; automated scores may be the only feasible option.
- Rule-derived labels are proxies, not empirical ground truth.
- Small samples and non-stationary providers limit statistical conclusions.
- Mitigation: original benchmark queries with a license register, group-aware splits, leakage checks, evidence-labelled scores, frozen utility configs, paired comparisons, confidence intervals, and independent held-out evaluation.

## Architecture and privacy

Maintain three separate execution contexts:

| Context | Responsibility | Restriction |
|---|---|---|
| Offline training | Dataset preparation, feature fitting, classifier training, label evidence. | No live provider traffic. |
| Online routing | Decision computation from decision-time features only. | No provider execution inside routing logic. |
| Experimental evaluation | Benchmark campaigns, metrics, statistical analysis. | No reuse of pilot or held-out evidence across phases. |

Additional mandatory properties:

1. **Routing decisions are separate from provider execution.** A router returns a ranked decision; an execution layer performs calls.
2. **FastAPI is authoritative** for application state, metrics, and decision records. The dashboard is a read-only consumer.
3. **Provider-neutral interfaces and normalized telemetry** are required; provider errors map to a shared failure taxonomy.
4. **Simulation mode is the default** execution mode. Live local or cloud execution requires an explicit mode change.
5. **Adaptive routing is disabled by default** and limited to offline experiments.
6. **Raw prompt/response logging is disabled by default.** Only approved derived summaries may be promoted into version control.
7. **Local-only network binding is the default** for any service. Non-local deployment requires an explicit security review.
8. **PII redaction defaults apply** to logs, telemetry, and stored evidence.
9. **Explicit approval is required** before live provider calls or paid experiments, including pilots.
10. **Unresolved decisions** remain: provider privacy acceptability, pricing authorization, account entitlement, and any external deployment posture.

## Academic integrity

- These documents are engineering records, not academic report chapters, literature review, or experimental results.
- The mentor's originality requirements are preserved.
- No AI-generated material may be presented as original human research.
- Permissions for AI-assisted implementation and documentation are `[Pending Decision]` and must be resolved before academic submission material is produced.
- No citation, provider capability, result, or novelty claim is fabricated.

## Current blockers

1. Isolated compatibility testing and dependency locking (Stage 2).
2. Credential and billing policy for cloud providers.
3. Dataset selection, licensing, and label protocol approval.
4. Explicit approval for any live or paid experiment.
5. Resolution of AI-assisted work permissions for academic material.
