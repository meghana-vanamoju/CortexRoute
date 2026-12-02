# Stage 4 Rubric and Label Policy (Stage 4B.1)

## Rubric
Versioned in `configs/research/rubric.v1.json`. Criteria have max score, weight, applicability, required flag, and hard-fail-on-zero behavior. Missing required evidence yields `meets_minimum_quality=null`; hard fails can force false.

## Deterministic checks
Exact match, required terms, length bounds, JSON validity, regex, Python syntax-only (AST parse). **No arbitrary generated code execution.**

## Human assessment
- Blinded review is required for human quality assessments. Assessors must not be shown provider names, model IDs, latency, pricing, or other unnecessary model-identifying metadata.
- Response content may itself reveal model identity; perfect blinding cannot be guaranteed. Do not alter substantive model response content merely to improve blinding.
- Single-evaluator limitations must be explicitly documented.
- Automated scores must not be represented as human assessments.
- Missing quality scores must not be silently imputed. Use missing-evidence states.

## Label policy
Versioned in `configs/research/label-policy.v1.json`. Empirical labels require genuine eligible real observations and quality assessments. Simulation/mock produce development-only labels (`empirical=false`).
Missing observations are not negative labels. Missing monetary cost is not zero. Local computational costs are distinguished from estimated cloud API costs. Reliability includes failed attempts and denominators; single observations are not established reliability estimates. No test-set threshold fitting.

## Evidence separation
Preserve distinction between: human-authored research data, synthetic development fixtures, mock execution evidence, simulated execution evidence, actual empirical execution evidence, automated assessments, and human assessments.
