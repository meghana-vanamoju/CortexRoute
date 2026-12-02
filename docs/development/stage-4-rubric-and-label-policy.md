# Stage 4 Rubric and Label Policy

## Rubric
Versioned in `configs/research/rubric.v1.json`. Criteria have max score, weight,
applicability, required flag, and hard-fail-on-zero behavior. Missing required evidence
yields `meets_minimum_quality=null`; hard fails can force false.

## Deterministic checks
Exact match, required terms, length bounds, JSON validity, regex, Python syntax-only (AST parse).
No arbitrary generated code execution.

## Label policy
Versioned in `configs/research/label-policy.v1.json`. Empirical labels require genuine eligible
real observations and quality assessments. Simulation/mock produce development-only labels (`empirical=false`).
Missing observations are not negative labels. Missing monetary cost is not zero. Local API charges
are distinguished from computational cost. Reliability includes failed attempts and denominators;
single observations are not established reliability estimates. No test-set threshold fitting.
