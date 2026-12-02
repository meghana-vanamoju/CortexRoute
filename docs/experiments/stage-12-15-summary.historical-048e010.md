# Stage 12/14/15 Experiment Results

- Generated: 2026-12-01T10:02:11.694118+00:00
- Git revision: 3bc3eee8706dccc71a275263ad01948d64d4bbba

## Summary

### EXP-1 — Query feature extraction
- Evidence mode: synthetic_fixture_deterministic
- Sample size: 24
- Limitations: Fixtures are synthetic development fixtures; no empirical user query distribution claimed.

### EXP-2 — Routing strategy comparison
- Evidence mode: simulated
- Sample size: 24
- Limitations: Simulation-only; no real provider requests or real inference latency.; Synthetic/estimated costs; unknown costs are not converted to zero.; No response quality scoring fabricated.; Training samples are not independent held-out evaluation data.; Stage 4B empirical research pending.

### EXP-3 — ML development evaluation
- Evidence mode: simulated_synthetic_training
- Sample size: 45
- Limitations: Synthetic rule-derived labels; not empirical routing accuracy.; Small test set (7 samples).; Train/val/test split is stratified random, not group-aware by query group IDs.; No tuning on held-out test set.; Stage 4B empirical research pending.

### EXP-4 — Optimization preference comparison
- Evidence mode: simulated
- Sample size: 24
- Limitations: Simulated/heuristic objective scores; no real cost/latency measurements.; Stage 4B empirical research pending.

### EXP-5 — Failure resilience
- Evidence mode: simulated_deterministic_failure_injection
- Sample size: 8
- Limitations: Deterministic simulation-only failure injection; no real provider faults.; Production safety boundaries not weakened.

### EXP-6 — Application performance
- Evidence mode: local_software_measurement
- Sample size: 24
- Limitations: Local machine measurements; not comparable across machines.; End-to-end includes simulated provider delay, not real LLM inference latency.; Small sample counts.

### EXP-7 — Existing real provider evidence
- Evidence mode: historical_smoke_test_evidence
- Sample size: 4
- Limitations: Smoke-test observations only; not statistically established model performance distributions.; No new real provider requests in this milestone.; Historical evidence not modified.
