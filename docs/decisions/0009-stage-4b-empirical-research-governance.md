# ADR 0009 — Stage 4B Empirical Research Governance and Offline Preparation

## Status
Accepted for Stage 4B.1 offline implementation (governance, dataset tooling, blinded assessment workflow). Real empirical execution remains unauthorized.

## Context
Stage 4A provides offline research schemas, validation, labeling, and a simulation/mock-only harness. Stage 4B requires empirical evidence collection under strict safety, privacy, and scientific controls.

## Decision
- Adopt 24-query pilot (8 intents x 3 complexities), 240-query expansion target subject to pilot acceptance.
- Primary research dataset must be genuinely human-authored; human-approved AI-generated queries must not be classified as human-authored.
- Private-by-default evidence in approved external directory `~/Documents/CortexRoute-evidence/stage-4/`; outside-repo location is necessary but not sufficient protection.
- Blinded human assessment required; single-evaluator limitations documented; automated scores not human assessments; missing scores not imputed.
- General app remains simulation-only; real research execution requires separate explicit authorization and resolved cost/safety blockers.
- Groq conservative cost-bound assumptions remain unresolved blocker for real Groq research.
- Historical Llama verification records retained unchanged; neither ~9.9s nor ~51.78s measurement is representative.

## Consequences
- Enables safe offline preparation and owner-authored dataset workflow.
- Real empirical execution, ML training on empirical labels, and adaptive routing remain blocked pending later approved work packages.
