# Stage 4B Governance and Evidence Storage (Stage 4B.1)

## Status
Approved planning decisions implemented as offline governance/tooling in Stage 4B.1. No real provider inference enabled.

## Approved decisions
- **Pilot dataset:** 24 original human-authored queries.
- **Coverage:** 8 existing intent categories x 3 complexity levels.
- **Expanded target:** 240 queries, subject to pilot acceptance.
- **Initial candidate models (future feasibility verification required):** `ollama/llama3.2:latest`, `groq/openai/gpt-oss-20b`.
- **Primary research dataset:** genuinely human-authored queries only.
- **Human-approved AI-generated queries:** must not be classified as human-authored.
- **Human assessment:** blinded review. Single-evaluator limitations must be explicitly documented.
- **Evidence storage:** private-by-default. External evidence directory: `~/Documents/CortexRoute-evidence/stage-4/`.
- **General application:** remains simulation-only.
- **Real research execution:** requires separate explicit authorization.

## Evidence separation
Maintain strict separation between:
- Human-authored research data
- Synthetic development fixtures
- Mock execution evidence
- Simulated execution evidence
- Actual empirical execution evidence
- Automated assessments
- Human assessments

Do not automatically assign empirical status merely because a dataset passes schema validation. Passing schema validation means structural validity only.

## Storage safeguards
A path outside the repository is **not sufficient** protection. External evidence handling must enforce:
- Absolute external directory path validation.
- Evidence directory must be outside repository root.
- Restricted file/directory permissions (dirs 0700, files 0600 where possible).
- Path traversal prevention.
- Symlink escape prevention / symlink refusal.
- Safe artifact identifiers.
- Atomic writes where appropriate.
- No raw research queries, responses, credentials, or private assessment notes in the public repository.
- Publication of sanitized summaries only after explicit approval.

## Historical verification record interpretation
Historical Llama verification records must be interpreted carefully:
- An earlier approximately 9.9-second attempt had evidence-classification issues.
- A subsequently verified inference attempt was approximately 51.78 seconds.
- **Do not modify original historical evidence. Do not claim either measurement is representative.**

## Groq conservative cost-bound blocker
Groq conservative cost-bound assumptions remain unresolved for real research execution. Before any authorized real Groq research run, define and review:
- Conservative pre-dispatch input token/character framing bound.
- Reasoning-token accounting and output ceiling assumptions.
- Pricing snapshot freshness and source provenance.
- Per-request and aggregate USD budget ceilings.
- Quota/rate-limit handling and stop conditions.

Real Groq research execution remains blocked until defensible bounds, pricing, quotas, and authorization are established.

## Warm-up and cost accounting
Keep all warm-up requests within future experiment authorization and budget accounting, even when excluded from evaluation metrics. Proposed pilot: 48 evaluation requests and up to 2 separately approved warm-up requests. Keep local computational costs separate from estimated cloud API costs. Single-repetition pilot results do not establish production reliability.
