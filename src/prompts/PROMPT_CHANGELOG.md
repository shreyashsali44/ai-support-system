# Prompt Changelog

All prompt changes are documented here.
Format: [version] - [date] - [description]

---

## [1.0.0] - 2024-01-01

### Added
- `triage_system` — System prompt for ticket triage agent
- `triage_classification` — Classification prompt returning structured JSON
- `triage_routing` — Team routing recommendation prompt
- `triage_draft_response` — Professional first-response draft generator
- `account_health_system` — System prompt for TAM health summarizer
- `account_health_summary` — Executive summary generation prompt
- `account_health_risks` — Risk and escalation signal detection prompt
- `account_health_talking_points` — TAM call preparation prompt
- `eval_judge_triage` — LLM-as-Judge evaluation prompt for Task 1
- `eval_judge_account_health` — LLM-as-Judge evaluation prompt for Task 2

### Notes
- All prompts use temperature=0 for deterministic output
- Prompts require verbatim quoting from ticket bodies (Task 2)
- Classification prompts return raw JSON only (no markdown blocks)