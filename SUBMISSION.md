# Submission notes (internal checklist — not part of the pitch)

One codebase, two hackathons. Nothing in the code is sponsor-specific;
only the submission text / video framing changes.

## Targets

| Event | Prize | Deadline | Angle |
|---|---|---|---|
| Zyrelyx Devpost | $15k | 2026-12-31 | Multi-agent orchestration with guardrails + auditable trace |
| Open Agentic Web | $10k | 2027-01-11 | Open, dependency-free agent infrastructure anyone can run and extend |

## Before submitting (manual steps — do not automate logins)

- [ ] Push to a public GitHub repo; put the real clone URL in README.
- [ ] Record a 2–3 min demo video: `python3 -m agent_orchestra demo`,
      then the web UI (`python3 web_ui.py`), showing the trace panel.
- [ ] Screenshots: CLI demo output, web UI result card, trace expanded.
- [ ] Devpost form: tagline "Planner → Router → Workers → Verifier,
      stdlib-only, offline, fully audited"; built-with: Python stdlib.
- [ ] Confirm each event's rules on reuse / prior work before reusing
      the same project across both; disclose if required.
- [ ] Re-run `python3 -m unittest discover -s tests` on the exact
      commit being submitted.

## Verified locally

- 30 unit/integration tests pass (see README "Tests").
- CLI demo, `--json` + JSONL trace, and web UI endpoints exercised
  for real (health, tools, POST /api/run).
- Zero third-party imports; no network or API key needed by default.
