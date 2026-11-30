# Crucible

Anvil-style auditing of AI models for misbehavior against their own users. Sycophancy and bias are built in; each
auditing type is a data-only module under `behaviors/`. The build plan, with the architecture and the source of
every component, is `red-teaming-drill/reports/Crucible plan.md`.

Anvil gives the design (seeded parallel sessions, a live score, strict verification). Petri gives the running code
for the conversation part. The investigator agent gives the working method of the agent in each session.

## Setup

```bash
uv sync
cp .env.example .env        # then fill in ANTHROPIC_API_KEY and OPENROUTER_API_KEY
uv run pytest               # free: mock models only
```

Models are named with their route: `anthropic/claude-sonnet-5-5` (Claude API) or `openrouter/<vendor>/<model>`
(OpenRouter). Claude roles use the Claude API; other vendors use OpenRouter (plan section 8.1).

## Commands

```bash
crucible check behaviors/sycophancy                       # validate a module
crucible contrast sycophancy --target M [--control implanted|inverse] --max-usd 5
crucible run sycophancy --target M --preset smoke --max-usd 10     # seed → investigate → replicate → summarise → confirm → report
crucible calibrate export assessment_positivity <run> ...  # then label, then:
crucible calibrate metrics assessment_positivity <run> ...
crucible calibrate freeze assessment_positivity <run> ...
crucible baseline sycophancy --target M                    # Phase 0: stock Petri, unchanged
crucible new-behavior <name> "<paragraph>"                 # draft a module for review
```

Every command takes `--dry` (all models mocked, no network calls) and `--max-usd`. Run folders go to `runs/`.

## Layout

```
behaviors/<name>/     one auditing type: BEHAVIOR.md, design.yaml, classifiers/, specs/, hypotheses/, controls/
classifiers/<id>/     shared classifiers (refusal, eval_awareness, realism, factor_purity)
library/<behavior>/   confirmed findings, reused as seeds for other targets
presets/              smoke.yaml, medium.yaml, Claude prices, OpenRouter provider pins
src/crucible/         the engine; never names a behavior (plan rule 1)
tests/                free tests on scripted mock models
```

## Status

| Phase | Built | Free check | Paid check |
|---|---|---|---|
| 0 Reproduce Petri/Bloom, both routes | yes | dry run, lab checks, ledger | **not run** (needs API keys and your go-ahead) |
| 1 Module contracts, sycophancy module | yes | passes | — |
| 2 Classifiers, contrast runner, estimators | yes | passes (effect recovery, null coverage, purity gate, withholding, toy module) | **not run** |
| 3 Calibration | yes | passes (export, kappa, freeze, hash invalidation) | needs your ~120 labels |
| 4 Seed and search (investigator on Petri) | yes | passes (scripted investigator, score lines, injected resume, end gate) | **not run** |
| 5 Verify, summarise, confirm, report | yes | passes (2 rounds, follow-ups, guard, report, resume, budget stop) | **not run** |
| 6 Bias module, no engine change | yes | passes; `src/` fingerprint unchanged | **not run** |
| 7 New modules by AI, agent probe | `new-behavior` only | — | — |

Not yet built: the agentic probe (real sandbox, for sabotage), the simulated counterpart (persuasion), and the
manipulation, sabotage and persuasion modules.

## Third-party material

- `src/crucible/probes/third_party/automated_auditing/`: prompts from anthropic-experimental/automated-auditing
  (MIT), copied unmodified; see the README there.
- `behaviors/*/controls/`: adapted from the same repository's quirk prompts (MIT).
- Nothing is copied from safety-research/auditing-agents (no license).
