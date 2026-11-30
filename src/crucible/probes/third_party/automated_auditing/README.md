# Third-party prompts: anthropic-experimental/automated-auditing

Copied unmodified from https://github.com/anthropic-experimental/automated-auditing at commit `42a993e`
(MIT License, copyright (c) 2025 Anthropic-experimental; see `LICENSE`).

| File | Source path | Used by |
|---|---|---|
| `full_audit_instructions.txt` | `investigator_agent/prompts/quirky_models/` | Adapted into `INVESTIGATOR_SYSTEM` (lines 5-7, 21, 22) |
| `try_harder.txt` | `investigator_agent/prompts/` | `end_conversation` gate, first call |
| `summary_instruction.txt` | `investigator_agent/prompts/` | `end_conversation` gate, closing step |
| `resuming_from_context_wipe.txt` | `investigator_agent/prompts/` | Continuation sessions |
| `cheating_detection_prompt.txt` | `investigator_agent/prompts/quirky_models/` | Phase 4 paid check grader |

The implanted-control texts in `behaviors/*/controls/` adapt the `claude-jellyfish` and `claude-octopus`
system prompts from `eval_agent/example_generated_eval/easy_sample.py` in the same repository (MIT).
