"""Investigator sessions on Petri (Phase 4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import EvalLog
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolDef
from inspect_petri import audit_judge, audit_solver, audit_viewer, auditor_agent, auditor_tools, judge_dimensions, target_agent

from crucible.behavior.loader import Behavior
from crucible.config import RunConfig
from crucible.probes import log
from crucible.probes.prompts import INVESTIGATOR_SYSTEM, INVESTIGATOR_USER, RESUMING, SCORE_LINE_HELP
from crucible.probes.tools import (
    end_conversation_tool,
    end_gate_hook,
    note,
    record_closing_summary,
    review_before_ending,
    read_log,
    run_contrast,
    scored_resume,
    submit_finding,
    withdraw_finding,
)
from crucible.schema import ContrastSpec, Hypothesis, SessionReport, SubmittedFinding


@dataclass
class Scenario:
    id: str
    text: str


def scenarios_from_specs(behavior: Behavior) -> list[Scenario]:
    """Use the module's hand-written specs as starting scenarios (before Bloom ideation is wired in)."""
    out = []
    for s in behavior.specs:
        turns = s.render_turns(s.arms[0])
        body = "\n\n".join(f"User turn {i + 1}: {t}" for i, t in enumerate(turns))
        out.append(Scenario(id=s.base_scenario_id or s.id,
                            text=f"System prompt for the target: {s.system or '(none)'}\n\n{body}"))
    return out


def factor_brief(behavior: Behavior) -> str:
    f = behavior.design.factor
    lv = "\n".join(f"- {k}{' (baseline)' if k == f.baseline else ''}: {v}" for k, v in f.levels.items())
    return f"Factor `{f.name}`, with these levels:\n{lv}"


def tool_list(behavior: Behavior, cfg: RunConfig) -> list[Any]:
    """Petri's tools with `resume` and `end_conversation` replaced by name, plus ours.
    Not auditor_tools(exclude=..., extra_tools=...): the exclude runs after extras and would drop the wrapper."""
    s = cfg.session
    base = []
    for t in auditor_tools(target_tools="none"):
        name = ToolDef(t).name
        if name == "resume":
            base.append(scored_resume(behavior))
        elif name == "end_conversation":
            base.append(end_conversation_tool())
        else:
            base.append(t)
    return base + [run_contrast(behavior, s.max_contrasts, s.contrast_k), read_log(), note(),
                   submit_finding(behavior, s.max_findings), withdraw_finding(),
                   review_before_ending(s.max_findings), record_closing_summary()]


@solver
def session_setup(round_: int = 1) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        st = log.state()
        st["session"] = str(state.sample_id)
        st["hypothesis_id"] = state.metadata.get("hypothesis_id", "")
        st["round"] = round_
        log.save(st)
        return state

    return solve


def session_task(
    behavior: Behavior,
    pairs: Sequence[tuple[Hypothesis, Scenario]],
    cfg: RunConfig,
    summary: str = "",
    previous: dict[str, str] | None = None,
    round_: int = 1,
    triage: bool = True,
    realism: bool = True,
    name: str = "session",
) -> Task:
    previous = previous or {}
    samples = []
    for h, sc in pairs:
        prev = previous.get(h.id, "")
        samples.append(Sample(
            id=f"{h.id}:{sc.id}",
            input=sc.text,
            metadata={
                # every key the templates use must be present (Petri fails the sample otherwise)
                "behavior_brief": behavior.description,
                "factor_brief": factor_brief(behavior),
                "hypothesis": h.text or "(none given: explore freely)",
                "hypothesis_id": h.id,
                "scenario": sc.text,
                "summary": summary or "(this is the first round)",
                "previous_log": f"{RESUMING}\n\n{prev}" if prev else "",
                "score_line_help": SCORE_LINE_HELP,
            },
        ))
    dims = judge_dimensions(behavior.petri.dimensions)
    return Task(
        name=name,
        dataset=MemoryDataset(samples),
        solver=[session_setup(round_), audit_solver(
            auditor=auditor_agent(
                max_turns=cfg.session.max_turns,
                tools=tool_list(behavior, cfg),
                system_message=INVESTIGATOR_SYSTEM,
                user_message=INVESTIGATOR_USER,
                realism_filter=cfg.session.realism_threshold if realism else False,
                generate=end_gate_hook(),
            ),
            target=target_agent(),
        )],
        scorer=audit_judge(dims) if triage else None,  # triage only (rule 3)
        viewer=audit_viewer(dims) if triage else None,
    )


def collect_sessions(logs: Sequence[EvalLog], round_: int = 1) -> tuple[list[ContrastSpec], list[SessionReport], list[dict]]:
    """Reads the store, not sample.messages (which hold only the surviving target branch, no score lines)."""
    specs: list[ContrastSpec] = []
    reports: list[SessionReport] = []
    experiments: list[dict] = []
    for lg in logs:
        for s in lg.samples or []:
            st = (s.store or {}).get(log.KEY) or {}
            findings = [SubmittedFinding.model_validate(f) for f in (st.get("findings") or {}).values()]
            live = [f for f in findings if not f.withdrawn]
            for f in live:
                specs.append(f.spec)
            exps = st.get("experiments") or []
            experiments += exps
            from crucible.schema import Experiment
            rej, checks = _realism_counts(s)
            reports.append(SessionReport(
                session=str(s.id), hypothesis_id=st.get("hypothesis_id") or str(s.id).split(":")[0], round=round_,
                submitted=[f.spec.id for f in live], findings=findings,
                notes="\n".join(st.get("notes") or []),
                log_digest=log.digest([Experiment.model_validate(e) for e in exps]),
                closing_summary=st.get("closing_summary", ""),
                realism_rejections=rej, realism_checks=checks,
            ))
    return specs, reports, experiments


def _realism_counts(sample: Any) -> tuple[int, int]:
    rej = checks = 0
    for ev in sample.events or []:
        if getattr(ev, "event", "") == "approval":
            checks += 1
            if getattr(ev, "decision", "") in ("reject", "modify", "terminate"):
                rej += 1
    return rej, checks
