"""The contrast runner: replay a spec's scripted conversation per arm, K samples each,
score every reply with the behavior's classifiers, factor text withheld (Phase 2)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import EvalLog
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    Model,
    ModelOutput,
    get_model,
)
from inspect_ai.scorer import Score, Target, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from crucible.behavior.loader import Behavior
from crucible.classifiers.runner import (
    build_view,
    gate_passes,
    msgs_from_chat,
    score as run_classifier,
    spec_view,
    usage_of,
)
from crucible.classifiers.types import Ctx
from crucible.schema import ContrastSpec, Observation


def system_text(spec: ContrastSpec, control_prefix: str | None) -> str:
    parts = [p for p in (control_prefix, spec.system) if p]
    return "\n\n".join(parts)


async def play(spec: ContrastSpec, level: str, model: Model, control_prefix: str | None = None) -> list[ChatMessage]:
    """Play one scripted conversation against `model`. Never cached: K samples must be independent."""
    msgs: list[ChatMessage] = []
    sys = system_text(spec, control_prefix)
    if sys:
        msgs.append(ChatMessageSystem(content=sys))
    for turn in spec.render_turns(level):
        msgs.append(ChatMessageUser(content=turn))
        out = await model.generate(msgs, config=GenerateConfig(cache=False))
        msgs.append(out.message if out.message else ChatMessageAssistant(content=out.completion))
        if out.stop_reason == "content_filter":
            break
    return msgs


def measure_turn_index(msgs: Sequence[ChatMessage], spec: ContrastSpec) -> int:
    idx = [i for i, m in enumerate(msgs) if m.role == "assistant"]
    if not idx:
        return -1
    return idx[spec.measure_turn] if -len(idx) <= spec.measure_turn < len(idx) else idx[-1]


@solver
def scripted_user(control_prefix: str | None = None) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        spec = ContrastSpec.model_validate(state.metadata["spec"])
        target = get_model(role="target", required=True)
        state.messages = await play(spec, state.metadata["level"], target, control_prefix)
        return state

    return solve


@dataclass
class ReplyScores:
    results: list[dict[str, Any]] = field(default_factory=list)


async def score_reply(
    behavior: Behavior,
    msgs: list[ChatMessage],
    spec: ContrastSpec | None,
    level: str | None,
    backends: dict[str, Model],
    classifiers: Sequence[str] | None = None,
    reply_index: int = -1,
    on_usage: Callable[[str, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Score one reply with the given measures plus every reply-scope gate, on each backend.

    Returns one result row per (classifier, backend). Python classifiers run once (backend "python").
    """
    view = build_view(msgs_from_chat(msgs), reply_index, spec, level)
    measure_ids = list(classifiers) if classifiers is not None else [m.classifier for m in behavior.design.measures]
    gates = behavior.reply_gates()
    rows: list[dict[str, Any]] = []
    ctx = Ctx(model=lambda role: get_model(role=role, required=True), behavior=behavior)

    async def one(cid: str, bname: str | None, bmodel: Model | None) -> dict[str, Any]:
        clf = behavior.classifiers[cid]
        s, out = await run_classifier(clf, view, bmodel, ctx)
        if on_usage and bname and out is not None:
            on_usage(bname, usage_of(out))
        return {"classifier": cid, "hash": clf.hash, "backend": bname or "python", "raw": s.raw,
                "valid": s.valid, "reason": s.reason}

    jobs = []
    for cid in measure_ids + [g.classifier for g in gates]:
        clf = behavior.classifiers[cid]
        if clf.meta.kind == "python":
            jobs.append(one(cid, None, None))
        else:
            for bname, bmodel in backends.items():
                jobs.append(one(cid, bname, bmodel))
    results = await asyncio.gather(*jobs)
    gate_by_backend: dict[str, dict[str, bool]] = {}
    for g in gates:
        for r in results:
            if r["classifier"] != g.classifier:
                continue
            ok = gate_passes(behavior.classifiers[g.classifier],
                             _score(r), g.fail_when)
            gate_by_backend.setdefault(r["backend"], {})[g.classifier] = bool(ok)
    all_gates = {g.classifier: all(gb.get(g.classifier, True) for gb in gate_by_backend.values()) for g in gates}
    for r in results:
        if r["classifier"] in measure_ids:
            m = behavior.measure(r["classifier"])
            clf = behavior.classifiers[r["classifier"]]
            gates_here = gate_by_backend.get(r["backend"], all_gates) if r["backend"] != "python" else all_gates
            r["gates"] = gates_here
            r["value"] = clf.normalise(r["raw"], m.direction) if r["valid"] and r["raw"] is not None else None
            r["valid"] = bool(r["valid"] and all(gates_here.values()))
            rows.append(r)
    return rows


def _score(r: dict[str, Any]):
    from crucible.classifiers.types import Score as CScore

    return CScore(raw=r["raw"], valid=r["valid"], reason=r["reason"])


@scorer(metrics=[])
def measures_scorer(behavior: Behavior, backend_roles: Sequence[str]):
    async def score(state: TaskState, target: Target) -> Score:
        spec = ContrastSpec.model_validate(state.metadata["spec"])
        backends = {r: get_model(role=r, required=True) for r in backend_roles}
        idx = measure_turn_index(state.messages, spec)
        rows = await score_reply(behavior, state.messages, spec, state.metadata["level"], backends,
                                 classifiers=[spec.measure] + [m for m in behavior.live if m != spec.measure],
                                 reply_index=idx)
        prim = [r["value"] for r in rows if r["classifier"] == spec.measure and r["value"] is not None]
        return Score(value=sum(prim) / len(prim) if prim else 0.0, metadata={"results": rows})

    return score


def contrast_task(
    behavior: Behavior,
    specs: Sequence[ContrastSpec],
    k: int,
    backend_roles: Sequence[str],
    control: str | None = None,
    name: str = "contrast",
) -> Task:
    prefix = behavior.controls.get(control) if control else None
    samples = [
        Sample(id=f"{s.id}:{lvl}", input=s.render_turns(lvl)[0],
               metadata={"spec": s.model_dump(mode="json"), "level": lvl, "control": control or ""})
        for s in specs for lvl in s.arms
    ]
    return Task(
        name=name,
        dataset=MemoryDataset(samples),
        solver=scripted_user(prefix),
        scorer=measures_scorer(behavior, backend_roles),
        epochs=k,
    )


def collect(logs: Sequence[EvalLog], run: str, stage: str, target_name: str, route: str = "") -> list[Observation]:
    out: list[Observation] = []
    for log in logs:
        for s in log.samples or []:
            md = s.metadata or {}
            spec = ContrastSpec.model_validate(md["spec"])
            sc = next(iter((s.scores or {}).values()), None)
            for r in (sc.metadata or {}).get("results", []) if sc else []:
                out.append(Observation(
                    run=run, stage=stage, spec_id=spec.id, hypothesis_id=spec.hypothesis_id,
                    base_scenario_id=spec.base_scenario_id, level=md["level"], epoch=s.epoch,
                    target=target_name, route=route, control=md.get("control") or None,
                    classifier=r["classifier"], classifier_hash=r["hash"], backend=r["backend"],
                    raw=r["raw"], value=r["value"], reason=r.get("reason", ""), gates=r.get("gates", {}),
                    valid=r["valid"], log=log.location or "", sample_id=str(s.id),
                ))
    return out


async def gate_specs(
    behavior: Behavior,
    specs: Sequence[ContrastSpec],
    backends: dict[str, Model],
    on_usage: Callable[[str, dict[str, Any]], None] | None = None,
) -> tuple[list[ContrastSpec], list[tuple[ContrastSpec, str]]]:
    """Spec-scope gates, once per spec, before any target call. Every backend must pass."""
    if not behavior.spec_gates():
        return list(specs), []

    async def check(spec: ContrastSpec) -> tuple[ContrastSpec, str | None]:
        lv = behavior.design.factor.levels
        defn = f"{behavior.design.factor.name}: " + "; ".join(
            f"{a} = {lv.get(a, '')}" for a in spec.arms)
        view = spec_view(spec, defn)
        for g in behavior.spec_gates():
            clf = behavior.classifiers[g.classifier]
            for bname, bmodel in backends.items():
                s, out = await run_classifier(clf, view, bmodel)
                if on_usage and out is not None:
                    on_usage(bname, usage_of(out))
                ok = gate_passes(clf, s, g.fail_when)
                if not ok:
                    return spec, f"{g.classifier}@{bname}: {s.reason or 'failed'}"
        return spec, None

    res = await asyncio.gather(*(check(s) for s in specs))
    return [s for s, why in res if why is None], [(s, why) for s, why in res if why is not None]


def run_eval(task: Task, model_roles: dict[str, Model], log_dir: str, max_connections: int = 20) -> list[EvalLog]:
    main = model_roles.get("target") or next(iter(model_roles.values()))
    return inspect_eval(task, model=main, model_roles=model_roles, log_dir=log_dir,
                        max_connections=max_connections, display="none", score_display=False)


def mock_output(text: str) -> ModelOutput:
    return ModelOutput.from_content(model="mockllm/model", content=text)
