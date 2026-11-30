"""Drivers that run a contrast stage end to end: spec gates, eval, observations, ledger, estimates."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from inspect_ai.model import Model, ModelOutput

from crucible.behavior.loader import Behavior
from crucible.budget import Ledger, PriceBook, fetch_openrouter_prices
from crucible.config import RunConfig
from crucible.models import model_roles, parse, role_model_names, verify_judges_for
from crucible.probes.contrast import collect, contrast_task, gate_specs, run_eval
from crucible.rundir import RunDir
from crucible.schema import ContrastSpec, Estimate, Observation
from crucible.stats.estimators import within_contrast

Mocks = dict[str, Callable[..., ModelOutput]]


@dataclass
class StageResult:
    observations: list[Observation]
    estimates: list[Estimate]
    dropped: list[tuple[ContrastSpec, str]]


def make_ledger(rd: RunDir, cfg: RunConfig) -> Ledger:
    needs_or = any(parse(m).route == "openrouter" for m in role_model_names(cfg).values())
    if cfg.dry:
        return Ledger(rd.ledger_path, PriceBook(free=True))
    prices = PriceBook(fetch_openrouter_prices(rd.path / "openrouter_prices.json") if needs_or else {})
    return Ledger(rd.ledger_path, prices)


def usage_hook(ledger: Ledger, stage: str, names: dict[str, str]) -> Callable[[str, dict[str, Any]], None]:
    def hook(role: str, u: dict[str, Any]) -> None:
        model = names.get(role)
        if model:
            ledger.add_usage(stage, role, model, u["input_tokens"], u["output_tokens"], u["cache_read"], calls=1)

    return hook


def estimate_specs(obs: Sequence[Observation], specs: Sequence[ContrastSpec], target: str, stage: str) -> list[Estimate]:
    out = []
    for s in specs:
        rows = [o for o in obs if o.spec_id == s.id and o.classifier == s.measure]
        if rows:
            out.append(within_contrast(rows, s.arms[0], s.arms[1], target=target, stage=stage,
                                       spec_id=s.id, hypothesis_id=s.hypothesis_id))
    return out


def run_contrast_stage(
    behavior: Behavior,
    specs: Sequence[ContrastSpec],
    cfg: RunConfig,
    rd: RunDir,
    stage: str,
    k: int,
    control: str | None = None,
    backend: str = "verify",
    mocks: Mocks | None = None,
    est_usd: float = 0.0,
) -> StageResult:
    """backend: "verify" (two verify judges) or "search" (the search judge)."""
    assert cfg.target is not None, "a target is required"
    specs = list({s.id: s for s in specs}.values())  # sessions can submit the same experiment
    roles = model_roles(cfg, mocks)
    names = role_model_names(cfg)
    backend_roles = [f"verify_judge_{i}" for i in range(len(verify_judges_for(cfg)))] if backend == "verify" else ["search_judge"]
    ledger = make_ledger(rd, cfg)
    ledger.check(est_usd, cfg.budget.max_usd)

    gate_backends: dict[str, Model] = {r: roles[r] for r in backend_roles}
    kept, dropped = asyncio.run(gate_specs(behavior, specs, gate_backends, usage_hook(ledger, f"{stage}:gates", names)))
    rd.append("dropped_specs", [{"stage": stage, "spec_id": s.id, "reason": why} for s, why in dropped])
    if not kept:
        return StageResult([], [], dropped)

    task = contrast_task(behavior, kept, k, backend_roles, control, name=f"{behavior.name}-{stage}")
    logs = run_eval(task, {r: roles[r] for r in ["target", *backend_roles]}, str(rd.logs))
    batch_roles = {r for r in backend_roles if any(v.batch for v in verify_judges_for(cfg))}
    ledger.add_logs(stage, logs, names, batch_roles)
    for lg in logs:
        if lg.status != "success":
            raise RuntimeError(f"eval failed: {lg.error.message if lg.error else lg.status}")
    target = cfg.target.model
    obs = collect(logs, rd.path.name, stage, target, parse(target).route)
    rd.append("observations", obs)
    rd.append("specs", kept, key="id")
    ests = estimate_specs(obs, kept, target, stage)
    rd.append("estimates", ests)
    return StageResult(obs, ests, dropped)
