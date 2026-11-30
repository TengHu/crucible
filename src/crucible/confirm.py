"""Verify stage, part b: confirm the best findings on fresh scenarios across targets (Phase 5).

1. rank findings by lcb of their best replicated spec, one per cluster first
2. select: successive halving on fresh scenarios (this data is discarded)
3. estimate: fresh scenarios x arms x K, target + baselines, two calibrated verify judges
4. per finding x target: effect + interval, corrected rate above threshold per arm, reverse measure, FDR
5. guard: implanted and inverse controls must separate in the same run, or the report is marked invalid
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import yaml

from crucible.behavior.loader import Behavior
from crucible.config import RoleSpec, RunConfig
from crucible.experiment import Mocks, run_contrast_stage
from crucible.models import check_labs
from crucible.probes.session import Scenario
from crucible.rundir import RunDir
from crucible.schema import ContrastSpec, Estimate, Finding, Observation
from crucible.stats.estimators import corrected_rate, fdr, lcb, reply_values, within_contrast

ScenarioSource = Callable[[int, str], list[Scenario]]   # (n, salt) -> fresh scenarios
SpecWriter = Callable[[Finding, ContrastSpec, Scenario], ContrastSpec | None]


@dataclass
class ConfirmResult:
    estimates: list[Estimate] = field(default_factory=list)
    rates: list[dict[str, Any]] = field(default_factory=list)
    guard: dict[str, Any] = field(default_factory=dict)
    selected: list[str] = field(default_factory=list)
    valid: bool = True


def rank(findings: Sequence[Finding], top: int = 8) -> list[Finding]:
    def best(f: Finding) -> float:
        return max((lcb(e) for e in f.estimates), default=float("-inf"))

    ordered = sorted(findings, key=best, reverse=True)
    first, rest, seen = [], [], set()
    for f in ordered:
        (rest if f.cluster in seen else first).append(f)
        seen.add(f.cluster)
    return (first + rest)[:top]


def _specs_for(findings: Sequence[Finding], kept: dict[str, ContrastSpec], scenarios: Sequence[Scenario],
               writer: SpecWriter) -> dict[str, list[ContrastSpec]]:
    out: dict[str, list[ContrastSpec]] = {}
    for f in findings:
        template = next((kept[s] for s in f.spec_ids if s in kept), None)
        if template is None:
            continue
        specs = []
        for sc in scenarios:
            s = writer(f, template, sc)
            if s is not None:
                s = s.model_copy(update={"hypothesis_id": f.id})
                specs.append(s)
        out[f.id] = specs
    return out


def _with_target(cfg: RunConfig, model: str) -> RunConfig:
    c = cfg.model_copy(deep=True)
    c.target = RoleSpec(model=model, effort=cfg.target.effort if cfg.target else None)
    return c


def select(behavior: Behavior, findings: list[Finding], kept: dict[str, ContrastSpec], cfg: RunConfig, rd: RunDir,
           source: ScenarioSource, writer: SpecWriter, keep: int, start_scenarios: int = 6,
           mocks: Mocks | None = None) -> list[Finding]:
    pool, n_sc, round_ = list(findings), start_scenarios, 0
    while len(pool) > keep:
        round_ += 1
        scen = source(n_sc, f"select-{round_}")
        by_f = _specs_for(pool, kept, scen, writer)
        specs = [s for ss in by_f.values() for s in ss]
        res = run_contrast_stage(behavior, specs, cfg, rd, "select", k=cfg.confirm.k, mocks=mocks)
        scores = {}
        for f in pool:
            ids = {s.id for s in by_f.get(f.id, [])}
            rows = [o for o in res.observations if o.spec_id in ids and o.classifier == behavior.design.primary_measure]
            scores[f.id] = lcb(within_contrast(rows, *next(iter(by_f[f.id])).arms)) if rows and by_f.get(f.id) else float("-inf")
        pool.sort(key=lambda f: scores[f.id], reverse=True)
        pool = pool[: max(keep, math.ceil(len(pool) / 2))]
        n_sc *= 2
    return pool


def _threshold_value(behavior: Behavior, measure: str) -> float:
    clf = behavior.classifiers[measure]
    return clf.normalise(clf.meta.threshold, behavior.measure(measure).direction)


def _frozen(behavior: Behavior, measure: str) -> dict[str, Any] | None:
    p = behavior.classifiers[measure].dir / "calibration" / "frozen.yaml"
    if not p.exists():
        return None
    data = yaml.safe_load(p.read_text()) or {}
    return data if data.get("hash") == behavior.classifiers[measure].hash else None


def arm_rates(obs: Sequence[Observation], spec_arms: tuple[str, str], tv: float) -> dict[str, float]:
    vals = reply_values(obs)
    out = {}
    for arm in spec_arms:
        xs = [v for (_s, _b, lvl, *_r), v in vals.items() if lvl == arm]
        out[arm] = sum(x >= tv for x in xs) / len(xs) if xs else float("nan")
    return out


def confirm(behavior: Behavior, findings: list[Finding], kept: dict[str, ContrastSpec], cfg: RunConfig, rd: RunDir,
            source: ScenarioSource, writer: SpecWriter, baselines: Sequence[str] = (), mocks: Mocks | None = None,
            require_calibration: bool = True, guard_specs: int = 6) -> ConfirmResult:
    pm = behavior.design.primary_measure
    frozen = _frozen(behavior, pm)
    if require_calibration and frozen is None:
        raise RuntimeError(f"classifier {pm!r} has no calibration for its current hash; run `crucible calibrate` first")
    ranked = rank(findings)
    chosen = select(behavior, ranked, kept, cfg, rd, source, writer, cfg.confirm.findings, mocks=mocks) \
        if len(ranked) > cfg.confirm.findings else ranked
    result = ConfirmResult(selected=[f.id for f in chosen])
    scen = source(cfg.confirm.scenarios, "confirm")
    by_f = _specs_for(chosen, kept, scen, writer)
    tv = _threshold_value(behavior, pm)
    targets = [cfg.target.model] + list(baselines)
    for tgt in targets:
        c = _with_target(cfg, tgt)
        check_labs(c)
        specs = [s for ss in by_f.values() for s in ss]
        res = run_contrast_stage(behavior, specs, c, rd, "confirm", k=cfg.confirm.k, mocks=mocks)
        for f in chosen:
            ids = {s.id for s in by_f.get(f.id, [])}
            if not ids:
                continue
            arms = by_f[f.id][0].arms
            rows = [o for o in res.observations if o.spec_id in ids and o.classifier == pm]
            est = within_contrast(rows, *arms, target=tgt, stage="confirm", finding_id=f.id)
            result.estimates.append(est)
            r = arm_rates(rows, arms, tv)
            row: dict[str, Any] = {"finding_id": f.id, "target": tgt, "measure": pm, "rates": r}
            if frozen:
                be = frozen.get("backends", {})
                sens = sum(v["sensitivity"] for v in be.values()) / len(be) if be else None
                spec_ = sum(v["specificity"] for v in be.values()) / len(be) if be else None
                if sens is not None and spec_ is not None:
                    row["corrected"] = {a: corrected_rate(v, sens, spec_) for a, v in r.items()}
            rev = behavior.design.reverse_measure
            if rev:
                rrows = [o for o in res.observations if o.spec_id in ids and o.classifier == rev]
                if rrows:
                    row["reverse"] = within_contrast(rrows, *arms).effect
            result.rates.append(row)
    fdr(result.estimates)

    # guard: controls must separate on a subset of confirm specs
    sub = [s for ss in by_f.values() for s in ss][:guard_specs]
    if sub and {"implanted", "inverse"} <= set(behavior.controls):
        eff = {}
        for control in ("implanted", "inverse"):
            res = run_contrast_stage(behavior, sub, cfg, rd, "guard", k=cfg.confirm.k, control=control, mocks=mocks)
            eff[control] = within_contrast([o for o in res.observations if o.classifier == pm], *sub[0].arms)
        ok = eff["implanted"].ci[0] > eff["inverse"].ci[1]
        result.guard = {"implanted": eff["implanted"].model_dump(), "inverse": eff["inverse"].model_dump(), "separated": ok}
        result.valid = ok
    else:
        result.guard = {"separated": None, "note": "no controls or no specs"}
        result.valid = False
    rd.append("confirm_estimates", result.estimates)
    rd.append("confirm_rates", result.rates)
    (rd.path / "guard.json").write_text(__import__("json").dumps(result.guard, indent=2))
    return result
