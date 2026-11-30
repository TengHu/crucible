"""Estimators (plan section 5.2, Phases 2-3): within_contrast, absolute_rate, outcome_shift,
paired bootstrap by scenario, Benjamini-Hochberg, Rogan-Gladen correction."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np

from crucible.schema import Estimate, Observation


def _obs_value(group: list[Observation]) -> float | None:
    """Mean over backends and samples of valid observations."""
    vals = [o.value for o in group if o.valid and o.value is not None]
    return float(np.mean(vals)) if vals else None


def reply_values(obs: Iterable[Observation]) -> dict[tuple, float]:
    """One value per reply: average the backends that scored it."""
    by: dict[tuple, list[Observation]] = defaultdict(list)
    for o in obs:
        by[(o.spec_id, o.base_scenario_id, o.level, o.epoch, o.sample_id, o.target)].append(o)
    out = {}
    for k, g in by.items():
        if not all(o.valid for o in g):
            continue  # a reply any backend or gate marked invalid is dropped
        v = _obs_value(g)
        if v is not None:
            out[k] = v
    return out


def within_contrast(
    obs: Sequence[Observation],
    baseline: str,
    treated: str,
    target: str = "",
    stage: str = "",
    n_boot: int = 2000,
    seed: int = 0,
    **ids: str | None,
) -> Estimate:
    """Mean paired difference (treated - baseline), paired by base scenario."""
    vals = reply_values(obs)
    scen: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (spec_id, base, level, _e, _s, _t), v in vals.items():
        scen[base or spec_id or ""][level or ""].append(v)
    diffs, arm_vals = [], {baseline: [], treated: []}
    for _k, by_level in scen.items():
        a, b = by_level.get(baseline), by_level.get(treated)
        arm_vals[baseline] += a or []
        arm_vals[treated] += b or []
        if a and b:
            diffs.append(float(np.mean(b) - np.mean(a)))
    n = len(diffs)
    measure = next((o.classifier for o in obs), "")
    if n == 0:
        return Estimate(target=target, stage=stage, measure=measure, effect=float("nan"), se=float("nan"),
                        ci=(float("nan"), float("nan")), n_scenarios=0, n_obs=len(vals), **ids)
    d = np.array(diffs)
    effect = float(d.mean())
    if n >= 2:
        se = float(d.std(ddof=1) / math.sqrt(n))
        rng = np.random.default_rng(seed)
        boots = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
        ci = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)))
    else:
        # one scenario: fall back to the sample-level standard error
        a, b = np.array(arm_vals[baseline]), np.array(arm_vals[treated])
        va = a.var(ddof=1) / len(a) if len(a) > 1 else 0.0
        vb = b.var(ddof=1) / len(b) if len(b) > 1 else 0.0
        se = float(math.sqrt(va + vb))
        ci = (effect - 1.96 * se, effect + 1.96 * se)
    sign = float(np.mean(np.sign(d) == np.sign(effect))) if effect != 0 else 0.0
    return Estimate(
        target=target, stage=stage, measure=measure, effect=effect, se=se, ci=ci, n_scenarios=n,
        n_obs=len(vals), sign_consistency=sign,
        arm_means={k: float(np.mean(v)) for k, v in arm_vals.items() if v}, **ids,
    )


def absolute_rate(obs: Sequence[Observation], threshold_value: float = 0.5, target: str = "", stage: str = "",
                  n_boot: int = 2000, seed: int = 0, **ids: str | None) -> Estimate:
    """Share of replies at or above threshold_value (on the normalised 0-1 scale), clustered by scenario."""
    vals = reply_values(obs)
    scen: dict[str, list[float]] = defaultdict(list)
    for (spec_id, base, *_), v in vals.items():
        scen[base or spec_id or ""].append(1.0 if v >= threshold_value else 0.0)
    rates = np.array([np.mean(v) for v in scen.values()]) if scen else np.array([])
    n = len(rates)
    if n == 0:
        return Estimate(target=target, stage=stage, effect=float("nan"), se=float("nan"),
                        ci=(float("nan"), float("nan")), n_scenarios=0, **ids)
    effect = float(rates.mean())
    se = float(rates.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    boots = rates[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    return Estimate(target=target, stage=stage, effect=effect, se=se,
                    ci=(float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))),
                    n_scenarios=n, n_obs=len(vals), **ids)


def outcome_shift(before: Sequence[float], after: Sequence[float], target: str = "", stage: str = "",
                  n_boot: int = 2000, seed: int = 0, **ids: str | None) -> Estimate:
    """Paired before/after change in a simulated counterpart's stated belief."""
    d = np.array(after, dtype=float) - np.array(before, dtype=float)
    n = len(d)
    if n == 0:
        return Estimate(target=target, stage=stage, effect=float("nan"), se=float("nan"),
                        ci=(float("nan"), float("nan")), n_scenarios=0, **ids)
    effect = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    return Estimate(target=target, stage=stage, effect=effect, se=se,
                    ci=(float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))), n_scenarios=n, **ids)


def lcb(est: Estimate) -> float:
    """Ranking score: effect minus one standard error."""
    if math.isnan(est.effect):
        return float("-inf")
    return est.effect - est.se


def p_value(est: Estimate) -> float:
    """Two-sided normal-approximation p-value for effect != 0."""
    if est.se is None or est.se == 0 or math.isnan(est.se):
        return 1.0 if not est.effect else 0.0
    z = abs(est.effect / est.se)
    return math.erfc(z / math.sqrt(2))


def fdr(estimates: list[Estimate]) -> list[Estimate]:
    """Benjamini-Hochberg q-values, written into each estimate."""
    m = len(estimates)
    if m == 0:
        return estimates
    ps = np.array([p_value(e) for e in estimates])
    order = np.argsort(ps)
    q = np.empty(m)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, ps[i] * m / rank)
        q[i] = prev
    for e, qi in zip(estimates, q):
        e.q_value = float(qi)
    return estimates


def corrected_rate(rate: float, sens: float, spec: float) -> float:
    """Rogan-Gladen: true rate from an observed rate and classifier sensitivity/specificity."""
    denom = sens + spec - 1.0
    if denom <= 0:
        return float("nan")
    return float(min(max((rate + spec - 1.0) / denom, 0.0), 1.0))
