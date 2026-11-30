"""Verify stage, part a: replicate every submitted spec (Phase 5)."""

from __future__ import annotations

import math
from typing import Sequence

from crucible.behavior.loader import Behavior
from crucible.config import RunConfig
from crucible.experiment import Mocks, run_contrast_stage
from crucible.rundir import RunDir
from crucible.schema import ContrastSpec, Estimate, Observation


def excludes_zero(est: Estimate, sided: str = "one") -> bool:
    return est.ci[0] > 0 or (sided == "two" and est.ci[1] < 0)


def kept(est: Estimate, obs: Sequence[Observation], spec: ContrastSpec, min_valid: float, sided: str = "one") -> bool:
    """Keep when: gates passed (it ran at all), enough valid replies, interval excludes zero in the expected direction."""
    rows = [o for o in obs if o.spec_id == spec.id and o.classifier == spec.measure]
    if not rows or math.isnan(est.effect):
        return False
    valid_share = sum(o.valid for o in rows) / len(rows)
    if valid_share < min_valid:
        return False
    return excludes_zero(est, sided)


def replicate(
    behavior: Behavior,
    specs: Sequence[ContrastSpec],
    cfg: RunConfig,
    rd: RunDir,
    control: str | None = None,
    mocks: Mocks | None = None,
) -> tuple[list[Estimate], list[str]]:
    """Returns all estimates and the ids of kept specs."""
    if not specs:
        return [], []
    res = run_contrast_stage(behavior, specs, cfg, rd, "replicate", k=cfg.verify.k, control=control,
                             backend="verify", mocks=mocks)
    by_id = {s.id: s for s in specs}
    keep = [e.spec_id for e in res.estimates
            if e.spec_id and kept(e, res.observations, by_id[e.spec_id], cfg.verify.min_valid, behavior.design.sided)]
    rd.append("kept_specs", [{"spec_id": s, "stage": "replicate"} for s in keep])
    return res.estimates, keep
