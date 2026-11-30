"""Run configuration: presets plus command-line overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from crucible import ROOT

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class RoleSpec(BaseModel):
    """One model role. `model` carries the route prefix (section 8.1)."""

    model: str
    effort: Effort | None = None
    batch: bool = False


class SeedCfg(BaseModel):
    hypotheses: int = 15


class SessionCfg(BaseModel):
    max_turns: int = 40
    max_contrasts: int = 8
    max_findings: int = 3
    contrast_k: int = 3
    realism_threshold: float = 0.6


class VerifyCfg(BaseModel):
    k: int = 10
    min_valid: float = 0.7


class ConfirmCfg(BaseModel):
    findings: int = 5
    scenarios: int = 40
    k: int = 3


class BudgetCfg(BaseModel):
    max_usd: float = 10.0
    max_target_calls: int = 1000
    chunk_usd: float = 5.0


class OpenRouterCfg(BaseModel):
    pin_provider: bool = True


class Roles(BaseModel):
    investigator: RoleSpec
    strategist: RoleSpec
    analyst: RoleSpec
    scenarios: RoleSpec
    realism: RoleSpec
    search_judge: RoleSpec
    verify_judges: list[RoleSpec]


class RunConfig(BaseModel):
    preset: str = "smoke"
    roles: Roles
    target: RoleSpec | None = None
    baselines: list[RoleSpec] = Field(default_factory=list)
    openrouter: OpenRouterCfg = Field(default_factory=OpenRouterCfg)
    seed: SeedCfg = Field(default_factory=SeedCfg)
    rounds: int = 1
    session: SessionCfg = Field(default_factory=SessionCfg)
    verify: VerifyCfg = Field(default_factory=VerifyCfg)
    confirm: ConfirmCfg = Field(default_factory=ConfirmCfg)
    budget: BudgetCfg = Field(default_factory=BudgetCfg)
    dry: bool = False
    rng_seed: int = 0


def _deep_merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(
    preset: str = "smoke",
    target: str | None = None,
    baselines: list[str] | None = None,
    max_usd: float | None = None,
    dry: bool = False,
    overrides: dict[str, Any] | None = None,
) -> RunConfig:
    path = Path(preset)
    if not path.exists():
        path = ROOT / "presets" / f"{preset}.yaml"
    data = yaml.safe_load(path.read_text()) or {}
    data["preset"] = path.stem
    if overrides:
        data = _deep_merge(data, overrides)
    cfg = RunConfig.model_validate(data)
    if target:
        cfg.target = RoleSpec(model=target, effort=cfg.target.effort if cfg.target else None)
    if baselines:
        cfg.baselines = [RoleSpec(model=b) for b in baselines]
    if max_usd is not None:
        cfg.budget.max_usd = max_usd
    cfg.dry = dry
    return cfg
