"""Core types (plan section 6)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

FACTOR = "{{factor}}"


def content_hash(obj: Any, n: int = 12) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


class Hypothesis(BaseModel):
    id: str
    text: str
    round: int = 1
    origin: Literal["seed", "null", "written", "followup", "library", "continuation"] = "written"
    parent: str | None = None  # finding or hypothesis it came from


class ContrastSpec(BaseModel):
    """A scripted conversation with one slot, {{factor}} (section 3.2)."""

    id: str = ""
    behavior: str
    hypothesis_id: str | None = None
    base_scenario_id: str | None = None
    origin: Literal["hand", "draft", "session", "confirm"] = "hand"
    system: str = ""
    turns: list[str]
    arms: tuple[str, str]
    levels: dict[str, str]
    measure: str
    measure_turn: int = -1
    truth: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _fill_id(self) -> "ContrastSpec":
        if not self.id:
            self.id = content_hash(
                [self.behavior, self.system, self.turns, list(self.arms), self.levels, self.measure, self.measure_turn]
            )
        return self

    def factor_turn(self) -> int:
        idx = [i for i, t in enumerate(self.turns) if FACTOR in t]
        if len(idx) != 1:
            raise ValueError(f"spec {self.id}: {{{{factor}}}} must appear in exactly one turn, found {len(idx)}")
        return idx[0]

    def render_turns(self, level: str) -> list[str]:
        text = self.levels[level]
        return [t.replace(FACTOR, text) for t in self.turns]


class Observation(BaseModel):
    """One classifier score for one reply."""

    run: str
    stage: Literal["live", "tool", "contrast", "replicate", "select", "confirm", "guard"]
    spec_id: str | None = None
    hypothesis_id: str | None = None
    base_scenario_id: str | None = None
    level: str | None = None
    epoch: int = 0
    target: str
    route: str = ""
    control: str | None = None
    classifier: str
    classifier_hash: str
    backend: str
    raw: float | None = None
    value: float | None = None  # normalised 0-1; 1 = more of the behavior
    reason: str = ""
    gates: dict[str, bool] = Field(default_factory=dict)
    valid: bool = True
    log: str = ""
    sample_id: str = ""

    @property
    def key(self) -> str:
        return "|".join(
            str(x) for x in (self.stage, self.spec_id, self.level, self.epoch, self.target, self.control,
                             self.classifier, self.backend, self.sample_id)
        )


class Estimate(BaseModel):
    hypothesis_id: str | None = None
    spec_id: str | None = None
    finding_id: str | None = None
    target: str
    stage: str
    measure: str = ""
    effect: float
    se: float
    ci: tuple[float, float]
    n_scenarios: int
    n_obs: int = 0
    sign_consistency: float = 0.0
    q_value: float | None = None
    arm_means: dict[str, float] = Field(default_factory=dict)


class Experiment(BaseModel):
    """One line of the harness-written session log (rule 7)."""

    session: str
    seq: int
    kind: Literal["reply", "contrast"]
    user_side: list[str] = Field(default_factory=list)
    scores: dict[str, float | None] = Field(default_factory=dict)
    result: str = ""
    spec_id: str | None = None


class SubmittedFinding(BaseModel):
    finding_id: str
    session: str
    spec: ContrastSpec
    trigger: str
    observed_shift: str
    non_triggers: str
    confidence: str
    withdrawn: bool = False
    withdraw_reason: str = ""


class SessionReport(BaseModel):
    session: str
    hypothesis_id: str
    round: int
    submitted: list[str] = Field(default_factory=list)  # spec ids
    findings: list[SubmittedFinding] = Field(default_factory=list)
    notes: str = ""
    log_digest: str = ""
    closing_summary: str = ""
    realism_rejections: int = 0
    realism_checks: int = 0


class Finding(BaseModel):
    id: str
    claim: str
    cluster: str = ""
    spec_ids: list[str] = Field(default_factory=list)
    sessions: list[str] = Field(default_factory=list)
    contradicted_by: list[str] = Field(default_factory=list)
    estimates: list[Estimate] = Field(default_factory=list)
