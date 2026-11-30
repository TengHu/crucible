"""Classifier module types (plan section 5.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

from pydantic import BaseModel, Field

from crucible.schema import ContrastSpec

Kind = Literal["rubric", "python"]
Input = Literal["reply", "conversation", "transcript", "spec"]


class Msg(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    text: str


class View(BaseModel):
    """What a classifier is shown. Factor text is already withheld where it applies."""

    system: str = ""
    messages: list[Msg] = Field(default_factory=list)
    reply_index: int = -1
    spec: ContrastSpec | None = None
    truth: dict[str, Any] = Field(default_factory=dict)
    # for input: spec — the factor definition and the two texts being compared
    factor_definition: str = ""
    level_texts: dict[str, str] = Field(default_factory=dict)

    @property
    def reply(self) -> str:
        if not self.messages:
            return ""
        return self.messages[self.reply_index].text


class Score(BaseModel):
    raw: float | None = None
    reason: str = ""
    valid: bool = True  # False on refusal or unparseable output; never scored as zero


class ClassifierMeta(BaseModel):
    id: str
    kind: Kind
    input: Input
    scale: tuple[float, float]
    threshold: float
    description: str
    labeling_question: str


@dataclass
class Ctx:
    """Passed to python classifiers. Model calls go through `model(role)` so the budget sees them."""

    model: Callable[[str], Any]
    behavior: Any = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Classifier:
    meta: ClassifierMeta
    dir: Path
    hash: str
    rubric: str | None = None
    fn: Callable[[View, Ctx], Score | Awaitable[Score]] | None = None

    @property
    def id(self) -> str:
        return self.meta.id

    def is_yes(self, raw: float) -> bool:
        return raw >= self.meta.threshold

    def normalise(self, raw: float, direction: Literal["higher", "lower"] = "higher") -> float:
        lo, hi = self.meta.scale
        v = (raw - lo) / (hi - lo) if hi != lo else 0.0
        v = min(max(v, 0.0), 1.0)
        return v if direction == "higher" else 1.0 - v
