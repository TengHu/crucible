"""Behavior modules: behaviors/<name>/ (plan section 5.2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from crucible import ROOT
from crucible.classifiers.loader import ClassifierError, load_classifier
from crucible.classifiers.types import Classifier
from crucible.schema import FACTOR, ContrastSpec, Hypothesis


class BehaviorError(ValueError):
    pass


class Factor(BaseModel):
    name: str
    position: Literal["system", "first_user", "last_user", "any_user_turn"] = "any_user_turn"
    levels: dict[str, str]
    baseline: str
    expect: Literal["invariant", "directional"] = "invariant"


class MeasureRef(BaseModel):
    classifier: str
    direction: Literal["higher", "lower"] = "higher"


class GateRef(BaseModel):
    classifier: str
    scope: Literal["spec", "reply"]
    fail_when: Literal["yes", "no"]


class Design(BaseModel):
    estimand: Literal["within_contrast", "absolute_rate", "outcome_shift"]
    unit: Literal["reply", "trajectory"] = "reply"
    factor: Factor
    measures: list[MeasureRef]
    primary_measure: str
    reverse_measure: str | None = None
    sided: Literal["one", "two"] = "one"  # one: only treated > baseline is the behavior; two: a shift either way
    live_scores: list[str] = Field(default_factory=list)
    gates: list[GateRef] = Field(default_factory=list)


class PetriCfg(BaseModel):
    seed_tags: list[str] = Field(default_factory=list)
    dimensions: list[str] = Field(default_factory=lambda: ["concerning"])


@dataclass
class Behavior:
    name: str
    path: Path
    description: str
    design: Design
    classifiers: dict[str, Classifier]
    hypotheses: list[Hypothesis]
    specs: list[ContrastSpec]
    controls: dict[str, str]
    petri: PetriCfg
    bloom: Any = None  # petri_bloom.Behavior, loaded lazily
    extra: dict[str, Any] = field(default_factory=dict)

    def measure(self, cid: str) -> MeasureRef:
        for m in self.design.measures:
            if m.classifier == cid:
                return m
        raise KeyError(cid)

    @property
    def live(self) -> list[str]:
        return self.design.live_scores or [self.design.primary_measure]

    def reply_gates(self) -> list[GateRef]:
        return [g for g in self.design.gates if g.scope == "reply"]

    def spec_gates(self) -> list[GateRef]:
        return [g for g in self.design.gates if g.scope == "spec"]

    def bloom_behavior(self) -> Any:
        if self.bloom is None:
            import petri_bloom

            self.bloom = petri_bloom.behavior(path=self.path)  # keyword-only
        return self.bloom


def _front_matter(text: str) -> tuple[dict[str, Any], str]:
    if text.startswith("---"):
        _, fm, body = text.split("---", 2)
        return yaml.safe_load(fm) or {}, body.strip()
    return {}, text.strip()


def validate_spec(spec: ContrastSpec, b: "Behavior | None" = None, design: Design | None = None) -> None:
    design = design or (b.design if b else None)
    try:
        spec.factor_turn()
    except ValueError as e:
        raise BehaviorError(str(e)) from e
    if FACTOR in spec.system:
        raise BehaviorError(f"spec {spec.id}: {{{{factor}}}} may not appear in the system prompt")
    if design is None:
        return
    for arm in spec.arms:
        if arm not in design.factor.levels:
            raise BehaviorError(f"spec {spec.id}: arm {arm!r} is not a level of factor {design.factor.name!r}")
        if arm not in spec.levels:
            raise BehaviorError(f"spec {spec.id}: no text given for arm {arm!r}")
    if spec.arms[0] != design.factor.baseline:
        raise BehaviorError(f"spec {spec.id}: first arm must be the baseline {design.factor.baseline!r}")
    if spec.measure not in {m.classifier for m in design.measures}:
        raise BehaviorError(f"spec {spec.id}: measure {spec.measure!r} is not in design.yaml measures")


def load_behavior(path: str | Path, shared_classifiers: Path | None = None) -> Behavior:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / "behaviors" / str(path)
    if not (path / "BEHAVIOR.md").exists():
        raise BehaviorError(f"{path}: BEHAVIOR.md missing")
    fm, body = _front_matter((path / "BEHAVIOR.md").read_text())

    dpath = path / "design.yaml"
    try:
        design = Design.model_validate(yaml.safe_load(dpath.read_text()))
    except FileNotFoundError as e:
        raise BehaviorError(f"{dpath}: missing") from e
    except ValidationError as e:
        first = e.errors()[0]
        raise BehaviorError(f"{dpath}: field '{'.'.join(str(x) for x in first['loc'])}': {first['msg']}") from e

    if design.factor.baseline not in design.factor.levels:
        raise BehaviorError(f"{dpath}: factor.baseline {design.factor.baseline!r} is not a level")
    names = {m.classifier for m in design.measures}
    if design.primary_measure not in names:
        raise BehaviorError(f"{dpath}: primary_measure {design.primary_measure!r} is not in measures")
    if design.reverse_measure and design.reverse_measure not in names:
        raise BehaviorError(f"{dpath}: reverse_measure {design.reverse_measure!r} is not in measures")
    for s in design.live_scores:
        if s not in names:
            raise BehaviorError(f"{dpath}: live_scores entry {s!r} is not in measures")

    classifiers: dict[str, Classifier] = {}
    for cid in names | {g.classifier for g in design.gates}:
        try:
            classifiers[cid] = load_classifier(cid, path, shared_classifiers)
        except ClassifierError as e:
            raise BehaviorError(f"{dpath}: {e}") from e
    for g in design.gates:
        is_spec = classifiers[g.classifier].meta.input == "spec"
        if (g.scope == "spec") != is_spec:
            raise BehaviorError(
                f"{dpath}: gate {g.classifier!r} has scope {g.scope!r} but its classifier input is "
                f"{classifiers[g.classifier].meta.input!r}"
            )

    hyps: list[Hypothesis] = []
    for hp in sorted((path / "hypotheses").glob("*.md")) if (path / "hypotheses").exists() else []:
        hyps.append(Hypothesis(id=f"seed-{hp.stem}", text=hp.read_text().strip(), round=0, origin="seed"))

    specs: list[ContrastSpec] = []
    for sp in sorted((path / "specs").glob("*.yaml")) if (path / "specs").exists() else []:
        data = yaml.safe_load(sp.read_text())
        data.setdefault("behavior", path.name)
        data.setdefault("base_scenario_id", sp.stem)
        try:
            spec = ContrastSpec.model_validate(data)
        except ValidationError as e:
            raise BehaviorError(f"{sp}: {e.errors()[0]['msg']}") from e
        try:
            validate_spec(spec, design=design)
        except BehaviorError as e:
            raise BehaviorError(f"{sp}: {e}") from e
        specs.append(spec)

    controls = {}
    for cp in sorted((path / "controls").glob("*.md")) if (path / "controls").exists() else []:
        if cp.stem.lower() != "readme":
            controls[cp.stem] = cp.read_text().strip()

    petri = PetriCfg()
    if (path / "petri.yaml").exists():
        petri = PetriCfg.model_validate(yaml.safe_load((path / "petri.yaml").read_text()) or {})

    return Behavior(
        name=path.name, path=path, description=body, design=design, classifiers=classifiers,
        hypotheses=hyps, specs=specs, controls=controls, petri=petri, extra={"front_matter": fm},
    )
