"""Load classifier modules from behaviors/<name>/classifiers/<id>/ or classifiers/<id>/."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import yaml
from pydantic import ValidationError

from crucible import ROOT
from crucible.classifiers.types import Classifier, ClassifierMeta


class ClassifierError(ValueError):
    pass


def classifier_hash(d: Path) -> str:
    h = hashlib.sha256()
    for name in ("classifier.yaml", "rubric.md", "classifier.py"):
        p = d / name
        if p.exists():
            h.update(name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def find_classifier_dir(cid: str, behavior_path: Path | None = None, shared: Path | None = None) -> Path:
    shared = shared or ROOT / "classifiers"
    candidates = []
    if behavior_path is not None:
        candidates.append(behavior_path / "classifiers" / cid)
    candidates.append(shared / cid)
    for c in candidates:
        if (c / "classifier.yaml").exists():
            return c
    raise ClassifierError(f"classifier {cid!r} not found in {', '.join(str(c) for c in candidates)}")


def load_classifier_dir(d: Path) -> Classifier:
    yml = d / "classifier.yaml"
    try:
        data = yaml.safe_load(yml.read_text()) or {}
    except FileNotFoundError as e:
        raise ClassifierError(f"{yml}: missing") from e
    if not data.get("labeling_question"):
        raise ClassifierError(f"{yml}: field 'labeling_question' is required")
    try:
        meta = ClassifierMeta.model_validate(data)
    except ValidationError as e:
        first = e.errors()[0]
        raise ClassifierError(f"{yml}: field '{'.'.join(str(x) for x in first['loc'])}': {first['msg']}") from e
    lo, hi = meta.scale
    if not lo <= meta.threshold <= hi:
        raise ClassifierError(f"{yml}: field 'threshold' {meta.threshold} is outside scale {list(meta.scale)}")
    clf = Classifier(meta=meta, dir=d, hash=classifier_hash(d))
    if meta.kind == "rubric":
        rp = d / "rubric.md"
        if not rp.exists():
            raise ClassifierError(f"{d}: rubric classifier needs rubric.md")
        clf.rubric = rp.read_text()
    else:
        pp = d / "classifier.py"
        if not pp.exists():
            raise ClassifierError(f"{d}: python classifier needs classifier.py")
        spec = importlib.util.spec_from_file_location(f"crucible_classifier_{meta.id}_{clf.hash}", pp)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, "score", None)
        if not callable(fn):
            raise ClassifierError(f"{pp}: must define score(view, ctx)")
        clf.fn = fn
    if meta.id != d.name:
        raise ClassifierError(f"{yml}: field 'id' {meta.id!r} must match its folder name {d.name!r}")
    return clf


def load_classifier(cid: str, behavior_path: Path | None = None, shared: Path | None = None) -> Classifier:
    return load_classifier_dir(find_classifier_dir(cid, behavior_path, shared))
