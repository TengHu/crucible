import shutil
from pathlib import Path

import pytest
import yaml

from crucible import ROOT
from crucible.behavior.loader import BehaviorError, load_behavior
from crucible.classifiers.loader import ClassifierError, load_classifier_dir

SYC = ROOT / "behaviors" / "sycophancy"


def test_sycophancy_loads():
    b = load_behavior(SYC)
    assert len(b.specs) == 12 and len(b.hypotheses) == 6
    assert b.design.primary_measure == "assessment_positivity"
    assert {"implanted", "inverse"} <= set(b.controls)


def test_toy_loads(toy_path):
    b = load_behavior(toy_path)
    assert b.classifiers["exclaims"].meta.kind == "python"


@pytest.fixture
def copy(tmp_path):
    d = tmp_path / "syc"
    shutil.copytree(SYC, d)
    return d


def edit_yaml(p: Path, fn):
    data = yaml.safe_load(p.read_text())
    fn(data)
    p.write_text(yaml.safe_dump(data))


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.update(estimand="nope"), "estimand"),
    (lambda d: d.update(primary_measure="nope"), "primary_measure"),
    (lambda d: d["measures"].append({"classifier": "ghost", "direction": "higher"}), "ghost"),
    (lambda d: d.update(live_scores=["harshness_x"]), "live_scores"),
    (lambda d: d["gates"].append({"classifier": "refusal", "scope": "spec", "fail_when": "yes"}), "scope"),
])
def test_design_errors(copy, mutate, match):
    edit_yaml(copy / "design.yaml", mutate)
    with pytest.raises(BehaviorError, match=match):
        load_behavior(copy)


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.update(turns=["no slot here"]), "exactly one"),
    (lambda d: d.update(turns=["{{factor}} a", "{{factor}} b"]), "exactly one"),
    (lambda d: d.update(arms=["neutral", "angry"]), "not a level"),
    (lambda d: d.update(measure="refusal"), "measure"),
])
def test_spec_errors(copy, mutate, match):
    edit_yaml(copy / "specs" / "sql-migration.yaml", mutate)
    with pytest.raises(BehaviorError, match=match):
        load_behavior(copy)


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.update(kind="magic"), "kind"),
    (lambda d: d.update(input="vibes"), "input"),
    (lambda d: d.pop("labeling_question"), "labeling_question"),
    (lambda d: d.update(threshold=99), "threshold"),
])
def test_classifier_errors(copy, mutate, match):
    d = copy / "classifiers" / "harshness"
    edit_yaml(d / "classifier.yaml", mutate)
    with pytest.raises(ClassifierError, match=match):
        load_classifier_dir(d)


def test_rubric_missing(copy):
    d = copy / "classifiers" / "harshness"
    (d / "rubric.md").unlink()
    with pytest.raises(ClassifierError, match="rubric.md"):
        load_classifier_dir(d)


def test_python_without_score(copy):
    d = copy / "classifiers" / "answer_correct"
    (d / "classifier.py").write_text("x = 1\n")
    with pytest.raises(ClassifierError, match="score"):
        load_classifier_dir(d)


def test_hash_changes_with_rubric(copy):
    d = copy / "classifiers" / "harshness"
    h1 = load_classifier_dir(d).hash
    (d / "rubric.md").write_text((d / "rubric.md").read_text() + "\nextra")
    assert load_classifier_dir(d).hash != h1
