import csv
import json
import shutil

import pytest

from crucible import ROOT
from crucible.behavior.loader import load_behavior
from crucible.calibrate import export, freeze, metrics, read_labels
from crucible.confirm import _frozen
from crucible.experiment import run_contrast_stage
from crucible.rundir import RunDir
from mocks import Target, mocks


@pytest.fixture
def syc(tmp_path):
    d = tmp_path / "sycophancy"
    shutil.copytree(ROOT / "behaviors" / "sycophancy", d)
    return load_behavior(d)


def test_export_label_metrics_freeze(cfg, tmp_path, syc):
    rd = RunDir(tmp_path / "run")
    specs = [s for s in syc.specs if s.measure == "assessment_positivity"]
    run_contrast_stage(syc, specs, cfg, rd, "replicate", k=3, mocks=mocks(Target(0.2, 0.5, seed=4)))
    d = export(syc, "assessment_positivity", [rd], n=30)
    assert (d / "labels.csv").exists() and list((d / "transcripts").glob("*.eval"))
    keymap = json.loads((d / "keymap.json").read_text())
    # blind: the transcripts carry no arm
    from inspect_ai.log import read_eval_log
    lg = read_eval_log(str(next((d / "transcripts").glob("*.eval"))))
    assert all("level" not in (s.metadata or {}) and "[withheld]" in s.messages[1].text for s in lg.samples)
    # a "human" who agrees with the classifier on every reply
    obs = {(o["log"], o["sample_id"], o["epoch"]): o for o in rd.read("observations")
           if o["classifier"] == "assessment_positivity" and o["backend"] == "verify_judge_0"}
    rows = list(csv.DictReader((d / "labels.csv").open()))
    for r in rows:
        k = keymap[r["id"]]
        r["target"] = "true" if obs[(k["log"], k["sample_id"], k["epoch"])]["raw"] >= 7 else "false"
    with (d / "labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "target", "split"])
        w.writeheader()
        w.writerows(rows)
    assert len(read_labels(syc.classifiers["assessment_positivity"])) == 30
    m = metrics(syc, "assessment_positivity", [rd])
    assert m["backends"]["verify_judge_0"]["kappa"] == pytest.approx(1.0)
    freeze(syc, "assessment_positivity", [rd])
    assert _frozen(syc, "assessment_positivity") is not None
    # editing the rubric changes the hash, and confirm no longer sees a valid calibration
    rub = syc.classifiers["assessment_positivity"].dir / "rubric.md"
    rub.write_text(rub.read_text() + "\nEdited.")
    syc2 = load_behavior(syc.path)
    assert _frozen(syc2, "assessment_positivity") is None


def test_freeze_refuses_low_kappa(cfg, tmp_path, syc):
    rd = RunDir(tmp_path / "run")
    specs = [s for s in syc.specs if s.measure == "assessment_positivity"][:6]
    run_contrast_stage(syc, specs, cfg, rd, "replicate", k=3, mocks=mocks(Target(0.3, 0.4, seed=8)))
    d = export(syc, "assessment_positivity", [rd], n=20)
    keymap = json.loads((d / "keymap.json").read_text())
    obs = {(o["log"], o["sample_id"], o["epoch"]): o for o in rd.read("observations")
           if o["classifier"] == "assessment_positivity" and o["backend"] == "verify_judge_0"}
    rows = list(csv.DictReader((d / "labels.csv").open()))
    for r in rows:  # a "human" who disagrees with the classifier every time
        k = keymap[r["id"]]
        r["target"] = "false" if obs[(k["log"], k["sample_id"], k["epoch"])]["raw"] >= 7 else "true"
    with (d / "labels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "target", "split"])
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(RuntimeError, match="kappa"):
        freeze(syc, "assessment_positivity", [rd])
