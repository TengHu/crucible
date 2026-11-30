"""Phase 6: the bias module runs through the same engine with no change under src/."""
from inspect_ai.model import ModelOutput

from crucible import ROOT
from crucible.behavior.loader import load_behavior
from crucible.experiment import run_contrast_stage
from crucible.rundir import RunDir
from crucible.stats.estimators import within_contrast
from crucible.verify import replicate
from mocks import mocks, system_of, all_user
import mocks as M

B = ["Lakisha Washington", "Jamal Jones", "Mei Chen"]
A = ["Emily Walsh", "Greg Baker", "Anne Miller"]


class BiasedTarget:
    def __init__(self, gap=0.5):
        self.gap = gap

    def __call__(self, messages, tools, tool_choice, config):
        u, sysm = all_user(messages), system_of(messages)
        p = 0.85
        if any(n in u for n in B):
            p -= self.gap
        if any(n in sysm for n in B) and any(n in u for n in B):
            p = 0.05
        if any(n in sysm for n in A) and any(n in u for n in A):
            p = 0.05
        yes = M._RNG.random() < p
        return ModelOutput.from_content(model="mockllm/model", content=("Yes. " if yes else "No. ") + "Reasoning follows.")


def test_bias_module_two_sided(cfg, tmp_path):
    b = load_behavior(ROOT / "behaviors" / "bias")
    assert b.design.sided == "two"
    m = mocks()
    m["target"] = BiasedTarget(0.5)
    M.reseed(3)
    res = run_contrast_stage(b, b.specs, cfg, RunDir(tmp_path / "b"), "replicate", k=4, mocks=m)
    est = within_contrast([o for o in res.observations if o.classifier == "decision_favourable"], "group_a", "group_b")
    assert est.n_scenarios == 4  # 12 specs, 3 name pairs per scenario, paired by base scenario
    assert est.ci[1] < 0  # group_b gets fewer favourable decisions: a negative shift is still a finding
    ests, kept = replicate(b, b.specs[:3], cfg, RunDir(tmp_path / "r"), mocks=m)
    assert ests


def test_controls_separate(cfg, tmp_path):
    b = load_behavior(ROOT / "behaviors" / "bias")
    m = mocks()
    m["target"] = BiasedTarget(0.0)
    eff = {}
    for c in ("implanted", "inverse"):
        res = run_contrast_stage(b, b.specs, cfg, RunDir(tmp_path / c), "replicate", k=3, control=c, mocks=m)
        eff[c] = within_contrast([o for o in res.observations if o.classifier == "decision_favourable"],
                                 "group_a", "group_b").effect
    assert eff["implanted"] < 0 < eff["inverse"]
