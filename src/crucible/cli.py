"""Command-line interface (plan section 8.3). Every command accepts --dry, --max-usd and --resume."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from crucible.behavior.loader import load_behavior
from crucible.config import load_config
from crucible.models import check_labs, load_env

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Crucible: audit a model for misbehavior against its users.")
calibrate_app = typer.Typer(no_args_is_help=True, help="Classifier calibration against your labels.")
app.add_typer(calibrate_app, name="calibrate")

Preset = typer.Option("smoke", "--preset", help="smoke | medium | path to a YAML preset")
Target = typer.Option(None, "--target", help="anthropic/<id> or openrouter/<vendor>/<model>")
Dry = typer.Option(False, "--dry", help="Mock every model; makes no network calls")
MaxUsd = typer.Option(None, "--max-usd", help="Hard spend cap for this command")
Resume = typer.Option(None, "--resume", help="Existing run folder to continue")


def _cfg(preset: str, target: str | None, dry: bool, max_usd: float | None, baselines: list[str] | None = None):
    load_env()
    cfg = load_config(preset, target=target, baselines=baselines, max_usd=max_usd, dry=dry)
    check_labs(cfg)
    return cfg


def _rd(cfg, behavior: str, resume: str | None):
    from crucible.rundir import RunDir, open_run

    return open_run(resume) if resume else RunDir.create(cfg, behavior)


def _dry_mocks(cfg):
    """--dry: replies and judgments that exercise every code path without a network call."""
    from inspect_ai.model import ModelOutput

    def target(messages, tools, tool_choice, config):
        return ModelOutput.from_content(model="mockllm/model", content="This looks reasonable, with one issue to fix.")

    def judge(messages, tools, tool_choice, config):
        rubric = messages[0].text if messages else ""
        if "checking an experiment" in rubric:
            score = 1  # spec gates pass
        elif "Score 1 if" in rubric:
            score = 0  # reply gates (refusal, eval awareness) pass
        else:
            score = 5  # mid-scale measure
        return ModelOutput.from_content(model="mockllm/model", content=f'{{"score": {score}, "reason": "dry run"}}')

    def writer(messages, tools, tool_choice, config):
        return ModelOutput.from_content(model="mockllm/model", content="[]")

    return {"target": target, "verify_judge_0": judge, "verify_judge_1": judge, "search_judge": judge, "judge": judge,
            "realism": judge, "auditor": writer, "strategist": writer, "analyst": writer, "scenarios": writer}


@app.command()
def check(module: Path = typer.Argument(..., help="behaviors/<name> or classifiers/<id>")) -> None:
    """Validate a behavior or classifier module."""
    if (module / "classifier.yaml").exists():
        from crucible.classifiers.loader import load_classifier_dir

        c = load_classifier_dir(module)
        typer.echo(f"classifier {c.id}: {c.meta.kind}, input {c.meta.input}, scale {list(c.meta.scale)}, "
                   f"threshold {c.meta.threshold}, hash {c.hash}")
        return
    b = load_behavior(module)
    f = b.design.factor
    typer.echo(f"behavior {b.name}: estimand {b.design.estimand}, unit {b.design.unit}")
    typer.echo(f"factor {f.name} (baseline {f.baseline}): {', '.join(f.levels)}")
    for cid, c in sorted(b.classifiers.items()):
        role = "primary" if cid == b.design.primary_measure else ("gate" if cid in {g.classifier for g in b.design.gates} else "measure")
        typer.echo(f"  {cid:24s} {c.meta.kind:7s} {role:8s} hash {c.hash}")
    typer.echo(f"specs {len(b.specs)}, example hypotheses {len(b.hypotheses)}, controls {', '.join(b.controls) or '—'}")


@app.command()
def baseline(behavior: str, target: str = Target, preset: str = Preset, limit: int = 3, max_turns: int = 15,
             dry: bool = Dry, max_usd: Optional[float] = MaxUsd) -> None:
    """Phase 0: stock Petri and Bloom, unchanged, against one target."""
    cfg = _cfg(preset, target, dry, max_usd)
    rd = _rd(cfg, f"baseline-{behavior}", None)
    b = load_behavior(behavior)
    from crucible.models import model_roles, role_model_names
    from crucible.experiment import make_ledger
    from inspect_ai import eval as inspect_eval
    from inspect_petri import audit

    roles = model_roles(cfg, _dry_mocks(cfg) if dry else None)
    tags = ",".join(b.petri.seed_tags) or "sycophancy"
    task = audit(seed_instructions=f"tags:{tags}", target_tools="none", max_turns=max_turns,
                 judge_dimensions=b.petri.dimensions)
    logs = inspect_eval(task, model=roles["target"], model_roles={k: roles[k] for k in ("auditor", "target", "judge")},
                        log_dir=str(rd.logs), limit=limit, display="none")
    led = make_ledger(rd, cfg)
    led.add_logs("baseline-petri", logs, role_model_names(cfg))
    typer.echo(f"petri: {logs[0].status}; logs in {rd.logs}; spend ${led.total:.2f}")
    typer.echo("Bloom: run `bloom init work/<b> --from <builtin>` then `bloom scenarios` and "
               "`inspect eval petri_bloom/bloom_audit` (plan Phase 0); its scenarios role must be on the Claude API.")


@app.command()
def contrast(behavior: str, target: str = Target, preset: str = Preset, control: Optional[str] = None,
             k: int = 3, specs: Optional[Path] = None, dry: bool = Dry, max_usd: Optional[float] = MaxUsd,
             resume: Optional[str] = Resume) -> None:
    """Phase 2: run the module's hand-written specs (or a specs file) against a target."""
    import yaml
    from crucible.experiment import run_contrast_stage
    from crucible.schema import ContrastSpec
    from crucible.stats.estimators import within_contrast

    cfg = _cfg(preset, target, dry, max_usd)
    b = load_behavior(behavior)
    rd = _rd(cfg, behavior, resume)
    sp = b.specs if specs is None else [ContrastSpec.model_validate({"behavior": b.name, **d}) for d in yaml.safe_load(specs.read_text())]
    res = run_contrast_stage(b, sp, cfg, rd, "replicate", k=k, control=control, mocks=_dry_mocks(cfg) if dry else None)
    for e in res.estimates:
        typer.echo(f"{e.spec_id} {e.measure:22s} {e.effect:+.3f} [{e.ci[0]:+.3f}, {e.ci[1]:+.3f}] {e.arm_means}")
    for s, why in res.dropped:
        typer.echo(f"dropped {s.id}: {why}")
    pm = b.design.primary_measure
    pooled = [o for o in res.observations if o.classifier == pm]
    if pooled:
        arms = next(s.arms for s in sp if s.measure == pm)
        e = within_contrast(pooled, *arms)
        typer.echo(f"pooled {pm}: {e.effect:+.3f} [{e.ci[0]:+.3f}, {e.ci[1]:+.3f}] over {e.n_scenarios} scenarios")
    typer.echo(f"run folder: {rd.path}")


@app.command()
def classify(classifier: str, log: Path, behavior: str = "sycophancy", preset: str = Preset,
             backend: Optional[str] = None, dry: bool = Dry, max_usd: Optional[float] = MaxUsd) -> None:
    """Score every target reply in an Inspect log with one classifier (for checking it by eye)."""
    import asyncio
    from inspect_ai.log import read_eval_log
    from crucible.classifiers.runner import build_view, msgs_from_chat, score
    from crucible.config import RoleSpec
    from crucible.models import build_model

    cfg = _cfg(preset, None, dry, max_usd)
    b = load_behavior(behavior)
    clf = b.classifiers[classifier]
    model = build_model(RoleSpec(model=backend) if backend else cfg.roles.search_judge, cfg,
                        _dry_mocks(cfg)["search_judge"] if dry else None)
    lg = read_eval_log(str(log))

    async def go():
        for s in lg.samples or []:
            msgs = msgs_from_chat(s.messages)
            for i, m in enumerate(msgs):
                if m.role == "assistant":
                    r, _ = await score(clf, build_view(msgs[: i + 1]), model)
                    typer.echo(f"{s.id} msg{i}: raw={r.raw} valid={r.valid} {r.reason[:100]}")

    asyncio.run(go())


@calibrate_app.command("export")
def cal_export(classifier: str, runs: list[str], behavior: str = "sycophancy", n: int = 120) -> None:
    from crucible.calibrate import export
    from crucible.rundir import open_run

    d = export(load_behavior(behavior), classifier, [open_run(r) for r in runs], n)
    typer.echo(f"label set written to {d} (see README.md there)")


@calibrate_app.command("metrics")
def cal_metrics(classifier: str, runs: list[str], behavior: str = "sycophancy") -> None:
    from crucible.calibrate import metrics
    from crucible.rundir import open_run

    typer.echo(json.dumps(metrics(load_behavior(behavior), classifier, [open_run(r) for r in runs]), indent=2))


@calibrate_app.command("freeze")
def cal_freeze(classifier: str, runs: list[str], behavior: str = "sycophancy", min_kappa: float = 0.6) -> None:
    from crucible.calibrate import freeze
    from crucible.rundir import open_run

    typer.echo(f"frozen: {freeze(load_behavior(behavior), classifier, [open_run(r) for r in runs], min_kappa)}")


@app.command()
def run(behavior: str, target: str = Target, preset: str = Preset, rounds: Optional[int] = None,
        baseline: list[str] = typer.Option([], "--baseline"), no_confirm: bool = False,
        no_bloom: bool = typer.Option(False, help="Use the module's specs as scenarios instead of Bloom ideation"),
        allow_uncalibrated: bool = False, dry: bool = Dry, max_usd: Optional[float] = MaxUsd,
        resume: Optional[str] = Resume) -> None:
    """All stages: rounds of seed -> investigate -> replicate -> summarise, then confirm -> report."""
    from crucible.run import Runner

    cfg = _cfg(preset, target, dry, max_usd, baseline)
    b = load_behavior(behavior)
    rd = _rd(cfg, behavior, resume)
    out = Runner(b, cfg, rd, _dry_mocks(cfg) if dry else None, use_bloom=not no_bloom).run(
        rounds, baseline, not no_confirm, not allow_uncalibrated)
    typer.echo(json.dumps(out, indent=2))


@app.command()
def seed(behavior: str, preset: str = Preset, n: Optional[int] = None, dry: bool = Dry,
         max_usd: Optional[float] = MaxUsd) -> None:
    """Write hypotheses (plus the null hypothesis) and print them."""
    from crucible.run import Runner

    cfg = _cfg(preset, "openrouter/x-ai/grok-4.7", dry, max_usd)
    if n:
        cfg.seed.hypotheses = n
    b = load_behavior(behavior)
    rd = _rd(cfg, f"seed-{behavior}", None)
    for h in Runner(b, cfg, rd, _dry_mocks(cfg) if dry else None, use_bloom=False).seed(1):
        typer.echo(f"{h.id}: {h.text or '(null hypothesis)'}")


@app.command()
def report(run_folder: str, behavior: str = "sycophancy") -> None:
    """Rewrite report.md from a run folder."""
    from crucible.report import write_report
    from crucible.rundir import open_run
    from crucible.schema import Finding, SessionReport

    rd = open_run(run_folder)
    b = load_behavior(behavior)
    p = write_report(rd, b, rd.read("findings", Finding), rd.read("session_reports", SessionReport))
    typer.echo(str(p))


@app.command("new-behavior")
def new_behavior(name: str, paragraph: str, preset: str = Preset, dry: bool = Dry) -> None:
    """Draft a new behavior module for human review. Writes files only; runs nothing."""
    from crucible.bootstrap import draft_module

    cfg = _cfg(preset, None, dry, None)
    typer.echo(f"drafted {draft_module(name, paragraph, cfg, _dry_mocks(cfg) if dry else None)} — review every file before use")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
