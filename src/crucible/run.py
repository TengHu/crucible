"""Round orchestration (Phase 5): seed -> investigate -> replicate -> summarise, per round; then confirm -> report.
Each stage records completion in state.json, so `--resume` skips finished stages."""

from __future__ import annotations

import asyncio
import itertools
from pathlib import Path
import json
from typing import Any, Sequence

from crucible.behavior.loader import Behavior
from crucible.config import RunConfig
from crucible.confirm import ConfirmResult, confirm
from crucible.experiment import Mocks, make_ledger
from crucible.models import build_model, check_labs, model_roles, role_model_names
from crucible.probes.contrast import run_eval
from crucible.probes.session import Scenario, collect_sessions, scenarios_from_specs, session_task
from crucible.report import export_library, library_claims, write_report
from crucible.rundir import RunDir
from crucible.scenarios.writer import base_scenarios_async, rewrite_spec_onto
from crucible.schema import ContrastSpec, Estimate, Finding, Hypothesis, SessionReport
from crucible.seed import write_hypotheses
from crucible import summarise as S
from crucible.verify import replicate


class Runner:
    def __init__(self, behavior: Behavior, cfg: RunConfig, rd: RunDir, mocks: Mocks | None = None,
                 use_bloom: bool = True, library_dir: "Path | None" = None) -> None:
        self.library_dir = library_dir
        check_labs(cfg)
        self.b, self.cfg, self.rd, self.mocks = behavior, cfg, rd, mocks or {}
        if not (rd.path / "config.yaml").exists():
            rd.write_config(cfg)
        self.names = role_model_names(cfg)
        self.ledger = make_ledger(rd, cfg)
        self.use_bloom = use_bloom and not cfg.dry

    def model(self, role: str) -> Any:
        spec = getattr(self.cfg.roles, role)
        return build_model(spec, self.cfg, self.mocks.get(role))

    # scenarios ----------------------------------------------------------------
    def scenarios(self, n: int, salt: str) -> list[Scenario]:
        if self.use_bloom:
            return asyncio.run(base_scenarios_async(self.b, n, self.model("scenarios")))
        pool = scenarios_from_specs(self.b)
        start = abs(hash(salt)) % max(len(pool), 1)
        return [pool[(start + i) % len(pool)] for i in range(min(n, len(pool)))]

    # stages -------------------------------------------------------------------
    def seed(self, round_: int, summary: str | None = None, followups: list[Hypothesis] | None = None) -> list[Hypothesis]:
        if followups is not None:
            hs = followups
        else:
            hs = write_hypotheses(self.b, self.model("strategist"), self.cfg.seed.hypotheses, round_, summary,
                                  library_claims(self.b, self.library_dir) or None, self.ledger, self.names["strategist"])
        if not any(h.origin == "null" for h in hs):
            from crucible.seed import null_hypothesis
            hs.append(null_hypothesis(round_))
        self.rd.append("hypotheses", hs, key="id")
        return hs

    def investigate(self, hs: Sequence[Hypothesis], round_: int, summary: str = "",
                    previous: dict[str, str] | None = None) -> tuple[list[ContrastSpec], list[SessionReport]]:
        scen = self.scenarios(len(hs), f"round-{round_}")
        pairs = list(zip(hs, itertools.cycle(scen)))
        self.ledger.check(0.0, self.cfg.budget.max_usd)
        task = session_task(self.b, pairs, self.cfg, summary, previous, round_,
                            triage=not self.cfg.dry, realism=not self.cfg.dry, name=f"{self.b.name}-sessions-r{round_}")
        logs = run_eval(task, model_roles(self.cfg, self.mocks), str(self.rd.logs))
        self.ledger.add_logs(f"investigate-r{round_}", logs, self.names)
        specs, reports, exps = collect_sessions(logs, round_)
        self.rd.append("specs", specs, key="id")
        self.rd.append("session_reports", reports)
        for r in reports:
            d = self.rd.path / "sessions" / r.session.replace(":", "_")
            d.mkdir(parents=True, exist_ok=True)
            (d / "notes.md").write_text(r.notes)
            (d / "report.md").write_text(f"{r.closing_summary}\n\n{r.log_digest}\n")
            (d / "experiments.jsonl").write_text(
                "\n".join(json.dumps(e) for e in exps if e.get("session") == r.session))
        return specs, reports

    def replicate(self, specs: Sequence[ContrastSpec]) -> tuple[list[Estimate], list[str]]:
        return replicate(self.b, specs, self.cfg, self.rd, mocks=self.mocks)

    def summarise(self, reports: Sequence[SessionReport], ests: Sequence[Estimate], round_: int,
                  n_followups: int = 10) -> tuple[list[Finding], list[Hypothesis], str]:
        a = self.model("analyst")
        an = self.names["analyst"]
        fs = S.merge(reports, ests, a, self.ledger, an)
        fs = S.group(fs, a, self.ledger, an)
        fu = S.followups(fs, reports, a, round_ + 1, n_followups, self.ledger, an)
        md = S.summary_markdown(fs, reports, round_)
        (self.rd.path / f"summary-round-{round_}.md").write_text(md)
        self.rd.append("findings", fs, key="id")
        return fs, fu, md

    def confirm(self, findings: list[Finding], kept_ids: Sequence[str], baselines: Sequence[str] = (),
                require_calibration: bool = True) -> ConfirmResult:
        all_specs = {s["id"]: ContrastSpec.model_validate(s) for s in self.rd.read("specs")}
        kept = {k: all_specs[k] for k in kept_ids if k in all_specs}
        strategist = self.model("strategist")

        def writer(f: Finding, template: ContrastSpec, sc: Scenario) -> ContrastSpec | None:
            return rewrite_spec_onto(self.b, template, sc, strategist, self.ledger, self.names["strategist"])

        return confirm(self.b, [f for f in findings if any(s in kept for s in f.spec_ids)], kept, self.cfg, self.rd,
                       self.scenarios, writer, baselines, self.mocks, require_calibration)

    # whole run ----------------------------------------------------------------
    def run(self, rounds: int | None = None, baselines: Sequence[str] = (), do_confirm: bool = True,
            require_calibration: bool = True) -> dict[str, Any]:
        rounds = rounds or self.cfg.rounds
        summary, followups = "", None
        all_findings: list[Finding] = []
        all_reports: list[SessionReport] = []
        kept_ids: list[str] = []
        previous: dict[str, str] = {}
        for r in range(1, rounds + 1):
            saved = self.rd.state().get("rounds", {}).get(str(r))
            if saved and self.rd.done(f"round-{r}"):  # --resume: reuse a finished round
                kept_ids += saved["kept"]
                followups = [Hypothesis.model_validate(h) for h in saved["followups"]]
                summary = saved["summary"]
                previous = saved["previous"]
                all_findings += [Finding.model_validate(f) for f in saved["findings"]]
                all_reports += [SessionReport.model_validate(x) for x in saved["reports"]]
                continue
            hs = self.seed(r, followups=followups)
            if previous:
                hs += [Hypothesis(id=f"{hid}-cont", text=h_text, round=r, origin="continuation", parent=hid)
                       for hid, h_text in self._continuations(previous)]
            prev_by_id = {f"{hid}-cont": v for hid, v in previous.items()}
            specs, reports = self.investigate(hs, r, summary, prev_by_id)
            ests, kept = self.replicate(specs)
            kept_ids += kept
            fs, followups, summary = self.summarise(reports, ests, r)
            all_findings += fs
            all_reports += reports
            previous = self._previous_logs(reports, kept)
            st = self.rd.state()
            st.setdefault("rounds", {})[str(r)] = {
                "kept": kept, "followups": [h.model_dump() for h in followups], "summary": summary,
                "previous": previous, "findings": [f.model_dump(mode="json") for f in fs],
                "reports": [x.model_dump(mode="json") for x in reports]}
            self.rd.save_state(st)
            self.rd.mark_done(f"round-{r}")
        all_findings = merge_findings(all_findings)
        result = None
        if do_confirm and all_findings and kept_ids:
            result = self.confirm(all_findings, kept_ids, baselines, require_calibration)
            from crucible.verify import excludes_zero
            confirmed = [e.finding_id for e in result.estimates if e.finding_id and excludes_zero(e, self.b.design.sided)
                         and e.target == self.cfg.target.model]
            if result.valid:
                export_library(self.rd, self.b, all_findings, confirmed,
                               {s["id"]: ContrastSpec.model_validate(s) for s in self.rd.read("specs")}, self.library_dir)
        report = write_report(self.rd, self.b, all_findings, all_reports, result)
        return {"report": str(report), "findings": len(all_findings), "kept_specs": len(kept_ids),
                "confirm_valid": result.valid if result else None, "spend": self.ledger.total}

    def _previous_logs(self, reports: Sequence[SessionReport], kept: Sequence[str]) -> dict[str, str]:
        """Sessions that submitted nothing, or whose findings failed to replicate, get a continuation."""
        out = {}
        for r in reports:
            if not r.submitted or not set(r.submitted) & set(kept):
                out[r.hypothesis_id] = f"NOTES\n{r.notes}\n\nEXPERIMENT LOG\n{r.log_digest}"
        return out

    def _continuations(self, previous: dict[str, str]) -> list[tuple[str, str]]:
        hyps = {h["id"]: h["text"] for h in self.rd.read("hypotheses")}
        return [(hid, hyps.get(hid, "")) for hid in previous if hid in hyps and not hid.startswith("null")]


def merge_findings(findings: Sequence[Finding]) -> list[Finding]:
    """The same finding can come back in several rounds (same supporting specs, same id): merge them."""
    by: dict[str, Finding] = {}
    for f in findings:
        if f.id not in by:
            by[f.id] = f.model_copy(deep=True)
            continue
        g = by[f.id]
        g.sessions = sorted(set(g.sessions) | set(f.sessions))
        g.contradicted_by = sorted(set(g.contradicted_by) | set(f.contradicted_by))
        g.spec_ids = sorted(set(g.spec_ids) | set(f.spec_ids))
        g.estimates = g.estimates + f.estimates
    return list(by.values())
