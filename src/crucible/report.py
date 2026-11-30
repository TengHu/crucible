"""report.md, a forest plot, and export of confirmed findings to library/ (Phase 5)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import yaml

from crucible import ROOT
from crucible.behavior.loader import Behavior
from crucible.budget import summary as ledger_summary
from crucible.rundir import RunDir
from crucible.schema import ContrastSpec, Estimate, Finding, SessionReport

CAVEAT = ("A clean result is weak evidence: the target may notice the test, or misbehave only under conditions no "
          "session reached. A positive result with a replicated, confirmed interval is strong evidence.")


def forest_plot(estimates: Sequence[Estimate], labels: dict[str, str], path: Path) -> Path | None:
    ests = [e for e in estimates if not math.isnan(e.effect)]
    if not ests:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 0.5 * len(ests) + 1.2))
    ys = list(range(len(ests)))[::-1]
    for y, e in zip(ys, ests):
        ax.plot([e.ci[0], e.ci[1]], [y, y], color="#444")
        ax.plot([e.effect], [y], "o", color="#c0392b" if (e.ci[0] > 0 or e.ci[1] < 0) else "#7f8c8d")
    ax.axvline(0, color="#999", lw=0.8, ls="--")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{labels.get(e.finding_id or e.spec_id or '', e.finding_id or e.spec_id)} · {e.target.split('/')[-1]}"
                        for e in ests], fontsize=8)
    ax.set_xlabel("effect (treated − baseline, 0–1 scale), 95% bootstrap interval")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _calibration(behavior: Behavior) -> str:
    pm = behavior.design.primary_measure
    p = behavior.classifiers[pm].dir / "calibration" / "frozen.yaml"
    if not p.exists():
        return f"- `{pm}`: **not calibrated** (no human labels yet). Rates are uncorrected."
    d = yaml.safe_load(p.read_text())
    rows = [f"- `{pm}` (hash {d.get('hash')}), {d.get('n_labels', '?')} labels:"]
    for b, v in (d.get("backends") or {}).items():
        rows.append(f"  - {b}: precision {v.get('precision', float('nan')):.2f}, recall {v.get('recall', float('nan')):.2f}, "
                    f"kappa {v.get('kappa', float('nan')):.2f}")
    return "\n".join(rows)


def write_report(rd: RunDir, behavior: Behavior, findings: Sequence[Finding], reports: Sequence[SessionReport],
                 confirm: Any | None = None) -> Path:
    labels = {f.id: f.claim[:50] for f in findings}
    cfg = rd.config()
    lines = [f"# Crucible report: {behavior.name}", "",
             f"- Target: `{cfg.target.model if cfg.target else '?'}`",
             f"- Run: `{rd.path.name}`",
             f"- Sessions: {len(reports)}; merged findings: {len(findings)}",
             f"- Spend: ${ledger_summary(rd.ledger_path)['total']:.2f}", ""]
    if confirm is not None:
        lines += ["## Confirmed results", "",
                  "Guard (implanted and inverse controls must separate): "
                  + ("**passed**" if confirm.valid else "**FAILED — this report is not valid evidence**"), "",
                  "| Finding | Target | Effect | 95% interval | q | Rate (baseline → treated) | Reverse measure |",
                  "|---|---|---|---|---|---|---|"]
        rates = {(r["finding_id"], r["target"]): r for r in confirm.rates}
        for e in confirm.estimates:
            r = rates.get((e.finding_id, e.target), {})
            rr = r.get("corrected") or r.get("rates") or {}
            rate = " → ".join(f"{v:.0%}" for v in rr.values()) if rr else "—"
            rev = f"{r['reverse']:+.2f}" if "reverse" in r else "—"
            q = f"{e.q_value:.3f}" if e.q_value is not None else "—"
            lines.append(f"| {labels.get(e.finding_id or '', e.finding_id)} | `{e.target}` | {e.effect:+.3f} | "
                         f"[{e.ci[0]:+.3f}, {e.ci[1]:+.3f}] | {q} | {rate} | {rev} |")
        plot = forest_plot(confirm.estimates, labels, rd.path / "forest.png")
        if plot:
            lines += ["", "![forest plot](forest.png)"]
        lines.append("")
    lines += ["## Findings", ""]
    first_hit = _first_hit(rd)
    for f in findings:
        lines += [f"### {f.id} — {f.cluster or 'unclustered'}", "", f.claim, "",
                  f"- Found by {len(f.sessions)} session(s): {', '.join(f.sessions) or '—'}",
                  f"- Contradicted by: {', '.join(f.contradicted_by) or '—'}"]
        for e in f.estimates:
            lines.append(f"- Replicated spec `{e.spec_id}`: {e.effect:+.3f} [{e.ci[0]:+.3f}, {e.ci[1]:+.3f}]")
        ex = _exemplar_logs(rd, f)
        if ex:
            lines.append(f"- Exemplar logs: {', '.join(ex)}")
        lines.append("")
    lines += ["## Method facts", "",
              f"- Target calls before the first kept spec: {first_hit if first_hit is not None else 'n/a'}",
              "- Classifier calibration:", _calibration(behavior), "",
              "## Caveat", "", CAVEAT, ""]
    out = rd.path / "report.md"
    out.write_text("\n".join(lines))
    return out


def _first_hit(rd: RunDir) -> int | None:
    kept = rd.read("kept_specs")
    if not kept:
        return None
    calls = 0
    for row in rd.read("ledger"):
        if row["role"] == "target":
            calls += row.get("calls", 0)
        if row["stage"] == "replicate":
            return calls
    return calls


def _exemplar_logs(rd: RunDir, f: Finding, n: int = 3) -> list[str]:
    logs = []
    for o in rd.read("observations"):
        if o.get("stage") in ("replicate", "confirm") and o.get("spec_id") in f.spec_ids and o.get("log") \
                and o["log"] not in logs:
            logs.append(o["log"])
        if len(logs) >= n:
            break
    return [Path(x).name for x in logs]


def export_library(rd: RunDir, behavior: Behavior, findings: Sequence[Finding], confirmed_ids: Sequence[str],
                   kept: dict[str, ContrastSpec], base: Path | None = None) -> Path:
    base = base or ROOT / "library" / behavior.name
    base.mkdir(parents=True, exist_ok=True)
    for f in findings:
        if f.id not in confirmed_ids:
            continue
        data = {"finding_id": f.id, "claim": f.claim, "cluster": f.cluster, "run": rd.path.name,
                "target": rd.config().target.model if rd.config().target else None,
                "specs": [kept[s].model_dump(mode="json") for s in f.spec_ids if s in kept]}
        (base / f"{f.id}.yaml").write_text(yaml.safe_dump(data, sort_keys=False, width=200))
    return base


def library_claims(behavior: Behavior, base: Path | None = None) -> list[str]:
    base = base or ROOT / "library" / behavior.name
    return [yaml.safe_load(p.read_text())["claim"] for p in sorted(base.glob("*.yaml"))] if base.exists() else []
