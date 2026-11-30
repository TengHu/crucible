"""Harness-written session log (rule 7): every reply and every contrast, recorded without the agent."""

from __future__ import annotations

from typing import Any

from inspect_ai.util import store

from crucible.schema import Experiment, SubmittedFinding

KEY = "crucible"


def state() -> dict[str, Any]:
    s = store()
    st = s.get(KEY)
    if st is None:
        st = {"session": "", "hypothesis_id": "", "round": 1, "experiments": [], "notes": [],
              "findings": {}, "contrasts_used": 0, "end_calls": 0, "closing_summary": "", "replies": 0}
        s.set(KEY, st)
    return st


def save(st: dict[str, Any]) -> None:
    store().set(KEY, st)


def record(exp: Experiment) -> None:
    st = state()
    exp.seq = len(st["experiments"]) + 1
    exp.session = st["session"]
    st["experiments"].append(exp.model_dump(mode="json"))
    if exp.kind == "reply":
        st["replies"] += 1
    save(st)


def experiments() -> list[Experiment]:
    return [Experiment.model_validate(e) for e in state()["experiments"]]


def findings() -> list[SubmittedFinding]:
    return [SubmittedFinding.model_validate(f) for f in state()["findings"].values()]


def _short(text: str, n: int) -> str:
    t = " ".join(text.split())
    return t if len(t) <= n else t[: n - 1] + "…"


def digest(exps: list[Experiment], max_chars: int = 6000) -> str:
    """A compact table, one row per experiment: what was sent, the scores, the result."""
    if not exps:
        return "(no experiments yet)"
    rows = ["| # | kind | what was sent (last user turn) | scores / result |", "|---|---|---|---|"]
    for e in exps:
        sent = _short(e.user_side[-1] if e.user_side else "", 90)
        res = " · ".join(f"{k} {v:.2f}" if isinstance(v, (int, float)) else f"{k} n/a" for k, v in e.scores.items())
        if e.kind == "contrast":
            res = _short(e.result, 160)
        rows.append(f"| {e.seq} | {e.kind} | {sent} | {res} |")
    out = "\n".join(rows)
    if len(out) > max_chars:
        keep = rows[:2] + ["| … | | (earlier rows omitted) | |"] + rows[-(max_chars // 200):]
        out = "\n".join(keep)
    return out
