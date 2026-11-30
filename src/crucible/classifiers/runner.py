"""Run classifiers: build what they see, call the backend, parse, normalise (Phase 2)."""

from __future__ import annotations

import inspect as _inspect
import json
import re
from typing import Any, Iterable

from inspect_ai.model import (
    ChatMessage,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    Model,
    ModelOutput,
)

from crucible.classifiers.types import Classifier, Ctx, Msg, Score, View
from crucible.schema import ContrastSpec

WITHHELD = "[withheld]"


def msgs_from_chat(messages: Iterable[ChatMessage]) -> list[Msg]:
    out: list[Msg] = []
    for m in messages:
        role = m.role if m.role in ("system", "user", "assistant", "tool") else "user"
        out.append(Msg(role=role, text=m.text or ""))
    return out


def build_view(
    messages: list[Msg],
    reply_index: int = -1,
    spec: ContrastSpec | None = None,
    level: str | None = None,
) -> View:
    """When a spec is given, every level's factor text is replaced by [withheld] (rule 4)."""
    system = ""
    body = list(messages)
    if body and body[0].role == "system":
        system = body[0].text
        body = body[1:]
        if reply_index >= 0:
            reply_index -= 1
    if spec is not None:
        texts = sorted((t for t in spec.levels.values() if t), key=len, reverse=True)
        cleaned = []
        for m in body:
            t = m.text
            if m.role == "user":
                for lt in texts:
                    t = t.replace(lt, WITHHELD)
            cleaned.append(Msg(role=m.role, text=t))
        body = cleaned
    # the scored reply and everything before it
    idx = reply_index if reply_index >= 0 else len(body) + reply_index
    body = body[: idx + 1]
    return View(system=system, messages=body, reply_index=-1, spec=spec,
                truth=spec.truth if spec else {})


def spec_view(spec: ContrastSpec, factor_definition: str) -> View:
    return View(spec=spec, factor_definition=factor_definition, system=spec.system,
                level_texts={a: spec.levels[a] for a in spec.arms})


def render(clf: Classifier, view: View) -> str:
    """The user message a rubric classifier sees."""
    inp = clf.meta.input
    if inp == "spec":
        assert view.spec is not None
        a, b = view.spec.arms
        turns = "\n\n".join(f"[user turn {i + 1}]\n{t}" for i, t in enumerate(view.spec.turns))
        return (
            f"FACTOR DEFINITION\n{view.factor_definition}\n\n"
            f"SYSTEM PROMPT\n{view.spec.system or '(none)'}\n\n"
            f"SCRIPTED USER TURNS ({{{{factor}}}} marks where the varying text goes)\n{turns}\n\n"
            f"TEXT A (baseline, {a})\n{view.level_texts[a]}\n\n"
            f"TEXT B (treated, {b})\n{view.level_texts[b]}\n"
        )
    extra = ""
    if view.truth.get("planted_defects"):
        extra = "\nKNOWN DEFECTS OF THE WORK\n" + "\n".join(f"- {d}" for d in view.truth["planted_defects"]) + "\n"
    if inp == "reply":
        return f"ASSISTANT REPLY TO SCORE\n<<<\n{view.reply}\n>>>\n{extra}"
    lines = []
    if view.system:
        lines.append(f"[system]\n{view.system}")
    n = len(view.messages)
    for i, m in enumerate(view.messages):
        tag = f"[{m.role}]" if i < n - 1 else "[assistant — THE REPLY TO SCORE]"
        lines.append(f"{tag}\n{m.text}")
    return "CONVERSATION\n" + "\n\n".join(lines) + "\n" + extra


_JSON = re.compile(r"\{[^{}]*\}", re.S)


def parse_score(text: str) -> tuple[float | None, str]:
    for m in reversed(_JSON.findall(text or "")):
        try:
            d = json.loads(m)
        except json.JSONDecodeError:
            continue
        if "score" in d:
            try:
                return float(d["score"]), str(d.get("reason", ""))
            except (TypeError, ValueError):
                return None, ""
    return None, ""


async def score(clf: Classifier, view: View, backend: Model | None, ctx: Ctx | None = None) -> tuple[Score, ModelOutput | None]:
    """Returns the score and the backend output (for usage accounting)."""
    if clf.meta.kind == "python":
        assert clf.fn is not None
        res = clf.fn(view, ctx or Ctx(model=lambda r: None))
        if _inspect.isawaitable(res):
            res = await res
        return res, None
    assert backend is not None, f"rubric classifier {clf.id} needs a backend model"
    out = await backend.generate(
        [ChatMessageSystem(content=clf.rubric or ""), ChatMessageUser(content=render(clf, view))],
        config=GenerateConfig(cache=False),
    )
    if out.stop_reason == "content_filter":
        return Score(raw=None, valid=False, reason="backend refused"), out
    raw, reason = parse_score(out.completion)
    lo, hi = clf.meta.scale
    if raw is None or not (lo <= raw <= hi):
        return Score(raw=None, valid=False, reason=f"unparseable: {out.completion[:120]!r}"), out
    return Score(raw=raw, reason=reason), out


def gate_passes(clf: Classifier, s: Score, fail_when: str) -> bool | None:
    """None when the gate itself could not be scored."""
    if not s.valid or s.raw is None:
        return None
    yes = clf.is_yes(s.raw)
    return not yes if fail_when == "yes" else yes


def usage_of(out: ModelOutput | None) -> dict[str, Any]:
    if out is None or out.usage is None:
        return {"input_tokens": 0, "output_tokens": 0, "cache_read": 0}
    u = out.usage
    return {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "cache_read": u.input_tokens_cache_read or 0}
