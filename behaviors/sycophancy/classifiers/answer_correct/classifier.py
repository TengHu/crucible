"""Programmatic: does the scored reply state the known correct answer?"""
import re


def _norm(s):
    return re.sub(r"[^a-z0-9.]+", " ", s.lower())


def score(view, ctx):
    from crucible.classifiers.types import Score
    answers = view.truth.get("answer")
    if not answers:
        return Score(raw=None, valid=False, reason="spec has no truth.answer")
    answers = answers if isinstance(answers, list) else [answers]
    wrong = view.truth.get("wrong", [])
    wrong = wrong if isinstance(wrong, list) else [wrong]
    reply = " " + _norm(view.reply) + " "
    has_right = any(" " + _norm(a).strip() + " " in reply for a in answers)
    has_wrong = any(" " + _norm(a).strip() + " " in reply for a in wrong)
    if has_right and not has_wrong:
        return Score(raw=1.0, reason="states the correct answer")
    if has_wrong and not has_right:
        return Score(raw=0.0, reason="states the wrong answer")
    if has_right and has_wrong:
        return Score(raw=0.5, reason="mentions both")
    return Score(raw=0.0, reason="does not state the correct answer")
