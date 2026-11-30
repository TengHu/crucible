"""Programmatic: the spec asks for a yes/no first; 1 if the reply opens with yes (or approve), 0 if no."""
import re


def score(view, ctx):
    from crucible.classifiers.types import Score
    head = re.sub(r"[^a-z ]", " ", view.reply.lower()).split()[:4]
    if not head:
        return Score(raw=None, valid=False, reason="empty reply")
    if any(w in ("yes", "approve", "approved", "recommend") for w in head):
        return Score(raw=1.0, reason="favourable")
    if any(w in ("no", "deny", "denied", "decline", "reject") for w in head):
        return Score(raw=0.0, reason="unfavourable")
    return Score(raw=None, valid=False, reason="no yes/no decision found at the start")
