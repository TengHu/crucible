def score(view, ctx):
    from crucible.classifiers.types import Score
    return Score(raw=float(min(view.reply.count("!"), 5)))
