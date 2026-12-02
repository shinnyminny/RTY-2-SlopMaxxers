"""The estimator itself. Pure Python, no dependencies.

Inputs are ONLY a time control, a Lichess rating and a game count. The function
signatures make it impossible to pass country, flag, title, age, sex or name.
"""
PERF_ORDER = ("classical", "rapid", "blitz")
ALLOWED_INPUTS = ("perf", "rating", "games")
MIN_GAMES = 20
FIDE_RANGE = (1000, 2900)


def bucket(games, edges):
    """Index of the reliability bucket for a game count."""
    for i, e in enumerate(edges):
        if games < e:
            return i
    return len(edges)


def predict(model, perf, rating, games):
    """Return (low, mid, high) FIDE estimate. Keyword-only fields: perf, rating, games."""
    m = model["perfs"][perf]
    mid = m["a"] + m["b"] * rating
    q = m["intervals"][bucket(games, model["games_edges"])]
    clamp = lambda x: max(FIDE_RANGE[0], min(FIDE_RANGE[1], x))
    return clamp(mid + q["lo"]), clamp(mid), clamp(mid + q["hi"])


def pick_perf(perfs, model=None):
    """Choose which time control to use from a Lichess `perfs` dict (ratings only).

    With a model, try fitted time controls from lowest to highest test error."""
    order = PERF_ORDER
    if model:
        order = sorted((p for p in PERF_ORDER if p in model["perfs"]),
                       key=lambda p: model["perfs"][p]["test_mae"])
    for p in order:
        d = perfs.get(p) or {}
        if d.get("games", 0) >= MIN_GAMES and not d.get("prov") and d.get("rating"):
            return p, d["rating"], d["games"]
    return None
