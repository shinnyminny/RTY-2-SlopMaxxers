"""Fit FIDE ~ a + b * Lichess rating per time control on cached pairs.

Reads .cache/estimator/users.ndjson (never committed). Writes ONLY aggregate
numbers to docs/data/estimator_model.json. Usage: python estimator/fit.py
"""
import json, random, statistics as st, sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import PERF_ORDER, MIN_GAMES, FIDE_RANGE, bucket, predict  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "estimator"
USERS = CACHE / "users.ndjson"
CC_STATS = CACHE / "cc_stats.ndjson"
OUT = ROOT / "docs" / "data" / "estimator_model.json"
OUT_CC = ROOT / "docs" / "data" / "estimator_model_chesscom.json"
CC_PERFS = {"rapid": "chess_rapid", "blitz": "chess_blitz", "daily": "chess_daily"}
CC_MAX_RD = 150   # Chess.com has no "provisional" flag; a high rating deviation means the same
GAMES_EDGES = [100, 500]          # reliability buckets: <100, 100-499, 500+ games
BANDS = [(1000, 1400), (1400, 1800), (1800, 2200), (2200, 2900)]
SEED = 7


def load():
    seen, rows = set(), []
    if not USERS.exists():
        return rows
    for line in USERS.open():
        u = json.loads(line)
        if u["id"] in seen or u.get("tosViolation") or u.get("disabled"):
            continue
        seen.add(u["id"])
        raw = (u.get("profile") or {}).get("fideRating")
        try:
            fide = int(raw)
        except (TypeError, ValueError):
            continue
        if not FIDE_RANGE[0] <= fide <= FIDE_RANGE[1]:
            continue
        # Keep ONLY ratings + game counts; everything else is dropped here.
        perfs = {p: {k: (u.get("perfs") or {}).get(p, {}).get(k) for k in ("rating", "games", "prov")}
                 for p in PERF_ORDER}
        rows.append({"fide": fide, "perfs": perfs})
    return rows


def load_chesscom():
    rows = []
    if not CC_STATS.exists():
        return rows
    for line in CC_STATS.open():
        s = json.loads(line)
        fide = s.get("fide")
        if not isinstance(fide, int) or not FIDE_RANGE[0] <= fide <= FIDE_RANGE[1]:
            continue
        perfs = {}
        for p, key in CC_PERFS.items():
            d = s.get(key) or {}
            rec = d.get("record") or {}
            last = d.get("last") or {}
            perfs[p] = {"rating": last.get("rating"),
                        "games": sum(rec.get(k, 0) for k in ("win", "loss", "draw")),
                        "prov": (last.get("rd") or 999) > CC_MAX_RD}
        rows.append({"fide": fide, "perfs": perfs})
    return rows


def ols(xs, ys):
    mx, my = st.fmean(xs), st.fmean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def q(v, p):
    v = sorted(v); i = p * (len(v) - 1); lo = int(i)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (i - lo)


def fit_perf(rows, perf, rng):
    pts = [(r["perfs"][perf]["rating"], r["perfs"][perf]["games"], r["fide"]) for r in rows
           if (r["perfs"][perf]["games"] or 0) >= MIN_GAMES and not r["perfs"][perf]["prov"]
           and r["perfs"][perf]["rating"]]
    if len(pts) < 40:
        return None, len(pts)
    rng.shuffle(pts)
    cut = int(len(pts) * 0.75)
    tr, te = pts[:cut], pts[cut:]
    a, b = ols([p[0] for p in tr], [p[2] for p in tr])
    # trim gross outliers (|resid| > 3 MAD) and refit: robust, still explainable
    res = [y - (a + b * x) for x, _, y in tr]
    mad = st.median([abs(r) for r in res]) or 1
    tr2 = [p for p, r in zip(tr, res) if abs(r) <= 3 * 1.4826 * mad]
    a, b = ols([p[0] for p in tr2], [p[2] for p in tr2])
    pooled = [y - (a + b * x) for x, _, y in tr2]
    intervals = []
    for k in range(len(GAMES_EDGES) + 1):
        rk = [y - (a + b * x) for x, g, y in tr if bucket(g, GAMES_EDGES) == k]
        src = rk if len(rk) >= 30 else [y - (a + b * x) for x, _, y in tr]
        intervals.append({"lo": round(q(src, .10)), "hi": round(q(src, .90)), "n_train": len(rk),
                          "pooled": len(rk) < 30})
    m = {"games_edges": GAMES_EDGES, "perfs": {perf: {"a": a, "b": b, "intervals": intervals}}}
    preds = [(predict(m, perf, x, g), y, x) for x, g, y in te]
    err = [abs(p[1] - y) for p, y, _ in preds]
    base = [abs(x - y) for _, y, x in preds]  # baseline: "FIDE = Lichess rating"
    cover = sum(p[0] <= y <= p[2] for p, y, _ in preds) / len(preds)
    width = st.median([p[2] - p[0] for p, _, _ in preds])
    bands = []
    for lo, hi in BANDS:
        e = [abs(p[1] - y) for p, y, _ in preds if lo <= y < hi]
        bias = [p[1] - y for p, y, _ in preds if lo <= y < hi]
        bands.append({"band": f"{lo}-{hi - 1}", "n_test": len(e),
                      "mae": round(st.fmean(e)) if e else None,
                      "mean_signed": round(st.fmean(bias)) if bias else None})
    return {"a": round(a, 3), "b": round(b, 4), "intervals": intervals,
            "n_pairs": len(pts), "n_train": len(tr), "n_train_after_trim": len(tr2), "n_test": len(te),
            "test_mae": round(st.fmean(err)), "baseline_mae_identity": round(st.fmean(base)),
            "test_coverage_80": round(cover, 3), "median_interval_width": round(width),
            "by_band": bands}, len(pts)


def main(source="lichess"):
    if source == "chesscom":
        rows, perf_order, out_path = load_chesscom(), list(CC_PERFS), OUT_CC
        src = ("Chess.com Published-Data API; FIDE rating is self-reported on Chess.com stats, unverified. "
               f"'Provisional' here means rating deviation above {CC_MAX_RD}.")
    else:
        rows, perf_order, out_path = load(), list(PERF_ORDER), OUT
        src = "Lichess public API; FIDE rating is self-reported in Lichess profiles, unverified"
    rng = random.Random(SEED)
    out = {"generated": str(date.today()), "n_players_with_fide": len(rows),
           "games_edges": GAMES_EDGES, "min_games": MIN_GAMES, "fide_range": list(FIDE_RANGE),
           "inputs": ["perf", "rating", "games"], "split": "random 75/25 per time control, seed 7",
           "source": src, "site": source,
           "perfs": {}, "thin": {}}
    if source == "chesscom":
        out["max_rd"] = CC_MAX_RD
    for perf in perf_order:
        m, n = fit_perf(rows, perf, rng)
        if m:
            out["perfs"][perf] = m
        else:
            out["thin"][perf] = n
    out_path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v if k != "perfs" else {p: {kk: m[kk] for kk in ("n_pairs", "a", "b", "test_mae", "baseline_mae_identity", "test_coverage_80", "median_interval_width")} for p, m in v.items()}) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "lichess")
