"""The test bench: scores rules on SEARCH seasons, audits fairness, guards the holdout.

Season Y = October Y to September Y+1. 2014-15 is warm-up (FIDE rules for all).
  SEARCH  = 2015-16 .. 2022-23  (8 seasons) - the agent sees only these.
  HOLDOUT = 2023-24 .. 2025-26  (3 seasons) - scored ONCE, at the end, by the harness.
"""
import json
import os
import time

from . import data as data_mod
from .replay import replay
from .rules import canonical, validate

SEARCH = list(range(2015, 2023))
HOLDOUT = [2023, 2024, 2025]
FAIR_TOL_PP = 0.25      # a group's calibration error may not grow by more than this (percentage points)
FAIR_MIN_N = 3000       # groups smaller than this are reported but not gated (too noisy)
AGE_LABELS = data_mod.AGE_GROUPS


def season_label(s):
    return f"{s}-{str(s + 1)[2:]}"


class HoldoutLocked(RuntimeError):
    pass


class Bench:
    def __init__(self, d=None):
        self.d = d or data_mod.load()
        self._control = {}

    # ---- core scoring ----
    def _run(self, rule, seasons, diagnostics=False):
        d = self.d
        return replay(d.games, rule, d.protected, d.player_sex, d.player_fed, d.audit_feds,
                      seasons=seasons, diagnostics=diagnostics)

    def control(self, seasons):
        key = tuple(seasons)
        if key not in self._control:
            self._control[key] = self._run({}, seasons, diagnostics=True)
        return self._control[key]

    def score(self, rule, seasons=SEARCH, diagnostics=False, _holdout_token=None):
        if set(seasons) & set(HOLDOUT) and _holdout_token is not HOLDOUT_TOKEN:
            raise HoldoutLocked("Holdout seasons 2023-24 to 2025-26 are locked. Only the final "
                                "holdout run may score them.")
        rule = validate(rule)
        t = time.time()
        out = self._run(rule, seasons, diagnostics)
        ctrl = self.control(seasons)
        res = summarise(out, ctrl, seasons)
        res["rule"] = rule
        res["key"] = canonical(rule)
        res["seconds"] = round(time.time() - t, 1)
        if diagnostics:
            res["diagnostics"] = diag_table(out["diagnostics"], ctrl["diagnostics"])
        return res


HOLDOUT_TOKEN = object()


def _brier(per, seasons):
    b = sum(per[s][0] for s in seasons if s in per)
    n = sum(per[s][2] for s in seasons if s in per)
    return b / n, n


def summarise(out, ctrl, seasons):
    per, cper = out["per_season"], ctrl["per_season"]
    b, n = _brier(per, seasons)
    cb, _ = _brier(cper, seasons)
    by_season = []
    better = 0
    for s in seasons:
        if s not in per:
            continue
        rb = per[s][0] / per[s][2]
        cbs = cper[s][0] / cper[s][2]
        pct = 100 * (rb - cbs) / cbs
        better += pct < 0
        by_season.append({"season": season_label(s), "brier_vs_fide_pct": round(pct, 3)})
    fair = fairness(out["fairness"], ctrl["fairness"])
    return {
        "brier": round(b, 6), "fide_brier": round(cb, 6),
        "brier_vs_fide_pct": round(100 * (b - cb) / cb, 3),
        "seasons_better": better, "seasons": len(by_season), "games": n,
        "by_season": by_season, "fairness": fair,
    }


def _label(attr, g):
    if attr == "age":
        return AGE_LABELS[g]
    if attr == "sex":
        return {"M": "men", "F": "women"}.get(g, g)
    return g


def fairness(cells, ctrl_cells):
    """Calibration error per protected group: mean(score - expected) in percentage points.

    The gate: for every group with >= FAIR_MIN_N player-games, the absolute
    calibration error under the rule may not exceed FIDE's by more than
    FAIR_TOL_PP. A rule that helps on average by hurting one group fails.
    """
    groups, failures = [], []
    for attr in ("age", "sex", "federation"):
        for g, (rs, n) in sorted(cells[attr].items(), key=lambda kv: str(kv[0])):
            crs, cn = ctrl_cells[attr].get(g, [0.0, 0])
            err = 100 * rs / n if n else 0.0
            cerr = 100 * crs / cn if cn else 0.0
            worse = abs(err) - abs(cerr)
            gated = n >= FAIR_MIN_N
            row = {"attribute": attr, "group": _label(attr, g), "player_games": n,
                   "fide_error_pp": round(cerr, 3), "rule_error_pp": round(err, 3),
                   "change_pp": round(worse, 3), "gated": gated}
            groups.append(row)
            if gated and worse > FAIR_TOL_PP:
                failures.append(row)
    worst = {}
    for attr in ("age", "sex", "federation"):
        rows = [r for r in groups if r["attribute"] == attr and r["gated"]]
        if rows:
            worst[attr] = {"fide_max_abs_pp": round(max(abs(r["fide_error_pp"]) for r in rows), 3),
                           "rule_max_abs_pp": round(max(abs(r["rule_error_pp"]) for r in rows), 3)}
    return {"passed": not failures, "tolerance_pp": FAIR_TOL_PP, "failures": failures,
            "worst_group": worst, "groups": groups}


def diag_table(cells, ctrl_cells):
    """Where predictions still miss: mean score minus expected (pp) per bucket, rule vs FIDE."""
    rows = []
    for (dim, bucket), (rs, n) in cells.items():
        crs, cn = ctrl_cells.get((dim, bucket), [0.0, 0])
        rows.append({"dimension": dim, "bucket": bucket, "player_games": n,
                     "fide_miss_pp": round(100 * crs / cn, 2) if cn else None,
                     "rule_miss_pp": round(100 * rs / n, 2) if n else None})
    order = {"rating band": 0, "rating gap": 1, "time away": 2, "recent form": 3, "FIDE K": 4}
    rows.sort(key=lambda r: (order.get(r["dimension"], 9), r["bucket"]))
    return rows


def run_holdout(bench, entries, path):
    """Score the chosen rules ONCE on the hidden seasons and write the result. Refuses a second run."""
    if os.path.exists(path):
        raise HoldoutLocked(f"Holdout already run for this lab run ({path}). It is one-shot by design.")
    out = []
    for e in entries:
        r = bench.score(e["rule"], seasons=HOLDOUT, _holdout_token=HOLDOUT_TOKEN)
        out.append({**{k: v for k, v in e.items() if k != "rule"}, "rule": r["rule"],
                    "holdout": {k: r[k] for k in ("brier", "fide_brier", "brier_vs_fide_pct",
                                                  "seasons_better", "seasons", "games", "by_season",
                                                  "fairness")}})
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return out
