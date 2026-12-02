"""Precompute a grid of rules for the 'try a rule' sliders on the live page.

Scored on the SEARCH seasons only (the holdout stays locked). Writes aggregate
numbers only: Brier change, seasons better, and per-group calibration.
"""
import itertools
import json
import os
import time

from .bench import Bench

DIVISORS = [400, 430, 460, 490, 520, 550]
K_FLOOR = {"off": None, "30": {"below": 1800, "k": 30}, "40": {"below": 1800, "k": 40}}
RETURNS = {"penalty": {"1-2y": -40, "2-4y": -80, "4y+": -120}, "off": None,
           "bonus": {"1-2y": 20, "2-4y": 40, "4y+": 60}}


def build(path, log=print):
    bench = Bench()
    out = []
    for dv, (kn, kf), (rn, ro) in itertools.product(DIVISORS, K_FLOOR.items(), RETURNS.items()):
        rule = {"divisor": dv}
        if kf:
            rule["k_floor"] = kf
        if ro:
            rule["return_offset"] = ro
        t = time.time()
        r = bench.score(rule)
        f = r["fairness"]
        out.append({"divisor": dv, "k_floor": kn, "returns": rn, "rule": r["rule"],
                    "brier_vs_fide_pct": r["brier_vs_fide_pct"], "seasons_better": r["seasons_better"],
                    "fair": f["passed"],
                    "groups": [{k: g[k] for k in ("attribute", "group", "fide_error_pp", "rule_error_pp", "change_pp")}
                               for g in f["groups"] if g["gated"]]})
        log(f"{len(out):2d} {rule} {r['brier_vs_fide_pct']:+.3f}% fair={f['passed']} ({time.time() - t:.1f}s)")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    build(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "data", "rules_grid.json"))
