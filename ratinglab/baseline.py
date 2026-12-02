"""Random search with the same experiment budget as the agent.

Answers the judge's question "why an agent and not a for-loop?": both get N
experiments on the same search seasons and the same fairness gate; the
holdout decides which pick generalises.
"""
import random

from .rules import validate


def random_rule(rng):
    rule = {}
    fields = rng.sample(["divisor", "band_divisor", "return_offset", "k_floor", "form_k", "momentum"],
                        k=rng.randint(1, 3))
    for f in fields:
        if f == "divisor":
            rule[f] = rng.randrange(300, 701, 10)
        elif f == "band_divisor":
            rule[f] = {"split": rng.randrange(1400, 2601, 100), "low": rng.randrange(300, 701, 10),
                       "high": rng.randrange(300, 701, 10)}
        elif f == "return_offset":
            rule[f] = {k: rng.randrange(-200, 201, 10) for k in ("1-2y", "2-4y", "4y+")}
        elif f == "k_floor":
            rule[f] = {"below": rng.randrange(1200, 2401, 100), "k": rng.choice([15, 20, 25, 30, 40])}
        elif f == "form_k":
            rule[f] = {"threshold": round(rng.uniform(0.2, 3.0), 1), "mult": round(rng.uniform(1.1, 2.5), 1)}
        else:
            rule[f] = rng.randrange(1, 41)
    return validate(rule)


def random_search(bench, n, seed=7, log=print):
    rng = random.Random(seed)
    tried, seen = [], set()
    while len(tried) < n:
        rule = random_rule(rng)
        key = str(sorted(rule.items()))
        if key in seen:
            continue
        seen.add(key)
        res = bench.score(rule)
        tried.append({"rule": res["rule"], "brier_vs_fide_pct": res["brier_vs_fide_pct"],
                      "seasons_better": res["seasons_better"], "fair": res["fairness"]["passed"]})
        log(f"[random {len(tried)}/{n}] {res['brier_vs_fide_pct']:+.3f}% fair={res['fairness']['passed']} {rule}")
    fair = [t for t in tried if t["fair"]]
    best = min(fair, key=lambda t: t["brier_vs_fide_pct"]) if fair else None
    return {"seed": seed, "n": n, "tried": tried, "best": best}
