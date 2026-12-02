"""Agent vs random search, more than once.

One agent run against one random seed proves nothing. This runs the agent K
times (sequentially, so each run reads the lessons the previous one left:
that is the cross-run memory at work) and random search with S seeds, all
with the same experiment budget and the same fairness gate, then scores
every pick ONCE on the hidden seasons and writes a summary.

  python -m ratinglab.study agents --k 3      # needs a model backend (asks before spending)
  python -m ratinglab.study random --seeds 5
  python -m ratinglab.study summary           # -> docs/data/study.json
"""
import argparse
import glob
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY = os.path.join(HERE, "runs", "study")
BUDGET = 12


def agents(k, backend):
    from .agent import Lab
    from .bench import Bench, run_holdout
    if backend == "groq":
        from .oai_backend import OpenAICompatClient as C
        make = C
    else:
        make = lambda: None  # noqa: E731  (Anthropic SDK default)
    bench = Bench()
    for i in range(1, k + 1):
        d = os.path.join(STUDY, f"agent-{i}")
        if os.path.exists(os.path.join(d, "holdout.json")):
            continue
        lab = Lab(d, experiments=BUDGET, diagnoses=5, max_usd=3, bench=bench, client=make())
        out = lab.run()
        with open(os.path.join(d, "final.json"), "w") as f:
            json.dump(out, f, indent=1)
        print(f"agent-{i}: {out['reason']}, {out['experiments']} experiments", flush=True)
        if out.get("final"):
            run_holdout(bench, [{"name": f"agent run {i}", "who": "agent", "rule": out["final"]["rule"],
                                 "search": out["final"]["search"]["brier_vs_fide_pct"]}],
                        os.path.join(d, "holdout.json"))


def randoms(seeds):
    from .baseline import random_search
    from .bench import Bench, run_holdout
    bench = Bench()
    for s in range(1, seeds + 1):
        d = os.path.join(STUDY, f"random-{s}")
        if os.path.exists(os.path.join(d, "holdout.json")):
            continue
        os.makedirs(d, exist_ok=True)
        out = random_search(bench, BUDGET, seed=s, log=lambda *_: None)
        with open(os.path.join(d, "baseline.json"), "w") as f:
            json.dump(out, f, indent=1)
        b = out["best"]
        print(f"random-{s}: best fair {b['brier_vs_fide_pct'] if b else None}", flush=True)
        if b:
            run_holdout(bench, [{"name": f"random seed {s}", "who": "random search", "rule": b["rule"],
                                 "search": b["brier_vs_fide_pct"]}], os.path.join(d, "holdout.json"))


def summary():
    rows = []
    for p in sorted(glob.glob(os.path.join(STUDY, "*", "holdout.json"))):
        for e in json.load(open(p)):
            rows.append({"name": e["name"], "who": e["who"], "rule": e["rule"], "search_pct": e.get("search"),
                         "holdout_pct": e["holdout"]["brier_vs_fide_pct"],
                         "seasons_better": e["holdout"]["seasons_better"], "fair": e["holdout"]["fairness"]["passed"]})
    out = {"budget": BUDGET, "rows": rows, "groups": {}}
    for who in ("agent", "random search"):
        xs = [r["holdout_pct"] for r in rows if r["who"] == who]
        if xs:
            out["groups"][who] = {"n": len(xs), "mean": round(st.mean(xs), 3), "best": min(xs), "worst": max(xs),
                                  "all_fair": all(r["fair"] for r in rows if r["who"] == who),
                                  "fair_n": sum(1 for r in rows if r["who"] == who and r["fair"])}
    dest = os.path.join(HERE, "docs", "data", "study.json")
    with open(dest, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["groups"], indent=1))


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(HERE, ".env"))
    except ImportError:
        pass
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["agents", "random", "summary"])
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--backend", default="groq")
    p.add_argument("--yes", action="store_true")
    a = p.parse_args()
    if a.what == "agents":
        if not a.yes and input(f"Run the agent {a.k} times (each capped at $3)? [y/N] ").strip().lower() != "y":
            sys.exit("Cancelled.")
        agents(a.k, a.backend)
    elif a.what == "random":
        randoms(a.seeds)
    else:
        summary()
