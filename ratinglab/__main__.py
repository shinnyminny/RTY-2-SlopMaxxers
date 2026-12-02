"""Command line for Rating Lab.

  python -m ratinglab run       --experiments 12 --diagnoses 5 --max-usd 5   # live agent (asks before spending)
  python -m ratinglab baseline  --run runs/<id>                               # random search, same budget
  python -m ratinglab holdout   --run runs/<id>                               # ONE-SHOT scoring on hidden seasons
  python -m ratinglab publish   --run runs/<id>                               # aggregates -> docs/data/ for the live page
  python -m ratinglab score     '{"divisor": 490}'                            # score one rule by hand
"""
import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env():
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(HERE, ".env"))
    except ImportError:
        pass


def cmd_run(a):
    from .agent import Lab
    client = None
    if a.backend == "claude-code":
        from .cc_backend import ClaudeCodeClient
        client = ClaudeCodeClient()
        print("Backend: local Claude Code CLI (claude -p, built-in tools disabled), billed to your Claude plan.")
    elif a.backend == "groq":
        from .oai_backend import OpenAICompatClient
        client = OpenAICompatClient()
        print(f"Backend: {client.base} model {client.model} (dollar cap uses ${client.price['input']}/"
              f"${client.price['output']} per M tokens; set OAI_PRICE_IN/OUT from the provider's price page).")
    elif not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. Put it in .env (see .env.example), or use --backend claude-code.")
    model_name = getattr(client, "model", None) or "Claude Opus 5.5"
    print(f"This run calls {model_name} and may spend real money: at most ${a.max_usd:.2f} "
          f"({a.experiments} experiments, {a.diagnoses} diagnoses). Stop it any time with Ctrl-C "
          f"or by creating a STOP file in the run folder.")
    if not a.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        sys.exit("Cancelled. Nothing was spent.")
    run_dir = a.run or os.path.join(HERE, "runs", time.strftime("run-%Y%m%d-%H%M%S"))
    lab = Lab(run_dir, experiments=a.experiments, diagnoses=a.diagnoses, max_usd=a.max_usd, client=client)
    try:
        out = lab.run()
    except KeyboardInterrupt:
        lab.nb.log("end", reason="stopped by a human (Ctrl-C)", usd=round(lab.budget.usd, 3))
        print(f"\nStopped. Spent about ${lab.budget.usd:.2f}. Notebook kept in {run_dir}")
        return
    with open(os.path.join(run_dir, "final.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nDone: {out['reason']}. ${out['usd']:.2f} spent, {out['experiments']} experiments. Folder: {run_dir}")


def cmd_baseline(a):
    from .baseline import random_search
    from .bench import Bench
    n = a.n
    if n is None:
        with open(os.path.join(a.run, "final.json")) as f:
            n = json.load(f)["experiments"]
    out = random_search(Bench(), n, seed=a.seed)
    with open(os.path.join(a.run, "baseline.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("best fair random rule:", out["best"])


def cmd_holdout(a):
    from .bench import Bench, run_holdout
    with open(os.path.join(a.run, "final.json")) as f:
        final = json.load(f)
    if not final.get("final"):
        sys.exit("This run has no accepted final pick; nothing to score.")
    entries = [{"name": "FIDE rules (control)", "who": "control", "rule": {}},
               {"name": "Stretched table only (divisor 490)", "who": "human baseline: Nipun Anand's table fix, age-blind part",
                "rule": {"divisor": 490}},
               {"name": f"Agent pick (experiment {final['final']['experiment_id']})", "who": "agent",
                "rule": final["final"]["rule"]}]
    bpath = os.path.join(a.run, "baseline.json")
    if os.path.exists(bpath):
        with open(bpath) as f:
            best = json.load(f)["best"]
        if best:
            entries.append({"name": "Random search pick (same budget)", "who": "random search", "rule": best["rule"]})
    out = run_holdout(Bench(), entries, os.path.join(a.run, "holdout.json"))
    for e in out:
        h = e["holdout"]
        print(f"{e['name']:44} {h['brier_vs_fide_pct']:+.3f}%  better {h['seasons_better']}/{h['seasons']}  fair={h['fairness']['passed']}")


def cmd_publish(a):
    """Copy the run's aggregate results (no game-level data) into docs/data/ for the static page."""
    run = os.path.abspath(a.run)
    name = os.path.basename(run)
    bundle = {"run": name}
    for fn in ("final.json", "baseline.json", "holdout.json"):
        p = os.path.join(run, fn)
        if os.path.exists(p):
            with open(p) as f:
                bundle[fn[:-5]] = json.load(f)
    with open(os.path.join(run, "notebook.jsonl")) as f:
        bundle["notebook"] = [json.loads(x) for x in f if x.strip()]
    with open(os.path.join(run, "events.jsonl")) as f:
        bundle["events"] = [json.loads(x) for x in f if x.strip()]
    dest = os.path.join(HERE, "docs", "data")
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, "run.json"), "w") as f:
        json.dump(bundle, f)
    lessons = os.path.join(HERE, "lab", "lessons.md")
    if os.path.exists(lessons):
        shutil.copy(lessons, os.path.join(dest, "lessons.md"))
    print("published", os.path.join(dest, "run.json"))


def cmd_score(a):
    from .bench import Bench
    r = Bench().score(json.loads(a.rule), diagnostics=a.diagnose)
    print(json.dumps({k: v for k, v in r.items() if k != "fairness"} | {"fairness_passed": r["fairness"]["passed"],
                     "fairness_failures": r["fairness"]["failures"]}, indent=1))


def cmd_models(a):
    from .oai_backend import list_models
    print("\n".join(list_models()))


def main():
    _env()
    p = argparse.ArgumentParser(prog="ratinglab")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--experiments", type=int, default=12)
    r.add_argument("--diagnoses", type=int, default=5)
    r.add_argument("--max-usd", type=float, default=5.0)
    r.add_argument("--run")
    r.add_argument("--yes", action="store_true", help="skip the spending confirmation")
    r.add_argument("--backend", choices=["api", "claude-code", "groq"], default="api")
    b = sub.add_parser("baseline")
    b.add_argument("--run", required=True)
    b.add_argument("--n", type=int)
    b.add_argument("--seed", type=int, default=7)
    h = sub.add_parser("holdout")
    h.add_argument("--run", required=True)
    pb = sub.add_parser("publish")
    pb.add_argument("--run", required=True)
    s = sub.add_parser("score")
    s.add_argument("rule")
    s.add_argument("--diagnose", action="store_true")
    sub.add_parser("models", help="list models on the OpenAI-compatible endpoint (Groq by default)")
    a = p.parse_args()
    {"run": cmd_run, "baseline": cmd_baseline, "holdout": cmd_holdout, "publish": cmd_publish,
     "score": cmd_score, "models": cmd_models}[a.cmd](a)


if __name__ == "__main__":
    main()
