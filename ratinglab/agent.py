"""The research agent: Claude in a loop with tools, memory, budgets and guardrails.

Loop: read notebook + lessons -> diagnose where ratings miss -> state a
hypothesis -> write a rule -> the harness validates it, replays 1.5M games,
audits fairness, records it -> reflect -> repeat -> submit a final rule with a
write-up -> the harness checks every number in the write-up against the
notebook and sends it back if anything is invented.

The agent never sees the holdout seasons. The harness, not the agent, runs the
one-shot holdout afterwards.
"""
import json
import os
import time

import anthropic

from . import guard
from .bench import FAIR_TOL_PP, SEARCH, Bench, season_label
from .notebook import Notebook, append_lessons, read_lessons
from .rules import RuleError, __doc__ as RULE_DOC, canonical, validate

MODEL = "claude-opus-5-5"
PRICE = {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0}  # $/M tokens, Opus 5.5

SYSTEM = f"""You are a rating-systems researcher. Your job: find a change to FIDE's chess rating rules that predicts game results better than FIDE's current rules, WITHOUT treating players differently by who they are.

Why it matters: FIDE ratings decide seeding, titles, prize money and team selection for about a million players. Known problems: the expected-score table overstates rating gaps, fast-improving players are underrated, and players returning from long breaks are mis-rated. The best published fixes use AGE (junior bonuses, age-based return penalties). You may not: your rules must be age-blind, sex-blind and nationality-blind. The open question is whether results, rating level and time away alone can fix the same problems.

How you work:
- You test rules on a replay of 1,510,378 real classical games (TWIC, 2014-2026; data from Nipun Anand's research, used with permission). Each prediction is made before the game is played. Search seasons: {season_label(SEARCH[0])} to {season_label(SEARCH[-1])}. The last three seasons are a locked holdout you will never see; the harness scores your final pick on them once, after you finish. So do not overfit: prefer simple rules that help in most seasons.
- Score: Brier score vs FIDE's rules, in percent (negative = better). Also how many of the 8 search seasons improve.
- Fairness gate: for every age group, sex and large federation, calibration error (mean score minus expected, percentage points) may not get worse than under FIDE by more than {FAIR_TOL_PP} pp. A rule that fails the gate cannot be your final pick, however accurate.
- Use `diagnose` to see where a rule's predictions still miss (by rating band, rating gap, time away, recent form, FIDE K). Reason from that evidence; don't grid-search blindly. Each experiment and diagnosis uses budget.

Rule language (JSON):
{RULE_DOC}

Honesty rules (enforced by code, not just asked):
- Only quote numbers that appear in your notebook. If unsure, say so.
- Never say FIDE adopted, approved or endorsed anything. Don't claim proof or certainty.
- Don't speculate about holdout results; you haven't seen them.

Before each experiment, state one hypothesis in a sentence. When you are done or the budget runs out, call submit_final with the experiment id you recommend (it must have passed the fairness gate), a short plain-English report (under 250 words: what you found, the evidence, what you're unsure about), and 2-4 lessons for future runs."""

TOOLS = [
    {"name": "read_notebook",
     "description": "Read every experiment run so far in this lab run (id, score vs FIDE, seasons better, fairness result, rule, hypothesis), plus lessons saved by earlier runs.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "diagnose",
     "description": "Replay a rule on the search seasons and show where its predictions still miss: mean score minus expected (percentage points) per bucket of rating band, rating gap, time away, recent form and FIDE K, next to FIDE's. Positive = those players score more than predicted (underrated). Uses 1 diagnosis from the budget. Pass {} to diagnose FIDE's current rules.",
     "input_schema": {"type": "object", "properties": {"rule": {"type": "object", "description": "Rule JSON in the rule language."}},
                      "required": ["rule"]}},
    {"name": "run_experiment",
     "description": "Test one rule on the search seasons. The harness validates it (protected attributes are rejected), replays 1.5M games, scores it against FIDE per season, runs the fairness gate and records it in the notebook. Duplicates of a rule already tested are returned from the notebook free of charge. Uses 1 experiment from the budget.",
     "input_schema": {"type": "object", "properties": {
         "hypothesis": {"type": "string", "description": "One sentence: what you expect and why, based on evidence."},
         "rule": {"type": "object", "description": "Rule JSON in the rule language."}},
         "required": ["hypothesis", "rule"]}},
    {"name": "submit_final",
     "description": "Finish the run: recommend one experiment (must have passed the fairness gate) with a short report and lessons for future runs. The report is checked: every decimal or percentage must come from the notebook. If it fails, you'll get the reasons and must fix it.",
     "input_schema": {"type": "object", "properties": {
         "experiment_id": {"type": "integer"},
         "report": {"type": "string"},
         "lessons": {"type": "array", "items": {"type": "string"}}},
         "required": ["experiment_id", "report", "lessons"]}},
]


class Budget:
    def __init__(self, experiments, diagnoses, max_usd, price=None):
        self.price = price or PRICE
        self.experiments, self.diagnoses, self.max_usd = experiments, diagnoses, max_usd
        self.used_exp = self.used_diag = 0
        self.usd = 0.0
        self.tokens = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}

    def add_usage(self, u):
        t = {"input": u.input_tokens or 0, "output": u.output_tokens or 0,
             "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
             "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0}
        for k, v in t.items():
            self.tokens[k] += v
            self.usd += v * self.price[k] / 1e6

    def status(self):
        return (f"Budget left: {self.experiments - self.used_exp} experiments, "
                f"{self.diagnoses - self.used_diag} diagnoses, ${self.max_usd - self.usd:.2f} of ${self.max_usd:.2f}.")


def _short(res):
    """What the agent sees from an experiment: no raw group dumps, just what it needs."""
    f = res["fairness"]
    return {"brier_vs_fide_pct": res["brier_vs_fide_pct"], "seasons_better": f"{res['seasons_better']}/{res['seasons']}",
            "by_season": {r["season"]: r["brier_vs_fide_pct"] for r in res["by_season"]},
            "fairness_passed": f["passed"],
            "fairness_failures": [f"{x['attribute']}={x['group']}: error {x['fide_error_pp']} -> {x['rule_error_pp']} pp"
                                  for x in f["failures"]],
            "worst_group_error_pp": f["worst_group"]}


class Lab:
    def __init__(self, run_dir, experiments=12, diagnoses=5, max_usd=5.0, bench=None, client=None, log=print):
        self.nb = Notebook(run_dir)
        self.run_id = os.path.basename(run_dir.rstrip("/"))
        self.budget = Budget(experiments, diagnoses, max_usd, price=getattr(client, "price", None))
        self.model = getattr(client, "model", None) or MODEL
        self.bench = bench or Bench()
        self.client = client
        self.log = log
        self.final = None
        self.stop_file = os.path.join(run_dir, "STOP")
        self.seen_numbers = set()  # numbers the agent was shown by diagnose; quotable in the report
        self.diag_values = set()   # signed calibration misses, for the direction check
        self.pick_warned = False

    # ---------------- tools ----------------
    def t_read_notebook(self, _):
        lessons = read_lessons()
        return (self.nb.summary() + ("\n\nLessons from earlier runs:\n" + lessons if lessons else "")
                + "\n\n" + self.budget.status())

    def t_diagnose(self, inp):
        if self.budget.used_diag >= self.budget.diagnoses:
            return {"error": "No diagnoses left in the budget."}
        try:
            rule = validate(inp.get("rule", {}))
        except RuleError as e:
            return {"error": f"Rule rejected: {e}"}
        self.budget.used_diag += 1
        res = self.bench.score(rule, diagnostics=True)
        rows = [{"dim": r["dimension"], "bucket": r["bucket"], "n": r["player_games"],
                 "fide_miss_pp": r["fide_miss_pp"], "rule_miss_pp": r["rule_miss_pp"]} for r in res["diagnostics"]]
        self.nb.log("diagnose", rule=rule, rows=rows)
        for r in rows:
            self.seen_numbers.update(x for x in (r["n"], r["fide_miss_pp"], r["rule_miss_pp"]) if x is not None)
            self.diag_values.update(x for x in (r["fide_miss_pp"], r["rule_miss_pp"]) if x)
        lines = [f"{r['dim']} {r['bucket']}: FIDE {r['fide_miss_pp']:+.2f} -> rule {r['rule_miss_pp']:+.2f} pp (n={r['n']:,})"
                 for r in rows if r["dim"] != "rating gap"]
        return {"rule": rule, "misses": lines,
                "note": "score minus expected, percentage points; positive = underrated. Rating-gap buckets are ~0 by construction.",
                "budget": self.budget.status()}

    def t_run_experiment(self, inp):
        hyp = str(inp.get("hypothesis", "")).strip()
        raw = inp.get("rule", {})
        try:
            rule = validate(raw)
        except RuleError as e:
            entry = self.nb.add({"hypothesis": hyp, "rule": raw, "status": "rejected", "error": str(e)})
            self.nb.log("rejected", id=entry["id"], rule=raw, error=str(e))
            return {"rejected": str(e), "note": "Rejected rules don't use budget."}
        key = canonical(rule)
        if key == "{}":
            return {"note": "{} is FIDE's current rule, the control. Every score you get is already relative to it "
                            "(0% by definition), so no experiment was used."}
        dup = self.nb.find(key)
        if dup:
            self.nb.log("duplicate", of=dup["id"], rule=rule)
            return {"duplicate_of": dup["id"], "result": _short(dup["result"]), "note": "Already tested; no budget used."}
        if self.budget.used_exp >= self.budget.experiments:
            return {"error": "No experiments left. Call submit_final now."}
        self.budget.used_exp += 1
        res = self.bench.score(rule)
        entry = self.nb.add({"hypothesis": hyp, "rule": rule, "key": key, "status": "ok",
                             "result": {k: v for k, v in res.items() if k not in ("rule", "key")}})
        self.nb.log("experiment", id=entry["id"], hypothesis=hyp, rule=rule, result=_short(res))
        return {"experiment_id": entry["id"], **_short(res), "budget": self.budget.status()}

    def t_submit_final(self, inp):
        eid = inp.get("experiment_id")
        report = str(inp.get("report", ""))
        lessons = [str(x) for x in inp.get("lessons", [])][:4]
        ok = [e for e in self.nb.entries if e["status"] == "ok"]
        problems = guard.check_report(report, ok, eid, self.seen_numbers, self.diag_values)
        chosen = next((e for e in ok if e["id"] == eid), None)
        if chosen and not chosen["result"]["fairness"]["passed"]:
            problems.append(f"Experiment {eid} failed the fairness gate; it can't be recommended.")
        fair_ok = [e for e in ok if e["result"]["fairness"]["passed"]]
        best = min(fair_ok, key=lambda e: e["result"]["brier_vs_fide_pct"]) if fair_ok else None
        if (chosen and best and not self.pick_warned and best["id"] != eid and
                best["result"]["brier_vs_fide_pct"] < chosen["result"]["brier_vs_fide_pct"] - 0.02):
            self.pick_warned = True  # reflection check: asked once, the agent may keep its pick with a reason
            problems.append(f"Reflection: experiment {best['id']} scored better on the search seasons "
                            f"({best['result']['brier_vs_fide_pct']}%) and also passed fairness. Either pick it, "
                            "or keep your pick and say in the report why you expect yours to generalise better.")
        if chosen and chosen["result"]["brier_vs_fide_pct"] >= 0 and "no improvement" not in report.lower():
            problems.append("Your pick doesn't beat FIDE on the search seasons. Either pick a rule that does, "
                            "or say plainly in the report that you found no improvement.")
        self.nb.log("submit", experiment_id=eid, report=report, lessons=lessons, problems=problems)
        if problems:
            return {"accepted": False, "problems": problems, "note": "Fix these and call submit_final again."}
        self.final = {"experiment_id": eid, "rule": chosen["rule"], "report": report, "lessons": lessons,
                      "search": chosen["result"]}
        append_lessons(self.run_id, lessons)
        return {"accepted": True}

    # ---------------- loop ----------------
    def _call(self, messages):
        if hasattr(self.client, "price") or hasattr(self.client, "n"):  # non-Anthropic transports
            resp = self.client.beta.messages.create(model=self.model, max_tokens=8000, system=SYSTEM,
                                                    tools=TOOLS, messages=messages)
            self.budget.add_usage(resp.usage)
            return resp
        resp = self.client.beta.messages.create(
            model=MODEL, max_tokens=16000, system=SYSTEM, tools=TOOLS, messages=messages,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": "high"},
            cache_control={"type": "ephemeral"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        self.budget.add_usage(resp.usage)
        return resp

    def run(self, max_turns=60):
        self.client = self.client or anthropic.Anthropic()
        tools = {"read_notebook": self.t_read_notebook, "diagnose": self.t_diagnose,
                 "run_experiment": self.t_run_experiment, "submit_final": self.t_submit_final}
        # resume: the notebook is durable memory, so a crashed or stopped run picks up where it left off
        done = sum(1 for e in self.nb.entries if e.get("status") == "ok")
        self.budget.used_exp = min(done, self.budget.experiments)
        if done:
            opening = (f"Resuming a research run after an interruption: {done} experiments are already in the "
                       f"notebook. {self.budget.status()} Read the notebook first and build on it.")
            self.nb.log("resume", experiments_done=done)
        else:
            opening = f"Start a research run. {self.budget.status()} Begin by reading the notebook."
        messages = [{"role": "user", "content": opening}]
        self.nb.log("start", model=self.model, budget=self.budget.status())
        stop_reason = "turn limit"
        failures = 0
        for turn in range(max_turns):
            if os.path.exists(self.stop_file):
                stop_reason = "stopped by a human (STOP file)"
                break
            if self.budget.usd >= self.budget.max_usd:
                stop_reason = f"dollar cap reached (${self.budget.usd:.2f})"
                break
            try:
                resp = self._call(messages)
                failures = 0
            except (RuntimeError, anthropic.APIConnectionError, anthropic.APIStatusError) as e:
                failures += 1
                self.nb.log("model_error", error=str(e)[:300])
                self.log(f"[harness] model API error ({failures}/3): {str(e)[:200]}")
                if failures >= 3:
                    stop_reason = "model API kept failing; notebook saved, rerun with --run to resume"
                    break
                time.sleep(10)
                continue
            if resp.stop_reason == "refusal":
                stop_reason = "model declined"
                self.nb.log("refusal", details=str(getattr(resp, "stop_details", "")))
                break
            messages.append({"role": "assistant", "content": resp.content})
            for b in resp.content:
                if b.type == "text" and b.text.strip():
                    self.nb.log("say", text=b.text)
                    self.log(f"\n[agent] {b.text.strip()}")
                elif b.type == "thinking" and getattr(b, "thinking", ""):
                    self.nb.log("think", text=b.thinking)
            calls = [b for b in resp.content if b.type == "tool_use"]
            if not calls:
                if self.final:
                    stop_reason = "finished"
                    break
                messages.append({"role": "user", "content": "Continue. When you're done, call submit_final."})
                continue
            results = []
            for c in calls:
                self.log(f"[tool] {c.name} {json.dumps(c.input)[:200]}")
                fn = tools.get(c.name)
                inp = c.input if isinstance(c.input, dict) else {}
                try:
                    out = fn(inp) if fn else {"error": f"unknown tool {c.name}"}
                    is_err = False
                except Exception as e:  # tool failures go back to the model, not up the stack
                    out, is_err = {"error": f"{type(e).__name__}: {e}"}, True
                txt = out if isinstance(out, str) else json.dumps(out)
                self.log(f"[result] {txt[:300]}")
                results.append({"type": "tool_result", "tool_use_id": c.id, "content": txt, "is_error": is_err})
            messages.append({"role": "user", "content": results})
            if self.final:
                stop_reason = "finished"
                break
            if self.budget.used_exp >= self.budget.experiments and not self.final:
                messages[-1]["content"].append({"type": "text", "text": "Experiment budget used up. Call submit_final now."})
        self.nb.log("end", reason=stop_reason, usd=round(self.budget.usd, 3), tokens=self.budget.tokens)
        return {"reason": stop_reason, "model": self.model, "final": self.final, "usd": round(self.budget.usd, 3),
                "tokens": self.budget.tokens, "experiments": self.budget.used_exp}
