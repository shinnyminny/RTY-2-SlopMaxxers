"""Honesty guardrails for the agent's written output.

check_report() rejects a final write-up that:
  * quotes a decimal or percentage that no experiment produced (invented numbers),
  * claims a rating body adopted or endorsed anything,
  * overclaims certainty ("proves", "guarantees"),
  * cites an experiment id that doesn't exist,
  * mentions holdout results (the agent never saw them, so it can't know them).
The agent gets the reasons back and must revise. That is the self-check loop.
"""
import re

BANNED = [
    (r"\bFIDE\s+(has\s+|have\s+)?(adopted|approved|endorsed|accepted|uses|implemented)", "says FIDE adopted or endorsed something; it hasn't"),
    (r"\b(prove[sn]?|proof|guarantee[sd]?|certainly|definitely)\b", "overclaims certainty; say what the data shows and how sure you are"),
    (r"\bholdout\b.*\b(result|score|brier|improv)", "talks about holdout results, which you have not seen"),
]
NUM = re.compile(r"(?<![\w.])[-+−]?\d+(?:\.\d+)?%?")


def allowed_numbers(notebook):
    vals = set()

    def add(v):
        if isinstance(v, bool):
            return
        if isinstance(v, (int, float)):
            vals.add(round(abs(float(v)), 4))
        elif isinstance(v, dict):
            for x in v.values():
                add(x)
        elif isinstance(v, list):
            for x in v:
                add(x)
    for e in notebook:
        add(e.get("rule", {}))
        add(e.get("result", {}))
        add(e.get("id"))
    return vals


def _matches(x, vals):
    for v in vals:
        tol = max(0.0051, abs(v) * 0.005)
        if abs(x - v) <= tol:
            return True
    return False


def check_report(report, notebook, chosen_id, extra_numbers=()):
    problems = []
    ids = {e["id"] for e in notebook}
    if chosen_id not in ids:
        problems.append(f"experiment {chosen_id} does not exist")
    for pat, why in BANNED:
        if re.search(pat, report, flags=re.I):
            problems.append(f"Report {why}.")
    for m in re.finditer(r"\b(?:experiment|exp|#)\s*(\d+)", report, flags=re.I):
        if int(m.group(1)) not in ids:
            problems.append(f"Report cites experiment {m.group(1)}, which doesn't exist.")
    vals = allowed_numbers(notebook) | {round(abs(float(x)), 4) for x in extra_numbers}
    bad = []
    for m in NUM.finditer(report):
        tok = m.group(0)
        raw = tok.replace("−", "-").rstrip("%").lstrip("+-")
        x = float(raw)
        is_claim = "." in raw or tok.endswith("%")
        if not is_claim:
            continue  # whole numbers: years, counts, rule settings are checked loosely
        if not _matches(x, vals):
            bad.append(tok)
    if bad:
        problems.append("Report quotes numbers no experiment produced: " + ", ".join(sorted(set(bad))[:8])
                        + ". Only quote numbers from the notebook, or say you're unsure.")
    return problems
