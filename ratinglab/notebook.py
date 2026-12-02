"""The lab's memory.

* Run notebook (runs/<run>/notebook.jsonl): every experiment, its hypothesis,
  rule, result, and whether it passed the fairness gate. The agent re-reads it
  each step, so it never forgets what it tried and never pays twice for a
  duplicate rule.
* Lab lessons (lab/lessons.md): short, numbered lessons the agent writes at the
  end of a run. The next run starts by reading them, so knowledge carries over
  between runs.
* Event log (runs/<run>/events.jsonl): everything the harness did, for replay
  on the live site.
"""
import json
import os
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LESSONS = os.path.join(HERE, "lab", "lessons.md")


class Notebook:
    def __init__(self, run_dir):
        self.dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.path = os.path.join(run_dir, "notebook.jsonl")
        self.events_path = os.path.join(run_dir, "events.jsonl")
        self.entries = []
        if os.path.exists(self.path):
            with open(self.path) as f:
                self.entries = [json.loads(line) for line in f if line.strip()]

    def find(self, key):
        for e in self.entries:
            if e.get("key") == key:
                return e
        return None

    def add(self, entry):
        entry = {"id": len(self.entries) + 1, "time": time.strftime("%H:%M:%S"), **entry}
        self.entries.append(entry)
        with open(self.path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def log(self, kind, **payload):
        with open(self.events_path, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 2), "kind": kind, **payload}) + "\n")

    def summary(self):
        """Compact table the agent reads instead of raw logs."""
        if not self.entries:
            return "No experiments yet."
        lines = ["id | brier vs FIDE (search) | seasons better | fairness | rule | hypothesis"]
        for e in self.entries:
            r = e.get("result") or {}
            if e.get("status") != "ok":
                lines.append(f"{e['id']} | REJECTED: {e.get('error', '')[:90]} | - | - | "
                             f"{json.dumps(e.get('rule'))} | {e.get('hypothesis', '')[:80]}")
                continue
            fair = "pass" if r["fairness"]["passed"] else "FAIL (" + ", ".join(
                f"{f['group']} +{f['change_pp']}pp" for f in r["fairness"]["failures"][:3]) + ")"
            lines.append(f"{e['id']} | {r['brier_vs_fide_pct']:+.3f}% | {r['seasons_better']}/{r['seasons']} | "
                         f"{fair} | {json.dumps(e['rule'])} | {e.get('hypothesis', '')[:80]}")
        return "\n".join(lines)


def read_lessons():
    if os.path.exists(LESSONS):
        with open(LESSONS) as f:
            return f.read().strip()
    return ""


def append_lessons(run_id, lessons):
    os.makedirs(os.path.dirname(LESSONS), exist_ok=True)
    with open(LESSONS, "a") as f:
        f.write(f"\n## From run {run_id}\n")
        for line in lessons:
            f.write(f"- {line.strip()}\n")
