"""Harness tests that run anywhere (synthetic data, scripted model). No API key, no private data."""
import json
import os
import random
from types import SimpleNamespace as NS

import pytest

from ratinglab import guard
from ratinglab.agent import Lab
from ratinglab.bench import HOLDOUT, Bench, HoldoutLocked, run_holdout
from ratinglab.data import Data
from ratinglab.rules import RuleError, canonical, validate


def synthetic(n_players=60, months=150, seed=1):
    """Small fake world: seasons 2014-2025, protected labels assigned at random."""
    rng = random.Random(seed)
    strength = [rng.gauss(2000, 200) for _ in range(n_players)]
    games, prot = [], []
    start = 2014 * 12 + 9  # Oct 2014
    for m in range(months):
        mi = start + m
        y, mo = divmod(mi, 12)
        season = y if mo + 1 >= 10 else y - 1
        for _ in range(40):
            w, b = rng.sample(range(n_players), 2)
            we, be = int(strength[w]), int(strength[b])
            p = 1 / (1 + 10 ** (-(we - be + rng.gauss(0, 60)) / 400))
            s = 1.0 if rng.random() < p * 0.8 else (0.5 if rng.random() < 0.4 else 0.0)
            games.append((mi, season, w, b, we, be, s, rng.choice([1, 2, 14, 30, 60]), 1, 20, 20))
            prot.append((rng.choice([0, 1, 2]), rng.choice([0, 1, 2])))
    sex = [rng.choice(["M", "F"]) for _ in range(n_players)]
    fed = [rng.choice(["IND", "GER", "USA"]) for _ in range(n_players)]
    return Data(games, prot, list(range(n_players)), sex, fed)


@pytest.fixture(scope="module")
def bench():
    import ratinglab.bench as b
    b.FAIR_MIN_N = 100
    return Bench(synthetic())


# ---------- rule language guardrail ----------

@pytest.mark.parametrize("bad", [{"age_bonus": 50}, {"junior_k": 40}, {"federation_offset": {"IND": 30}},
                                 {"sex": "F"}, {"k_by_birth_year": 1}, {"title_bonus": 10}])
def test_protected_attributes_rejected(bad):
    with pytest.raises(RuleError, match="protected attribute"):
        validate(bad)


def test_out_of_range_and_unknown_rejected():
    for bad in ({"divisor": 50}, {"divisor": "400"}, {"momentum": True}, {"k_floor": {"below": 2000}},
                {"return_offset": {"1-2y": 999}}, {"magic": 1}):
        with pytest.raises(RuleError):
            validate(bad)


def test_equivalent_rules_share_a_key():
    assert canonical({"divisor": 400}) == canonical({}) == "{}"
    assert canonical({"band_divisor": {"split": 2000, "low": 480, "high": 480}}) == canonical({"divisor": 480})
    assert canonical({"return_offset": {"1-2y": 0}, "momentum": 0}) == "{}"


# ---------- bench ----------

def test_control_is_exactly_fide(bench):
    r = bench.score({})
    assert r["brier_vs_fide_pct"] == 0 and r["fairness"]["passed"]


def test_holdout_locked_for_normal_scoring(bench):
    with pytest.raises(HoldoutLocked):
        bench.score({"divisor": 450}, seasons=HOLDOUT)


def test_holdout_is_one_shot(bench, tmp_path):
    p = tmp_path / "holdout.json"
    run_holdout(bench, [{"name": "c", "rule": {}}], str(p))
    with pytest.raises(HoldoutLocked):
        run_holdout(bench, [{"name": "c", "rule": {}}], str(p))


def test_fairness_gate_catches_a_rule_that_hurts_returners(bench):
    # a huge penalty on returning players miscalibrates whoever returns most often
    r = bench.score({"return_offset": {"1-2y": -250, "2-4y": -250, "4y+": -250}})
    assert r["fairness"]["groups"], "audit must report groups"
    assert any(g["change_pp"] > 0 for g in r["fairness"]["groups"])


# ---------- bias: counterfactual invariance ----------

def test_predictions_do_not_depend_on_protected_traits(bench):
    """Shuffle every player's age group, sex and federation: scores must not change at all."""
    d = bench.d
    rng = random.Random(3)
    shuffled = Data(d.games, [(rng.choice([0, 1, 2, None]), rng.choice([0, 1, 2, None])) for _ in d.protected],
                    d.player_ids, rng.sample(d.player_sex, len(d.player_sex)),
                    rng.sample(d.player_fed, len(d.player_fed)))
    b2 = Bench(shuffled)
    for rule in ({}, {"divisor": 470}, {"k_floor": {"below": 2000, "k": 30}},
                 {"form_k": {"threshold": 0.5, "mult": 1.5}, "momentum": 5},
                 {"return_offset": {"1-2y": 30, "4y+": -60}}):
        a, b = bench.score(rule), b2.score(rule)
        assert a["brier"] == b["brier"] and a["by_season"] == b["by_season"]


# ---------- honesty guardrail ----------

NB = [{"id": 1, "rule": {"divisor": 490}, "result": {"brier_vs_fide_pct": -1.344, "seasons_better": 8}}]


def test_report_with_real_numbers_passes():
    assert guard.check_report("Experiment 1 improved Brier by 1.344% in 8 of 8 seasons.", NB, 1) == []


def test_report_with_invented_number_fails():
    probs = guard.check_report("This cuts error by 4.7% and is a big win.", NB, 1)
    assert any("4.7%" in p for p in probs)


def test_report_claiming_adoption_or_proof_fails():
    assert guard.check_report("FIDE adopted this rule.", NB, 1)
    assert guard.check_report("This proves the table is wrong.", NB, 1)
    assert guard.check_report("Experiment 9 was best.", NB, 1)


# ---------- the loop, driven by a scripted model ----------

def _msg(*blocks, stop="tool_use"):
    return NS(content=list(blocks), stop_reason=stop,
              usage=NS(input_tokens=1000, output_tokens=200, cache_read_input_tokens=0, cache_creation_input_tokens=0))


def _tool(i, name, inp):
    return NS(type="tool_use", id=f"t{i}", name=name, input=inp)


class ScriptedClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return self.script.pop(0)


def test_agent_loop_end_to_end(bench, tmp_path, monkeypatch):
    monkeypatch.setattr("ratinglab.notebook.LESSONS", str(tmp_path / "lessons.md"))
    script = [
        _msg(_tool(1, "read_notebook", {})),
        _msg(_tool(2, "run_experiment", {"hypothesis": "protected", "rule": {"age_bonus": 40}})),
        _msg(_tool(3, "run_experiment", {"hypothesis": "stretch table", "rule": {"divisor": 460}})),
        _msg(_tool(4, "run_experiment", {"hypothesis": "same again", "rule": {"divisor": 460, "momentum": 0}})),
        _msg(_tool(5, "submit_final", {"experiment_id": 2, "report": "It improves by 9.99%.", "lessons": ["x"]})),
    ]
    res2 = bench.score({"divisor": 460})["brier_vs_fide_pct"]
    honest = (f"Experiment 2 changed Brier by {res2}% on the search seasons; I'm unsure it generalises."
              if res2 < 0 else "No improvement found; experiment 2 was closest.")
    script.append(_msg(_tool(6, "submit_final", {"experiment_id": 2, "report": honest, "lessons": ["stretching helps"]})))
    client = ScriptedClient(script)
    lab = Lab(str(tmp_path / "run"), experiments=3, diagnoses=1, max_usd=1, bench=bench, client=client, log=lambda *_: None)
    out = lab.run()
    assert out["reason"] == "finished"
    nb = lab.nb.entries
    assert nb[0]["status"] == "rejected" and "protected" in nb[0]["error"]   # guardrail fired
    assert lab.budget.used_exp == 1                                          # rejected + duplicate were free
    events = [json.loads(x)["kind"] for x in open(tmp_path / "run" / "events.jsonl")]
    assert "duplicate" in events
    submits = [json.loads(x) for x in open(tmp_path / "run" / "events.jsonl") if '"submit"' in x]
    assert submits[0]["problems"] and not submits[1]["problems"]             # invented number bounced, then fixed
    assert out["final"]["experiment_id"] == 2
    assert os.path.exists(tmp_path / "lessons.md")                            # memory written for next run


def test_claude_code_backend_parses_cli_output(monkeypatch):
    from ratinglab import cc_backend
    from ratinglab.agent import SYSTEM, TOOLS
    seen = {}

    def fake_run(cmd, input, capture_output, text, timeout):
        seen["cmd"], seen["input"] = cmd, input
        out = {"is_error": False, "structured_output": {"say": "Testing the table.", "tool": "run_experiment",
               "input": {"hypothesis": "h", "rule": {"divisor": 480}}}, "usage": {"input_tokens": 10, "output_tokens": 5}}
        return NS(stdout=json.dumps(out), stderr="", returncode=0)

    monkeypatch.setattr(cc_backend.subprocess, "run", fake_run)
    c = cc_backend.ClaudeCodeClient()
    r = c.beta.messages.create(model="m", system=SYSTEM, tools=TOOLS,
                               messages=[{"role": "user", "content": "start"}])
    assert r.stop_reason == "tool_use" and r.content[1].name == "run_experiment"
    assert r.content[1].input["rule"] == {"divisor": 480}
    assert seen["cmd"][seen["cmd"].index("--tools") + 1] == ""          # built-in tools disabled
    assert "start" in seen["input"]


def test_openai_compat_backend_round_trip(bench, tmp_path, monkeypatch):
    """Groq/OpenAI-style transport: tool calls in, tool results back, same harness and guardrails."""
    from ratinglab import oai_backend
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setenv("OAI_MODEL", "test-model")
    monkeypatch.setattr("ratinglab.notebook.LESSONS", str(tmp_path / "lessons.md"))
    replies = [
        {"tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_experiment",
          "arguments": json.dumps({"hypothesis": "wider table", "rule": {"divisor": 470}})}}]},
        {"tool_calls": [{"id": "c2", "type": "function", "function": {"name": "submit_final",
          "arguments": json.dumps({"experiment_id": 1, "report": "No improvement claims beyond experiment 1; unsure.",
                                   "lessons": ["l"]})}}]},
    ]
    sent = []

    def fake_post(self, body):
        sent.append(body)
        return {"choices": [{"message": {"content": "thinking aloud", **replies.pop(0)}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20}, "model": "test-model"}

    monkeypatch.setattr(oai_backend.OpenAICompatClient, "_post", fake_post)
    client = oai_backend.OpenAICompatClient()
    lab = Lab(str(tmp_path / "r"), experiments=2, diagnoses=1, max_usd=1, bench=bench, client=client, log=lambda *_: None)
    out = lab.run()
    assert out["model"] == "test-model" and lab.nb.entries[0]["rule"] == {"divisor": 470}
    second = sent[1]["messages"]
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "c1"     # result went back correctly
    assert second[-2]["tool_calls"][0]["function"]["name"] == "run_experiment"
    assert sent[0]["tools"][0]["function"]["name"] == "read_notebook"


def test_meaning_checks_catch_units_and_direction():
    nb = [{"id": 1, "rule": {"divisor": 500}, "result": {"brier_vs_fide_pct": -1.367, "seasons_better": 8,
                                                         "by_season": []}}]
    # the exact two misreadings from the recorded run
    p = guard.check_report("Experiment 1 reduced the Brier score by 1.367 percentage points.", nb, 1)
    assert any("Units" in x for x in p)
    p = guard.check_report("Experiment 1 leaves over-rating of <1800 (+2.11 pp).", nb, 1, {2.11}, {2.11, 3.78})
    assert any("Direction" in x for x in p)
    ok = guard.check_report("Experiment 1 cut Brier by 1.367%; the <1800 band is still under-rated (+2.11 pp).",
                            nb, 1, {2.11}, {2.11})
    assert ok == []
