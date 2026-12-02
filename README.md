# Rating Lab · SlopMaxxer's · RTY Buildathon #2

`roadtoycmu`

**Live link:** https://rating-lab-slopmaxxers.vercel.app/ (results, try-a-rule sliders, and a replay of the recorded agent run)
**Demo video:** _to be added before 7:00 PM_
**Track:** 02 Research
**Team:** SlopMaxxer's · Aditya Sharma, Ayush Kakkar

**In one line:** an AI research agent that searches for a more accurate chess rating rule, tests every idea on 1.5 million real games, and is not allowed to treat players differently by age, sex or nationality.

---

## The problem

FIDE ratings decide tournament seeding, titles, prize money and national team selection for about a million rated players. The current rules are measurably off:

- The expected-score table overstates rating gaps.
- Fast-improving players (mostly juniors) are underrated. In our data, players under 21 score **3.5 percentage points** more than FIDE predicts, and players 50 and over score **4.1 points** less.
- Players returning from long breaks are mis-rated. After 4+ years away they score **9.8 points** below expectation.

Rating bodies change rules rarely, and mostly on intuition. The best published fixes, including the research we build on, use **age**: junior bonuses and age-based return penalties. That treats people differently by who they are.

**Our question:** can a rule that only looks at *results, rating level and time away* fix the same problems? Answering it takes many cycles of diagnosing errors, forming a hypothesis, testing it on real data and checking fairness. That is open-ended research, so it needs an agent rather than a single prompt. It also needs a harness strict enough that the agent can't fool itself or us.

## Result of the recorded run

Model: `openai/gpt-oss-120b` on Groq, through the same harness. 11 experiments, 5 diagnoses, about $0.20 at a deliberately high assumed price. The run crashed twice on Groq's free-tier limits and resumed from its notebook.

The agent searched on 2015-16 to 2022-23. The harness then scored each pick **once** on the hidden seasons 2023-24 to 2025-26:

| Rule | Brier vs FIDE (hidden) | Seasons better | Fairness |
|---|---|---|---|
| FIDE rules (control) | 0.000% | – | pass |
| Table only, divisor 490 (age-blind part of the original research) | −0.997% | 3/3 | pass |
| **Agent pick**: divisor 500, K floor 30 below 1500, form-based K boost | **−1.023%** | 3/3 | pass |
| Random search pick (same 12-experiment budget) | −1.169% | 3/3 | pass |

**What this shows, honestly.** The agent found an age-blind rule that beats FIDE's rules and the table-only fix on seasons it never saw, without making any age, sex or federation group's calibration worse. It did **not** beat random search in this run, and one run with one random seed can't tell which is better in general. We report the result as it came out. The fairness gate earned its place: in a 54-rule sweep, the six most accurate rules all used return-from-break penalties and **all failed the gate**, because they miscalibrate Chinese and Indian players.

**Known limit we found.** The claim checker guarantees that every number in the agent's report is real, but not that it's interpreted correctly. This run's report says "percentage points" where it means percent, and it calls the under-1800 band over-rated when the +2.11 figure means under-rated. Checking sign and units is the next guardrail to add.

## How the harness works

```
              ┌──────────── memory: lab notebook + lessons from earlier runs ───────────┐
              ▼                                                                         │
 Claude Opus 5.5 ──► diagnose ──► hypothesis + rule ──► GUARD: rule validator ──► replay 1.5M games
       ▲                                                (no age/sex/fed fields)        │
       │                                                                               ▼
       │                                  GUARD: fairness gate ◄── score 8 search seasons vs FIDE
       │                                                                               │
       └──────── result + budget left ◄────────────── record in notebook ◄─────────────┘
                                   │ submit_final
                                   ▼
                     GUARD: claim checker (numbers must exist in the notebook)
                                   ▼
                  harness runs the LOCKED HOLDOUT once (3 hidden seasons)
```

| Part | What it is | Code |
|---|---|---|
| **Tools** | `read_notebook`, `diagnose` (where predictions miss: rating band, gap, time away, recent form), `run_experiment` (validate, replay, score, fairness audit, record), `submit_final` | [ratinglab/agent.py](ratinglab/agent.py) |
| **Environment** | Month-by-month *difference replay* of 1,510,378 classical games (2014–2026). Every prediction is made before the game is played. About 2 seconds per rule. | [ratinglab/replay.py](ratinglab/replay.py), [ratinglab/bench.py](ratinglab/bench.py) |
| **Memory** | Run notebook (every experiment, hypothesis, result; duplicates are answered from memory for free) and `lab/lessons.md`, which each run appends to and the next run reads | [ratinglab/notebook.py](ratinglab/notebook.py) |
| **Loop** | Tool-use loop with an experiment budget, diagnosis budget, dollar cap, and a self-check: the final report is sent back until every number in it is real | [ratinglab/agent.py](ratinglab/agent.py) |
| **Guardrails** | Age-blind rule language and validator; fairness gate; claim checker (no invented numbers, no "FIDE adopted", no "proves"); one-shot locked holdout; spend confirmation; Ctrl-C or `STOP` file halts it | [ratinglab/rules.py](ratinglab/rules.py), [ratinglab/guard.py](ratinglab/guard.py) |
| **Baseline** | Random search with the same budget and the same gates, so the holdout shows whether the agent's reasoning beats a for-loop | [ratinglab/baseline.py](ratinglab/baseline.py) |

**Train/test split.** The agent searches on seasons 2015-16 to 2022-23. Seasons 2023-24 to 2025-26 are locked in code (`HoldoutLocked`). After the agent finishes, the harness scores its pick on them exactly once, alongside FIDE's rules, the age-blind table fix from the original research, and the random-search pick.

## How we checked it for bias

The agent ranks *rating rules*, and those rules affect people, so bias is tested in three layers. All three are automated tests.

1. **No protected inputs.** The rule language has no field for age, birth year, sex, federation, country or title. A rule that tries one (`{"age_bonus": 40}`, `{"federation_offset": ...}`) is rejected before it runs. Test: `test_protected_attributes_rejected`.
2. **Counterfactual invariance.** We randomly reassign every player's age group, sex and federation and replay 1.5M games. Every prediction is bit-for-bit identical, so no rating decision depends on who a player is. Tests: `test_real_counterfactual_invariance` on real data, and `test_predictions_do_not_depend_on_protected_traits` on synthetic data.
3. **Outcome audit (fairness gate).** A rule can be blind to age and still hurt one group, so we measure calibration error (mean score minus expected) for each age group, each sex and the 12 largest federations. A rule fails if any group's error grows more than 0.25 percentage points beyond FIDE's. Example from the real data: return penalties of −40/−80/−120 points improve average accuracy (−1.44% Brier) but miscalibrate Chinese and Indian players, so the gate blocks them. Test: `test_real_fairness_gate_flags_return_penalty`.

The agent sees the fairness result of every experiment and cannot submit a rule that failed it.

**Honesty.** The claim checker rejects any decimal or percentage in the agent's report that no experiment produced, any claim that FIDE adopted or endorsed something, and words like "proves". The agent never sees holdout numbers, so it can't quote them.

## How to run it

The game data is private (see Credits), so judges should use the **live link**. To run it yourself you need the data from the original research.

```bash
git clone https://github.com/shinnyminny/RTY-2-SlopMaxxers && cd RTY-2-SlopMaxxers
uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements.txt
cp .env.example .env        # set ANTHROPIC_API_KEY and FIDE_RESEARCH_DIR
.venv/bin/python -m pytest -q                                   # 22 tests (real-data bias tests skip without data)
.venv/bin/python -m ratinglab run --experiments 12 --max-usd 5  # asks before spending
.venv/bin/python -m ratinglab baseline --run runs/<run-id>      # random search, same budget
.venv/bin/python -m ratinglab holdout  --run runs/<run-id>      # one-shot holdout
.venv/bin/python -m ratinglab publish  --run runs/<run-id>      # aggregates -> docs/ (live page)
```

Other model transports (same harness, tools and guardrails; only the model call changes):
- `--backend groq` uses any OpenAI-compatible API (Groq by default). Set `GROQ_API_KEY` and `OAI_MODEL` in `.env`; `python -m ratinglab models` lists the available models.
- `--backend claude-code` uses your local Claude Code login (`claude -p` with all built-in tools disabled).

## What we used

- **Model:** Claude Opus 5.5 (`claude-opus-5-5`) through the Anthropic Python SDK, with adaptive thinking and server-side refusal fallback.
- **Libraries:** `anthropic`, `python-dotenv`, `pytest`. The replay itself is plain Python.
- **Research and data:** [Nipun Anand's fide-rating-research](https://github.com/nipuncanyou/fide-rating-research), used with his permission. Its public data loaders are imported from his checkout, never copied. Our replay re-implements his difference-replay method with a new, age-blind rule language. Games come from The Week in Chess and monthly lists from FIDE. The game data is **not** in this repo and is not published; the live page shows aggregate results only.

Everything in this repo was written on 2 Dec 2026 during the buildathon, after the start commit. Nothing here is endorsed by FIDE.

## Team

- Aditya Sharma
- Ayush Kakkar

roadtoycmu
