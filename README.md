# Rating Lab · SlopMaxxer's · RTY Buildathon #2

`roadtoycmu`

**Live link:** https://rating-lab-slopmaxxers.vercel.app/ (results, try-a-rule sliders, and a replay of the recorded agent run)
**Demo video:** https://drive.google.com/file/d/1mN0SNQpg4UEuGTDuBLrfr4v-HD3Hqmqs/view?usp=sharing
**Track:** 02 Research
**Team:** SlopMaxxer's · Aditya Sharma, Ayush Kakkar

**In one line:** An AI research agent that looks for a better chess rating rule and tests every idea on 1.5 million real games. Age, sex and nationality matter: juniors are under-rated and older players over-rated. So the agent may not use them to treat players differently, and every rule is checked group by group to make sure no age group, sex or federation ends up worse off.

---

## The problem

FIDE ratings decide tournament seeding, titles, prize money and national team selection for about a million rated players. The current rules are measurably off:

- The expected-score table overstates rating gaps.
- Fast-improving players (mostly juniors) are underrated. In our data, players under 21 score **3.5 percentage points** more than FIDE predicts, and players 50 and over score **4.1 points** less.
- Players returning from long breaks are mis-rated. After 4+ years away they score **9.8 points** below expectation.

Rating bodies change rules rarely, and mostly on intuition. The best published fixes, including the research we build on, use **age**: junior bonuses and age-based return penalties. Age clearly matters, but handing out points by birth year treats every 16-year-old the same. We ask the agent to fix the junior and senior error without being told anyone's age, and we check every rule against every age group, sex and federation.

**Our question:** can a rule that only looks at *results, rating level and time away* fix the same problems? Answering it takes many cycles of diagnosing errors, forming a hypothesis, testing it on real data and checking fairness. That is open-ended research, so it needs an agent rather than a single prompt. It also needs a harness strict enough that the agent can't fool itself or us.

## Results

### 1. Agent vs random search on hidden seasons (the main evidence)

One run against one random seed proves nothing, so we ran the agent several times and random search with 5 seeds. Every search had the same 12-experiment budget and the same fairness gate. Each pick was then scored **once** on the hidden seasons 2023-24 to 2025-26.

| Search | Picks | Mean Brier vs FIDE (hidden) | Still fair on hidden seasons |
|---|---|---|---|
| **Agent** (harness v2, Groq `openai/gpt-oss-120b`) | 2 | **−1.163%** (−1.160, −1.166) | **2 / 2** |
| Random search | 5 | −0.968% (−0.882 to −1.063) | **0 / 5** |

All five random picks passed the fairness gate on the search seasons and then **failed it on the hidden seasons**. Each miscalibrates Chinese players by +0.32 to +0.45 percentage points (seed 3 also hurts over-50s and Indian players). Random search chased accuracy with wide or banded tables that didn't generalise fairly. The agent's two picks (a 550 table plus a form-based K boost, one of them also with a K floor for players under 1500) changed no group by more than +0.09 points.

**Caveats, stated plainly:**
- Only 2 agent runs. A third was stopped by Groq's daily token limit, and its notebook is kept.
- Agent runs are sequential and read lessons from earlier runs, so they're not independent samples.
- Harness v2 (the meaning checks and the pick-reflection check) was written after we had seen the first run's holdout result.
- Fairness margins sit close to the 0.25-point threshold.

The evidence is suggestive, not conclusive.

### 2. The first recorded run (harness v1)

This run is shown and replayed on the live page: 11 experiments, about $0.20 at a deliberately high assumed price, and it crashed twice on Groq's free-tier limits and resumed from its notebook. On the hidden seasons its pick scored −1.023% (FIDE 0.000%, table-only fix −0.997%, that run's random-search pick −1.169%), and all of them passed fairness. In that run the agent did **not** beat random search on accuracy. That result, and the next one, led to harness v2.

**A guardrail gap we found and closed.** The v1 claim checker guaranteed every number in the report was real, but not that it was read correctly. The report said "percentage points" where it meant percent, and called the under-1800 band over-rated when +2.11 means under-rated. Harness v2 checks both, and the test uses those exact sentences (`test_meaning_checks_catch_units_and_direction`). v2 also asks the agent to justify a pick that scored worse than one of its own fair experiments.

### 3. Accuracy alone would mislead

In a 54-rule sweep (the "try a rule" panel on the live page), the six most accurate rules all used return-from-break penalties, and **all six failed the fairness gate**.

## Add-on: estimate your FIDE rating from Lichess or Chess.com (exploratory)

https://rating-lab-slopmaxxers.vercel.app/estimator.html. Pick Lichess or Chess.com and type your **own** username. Your browser fetches your public ratings from that site and applies a small model; nothing is stored, and there's no backend. Each site has its own model, because their rating scales differ.

- **Lichess model:** 1595 Lichess players who self-report a FIDE rating on their public profile, collected through the public Lichess API at polite rate limits. A simple per-time-control fit with 80% prediction ranges. Error on held-out players: blitz 236 points (vs 338 for "assume FIDE = Lichess", 1041 players), rapid 249 points (vs 381 for "assume FIDE = Lichess", 856 players), classical 226 points (vs 314 for "assume FIDE = Lichess", 246 players).
- **Chess.com model:** 524 Chess.com players with a self-reported FIDE rating, from the public Published-Data API (one request at a time). Error on held-out players: blitz 136 points (vs 331 for "assume FIDE = Chess.com", 467 players), rapid 159 points (vs 173 for "assume FIDE = Chess.com", 298 players), daily 287 points (vs 364 for "assume FIDE = Chess.com", 163 players). Accounts were found through club member lists and the public titled-player lists (titles only used to find accounts, never as an input), so this sample leans strong (most are rated 2000+; the 88 players below 1800 are where it is least accurate); the page warns when an estimate falls in a band with few test players.
- **Known bias:** the straight line under-estimates strong players (the 2200+ band is off by several hundred points), and the page's error-by-band table shows this. Treat the result as a rough range below about 2200.
- **Fairness and honesty:** inputs are only rating, time control and games played, never country, title, age or name (enforced by `tests/test_estimator.py`). Error is reported by rating band. The data is self-reported, unverified and from a self-selected sample, and the result is an estimate, not an official rating. Only aggregate model numbers are in the repo; no usernames or per-person rows.

## How the harness works

```
              ┌──────────── memory: lab notebook + lessons from earlier runs ───────────┐
              ▼                                                                         │
 LLM (Claude / Groq) ► diagnose ──► hypothesis + rule ──► GUARD: rule validator ──► replay 1.5M games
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
| **Guardrails** | Rule language without protected inputs (validator rejects them); fairness gate; claim checker (no invented numbers, no "FIDE adopted", no "proves"); one-shot locked holdout; spend confirmation; Ctrl-C or `STOP` file halts it | [ratinglab/rules.py](ratinglab/rules.py), [ratinglab/guard.py](ratinglab/guard.py) |
| **Baseline** | Random search with the same budget and the same gates, so the holdout shows whether the agent's reasoning beats a for-loop | [ratinglab/baseline.py](ratinglab/baseline.py) |

**Train/test split.** The agent searches on seasons 2015-16 to 2022-23. Seasons 2023-24 to 2025-26 are locked in code (`HoldoutLocked`). After the agent finishes, the harness scores its pick on them exactly once, alongside FIDE's rules, the table-only fix from the original research (the part that uses no personal traits), and the random-search pick.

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
.venv/bin/python -m pytest -q                                   # 41 tests (real-data bias tests skip without data)
.venv/bin/python -m ratinglab run --experiments 12 --max-usd 5  # asks before spending
.venv/bin/python -m ratinglab baseline --run runs/<run-id>      # random search, same budget
.venv/bin/python -m ratinglab holdout  --run runs/<run-id>      # one-shot holdout
.venv/bin/python -m ratinglab publish  --run runs/<run-id>      # aggregates -> docs/ (live page)
.venv/bin/python -m ratinglab.study agents --k 3 && .venv/bin/python -m ratinglab.study random --seeds 5 && .venv/bin/python -m ratinglab.study summary
```

Other model transports (same harness, tools and guardrails; only the model call changes):
- `--backend groq` uses any OpenAI-compatible API (Groq by default). Set `GROQ_API_KEY` and `OAI_MODEL` in `.env`; `python -m ratinglab models` lists the available models.
- `--backend claude-code` uses your local Claude Code login (`claude -p` with all built-in tools disabled).

## What we used

- **Models:** every recorded run used **`openai/gpt-oss-120b` on Groq** (OpenAI-compatible API, through `ratinglab/oai_backend.py`). The harness also supports Claude Opus 5.5 (`claude-opus-5-5`) through the Anthropic Python SDK (the default backend) and the local Claude Code CLI. We had no Anthropic API key during the event, so those paths are tested with stubs only.
- **Demo video:** rendered by code (`video/make_video.py`: Playwright records the live page, macOS `say` voice, ffmpeg).
- **Libraries:** `anthropic`, `httpx`, `python-dotenv`, `pytest`, `playwright` (video only). The replay itself is plain Python.
- **Research and data:** [Nipun Anand's fide-rating-research](https://github.com/nipuncanyou/fide-rating-research), used with his permission. Its public data loaders are imported from his checkout, never copied. Our replay re-implements his difference-replay method with a new rule language that takes no personal traits as inputs, plus group-by-group fairness checks. Games come from The Week in Chess and monthly lists from FIDE. The game data is **not** in this repo and is not published; the live page shows aggregate results only.

Everything in this repo was written on 2 Dec 2026 during the buildathon, after the start commit. Nothing here is endorsed by FIDE.

## Team

- Aditya Sharma
- Ayush Kakkar

roadtoycmu
