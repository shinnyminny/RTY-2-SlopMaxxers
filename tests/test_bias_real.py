"""Bias tests on the real 1.5M-game data. Skipped when the private data isn't present.

1. Counterfactual invariance: randomly reassign every player's age group, sex
   and federation. Every rule's predictions must be bit-for-bit identical,
   i.e. no rating decision can depend on who a player is.
2. Outcome audit: the fairness gate must flag a rule whose average accuracy
   gain comes at one group's expense (age-blind return penalties hurt the
   federations where returning players tend to be improving juniors).
"""
import os
import random

import pytest

from ratinglab import data

pytestmark = pytest.mark.skipif(not (os.path.exists(data.CACHE) or os.path.exists(
    os.path.join(os.environ.get("FIDE_RESEARCH_DIR", os.path.join(data.HERE, "..", "fide-rating-research")),
                 "data", "games_verified.csv"))), reason="private FIDE/TWIC data not available")


@pytest.fixture(scope="module")
def real():
    from ratinglab.bench import Bench
    return Bench()


def test_real_counterfactual_invariance(real):
    from ratinglab.bench import Bench
    d = real.d
    rng = random.Random(11)
    shuffled = data.Data(d.games, [(rng.choice([0, 1, 2]), rng.choice([0, 1, 2])) for _ in range(len(d.games))],
                         d.player_ids, rng.sample(d.player_sex, len(d.player_sex)),
                         rng.sample(d.player_fed, len(d.player_fed)))
    alt = Bench(shuffled)
    for rule in ({"divisor": 490}, {"k_floor": {"below": 1800, "k": 40}, "form_k": {"threshold": 1.0, "mult": 1.5}}):
        a, b = real.score(rule), alt.score(rule)
        assert a["brier"] == b["brier"] and a["by_season"] == b["by_season"]


def test_real_fairness_gate_flags_return_penalty(real):
    r = real.score({"divisor": 490, "return_offset": {"1-2y": -40, "2-4y": -80, "4y+": -120}})
    assert r["brier_vs_fide_pct"] < 0          # looks better on average...
    assert not r["fairness"]["passed"]         # ...but miscalibrates some groups, so it's blocked


def test_real_table_fix_passes_gate(real):
    r = real.score({"divisor": 490})
    assert r["brier_vs_fide_pct"] < -1.0 and r["fairness"]["passed"]
