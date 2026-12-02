"""Month-by-month difference replay of a rating rule over real games.

Method (from Nipun Anand's paper): the official rating on each game already
reflects every rated game in the world, most of which aren't in our sample.
So a proposed rule keeps, per player, a running difference `delta` from the
official rating:

    proposed rating = official + delta
    after a month:   delta += K_new*(score - E_new) - K_fide*(score - E_fide)

Under FIDE's own rule delta stays 0, which is the control. Every prediction is
made BEFORE the game is played, from information available at that time, so
each season's score is out of sample.

The replay function only receives the rule-facing game rows (ratings, results,
K, time away). Protected labels are passed separately and used ONLY to
aggregate the fairness audit after each prediction is made; they cannot reach
any rating decision.
"""
import math
from collections import defaultdict

WARMUP = 2014           # rules switched off (FIDE control) during the first season
FORM_DECAY = 0.85       # per-game decay of a player's running form
RATING_BANDS = [(0, 1799, "<1800"), (1800, 1999, "1800-1999"), (2000, 2199, "2000-2199"),
                (2200, 2399, "2200-2399"), (2400, 2599, "2400-2599"), (2600, 9999, "2600+")]
GAP_SIZES = [(0, 49, "0-49"), (50, 99, "50-99"), (100, 199, "100-199"), (200, 299, "200-299"),
             (300, 99999, "300+")]
FORM_BUCKETS = [(-99, -1.0, "form < -1"), (-1.0, -0.3, "-1..-0.3"), (-0.3, 0.3, "-0.3..0.3"),
                (0.3, 1.0, "0.3..1"), (1.0, 99, "form > 1")]
BREAKS = ["active", "1-2y", "2-4y", "4y+"]


def _break(gap):
    if gap is None:
        return None
    if gap == -1 or gap >= 48:
        return "4y+"
    if gap >= 24:
        return "2-4y"
    if gap >= 12:
        return "1-2y"
    return "active"


def _bucket(x, table):
    for lo, hi, name in table:
        if lo <= x <= hi:
            return name
    return table[-1][2]


def _form_bucket(f):
    for lo, hi, name in FORM_BUCKETS:
        if lo <= f < hi:
            return name
    return FORM_BUCKETS[-1][2]


def fide_expected(d):
    d = max(-400, min(400, d))
    return 1.0 / (1.0 + 10 ** (-d / 400.0))


def replay(games, rule, protected=None, player_sex=None, player_fed=None, audit_feds=(),
           seasons=None, diagnostics=False):
    """Run `rule` (already validated) over every game. Aggregate scores only for `seasons`.

    Returns dict with per-season [brier_sum, logloss_sum, n], optional diagnostics
    and fairness cells: {attr: {group: [residual_sum, n]}} where residual is a
    player's score minus the rule's expected score (calibration error).
    """
    seasons = set(seasons or ())
    div = rule.get("divisor", 400)
    band = rule.get("band_divisor")
    ret = rule.get("return_offset", {})
    kfl = rule.get("k_floor")
    fk = rule.get("form_k")
    mom = rule.get("momentum", 0.0)
    feds = set(audit_feds)

    delta = defaultdict(float)
    form = defaultdict(float)
    per = defaultdict(lambda: [0.0, 0.0, 0])
    diag = defaultdict(lambda: [0.0, 0]) if diagnostics else None
    fair = {"age": defaultdict(lambda: [0.0, 0]), "sex": defaultdict(lambda: [0.0, 0]),
            "federation": defaultdict(lambda: [0.0, 0])} if protected is not None else None

    i, n_games = 0, len(games)
    while i < n_games:
        mi = games[i][0]
        j = i
        while j < n_games and games[j][0] == mi:
            j += 1
        season = games[i][1]
        on = season > WARMUP
        score_it = season in seasons
        # start of month: one-off adjustments, using only information from before this month
        if on and (ret or mom):
            seen = set()
            for g in games[i:j]:
                for p, gap in ((g[2], g[7]), (g[3], g[8])):
                    if p in seen:
                        continue
                    seen.add(p)
                    if ret:
                        br = _break(gap)
                        if br in ret:
                            delta[p] += ret[br]
                    if mom:
                        delta[p] += mom * form[p]
        change = defaultdict(float)
        resid = defaultdict(list)
        for idx in range(i, j):
            g = games[idx]
            _, _, w, b, we, be, s, wgap, bgap, kw, kb = g
            rw, rb = we + delta[w], be + delta[b]
            d = rw - rb
            if on:
                dv = div
                if band:
                    dv = band["low"] if (we + be) / 2 < band["split"] else band["high"]
                d = max(-dv, min(dv, d))
                e = 1.0 / (1.0 + 10 ** (-d / dv))
            else:
                e = fide_expected(d)
            e_old = fide_expected(we - be)
            if score_it:
                c = per[season]
                c[0] += (e - s) ** 2
                pe = min(max(e, 1e-6), 1 - 1e-6)
                c[1] += -(s * math.log(pe) + (1 - s) * math.log(1 - pe))
                c[2] += 1
                if diag is not None:
                    gap_b = _bucket(abs(we - be), GAP_SIZES)
                    for p, own, sc, ex, gp, k in ((w, we, s, e, wgap, kw), (b, be, 1 - s, 1 - e, bgap, kb)):
                        r = sc - ex
                        for key in (("rating band", _bucket(own, RATING_BANDS)),
                                    ("rating gap", gap_b),
                                    ("time away", _break(gp) or "unknown"),
                                    ("recent form", _form_bucket(form[p])),
                                    ("FIDE K", str(k))):
                            cell = diag[key]
                            cell[0] += r
                            cell[1] += 1
                if fair is not None:
                    aw, ab = protected[idx]
                    for p, ag, r in ((w, aw, s - e), (b, ab, (1 - s) - (1 - e))):
                        if ag is not None:
                            cell = fair["age"][ag]
                            cell[0] += r
                            cell[1] += 1
                        sx = player_sex[p]
                        if sx:
                            cell = fair["sex"][sx]
                            cell[0] += r
                            cell[1] += 1
                        fd = player_fed[p]
                        cell = fair["federation"][fd if fd in feds else "other"]
                        cell[0] += r
                        cell[1] += 1
            for p, sc, en, eo, kf in ((w, s, e, e_old, kw), (b, 1 - s, 1 - e, 1 - e_old, kb)):
                kn = kf
                if on:
                    if kfl and (we if p == w else be) < kfl["below"]:
                        kn = max(kn, kfl["k"])
                    if fk and form[p] > fk["threshold"]:
                        kn = min(40.0, kn * fk["mult"])
                change[p] += kn * (sc - en) - kf * (sc - eo)
                resid[p].append(sc - en)
        for p, c in change.items():
            delta[p] += c
        for p, rs in resid.items():
            f = form[p]
            for r in rs:
                f = f * FORM_DECAY + r
            form[p] = f
        i = j
    out = {"per_season": {s: list(v) for s, v in per.items()}}
    if diag is not None:
        out["diagnostics"] = {k: list(v) for k, v in diag.items()}
    if fair is not None:
        out["fairness"] = {a: {k: list(v) for k, v in cells.items()} for a, cells in fair.items()}
    return out
