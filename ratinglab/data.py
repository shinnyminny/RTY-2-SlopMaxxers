"""Load the game data once and keep it in a compact, cached form.

The raw data (1.5M TWIC classical games plus FIDE monthly lists) belongs to
Nipun Anand's fide-rating-research project and is used with his permission.
It is NEVER copied into this repo: we read it from FIDE_RESEARCH_DIR and cache
a compact pickle under .cache/ (gitignored).

Two strictly separated views are built:
  * Game rows: what rating rules are allowed to see (ratings, results, K used,
    time since last game). No age, sex or federation.
  * Protected labels: age group, sex, federation per player-game. Only the
    fairness audit reads these; the replay never does.
"""
import os
import pickle
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(HERE, ".cache", "bench_v1.pkl")

AGE_GROUPS = ["under 21", "21-49", "50 and over"]


def research_dir():
    d = os.environ.get("FIDE_RESEARCH_DIR", os.path.join(HERE, "..", "fide-rating-research"))
    d = os.path.abspath(d)
    if not os.path.exists(os.path.join(d, "data", "games_verified.csv")):
        raise SystemExit(f"Data not found under {d}/data. Set FIDE_RESEARCH_DIR to Nipun's "
                         "fide-rating-research checkout with its data/ folder.")
    return d


def age_group(age):
    if age is None:
        return None
    if age <= 20:
        return 0
    if age <= 49:
        return 1
    return 2


def _players_list(path):
    """FIDE ID -> (federation, sex) from FIDE's fixed-width players list."""
    out = {}
    with open(path, encoding="latin-1") as f:
        header = f.readline()
        fed0, sex0 = header.index("Fed"), header.index("Sex")
        for line in f:
            fid = line[:15].strip()
            out[fid] = (line[fed0:fed0 + 3].strip() or None, line[sex0:sex0 + 1].strip() or None)
    return out


class Data:
    """games: list of tuples (mi, season, w, b, we, be, s, wgap, bgap, kw, kb)
         w/b are player indexes; gaps are months since last rated game (None = unknown, -1 = 4+ years)
       protected: list of tuples (w_age_group, b_age_group) aligned with games
       player_sex, player_fed: per player index
    """

    def __init__(self, games, protected, player_ids, player_sex, player_fed):
        self.games = games
        self.protected = protected
        self.player_ids = player_ids
        self.player_sex = player_sex
        self.player_fed = player_fed
        self.seasons = sorted({g[1] for g in games})
        fed_counts = Counter()
        for g in games:
            fed_counts[player_fed[g[2]]] += 1
            fed_counts[player_fed[g[3]]] += 1
        fed_counts.pop(None, None)
        # federations big enough to audit separately; the rest pooled as "other"
        self.audit_feds = [f for f, _ in fed_counts.most_common(12)]


def _build():
    root = research_dir()
    sys.path.insert(0, os.path.join(root, "src"))
    cwd = os.getcwd()
    os.chdir(os.path.join(root, "src"))
    try:
        import simulate as nipun  # Nipun Anand's public loaders (github.com/nipuncanyou/fide-rating-research)
        t = time.time()
        active, gms, k_used, _rating_at, _flags = nipun.load_lists()
        raw = nipun.load_games(active)
        print(f"loaded {len(raw):,} games in {time.time() - t:.0f}s", flush=True)
    finally:
        os.chdir(cwd)
    plist = _players_list(os.path.join(root, "data", "fide", "players_list_foa.txt"))
    index, ids = {}, []

    def pid(x):
        if x not in index:
            index[x] = len(ids)
            ids.append(x)
        return index[x]

    games, protected = [], []
    for g in raw:
        mi = g["mi"]
        w, b = pid(g["w"]), pid(g["b"])
        gaps = []
        for side in ("w", "b"):
            gap = g[side + "gap"]
            if gap is None:
                gap = -1 if g["lookback"] >= 48 else None
            gaps.append(gap)
        kw = k_used.get((g["w"], mi), 20 if g["we"] < 2400 else 10)
        kb = k_used.get((g["b"], mi), 20 if g["be"] < 2400 else 10)
        games.append((mi, g["season"], w, b, g["we"], g["be"], g["s"], gaps[0], gaps[1], kw, kb))
        protected.append((age_group(g["wa"]), age_group(g["ba"])))
    sex = [plist.get(x, (None, None))[1] for x in ids]
    fed = [plist.get(x, (None, None))[0] for x in ids]
    return Data(games, protected, ids, sex, fed)


def load():
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    d = _build()
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
    return d
