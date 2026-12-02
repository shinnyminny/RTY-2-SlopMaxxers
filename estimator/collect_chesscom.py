"""Collect (Chess.com ratings, self-reported FIDE) pairs from the Chess.com
Published-Data API (public, read-only, no auth).

Serial requests only (Chess.com asks for no parallel calls); 60 s back-off on 429.
Resumable. Raw responses go ONLY to .cache/estimator/ (gitignored). We keep only
the rating blocks + the `fide` field per player, never the username in the output
rows used for fitting. Usage: python estimator/collect_chesscom.py [max_players]
"""
import json, sys, time
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "estimator"
IDS = CACHE / "cc_ids.txt"
DONE = CACHE / "cc_done.txt"
OUT = CACHE / "cc_stats.ndjson"
API = "https://api.chess.com/pub"
HEAD = {"User-Agent": "rating-lab-estimator (hackathon research script)"}
CLUBS = ["team-usa-southwest", "team-england", "team-india", "team-scotland", "team-canada",
         "team-australia", "chess-com-developer-community"]
TITLES = ["GM", "IM", "FM", "CM", "NM", "WGM", "WIM", "WFM", "WCM"]   # used only to FIND accounts, never as a model input
KEEP = ("chess_rapid", "chess_blitz", "chess_daily", "fide")


def get(c, url):
    for _ in range(4):
        try:
            r = c.get(url, headers=HEAD, timeout=30)
        except httpx.HTTPError:
            time.sleep(5); continue
        if r.status_code == 429:
            print("429: backing off 60 s", flush=True); time.sleep(60); continue
        return r
    return None


def gather(c, per_source=600):
    ids = []
    for club in CLUBS:
        r = get(c, f"{API}/club/{club}/members")
        if r is not None and r.status_code == 200:
            got = [m["username"] for k in ("weekly", "monthly", "all_time") for m in r.json().get(k, [])]
            ids += got[:per_source]; print("club", club, len(got[:per_source]), flush=True)
    for t in TITLES:
        r = get(c, f"{API}/titled/{t}")
        if r is not None and r.status_code == 200:
            got = r.json().get("players", [])[:per_source // 2]
            ids += got; print("titled list", t, len(got), flush=True)
    ids = list(dict.fromkeys(i.lower() for i in ids))
    IDS.write_text("\n".join(ids))
    return ids


def main(max_players=6000):
    CACHE.mkdir(parents=True, exist_ok=True)
    with httpx.Client(http2=False) as c:
        ids = IDS.read_text().split() if IDS.exists() else gather(c)
        clubs = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--clubs=")), None)
        if clubs:
            # Club members are mostly club-level players, which fills the sub-1800 range.
            # Interleave clubs so no single club dominates the sample.
            lists = []
            for club in clubs:
                r = get(c, f"{API}/club/{club}/members")
                if r is not None and r.status_code == 200:
                    lists.append([m["username"].lower() for k in ("weekly", "monthly", "all_time") for m in r.json().get(k, [])])
            ids = [u for row in __import__("itertools").zip_longest(*lists) for u in row if u]
            ids = list(dict.fromkeys(ids))
        if "--titled-first" in sys.argv:
            # Titled players list a FIDE rating far more often, so fetch them first.
            titled = []
            for t in TITLES:
                r = get(c, f"{API}/titled/{t}")
                if r is not None and r.status_code == 200:
                    titled += [u.lower() for u in r.json().get("players", [])[:250]]
            ids = list(dict.fromkeys(titled + ids))
            IDS.write_text("\n".join(ids))
        done = set(DONE.read_text().split()) if DONE.exists() else set()
        todo = [i for i in ids if i not in done][:max_players]
        print(len(ids), "ids,", len(todo), "to fetch", flush=True)
        n_fide = 0
        with OUT.open("a") as out, DONE.open("a") as dn:
            for k, u in enumerate(todo, 1):
                r = get(c, f"{API}/player/{u}/stats")
                if r is not None and r.status_code == 200:
                    s = r.json()
                    row = {key: s.get(key) for key in KEEP}
                    out.write(json.dumps(row) + "\n")
                    n_fide += bool(s.get("fide"))
                dn.write(u + "\n")
                if k % 100 == 0:
                    out.flush(); dn.flush()
                    print("fetched", k, "/", len(todo), "with fide:", n_fide, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 6000)
