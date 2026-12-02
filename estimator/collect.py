"""Collect (Lichess ratings, self-reported FIDE) pairs from the public Lichess API.

Resumable. Raw responses are cached ONLY under .cache/estimator/ (gitignored).
Nothing per-person is ever written into the repo; fit.py writes aggregates only.
One request at a time; 60 s back-off on HTTP 429.
"""
import json, sys, time
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "estimator"
IDS = CACHE / "ids.txt"
DONE = CACHE / "done.txt"
USERS = CACHE / "users.ndjson"
API = "https://lichess.org"
HEAD = {"User-Agent": "rating-lab-estimator (hackathon research script)"}
# Big general teams, plus teams found via the public team search for "fide" / "otb"
# (clubs where members are more likely to have an over-the-board rating).
TEAMS = ["lichess-swiss", "coders", "chess-network", "fide", "master-chess-dojo",
         "master-chess-dojo-rapid--classical", "slow--serious", "classic-club", "90m30s",
         "english-chess-players", "schachfreunde-berlin-1903", "westfield-chess-club",
         "scottish-chess-tour", "mayor-chess-club", "indian-global-chess-club"]
PERFS = ["bullet", "blitz", "rapid", "classical"]


def get(client, method, url, **kw):
    for _ in range(5):
        r = client.request(method, url, headers=HEAD, timeout=60, **kw)
        if r.status_code == 429:
            print("429: backing off 60 s", flush=True); time.sleep(60); continue
        return r
    return r


def search_teams(client, terms, min_members=300, pages=2):
    """Team ids from the public team search (only team names/sizes are read)."""
    found = []
    for term in terms:
        for page in range(1, pages + 1):
            r = get(client, "GET", f"{API}/api/team/search", params={"text": term, "page": page})
            if r.status_code != 200:
                break
            found += [t["id"] for t in r.json().get("currentPageResults", []) if t.get("nbMembers", 0) >= min_members]
            time.sleep(1)
    return [t for t in dict.fromkeys(found) if t not in TEAMS]


def gather_ids(client, per_team, terms=()):
    ids = set(IDS.read_text().split()) if IDS.exists() else set()
    teams = TEAMS + (search_teams(client, terms)[:40] if terms else [])
    print(len(teams), "teams", flush=True)
    for p in PERFS:
        r = get(client, "GET", f"{API}/api/player/top/200/{p}")
        if r.status_code == 200:
            ids |= {u["id"] for u in r.json().get("users", [])}
        time.sleep(1)
    for t in teams:
        n = 0
        try:
            with client.stream("GET", f"{API}/api/team/{t}/users", headers=HEAD, timeout=120) as r:
                if r.status_code != 200:
                    print("team", t, r.status_code); continue
                for line in r.iter_lines():
                    if not line.strip(): continue
                    u = json.loads(line)
                    ids.add(u.get("id") or u.get("username", "").lower()); n += 1
                    if n >= per_team: break
        except Exception as e:
            print("team", t, "error", e)
        print("team", t, n, "ids; total", len(ids), flush=True)
        time.sleep(1)
    ids.discard("")
    IDS.write_text("\n".join(sorted(ids)))
    return sorted(ids)


def main(per_team=3000, regather=False, terms=()):
    CACHE.mkdir(parents=True, exist_ok=True)
    with httpx.Client() as client:
        ids = gather_ids(client, per_team, terms) if regather or not IDS.exists() else sorted(set(IDS.read_text().split()))
        done = set(DONE.read_text().split()) if DONE.exists() else set()
        todo = [i for i in ids if i not in done]
        print(len(ids), "ids,", len(todo), "to fetch", flush=True)
        for k in range(0, len(todo), 300):
            batch = todo[k:k + 300]
            r = get(client, "POST", f"{API}/api/users", content=",".join(batch))
            if r.status_code != 200:
                print("batch failed", r.status_code); time.sleep(5); continue
            with USERS.open("a") as f:
                for u in r.json():
                    f.write(json.dumps(u) + "\n")
            with DONE.open("a") as f:
                f.write("\n".join(batch) + "\n")
            print("fetched", k + len(batch), "/", len(todo), flush=True)
            time.sleep(10)  # stay well under the bulk-users rate limit


if __name__ == "__main__":
    terms = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--search=")), ())
    main(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 3000,
         "--regather" in sys.argv or bool(terms), terms)
