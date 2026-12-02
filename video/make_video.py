"""Render the demo video from the live results page, by code.

A headless browser opens the site, scrolls through scripted beats, clicks the
real controls and records the screen. Captions are overlaid in the page; the
voice track (macOS `say`, optional) is generated per beat and placed at the
exact moment each beat starts. ffmpeg stitches the result.

  .venv/bin/python video/make_video.py            # -> video/out/rating-lab-demo.mp4 (+ -novoice.mp4)
Numbers in captions are read from docs/data/*.json, so a re-render picks up new results.
"""
import functools
import http.server
import json
import os
import shutil
import subprocess
import threading
import time

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DOCS = os.path.join(ROOT, "docs")
OUT = os.path.join(HERE, "out")
TMP = os.path.join(OUT, "tmp")
VOICE = os.environ.get("VOICE", "Daniel")
RATE = os.environ.get("VOICE_RATE", "182")
W, H = 1280, 720
PORT = 8811

OVERLAY_CSS = """
#vcap{position:fixed;left:50%;bottom:28px;transform:translateX(-50%);width:min(1120px,92vw);background:rgba(17,19,17,.88);
 color:#fff;font:600 27px/1.35 system-ui,-apple-system,sans-serif;padding:16px 24px;border-radius:14px;z-index:99;
 box-shadow:0 8px 30px rgba(0,0,0,.25);transition:opacity .35s;text-align:center}
#vcap small{display:block;font:500 15px/1.3 ui-monospace,Menlo,monospace;letter-spacing:.08em;text-transform:uppercase;color:#8fc4b2;margin-bottom:6px}
#vcard{position:fixed;inset:0;background:#141513;color:#ecebe6;z-index:100;display:flex;flex-direction:column;justify-content:center;
 align-items:center;text-align:center;padding:60px;transition:opacity .5s}
#vcard h1{font:700 64px/1.1 system-ui,sans-serif;margin:0 0 18px;letter-spacing:-.02em;max-width:1050px}
#vcard p{font:400 28px/1.45 system-ui,sans-serif;color:#a3a29b;margin:0;max-width:1000px}
#vcard .k{font:600 16px/1 ui-monospace,Menlo,monospace;letter-spacing:.1em;text-transform:uppercase;color:#8fc4b2;margin-bottom:26px}
#vcard b{color:#ecebe6}
"""


def pct(v):
    return f"{v:+.2f}%".replace("-", "−")


def facts():
    run = json.load(open(os.path.join(DOCS, "data", "run.json")))
    h = {e["who"]: e["holdout"]["brier_vs_fide_pct"] for e in run.get("holdout", [])}
    f = {"agent_h": h.get("agent"), "table_h": next((v for k, v in h.items() if k.startswith("human")), None),
         "n_exp": sum(1 for e in run["notebook"] if e.get("status") == "ok")}
    sp = os.path.join(DOCS, "data", "study.json")
    if os.path.exists(sp):
        g = json.load(open(sp))["groups"]
        f["study"] = g
    return f


def beats(f):
    study = f.get("study", {})
    a, r = study.get("agent"), study.get("random search")
    if a and r:
        better = a["mean"] < r["mean"]
        study_line = (f"{a['n']} agent runs vs {r['n']} random searches, same budget, hidden seasons: "
                      f"agent mean {pct(a['mean'])} with {a['fair_n']}/{a['n']} still fair; "
                      f"random search mean {pct(r['mean'])} with {r['fair_n']}/{r['n']} still fair.")
        study_voice = (f"We didn't stop at one run. Across {a['n']} agent runs and {r['n']} random searches with the same budget, "
                       + ("the agent's picks were more accurate on average" if better else
                          "random search was more accurate on average")
                       + (f", and {a['fair_n']} of {a['n']} agent picks stayed fair on the hidden seasons, against "
                          f"{r['fair_n']} of {r['n']} random picks." ))
    else:
        study_line = study_voice = "Every pick is scored once on seasons nobody saw, and the result is published as it comes out."
    return [
        dict(card=("RTY Buildathon #2 · Track 02 Research", "Rating Lab",
                   "An AI research agent that designs fairer, more accurate chess rating rules."),
             voice="Titles, prize money and national team places for a million chess players depend on one rating formula. "
                   "And that formula is measurably off.", min=6),
        dict(card=("The problem", "Ratings miss by who you are",
                   "Under-21 players score <b>3.5 points more</b> than FIDE predicts. Players over 50 score <b>4.1 less</b>. "
                   "The best known fixes use age, which means treating people differently by who they are."),
             voice="Young players score more than their ratings predict, older players less. "
                   "The best known fixes use age, which treats people differently by who they are.", min=7),
        dict(card=("Our question", "Can an agent fix ratings without using age, sex or nationality?",
                   "Only results, rating level and time away. Tested on <b>1.5 million real games</b>."),
             voice="So we asked: can an AI agent fix ratings using only results, rating level and time away?", min=5),
        dict(scroll="h2:nth-of-type(2)", tag="The harness",
             cap="Memory → diagnose → hypothesis → replay 1.5M games → fairness gate → self-checked report → locked holdout",
             voice="Here's the harness. The agent reads its notebook, diagnoses where ratings miss, writes a rule, "
                   "and the harness replays it on one and a half million games, month by month.", min=8),
        dict(scroll="#try", tag="Try a rule · live", act="penalty",
             cap="Return-from-break penalties look more accurate… but the fairness gate blocks them.",
             voice="Penalising players who return from a break looks more accurate. But the fairness gate blocks it: "
                   "it mis-rates Chinese and Indian players.", min=7),
        dict(scroll="#try", tag="Try a rule · live", act="fair",
             cap="An age-blind rule instead: wider table, more K for low-rated players. Better in 8 of 8 seasons, fairness passes.",
             voice="An age-blind rule does better: a wider table and faster updates for low-rated players. "
                   "Better in every season, and fair to every group.", min=7),
        dict(scroll="#play", up=70, tag="The agent at work", act="replay",
             cap=f"A recorded run: {f['n_exp']} experiments, each a hypothesis tested on real games.",
             voice="This is a real run. Every step is a hypothesis, a rule, and a score on real games.", min=9),
        dict(scroll="#catches", tag="Guardrails in code, not prompts",
             cap="Protected inputs rejected · unfair rules blocked · invented numbers sent back · crashes resumed from memory",
             voice="Every guardrail is code, not a prompt. Protected inputs are rejected, unfair rules are blocked, "
                   "and a report with an invented number is sent back.", min=8),
        dict(scroll="#leader", tag="Locked holdout · scored once",
             cap=(f"On 3 hidden seasons the agent's rule beats FIDE ({pct(f['agent_h'])}) "
                  f"and the human table fix ({pct(f['table_h'])}), and stays fair." if f.get("agent_h") is not None else ""),
             voice="Then, exactly once, the hidden seasons. The agent's rule beats FIDE's rules and the human table fix, "
                   "and stays fair.", min=7),
        dict(scroll="#studycard", tag="Agent vs random search", cap=study_line, voice=study_voice, min=9),
        dict(scroll="#bias", tag="Bias test", up=20,
             cap="Shuffle every player's age, sex and federation: predictions don't change by a single bit.",
             voice="And our bias test: shuffle every player's age, sex and federation, and the predictions don't change at all.",
             min=7),
        dict(card=("roadtoycmu", "Rating Lab",
                   "Team SlopMaxxer's · Aditya Sharma, Ayush Kakkar<br>rating-lab-slopmaxxers.vercel.app<br>"
                   "<span style='font-size:20px'>Built on Nipun Anand's fide-rating-research, with permission. Not endorsed by FIDE.</span>"),
             voice="Rating Lab. Fairer ratings, tested on real games, with a harness that keeps the agent honest.", min=6),
    ]


def tts(text, path):
    subprocess.run(["say", "-v", VOICE, "-r", RATE, "-o", path, text], check=True)
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def serve():
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=DOCS)
    handler.log_message = lambda *a, **k: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP, exist_ok=True)
    f = facts()
    bs = beats(f)
    for i, b in enumerate(bs):
        b["audio"] = os.path.join(TMP, f"beat{i:02d}.aiff")
        b["alen"] = tts(b["voice"], b["audio"])
        b["dur"] = max(b["min"], b["alen"] + 0.8)
    print("total", round(sum(b["dur"] for b in bs), 1), "s")
    srv = serve()
    with sync_playwright() as p:
        br = p.chromium.launch()
        ctx = br.new_context(viewport={"width": W, "height": H}, device_scale_factor=1,
                             record_video_dir=TMP, record_video_size={"width": W, "height": H},
                             color_scheme="light")
        page = ctx.new_page()
        t_video = time.time()
        page.goto(f"http://127.0.0.1:{PORT}/", wait_until="networkidle")
        page.add_style_tag(content=OVERLAY_CSS)
        page.evaluate("""() => {const c=document.createElement('div');c.id='vcap';c.style.opacity=0;document.body.appendChild(c);
            const k=document.createElement('div');k.id='vcard';k.style.opacity=0;k.style.display='none';document.body.appendChild(k);}""")
        page.wait_for_timeout(800)
        starts = []
        for b in bs:
            if "card" in b:
                kicker, title, sub = b["card"]
                page.evaluate("""([k,t,s]) => {const c=document.getElementById('vcard');c.innerHTML=`<div class="k">${k}</div><h1>${t}</h1><p>${s}</p>`;
                    c.style.display='flex';requestAnimationFrame(()=>c.style.opacity=1);document.getElementById('vcap').style.opacity=0;}""",
                              [kicker, title, sub])
            else:
                page.evaluate("""() => {const c=document.getElementById('vcard');c.style.opacity=0;setTimeout(()=>c.style.display='none',500);}""")
                page.evaluate("""([sel,up]) => {const e=document.querySelector(sel);if(e){const y=e.getBoundingClientRect().top+scrollY-(up||90);
                    window.scrollTo({top:y,behavior:'smooth'});}}""", [b["scroll"], b.get("up", 90)])
                page.evaluate("""([tag,cap]) => {const c=document.getElementById('vcap');c.innerHTML=`<small>${tag}</small>${cap}`;c.style.opacity=cap?1:0;}""",
                              [b["tag"], b["cap"]])
            starts.append(time.time() - t_video)
            act = b.get("act")
            if act == "penalty":
                page.wait_for_timeout(1200)
                page.evaluate("""()=>{const s=document.querySelector('#rt');s.value='penalty';s.dispatchEvent(new Event('input'));}""")
            elif act == "fair":
                page.wait_for_timeout(800)
                page.evaluate("""()=>{const r=document.querySelector('#rt');r.value='off';r.dispatchEvent(new Event('input'));}""")
                for v in (4, 5):
                    page.wait_for_timeout(700)
                    page.evaluate(f"""()=>{{const d=document.querySelector('#dv');d.value={v};d.dispatchEvent(new Event('input'));}}""")
                page.wait_for_timeout(700)
                page.evaluate("""()=>{const k=document.querySelector('#kf');k.value='40';k.dispatchEvent(new Event('input'));}""")
            elif act == "replay":
                page.click("#play")
            elapsed = time.time() - t_video - starts[-1]
            page.wait_for_timeout(int(max(0.0, b["dur"] - elapsed) * 1000))
        page.wait_for_timeout(500)
        vid = page.video.path()
        ctx.close()
        br.close()
    srv.shutdown()
    t0 = starts[0]
    total = starts[-1] + bs[-1]["dur"] - t0
    silent = os.path.join(OUT, "rating-lab-demo-novoice.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.2f}", "-i", vid, "-t", f"{total:.2f}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-r", "30", silent], check=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", silent]
    for b in bs:
        cmd += ["-i", b["audio"]]
    filt = "".join(f"[{i + 1}:a]adelay={int((s - t0) * 1000)}:all=1[a{i}];" for i, s in enumerate(starts))
    filt += "".join(f"[a{i}]" for i in range(len(bs))) + f"amix=inputs={len(bs)}:normalize=0,apad[aout]"
    voiced = os.path.join(OUT, "rating-lab-demo.mp4")
    cmd += ["-filter_complex", filt, "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
            "-t", f"{total:.2f}", voiced]
    subprocess.run(cmd, check=True)
    print("wrote", voiced, "and", silent, f"({total:.1f}s)")


if __name__ == "__main__":
    main()
