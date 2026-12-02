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
        study_cap = (f"Same 12-experiment budget, hidden seasons: random search picks stayed fair {r['fair_n']}/{r['n']} "
                     f"(mean {pct(r['mean'])}). Agent picks stayed fair {a['fair_n']}/{a['n']} (mean {pct(a['mean'])}).")
        study_voice = (f"And here's why it needs an agent, not a for-loop. With the same budget, random search found rules that looked "
                       f"great, then broke fairness on new seasons, {r['n']} times out of {r['n']}. The agent's picks held up, "
                       f"and were more accurate.")
    else:
        study_cap = study_voice = "Every pick is scored once on seasons nobody saw."
    return [
        dict(card=("RTY Buildathon #2 · Track 02 Research", "Rating Lab",
                   "An AI research lab that invents, tests and stress-tests chess rating rules on <b>1.5 million real games</b>."),
             voice="Ratings decide titles, prize money and national team places for a million chess players. "
                   "Improving the formula is hard research, so we built an agent harness to do it.", min=7),
        dict(card=("Why this is hard", "An agent doing real research can fool itself",
                   "Every idea must be replayed month by month over a decade of games · try enough rules and one looks good "
                   "by luck · accuracy can quietly come at one group's expense · a report can quote numbers that aren't real"),
             voice="Why is it hard? Every idea has to be replayed month by month over a decade of games. "
                   "Try enough rules and one looks good by luck. A rule can get more accurate while quietly hurting one group. "
                   "And a report can quote numbers that aren't real.", min=9),
        dict(scroll="h2:nth-of-type(2)", tag="The harness",
             cap="Tools · memory · a loop that checks its own work · guardrails enforced in code, not prompts",
             voice="So the harness gives the model real tools: a diagnosis tool and a replay of one and a half million games. "
                   "A lab notebook for memory. A loop that checks its own work. And guardrails written in code.", min=9),
        dict(scroll="#try", tag="Fair to every player · audited live", act="penalty",
             cap="Every rule is audited across age groups, sex and 12 federations. This one is more accurate, and it's blocked.",
             voice="Every rule is audited for every group of players. This one is more accurate on average, "
                   "but it would mis-rate Chinese and Indian players, so the gate blocks it.", min=8),
        dict(scroll="#try", tag="Fair to every player · audited live", act="fair",
             cap="This one is better in 8 of 8 seasons and stays within the fairness limit for every group, so it passes.",
             voice="This rule is better in every season and stays within the fairness limit for every group, so it passes.", min=6),
        dict(scroll="#play", up=70, tag="A real run", act="replay",
             cap=f"Diagnose → hypothesis → replay 1.5M games → fairness audit → notebook. {f['n_exp']} experiments.",
             voice="Here's a real run. The agent diagnoses where ratings miss, states a hypothesis, writes a rule, "
                   "and the harness replays it and audits it.", min=8),
        dict(scroll="#catches", tag="It checks its own work",
             cap="Invented or misread numbers send the report back · duplicates answered from memory · crashed runs resume from the notebook",
             voice="It checks its own work. A report with an invented or misread number is sent back. "
                   "When the model API crashed, the run resumed from its notebook.", min=8),
        dict(scroll="#leader", tag="Locked holdout · scored once",
             cap=(f"Three seasons the agent never saw: its rule beats FIDE ({pct(f['agent_h'])}) and the human table fix "
                  f"({pct(f['table_h'])})." if f.get("agent_h") is not None else ""),
             voice="The last three seasons are locked. They're scored once, at the end, so the agent can't overfit.", min=6),
        dict(scroll="#studycard", tag="Why an agent, not a for-loop", cap=study_cap, voice=study_voice, min=10),
        dict(scroll="a[href='estimator.html']", up=120, tag="Add-on",
             cap="Play online? Estimate your FIDE range from Lichess, with honest uncertainty.",
             voice="And for online players: estimate your FIDE range from your Lichess account, with honest uncertainty.",
             min=5),
        dict(card=("roadtoycmu", "Rating Lab",
                   "Team SlopMaxxer's · Aditya Sharma, Ayush Kakkar<br>rating-lab-slopmaxxers.vercel.app<br>"
                   "<span style='font-size:20px'>Built on Nipun Anand's fide-rating-research, with permission. Not endorsed by FIDE.</span>"),
             voice="Rating Lab. Hard research, done by an agent, kept honest by its harness.", min=5),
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
                page.evaluate("()=>document.querySelector('#play').click()")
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
