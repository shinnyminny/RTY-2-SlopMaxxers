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
@keyframes up{from{opacity:0;transform:translateY(26px)}to{opacity:1;transform:none}}
@keyframes pop{0%{opacity:0;transform:scale(.92)}100%{opacity:1;transform:none}}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(143,196,178,.0)}30%{box-shadow:0 0 0 6px rgba(143,196,178,.85)}100%{box-shadow:0 0 0 14px rgba(143,196,178,0)}}
#vcard .k,#vcard h1,#vcard p,#vcard li,#vcard .big{opacity:0;animation:up .7s cubic-bezier(.2,.8,.2,1) forwards}
#vcard h1{animation-delay:.15s}#vcard p{animation-delay:.45s}
#vcard ul{list-style:none;padding:0;margin:22px 0 0;display:grid;gap:12px;max-width:980px;text-align:left}
#vcard li{font:500 25px/1.35 system-ui,sans-serif;color:#d8d7d0;background:#1d1f1c;border:1px solid #30322e;border-left:4px solid #8fc4b2;padding:12px 18px;border-radius:10px}
#vcard .big{font:700 110px/1 Anton,Impact,system-ui,sans-serif;color:#8fc4b2;margin:6px 0 14px;animation-name:pop}
#vcap.show{animation:up .55s cubic-bezier(.2,.8,.2,1)}
#vbar{position:fixed;top:0;left:0;height:5px;background:#8fc4b2;z-index:101;width:0;transition:width .4s linear}
.vhl{animation:pulse 1.4s ease-out 2;border-radius:12px}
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
    sc = (f"Given the same number of tries, brute-force search found rules that looked good but turned unfair on new data, "
          f"{r['n'] - r['fair_n']} out of {r['n']} times. The AI agent's rules stayed fair ({a['fair_n']}/{a['n']}) and were more accurate."
          if a and r else "")
    return [
        dict(card=("Chess, in one number", "Every chess player has a rating",
                   "One number for how strong they are. FIDE, the world chess federation, rates over a million players."), big=1000000, min=6.5),
        dict(card=("Why it matters", "That number decides real things",
                   "||Who earns titles like Grandmaster||Who wins prize money and gets into tournaments||Who plays for their country"),
             min=6.5),
        dict(card=("The problem", "The number is often wrong",
                   "||Young players are under-rated and older players over-rated||Players returning from a long break get the wrong number"
                   "||The rules behind it change rarely, mostly on gut feeling"), min=7.5),
        dict(card=("What we built", "Rating Lab",
                   "An AI agent that does the research itself. It invents new rating rules and tests every one on "
                   "<b>1.5 million real games</b>, then recommends the best one."), min=6.5),
        dict(card=("What makes it different", "Tested, not guessed",
                   "||Every idea is replayed month by month on a decade of real games||The final rule is judged on games the agent never saw"
                   "||Age, sex and nationality matter, so every rule is checked group by group and none may treat people differently by them"), min=8),
        dict(card=("Why this is hard", "An AI doing research can fool itself",
                   "||Try enough ideas and one looks good by pure luck||A rule can get more accurate while quietly hurting one group"
                   "||A report can quote numbers that aren't real"), min=8),
        dict(scroll="h2:nth-of-type(2)", tag="The harness: what keeps the AI honest",
             cap="Tools to test ideas · a notebook to remember · a loop that checks its own work · rules written in code it can't break",
             min=8),
        dict(scroll="#try", tag="Live example", act="penalty",
             cap="Idea: penalise players coming back from a break. More accurate on average, but unfair to players from China and India. Blocked automatically.",
             min=8.5),
        dict(scroll="#try", tag="Live example", act="fair",
             cap="A different rule: more accurate in 8 out of 8 seasons and within the fairness limit for every group. It passes.", min=6.5),
        dict(scroll="#play", up=70, tag="A real run", act="replay", hl="#feed",
             cap="The agent makes a guess, tests it on 1.5M games, reads the result, and tries a smarter idea next.", min=8),
        dict(scroll="#catches", tag="It checks its own work",
             cap="Made-up or misread numbers send its report back. When the AI service crashed, it resumed from its notebook.", min=7),
        dict(scroll="#studycard", tag="Why an AI agent, not brute force", cap=sc, min=9),
        dict(scroll="a[href='estimator.html']", up=140, tag="Bonus for online players",
             cap="Play on Lichess or Chess.com? See an honest estimate of your real-world rating range.", min=5.5),
        dict(card=("Impact · roadtoycmu", "Fairer ratings, proven on real games",
                   "A research agent that is tested, fair to every group, and honest about what it found."
                   "<br><span style='font-size:21px'>Rating Lab · Team SlopMaxxer's · rating-lab-slopmaxxers.vercel.app</span>"), min=6),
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
        b["alen"] = tts(b["voice"], b["audio"]) if os.environ.get("WITH_VOICE") else 0.0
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
            const vb=document.createElement('div');vb.id='vbar';document.body.appendChild(vb);const k=document.createElement('div');k.id='vcard';k.style.opacity=0;k.style.display='none';document.body.appendChild(k);}""")
        page.wait_for_timeout(800)
        starts = []
        for b in bs:
            if "card" in b:
                kicker, title, sub = b["card"]
                page.evaluate("""([k,t,s,big]) => {const c=document.getElementById('vcard');
                    const parts=s.split('||'); const p=parts[0]?`<p>${parts[0]}</p>`:''; 
                    const li=parts.slice(1).map((x,i)=>`<li style="animation-delay:${0.8+i*0.9}s">${x}</li>`).join('');
                    c.innerHTML=`<div class="k">${k}</div>${big?'<div class="big" id="vbig">0</div>':''}<h1>${t}</h1>${p}${li?'<ul>'+li+'</ul>':''}`;
                    c.style.display='flex';requestAnimationFrame(()=>c.style.opacity=1);document.getElementById('vcap').style.opacity=0;
                    if(big){const el=document.getElementById('vbig');const t0=performance.now();
                      const f=n=>{const q=Math.min(1,(n-t0)/1800);el.textContent=Math.round(big*(1-Math.pow(1-q,3))).toLocaleString('en-US')+(q>=1?'+':'');if(q<1)requestAnimationFrame(f)};requestAnimationFrame(f);}}""",
                              [kicker, title, sub, b.get("big", 0)])
            else:
                page.evaluate("""() => {const c=document.getElementById('vcard');c.style.opacity=0;setTimeout(()=>c.style.display='none',500);}""")
                page.evaluate("""([sel,up]) => {const e=document.querySelector(sel);if(e){const y=e.getBoundingClientRect().top+scrollY-(up||90);
                    window.scrollTo({top:y,behavior:'smooth'});}}""", [b["scroll"], b.get("up", 90)])
                page.evaluate("""([tag,cap,sel]) => {const c=document.getElementById('vcap');c.innerHTML=`<small>${tag}</small>${cap}`;c.style.opacity=cap?1:0;
                    c.classList.remove('show');void c.offsetWidth;c.classList.add('show');
                    document.querySelectorAll('.vhl').forEach(e=>e.classList.remove('vhl'));
                    const e=document.querySelector(sel); if(e){const t=e.closest('.card')||e; setTimeout(()=>t.classList.add('vhl'),900);}}""",
                              [b["tag"], b["cap"], b.get("hl", b["scroll"])])
            starts.append(time.time() - t_video)
            page.evaluate("(w)=>{document.getElementById('vbar').style.width=w+'%'}", round(100 * (len(starts)) / len(bs), 1))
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
    if os.environ.get("WITH_VOICE"):
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", silent]
        for b in bs:
            cmd += ["-i", b["audio"]]
        filt = "".join(f"[{i + 1}:a]adelay={int((s - t0) * 1000)}:all=1[a{i}];" for i, s in enumerate(starts))
        filt += "".join(f"[a{i}]" for i in range(len(bs))) + f"amix=inputs={len(bs)}:normalize=0,apad[aout]"
        cmd += ["-filter_complex", filt, "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-t", f"{total:.2f}",
                os.path.join(OUT, "rating-lab-demo.mp4")]
        subprocess.run(cmd, check=True)
    voiced = silent
    print("wrote", voiced, "and", silent, f"({total:.1f}s)")


if __name__ == "__main__":
    main()
