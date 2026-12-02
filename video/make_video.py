"""Render the demo video from the live results page, by code.

A headless browser opens the site, scrolls through scripted beats, clicks the
real controls and records the screen at 1080p. There is no voiceover: each
caption stays on screen for as long as it takes to read (READ_CPS characters a
second, slower for number-heavy lines). Animations are CSS added to the page.
Sound is a generated music bed plus a few UI effects (video/sfx/), each placed
at the moment its event happened in the recording. ffmpeg stitches the result.

  .venv/bin/python video/make_video.py      # -> video/out/rating-lab-demo.mp4
Numbers in captions are read from docs/data/*.json, so a re-render picks up new results.
"""
import functools
import http.server
import json
import os
import re
import shutil
import subprocess
import threading
import time

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DOCS = os.path.join(ROOT, "docs")
SFX = os.path.join(HERE, "sfx")
OUT = os.path.join(HERE, "out")
TMP = os.path.join(OUT, "tmp")
W, H, SCALE = 1920, 1080, 1.5         # recorded at 1920x1080; page zoomed 1.5x so it lays out like 1280x720
PORT = 8811
READ_CPS = 17                         # subtitle-standard reading speed, chars/second
NUM_CPS = 13                          # slower for lines full of numbers
# ponytail: per-file gains tuned by ear for the current sfx/; re-tune if a sound is regenerated
SFX_GAIN = {"whoosh": 0.55, "click": 0.9, "tick": 4.0, "chime": 0.5}
MUSIC_GAIN = 0.32

OVERLAY_CSS = """
:root{--v-ink:#1d1d1b;--v-paper:#f7f6f2;--v-acc:#2f5d50;--v-mute:#6b6a65;--v-line:#d9d6cc;
 --v-serif:'New York','Iowan Old Style',Charter,Georgia,serif;--v-mono:ui-monospace,SFMono-Regular,Menlo,monospace}
html{scroll-behavior:auto!important}
@keyframes vrise{from{opacity:0;transform:translateY(.55em);filter:blur(6px)}to{opacity:1;transform:none;filter:none}}
@keyframes vfade{from{opacity:0}to{opacity:1}}
@keyframes vdraw{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes vdrawy{from{transform:scaleY(0)}to{transform:scaleY(1)}}
@keyframes vring{from{outline-offset:22px;outline-color:rgba(47,93,80,0)}to{outline-offset:8px;outline-color:rgba(47,93,80,.9)}}
@keyframes vpulse{0%,100%{opacity:.35}50%{opacity:1}}

/* persistent chrome */
#vchrome{position:fixed;inset:0;pointer-events:none;z-index:98;font:500 11px/1 var(--v-mono);letter-spacing:.14em;
 text-transform:uppercase;color:var(--v-mute)}
#vchrome::before{content:"";position:absolute;left:0;right:0;top:0;height:54px;
 background:linear-gradient(var(--v-paper) 55%,rgba(247,246,242,0))}
#vchrome .tl{position:absolute;z-index:1;left:28px;top:20px;display:flex;gap:10px;align-items:center}
#vchrome .tl i{width:7px;height:7px;border-radius:50%;background:var(--v-acc);animation:vpulse 2.4s ease-in-out infinite}
#vchrome .tr{position:absolute;z-index:1;right:28px;top:20px}
#vchrome .bar{position:absolute;left:0;bottom:0;height:2px;background:var(--v-acc);width:0;transition:width .9s cubic-bezier(.2,.7,.2,1)}

/* lower-third caption */
#vcap{position:fixed;left:28px;bottom:30px;width:min(760px,62vw);z-index:99;background:rgba(251,250,247,.94);
 backdrop-filter:blur(14px) saturate(1.2);-webkit-backdrop-filter:blur(14px) saturate(1.2);border:1px solid var(--v-line);
 border-radius:4px;padding:16px 22px 18px 24px;box-shadow:0 18px 50px -20px rgba(29,29,27,.28);transition:opacity .45s,transform .45s;
 color:var(--v-ink)}
#vcap::before{content:"";position:absolute;left:0;top:14px;bottom:14px;width:2px;background:var(--v-acc);transform-origin:top;
 animation:vdrawy .7s cubic-bezier(.2,.7,.2,1) both}
#vcap .t{font:500 10.5px/1 var(--v-mono);letter-spacing:.16em;text-transform:uppercase;color:var(--v-acc);display:flex;gap:12px;
 align-items:center;margin-bottom:10px;animation:vfade .5s both}
#vcap .t span{color:var(--v-mute)}
#vcap .t hr{flex:0 0 36px;border:0;border-top:1px solid var(--v-line);margin:0;transform-origin:left;animation:vdraw .8s .15s both}
#vcap .c{font:400 21px/1.42 var(--v-serif);letter-spacing:-.005em}
#vcap .c em{font-style:normal;color:var(--v-acc);font-weight:600}
#vcap .w{display:inline-block;animation:vrise .6s cubic-bezier(.2,.7,.2,1) both}

/* full-screen chapter card */
#vcard{position:fixed;inset:0;background:var(--v-paper);color:var(--v-ink);z-index:100;display:none;transition:opacity .6s}
#vcard .grid{position:absolute;inset:0;background-image:linear-gradient(var(--v-line) 1px,transparent 1px),
 linear-gradient(90deg,var(--v-line) 1px,transparent 1px);background-size:80px 80px;opacity:.28;
 -webkit-mask-image:radial-gradient(ellipse at 30% 50%,#000 10%,transparent 70%);mask-image:radial-gradient(ellipse at 30% 50%,#000 10%,transparent 70%);
 animation:vfade 1.4s both}
#vcard .in{position:absolute;left:120px;right:120px;top:50%;transform:translateY(-50%)}
#vcard .k{font:500 12px/1 var(--v-mono);letter-spacing:.18em;text-transform:uppercase;color:var(--v-acc);display:flex;align-items:center;
 gap:14px;margin-bottom:30px;animation:vfade .6s both}
#vcard .k span{color:var(--v-mute)}
#vcard .k hr{width:60px;border:0;border-top:1px solid var(--v-acc);margin:0;transform-origin:left;animation:vdraw .9s .2s both}
#vcard h1{font:400 66px/1.06 var(--v-serif);letter-spacing:-.025em;margin:0 0 26px;max-width:980px}
#vcard h1 .w{display:inline-block;animation:vrise .8s cubic-bezier(.2,.7,.2,1) both}
#vcard p{font:400 21px/1.55 system-ui,-apple-system,sans-serif;color:var(--v-mute);margin:0;max-width:760px;animation:vrise .8s both}
#vcard p b{color:var(--v-ink);font-weight:600}
#vcard .stats{display:flex;gap:64px;margin-top:38px}
#vcard .stat{border-top:1px solid var(--v-ink);padding-top:14px;min-width:220px;animation:vrise .8s both}
#vcard .stat b{display:block;font:300 64px/1 var(--v-serif);letter-spacing:-.03em;font-variant-numeric:tabular-nums}
#vcard .stat small{display:block;margin-top:10px;font:500 11px/1.4 var(--v-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--v-mute)}
#vcard .foot{position:absolute;left:120px;bottom:56px;font:500 11px/1.6 var(--v-mono);letter-spacing:.12em;text-transform:uppercase;
 color:var(--v-mute);animation:vfade 1s both}

/* focus ring on the element a beat is about */
.vfocus{outline:1.5px solid rgba(47,93,80,.9);outline-offset:8px;border-radius:8px;animation:vring .9s cubic-bezier(.2,.7,.2,1) both}
"""

# Runs in the page: helpers the beat loop calls.
PAGE_JS = r"""() => {
  const add=(id,html)=>{const d=document.createElement('div');d.id=id;d.innerHTML=html||'';document.body.appendChild(d);return d;};
  add('vchrome','<div class="tl"><i></i>Rating Lab · research demo</div><div class="tr" id="vidx"></div><div class="bar" id="vbar"></div>');
  const cap=add('vcap');cap.style.opacity=0;
  add('vcard');
  const words=(s,cls,step,delay)=>{let i=0;return s.split(/(<[^>]+>|\s+)/).map(t=>{
      if(!t||/^\s+$/.test(t)||t.startsWith('<'))return t;
      return `<span class="${cls}" style="animation-delay:${(delay+i++*step).toFixed(2)}s">${t}</span>`;}).join('');};
  window.V={
    chrome(i,n){document.getElementById('vidx').textContent=String(i).padStart(2,'0')+' / '+String(n).padStart(2,'0');
      document.getElementById('vbar').style.width=(100*i/n)+'%';},
    card(k,idx,t,s,stats,foot){
      const c=document.getElementById('vcard');
      const st=(stats||[]).map((x,j)=>`<div class="stat" style="animation-delay:${1.1+j*.15}s"><b data-to="${x[0]}" data-dec="${x[1]}" data-pre="${x[2]}">0</b><small>${x[3]}</small></div>`).join('');
      c.innerHTML=`<div class="grid"></div><div class="in"><div class="k"><span>${idx}</span><hr>${k}</div>
        <h1>${words(t,'w',.07,.25)}</h1><p style="animation-delay:.9s">${s}</p>${st?`<div class="stats">${st}</div>`:''}</div>
        ${foot?`<div class="foot">${foot}</div>`:''}`;
      c.style.display='block';c.style.opacity=0;requestAnimationFrame(()=>c.style.opacity=1);
      document.getElementById('vcap').style.opacity=0;V.unfocus();
      c.querySelectorAll('.stat b').forEach(b=>{const to=+b.dataset.to,dec=+b.dataset.dec,pre=b.dataset.pre;const t0=performance.now()+1100;
        const f=now=>{const p=Math.min(1,Math.max(0,(now-t0)/1400));const e=1-Math.pow(1-p,3);
          b.textContent=pre+(to*e).toFixed(dec);if(p<1)requestAnimationFrame(f);};requestAnimationFrame(f);});
    },
    uncard(){const c=document.getElementById('vcard');c.style.opacity=0;setTimeout(()=>c.style.display='none',600);},
    caption(tag,idx,text){const c=document.getElementById('vcap');
      if(!text){c.style.opacity=0;return;}
      c.innerHTML=`<div class="t">${tag}<hr><span>${idx}</span></div><div class="c">${words(text,'w',.025,.2)}</div>`;
      c.style.opacity=1;},
    focus(sel){V.unfocus();const e=document.querySelector(sel);if(e)e.classList.add('vfocus');},
    unfocus(){document.querySelectorAll('.vfocus').forEach(e=>e.classList.remove('vfocus'));},
  };
}"""


def pct(v):
    return f"{v:+.2f}%".replace("-", "−")


def facts():
    run = json.load(open(os.path.join(DOCS, "data", "run.json")))
    h = {e["who"]: e["holdout"]["brier_vs_fide_pct"] for e in run.get("holdout", [])}
    f = {"agent_h": h.get("agent"), "table_h": next((v for k, v in h.items() if k.startswith("human")), None),
         "n_exp": sum(1 for e in run["notebook"] if e.get("status") == "ok")}
    sp = os.path.join(DOCS, "data", "study.json")
    if os.path.exists(sp):
        f["study"] = json.load(open(sp))["groups"]
    return f


def beats(f):
    study = f.get("study", {})
    a, r = study.get("agent"), study.get("random search")
    if a and r:
        study_line = (f"{a['n']} agent runs vs {r['n']} random searches, same budget, hidden seasons: "
                      f"agent mean <em>{pct(a['mean'])}</em>, {a['fair_n']}/{a['n']} still fair; "
                      f"random search <em>{pct(r['mean'])}</em>, {r['fair_n']}/{r['n']} still fair.")
    else:
        study_line = "Every pick is scored once on seasons nobody saw, and the result is published as it comes out."
    hold = (f"On 3 hidden seasons the agent's rule beats FIDE (<em>{pct(f['agent_h'])}</em>) "
            f"and the human table fix ({pct(f['table_h'])}), and stays fair." if f.get("agent_h") is not None else "")
    return [
        dict(card=("RTY Buildathon #2 · Track 02 Research", "Rating Lab",
                   "An AI research agent that designs fairer, more accurate chess rating rules — "
                   "without using age, sex or nationality."), min=5.5),
        dict(card=("The problem", "Ratings miss by who you are",
                   "Young players beat their ratings; older players fall short. The best known fixes use age, "
                   "which means treating people differently by who they are."),
             stats=[(3.5, 1, "+", "points · under-21 vs FIDE"), (4.1, 1, "−", "points · over-50 vs FIDE")], min=8),
        dict(card=("Our question", "Can an agent fix ratings without age, sex or nationality?",
                   "Only results, rating level and time away. Tested on <b>1.5 million real games</b>."),
             stats=[(1.5, 1, "", "million games replayed"), (0, 0, "", "protected inputs used")], min=7),
        dict(scroll="h2:nth-of-type(2)", focus=".loop", tag="The harness",
             cap="Memory → diagnose → hypothesis → replay <em>1.5M games</em> → fairness gate → self-checked report → locked holdout",
             min=6),
        dict(scroll="#try", focus="#try", tag="Try a rule · live", act="penalty",
             cap="Return-from-break penalties look more accurate… but the <em>fairness gate blocks them</em>.", min=6),
        dict(scroll="#try", focus="#try", tag="Try a rule · live", act="fair",
             cap="An age-blind rule instead: wider table, more K for low-rated players. "
                 "<em>Better in 8 of 8 seasons</em>, fairness passes.", min=7),
        dict(scroll="#play", up=70, tag="The agent at work", act="replay",
             cap=f"A recorded run: <em>{f['n_exp']} experiments</em>, each a hypothesis tested on real games.", min=10),
        dict(scroll="#catches", focus="#catches", tag="Guardrails in code, not prompts",
             cap="Protected inputs rejected · unfair rules blocked · invented numbers sent back · crashes resumed from memory",
             min=6),
        dict(scroll="#leader", focus="#leader", tag="Locked holdout · scored once", cap=hold, sfx="chime", num=True, min=6),
        dict(scroll="#studycard", focus="#studycard", tag="Agent vs random search", cap=study_line, num=True, min=7),
        dict(scroll="#bias", up=20, tag="Bias test",
             cap="Shuffle every player's age, sex and federation: <em>predictions don't change by a single bit</em>.", min=6),
        dict(card=("Team SlopMaxxer's", "Rating Lab",
                   "Fairer ratings, tested on real games, with a harness that keeps the agent honest.<br>"
                   "<b>rating-lab-slopmaxxers.vercel.app</b>"),
             foot="Aditya Sharma · Ayush Kakkar &nbsp;—&nbsp; built on Nipun Anand's fide-rating-research, with permission. "
                  "Not endorsed by FIDE.", sfx="chime", min=7),
    ]


def read_time(b):
    """Seconds a viewer needs: entrance animation + reading + a beat to settle."""
    if "card" in b:
        k, t, s = b["card"]
        text = " ".join([t, s, b.get("foot", "")] + [x[3] for x in b.get("stats", [])])
        lead = 1.6                     # headline words and stats animate in first
    else:
        text, lead = b["cap"], 0.9
    chars = len(re.sub(r"<[^>]+>|&nbsp;", " ", text).strip())
    return max(b["min"], lead + chars / (NUM_CPS if b.get("num") else READ_CPS) + 1.2)


def serve():
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=DOCS)
    handler.log_message = lambda *a, **k: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def smooth_scroll(page, sel, up):
    """Eased scroll we control (the page's own smooth scroll is too quick to read)."""
    page.evaluate("""([sel,up]) => new Promise(res=>{const e=document.querySelector(sel);if(!e)return res();
        const y0=scrollY,y1=Math.max(0,e.getBoundingClientRect().top+scrollY-(up||90)),d=1100,t0=performance.now();
        const f=n=>{const p=Math.min(1,(n-t0)/d),k=p<.5?4*p*p*p:1-Math.pow(-2*p+2,3)/2;scrollTo(0,y0+(y1-y0)*k);
          p<1?requestAnimationFrame(f):res();};requestAnimationFrame(f);})""", [sel, up])


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP, exist_ok=True)
    music = os.path.join(SFX, "music.mp3")
    bs = beats(facts())
    for b in bs:
        b["dur"] = read_time(b)
    print("planned", round(sum(b["dur"] for b in bs), 1), "s:", [round(b["dur"], 1) for b in bs])
    n = len(bs)
    events = []                                    # (seconds into recording, sfx name)
    srv = serve()
    with sync_playwright() as p:
        br = p.chromium.launch()
        ctx = br.new_context(viewport={"width": W, "height": H},
                             record_video_dir=TMP, record_video_size={"width": W, "height": H},
                             color_scheme="light")
        page = ctx.new_page()
        t_video = time.time()
        now = lambda: time.time() - t_video
        page.goto(f"http://127.0.0.1:{PORT}/", wait_until="networkidle")
        page.add_style_tag(content=OVERLAY_CSS + f"html{{zoom:{SCALE}}}")
        page.evaluate(PAGE_JS)
        page.wait_for_timeout(800)
        starts = []
        for i, b in enumerate(bs, 1):
            idx = f"{i:02d} / {n:02d}"
            page.evaluate("([i,n]) => V.chrome(i,n)", [i, n])
            if "card" in b:
                k, t, s = b["card"]
                page.evaluate("(a) => V.card(...a)", [k, idx, t, s, b.get("stats"), b.get("foot")])
                starts.append(now())
                events.append((starts[-1], "whoosh"))
            else:
                was_card = i > 1 and "card" in bs[i - 2]
                if was_card:
                    page.evaluate("V.uncard()")
                page.evaluate("V.caption('',0,'')")
                page.evaluate("V.unfocus()")
                starts.append(now())
                if was_card or bs[i - 2].get("scroll") != b["scroll"]:
                    events.append((starts[-1], "whoosh"))
                    smooth_scroll(page, b["scroll"], b.get("up", 90))
                if b.get("focus"):
                    page.evaluate("(s) => V.focus(s)", b["focus"])
                page.evaluate("(a) => V.caption(...a)", [b["tag"], idx, b["cap"]])
            if b.get("sfx"):
                events.append((now() + 0.6, b["sfx"]))
            act = b.get("act")
            if act == "penalty":
                page.wait_for_timeout(1400)
                page.evaluate("""()=>{const s=document.querySelector('#rt');s.value='penalty';s.dispatchEvent(new Event('input'));}""")
                events.append((now(), "click"))
            elif act == "fair":
                page.wait_for_timeout(900)
                page.evaluate("""()=>{const r=document.querySelector('#rt');r.value='off';r.dispatchEvent(new Event('input'));}""")
                events.append((now(), "click"))
                for v in (4, 5):
                    page.wait_for_timeout(700)
                    page.evaluate(f"""()=>{{const d=document.querySelector('#dv');d.value={v};d.dispatchEvent(new Event('input'));}}""")
                    events.append((now(), "click"))
                page.wait_for_timeout(700)
                page.evaluate("""()=>{const k=document.querySelector('#kf');k.value='40';k.dispatchEvent(new Event('input'));}""")
                events.append((now(), "click"))
            elif act == "replay":
                page.wait_for_timeout(500)
                page.click("#play")
                t_click = now()
                events.append((t_click, "click"))
                k = 1                                  # the page appends one feed item every 900 ms
                while 0.9 * k < b["dur"] - 1.0:
                    events.append((t_click + 0.9 * k, "tick"))
                    k += 1
            elapsed = now() - starts[-1]
            page.wait_for_timeout(int(max(0.0, b["dur"] - elapsed) * 1000))
        page.wait_for_timeout(600)
        vid = page.video.path()
        ctx.close()
        br.close()
    srv.shutdown()

    t0 = starts[0]
    total = starts[-1] + bs[-1]["dur"] - t0
    silent = os.path.join(TMP, "silent.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.2f}", "-i", vid, "-t", f"{total:.2f}",
                    "-vf", "fade=in:st=0:d=0.6,fade=out:st=%.2f:d=1.2" % (total - 1.2),
                    "-c:v", "libx264", "-preset", "slow", "-pix_fmt", "yuv420p", "-crf", "16", "-r", "30", silent], check=True)

    cmd = ["ffmpeg", "-y", "-v", "error", "-i", silent, "-stream_loop", "-1", "-i", music]
    filt = (f"[1:a]atrim=0:{total:.2f},volume={MUSIC_GAIN},afade=t=in:d=2,"
            f"afade=t=out:st={total - 4:.2f}:d=4[m];")
    names = sorted({e for _, e in events})
    for j, nm in enumerate(names):
        cmd += ["-i", os.path.join(SFX, f"{nm}.mp3")]
    labels = []
    for j, (t, nm) in enumerate(e for e in events if e[0] - t0 < total - 0.3):
        src = 2 + names.index(nm)
        filt += f"[{src}:a]volume={SFX_GAIN[nm]},adelay={max(0, int((t - t0) * 1000))}:all=1[e{j}];"
        labels.append(f"[e{j}]")
    filt += "[m]" + "".join(labels) + f"amix=inputs={len(labels) + 1}:normalize=0:duration=first,"
    filt += "alimiter=limit=0.89,loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
    out = os.path.join(OUT, "rating-lab-demo.mp4")
    cmd += ["-filter_complex", filt, "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-ar", "48000", "-t", f"{total:.2f}", out]
    subprocess.run(cmd, check=True)
    json.dump({"starts": [s - t0 for s in starts], "durs": [b["dur"] for b in bs],
               "events": [(round(t - t0, 2), e) for t, e in events]}, open(os.path.join(TMP, "timeline.json"), "w"))
    print("wrote", out, f"({total:.1f}s, {len(labels)} sound cues)")


if __name__ == "__main__":
    main()
