// Live spectator widget: a top-right "Live" button listing strong games happening now.
// Data: Lichess public API (official over-the-board broadcasts + Lichess TV), fetched by the
// viewer's browser on open. Nothing is stored. Clicking a game opens it on Lichess in a new window.
(() => {
  const API = "https://lichess.org";
  const MAX_EVENTS = 5;          // ongoing broadcast rounds to fetch games for (polite to the API)
  const TV = [["best", "Top rated"], ["classical", "Classical"], ["rapid", "Rapid"], ["blitz", "Blitz"]];
  const PIECES = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);

  const css = document.createElement("style");
  css.textContent = `
#lv-btn{position:fixed;top:14px;right:14px;z-index:50;display:flex;align-items:center;gap:8px;padding:8px 14px;border-radius:999px;
 border:1px solid var(--line,#ddd);background:var(--card,#fff);color:var(--ink,#111);font:600 14px/1 system-ui,sans-serif;cursor:pointer;
 box-shadow:0 4px 14px rgba(0,0,0,.12);animation:lvin .6s .4s cubic-bezier(.2,.8,.2,1.2) both}
#lv-btn::after{content:"";position:absolute;inset:-1px;border-radius:inherit;pointer-events:none;animation:lvring 1.8s 1.2s 3}
#lv-btn em{font:700 11px/1 system-ui,sans-serif;font-style:normal;letter-spacing:.06em;color:#fff;background:#d23c2c;padding:4px 6px;border-radius:4px}
#lv-btn i{width:8px;height:8px;border-radius:50%;background:#d23c2c;animation:lvp 1.6s infinite}
#lv-btn small{font-weight:500;color:var(--muted,#666)}
#lv-hint{position:fixed;top:60px;right:14px;z-index:50;max-width:min(300px,calc(100vw - 28px));padding:10px 12px;border-radius:10px;
 background:var(--ink,#111);color:var(--bg,#fff);font:500 13px/1.4 system-ui,sans-serif;box-shadow:0 8px 24px rgba(0,0,0,.25);cursor:pointer;
 animation:lvin .4s both;transition:opacity .4s}
#lv-hint::before{content:"";position:absolute;top:-6px;right:28px;border:6px solid transparent;border-top:0;border-bottom-color:var(--ink,#111)}
#lv-hint b{font-weight:700}
@keyframes lvp{50%{opacity:.3}}
@keyframes lvin{from{opacity:0;transform:translateY(-12px)}}
@keyframes lvring{0%{box-shadow:0 0 0 0 rgba(210,60,44,.55)}100%{box-shadow:0 0 0 14px rgba(210,60,44,0)}}
@media (prefers-reduced-motion:reduce){#lv-btn,#lv-btn::after,#lv-btn i,#lv-hint{animation:none}}
#lv-panel{position:fixed;top:58px;right:14px;z-index:50;width:min(380px,calc(100vw - 28px));max-height:calc(100vh - 80px);overflow:auto;
 background:var(--card,#fff);color:var(--ink,#111);border:1px solid var(--line,#ddd);border-radius:12px;padding:6px 14px 12px;
 box-shadow:0 12px 40px rgba(0,0,0,.2);font:14px/1.4 system-ui,sans-serif}
#lv-panel[hidden]{display:none}
#lv-panel h4{margin:12px 0 6px;font:600 .75rem/1 ui-monospace,Menlo,monospace;letter-spacing:.08em;text-transform:uppercase;color:var(--accent,#2f5d50)}
.lv-g{display:flex;gap:10px;align-items:center;width:100%;text-align:left;padding:8px;margin:0 -8px;border:0;border-radius:8px;
 background:none;color:inherit;font:inherit;cursor:pointer}
.lv-g:hover,.lv-g:focus-visible{background:var(--bg,#f4f4f4)}
.lv-g img,.lv-b{width:96px;height:96px;flex:none;border-radius:4px}
.lv-b{display:grid;grid-template:repeat(8,1fr)/repeat(8,1fr);overflow:hidden}
.lv-b span{display:flex;align-items:center;justify-content:center;font-size:11px;line-height:1}
.lv-b .l{background:#e8dcc4}.lv-b .d{background:#b28b62}
.lv-b .w{color:#fff;-webkit-text-stroke:.4px #000}.lv-b .k{color:#000}
.lv-g b{display:block;font-size:.9rem}
.lv-g small{display:block;color:var(--muted,#666);font-size:.8rem}
.lv-note{color:var(--muted,#666);font-size:.8rem;margin:10px 0 0}`;
  document.head.append(css);

  const btn = document.createElement("button");
  btn.id = "lv-btn";
  btn.setAttribute("aria-expanded", "false");
  btn.setAttribute("aria-controls", "lv-panel");
  btn.innerHTML = "<em>LIVE</em>Watch top games <small></small>";
  const panel = document.createElement("div");
  panel.id = "lv-panel";
  panel.hidden = true;
  document.body.append(btn, panel);

  const getJSON = url => fetch(url).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); });

  // Mini board from a FEN's piece field.
  function board(fen) {
    let html = "", i = 0;
    for (const ch of fen.split(" ")[0].replace(/\//g, "")) {
      const n = Number(ch);
      for (let k = 0; k < (n || 1); k++, i++) {
        const sq = (Math.floor(i / 8) + i) % 2 ? "d" : "l";
        html += n ? `<span class="${sq}"></span>`
          : `<span class="${sq} ${ch === ch.toUpperCase() ? "w" : "k"}">${PIECES[ch.toLowerCase()]}</span>`;
      }
    }
    return `<div class="lv-b" aria-hidden="true">${html}</div>`;
  }

  const who = p => `${p.title ? p.title + " " : ""}${p.name}${p.rating ? ` (${p.rating})` : ""}`;
  const avg = g => (g.players || []).reduce((s, p) => s + (p.rating || 0), 0) / 2;

  // Official over-the-board events with a round in progress; strongest live game of each.
  async function broadcasts() {
    const top = await getJSON(`${API}/api/broadcast/top`);
    const live = (top.active || []).filter(b => b.round?.ongoing)
      .sort((a, b) => (b.tour.tier || 0) - (a.tour.tier || 0)).slice(0, MAX_EVENTS);
    const rows = await Promise.all(live.map(async b => {
      const r = await getJSON(`${API}/api/broadcast/-/-/${b.round.id}`).catch(() => null);
      const games = (r?.games || []).filter(g => g.fen && g.players?.length === 2);
      const playing = games.filter(g => g.status === "*");
      const g = (playing.length ? playing : games).sort((x, y) => avg(y) - avg(x))[0];
      if (!g) return null;
      return { url: `${b.round.url}/${g.id}`, preview: board(g.fen),
        title: `${who(g.players[0])} – ${who(g.players[1])}`,
        sub: `${b.tour.name} · ${b.round.name}${g.status === "*" ? "" : ` · ${g.status}`}` };
    }));
    return rows.filter(Boolean);
  }

  // Lichess TV: the current featured online game per channel.
  async function tv() {
    const ch = await getJSON(`${API}/api/tv/channels`);
    const seen = new Set();
    return TV.map(([key, label]) => ch[key]).map((c, i) => {
      if (!c || seen.has(c.gameId)) return null;
      seen.add(c.gameId);
      return { url: `${API}/${c.gameId}`,
        preview: `<img src="${API}/game/export/gif/thumbnail/${esc(c.gameId)}.gif" alt="" loading="lazy">`,
        title: who({ ...c.user, rating: c.rating }), sub: `Lichess TV · ${TV[i][1]}` };
    }).filter(Boolean);
  }

  const list = (heading, rows, empty) => `<h4>${heading}</h4>` + (rows.length
    ? rows.map(r => `<button class="lv-g" data-url="${esc(r.url)}">${r.preview}<span><b>${esc(r.title)}</b><small>${esc(r.sub)}</small></span></button>`).join("")
    : `<p class="lv-note">${empty}</p>`);

  let loadedAt = 0;
  async function load() {
    if (Date.now() - loadedAt < 60_000) return;   // refresh at most once a minute
    loadedAt = Date.now();
    panel.innerHTML = `<p class="lv-note">Loading live games…</p>`;
    const [b, t] = await Promise.allSettled([broadcasts(), tv()]);
    const failed = "Couldn't reach Lichess right now.";
    panel.innerHTML =
      list("Tournaments live now", b.value || [], b.status === "rejected" ? failed : "No top over-the-board round is in progress right now.") +
      list("Top online games", t.value || [], t.status === "rejected" ? failed : "No featured games right now.") +
      `<p class="lv-note">Live data from the public Lichess API. Click a game to watch it on Lichess in a new window. Not part of the rating research.</p>`;
    btn.querySelector("small").textContent = b.value?.length ? b.value.length : "";
    if (b.status === "rejected" && t.status === "rejected") loadedAt = 0;  // allow a retry
    if (b.value?.length && !hinted && panel.hidden) showHint(b.value);
  }

  // One-time hint under the button so first-time visitors notice it; hides itself after 9s.
  let hinted = false, hint = null;
  function showHint(events) {
    hinted = true;
    const n = events.length;
    hint = document.createElement("div");
    hint.id = "lv-hint";
    hint.setAttribute("role", "status");
    hint.innerHTML = `<b>${n} chess tournament${n > 1 ? "s" : ""} being played right now.</b> Click to watch live.`;
    hint.addEventListener("click", () => btn.click());
    document.body.append(hint);
    setTimeout(hideHint, 9000);
  }
  function hideHint() {
    if (!hint) return;
    const h = hint; hint = null;
    h.style.opacity = "0";
    setTimeout(() => h.remove(), 400);
  }

  load();  // fetch once up front so the button can show how many events are live

  btn.addEventListener("click", () => {
    hideHint();
    panel.hidden = !panel.hidden;
    btn.setAttribute("aria-expanded", String(!panel.hidden));
    if (!panel.hidden) load();
  });
  panel.addEventListener("click", e => {
    const g = e.target.closest(".lv-g");
    if (g) window.open(g.dataset.url, "_blank", "noopener,width=1200,height=820");
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && !panel.hidden) { panel.hidden = true; btn.setAttribute("aria-expanded", "false"); btn.focus(); }
  });
})();
