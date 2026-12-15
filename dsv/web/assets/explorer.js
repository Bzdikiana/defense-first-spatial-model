/* Defensive Cover Explorer: any match, any moment; drag players or the ball to see what the model makes of it. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const lerp = (a, b, t) => a + (b - a) * t;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const pct = (v) => `${(100 * v).toFixed(v < 0.1 ? 1 : 0)}%`;
  const IX = window.DSV && window.DSV.index;

  if (!IX || !IX.matches || !IX.matches.length) {
    $("loading").textContent = "No match data found next to this page (data/index.js). Build the site with: python -m dsv site";
    return;
  }
  const M = IX.model;
  const S = { m: null, r: 0, frac: 0, playing: false, speed: 1, layer: "field", map: "xg", view: "2d", yaw: -0.35, tilt: 0.62,
              edit: null, still: false, react: false, last: 0, story: null };
  const cache = new Map();
  const V = (name, r) => DSV.value(S.m, name, r);
  const possOf = (r) => S.m.poss[S.m.cols.poss[r]];
  const frameOf = (r) => S.m.cols.frame[r];
  const player = (pid) => { const s = S.m.byId.get(pid); return s == null ? null : S.m.roster[s]; };
  const pname = (pid) => { const q = player(pid); return q ? `#${q.num ?? "?"} ${q.name}` : `player ${pid}`; };
  const teamName = (away, short) => (away ? (short ? S.m.away_short : S.m.away) : (short ? S.m.home_short : S.m.home));

  // ---------- analysis of a moment (cached), and of the moment on screen with the user's changes ----------
  function analysis(r) {
    if (cache.has(r)) return cache.get(r);
    const a = { mo: DSV.moment(S.m, r, null) };
    a.an = DSV.analyse(M, S.m, a.mo);
    cache.set(r, a);
    if (cache.size > 240) cache.delete(cache.keys().next().value);
    return a;
  }
  function current() {
    const e = S.edit;
    if (e && e.r === S.r) {
      if (!e.res) { const mo = DSV.moment(S.m, S.r, { ov: e.ov, ball: e.ball, still: S.still, react: S.react ? { ...M.react, keeper: M.xg.keeper } : null }); e.res = { mo, an: DSV.analyse(M, S.m, mo) }; }
      return e.res;
    }
    return analysis(S.r);
  }
  const edited = () => !!(S.edit && S.edit.r === S.r && (Object.keys(S.edit.ov).length || S.edit.ball));

  // ---------- match menu, stories ----------
  IX.matches.forEach((x) => {
    const o = document.createElement("option");
    o.value = x.id;
    o.textContent = `${x.date} · ${x.home_short} ${x.score[0] ?? ""}–${x.score[1] ?? ""} ${x.away_short}`;
    $("match").appendChild(o);
  });
  (IX.stories || []).forEach((s, k) => {
    const o = document.createElement("option"); o.value = String(k); o.textContent = s.title; $("story").appendChild(o);
  });
  if (!(IX.stories || []).length) $("story").closest("label").hidden = true;
  $("match").addEventListener("change", () => openMatch(+$("match").value, null));
  $("story").addEventListener("change", () => {
    const s = IX.stories[+$("story").value];
    if (s) openMatch(s.match_id, { f: s.frame, p: s.possession_id, story: s });
    $("story").value = "";
  });

  function openMatch(id, at) {
    setPlaying(false);
    S.m = null; cache.clear(); S.edit = null; S.story = (at && at.story) || null; stripCache = null;
    $("match").value = String(id);
    $("loading").hidden = false; $("loading").textContent = "Loading match…";
    return DSV.loadMatch(id).then((m) => {
      S.m = m; prepare(m);
      $("loading").hidden = true;
      if (at && at.f != null) goFrame(at.f, at.p, true);
      else { const best = m.poss.reduce((a, p) => (p.goal && !a ? p : a), null) || m.poss.reduce((a, p) => (p.peak > a.peak ? p : a)); go(Math.max(best.r0, best.peakRow - 3)); }
      return m;
    }).catch((err) => { $("loading").hidden = false; $("loading").textContent = String(err.message || err); });
  }

  function prepare(m) {
    m.poss.forEach((p) => {
      let best = p.r0;
      for (let r = p.r0; r <= p.r1; r++) if (DSV.value(m, "p_shot", r) > DSV.value(m, "p_shot", best)) best = r;
      p.peakRow = best; p.peak = DSV.value(m, "p_shot", best);
    });
    $("scoreline").textContent = `${m.home} ${m.score[0] ?? ""}–${m.score[1] ?? ""} ${m.away}`;
    $("sk-top").textContent = `Above the line: ${m.home_short} attacking`;
    $("sk-bot").textContent = `below: ${m.away_short} attacking`;
    const t = $("pteam"); t.innerHTML = "";
    [["both", "Both teams"], ["home", `${m.home_short} attacking`], ["away", `${m.away_short} attacking`]].forEach(([v, l]) => {
      const o = document.createElement("option"); o.value = v; o.textContent = l; t.appendChild(o);
    });
    buildMoments(); buildPossessions();
  }

  // ---------- navigation ----------
  function go(r, keepEdit) {
    if (!S.m) return;
    S.r = clamp(r, 0, S.m.N - 1); S.frac = 0;
    if (!keepEdit) S.edit = null;
    if (S.story && possOf(S.r).id !== S.story.possession_id) S.story = null;
    writeHash(); draw(); markLists();
  }
  function goFrame(frame, possId, keepStory) {
    const m = S.m; let best = 0, bd = Infinity;
    const p = possId != null ? m.poss.find((q) => q.id === possId) : null;
    const lo = p ? p.r0 : 0, hi = p ? p.r1 : m.N - 1;
    for (let r = lo; r <= hi; r++) { const d = Math.abs(m.cols.frame[r] - frame); if (d < bd) { bd = d; best = r; } }
    const story = keepStory ? S.story : null;
    go(best); if (story) { S.story = story; drawBlurb(); }
  }
  function step(dk) { setPlaying(false); go(S.r + dk); }
  function jumpPossession(dk) {
    setPlaying(false);
    const k = clamp(S.m.cols.poss[S.r] + dk, 0, S.m.poss.length - 1), p = S.m.poss[k];
    go(Math.max(p.r0, p.peakRow - 3));
  }
  $("goto").addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || !S.m) return;
    const mm = $("goto").value.trim().match(/^(\d{1,3})(?::(\d{1,2}))?$/);
    if (!mm) { $("goto").setCustomValidity("Type minutes:seconds, e.g. 52:55"); $("goto").reportValidity(); return; }
    $("goto").setCustomValidity("");
    const secs = +mm[1] * 60 + +(mm[2] || 0);
    let q = S.m.periods[0];
    for (const p of S.m.periods) if (secs >= 45 * 60 * (p[0] - 1)) q = p;
    goFrame(q[1] + (secs - 45 * 60 * (q[0] - 1)) * S.m.fps, null);
  });

  // ---------- link state in the hash ----------
  function writeHash() {
    if (!S.m || S.selftest) return;
    const h = [`m=${S.m.id}`, `f=${frameOf(S.r)}`, `p=${possOf(S.r).id}`];
    if (S.view !== "2d") h.push(`view=${S.view}`);
    if (S.map !== "xg") h.push(`map=${S.map}`);
    if (S.layer !== "field") h.push(`layer=${S.layer}`);
    if (S.view === "3d") h.push(`yaw=${S.yaw.toFixed(2)}`, `tilt=${S.tilt.toFixed(2)}`);
    if (edited()) {
      const mv = Object.entries(S.edit.ov).map(([id, v]) => `${id}:${v[0].toFixed(1)}:${v[1].toFixed(1)}`).join(",");
      if (mv) h.push(`mv=${mv}`);
      if (S.edit.ball) h.push(`b=${S.edit.ball[0].toFixed(1)}:${S.edit.ball[1].toFixed(1)}`);
      if (S.still) h.push("still=1");
      if (S.react) h.push("adj=1");
    }
    try { history.replaceState(null, "", "#" + h.join("&")); } catch (err) { /* some browsers block this for local files */ }
  }
  function readHash() {
    return Object.fromEntries(location.hash.replace(/^#/, "").split("&").filter(Boolean)
      .map((s) => { const j = s.indexOf("="); return j < 0 ? [s, ""] : [s.slice(0, j), decodeURIComponent(s.slice(j + 1))]; }));
  }
  $("copy").addEventListener("click", async () => {
    writeHash();
    try { await navigator.clipboard.writeText(location.href); $("copy").textContent = "Link copied"; }
    catch (err) { window.prompt("Copy this link:", location.href); }
    setTimeout(() => { $("copy").textContent = "Copy link to this moment"; }, 1600);
  });

  // ---------- segmented controls ----------
  function setSeg(id, key, v) {
    [...$(id).children].forEach((c) => c.setAttribute("aria-pressed", String(c.dataset.v === v)));
    S[key] = key === "speed" ? parseFloat(v) : v;
  }
  function seg(id, key) {
    $(id).addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      setSeg(id, key, b.dataset.v); legendLayer(); writeHash(); draw();
    });
  }
  seg("speed", "speed"); seg("layer", "layer"); seg("map", "map"); seg("view", "view");
  function legendLayer() {
    $("lg-layer").innerHTML = S.view === "3d" ? `<i class="ramp"></i>Danger left open, as height`
      : S.layer === "pc" ? `<i class="ramp" style="background: linear-gradient(90deg, var(--def), transparent, var(--att))"></i>Space each team would reach first`
      : S.layer === "none" ? "" : `<i class="ramp"></i>Danger left open`;
  }
  $("still").addEventListener("change", () => { S.still = $("still").checked; if (S.edit) S.edit.res = null; writeHash(); draw(); });
  $("react").addEventListener("change", () => { S.react = $("react").checked; if (S.edit) S.edit.res = null; writeHash(); draw(); });
  $("reset").addEventListener("click", () => { S.edit = null; writeHash(); draw(); });

  // ---------- canvases ----------
  function sizeCanvas(cv) {
    const r = cv.getBoundingClientRect(), d = window.devicePixelRatio || 1;
    if (cv.width !== Math.round(r.width * d) || cv.height !== Math.round(r.height * d)) {
      cv.width = Math.max(1, Math.round(r.width * d)); cv.height = Math.max(1, Math.round(r.height * d));
    }
    return { w: r.width, h: r.height, d };
  }
  function rgb(hex) {
    const m = hex.replace("#", ""); if (m.length !== 6) return [200, 120, 20];
    return [parseInt(m.slice(0, 2), 16), parseInt(m.slice(2, 4), 16), parseInt(m.slice(4, 6), 16)];
  }
  function zones18(v) {
    const G = S.m.G, z = new Array(18).fill(0), L = S.m.L, W = S.m.W;
    for (let c = 0; c < G.n; c++) {
      const ix = clamp(Math.floor((G.cx[c] + L / 2) / (L / 6)), 0, 5), iy = clamp(Math.floor((G.cy[c] + W / 2) / (W / 3)), 0, 2);
      z[iy * 6 + ix] += v[c];
    }
    return z;
  }
  // players and ball on screen: the moment's positions, eased toward the next moment while playing
  function scene(mo) {
    const r2 = S.r + 1;
    if (S.frac <= 0 || edited() || r2 >= S.m.N || S.m.cols.poss[r2] !== S.m.cols.poss[S.r]) return { pl: mo.players, ball: mo.ball };
    const nx = new Map(DSV.moment(S.m, r2, null).players.map((q) => [q.id, q])), t = S.frac, b2 = DSV.moment(S.m, r2, null).ball;
    return { pl: mo.players.map((q) => { const o = nx.get(q.id); return o ? Object.assign({}, q, { x: lerp(q.x, o.x, t), y: lerp(q.y, o.y, t) }) : q; }),
             ball: [lerp(mo.ball[0], b2[0], t), lerp(mo.ball[1], b2[1], t)] };
  }
  // open danger per 2 m cell at full colour: fixed, so colours compare across moments and matches
  const heatScale = () => (S.map === "xg" ? 0.004 : 0.0018);

  // ---------- 2D pitch ----------
  const pc = $("pitch"), ctx = pc.getContext("2d");
  const off = document.createElement("canvas"), octx = off.getContext("2d");
  let geom = null;
  function drawPitch() {
    if (!S.m) return;
    const { mo, an } = current();
    if (S.view === "3d") return draw3d(mo, an);
    const { w, h, d } = sizeCanvas(pc); const m = S.m, G = m.G, L = m.L, W = m.W;
    ctx.setTransform(d, 0, 0, d, 0, 0); ctx.clearRect(0, 0, w, h);
    const pad = 10, sc = Math.min((w - 2 * pad) / L, (h - 2 * pad) / W);
    const ox = (w - sc * L) / 2, oy = (h - sc * W) / 2;
    const X = (x) => ox + (x + L / 2) * sc, Y = (y) => oy + (W / 2 - y) * sc;
    geom = { sc, ox, oy, L, W };
    ctx.fillStyle = css("--turf"); ctx.fillRect(ox - 6, oy - 6, sc * L + 12, sc * W + 12);
    const open = S.map === "xg" ? an.oxg : an.oxt, scale = heatScale();
    if (S.layer === "field" || S.layer === "pc") {
      off.width = G.gx; off.height = G.gy;
      const img = octx.createImageData(G.gx, G.gy);
      const hot = rgb(css("--heat")), bad = rgb(css("--bad")), att = rgb(css("--att")), def = rgb(css("--def"));
      for (let r = 0; r < G.gy; r++) for (let c = 0; c < G.gx; c++) {
        const k = r * G.gx + c, o = ((G.gy - 1 - r) * G.gx + c) * 4;
        if (S.layer === "pc") {
          const v = an.pcAtt[k], col = v >= 0.5 ? att : def, s = Math.min(1, Math.abs(v - 0.5) * 2);
          img.data[o] = col[0]; img.data[o + 1] = col[1]; img.data[o + 2] = col[2]; img.data[o + 3] = Math.round(150 * s);
        } else {
          const v = Math.min(1, open[k] / scale), t = Math.min(1, v * 1.15);
          img.data[o] = Math.round(lerp(hot[0], bad[0], t)); img.data[o + 1] = Math.round(lerp(hot[1], bad[1], t));
          img.data[o + 2] = Math.round(lerp(hot[2], bad[2], t)); img.data[o + 3] = Math.round(235 * Math.pow(v, 0.55));
        }
      }
      octx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
      ctx.drawImage(off, X(-L / 2), Y(W / 2), sc * L, sc * W);
    } else if (S.layer === "zones") {
      const z = zones18(open), tot = z.reduce((s, v) => s + v, 0) || 1, mx = Math.max(...z) || 1;
      const hot = rgb(css("--heat")), bad = rgb(css("--bad"));
      ctx.font = `600 ${Math.max(11, sc * 2.6)}px ${css("--font-data")}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      for (let k = 0; k < 18; k++) {
        const zx = k % 6, zy = Math.floor(k / 6), v = z[k] / mx, x0 = -L / 2 + zx * L / 6, y0 = -W / 2 + zy * W / 3;
        const col = hot.map((h0, q) => Math.round(lerp(h0, bad[q], v)));
        ctx.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},${(0.85 * Math.pow(v, 0.55)).toFixed(3)})`;
        ctx.fillRect(X(x0), Y(y0 + W / 3), sc * L / 6, sc * W / 3);
        if (z[k] / tot >= 0.01) { ctx.fillStyle = css("--ink"); ctx.globalAlpha = 0.85; ctx.fillText(`${Math.round(100 * z[k] / tot)}%`, X(x0 + L / 12), Y(y0 + W / 6)); ctx.globalAlpha = 1; }
      }
      ctx.strokeStyle = css("--muted"); ctx.globalAlpha = 0.5; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
      for (let k = 1; k < 6; k++) { ctx.beginPath(); ctx.moveTo(X(-L / 2 + k * L / 6), Y(W / 2)); ctx.lineTo(X(-L / 2 + k * L / 6), Y(-W / 2)); ctx.stroke(); }
      for (let k = 1; k < 3; k++) { ctx.beginPath(); ctx.moveTo(X(-L / 2), Y(-W / 2 + k * W / 3)); ctx.lineTo(X(L / 2), Y(-W / 2 + k * W / 3)); ctx.stroke(); }
      ctx.setLineDash([]); ctx.globalAlpha = 1;
    }
    // markings
    ctx.strokeStyle = css("--turf-line"); ctx.lineWidth = 1.4;
    ctx.strokeRect(X(-L / 2), Y(W / 2), sc * L, sc * W);
    ctx.beginPath(); ctx.moveTo(X(0), Y(W / 2)); ctx.lineTo(X(0), Y(-W / 2)); ctx.stroke();
    ctx.beginPath(); ctx.arc(X(0), Y(0), 9.15 * sc, 0, 2 * Math.PI); ctx.stroke();
    for (const s of [-1, 1]) {
      const gx = s * L / 2;
      ctx.strokeRect(Math.min(X(gx), X(gx - s * 16.5)), Y(20.16), 16.5 * sc, 40.32 * sc);
      ctx.strokeRect(Math.min(X(gx), X(gx - s * 5.5)), Y(9.16), 5.5 * sc, 18.32 * sc);
      ctx.beginPath(); ctx.moveTo(X(gx), Y(3.66)); ctx.lineTo(X(gx + s * 1.6), Y(3.66)); ctx.lineTo(X(gx + s * 1.6), Y(-3.66)); ctx.lineTo(X(gx), Y(-3.66)); ctx.stroke();
    }
    // the shooting lane: ball to both posts, red when a shot from the ball now would likely score
    const sn = scene(mo), press = activePress(), rr = Math.max(7, sc * 1.05);
    if (sn.ball[0] > L / 2 - 40) {
      const hotShot = an.xg_now >= 0.5;
      ctx.beginPath(); ctx.moveTo(X(sn.ball[0]), Y(sn.ball[1])); ctx.lineTo(X(L / 2), Y(3.66)); ctx.lineTo(X(L / 2), Y(-3.66)); ctx.closePath();
      ctx.fillStyle = css(hotShot ? "--bad" : "--ink"); ctx.globalAlpha = hotShot ? 0.16 : 0.05; ctx.fill();
      ctx.strokeStyle = css(hotShot ? "--bad" : "--ink"); ctx.globalAlpha = hotShot ? 0.7 : 0.25; ctx.lineWidth = 1; ctx.stroke(); ctx.globalAlpha = 1;
    }
    geom.rr = rr;
    ctx.font = `600 ${Math.max(9, rr * 0.95)}px ${css("--font-data")}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    const ghost = (x0, y0, x1, y1, col, rad) => {
      ctx.setLineDash([3, 3]); ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.globalAlpha = 0.8;
      ctx.beginPath(); ctx.moveTo(X(x0), Y(y0)); ctx.lineTo(X(x1), Y(y1)); ctx.stroke();
      ctx.beginPath(); ctx.arc(X(x0), Y(y0), rad, 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
    };
    const dot = (q) => {
      const col = css(q.def ? "--def" : "--att"), x = X(q.x), y = Y(q.y);
      if (q.moved || q.adjusted) ghost(q.ox, q.oy, q.x, q.y, col, rr);
      if (q.def) {
        const sh = an.shares[q.id] || 0;
        if (sh > 0.04) { ctx.beginPath(); ctx.arc(x, y, rr + 2 + sh * 40, 0, 2 * Math.PI); ctx.fillStyle = col; ctx.globalAlpha = 0.16; ctx.fill(); ctx.globalAlpha = 1; }
        if (press && press.pid === q.id) { ctx.beginPath(); ctx.arc(x, y, rr + 5, 0, 2 * Math.PI); ctx.setLineDash([3, 3]); ctx.strokeStyle = css("--ink"); ctx.lineWidth = 1.6; ctx.stroke(); ctx.setLineDash([]); }
      }
      // an attacker who is probably offside: faded, with a dashed ring (he counts only as far as he may be onside)
      const off = !q.def && an.offside && an.offside[q.id] != null;
      if (off) {
        ctx.beginPath(); ctx.arc(x, y, rr + 3, 0, 2 * Math.PI); ctx.setLineDash([2, 3]); ctx.strokeStyle = col;
        ctx.lineWidth = 1.4; ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 0.45;
      }
      ctx.beginPath(); ctx.arc(x, y, rr, 0, 2 * Math.PI);
      if (q.det) { ctx.fillStyle = col; ctx.fill(); } else { ctx.fillStyle = css("--turf"); ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = col; ctx.stroke(); }
      if (q.num != null) { ctx.fillStyle = q.det ? "#ffffff" : col; ctx.fillText(String(q.num), x, y + 0.5); }
      ctx.globalAlpha = 1;
    };
    sn.pl.filter((q) => q.def).forEach(dot); sn.pl.filter((q) => !q.def).forEach(dot);
    const br = Math.max(4.5, rr * 0.55);
    if (mo.ballMoved) ghost(mo.ball0[0], mo.ball0[1], sn.ball[0], sn.ball[1], css("--ink"), br);
    ctx.beginPath(); ctx.arc(X(sn.ball[0]), Y(sn.ball[1]), br, 0, 2 * Math.PI);
    ctx.fillStyle = "#ffffff"; ctx.fill(); ctx.lineWidth = 1.6; ctx.strokeStyle = "#111111"; ctx.stroke();
    geom.br = br;
    ctx.fillStyle = css("--muted"); ctx.font = `500 11px ${css("--font-data")}`; ctx.textAlign = "right"; ctx.textBaseline = "top";
    ctx.fillText("attack →", X(L / 2) - 4, Y(W / 2) + 4);
  }

  // ---------- 3D: the open danger as terrain ----------
  function draw3d(mo, an) {
    const { w, h, d } = sizeCanvas(pc); const m = S.m, G = m.G, L = m.L, W = m.W;
    ctx.setTransform(d, 0, 0, d, 0, 0); ctx.clearRect(0, 0, w, h);
    geom = null;
    const cy0 = Math.cos(S.yaw), sy0 = Math.sin(S.yaw), ct = Math.cos(S.tilt), st = Math.sin(S.tilt), D = 230, HMAX = 21;
    const raw = (x, y, z) => { const xr = x * cy0 - y * sy0, yr = x * sy0 + y * cy0, depth = yr * ct - z * st, s = D / (D + depth); return [xr * s, (yr * st + z * ct) * s, depth]; };
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const z of [0, HMAX * 0.6]) {
      const q = raw(sx * L / 2, sy * W / 2, z); x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]);
    }
    const k = Math.min((w - 150) / (x1 - x0), (h - 24) / (y1 - y0)), cx = w / 2 - k * (x0 + x1) / 2, cy = h / 2 + k * (y0 + y1) / 2;
    const pr = (x, y, z) => { const q = raw(x, y, z); return [cx + k * q[0], cy - k * q[1], q[2]]; };
    const path = (pts, close) => { ctx.beginPath(); pts.forEach((q, j) => (j ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]))); if (close) ctx.closePath(); };
    const ground = (pts, close) => path(pts.map((q) => pr(q[0], q[1], 0)), close);
    ground([[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]], true);
    ctx.fillStyle = css("--turf"); ctx.fill(); ctx.strokeStyle = css("--turf-line"); ctx.lineWidth = 1.3; ctx.stroke();
    ground([[0, -W / 2], [0, W / 2]]); ctx.stroke();
    const circ = []; for (let j = 0; j <= 48; j++) circ.push([9.15 * Math.cos(j / 48 * 2 * Math.PI), 9.15 * Math.sin(j / 48 * 2 * Math.PI)]);
    ground(circ); ctx.stroke();
    for (const s of [-1, 1]) {
      const gx = s * L / 2;
      ground([[gx, -20.16], [gx - s * 16.5, -20.16], [gx - s * 16.5, 20.16], [gx, 20.16]]); ctx.stroke();
      ground([[gx, -9.16], [gx - s * 5.5, -9.16], [gx - s * 5.5, 9.16], [gx, 9.16]]); ctx.stroke();
      path([pr(gx, -3.66, 0), pr(gx, -3.66, 2.44), pr(gx, 3.66, 2.44), pr(gx, 3.66, 0)]); ctx.stroke();
    }
    const items = [];
    let heightAt = () => 0;
    if (S.layer !== "none") {
      const open = S.map === "xg" ? an.oxg : an.oxt, scale = heatScale(), hot = rgb(css("--heat")), bad = rgb(css("--bad"));
      const Vv = new Array(G.n), dxc = L / G.gx, dyc = W / G.gy;
      for (let c = 0; c < G.n; c++) { const v = Math.min(1, open[c] / scale), hh = HMAX * Math.pow(v, 0.6); Vv[c] = { v, hh, q: pr(G.cx[c], G.cy[c], hh) }; }
      heightAt = (x, y) => Vv[clamp(Math.floor((y + W / 2) / dyc), 0, G.gy - 1) * G.gx + clamp(Math.floor((x + L / 2) / dxc), 0, G.gx - 1)].hh;
      const lx = -0.45, ly = -0.35, lz = 0.82;
      for (let iy = 0; iy < G.gy - 1; iy++) for (let ix = 0; ix < G.gx - 1; ix++) {
        const A = Vv[iy * G.gx + ix], B = Vv[iy * G.gx + ix + 1], C = Vv[(iy + 1) * G.gx + ix + 1], E = Vv[(iy + 1) * G.gx + ix];
        const v = (A.v + B.v + C.v + E.v) / 4;
        if (Math.max(A.v, B.v, C.v, E.v) < 0.015) continue;
        const nx = -(B.hh - A.hh) * dyc, ny = -dxc * (E.hh - A.hh), nz = dxc * dyc, nn = Math.hypot(nx, ny, nz);
        const sh = 0.6 + 0.5 * Math.max(0, (nx * lx + ny * ly + nz * lz) / nn), t = Math.min(1, v * 1.15);
        const ch = (j) => Math.round(clamp(lerp(hot[j], bad[j], t) * sh, 0, 255));
        items.push({ z: (A.q[2] + B.q[2] + C.q[2] + E.q[2]) / 4, quad: [A.q, B.q, C.q, E.q], fill: `rgba(${ch(0)},${ch(1)},${ch(2)},${(0.45 + 0.55 * Math.pow(v, 0.4)).toFixed(3)})` });
      }
    }
    const sn = scene(mo), press = activePress();
    sn.pl.forEach((q) => { const z0 = heightAt(q.x, q.y), g0 = pr(q.x, q.y, z0), top = pr(q.x, q.y, z0 + 3.2); items.push({ z: g0[2] - 1.5, pin: q, g0, top }); });
    const zb = heightAt(sn.ball[0], sn.ball[1]), bq = pr(sn.ball[0], sn.ball[1], zb + 0.6); items.push({ z: bq[2] - 1.6, ball: bq });
    items.sort((u, v) => v.z - u.z);
    const rr = clamp(k * 1.25, 5, 11);
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    for (const it of items) {
      if (it.quad) { path(it.quad, true); ctx.fillStyle = it.fill; ctx.fill(); ctx.strokeStyle = "rgba(0,0,0,0.07)"; ctx.lineWidth = 0.5; ctx.stroke(); }
      else if (it.pin) {
        const q = it.pin, col = css(q.def ? "--def" : "--att"), r = rr * D / (D + it.g0[2]);
        ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(it.g0[0], it.g0[1]); ctx.lineTo(it.top[0], it.top[1]); ctx.stroke();
        ctx.beginPath(); ctx.ellipse(it.g0[0], it.g0[1], r * 0.8, r * 0.8 * Math.sin(S.tilt), 0, 0, 2 * Math.PI); ctx.globalAlpha = 0.35; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha = 1;
        if (q.def && press && press.pid === q.id) { ctx.beginPath(); ctx.arc(it.top[0], it.top[1], r + 4, 0, 2 * Math.PI); ctx.setLineDash([3, 3]); ctx.strokeStyle = css("--ink"); ctx.lineWidth = 1.5; ctx.stroke(); ctx.setLineDash([]); }
        ctx.beginPath(); ctx.arc(it.top[0], it.top[1], r, 0, 2 * Math.PI);
        if (q.det) { ctx.fillStyle = col; ctx.fill(); } else { ctx.fillStyle = css("--turf"); ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = col; ctx.stroke(); }
        if (q.num != null) { ctx.font = `600 ${Math.max(8, r * 0.95)}px ${css("--font-data")}`; ctx.fillStyle = q.det ? "#ffffff" : col; ctx.fillText(String(q.num), it.top[0], it.top[1] + 0.5); }
      } else { ctx.beginPath(); ctx.arc(it.ball[0], it.ball[1], Math.max(3.5, rr * 0.5), 0, 2 * Math.PI); ctx.fillStyle = "#ffffff"; ctx.fill(); ctx.lineWidth = 1.5; ctx.strokeStyle = "#111111"; ctx.stroke(); }
    }
    const gl = pr(L / 2 + 2.5, 0, 0);
    ctx.fillStyle = css("--muted"); ctx.font = `500 11px ${css("--font-data")}`; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText("← goal attacked", gl[0] + 4, gl[1]);
  }

  function activePress() {
    const p = possOf(S.r), f = frameOf(S.r);
    const e = p.events.filter((q) => q.kind === "press" && q.fs <= f && f <= q.fe + 6).pop();
    return e ? { pid: e.pid, e } : null;
  }

  // ---------- dragging: players and the ball (2D), the camera (3D) ----------
  let drag = null;
  function pitchXY(ev) {
    const r = pc.getBoundingClientRect();
    return [(ev.clientX - r.left - geom.ox) / geom.sc - geom.L / 2, geom.W / 2 - (ev.clientY - r.top - geom.oy) / geom.sc];
  }
  function hit(ev) {
    if (!geom || !S.m) return null;
    const [x, y] = pitchXY(ev), { mo } = current();
    if (Math.hypot(mo.ball[0] - x, mo.ball[1] - y) < (geom.br + 6) / geom.sc) return { ball: true };
    let best = null, bd = (geom.rr + 7) / geom.sc;
    mo.players.forEach((q) => { const dd = Math.hypot(q.x - x, q.y - y); if (dd < bd) { bd = dd; best = q; } });
    return best ? { id: best.id } : null;
  }
  pc.addEventListener("pointerdown", (e) => {
    if (!S.m) return;
    const capture = () => { try { pc.setPointerCapture(e.pointerId); } catch (err) { /* synthetic pointer */ } pc.classList.add("grabbing"); };
    if (S.view === "3d") { drag = { cam: true, x: e.clientX, y: e.clientY, yaw: S.yaw, tilt: S.tilt }; capture(); return; }
    const h = hit(e); if (!h) return;
    setPlaying(false); S.frac = 0; drag = h; capture(); e.preventDefault();
  });
  pc.addEventListener("pointermove", (e) => {
    if (!drag) { pc.classList.toggle("grab", S.view === "3d" || !!hit(e)); return; }
    if (drag.cam) { S.yaw = drag.yaw - (e.clientX - drag.x) * 0.006; S.tilt = clamp(drag.tilt + (e.clientY - drag.y) * 0.004, 0.3, 1.45); }
    else {
      const [x, y] = pitchXY(e), v = [clamp(x, -geom.L / 2, geom.L / 2), clamp(y, -geom.W / 2, geom.W / 2)];
      if (!S.edit || S.edit.r !== S.r) S.edit = { r: S.r, ov: {}, ball: null };
      if (drag.ball) S.edit.ball = v; else S.edit.ov[drag.id] = v;
      S.edit.res = null;
    }
    requestDraw();
  });
  const endDrag = () => { if (drag) writeHash(); drag = null; pc.classList.remove("grabbing"); };
  pc.addEventListener("pointerup", endDrag); pc.addEventListener("pointercancel", endDrag);

  // ---------- the whole match ----------
  const sc_ = $("strip"), sctx = sc_.getContext("2d");
  let stripCache = null;
  function stripGeom(w) {
    const m = S.m, gap = 10, pads = 8, per = m.periods.map((p) => p[2] - p[1]), tot = per.reduce((a, b) => a + b, 0);
    const usable = w - 2 * pads - gap * (m.periods.length - 1);
    const xs = []; let x = pads;
    m.periods.forEach((p, k) => { xs.push(x); x += usable * per[k] / tot + gap; });
    return {
      X: (f) => { let k = 0; for (let q = 0; q < m.periods.length; q++) if (f >= m.periods[q][1]) k = q; const p = m.periods[k]; return xs[k] + usable * clamp(f - p[1], 0, p[2] - p[1]) / tot; },
      F: (x) => { let k = 0; for (let q = 0; q < xs.length; q++) if (x >= xs[q] - gap / 2) k = q; const p = m.periods[k]; return p[1] + clamp((x - xs[k]) / usable * tot, 0, p[2] - p[1]); },
      xs, usable, tot, per,
    };
  }
  function drawStrip() {
    if (!S.m) return;
    const { w, h, d } = sizeCanvas(sc_), m = S.m, mid = h / 2, band = 7, half = mid - band - 9;
    if (w < 2 || h < 2) return;          // hidden (pitch-only view)
    const key = `${m.id}:${w}:${h}:${d}:${css("--heat")}`;
    if (!stripCache || stripCache.key !== key) {
      const g = stripGeom(w), cv = document.createElement("canvas"); cv.width = Math.round(w * d); cv.height = Math.round(h * d);
      const c2 = cv.getContext("2d"); c2.setTransform(d, 0, 0, d, 0, 0);
      const top = new Float32Array(Math.ceil(w) + 1), bot = new Float32Array(Math.ceil(w) + 1);
      for (let r = 0; r < m.N; r++) {
        const x = Math.round(g.X(m.cols.frame[r])), v = DSV.value(m, "p_shot", r);
        if (m.poss[m.cols.poss[r]].away) bot[x] = Math.max(bot[x], v); else top[x] = Math.max(top[x], v);
      }
      c2.fillStyle = css("--heat");
      const sv = (v) => half * Math.sqrt(Math.min(1, v / 0.6));
      for (let x = 0; x < top.length; x++) {
        if (top[x] > 0) c2.fillRect(x, mid - band - sv(top[x]), 1, sv(top[x]));
        if (bot[x] > 0) c2.fillRect(x, mid + band, 1, sv(bot[x]));
      }
      c2.strokeStyle = css("--line"); c2.lineWidth = 1;
      c2.beginPath(); c2.moveTo(0, mid - band + 0.5); c2.lineTo(w, mid - band + 0.5); c2.moveTo(0, mid + band - 0.5); c2.lineTo(w, mid + band - 0.5); c2.stroke();
      c2.fillStyle = css("--muted"); c2.font = `500 10px ${css("--font-data")}`; c2.textBaseline = "middle"; c2.textAlign = "center";
      m.periods.forEach((p, k) => {
        for (let min = 0; min <= (p[2] - p[1]) / m.fps / 60; min += 15) {
          const x = g.xs[k] + g.usable * (min * 60 * m.fps) / g.tot;
          c2.fillText(min === 0 ? `H${p[0]}` : `${45 * (p[0] - 1) + min}'`, x + (min === 0 ? 8 : 0), mid + 0.5);
        }
      });
      c2.textAlign = "left"; c2.fillText(m.home_short, 10, 9); c2.fillText(m.away_short, 10, h - 9);
      // shots, goals, moments
      const mark = (f, away, kind) => {
        const x = g.X(f), y = away ? h - 4 : 4;
        c2.beginPath();
        if (kind === "goal") { c2.arc(x, away ? h - 6 : 6, 4.5, 0, 2 * Math.PI); c2.fillStyle = css("--bad"); c2.fill(); }
        else if (kind === "shot") { c2.moveTo(x, y - 3.5); c2.lineTo(x + 3.5, y); c2.lineTo(x, y + 3.5); c2.lineTo(x - 3.5, y); c2.closePath(); c2.fillStyle = css("--bad"); c2.fill(); }
        else { c2.arc(x, away ? h - 15 : 15, 3.5, 0, 2 * Math.PI); c2.strokeStyle = css("--ink"); c2.lineWidth = 1.3; c2.stroke(); }
      };
      m.poss.forEach((p) => p.events.forEach((e) => { if (e.kind === "shot") mark(e.fe, p.away, e.goal ? "goal" : "shot"); }));
      m.moments.forEach((x) => mark(x.frame, x.home, "moment"));
      stripCache = { key, cv, g };
    }
    sctx.setTransform(1, 0, 0, 1, 0, 0); sctx.clearRect(0, 0, sc_.width, sc_.height); sctx.drawImage(stripCache.cv, 0, 0);
    sctx.setTransform(d, 0, 0, d, 0, 0);
    const x = stripCache.g.X(frameOf(S.r));
    sctx.strokeStyle = css("--ink"); sctx.lineWidth = 1.5; sctx.beginPath(); sctx.moveTo(x, 0); sctx.lineTo(x, h); sctx.stroke();
  }
  let stripDrag = false;
  function stripSeek(e) {
    if (!S.m || !stripCache) return;
    const r = sc_.getBoundingClientRect(), f = stripCache.g.F(e.clientX - r.left), away = (e.clientY - r.top) > r.height / 2;
    // prefer a moment of the team whose half of the strip was clicked, if one is close
    let best = -1, bd = Infinity, alt = -1, ad = Infinity;
    for (let q = 0; q < S.m.N; q++) {
      const dd = Math.abs(S.m.cols.frame[q] - f);
      if (dd < ad) { ad = dd; alt = q; }
      if (possOf(q).away === away && dd < bd) { bd = dd; best = q; }
    }
    go(bd < 60 ? best : alt);
  }
  sc_.addEventListener("pointerdown", (e) => { setPlaying(false); stripDrag = true; try { sc_.setPointerCapture(e.pointerId); } catch (err) { /* */ } stripSeek(e); });
  sc_.addEventListener("pointermove", (e) => { if (stripDrag) stripSeek(e); });
  sc_.addEventListener("pointerup", () => { stripDrag = false; });
  sc_.addEventListener("pointercancel", () => { stripDrag = false; });

  // ---------- this possession ----------
  const tc = $("tl"), tctx = tc.getContext("2d");
  function tlGeom() {
    const { w, h, d } = sizeCanvas(tc), pad = { l: 34, r: 8, t: 14, b: 16 }, p = possOf(S.r);
    const f0 = frameOf(p.r0), f1 = Math.max(frameOf(p.r1), f0 + 2);
    return { w, h, d, pad, p, f0, f1, X: (f) => pad.l + (clamp(f, f0, f1) - f0) / (f1 - f0) * (w - pad.l - pad.r) };
  }
  function drawTimeline() {
    if (!S.m) return;
    const g = tlGeom(), { w, h, d, pad, X, p } = g, c = tctx;
    c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, w, h);
    const y0 = h - pad.b, y1 = pad.t, Yv = (v) => y0 - v * (y0 - y1);
    const rows = []; for (let r = p.r0; r <= p.r1; r++) rows.push(r);
    const pmax = Math.max(0.1, Math.min(1, p.peak * 1.15));
    c.strokeStyle = css("--line"); c.lineWidth = 1;
    [0, 0.5, 1].forEach((v) => { c.beginPath(); c.moveTo(pad.l, Yv(v)); c.lineTo(w - pad.r, Yv(v)); c.stroke(); });
    c.fillStyle = css("--muted"); c.font = `500 10px ${css("--font-data")}`; c.textAlign = "right"; c.textBaseline = "middle";
    c.fillText(`${Math.round(pmax * 100)}%`, pad.l - 4, Yv(1)); c.fillText("0", pad.l - 4, Yv(0));
    const heat = css("--heat");
    c.beginPath(); c.moveTo(X(frameOf(p.r0)), Yv(0));
    rows.forEach((r) => c.lineTo(X(frameOf(r)), Yv(V("p_shot", r) / pmax)));
    c.lineTo(X(frameOf(p.r1)), Yv(0)); c.closePath(); c.fillStyle = heat; c.globalAlpha = 0.28; c.fill(); c.globalAlpha = 1;
    const line = (name, col, dash, lw) => {
      c.beginPath(); rows.forEach((r, k) => (k ? c.lineTo : c.moveTo).call(c, X(frameOf(r)), Yv(name === "p_shot" ? V(name, r) / pmax : V(name, r))));
      c.strokeStyle = col; c.lineWidth = lw; c.setLineDash(dash); c.stroke(); c.setLineDash([]);
    };
    line("p_shot", heat, [], 2);
    line(S.map === "xg" ? "cover_xg" : "cover_xt", css("--def"), [], 1.8);
    if (S.map === "xg") line("typical", css("--muted"), [4, 3], 1.2);
    p.events.forEach((e) => {
      const x = X(e.kind === "shot" ? e.fe : e.fs);
      if (e.kind === "press") { c.fillStyle = e.outcome === "beaten" ? css("--bad") : e.outcome ? css("--good") : css("--muted"); c.beginPath(); c.moveTo(x, 2); c.lineTo(x - 5, 11); c.lineTo(x + 5, 11); c.closePath(); c.fill(); }
      else if (e.kind === "shot") { c.fillStyle = css("--bad"); c.beginPath(); c.moveTo(x, 1); c.lineTo(x + 6, 7); c.lineTo(x, 13); c.lineTo(x - 6, 7); c.closePath(); c.fill(); }
      else { c.strokeStyle = css("--muted"); c.lineWidth = 1; c.beginPath(); c.moveTo(x, y0); c.lineTo(x, y0 + 6); c.stroke(); }
    });
    if (p.moment) { c.strokeStyle = css("--ink"); c.lineWidth = 1.6; c.beginPath(); c.arc(X(p.moment.frame), 7, 4.5, 0, 2 * Math.PI); c.stroke(); }
    const r2 = Math.min(S.r + 1, p.r1), fnow = lerp(frameOf(S.r), frameOf(r2), S.frac);
    c.strokeStyle = css("--ink"); c.lineWidth = 1.5; c.beginPath(); c.moveTo(X(fnow), y1 - 4); c.lineTo(X(fnow), y0); c.stroke();
    if (edited()) {
      const an = current().an;
      c.beginPath(); c.arc(X(fnow), Yv(Math.min(1, an.p_shot / pmax)), 4.5, 0, 2 * Math.PI);
      c.fillStyle = css("--panel"); c.fill(); c.strokeStyle = heat; c.lineWidth = 2.2; c.stroke();
    }
  }
  let tlDrag = false;
  function tlSeek(e) {
    const g = tlGeom(), rc = tc.getBoundingClientRect();
    const f = g.f0 + clamp((e.clientX - rc.left - g.pad.l) / (g.w - g.pad.l - g.pad.r), 0, 1) * (g.f1 - g.f0);
    let best = g.p.r0; for (let r = g.p.r0; r <= g.p.r1; r++) if (Math.abs(frameOf(r) - f) < Math.abs(frameOf(best) - f)) best = r;
    if (best !== S.r) go(best);
  }
  tc.addEventListener("pointerdown", (e) => { if (!S.m) return; setPlaying(false); tlDrag = true; try { tc.setPointerCapture(e.pointerId); } catch (err) { /* */ } tlSeek(e); });
  tc.addEventListener("pointermove", (e) => { if (tlDrag) tlSeek(e); });
  tc.addEventListener("pointerup", () => { tlDrag = false; });
  tc.addEventListener("pointercancel", () => { tlDrag = false; });

  // ---------- readouts ----------
  function drawBlurb() {
    const p = possOf(S.r), mo = p.moment;
    if (S.story && S.story.possession_id === p.id) $("blurb").textContent = S.story.blurb;
    else if (mo) {
      $("blurb").textContent = `Critical moment ${mo.rank} of ${mo.home ? S.m.home_short : S.m.away_short}'s ten as the defending team (${DSV.clock(S.m, mo.frame)}, ball ${mo.where}): `
        + `cover ${pct(mo.cover)} where ${pct(mo.typical)} is typical, so the chance of a shot was ${pct(mo.p_shot)} against ${pct(mo.p_typical)} with typical cover`
        + `${mo.shot5 ? "; a shot followed within 5 s." : "."}`;
    } else $("blurb").textContent = "";
  }
  function readouts() {
    const m = S.m, r = S.r, p = possOf(r), xg = S.map === "xg", { an } = current(), base = analysis(r).an, ed = edited();
    $("teams").textContent = `${teamName(p.away, false)} attacking · ${teamName(!p.away, false)} defending`;
    $("pmeta").textContent = `${DSV.clock(m, frameOf(r))} · half ${p.period}` + (p.phases ? ` · ${p.phases.replace(/_/g, " ").replace(/>/g, " › ")}` : "")
      + (p.goal ? " · ends in a goal" : p.shot ? " · ends in a shot" : "");
    $("lg-att").textContent = teamName(p.away, false); $("lg-def").textContent = teamName(!p.away, false);
    drawBlurb();
    $("pshot").textContent = pct(an.p_shot);
    const nOff = Object.keys(an.offside || {}).length;
    $("pshot-sub").textContent = an.penalty ? "A penalty kick: a shot for certain, at the usual penalty conversion"
      : (ed ? "With the positions you set" : "Where the ball is, plus how much of the danger the defense covers")
      + (an.live ? "" : ". Play is stopped here, so the keeper's position does not count")
      + (an.live && an.moving && an.v_ball > 0.1 ? ". The ball is moving free, so the danger where it is counts for less" : "")
      + (nOff ? `. ${nOff === 1 ? "One attacker is" : nOff + " attackers are"} probably offside (faded), so ${nOff === 1 ? "he counts" : "they count"} only as far as ${nOff === 1 ? "he" : "they"} may be onside` : "");
    const cov = xg ? an.cover_xg : an.cover_xt;
    $("cover").textContent = pct(cov);
    $("tcover").textContent = xg ? pct(an.typical) : "shown for the xG map";
    $("cover-fill").style.width = `${(100 * cov).toFixed(1)}%`;
    $("cover-mark").style.left = `${(100 * an.typical).toFixed(1)}%`; $("cover-mark").hidden = !xg;
    $("xgnow").textContent = pct(an.xg_now);
    $("rd").textContent = `${(xg ? an.rd_xg : an.rd_xt).toFixed(3)} ${xg ? "xG" : "xT"}`;
    $("tc").textContent = `${(xg ? an.tc_left : an.tc_xt).toFixed(4)} ${xg ? "xG" : "xT"}`;
    $("tc-label").textContent = !xg ? "Danger left open" : an.live ? "Danger left open, with the goal as guarded"
      : "Danger left open (play stopped: the goal as usually guarded)";
    $("dgs").textContent = String(an.dgs);
    $("whatif").hidden = !ed; $("reset").hidden = !ed; $("still-wrap").hidden = !ed; $("react-wrap").hidden = !ed;
    if (ed) {
      const line = (id, now, was, lowerIsGood) => {
        const dv = now - was, cls = Math.abs(dv) < 0.0005 ? "" : (dv < 0) === lowerIsGood ? "down" : "up";
        $(id).innerHTML = `<span class="${cls}"></span> <span class="was"></span>`;
        $(id).firstChild.textContent = pct(now); $(id).lastChild.textContent = `was ${pct(was)}`;
      };
      line("wi-p", an.p_shot, base.p_shot, true); line("wi-x", an.xg_now, base.xg_now, true);
      line("wi-c", an.cover_xg, base.cover_xg, false); line("wi-t", an.typical, base.typical, false);
    }
    $("hint").textContent = S.view === "3d" ? "Drag to turn the pitch. Hills are danger the defense leaves open."
      : ed ? "Dashed circles show where they really were." : "Drag any player, or the ball, to see what the model makes of a different position.";
    const f = frameOf(r);
    $("clock").textContent = `${DSV.clock(m, f)} · ${((f - p.start) / m.fps).toFixed(1)} s into the possession`;
    const ev = p.events.filter((e) => (e.kind === "shot" ? e.fe : e.fs) <= f + 1).pop();
    const box = $("eventnow"); box.innerHTML = "";
    if (ev) {
      const fr = ev.kind === "shot" ? ev.fe : ev.fs;
      box.innerHTML = `<b></b><span></span> <span class="grade"></span>`;
      box.children[0].textContent = DSV.clock(m, fr);
      box.children[1].textContent = ev.kind === "press" ? `${pname(ev.pid)} presses (${ev.subtype})${ev.outcome ? ": " + ev.outcome : ""}`
        : ev.kind === "shot" ? `${pname(ev.pid)} shoots${ev.goal ? ": goal" : ""}` : `${pname(ev.pid)} on the ball`;
      if (ev.grade) {
        const g = ev.grade, s = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(1);
        box.children[2].textContent = `· 3 s later the chance of a shot was ${Math.abs(g[0]).toFixed(1)} points ${g[0] < 0 ? "above" : "below"} typical play (on the ball ${s(-g[1])}, in the shape ${s(-g[2])}). One press is an illustration; averages are the measurement.`;
      }
    }
    const press = activePress(), list = Object.entries(an.shares).sort((a, b) => b[1] - a[1]), mx = Math.max(0.01, list[0] ? list[0][1] : 0.01);
    const hb = $("holders"); hb.innerHTML = "";
    list.forEach(([pid, v]) => {
      const mine = press && String(press.pid) === pid, row = document.createElement("div");
      row.className = "holder" + (mine ? " press" : "");
      row.innerHTML = `<span class="n"></span><span class="bar"><i></i></span><span class="v"></span>`;
      row.children[0].textContent = pname(+pid) + (mine ? " (pressing)" : "");
      row.children[1].firstChild.style.width = `${(100 * v / mx).toFixed(1)}%`; row.children[2].textContent = pct(v);
      hb.appendChild(row);
    });
    $("holders-note").textContent = `Shares add up to the cover (${pct(an.cover_xg)}). Rings on the pitch grow with each defender's share.`;
  }

  // ---------- lists ----------
  function buildMoments() {
    const box = $("moments"); box.innerHTML = "";
    const m = S.m;
    if (!m.moments.length) { box.textContent = "No critical moments listed for this match."; return; }
    [true, false].forEach((home) => {
      const g = document.createElement("div"); g.className = "mgroup";
      g.innerHTML = `<h3></h3><table class="list"><tbody></tbody></table>`;
      g.firstChild.textContent = `${home ? m.home : m.away} defending`;
      m.moments.filter((x) => x.home === home).forEach((x) => {
        const tr = document.createElement("tr"); tr.dataset.frame = x.frame; tr.dataset.poss = x.possession_id; tr.tabIndex = 0;
        tr.innerHTML = `<td class="num"></td><td class="clockc"></td><td></td><td class="num"></td><td><span class="tag"></span></td>`;
        tr.children[0].textContent = x.rank; tr.children[1].textContent = DSV.clock(m, x.frame); tr.children[2].textContent = x.where;
        tr.children[3].textContent = `${pct(x.p_shot)} vs ${pct(x.p_typical)}`;
        tr.children[4].firstChild.textContent = x.shot5 ? "shot" : ""; tr.children[4].firstChild.className = "tag" + (x.shot5 ? " shot" : "");
        const open = () => { setPlaying(false); goFrame(x.frame, x.possession_id); };
        tr.addEventListener("click", open); tr.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
        g.lastChild.firstChild.appendChild(tr);
      });
      box.appendChild(g);
    });
  }
  function buildPossessions() {
    const m = S.m, body = $("plist").tBodies[0], flt = $("pfilter").value, team = $("pteam").value;
    body.innerHTML = "";
    m.poss.filter((p) => (team === "both" || (team === "away") === p.away)
      && (flt === "all" || (flt === "shot" && p.shot) || (flt === "goal" && p.goal) || (flt === "danger" && p.peak >= 0.2)))
      .forEach((p) => {
        const tr = document.createElement("tr"); tr.dataset.k = p.k; tr.tabIndex = 0;
        tr.innerHTML = `<td class="clockc"></td><td></td><td></td><td class="num"></td><td class="num"></td><td><span class="tag"></span></td>`;
        tr.children[0].textContent = DSV.clock(m, p.start); tr.children[1].textContent = teamName(p.away, true);
        tr.children[2].textContent = (p.phases || "").replace(/_/g, " ").replace(/>/g, " › ");
        tr.children[3].textContent = `${((p.end - p.start) / m.fps).toFixed(0)} s`; tr.children[4].textContent = pct(p.peak);
        const tag = tr.children[5].firstChild; tag.textContent = p.goal ? "goal" : p.shot ? "shot" : ""; tag.className = "tag" + (p.goal ? " goal" : p.shot ? " shot" : "");
        const open = () => { setPlaying(false); go(Math.max(p.r0, p.peakRow - 3)); };
        tr.addEventListener("click", open); tr.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
        body.appendChild(tr);
      });
    markLists();
  }
  $("pfilter").addEventListener("change", () => S.m && buildPossessions());
  $("pteam").addEventListener("change", () => S.m && buildPossessions());
  function markLists() {
    if (!S.m) return;
    const k = S.m.cols.poss[S.r], pid = possOf(S.r).id;
    $("plist").querySelectorAll("tbody tr").forEach((tr) => tr.setAttribute("aria-current", String(+tr.dataset.k === k)));
    $("moments").querySelectorAll("tr").forEach((tr) => tr.setAttribute("aria-current", String(+tr.dataset.poss === pid)));
  }

  // ---------- drawing and playback ----------
  function draw() {
    if (!S.m) return;
    for (const f of [drawPitch, drawStrip, drawTimeline, readouts]) {
      try { f(); } catch (err) { console.error(err); }       // one panel failing must not blank the others
    }
  }
  let queued = false;
  function requestDraw() { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; draw(); }); } }
  function setPlaying(v) {
    if (v) S.edit = null;
    S.playing = v; $("play").textContent = v ? "Pause" : "Play";
    if (v) { S.last = performance.now(); requestAnimationFrame(tick); }
  }
  function tick(now) {
    if (!S.playing || !S.m) return;
    const dt = Math.min(0.25, (now - S.last) / 1000); S.last = now;
    S.frac += dt * (S.m.fps / 2) * S.speed;
    let moved = false;
    while (S.frac >= 1) { S.frac -= 1; S.r += 1; moved = true; }
    if (S.r >= S.m.N - 1) { S.r = S.m.N - 1; S.frac = 0; setPlaying(false); }
    if (moved) { if (S.story && possOf(S.r).id !== S.story.possession_id) S.story = null; markLists(); }
    draw();
    if (S.playing) requestAnimationFrame(tick);
  }
  $("play").addEventListener("click", () => { if (!S.m) return; if (S.r >= S.m.N - 1) go(0); setPlaying(!S.playing); if (!S.playing) writeHash(); });
  $("back").addEventListener("click", () => step(-1));
  $("fwd").addEventListener("click", () => step(1));
  document.addEventListener("keydown", (e) => {
    if (!S.m || (e.target.closest && e.target.closest("input, select, textarea"))) return;
    if (e.key === " " && !(e.target.closest && e.target.closest("button"))) { e.preventDefault(); $("play").click(); }
    else if (e.key === "ArrowRight") { e.preventDefault(); step(1); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); step(-1); }
    else if (e.key === "PageDown") { e.preventDefault(); jumpPossession(1); }
    else if (e.key === "PageUp") { e.preventDefault(); jumpPossession(-1); }
  });
  window.addEventListener("resize", () => { stripCache = null; draw(); });
  const redrawTheme = () => { stripCache = null; draw(); };
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redrawTheme);
  new MutationObserver(redrawTheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  // ---------- start from the link, e.g. #m=1925299&f=34567&p=58&view=3d&mv=51050:30:5&b=40:0 ----------
  const A = readHash();
  for (const [id, key] of [["view", "view"], ["map", "map"], ["layer", "layer"]]) {
    if (A[key] && [...$(id).children].some((c) => c.dataset.v === A[key])) setSeg(id, key, A[key]);
  }
  if (A.yaw != null && isFinite(+A.yaw)) S.yaw = +A.yaw;
  if (A.tilt != null && isFinite(+A.tilt)) S.tilt = clamp(+A.tilt, 0.3, 1.45);
  if (A.still === "1") { S.still = true; $("still").checked = true; }
  if (A.adj === "1") { S.react = true; $("react").checked = true; }
  legendLayer();
  S.selftest = "selftest" in A;
  if (A.bare === "1") document.body.classList.add("bare");
  const known = IX.matches.some((x) => String(x.id) === A.m);
  const story0 = (IX.stories || [])[0], storyA = (IX.stories || []).find((x) => x.key === A.s && String(x.match_id) === A.m);
  const startId = known ? +A.m : story0 ? story0.match_id : IX.matches[0].id;
  const at = known && A.f != null ? { f: +A.f, p: A.p != null ? +A.p : null, story: storyA || null }
    : (!known && story0 ? { f: story0.frame, p: story0.possession_id, story: story0 } : null);
  openMatch(startId, at).then(() => {
    if (!S.m) return;
    if (A.mv || A.b) {
      const ov = {};
      (A.mv || "").split(",").forEach((s) => { const [id, x, y] = s.split(":").map(Number); if (isFinite(id) && isFinite(x) && isFinite(y)) ov[id] = [x, y]; });
      const b = (A.b || "").split(":").map(Number);
      S.edit = { r: S.r, ov, ball: b.length === 2 && b.every(isFinite) ? b : null };
      draw();
    }
    if (S.selftest) selftest(A.selftest === "all");
  });

  // ---------- #selftest (#selftest=all for every match): the browser's values against the Python package's ----------
  async function selftest(all) {
    const out = { matches: [], rows: 0 }, fields = ["cover_xg", "cover_xt", "p_shot", "typical", "rd_xg", "rd_xt", "xg_now", "rd_run_xg", "rd_run_xt"];
    const worst = Object.fromEntries(fields.map((k) => [k, 0])); let dgsDiff = 0, ms = 0;
    const ids = all ? IX.matches.map((x) => x.id) : [S.m.id];
    for (const id of ids) {
      const m = await DSV.loadMatch(id), K = 60, t0 = performance.now(), mw = Object.fromEntries(fields.map((k) => [k, 0]));
      for (let j = 0; j < K; j++) {
        const r = Math.floor((j + 0.5) * m.N / K), mo = DSV.moment(m, r, null), an = DSV.analyse(M, m, mo);
        const got = { cover_xg: an.cover_xg, cover_xt: an.cover_xt, p_shot: an.p_shot, typical: an.typical, rd_xg: an.rd_xg, rd_xt: an.rd_xt,
                      xg_now: an.xg_now, rd_run_xg: an.rd_run_xg, rd_run_xt: an.rd_run_xt };
        for (const k of fields) mw[k] = Math.max(mw[k], Math.abs(got[k] - DSV.value(m, k, r)));
        const dx = Math.abs(an.xg_now - DSV.value(m, "xg_now", r));
        if (!out.worst || dx > out.worst.diff) out.worst = { diff: dx, r, frame: m.cols.frame[r], js: an.xg_now, py: DSV.value(m, "xg_now", r), ...an.debug };
        if (an.dgs !== m.cols.dgs[r]) dgsDiff++;
        if (!an.live) out.breaks = (out.breaks || 0) + 1;
        if (Object.keys(an.offside).length) out.offside = (out.offside || 0) + 1;
        if (!an.keeper_trusted) out.unseen_keeper = (out.unseen_keeper || 0) + 1;
        if (an.penalty) out.penalty = (out.penalty || 0) + 1;
        if (an.moving) out.moving = (out.moving || 0) + 1;
        if (mo.carrier != null && an.carrier !== mo.carrier) out.carrier_differs = (out.carrier_differs || 0) + 1;
      }
      ms += performance.now() - t0; out.rows += K;
      for (const k of fields) worst[k] = Math.max(worst[k], mw[k]);
      out.matches.push([id, +mw.cover_xg.toExponential(1), +mw.p_shot.toExponential(1)]);
    }
    // a simulated drag on the moment on screen: pull the defender holding most cover 15 m upfield
    setSeg("view", "view", "2d"); draw();
    const a0 = analysis(S.r), q = a0.mo.players.filter((x) => x.def && !x.gk).sort((u, v) => (a0.an.shares[v.id] || 0) - (a0.an.shares[u.id] || 0))[0];
    const rc = pc.getBoundingClientRect(), sx = rc.left + geom.ox + (q.x + geom.L / 2) * geom.sc, sy = rc.top + geom.oy + (geom.W / 2 - q.y) * geom.sc;
    const fire = (type, x, y) => pc.dispatchEvent(new PointerEvent(type, { clientX: x, clientY: y, pointerId: 7, bubbles: true, cancelable: true }));
    fire("pointerdown", sx, sy); fire("pointermove", sx - 15 * geom.sc, sy); fire("pointerup", sx - 15 * geom.sc, sy);
    const a1 = current();
    const dragTest = { player: q.num, moved: !!(S.edit && S.edit.ov[q.id]), p_shot: [+a0.an.p_shot.toFixed(4), +a1.an.p_shot.toFixed(4)], cover: [+a0.an.cover_xg.toFixed(4), +a1.an.cover_xg.toFixed(4)] };
    // the empty net: the keeper sent to the halfway line, standing still
    const gk = a0.mo.players.find((x) => x.def && x.gk);
    S.edit = { r: S.r, ov: gk ? { [gk.id]: [0, gk.y] } : {}, ball: null }; const stillWas = S.still; S.still = true;
    const a2 = current(); S.still = stillWas;
    const keeperTest = { live: a0.an.live, p_shot: [+a0.an.p_shot.toFixed(4), +a2.an.p_shot.toFixed(4)],
                         cover: [+a0.an.cover_xg.toFixed(4), +a2.an.cover_xg.toFixed(4)], xg_now: [+a0.an.xg_now.toFixed(4), +a2.an.xg_now.toFixed(4)] };
    // the defense adjusts: the ball 10 m nearer goal, then one defender dragged 10 m up the pitch
    const wasR = S.react; S.react = true;
    const shift = (mo) => { const d = mo.players.filter((x) => x.def && !x.gk && !x.moved); return d.reduce((t, x) => t + x.x - x.ox, 0) / Math.max(d.length, 1); };
    S.edit = { r: S.r, ov: {}, ball: [a0.mo.ball[0] + 10, a0.mo.ball[1]] };
    const a3 = current();
    const q2 = a0.mo.players.find((x) => x.def && !x.gk);
    S.edit = { r: S.r, ov: { [q2.id]: [q2.x + 10, q2.y] }, ball: null };
    const a4 = current();
    S.react = wasR;
    const reactTest = { block_after_ball_10m: +shift(a3.mo).toFixed(2), mates_after_defender_10m: +shift(a4.mo).toFixed(2),
                        p_shot_ball_10m: [+a0.an.p_shot.toFixed(4), +a3.an.p_shot.toFixed(4)] };
    S.edit = null; draw();
    const el = $("selftest"); el.hidden = false;
    el.textContent = "SELFTEST " + JSON.stringify({ matches: out.matches.length, rows: out.rows, breaks: out.breaks || 0,
      offside_rows: out.offside || 0, unseen_keeper_rows: out.unseen_keeper || 0, penalty_rows: out.penalty || 0,
      moving_rows: out.moving || 0, carrier_differs: out.carrier_differs || 0,
      ms_per_row: +(ms / out.rows).toFixed(1),
      max_abs_diff: Object.fromEntries(Object.entries(worst).map(([a, b]) => [a, +b.toExponential(2)])), dgs_differ: dgsDiff, drag: dragTest,
      keeper_out: keeperTest, react: reactTest, per_match: out.matches, worst_xg_now: out.worst });
    document.title = "SELFTEST DONE";
  }
})();
