/* Defensive Cover: match data loading and the model, as in the dsv Python package.
   Pitch control (Spearman's arrival-time model with the constants fitted to the SkillCorner open data),
   the danger the ball can reach next, the defense's cover of it, and the two-part model's chance of a shot. */
(function () {
  "use strict";
  const DSV = (window.DSV = window.DSV || {});
  DSV.matches = DSV.matches || {};
  const waiting = {};

  DSV.setIndex = (ix) => { DSV.index = ix; };
  DSV.addMatch = (m) => { DSV.matches[m.id] = m; (waiting[m.id] || []).forEach((f) => f()); delete waiting[m.id]; };

  // ---------- loading: a script tag per match works from a local folder (file://) as well as a web server ----------
  function inject(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src; s.async = true;
      s.onload = () => resolve(); s.onerror = () => reject(new Error("Could not load " + src));
      document.head.appendChild(s);
    });
  }
  function bytes(b64) {
    const s = atob(b64), u = new Uint8Array(s.length);
    for (let k = 0; k < s.length; k++) u[k] = s.charCodeAt(k);
    return u;
  }
  async function gunzip(u) {
    if (typeof DecompressionStream === "undefined") {
      throw new Error("This browser cannot unpack the match data. Use a current Chrome, Edge, Firefox or Safari.");
    }
    const stream = new Blob([u]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }
  const CTOR = { "<i4": Int32Array, "<u2": Uint16Array, "<i2": Int16Array, "<u1": Uint8Array, "<f4": Float32Array };

  async function decode(m) {
    const buf = await gunzip(bytes(m.blob));
    const cols = {};
    for (const s of m.sections) {
      const C = CTOR[s.dtype], view = new C(buf.buffer, buf.byteOffset + s.offset, s.length), a = new C(view);
      if (s.delta) {
        const n = s.shape[s.shape.length - 1], rows = s.length / n;
        for (let q = 0; q < rows; q++) for (let k = q * n + 1; k < (q + 1) * n; k++) a[k] += a[k - 1];
      }
      cols[s.name] = a;
    }
    m.cols = cols; m.N = m.rows; m.S = m.roster.length;
    delete m.blob;
    // possessions as objects, events by possession, moments by possession
    m.poss = m.possessions.map((p, k) => ({ k, id: p[0], away: p[1] === 1, period: p[2], start: p[3], end: p[4], shot: !!p[5],
      goal: !!p[6], phases: p[7], r0: p[8], r1: p[9], events: [], moment: null }));
    m.events.forEach((e) => {
      const ev = { fs: e[0], fe: e[1], kind: m.kinds[e[2]], pid: e[3], outcome: m.outcomes[e[5]], subtype: e[6] >= 0 ? m.subtypes[e[6]] : "",
                   goal: !!e[7], grade: e.length > 8 ? [e[8], e[9], e[10]] : null };
      m.poss[e[4]].events.push(ev);
    });
    const byId = new Map(m.poss.map((p) => [p.id, p]));
    m.moments.forEach((x) => { const p = byId.get(x.possession_id); if (p) p.moment = x; });
    m.byId = new Map(m.roster.map((q, s) => [q.id, s]));
    m.periodIndex = Object.fromEntries(m.periods.map((q, k) => [q[0], k]));
    // the danger maps on the model grid (attacking frame)
    const g = m.grid, nc = g.gx * g.gy, cx = new Float64Array(nc), cy = new Float64Array(nc);
    for (let iy = 0; iy < g.gy; iy++) for (let ix = 0; ix < g.gx; ix++) {
      cx[iy * g.gx + ix] = -m.L / 2 + (ix + 0.5) * m.L / g.gx;
      cy[iy * g.gx + ix] = -m.W / 2 + (iy + 0.5) * m.W / g.gy;
    }
    m.G = { gx: g.gx, gy: g.gy, n: nc, cx, cy, xg: new Float32Array(bytes(g.xg).buffer), xt: new Float32Array(bytes(g.xt).buffer) };
    m.decoded = true;
    return m;
  }

  DSV.loadMatch = function (id, base) {
    const have = DSV.matches[id];
    if (have && have.decoded) return Promise.resolve(have);
    if (have && have._decoding) return have._decoding;
    const p = (have ? Promise.resolve() : new Promise((resolve, reject) => {
      (waiting[id] = waiting[id] || []).push(resolve);
      inject((base || "data/") + "match_" + id + ".js").catch(reject);
    })).then(() => { const m = DSV.matches[id]; return m._decoding || (m._decoding = decode(m)); });
    return p;
  };

  // ---------- one moment ----------
  const U16 = 1 / 65535;
  DSV.value = (m, name, r) => {
    const v = m.cols[name][r];
    return name === "cover_xg" || name === "cover_xt" || name === "p_shot" || name === "typical" || name === "xg_now" ? v * U16 : v;
  };
  DSV.clock = (m, frame) => {
    let q = m.periods[0];
    for (const p of m.periods) if (frame >= p[1]) q = p;
    const s = Math.max(0, (frame - q[1]) / m.fps), min = 45 * (q[0] - 1) + Math.floor(s / 60);
    return `${min}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  };

  /* Where keepers stand with the ball at (bx, by), goal at (half, 0): on the line from the goal centre to the ball,
     at the typical depth for its distance (dsv.xg.typical_keeper). */
  function typicalKeeper(K, half, bx, by) {
    const bgx = bx - half, bdist = Math.hypot(bgx, by), kd = K.ball_dist, kv = K.depth;
    let d = kv[0];
    if (bdist >= kd[kd.length - 1]) d = kv[kv.length - 1];
    else for (let q = 1; q < kd.length; q++) if (bdist <= kd[q]) { d = bdist <= kd[0] ? kv[0] : kv[q - 1] + (kv[q] - kv[q - 1]) * (bdist - kd[q - 1]) / (kd[q] - kd[q - 1]); break; }
    return [half + d * bgx / Math.max(bdist, 1e-6), d * by / Math.max(bdist, 1e-6)];
  }

  /* The players and ball of row r, turned so the team in possession attacks +x (left to right).
     edit: {ov: {id: [x, y]}, ball: [x, y], still: bool, react: {block, mates, keeper} or null}, coordinates in
     that same frame. */
  DSV.moment = function (m, r, edit) {
    const p = m.poss[m.cols.poss[r]], s = p.away ? -1 : 1, N = m.N, c = m.cols, per = m.periodIndex[p.period] || 0;
    const ov = (edit && edit.ov) || {}, players = [];
    for (let k = 0; k < m.S; k++) {
      const st = c.st[k * N + r];
      if (!st) continue;
      const ro = m.roster[k], o = ov[ro.id], x = s * c.x[k * N + r] / 100, y = s * c.y[k * N + r] / 100;
      const still = o && edit.still;
      players.push({ id: ro.id, num: ro.num, x: o ? o[0] : x, y: o ? o[1] : y, ox: x, oy: y,
                     vx: still ? 0 : s * c.vx[k * N + r] / 100, vy: still ? 0 : s * c.vy[k * N + r] / 100,
                     det: st === 2, def: ro.home === p.away, gk: !!ro.gk, vmax: ro.vmax[per] || ro.vmax[0], moved: !!o });
    }
    const bx = s * c.bx[r] / 100, by = s * c.by[r] / 100, b = edit && edit.ball;
    // the defense adjusts (dsv.website.DEFENSE_REACTION): the block follows a moved ball, team-mates follow a
    // dragged defender, and the keeper keeps his place against where keepers stand for the ball; players you
    // moved stay where you put them, attackers do not react
    if (edit && edit.react && (b || players.some((q) => q.moved && q.def && !q.gk))) {
      const R = edit.react, dbx = b ? b[0] - bx : 0, dby = b ? b[1] - by : 0;
      const dr = players.filter((q) => q.def && !q.gk && q.moved);
      const mx = dr.length ? dr.reduce((t, q) => t + q.x - q.ox, 0) / dr.length : 0;
      const my = dr.length ? dr.reduce((t, q) => t + q.y - q.oy, 0) / dr.length : 0;
      const k0 = typicalKeeper(R.keeper, m.L / 2, bx, by), k1 = b ? typicalKeeper(R.keeper, m.L / 2, b[0], b[1]) : k0;
      for (const q of players) {
        if (!q.def || q.moved) continue;
        const nx = q.gk ? q.x + k1[0] - k0[0] : q.x + R.block[0] * dbx + R.mates[0] * mx;
        const ny = q.gk ? q.y + k1[1] - k0[1] : q.y + R.block[1] * dby + R.mates[1] * my;
        if (Math.hypot(nx - q.x, ny - q.y) > 0.05) { q.x = nx; q.y = ny; q.adjusted = true; }
      }
    }
    // live play: SkillCorner labels a phase of play; without one it is a break (ball out, restart, not tracked)
    const live = !(c.phase && m.phases && m.phases[c.phase[r]] === "none");
    // the ball's state (speed m/s, height m; null when not tracked), the defending keeper's time out of view (s)
    const NA = 65535, sp = c.bspd ? c.bspd[r] : NA, bz = c.bz ? c.bz[r] : NA, gks = c.gks ? c.gks[r] : 255;
    // the carrier's run as recorded: who was nearest the ball and his velocity from past positions only
    const ck = c.cid ? c.cid[r] : 255, cid = ck < 255 ? m.roster[ck].id : null;
    const cvel = c.cvx ? [s * c.cvx[r] / 100, s * c.cvy[r] / 100] : null;
    return { r, p, players, ball: b ? [b[0], b[1]] : [bx, by], ball0: [bx, by], ballMoved: !!b,
             t_in_poss: (c.frame[r] - p.start) / m.fps, live,
             speed: sp >= NA ? null : sp / 100, height: bz >= NA ? null : bz / 100,
             gk_since: gks >= 255 ? null : gks / 10, penalty: !!(c.pen && c.pen[r]), carrier: cid, carrier_vel: cvel,
             still: !!(edit && edit.still) };
  };

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const logit = (v) => { const u = clamp(v, 1e-4, 1 - 1e-4); return Math.log(u / (1 - u)); };
  const sigm = (z) => 1 / (1 + Math.exp(-z));
  // erf (Abramowitz and Stegun 7.1.26, error below 1.5e-7) and the normal distribution function
  const erf = (x) => {
    if (x === 0) return 0;
    const sg = x < 0 ? -1 : 1, t = 1 / (1 + 0.3275911 * Math.abs(x));
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
      * Math.exp(-x * x);
    return sg * y;
  };
  const ncdf = (z) => 0.5 * (1 + erf(z / Math.SQRT2));

  /* How much of the goal mouth is covered against a shot from (sx, sy), goal frame (dsv.xg.goal_cover):
     players [[x, y, isKeeper], ...]. Returns the shares the outfield players and the keeper cover
     (c_gk NaN without a keeper) and the largest open gaps (radians) the keeper alone and everyone leave. */
  function goalCover(GC, PY, sx, sy, players) {
    const fx = Math.max(-sx, 1e-6), lo = Math.atan2(-PY - sy, fx), hi = Math.atan2(PY - sy, fx);
    const nrm = Math.max(Math.hypot(sx, sy), 1e-6), iv = [];
    for (const [px, py, gk] of players) {
      const vx = px - sx, vy = py - sy, d = Math.hypot(vx, vy);
      const ahead = (vx * -sx + vy * -sy) / nrm;
      const wv = clamp(ahead / GC.ramp, 0, 1) * clamp((GC.line - px) / GC.ramp, 0, 1);
      const t = d / GC.v_shot;
      const rr = gk ? Math.min(GC.gk_r0 + GC.gk_v * Math.max(t - GC.gk_t, 0), GC.gk_max)
                    : Math.min(GC.out_r0 + GC.out_v * Math.max(t - GC.out_t, 0), GC.out_max);
      const hw = Math.atan2(rr, Math.max(d, 1e-6)) * wv, phi = Math.atan2(vy, vx);
      let a = clamp(phi - hw, lo, hi), b = clamp(phi + hw, lo, hi);
      if (b <= a) { a = lo; b = lo; }
      iv.push([a, b, gk]);
    }
    const width = Math.max(hi - lo, 1e-9);
    const union = (sel) => {
      const s = iv.filter(sel).sort((u, v) => u[0] - v[0]);
      if (!s.length) return [0, hi - lo];
      let prev = lo, covered = 0, gap = 0;
      for (const [a, b] of s) { covered += Math.max(0, b - Math.max(a, prev)); gap = Math.max(gap, a - prev); prev = Math.max(prev, b); }
      return [covered / width, Math.max(gap, hi - prev, 0)];
    };
    const [c_out] = union((q) => !q[2]), [c_gk, g_gk] = union((q) => q[2]), [, g_all] = union(() => true);
    return { c_out, c_gk: players.some((q) => q[2]) ? c_gk : NaN, g_gk, g_all };
  }

  /* Everything at one moment: pitch control per 2 m cell, where the ball can go next, the danger left open,
     cover (xG and xT maps), each defender's share, typical cover and the chance of a shot in the next 5 s. */
  DSV.analyse = function (M, m, mo) {
    const G = m.G, P = M.pc, pl = mo.players, np = pl.length, nc = G.n, bx = mo.ball[0], by = mo.ball[1];
    const kk = Math.PI / Math.sqrt(3);
    const rx = new Float64Array(np), ry = new Float64Array(np), inv = new Float64Array(np), al = new Float64Array(np),
          lam = new Float64Array(np), lead = new Float64Array(np), tau = new Float64Array(np), w = new Float64Array(np),
          acc = new Float64Array(np), tmp = new Float64Array(np), share = new Float64Array(np);
    pl.forEach((q, j) => {
      rx[j] = q.x + q.vx * P.t_react; ry[j] = q.y + q.vy * P.t_react; inv[j] = 1 / q.vmax;
      const sg = q.det ? P.sigma : P.sigma_extrap;
      al[j] = kk / sg; lead[j] = P.lead * sg; lam[j] = P.lam * (q.gk ? P.lam_gk_mult : 1);
    });
    // offside (dsv.threat.onside / control_onside): the line is the second-last defender, the ball or halfway,
    // whichever is nearest the goal; an attacker beyond it is onside with probability ncdf((line + margin - x) / sd).
    // Attackers who may be offside are taken out one at a time, the most clearly offside first.
    const OF = M.offside, defx = pl.filter((q) => q.def).map((q) => q.x).sort((u, v) => v - u);
    const line = Math.max(defx.length > 1 ? defx[1] : -Infinity, bx, 0);
    let attMin = Infinity, jc = -1;
    pl.forEach((q, j) => { if (!q.def) { const d = Math.hypot(q.x - bx, q.y - by); if (d < attMin) { attMin = d; jc = j; } } });
    const onside = pl.map((q) => {
      if (q.def) return 1;
      const d = Math.hypot(q.x - bx, q.y - by);
      if (d <= attMin + 1e-9 && d < 2.0) return 1;               // the player on the ball
      return ncdf((line + OF.margin - q.x) / OF.sd);
    });
    const wOff = onside.map((p, j) => (pl[j].def ? 0 : clamp((OF.counts - p) / OF.counts, 0, 1)));
    const offOrder = wOff.map((v, j) => [v, j]).filter((e) => e[0] > 0).sort((u, v) => v[0] - u[0]).map((e) => e[1]);
    // where the ball goes next: a mixture of Gaussians ahead of the ball, normalised over the pitch cells
    const T = M.transition, a = new Float64Array(nc); let asum = 0;
    for (let c = 0; c < nc; c++) {
      let d = 0;
      for (let k = 0; k < T.weights.length; k++) {
        const ux = (G.cx[c] - bx - T.mu_x[k]) / T.sx[k], uy = (G.cy[c] - by) / T.sy[k];
        d += T.weights[k] * Math.exp(-0.5 * ux * ux - 0.5 * uy * uy) / (2 * Math.PI * T.sx[k] * T.sy[k]);
      }
      a[c] = d; asum += d;
    }
    // the carrier's run (dsv.value.CarrierRun): where the ball goes next, leaning the way the attacker nearest the
    // ball has been running; his velocity from past positions as recorded, unless another attacker is now nearest
    // (then his tracked velocity) or you moved him with "stand still"
    const cq = jc >= 0 ? pl[jc] : null;
    const cv = !cq ? [0, 0] : (cq.id === mo.carrier && mo.carrier_vel) ? (cq.moved && mo.still ? [0, 0] : mo.carrier_vel)
      : [cq.vx, cq.vy];
    const RN = M.run, au = new Float64Array(nc);
    let umax = -Infinity;
    for (let c = 0; c < nc; c++) {
      const dx = G.cx[c] - bx, dy = G.cy[c] - by;
      au[c] = RN.mix * Math.log(Math.max(a[c], 1e-300)) + RN.run * (dx * cv[0] + dy * cv[1]) / Math.max(Math.hypot(dx, dy), 1) / RN.scale;
      if (au[c] > umax) umax = au[c];
    }
    let rsum = 0, rrg = 0, rrt = 0;
    for (let c = 0; c < nc; c++) { const e = Math.exp(au[c] - umax); rsum += e; rrg += e * G.xg[c]; rrt += e * G.xt[c]; }
    const rd_run_xg = rrg / rsum, rd_run_xt = rrt / rsum;
    // the goal as it is guarded (dsv.xg.xg_guarded): the typical map shifted by what the actual keeper and blockers
    // change against a keeper standing where keepers stand for this ball position, with nobody in the way
    const XG = M.xg, half = m.L / 2, PY = XG.post_y, gkp = pl.find((q) => q.def && q.gk) || null;
    const bgx = bx - half, bdist = Math.hypot(bgx, by), kd = XG.keeper.ball_dist, kv = XG.keeper.depth;
    let tdepth = kv[0];
    if (bdist >= kd[kd.length - 1]) tdepth = kv[kv.length - 1];
    else for (let q = 1; q < kd.length; q++) if (bdist <= kd[q]) { tdepth = bdist <= kd[0] ? kv[0] : kv[q - 1] + (kv[q] - kv[q - 1]) * (bdist - kd[q - 1]) / (kd[q] - kd[q - 1]); break; }
    const tkx = tdepth * bgx / Math.max(bdist, 1e-6), tky = tdepth * by / Math.max(bdist, 1e-6);
    // the keeper guarding the goal: where the tracking puts him, pulled towards where keepers usually stand the
    // longer the camera has not seen him (dsv.threat.keeper_trust); a keeper moved here counts as seen
    let gx = gkp ? gkp.x : 0, gy = gkp ? gkp.y : 0;
    if (gkp && !gkp.det && !gkp.moved) {
      const t = Math.pow(0.5, (mo.gk_since == null ? M.unseen_half_life : mo.gk_since) / M.unseen_half_life);
      gx = tkx + half + t * (gx - tkx - half); gy = tky + t * (gy - tky);
    }
    const gkx = gx - half, gky = gy;
    const covPlayers = pl.filter((q) => q.def && !q.gk).map((q) => [q.x - half, q.y, false]);
    if (gkp) covPlayers.push([gkx, gky, true]);
    const keeper = (sx, sy, dist, kx, ky) => {   // [distance from the shot line, from the goal centre]; behind the ball = absent
      const ux = -sx / Math.max(dist, 1e-6), uy = -sy / Math.max(dist, 1e-6), rx = kx - sx, ry = ky - sy;
      const wk = clamp(((rx * ux + ry * uy) - XG.ahead[0]) / (XG.ahead[1] - XG.ahead[0]), 0, 1);
      return [wk * Math.min(Math.abs(rx * uy - ry * ux), XG.off_max) + (1 - wk) * XG.off_max,
              wk * Math.min(Math.hypot(kx, ky), XG.dist_max) + (1 - wk) * XG.dist_max];
    };
    const prob = (f) => { const k = XG.coef; let z = k[0]; for (let q = 0; q < f.length; q++) z += k[q + 1] * f[q]; return sigm(z); };
    const geo = (sx, sy) => { const dist = Math.hypot(sx, sy); return [dist, Math.abs(Math.atan2(PY - sy, -sx) - Math.atan2(-PY - sy, -sx))]; };
    const pgap = (g) => erf(g / (2 * Math.SQRT2 * XG.aim_error));
    // where the keeper is not guarding, the outfield cover counts by geometry (dsv.xg._unguarded)
    const unguarded = (sx, sy) => {
      const cv = goalCover(XG.cover, PY, sx, sy, covPlayers), ct = goalCover(XG.cover, PY, sx, sy, [[tkx, tky, true]]);
      const aw = Number.isFinite(cv.c_gk) ? clamp(1 - cv.c_gk / Math.max(ct.c_gk, 1e-6), 0, 1) : 0;
      return { cv, aw, factor: 1 - aw * (1 - clamp(pgap(cv.g_all) / Math.max(pgap(cv.g_gk), 1e-9), 0, 1)) };
    };
    const xgGuarded = (sx, sy) => {
      const [dist, ang] = geo(sx, sy), act = gkp ? keeper(sx, sy, dist, gkx, gky) : XG.unknown, typ = keeper(sx, sy, dist, tkx, tky);
      const u = unguarded(sx, sy);
      return u.factor * prob([dist, Math.log(Math.max(dist, 0.5)), ang, 0, XG.ctx.c_out + u.cv.c_out * (1 - u.aw),
                              XG.ctx.gk_off_line + act[0] - typ[0], XG.ctx.gk_dist_goal + act[1] - typ[1], XG.press, XG.close, ang * ang, 0]);
    };
    const xgNow = (sx, sy, press, close) => {
      const [dist, ang] = geo(sx, sy), act = gkp ? keeper(sx, sy, dist, gkx, gky) : XG.unknown, u = unguarded(sx, sy);
      return u.factor * prob([dist, Math.log(Math.max(dist, 0.5)), ang, 0, u.cv.c_out * (1 - u.aw), act[0], act[1], press, close, ang * ang, 0]);
    };
    const pcAtt = new Float32Array(nc), oxg = new Float32Array(nc), oxt = new Float32Array(nc);
    const steps = Math.round(P.t_max / P.dt), dt = P.dt, ce = P.check_every, live = mo.live !== false;
    const active = new Uint8Array(np).fill(1);
    // each player's control of one cell (the fast integration of dsv.pitchcontrol._integrate_rows) into out
    const control = (cx, cy, out) => {
      let first = Infinity;
      for (let j = 0; j < np; j++) {
        tau[j] = P.t_react + Math.hypot(cx - rx[j], cy - ry[j]) * inv[j];
        if (tau[j] - lead[j] < first) first = tau[j] - lead[j];
        out[j] = 0;
      }
      const t0 = Math.max(Math.hypot(cx - bx, cy - by) / P.ball_speed, first);
      let rem = 1;
      for (let s = 0; s < steps; s++) {
        const tt = t0 + s * dt; let rate = 0;
        for (let j = 0; j < np; j++) {
          const z = al[j] * (tau[j] - tt);
          if (z > 23 || !active[j]) { w[j] = 0; continue; }       // arrival chance below 1e-10, or out of the play
          w[j] = lam[j] / (1 + Math.exp(z < -50 ? -50 : z)); rate += w[j];
        }
        const gain = rem * (1 - Math.exp(-rate * dt)), g = gain / Math.max(rate, 1e-12);
        for (let j = 0; j < np; j++) out[j] += g * w[j];
        rem -= gain;
        if (s % ce === ce - 1 && rem < P.tol) break;
      }
    };
    let rdg = 0, rdt = 0, tcg = 0, tct = 0, tcgg = 0;
    for (let c = 0; c < nc; c++) {
      const cx = G.cx[c], cy = G.cy[c];
      active.fill(1);
      control(cx, cy, acc);
      for (const j of offOrder) {               // offside: mix in the control without him (and those before him)
        active[j] = 0;
        control(cx, cy, tmp);
        for (let q = 0; q < np; q++) acc[q] = (1 - wOff[j]) * acc[q] + wOff[j] * tmp[q];
      }
      let pa = 0;
      const wg = a[c] / asum * G.xg[c], wt = a[c] / asum * G.xt[c], wgd = a[c] / asum * xgGuarded(cx - half, cy);
      for (let j = 0; j < np; j++) { if (pl[j].def) share[j] += wg * acc[j]; else pa += acc[j]; }
      pcAtt[c] = pa; oxg[c] = (live ? wgd : wg) * pa; oxt[c] = wt * pa;
      rdg += wg; rdt += wt; tcg += wg * pa; tct += wt * pa; tcgg += wgd * pa;
    }
    // cover: the danger taken away by reaching the ball first against the danger left with the goal as guarded
    // (in live play; in a break, with the goal as usually guarded: dsv.defense.add_cover_columns)
    const left = live ? tcgg : tcg, covered = Math.max(rdg - tcg, 0), denom = Math.max(covered + left, 1e-12);
    const cover_xg = covered / denom, cover_xt = 1 - tct / rdt, shares = {};
    let dgs = 0, press = 10, close = 0;
    pl.forEach((q, j) => {
      if (!q.def) return;
      shares[q.id] = share[j] / denom; if (q.x > bx) dgs++;
      const qx = q.gk ? gx : q.x, qy = q.gk ? gy : q.y;               // the keeper as guarding (trusted position)
      const dd = Math.hypot(qx - bx, qy - by); press = Math.min(press, dd); if (dd < 3) close++;
    });
    let xg_now = xgNow(bx - half, by, press, close);
    const uNow = unguarded(bx - half, by);
    const debug = { gk: gkp ? [gx, gy, gkp.x, gkp.y, gkp.det ? 1 : 0] : null, since: mo.gk_since, press, close,
                    aw: uNow.aw, factor: uNow.factor, c_out: uNow.cv.c_out, c_gk: uNow.cv.c_gk, g_gk: uNow.cv.g_gk,
                    g_all: uNow.cv.g_all, ball: [bx, by] };
    // the two-part model: controls, a flexible description of the ball's position, the rest of its situation
    // (dsv.defense.situation_features: the ball's state, the carrier's run, the state where the ball is
    // dangerous), logit cover
    const dx = M.goal_x - bx, ay = Math.abs(by), dist = Math.hypot(dx, ay), SI = M.situation, SF = SI.fill;
    const feats = [dist, dist * dist, Math.atan2(7.32 * dx, dx * dx + ay * ay - 3.66 * 3.66), ay, bx,
                   Math.log(Math.max(rdt, M.eps)), Math.log(Math.max(rdg, M.eps))];
    const speed = clamp(mo.speed == null ? SF.ball_speed : mo.speed, 0, 40), height = clamp(mo.height == null ? SF.ball_height : mo.height, 0, 8);
    const attD = clamp(Number.isFinite(attMin) ? attMin : SF.att_to_ball, 0, 40), lspeed = Math.log1p(speed), latt = Math.log(0.3 + attD);
    // the xG of a typical shot from where the ball is, nobody in the way, and none from behind the goal line it
    // attacks (dsv.defense.ball_danger)
    const [bd, ba] = geo(bx - M.goal_x, by);
    const v_ball = bx > M.goal_x ? 0
      : prob([bd, Math.log(Math.max(bd, 0.5)), ba, 0, XG.ctx.c_out, XG.ctx.gk_off_line, XG.ctx.gk_dist_goal, XG.press, XG.close, ba * ba, 0]);
    const MV = SI.moving, moving = height > MV.height || (speed > MV.speed && attD > MV.att);
    const groups = {
      state: [live ? 1 : 0, lspeed, height, latt],
      run: [Math.log(Math.max(rd_run_xt, M.eps)), Math.log(Math.max(rd_run_xg, M.eps))],
      danger: [latt * v_ball, height * v_ball, lspeed * v_ball, (moving ? 1 : 0) * v_ball],
    };
    const pick = (gs) => [].concat(...(gs || ["state", "run", "danger"]).map((g) => groups[g]));
    const sit = pick(SI.groups), sitT = pick(SI.typical_groups);
    let zt = M.typical[0]; feats.forEach((v, k) => { zt += M.typical[k + 1] * v; }); zt += M.typical[8] * dgs;
    sitT.forEach((v, k) => { zt += M.typical[9 + k] * v; });
    const typical = sigm(zt);
    const shot = (cov) => {
      const X = [mo.t_in_poss, dgs, ...feats, ...sit, logit(cov)];
      let z = M.two_part[0]; X.forEach((v, k) => { z += M.two_part[k + 1] * v; });
      return sigm(z);
    };
    let p_shot = shot(cover_xg), p_typical = shot(typical);
    if (mo.penalty) { p_shot = 1; p_typical = 1; xg_now = XG.penalty; }      // a penalty kick: a shot for certain
    const offside = {};
    pl.forEach((q, j) => { if (!q.def && onside[j] < 0.5) offside[q.id] = onside[j]; });
    return { pcAtt, oxg, oxt, rd_xg: rdg, rd_xt: rdt, tc_xg: tcg, tc_xg_guard: tcgg, tc_left: left, tc_xt: tct, cover_xg, cover_xt,
             shares, dgs, typical, p_shot, p_typical, xg_now, live, offside, penalty: !!mo.penalty,
             keeper_trusted: gkp ? (gkp.det || gkp.moved) : true, rd_run_xg, rd_run_xt, carrier: cq ? cq.id : null,
             carrier_vel: cv, v_ball, moving, debug };
  };
})();
