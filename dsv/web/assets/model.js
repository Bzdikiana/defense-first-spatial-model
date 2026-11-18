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
    return name === "cover_xg" || name === "cover_xt" || name === "p_shot" || name === "typical" ? v * U16 : v;
  };
  DSV.clock = (m, frame) => {
    let q = m.periods[0];
    for (const p of m.periods) if (frame >= p[1]) q = p;
    const s = Math.max(0, (frame - q[1]) / m.fps), min = 45 * (q[0] - 1) + Math.floor(s / 60);
    return `${min}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  };

  /* The players and ball of row r, turned so the team in possession attacks +x (left to right).
     edit: {ov: {id: [x, y]}, ball: [x, y], still: bool}, coordinates in that same frame. */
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
    return { r, p, players, ball: b ? [b[0], b[1]] : [bx, by], ball0: [bx, by], ballMoved: !!b,
             t_in_poss: (c.frame[r] - p.start) / m.fps };
  };

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const logit = (v) => { const u = clamp(v, 1e-4, 1 - 1e-4); return Math.log(u / (1 - u)); };
  const sigm = (z) => 1 / (1 + Math.exp(-z));

  /* Everything at one moment: pitch control per 2 m cell, where the ball can go next, the danger left open,
     cover (xG and xT maps), each defender's share, typical cover and the chance of a shot in the next 5 s. */
  DSV.analyse = function (M, m, mo) {
    const G = m.G, P = M.pc, pl = mo.players, np = pl.length, nc = G.n, bx = mo.ball[0], by = mo.ball[1];
    const kk = Math.PI / Math.sqrt(3);
    const rx = new Float64Array(np), ry = new Float64Array(np), inv = new Float64Array(np), al = new Float64Array(np),
          lam = new Float64Array(np), lead = new Float64Array(np), tau = new Float64Array(np), w = new Float64Array(np),
          acc = new Float64Array(np), share = new Float64Array(np);
    pl.forEach((q, j) => {
      rx[j] = q.x + q.vx * P.t_react; ry[j] = q.y + q.vy * P.t_react; inv[j] = 1 / q.vmax;
      const sg = q.det ? P.sigma : P.sigma_extrap;
      al[j] = kk / sg; lead[j] = P.lead * sg; lam[j] = P.lam * (q.gk ? P.lam_gk_mult : 1);
    });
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
    const pcAtt = new Float32Array(nc), oxg = new Float32Array(nc), oxt = new Float32Array(nc);
    const steps = Math.round(P.t_max / P.dt), dt = P.dt, ce = P.check_every;
    let rdg = 0, rdt = 0, tcg = 0, tct = 0;
    for (let c = 0; c < nc; c++) {
      const cx = G.cx[c], cy = G.cy[c];
      let first = Infinity;
      for (let j = 0; j < np; j++) {
        tau[j] = P.t_react + Math.hypot(cx - rx[j], cy - ry[j]) * inv[j];
        if (tau[j] - lead[j] < first) first = tau[j] - lead[j];
        acc[j] = 0;
      }
      const t0 = Math.max(Math.hypot(cx - bx, cy - by) / P.ball_speed, first);
      let rem = 1;
      for (let s = 0; s < steps; s++) {
        const tt = t0 + s * dt; let rate = 0;
        for (let j = 0; j < np; j++) {
          const z = al[j] * (tau[j] - tt);
          if (z > 23) { w[j] = 0; continue; }          // arrival chance below 1e-10: skip the exponential
          w[j] = lam[j] / (1 + Math.exp(z < -50 ? -50 : z)); rate += w[j];
        }
        const gain = rem * (1 - Math.exp(-rate * dt)), g = gain / Math.max(rate, 1e-12);
        for (let j = 0; j < np; j++) acc[j] += g * w[j];
        rem -= gain;
        if (s % ce === ce - 1 && rem < P.tol) break;
      }
      let pa = 0;
      const wg = a[c] / asum * G.xg[c], wt = a[c] / asum * G.xt[c];
      for (let j = 0; j < np; j++) { if (pl[j].def) share[j] += wg * acc[j]; else pa += acc[j]; }
      pcAtt[c] = pa; oxg[c] = wg * pa; oxt[c] = wt * pa;
      rdg += wg; rdt += wt; tcg += wg * pa; tct += wt * pa;
    }
    const cover_xg = 1 - tcg / rdg, cover_xt = 1 - tct / rdt, shares = {};
    let dgs = 0;
    pl.forEach((q, j) => { if (q.def) { shares[q.id] = share[j] / rdg; if (q.x > bx) dgs++; } });
    // the two-part model: controls, a flexible description of the ball's situation, logit cover
    const dx = M.goal_x - bx, ay = Math.abs(by), dist = Math.hypot(dx, ay);
    const feats = [dist, dist * dist, Math.atan2(7.32 * dx, dx * dx + ay * ay - 3.66 * 3.66), ay, bx,
                   Math.log(Math.max(rdt, M.eps)), Math.log(Math.max(rdg, M.eps))];
    let zt = M.typical[0]; feats.forEach((v, k) => { zt += M.typical[k + 1] * v; }); zt += M.typical[8] * dgs;
    const typical = sigm(zt);
    const shot = (cov) => {
      const X = [mo.t_in_poss, dgs, ...feats, logit(cov)];
      let z = M.two_part[0]; X.forEach((v, k) => { z += M.two_part[k + 1] * v; });
      return sigm(z);
    };
    return { pcAtt, oxg, oxt, rd_xg: rdg, rd_xt: rdt, tc_xg: tcg, tc_xt: tct, cover_xg, cover_xt, shares, dgs,
             typical, p_shot: shot(cover_xg), p_typical: shot(typical) };
  };
})();
