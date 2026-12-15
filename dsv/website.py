"""
dsv.website
===========
Build the Defensive Cover website: a static folder (open index.html, no
server needed) with every possession of every match, the model recomputed in
the browser so any player or the ball can be moved, and the critical
moments, presses and shots of each match.

    python -m dsv site --out website             # the 20 open-data matches
    python -m dsv site --matches 1925299 2017461  # any SkillCorner match ids
    python -m dsv site --zip                      # also write website.zip

Each match becomes one file, website/data/match_<id>.js, holding the
tracking of every possession moment (5 a second) and the model's values
computed here, so the browser can check its own computation against them
(open explorer.html#selftest). The page loads match files with script tags,
which browsers allow from a local folder.

For the 20 open-data matches the per-moment values are read from the cache
of scripts/06_threat.py when it exists (same speeds and model); any other
match is computed here, which takes a few minutes per match.
"""
from __future__ import annotations

import base64
import gzip
import json
import shutil
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from . import data as D
from . import defense as DF
from . import pitchcontrol as PC
from . import threat as T
from . import value as V
from . import xg

WEB = Path(__file__).with_name("web")
PRESS_OUTCOMES = ["", "beaten", "stopped the danger", "reduced the danger", "forced it backward"]
EVENT_KINDS = ["ball", "press", "shot"]


# --------------------------------------------------------------------------- #
# Binary packing: typed arrays, delta-coded along time, gzip, base64
# --------------------------------------------------------------------------- #
class _Pack:
    """Sections of typed arrays in one buffer, each aligned to 8 bytes. A
    section with delta=True stores differences along its last axis (first
    value absolute); integer wrap-around makes the round trip exact."""

    def __init__(self):
        self.buf, self.sections = bytearray(), []

    def add(self, name: str, arr, dtype: str, delta: bool = False, scale: Optional[float] = None):
        a = np.asarray(arr)
        if scale is not None:
            a = np.round(a.astype(float) * scale)
        a = a.astype(np.int64) if np.dtype(dtype).kind in "iu" else a.astype(dtype)
        if delta:
            a = np.concatenate([a[..., :1], np.diff(a, axis=-1)], axis=-1)
        b = np.ascontiguousarray(a.astype(dtype)).tobytes()
        self.buf += b"\0" * ((-len(self.buf)) % 8)
        self.sections.append(dict(name=name, dtype=dtype, offset=len(self.buf), length=int(a.size),
                                  shape=list(a.shape), delta=delta, scale=scale))
        self.buf += b

    def encoded(self) -> str:
        return base64.b64encode(gzip.compress(bytes(self.buf), 9, mtime=0)).decode("ascii")


def _ffill_rows(a: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Carry each row's last present value forward over absent entries (so
    deltas stay small); entries before the first present one take it."""
    out = np.nan_to_num(a.astype(float))
    n = a.shape[1]
    for s in range(a.shape[0]):
        idx = np.where(present[s], np.arange(n), 0)
        idx = np.maximum.accumulate(idx)
        first = np.argmax(present[s]) if present[s].any() else 0
        idx[: first] = first
        out[s] = out[s][idx]
    return out


# --------------------------------------------------------------------------- #
# One match
# --------------------------------------------------------------------------- #
def load_match(match_id: int, data_dir: str | Path = "data", download: bool = False):
    md = D.download_open_match(match_id, data_dir) if download else Path(data_dir) / "matches" / str(match_id)
    meta = D.load_match_metadata(md, match_id)
    players, ball = D.normalize_direction(*D.load_tracking(md, match_id, meta), meta)
    return meta, D.add_velocity(players), ball, D.load_events(md, match_id), D.load_phases(md, match_id)


def compute_frames(meta, players, ball, events, phases, vmax: dict, model: T.ThreatModel = T.ThreatModel()):
    """Every possession moment (5 a second) of a match: possessions and the
    frame table of `dsv.threat.match_threat` with the xG-from-here map."""
    poss = T.team_possessions(events, meta)
    frames = T.match_threat(players, ball, poss, meta, vmax, model, step=2, phases=phases,
                            comparisons=T.Comparisons(values={"xg_here": xg.xg_from_here}, guard=True))
    return poss, frames


def _events(events: pd.DataFrame, poss: pd.DataFrame, grades: Optional[dict], match_id: int) -> list:
    """[frame_start, frame_end, kind, player_id, possession index, outcome, subtype, goal, grade...]:
    receptions and shots of the team in possession, presses of the defending
    team, each in the possession whose frames contain its start."""
    starts, ends = poss["frame_start"].to_numpy(), poss["frame_end"].to_numpy()
    teams = poss["team_id"].to_numpy()
    subtypes = sorted(events.loc[events["event_type"] == "on_ball_engagement", "event_subtype"].dropna().unique())
    out = []
    for _, e in events[events["event_type"].isin(["player_possession", "on_ball_engagement"])].iterrows():
        fs = int(e["frame_start"])
        k = int(np.searchsorted(starts, fs, side="right")) - 1
        if k < 0 or fs > ends[k] or pd.isna(e.get("player_id")):
            continue
        press = e["event_type"] == "on_ball_engagement"
        if press == (e["team_id"] == teams[k]):
            continue
        if press:
            flags = [PRESS_OUTCOMES.index(lab) for lab, cols in
                     (("beaten", ("beaten_by_possession", "beaten_by_movement")),
                      ("stopped the danger", ("stop_possession_danger",)),
                      ("reduced the danger", ("reduce_possession_danger",)),
                      ("forced it backward", ("force_backward",)))
                     if any(pd.notna(e.get(c)) and bool(e.get(c)) for c in cols)]
            g = (grades or {}).get((match_id, str(e["event_id"])))
            out.append([fs, int(e["frame_end"]), 1, int(e["player_id"]), k, flags[0] if flags else 0,
                        subtypes.index(e["event_subtype"]) if e["event_subtype"] in subtypes else -1, 0,
                        *([round(100 * x, 1) for x in g] if g is not None else [])])
        else:
            shot = e.get("end_type") == "shot"
            out.append([fs, int(e["frame_end"]), 2 if shot else 0, int(e["player_id"]), k, 0, -1,
                        int(shot and e.get("game_interruption_after") == "goal_for")])
    return out, [s.replace("_", " ") for s in subtypes]


def _moments(meta, frames: pd.DataFrame, poss: pd.DataFrame, listed: Optional[pd.DataFrame]) -> list:
    """The critical moments: the held-out lists of scripts/16_moments.py when
    given, otherwise computed with the shipped constants."""
    if listed is not None and len(listed):
        m = listed.copy()
        m["defending_home"] = m["defending_team"] == meta.home_name
        cols = dict(cover="cover", typical="typical_cover", shot5="shot_within_5s")
    else:
        from .score import describe_moments
        f = DF.shot_frames(frames, poss, meta.fps)
        if not len(f):
            return []
        m = describe_moments(DF.critical_moments(f, DF.OPEN_DATA_TWO_PART, DF.OPEN_DATA_TYPICAL_COVER, top=10), meta)
        m["rank"] = m.groupby("attacking_team_id")["excess"].rank(ascending=False, method="first").astype(int)
        m["defending_home"] = m["attacking_team_id"] != meta.home_team_id
        cols = dict(cover="cover_xg_here", typical="typical_cover", shot5="y")
    return [dict(home=bool(r["defending_home"]), rank=int(r["rank"]), possession_id=int(r["possession_id"]),
                 frame=int(r["frame"]), where=r["where"], cover=round(float(r[cols["cover"]]), 4),
                 typical=round(float(r[cols["typical"]]), 4), p_shot=round(float(r["p_shot"]), 4),
                 p_typical=round(float(r["p_typical"]), 4), shot5=bool(r[cols["shot5"]]))
            for _, r in m.sort_values(["defending_home", "rank"]).iterrows()]


def match_payload(meta, players, ball, events, frames: pd.DataFrame, poss: pd.DataFrame, vmax: dict,
                  moments: Optional[pd.DataFrame] = None, grades: Optional[dict] = None,
                  model: T.ThreatModel = T.ThreatModel()) -> dict:
    """Everything the explorer needs for one match. `frames` is a
    `match_threat` table with the guarded xg_here comparison and phases."""
    f = DF.add_cover_columns(frames.dropna(subset=["rd", "rd_xg_here", "tc_xg_here", "tc_xg_guard", "cover",
                                                   "ball_x", "ball_y"]))
    f = f[f["rd"] > 0]
    f["p_shot"] = DF.OPEN_DATA_TWO_PART.predict(f)
    f["typical"] = DF.OPEN_DATA_TYPICAL_COVER.predict(f)
    poss = poss[poss["possession_id"].isin(f["possession_id"])].sort_values("frame_start").reset_index(drop=True)
    order = {pid: k for k, pid in enumerate(poss["possession_id"])}
    f["pk"] = f["possession_id"].map(order)
    f = f.sort_values(["pk", "frame"]).reset_index(drop=True)
    n = len(f)

    fx = T._Frames(players, ball, meta, vmax, model.params)
    idx = np.searchsorted(fx.uframes, f["frame"].to_numpy())
    slots = np.unique(np.concatenate([fx.pid[fx.start[i]:fx.end[i]] for i in idx]))
    S = len(slots)
    X, Y, VX, VY = (np.zeros((S, n)) for _ in range(4))
    ST = np.zeros((S, n), np.uint8)
    gk_since = np.full(n, 255, np.uint8)            # the defending keeper's time out of view, 0.1 s; 255 = no keeper
    ah = f["attacking_home"].astype(bool).to_numpy()
    for r, i in enumerate(idx):
        a, b = fx.start[i], fx.end[i]
        s = np.searchsorted(slots, fx.pid[a:b])
        X[s, r], Y[s, r] = fx.pos[a:b, 0], fx.pos[a:b, 1]
        VX[s, r], VY[s, r] = fx.vel[a:b, 0], fx.vel[a:b, 1]
        ST[s, r] = np.where(fx.det[a:b], 2, 1)
        k = np.flatnonzero(fx.gk[a:b] & (fx.home[a:b] != ah[r]))
        if len(k):
            gk_since[r] = min(int(round(10 * fx.since_seen[a + k[0]])), 254)
    present = ST > 0
    bxy = fx.ball.reindex(f["frame"]).to_numpy(float)

    phases = sorted(f["phase"].fillna("none").unique()) if "phase" in f else ["none"]
    pk = _Pack()
    pk.add("frame", f["frame"], "<i4", delta=True)
    pk.add("poss", f["pk"], "<u2")
    for name, a in (("x", X), ("y", Y)):
        pk.add(name, _ffill_rows(a, present), "<i2", delta=True, scale=100)       # cm
    for name, a in (("vx", VX), ("vy", VY)):
        pk.add(name, _ffill_rows(a, present), "<i2", delta=True, scale=100)       # cm/s
    pk.add("st", ST, "<u1")
    pk.add("bx", bxy[:, 0], "<i2", delta=True, scale=100)
    pk.add("by", bxy[:, 1], "<i2", delta=True, scale=100)
    for name, col in (("cover_xg", "cover_xg_here"), ("cover_xt", "cover"), ("p_shot", "p_shot"),
                      ("typical", "typical"), ("xg_now", "xg_now")):
        pk.add(name, f[col].clip(0, 1), "<u2", scale=65535)
    pk.add("rd_xg", f["rd_xg_here"], "<f4")
    pk.add("rd_xt", f["rd"], "<f4")
    pk.add("rd_run_xg", f["rd_run_xg_here"], "<f4")
    pk.add("rd_run_xt", f["rd_run"], "<f4")
    pk.add("dgs", f["def_goal_side"], "<u1")
    pk.add("phase", f["phase"].fillna("none").map({p: k for k, p in enumerate(phases)}) if "phase" in f
           else np.zeros(n), "<u1")
    # the ball's state (cm/s and cm; 65535 = not tracked), the keeper's time out of view, penalty kicks
    for name, col in (("bspd", "ball_speed"), ("bz", "ball_height")):
        v = f[col].to_numpy(float) if col in f else np.full(n, np.nan)
        pk.add(name, np.where(np.isfinite(v), np.clip(np.round(v * 100), 0, 65534), 65535), "<u2")
    pk.add("gks", gk_since, "<u1")
    pk.add("pen", DF.is_penalty(f).astype(np.uint8), "<u1")
    # the carrier's run (dsv.threat.match_threat): his roster slot (255: none) and his velocity from past
    # positions only, tracking frame, cm/s
    sg = np.where(ah, 1.0, -1.0)
    cid = f["carrier_id"].fillna(-1).astype(np.int64).to_numpy()
    k = np.clip(np.searchsorted(slots, cid), 0, S - 1)
    pk.add("cid", np.where(slots[k] == cid, k, 255), "<u1")
    pk.add("cvx", sg * f["carrier_vx"].fillna(0.0).to_numpy(float), "<i2", delta=True, scale=100)
    pk.add("cvy", sg * f["carrier_vy"].fillna(0.0).to_numpy(float), "<i2", delta=True, scale=100)

    periods = sorted(meta.periods)
    roster = []
    for pid in slots:
        pl = meta.players.get(int(pid))
        roster.append(dict(
            id=int(pid), num=pl.number if pl else None, name=pl.name if pl else str(pid),
            home=bool(pl.is_home) if pl else bool(fx.home[np.flatnonzero(fx.pid == pid)[0]]),
            gk=int(D.player_group(meta, int(pid)) == "Goalkeeper"), pos=pl.position_group if pl else None,
            vmax=[round(float(vmax.get((int(pid), int(q)), model.params.vmax_default)), 4) for q in periods]))

    ev, subtypes = _events(events, poss, grades, meta.match_id)
    first_rows = f.groupby("pk").indices
    raw = meta.raw or {}
    short = lambda side, full: (raw.get(side) or {}).get("short_name") or full  # noqa: E731
    grid = PC.make_grid(meta.pitch_length, meta.pitch_width, model.cell)
    c = grid.cells
    L, W = meta.pitch_length, meta.pitch_width
    return dict(
        id=int(meta.match_id), home=meta.home_name, away=meta.away_name,
        home_short=short("home_team", meta.home_name), away_short=short("away_team", meta.away_name),
        date=str(raw.get("date_time", ""))[:10], score=[raw.get("home_team_score"), raw.get("away_team_score")],
        L=L, W=W, fps=meta.fps, periods=[[int(q), int(meta.periods[q]["start_frame"]), int(meta.periods[q]["end_frame"])]
                                         for q in periods],
        grid=dict(gx=len(grid.xs), gy=len(grid.ys),
                  xg=base64.b64encode(xg.xg_from_here(c, L, W).astype("<f4").tobytes()).decode("ascii"),
                  xt=base64.b64encode(V.zone_value_at(model.xt, c[:, 0] / L + 0.5, c[:, 1] / W + 0.5)
                                      .astype("<f4").tobytes()).decode("ascii")),
        roster=roster, phases=phases, subtypes=subtypes, outcomes=PRESS_OUTCOMES, kinds=EVENT_KINDS,
        possessions=[[int(p["possession_id"]), int(not p["attacking_home"]), int(p["period"]), int(p["frame_start"]),
                      int(p["frame_end"]), int(bool(p["shot"])), int(bool(p["goal"])),
                      p["phases"] if isinstance(p.get("phases"), str) else "",
                      int(first_rows[k][0]), int(first_rows[k][-1])]
                     for k, p in poss.iterrows()],
        events=ev, moments=_moments(meta, frames, poss, moments),
        rows=n, sections=pk.sections, blob=pk.encoded())


# --------------------------------------------------------------------------- #
# The site
# --------------------------------------------------------------------------- #
# How a defense adjusts, for the explorer's "the defense adjusts" option, measured on every moment of the 20
# matches with the defending outfield players in the attacking frame (fitted outside the pipeline so far):
# block   the centre of the defending outfield players moves 0.62 m up or down and 0.39 m across per metre the
#         ball moves (held out by match it places the block within 10 m, against 21 m for a fixed block);
# mates   with one defender off his usual spot (beyond the block's move), each team-mate is off his by 0.68 m up
#         or down and 0.32 m across per metre: lines move together. An association, not a cause.
DEFENSE_REACTION = dict(block=(0.62, 0.39), mates=(0.68, 0.32))


def model_constants(model: T.ThreatModel = T.ThreatModel()) -> dict:
    prm, tr = model.params, model.transition
    return dict(
        pc=dict(t_react=prm.t_react, sigma=prm.sigma, sigma_extrap=prm.sigma_extrap or prm.sigma, lam=prm.lam,
                lam_gk_mult=prm.lam_gk_mult, ball_speed=prm.ball_speed, dt=prm.dt, t_max=prm.t_max, tol=prm.tol,
                lead=3.5, check_every=4),
        transition=dict(weights=list(map(float, tr.weights)), mu_x=list(map(float, tr.mu_x)),
                        sx=list(map(float, tr.sx)), sy=list(map(float, tr.sy))),
        xg=dict(coef=list(map(float, xg.OPEN_DATA_XG["coef"])), press=float(xg.TYPICAL_SHOT_CONTEXT["press_dist"]),
                close=float(xg.TYPICAL_SHOT_CONTEXT["n_close"]), off_max=xg.GK_OFF_LINE_MAX, dist_max=xg.GK_DIST_GOAL_MAX,
                ahead=list(xg.KEEPER_AHEAD), unknown=[xg.GK_UNKNOWN["gk_off_line"], xg.GK_UNKNOWN["gk_dist_goal"]],
                post_y=xg.POST_Y, keeper=dict(ball_dist=list(map(float, xg.TYPICAL_KEEPER_DEPTH["ball_dist"])),
                                              depth=list(map(float, xg.TYPICAL_KEEPER_DEPTH["depth"]))),
                ctx={k: float(xg.TYPICAL_SHOT_CONTEXT[k]) for k in xg.GUARD_FEATURES},
                cover={k: float(v) for k, v in xg.GOAL_COVER.items()}, aim_error=xg.AIM_ERROR,
                penalty=xg.PENALTY_XG),
        offside=dict(margin=T.OFFSIDE_MARGIN_M, sd=T.OFFSIDE_SD_M, counts=T.ONSIDE_COUNTS),
        react=dict(block=list(DEFENSE_REACTION["block"]), mates=list(DEFENSE_REACTION["mates"])),
        unseen_half_life=T.UNSEEN_HALF_LIFE_S,
        run=dict(mix=model.run.mix, run=model.run.run, scale=model.run.scale_mps, lag=model.run.lag_s),
        situation=dict(names=list(DF.SITUATION), fill={k: float(v) for k, v in DF.SITUATION_FILL.items()},
                       groups=list(DF._groups(DF.OPEN_DATA_TWO_PART.situation)),
                       typical_groups=list(DF._groups(DF.OPEN_DATA_TYPICAL_COVER.situation)),
                       moving=dict(height=DF.MOVING_HEIGHT_M, speed=DF.MOVING_SPEED_MPS, att=DF.MOVING_ATT_M)),
        two_part=list(map(float, DF.OPEN_DATA_TWO_PART.coef)), typical=list(map(float, DF.OPEN_DATA_TYPICAL_COVER.coef)),
        cover_coef=float(DF.OPEN_DATA_TWO_PART.cover_effect), goal_x=DF.OPEN_DATA_TWO_PART.length / 2, eps=DF.EPS,
        horizon_s=5, mean_shots_prevented=DF.OPEN_DATA_MEAN_SHOTS_PREVENTED)


def _js(call: str, obj) -> str:
    s = json.dumps(obj, separators=(",", ":"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return f"{call}({s});\n"


def build_site(out: str | Path, match_ids: Optional[Iterable[int]] = None, data_dir: str | Path = "data",
               download: bool = False, stories: Optional[list] = None, zip_: bool = False, log=print,
               static_only: bool = False) -> Path:
    """Write the website to `out`. `match_ids` default to every match in
    data_dir/matches. Uses data_dir/derived (scripts 06, 12, 16) when
    present: cached per-moment values, press grades, held-out moments.
    static_only=True refreshes the pages and scripts and keeps the data."""
    out, data_dir = Path(out), Path(data_dir)
    derived = data_dir / "derived"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(WEB, out, dirs_exist_ok=True)
    (out / "data").mkdir(exist_ok=True)
    if static_only:                       # pages and scripts only, keep the match data already there
        idx = out / "data" / "index.js"
        if idx.exists():                  # the model's constants come from the code: refresh them too
            s = idx.read_text(encoding="utf-8").strip()
            body = json.loads(s[len("DSV.setIndex("):-2])
            body["model"] = model_constants()
            idx.write_text(_js("DSV.setIndex", body), encoding="utf-8")
        if zip_:
            shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
        return out
    ids = list(match_ids) if match_ids else D.list_open_matches(data_dir)

    vt = PC.vmax_table(pd.read_csv(derived / "v95_by_player_half.csv")) if (derived / "v95_by_player_half.csv").exists() else None
    grades = None
    if (derived / "press_values.csv").exists():
        pr = pd.read_csv(derived / "press_values.csv", usecols=["match_id", "event_id", "value", "ball_part", "shape_part"])
        grades = {(int(m), str(e)): (v, b, s) for m, e, v, b, s in pr.itertuples(index=False)}
    listed = pd.read_csv(derived / "critical_moments.csv") if (derived / "critical_moments.csv").exists() else None

    index = []
    for mid in ids:
        mid = int(mid)
        meta, players, ball, events, phases = load_match(mid, data_dir, download)
        cache_f, cache_p = derived / "threat" / f"{mid}_frames.csv.gz", derived / "threat" / f"{mid}_possessions.csv"
        if vt is not None and cache_f.exists() and cache_p.exists() and (vt["match_id"] == mid).any():
            vmax = PC.vmax_lookup(vt, mid)
            frames, poss = pd.read_csv(cache_f, low_memory=False), pd.read_csv(cache_p)
            if "rd_run" not in frames.columns:          # a cache from before the carrier's run was recorded
                frames = T.add_carrier_run(frames, players, ball, meta)
            how = "cached values"
        else:
            vmax = PC.vmax_lookup(PC.vmax_table(D.compute_v95(players, meta), floors=PC.SKILLCORNER_VMAX_FLOORS), mid)
            poss, frames = compute_frames(meta, players, ball, events, phases, vmax)
            how = "computed"
        mm = listed[listed["match_id"] == mid] if listed is not None else None
        pay = match_payload(meta, players, ball, events, frames, poss, vmax, mm if mm is not None and len(mm) else None,
                            grades)
        path = out / "data" / f"match_{mid}.js"
        path.write_text(_js("DSV.addMatch", pay), encoding="utf-8")
        index.append(dict(id=mid, home=pay["home"], away=pay["away"], home_short=pay["home_short"],
                          away_short=pay["away_short"], date=pay["date"], score=pay["score"], rows=pay["rows"],
                          possessions=len(pay["possessions"]), mb=round(path.stat().st_size / 1e6, 1)))
        log(f"  {mid}: {pay['home_short']} v {pay['away_short']}, {pay['rows']:,} moments ({how}), "
            f"{index[-1]['mb']} MB")
        del players, ball, frames, pay
    index.sort(key=lambda m: (m["date"], m["id"]))
    (out / "data" / "index.js").write_text(_js("DSV.setIndex", dict(model=model_constants(), matches=index,
                                                                      stories=stories or [])), encoding="utf-8")
    if zip_:
        shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
        log(f"wrote {out}.zip")
    return out


__all__ = ["build_site", "match_payload", "compute_frames", "load_match", "model_constants"]
