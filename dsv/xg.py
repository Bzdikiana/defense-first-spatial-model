"""
dsv.xg
======
An expected-goals model for SkillCorner tracking, fitted on the SkillCorner
open-data shots alone (the Analytics Cup allows only the competition's data).

Features come from the tracking at the shot frame: shot geometry, headers,
and the positions of the opponents and the keeper. `skillcorner_shots`
builds the shot table; `fit_xg` / `predict_xg` fit and apply the logistic
model; `OPEN_DATA_XG` holds the fitted coefficients (scripts/04_xg.py,
reports/w3_xg.md).

Two danger maps come from it. `xg_from_here` is the xG of a typical shot
from each spot: the keeper in his usual place, nobody in the way. It
describes the ball's situation, whoever is defending. `xg_guarded` is the
same map with the goal guarded as it is at that moment: shifted by how the
actual keeper and the outfield defenders compare with a keeper standing
where keepers stand for that ball position (`TYPICAL_KEEPER_DEPTH`) and
nobody in the way. An empty net with the ball near it makes it large,
blockers make it small, and a keeper up the pitch while the ball is far
away changes nothing. Cover (`dsv.defense`) uses both. `xg_shot_now` is the
xG of a shot from the ball right now, pressure included.

Blockers are measured by how much of the goal mouth they cover from the
shot spot (`goal_cover`): seen from the spot the mouth is an angle, and
each opponent ahead of the shooter covers the directions passing within
his reach (a keeper's grows with the time the ball takes to reach him, a
dive). The share outfield players cover (c_out) is a fitted feature; it
changes smoothly as a player moves, where a count of players inside the
shooting triangle jumps.

A keeper behind the ball (not between it and the goal) is not guarding:
he counts as absent, the value the model gives a keeper far from both the
goal and the shot line, blended in between 2 m behind the ball and level
with it (`KEEPER_AHEAD`).

Where the keeper is not guarding, the 524 shots say nothing: almost none
were taken at an unguarded goal. There the outfield players' cover counts
by geometry instead of the fit: xG is scaled by the chance that a shot
aimed at the middle of the largest open gap lands in it, against the gap
the keeper alone leaves (`AIM_ERROR`), in proportion to how much less of
the mouth the keeper covers than a keeper in his usual place would
(`keeper_away`). A defender on the line of an empty net then matters, more
from far out and less near a post. This part is a physical assumption,
not a fit: fitted to the shots, the same geometry predicts goals worse
than their average rate (reports/w3_xg.md).

Frame: metres, shooting team attacks +x, goal centre at (GOAL_X, 0), posts at
y = +-3.66.
"""
from __future__ import annotations

import json
from typing import Optional

import numpy as np
import pandas as pd

from . import metrics as M

GOAL_X = 0.0          # features are computed relative to the goal line
POST_Y = 7.32 / 2

FEATURES = ["dist", "log_dist", "angle", "header", "c_out", "gk_off_line",
            "gk_dist_goal", "press_dist", "n_close"]
EXTRA_V1 = ("angle^2", "dist*header")
GK_OFF_LINE_MAX, GK_DIST_GOAL_MAX = 20.0, 30.0     # caps; also the values of an absent keeper
KEEPER_AHEAD = (-2.0, 0.0)   # metres ahead of the ball: absent at or below the first, guarding from the second
GK_UNKNOWN = dict(gk_off_line=3.0, gk_dist_goal=1.0)   # no keeper in the tracking
# Reach of a player covering the goal mouth (metres), from the time t the
# ball takes to reach him at v_shot (m/s): r0 + v * max(t - t_react, 0), up
# to a cap; keepers dive, outfield players barely move. A player counts
# fully from `ramp` metres ahead of the shooter, and up to `line` - `ramp`
# metres inside the goal, not at all from `line` metres in.
GOAL_COVER = dict(v_shot=25.0, ramp=1.0, line=1.5,
                  gk_r0=0.8, gk_v=4.0, gk_t=0.25, gk_max=2.8,
                  out_r0=0.5, out_v=1.5, out_t=0.3, out_max=1.0)
# Angular aim error of a shot (radians, about 7 degrees): the chance a shot
# aimed at the middle of an open gap g lands in it is erf(g / (2 sqrt(2) AIM_ERROR)).
AIM_ERROR = 0.12


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def _in_triangle(p, a, b, c):
    """Boolean mask: points p (k, 2) inside triangle abc."""
    def side(p1, p2, p3):
        return (p1[..., 0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[..., 1] - p3[1])
    d1, d2, d3 = side(p, a, b), side(p, b, c), side(p, c, a)
    neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(neg & pos)


def _blockers(opp: np.ndarray, spots: np.ndarray) -> np.ndarray:
    """(k, n): opponent j inside the shooting triangle (spot i, left post,
    right post), the test of `_in_triangle` for many spots at once."""
    px, py = opp[None, :, 0], opp[None, :, 1]
    ax, ay = spots[:, 0:1], spots[:, 1:2]
    lx, ly, rx, ry = 0.0, POST_Y, 0.0, -POST_Y
    d1 = (px - lx) * (ay - ly) - (ax - lx) * (py - ly)
    d2 = np.broadcast_to((px - rx) * (ly - ry) - (lx - rx) * (py - ry), d1.shape)
    d3 = (px - ax) * (ry - ay) - (rx - ax) * (py - ay)
    neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(neg & pos)


def _cover_intervals(spots, players, is_gk, prm: dict = GOAL_COVER):
    """The goal mouth seen from each spot, [lo, hi] (k,) in radians, and the
    directions each player covers, clipped to it (k, n, 2). Goal frame."""
    s = np.atleast_2d(np.asarray(spots, float))
    sx, sy = s[:, 0], s[:, 1]
    fx = np.maximum(-sx, 1e-6)
    lo, hi = np.arctan2(-POST_Y - sy, fx), np.arctan2(POST_Y - sy, fx)
    p = np.asarray(players, float).reshape(-1, 2)
    if not len(p):
        return lo, hi, np.zeros((len(s), 0, 2))
    vx, vy = p[None, :, 0] - sx[:, None], p[None, :, 1] - sy[:, None]
    d = np.hypot(vx, vy)
    ahead = (vx * -sx[:, None] + vy * -sy[:, None]) / np.maximum(np.hypot(sx, sy), 1e-6)[:, None]
    w = np.clip(ahead / prm["ramp"], 0, 1) * np.clip((prm["line"] - p[None, :, 0]) / prm["ramp"], 0, 1)
    t = d / prm["v_shot"]
    gk = np.asarray(is_gk, bool)[None, :]
    r = np.where(gk, np.minimum(prm["gk_r0"] + prm["gk_v"] * np.maximum(t - prm["gk_t"], 0), prm["gk_max"]),
                 np.minimum(prm["out_r0"] + prm["out_v"] * np.maximum(t - prm["out_t"], 0), prm["out_max"]))
    half = np.arctan2(r, np.maximum(d, 1e-6)) * w
    phi = np.arctan2(vy, vx)
    a = np.clip(phi - half, lo[:, None], hi[:, None])
    b = np.clip(phi + half, lo[:, None], hi[:, None])
    empty = b <= a                       # covers nothing: park it at the edge so it splits no gap
    a, b = np.where(empty, lo[:, None], a), np.where(empty, lo[:, None], b)
    return lo, hi, np.stack([a, b], -1)


def _union_and_gap(lo, hi, iv):
    """Share of the mouth the intervals iv (k, n, 2) cover, and the largest
    open gap in it (radians), per spot."""
    width = np.maximum(hi - lo, 1e-9)
    if iv.shape[1] == 0:
        return np.zeros(len(lo)), hi - lo
    o = np.argsort(iv[..., 0], axis=1)
    a, b = np.take_along_axis(iv[..., 0], o, 1), np.take_along_axis(iv[..., 1], o, 1)
    prev = np.maximum.accumulate(np.concatenate([lo[:, None], b], 1), axis=1)[:, :-1]
    covered = np.maximum(0, b - np.maximum(a, prev)).sum(1)
    last = hi - np.maximum(prev[:, -1], b[:, -1])
    gap = np.maximum(np.maximum(0, a - prev).max(1), np.maximum(last, 0))
    return covered / width, gap


def goal_cover(spots, opp_xy, gk_xy: Optional[np.ndarray], prm: dict = GOAL_COVER) -> dict:
    """How much of the goal mouth is covered against a shot from each spot
    (k, 2): the share covered by the outfield players (c_out) and by the
    keeper (c_gk, NaN without a keeper), and the largest open gap (radians)
    the keeper alone leaves (g_gk) and everyone leaves (g_all). Goal frame;
    opp_xy (n, 2) outfield opponents, gk_xy the keeper or None."""
    opp = np.asarray(opp_xy, float).reshape(-1, 2)
    players = opp if gk_xy is None else np.vstack([opp, np.asarray(gk_xy, float).reshape(1, 2)])
    is_gk = np.r_[np.zeros(len(opp), bool), np.ones(int(gk_xy is not None), bool)]
    lo, hi, iv = _cover_intervals(spots, players, is_gk, prm)
    c_out, _ = _union_and_gap(lo, hi, iv[:, ~is_gk])
    c_gk, g_gk = _union_and_gap(lo, hi, iv[:, is_gk])
    _, g_all = _union_and_gap(lo, hi, iv)
    if gk_xy is None:
        c_gk = np.full(len(lo), np.nan)
    return dict(c_out=c_out, c_gk=c_gk, g_gk=g_gk, g_all=g_all)


def p_gap(g, aim_error: float = AIM_ERROR) -> np.ndarray:
    """Chance that a shot aimed at the middle of an open gap of g radians lands in it."""
    from scipy.special import erf
    return erf(np.asarray(g, float) / (2 * np.sqrt(2) * aim_error))


def keeper_away(c_gk, c_gk_typical) -> np.ndarray:
    """How far the keeper is from doing his usual job, 0 to 1: one minus the
    share of the mouth he covers over the share a keeper in his usual place
    would cover. 0 for a keeper the tracking does not have (c_gk NaN)."""
    a = 1 - np.asarray(c_gk, float) / np.maximum(np.asarray(c_gk_typical, float), 1e-6)
    return np.where(np.isfinite(a), np.clip(a, 0.0, 1.0), 0.0)


def guard_features(spots, opp_xy, gk_xy: Optional[np.ndarray]) -> dict:
    """How the goal is guarded against a shot from each spot (k, 2): the
    share of the goal mouth the outfield players cover (c_out, see
    `goal_cover`, with c_gk, g_gk and g_all), blockers inside the shooting
    triangle (n_block, for reference), the keeper's distance from the shot
    line (gk_off_line) and from the goal centre (gk_dist_goal), and how far
    the keeper is ahead of the ball towards goal (gk_ahead). opp_xy (n, 2)
    outfield opponents, gk_xy the keeper or None. Goal frame."""
    s = np.atleast_2d(np.asarray(spots, float))
    opp = np.asarray(opp_xy, float).reshape(-1, 2)
    k = len(s)
    n_block = _blockers(opp, s).sum(1).astype(float) if len(opp) else np.zeros(k)
    cov = goal_cover(s, opp, gk_xy)
    if gk_xy is None:
        return dict(n_block=n_block, gk_off_line=np.full(k, GK_UNKNOWN["gk_off_line"]),
                    gk_dist_goal=np.full(k, GK_UNKNOWN["gk_dist_goal"]), gk_ahead=np.full(k, np.nan), **cov)
    g = np.asarray(gk_xy, float).reshape(2)
    u = -s / np.maximum(np.hypot(s[:, 0], s[:, 1]), 1e-6)[:, None]     # unit vector spot -> goal centre
    rx, ry = g[0] - s[:, 0], g[1] - s[:, 1]
    off = np.minimum(np.abs(rx * u[:, 1] - ry * u[:, 0]), GK_OFF_LINE_MAX)
    ahead = rx * u[:, 0] + ry * u[:, 1]
    w = np.clip((ahead - KEEPER_AHEAD[0]) / (KEEPER_AHEAD[1] - KEEPER_AHEAD[0]), 0.0, 1.0)
    dist_goal = min(float(np.hypot(*g)), GK_DIST_GOAL_MAX)
    return dict(n_block=n_block, gk_off_line=w * off + (1 - w) * GK_OFF_LINE_MAX,
                gk_dist_goal=w * dist_goal + (1 - w) * GK_DIST_GOAL_MAX, gk_ahead=ahead, **cov)


def shot_features(shot_xy, header: bool, opp_xy, gk_xy: Optional[np.ndarray]) -> dict:
    """Features for one shot. Coordinates in metres relative to the goal
    centre, attacking towards +x with the goal line at x = 0 (so shots have
    x < 0). opp_xy: (k, 2) outfield opponents; gk_xy: the opposing keeper or None.
    """
    s = np.asarray(shot_xy, float)
    opp = np.asarray(opp_xy, float).reshape(-1, 2)
    dist = float(np.hypot(*s))
    a1 = np.arctan2(POST_Y - s[1], -s[0])
    a2 = np.arctan2(-POST_Y - s[1], -s[0])
    angle = float(abs(a1 - a2))
    defenders = opp if gk_xy is None else np.vstack([opp, np.asarray(gk_xy, float)[None]])
    gf = {k: float(v[0]) for k, v in guard_features(s[None], opp, gk_xy).items()}
    d_all = np.hypot(*(defenders - s).T) if len(defenders) else np.array([30.0])
    return dict(dist=dist, log_dist=float(np.log(max(dist, 0.5))), angle=angle, header=float(header),
                c_out=gf["c_out"], n_block=gf["n_block"], gk_off_line=gf["gk_off_line"],
                gk_dist_goal=gf["gk_dist_goal"], press_dist=float(min(d_all.min(), 10.0)),
                n_close=float((d_all < 3.0).sum()), gk_ahead=gf["gk_ahead"], c_gk=gf["c_gk"],
                g_gk=gf["g_gk"], g_all=gf["g_all"])


def add_goal_cover(shots: pd.DataFrame) -> pd.DataFrame:
    """c_out, c_gk, g_gk and g_all for a shot table from `skillcorner_shots`
    made before they were recorded, from its opp_xy / opp_gk / sx / sy."""
    rows = []
    for r in shots.itertuples():
        opp = np.array(json.loads(r.opp_xy), float).reshape(-1, 2)
        gk = np.array(json.loads(r.opp_gk), bool)
        cov = goal_cover(np.array([[r.sx, r.sy]]), opp[~gk], opp[gk][0] if gk.any() else None)
        rows.append({k: float(v[0]) for k, v in cov.items()})
    return shots.drop(columns=[c for c in ("c_out", "c_gk", "g_gk", "g_all") if c in shots.columns]).join(
        pd.DataFrame(rows, index=shots.index))


# --------------------------------------------------------------------------- #
# SkillCorner
# --------------------------------------------------------------------------- #
def skillcorner_shots(events: pd.DataFrame, players_df: pd.DataFrame, ball_df: pd.DataFrame,
                      meta) -> pd.DataFrame:
    """Shots from SkillCorner dynamic events with features from tracking at
    the shot frame (frame_end of the shooting possession). Expects
    direction-normalized tracking (home attacks +x). Adds `goal` (the
    possession is followed by goal_for) and `extrap_share` (share of the
    opponents used in the features whose positions are extrapolated).
    Positions of shots likely to be penalties (start of possession on the spot)
    are flagged `likely_penalty`."""
    from .data import player_group
    pp = events[(events["event_type"] == "player_possession") & (events["end_type"] == "shot")]
    tracked = set(ball_df["frame"])
    half = meta.pitch_length / 2
    rows = []
    for _, e in pp.iterrows():
        fr = int(e["frame_end"])
        if fr not in tracked:
            continue
        p = players_df[players_df["frame"] == fr]
        shooter_home = e["team_id"] == meta.home_team_id
        sgn = 1.0 if shooter_home else -1.0          # rotate so the shooter attacks +x
        b = ball_df.loc[ball_df["frame"] == fr, ["bx", "by"]].to_numpy(dtype=float)[0]
        shooter = p[p["player_id"] == e["player_id"]][["x", "y"]].to_numpy(dtype=float)
        s_xy = shooter[0] if len(shooter) else b
        to_goal = lambda xy: np.column_stack([sgn * xy[:, 0] - half, sgn * xy[:, 1]])  # noqa: E731
        opp = p[p["is_home"] != shooter_home]
        is_gk = opp["player_id"].map(lambda i: player_group(meta, i) == "Goalkeeper").to_numpy()
        opp_xy = to_goal(opp[["x", "y"]].to_numpy(dtype=float))
        f = shot_features(to_goal(s_xy[None])[0], bool(e["is_header"]), opp_xy[~is_gk],
                          opp_xy[is_gk][0] if is_gk.any() else None)
        near = np.hypot(*(opp_xy - to_goal(s_xy[None])[0]).T) < 20
        rows.append(dict(
            match_id=meta.match_id, event_id=e["event_id"], frame=fr, period=e["period"],
            minute=e["minute_start"], team_id=e["team_id"], player_id=e["player_id"],
            player_name=e["player_name"], goal=e.get("game_interruption_after") == "goal_for",
            likely_penalty=bool(abs(f["dist"] - 11.0) < 0.8 and f["angle"] > 0.6
                                and e.get("start_type") in ("unknown", "keep_possession")
                                and e.get("duration", 99) < 2),
            extrap_share=float((~opp["is_detected"].to_numpy()[near]).mean()) if near.any() else 0.0,
            sx=float(to_goal(s_xy[None])[0][0]), sy=float(to_goal(s_xy[None])[0][1]),
            opp_xy=json.dumps(np.round(opp_xy, 3).tolist()), opp_gk=json.dumps(is_gk.astype(int).tolist()),
            **f))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
_EXTRA = {"angle^2": lambda d: d["angle"] ** 2, "dist*header": lambda d: d["dist"] * d["header"]}


def design(df, features=FEATURES, extra=EXTRA_V1) -> np.ndarray:
    """The features, then a little curvature where it matters (by default
    angle^2 and distance x header). `df` is a DataFrame or a dict of
    arrays; scalars are broadcast."""
    n = max(np.size(df[f]) for f in features)
    cols = {f: np.broadcast_to(np.asarray(df[f], float), (n,)) for f in set(features) | {"angle", "dist", "header"}
            if f in df}
    return np.column_stack([cols[f] for f in features] + [np.asarray(_EXTRA[e](cols), float) for e in extra])


def fit_xg(train: pd.DataFrame, features=FEATURES, l2: float = 1e-4, extra=EXTRA_V1) -> dict:
    return dict(features=list(features), extra=list(extra),
                coef=M.fit_logistic(design(train, features, extra), train["goal"], l2=l2))


def predict_xg(model: dict, df: pd.DataFrame) -> np.ndarray:
    return M.predict_logistic(model["coef"], design(df, model["features"], tuple(model.get("extra", EXTRA_V1))))


# Fitted on the 524 non-penalty SkillCorner open-data shots (60 goals), full
# features, ridge 0.01 chosen by leave-one-match-out log loss (scripts/04_xg.py,
# reports/w3_xg.md): held-out log loss 0.328 (constant rate 0.359), AUC 0.72,
# 59.8 xG for 60 goals; the same as with blockers counted in the shooting
# triangle (0.327). A keeper behind the ball counts as absent (KEEPER_AHEAD).
# Coefficients are [intercept, *FEATURES, angle^2, dist*header] on the raw
# features.
OPEN_DATA_XG = dict(features=list(FEATURES), extra=list(EXTRA_V1), coef=np.array([
    -0.19265132624270276, -0.055821050777778526, -0.652271702650212, 0.8976575678558575,
    -0.5067379116338852, -0.3864133317127367, 0.06225100112320794, 0.07176567235379096,
    0.10633839293587007, -0.17782295744422563, -0.04775007508825325, 0.03574388018235776,
]))


def xg_for_shots(shots: pd.DataFrame, model: dict = OPEN_DATA_XG) -> np.ndarray:
    """xG for a table of shots with FEATURES columns, e.g. the output of
    `skillcorner_shots`. Penalties are not modelled: use PENALTY_XG."""
    return predict_xg(model, shots)


# A penalty kick: the usual conversion rate. The open data hold one penalty
# kick, too few to estimate it, so this is a convention, not a fit.
PENALTY_XG = 0.76


# A typical shot's context: nobody in the way, and the medians of the
# SkillCorner open-data shots for the rest (keeper 0.44 m off the shot line
# and 3.2 m from the goal centre, nearest opponent 2.2 m away, one opponent
# within 3 m).
TYPICAL_SHOT_CONTEXT = dict(c_out=0.0, gk_off_line=0.43943801674550526, gk_dist_goal=3.243262235344732,
                            press_dist=2.188132193991036, n_close=1.0)


def xg_from_here(cells_att: np.ndarray, length: float, width: float, model: dict = OPEN_DATA_XG,
                 context: dict = TYPICAL_SHOT_CONTEXT) -> np.ndarray:
    """xG of a typical shot (not a header, median context) from each point:
    the shooting-danger map used beside expected threat. `cells_att` is
    (k, 2) in metres in the attacking frame, goal attacked at x = length / 2;
    `width` is unused but kept for the danger-map signature."""
    gx, gy = cells_att[:, 0] - length / 2, cells_att[:, 1]
    dist = np.hypot(gx, gy)
    angle = np.abs(np.arctan2(POST_Y - gy, -gx) - np.arctan2(-POST_Y - gy, -gx))
    df = pd.DataFrame({"dist": dist, "log_dist": np.log(np.maximum(dist, 0.5)), "angle": angle,
                       "header": 0.0, **context})
    return predict_xg(model, df)


def _goal_frame(xy_att: np.ndarray, length: float) -> np.ndarray:
    xy = np.asarray(xy_att, float).reshape(-1, 2)
    return np.column_stack([xy[:, 0] - length / 2, xy[:, 1]])


# Where keepers stand, given where the ball is: the median depth of the
# defending keeper along the line from the goal centre to the ball, by the
# ball's distance from goal (metres; one moment per second of every team
# possession of the 20 open-data matches, scripts/04_xg.py). About 3 m while
# the ball is within 35 m, then further up the pitch as it moves away.
TYPICAL_KEEPER_DEPTH = dict(
    ball_dist=[3.0, 8.0, 12.5, 17.5, 22.5, 27.5, 32.5, 37.5, 45.0, 55.0, 65.0, 75.0, 85.0, 105.0],
    depth=[2.05, 3.78, 3.45, 3.54, 3.35, 3.24, 3.06, 4.02, 6.33, 9.76, 13.41, 16.73, 19.38, 21.85])


def typical_keeper(ball_goal) -> np.ndarray:
    """(2,): where a keeper typically stands with the ball at `ball_goal`
    (goal frame): on the line from the goal centre to the ball, at the
    TYPICAL_KEEPER_DEPTH for its distance."""
    b = np.asarray(ball_goal, float).reshape(2)
    db = float(np.hypot(*b))
    depth = float(np.interp(db, TYPICAL_KEEPER_DEPTH["ball_dist"], TYPICAL_KEEPER_DEPTH["depth"]))
    return depth * b / max(db, 1e-6)


GUARD_FEATURES = ("c_out", "gk_off_line", "gk_dist_goal")


def _unguarded(act: dict, typ: dict):
    """Where the keeper is not guarding (`keeper_away`, a), the outfield
    cover counts by geometry: the fitted feature c_out is kept only in
    proportion (1 - a), and xG is scaled by 1 - a (1 - g), where g is the
    chance a shot finds the largest gap everyone leaves over the chance it
    finds the one the keeper alone leaves. Linear in a, so a goal mouth
    fully covered changes nothing while the keeper is where he should be."""
    a = keeper_away(act["c_gk"], typ["c_gk"])
    g = np.clip(p_gap(act["g_all"]) / np.maximum(p_gap(act["g_gk"]), 1e-9), 0.0, 1.0)
    return a, 1.0 - a * (1.0 - g)


def xg_guarded(cells_att: np.ndarray, length: float, opp_att, gk_att: Optional[np.ndarray], ball_att,
               model: dict = OPEN_DATA_XG, context: dict = TYPICAL_SHOT_CONTEXT) -> np.ndarray:
    """xG of a shot from each point with the goal guarded as it is now,
    compared with how it is usually guarded with the ball where it is:
    `xg_from_here` shifted by the difference the actual keeper (`gk_att`, or
    None) and outfield opponents `opp_att` (n, 2) make against a keeper in
    his typical place for this ball position (`typical_keeper`) with nobody
    in the way. A keeper standing where keepers stand (high up the pitch
    when the ball is far away, near his line when it is close) changes
    nothing; a keeper out of his goal with the ball near it, or behind the
    ball, raises it towards the empty-net value; blockers lower it, by
    geometry where the keeper is not guarding (`_unguarded`). Same frame as
    `xg_from_here` (attacking, goal at x = length / 2)."""
    spots = _goal_frame(cells_att, length)
    dist = np.hypot(spots[:, 0], spots[:, 1])
    angle = np.abs(np.arctan2(POST_Y - spots[:, 1], -spots[:, 0]) - np.arctan2(-POST_Y - spots[:, 1], -spots[:, 0]))
    gk = None if gk_att is None else _goal_frame(gk_att, length)[0]
    act = guard_features(spots, _goal_frame(opp_att, length), gk)
    typ = guard_features(spots, np.zeros((0, 2)), typical_keeper(_goal_frame(ball_att, length)[0]))
    a, factor = _unguarded(act, typ)
    act = dict(act, c_out=act["c_out"] * (1 - a))
    shifted = {f: context[f] + act[f] - typ[f] for f in GUARD_FEATURES}
    return factor * predict_xg(model, dict(dist=dist, log_dist=np.log(np.maximum(dist, 0.5)), angle=angle,
                                           header=0.0, press_dist=context["press_dist"],
                                           n_close=context["n_close"], **shifted))


def xg_shot_now(ball_att, length: float, opp_att, gk_att: Optional[np.ndarray],
                model: dict = OPEN_DATA_XG) -> float:
    """xG of a shot from the ball's position right now (not a header), with
    every feature as it is: the keeper, the blockers and the pressure."""
    gk = None if gk_att is None else _goal_frame(gk_att, length)[0]
    spot = _goal_frame(ball_att, length)[0]
    f = shot_features(spot, False, _goal_frame(opp_att, length), gk)
    typ = goal_cover(spot[None], np.zeros((0, 2)), typical_keeper(spot))
    a, factor = _unguarded({k: np.atleast_1d(f[k]) for k in ("c_gk", "g_gk", "g_all")}, typ)
    f["c_out"] = f["c_out"] * (1 - float(a[0]))
    return float(factor[0] * predict_xg(model, f)[0])
