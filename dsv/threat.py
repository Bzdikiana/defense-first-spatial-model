"""
dsv.threat
==========
Threat Conceded (TC): the danger a defending team allows at each moment, and
its aggregation by possession, phase, team and match.

At frame t, with the ball at b_t and the attack's pitch control PC_att:

    TC(t)    = sum_x A(x | b_t) * PC_att(x, t) * xT(x)    danger conceded
    RD(t)    = sum_x A(x | b_t) * xT(x)                   reachable danger
    cover(t) = 1 - TC(t) / RD(t)                          share the defense holds

A is the next-ball-location model (sums to 1 over the grid), xT the expected
threat surface. RD depends only on where the ball is: it is TC if the attack
won every spot. cover separates the defense's shape from the ball's location.
Units of TC and RD are xT, i.e. goals.

With the xG danger maps (`Comparisons(values={"xg_here": xg.xg_from_here},
guard=True)`) each frame also gets the danger left open with the goal
guarded as it is: tc_xg_guard, the same sum with xG at each spot shifted by
how the actual keeper and blockers compare with a keeper in his usual place
for this ball position (`dsv.xg.xg_guarded`), and xg_now, the xG of a shot
from the ball right now.
`dsv.defense` turns them into the defense's cover.

The attack's control respects offside: an attacker beyond the offside line
counts as a receiver only with the chance that he is in fact onside, given
how precisely broadcast tracking places him (`onside`, `control_onside`).
The goal's guarding uses the keeper where the tracking puts him, pulled
towards where keepers usually stand the longer the camera has not seen him
(`keeper_trust`).

Each frame of `match_threat` also records the ball's state, which
`dsv.defense` uses to describe the situation: its speed and height, how far
the nearest attacker and the nearest defender are from it, and whether the
moment is a penalty kick (`team_possessions`), where a shot is certain and
xg_now is the usual penalty conversion (`dsv.xg.PENALTY_XG`). And the
carrier's run: the attacker nearest the ball, his velocity over the last
0.4 s from past positions only, and the reachable danger with the next ball
leaning the way he runs (rd_run under xT, rd_run_xg_here under xG from here;
`dsv.value.CarrierRun`). Cover keeps the neutral next-ball model: the run
belongs to the attack's side of the moment.

Frames are direction-normalized tracking (home attacks +x); A and xT are
evaluated in the attacking team's frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
import pandas as pd

from . import pitchcontrol as PC
from . import value as V
from . import xg as XG
from .data import MatchMeta, player_group


@dataclass(frozen=True)
class ThreatModel:
    """Settings for match-long Threat Conceded. The defaults are the fitted
    open-data components on a 2 m grid with a 0.08 s integration step,
    which stays within 1% of the 1 m / 0.04 s computation
    (reports/w4_threat.md) at about a tenth of the cost."""
    params: PC.PCParams = replace(PC.SKILLCORNER_OPEN_DATA, dt=0.08)
    xt: np.ndarray = field(default_factory=lambda: V.OPEN_DATA_XT)
    transition: V.TransitionModel = field(default_factory=lambda: V.OPEN_DATA_TRANSITION)
    cell: float = 2.0
    run: V.CarrierRun = field(default_factory=lambda: V.OPEN_DATA_CARRIER_RUN)


# --------------------------------------------------------------------------- #
# One frame
# --------------------------------------------------------------------------- #
def danger_weights(ball_att: np.ndarray, cells_att: np.ndarray, length: float, width: float,
                   model: ThreatModel = ThreatModel()) -> np.ndarray:
    """A(x | ball) * xT(x) for each cell, both in the attacking frame. A is
    normalized to sum to 1 over the cells."""
    a = _transition_probs(model.transition, ball_att, cells_att, length, width)
    return a * V.zone_value_at(model.xt, cells_att[:, 0] / length + 0.5, cells_att[:, 1] / width + 0.5)


@dataclass
class Comparisons:
    """Alternative ingredients evaluated on the same pitch control, for
    baselines and sensitivity checks (each adds one weighted sum per frame).

    values: name -> function(cells_att (k, 2), length, width) -> (k,) danger
        surface used in place of xT (e.g. another xT grid).
    transitions: name -> TransitionModel used in place of the fitted one.
    guard: with an "xg_here" map, also the danger left open with the goal
        guarded as it is (tc_xg_guard) and the xG of a shot now (xg_now).
    """
    values: dict = field(default_factory=dict)
    transitions: dict = field(default_factory=dict)
    guard: bool = False
    _cache: dict = field(default_factory=dict, repr=False)

    def value(self, name, cells_att, length, width):
        key = (name, cells_att.shape[0], float(cells_att[0, 0]), length, width)
        if key not in self._cache:
            self._cache[key] = np.asarray(self.values[name](cells_att, length, width), dtype=float)
        return self._cache[key]


def _transition_probs(trans: V.TransitionModel, ball_att, cells_att, length, width):
    a = np.exp(trans.logpdf(ball_att[0], ball_att[1], cells_att[:, 0], cells_att[:, 1], length / 2, width / 2))
    return a / a.sum()


def defenders_att(state: PC.FrameState, attacking_home: bool):
    """The defending team in the attacking frame: outfield positions (n, 2)
    and the keeper's position (1, 2), or None if he is not in the frame."""
    s = 1.0 if attacking_home else -1.0
    d = state.is_home != attacking_home
    gk = d & state.is_gk
    return s * state.pos[d & ~state.is_gk], (s * state.pos[gk][:1] if gk.any() else None)


# Broadcast tracking estimates a player the camera does not see. An unseen
# keeper's position counts half as much for every second he has been out of
# view; the rest is where keepers usually stand (`dsv.xg.typical_keeper`).
# Without a record of when he was last seen, an unseen keeper counts as one
# half-life out of view.
UNSEEN_HALF_LIFE_S = 1.0


def keeper_trust(state: PC.FrameState, attacking_home: bool) -> float:
    """How much the defending keeper's tracked position counts: 1 when the
    camera sees him, halving for every UNSEEN_HALF_LIFE_S out of view."""
    k = np.flatnonzero((state.is_home != attacking_home) & state.is_gk)
    if not len(k) or state.detected is None or bool(state.detected[k[0]]):
        return 1.0
    since = UNSEEN_HALF_LIFE_S if state.since_seen is None else float(state.since_seen[k[0]])
    return float(0.5 ** (since / UNSEEN_HALF_LIFE_S))


def guarding(state: PC.FrameState, attacking_home: bool, length: float):
    """The defense guarding the goal, attacking frame: outfield positions and
    the keeper's (or None), an unseen keeper pulled towards where keepers
    usually stand (`keeper_trust`)."""
    s = 1.0 if attacking_home else -1.0
    opp, gk = defenders_att(state, attacking_home)
    t = keeper_trust(state, attacking_home)
    if gk is not None and t < 1.0:
        half = np.array([length / 2, 0.0])
        typ = XG.typical_keeper(s * state.ball - half) + half
        gk = (typ + t * (gk[0] - typ))[None]
    return opp, gk


def guarded_xg(state: PC.FrameState, attacking_home: bool, cells_att: np.ndarray, length: float,
               model: dict = XG.OPEN_DATA_XG) -> np.ndarray:
    """xG of a shot from each cell (attacking frame) with the goal guarded as
    the defense guards it at this frame, against how it is usually guarded
    with the ball where it is (`dsv.xg.xg_guarded`)."""
    s = 1.0 if attacking_home else -1.0
    opp, gk = guarding(state, attacking_home, length)
    return XG.xg_guarded(cells_att, length, opp, gk, s * state.ball, model)


def shot_now(state: PC.FrameState, attacking_home: bool, length: float, model: dict = XG.OPEN_DATA_XG) -> float:
    """xG of a shot from the ball at this frame, everything as it is."""
    s = 1.0 if attacking_home else -1.0
    opp, gk = guarding(state, attacking_home, length)
    return XG.xg_shot_now(s * state.ball, length, opp, gk, model)


# Offside: a pass can go only to an attacker who is not beyond the offside
# line (the second-last defender, the ball or the halfway line, whichever is
# nearest the goal). Broadcast tracking places players to about a metre, so
# an attacker counts as onside with probability Phi((line + margin - x) / sd):
# level with the line is 84% onside, a metre beyond it 50%, three metres 2%.
OFFSIDE_MARGIN_M, OFFSIDE_SD_M = 1.0, 1.0


def onside(state: PC.FrameState, attacking_home: bool) -> np.ndarray:
    """(n,) the chance each player could legally receive a pass now: 1 for
    defenders and for the attacker on the ball, otherwise from his place
    against the offside line (OFFSIDE_MARGIN_M, OFFSIDE_SD_M)."""
    from scipy.special import ndtr
    s = 1.0 if attacking_home else -1.0
    x = s * state.pos[:, 0]
    att = state.is_home == attacking_home
    dx = np.sort(x[~att])[::-1]
    line = max(dx[1] if len(dx) > 1 else -np.inf, s * state.ball[0], 0.0)
    p = ndtr((line + OFFSIDE_MARGIN_M - x) / OFFSIDE_SD_M)
    d = np.hypot(state.pos[:, 0] - state.ball[0], state.pos[:, 1] - state.ball[1])
    on_ball = att & (d <= d[att].min() + 1e-9) & (d < 2.0) if att.any() else att
    return np.where(att & ~on_ball, p, 1.0)


def carrier(state: PC.FrameState, attacking_home: bool) -> int:
    """Index of the attacker nearest the ball, -1 if there is none."""
    att = np.flatnonzero(state.is_home == attacking_home)
    if not len(att):
        return -1
    return int(att[np.argmin(np.hypot(state.pos[att, 0] - state.ball[0], state.pos[att, 1] - state.ball[1]))])


def to_ball(state: PC.FrameState, attacking_home: bool) -> tuple[float, float]:
    """Distance (m) from the ball to the nearest attacker and to the nearest
    defender (keepers included)."""
    d = np.hypot(state.pos[:, 0] - state.ball[0], state.pos[:, 1] - state.ball[1])
    att = state.is_home == attacking_home
    return (float(d[att].min()) if att.any() else np.nan, float(d[~att].min()) if (~att).any() else np.nan)


def ball_speed(ball: pd.DataFrame, fps: float) -> pd.Series:
    """Ball speed (m/s) at each frame from the positions one frame before and
    after; one-sided next to a gap, NaN where neither neighbour is tracked."""
    b = ball.drop_duplicates("frame").set_index("frame")[["bx", "by"]].astype(float)
    here = b.to_numpy()
    nxt, prv = b.reindex(b.index + 1).to_numpy(), b.reindex(b.index - 1).to_numpy()
    two = np.hypot(*(nxt - prv).T) * fps / 2
    fwd, bwd = np.hypot(*(nxt - here).T) * fps, np.hypot(*(here - prv).T) * fps
    return pd.Series(np.where(np.isfinite(two), two, np.where(np.isfinite(fwd), fwd, bwd)), index=b.index)


def player_control(state: PC.FrameState, cells: np.ndarray, prm: PC.PCParams,
                   active: Optional[np.ndarray] = None) -> np.ndarray:
    """Each player's pitch control at each cell, (n_cells, n_players), with
    the fast skip-ahead integration used for match-long computation. Players
    outside `active` (n,) take no part."""
    n = len(state.player_id)
    tau = PC._arrival_times(state.pos, state.vel, state.vmax, cells[:, None, :], prm.t_react)
    t_ball = np.linalg.norm(cells - state.ball, axis=-1) / prm.ball_speed
    rates = PC._rates(state.is_gk, prm) * (1.0 if active is None else np.asarray(active, np.float32))
    lam = np.ascontiguousarray(np.broadcast_to(rates.astype(np.float32), (len(cells), n)))
    alpha = np.ascontiguousarray(np.broadcast_to(
        np.broadcast_to(PC._alpha(state.detected, prm), (n,)), (len(cells), n)))
    return PC._integrate_rows(tau, t_ball, lam, alpha, prm)


ONSIDE_COUNTS = 0.95     # an attacker at least this likely to be onside counts in full


def offside_weights(p_on: np.ndarray) -> np.ndarray:
    """How much of each player's removal counts: 0 from ONSIDE_COUNTS up, to
    1 for a certainly offside player, linear in between."""
    return np.clip((ONSIDE_COUNTS - np.asarray(p_on, float)) / ONSIDE_COUNTS, 0.0, 1.0)


def control_onside(state: PC.FrameState, attacking_home: bool, cells: np.ndarray, prm: PC.PCParams) -> np.ndarray:
    """`player_control` with offside. Attackers who may be offside
    (`onside`) are taken out one at a time, the most clearly offside first:
    each step mixes the control so far with the control without him (and
    those before him), by his weight (`offside_weights`), so what an offside
    attacker would have reached goes to whoever reaches it next. Exact for
    one attacker in an offside position; an extra pitch-control pass per
    such attacker."""
    pc = player_control(state, cells, prm)
    w = np.where(state.is_home == attacking_home, offside_weights(onside(state, attacking_home)), 0.0)
    active = np.ones(len(w), bool)
    for j in np.argsort(-w):
        if w[j] <= 0:
            break
        active[j] = False
        pc = (1 - w[j]) * pc + w[j] * player_control(state, cells, prm, active=active)
    return pc


def frame_threat(state: PC.FrameState, attacking_home: bool, grid: PC.Grid, meta: MatchMeta,
                 model: ThreatModel = ThreatModel(), comparisons: Optional[Comparisons] = None,
                 offside: bool = True, carrier_vel: Optional[np.ndarray] = None) -> dict:
    """TC, reachable danger, cover, and the share of the defense's weighted
    control held by players whose positions are extrapolated. The attack's
    control respects offside (`control_onside`) unless `offside` is False.

    rd_run: reachable danger (xT) with the next ball leaning the way the
    attacker nearest the ball runs (`dsv.value.CarrierRun`), his velocity
    `carrier_vel` (m/s, tracking frame; `match_threat` passes the one from
    past positions only) or, if None, his tracked velocity.

    With `comparisons`, also (all from the same pitch control):
    space_m2: area the attack controls, unweighted;
    tc_no_access: control x xT without the next-ball weight, as a share of
        the pitch's total xT (a Fernandez-style space value);
    tc_voronoi: TC with "nearest player wins" in place of pitch control;
    tc_<name>: TC with each alternative danger surface or transition model;
    rd_<name>: reachable danger with each alternative danger surface;
    def_goal_side: defenders between the ball and their own goal line;
    tc_xg_guard, xg_now: with comparisons.guard (see the module docstring);
    rd_run_xg_here: rd_run under the "xg_here" map.
    """
    prm = model.params
    s = 1.0 if attacking_home else -1.0
    cells = grid.cells
    L, W = meta.pitch_length, meta.pitch_width
    cells_att = s * cells
    a = _transition_probs(model.transition, s * state.ball, cells_att, L, W)
    xt = V.zone_value_at(model.xt, cells_att[:, 0] / L + 0.5, cells_att[:, 1] / W + 0.5)
    w = a * xt
    if carrier_vel is None:
        k = carrier(state, attacking_home)
        carrier_vel = state.vel[k] if k >= 0 else np.zeros(2)
    a_run = model.run.reach(a, cells, state.ball, carrier_vel)
    pc = control_onside(state, attacking_home, cells, prm) if offside else player_control(state, cells, prm)
    att = state.is_home == attacking_home
    pc_att = pc[:, att].sum(axis=1)
    pc_def = pc[:, ~att].sum(axis=1)
    pc_def_ext = pc[:, (~att) & (~state.detected)].sum(axis=1)
    tc, rd = float((w * pc_att).sum()), float(w.sum())
    wd = float((w * pc_def).sum())
    out = dict(tc=tc, rd=rd, cover=1.0 - tc / rd if rd > 0 else np.nan,
               def_extrap_share=float((w * pc_def_ext).sum()) / wd if wd > 0 else np.nan,
               rd_run=float((a_run * xt).sum()))
    if comparisons is not None:
        d = np.hypot(cells[:, None, 0] - state.pos[None, :, 0], cells[:, None, 1] - state.pos[None, :, 1])
        vor_att = att[np.argmin(d, axis=1)].astype(float)
        x_att = s * state.pos[:, 0]
        out.update(
            space_m2=float(pc_att.sum() * grid.cell_area),
            tc_no_access=float((xt * pc_att).sum() / xt.sum()),
            tc_voronoi=float((w * vor_att).sum()),
            def_goal_side=int(((~att) & (x_att > s * state.ball[0])).sum()),
        )
        for name in comparisons.values:
            v = comparisons.value(name, cells_att, L, W)
            out[f"tc_{name}"] = float((a * v * pc_att).sum())
            out[f"rd_{name}"] = float((a * v).sum())
            if name == "xg_here":
                out["rd_run_xg_here"] = float((a_run * v).sum())
        for name, trans in comparisons.transitions.items():
            out[f"tc_{name}"] = float((_transition_probs(trans, s * state.ball, cells_att, L, W) * xt * pc_att).sum())
        if comparisons.guard and "xg_here" in comparisons.values:
            out["tc_xg_guard"] = float((a * guarded_xg(state, attacking_home, cells_att, L) * pc_att).sum())
            out["xg_now"] = shot_now(state, attacking_home, L)
    return out


# --------------------------------------------------------------------------- #
# Possessions
# --------------------------------------------------------------------------- #
PENALTY_SPOT_M, PENALTY_SPOT_TOL_M = 11.0, 1.5
# how a live ball is won; a penalty kick starts otherwise (SkillCorner: "unknown")
LIVE_STARTS = ("pass_reception", "pass_interception", "recovery", "corner_reception", "corner_interception",
               "throw_in_reception", "throw_in_interception", "goal_kick_reception", "goal_kick_interception")


def penalty_kicks(pp: pd.DataFrame, length: float) -> pd.Series:
    """Player possessions that are penalty kicks: a shot within a second of
    the start, from within 1.5 m of the penalty spot, not started by winning a
    live ball. Event coordinates (the team attacks +x, centre origin)."""
    if not {"end_type", "duration", "start_type", "x_start", "y_start"} <= set(pp.columns):
        return pd.Series(False, index=pp.index)
    spot = length / 2 - PENALTY_SPOT_M
    return ((pp["end_type"] == "shot") & (pp["duration"] < 1.0) & ~pp["start_type"].isin(LIVE_STARTS)
            & (np.hypot(pp["x_start"] - spot, pp["y_start"]) < PENALTY_SPOT_TOL_M))


def team_possessions(events: pd.DataFrame, meta: MatchMeta,
                     shot_xg: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """SkillCorner team possessions: runs of player possessions by one team,
    delimited by the event layer's `first_player_possession_in_team_possession`.

    One row per possession: frames from the first possession's start to the
    last one's end, number of player possessions, phases of play seen,
    whether it produced a shot or a goal (a possession followed by
    `goal_for`), whether it opens with a penalty kick (`penalty_kicks`), and
    the xG of its shots if `shot_xg` (columns match_id, event_id, xg; e.g.
    data/derived/skillcorner_shots_xg.csv) is given.
    Event ids repeat across matches, so they are matched within this match."""
    pp = events[events["event_type"] == "player_possession"].sort_values("frame_start").copy()
    pp["possession_id"] = pp["first_player_possession_in_team_possession"].astype(bool).cumsum()
    pp["is_shot"] = pp["end_type"] == "shot"
    pp["is_goal"] = pp["game_interruption_after"] == "goal_for"
    pp["is_penalty"] = penalty_kicks(pp, meta.pitch_length)
    if shot_xg is not None:
        m = shot_xg[shot_xg["match_id"] == meta.match_id].set_index("event_id")["xg"]
        pp["xg"] = np.where(pp["is_shot"], pp["event_id"].map(m).fillna(0.0), 0.0)
    else:
        pp["xg"] = np.nan
    g = pp.groupby("possession_id")
    out = pd.DataFrame({
        "match_id": meta.match_id,
        "team_id": g["team_id"].first(),
        "period": g["period"].first(),
        "frame_start": g["frame_start"].min(),
        "frame_end": g["frame_end"].max(),
        "n_player_possessions": g.size(),
        "phases": g["team_in_possession_phase_type"].agg(lambda s: ">".join(pd.unique(s.dropna()))),
        "first_phase": g["team_in_possession_phase_type"].first(),
        "shot": g["is_shot"].any(),
        "goal": g["is_goal"].any(),
        "penalty": g["is_penalty"].first(),
        "n_shots": g["is_shot"].sum(),
        "xg": g["xg"].sum(min_count=1),
        "first_shot_frame": pp[pp["is_shot"]].groupby("possession_id")["frame_end"].min(),
    }).reset_index()
    out["attacking_home"] = out["team_id"] == meta.home_team_id
    out["duration_s"] = (out["frame_end"] - out["frame_start"]) / meta.fps
    return out


# --------------------------------------------------------------------------- #
# A whole match
# --------------------------------------------------------------------------- #
class _Frames:
    """Fast per-frame access to direction-normalized tracking."""

    def __init__(self, players: pd.DataFrame, ball: pd.DataFrame, meta: MatchMeta,
                 vmax: dict, params: PC.PCParams):
        p = players.sort_values(["frame", "is_home", "player_id"], ascending=[True, False, True])
        self.frame = p["frame"].to_numpy()
        self.pid = p["player_id"].to_numpy()
        self.home = p["is_home"].to_numpy(dtype=bool)
        self.det = p["is_detected"].to_numpy(dtype=bool)
        seen = p["frame"].where(p["is_detected"].astype(bool)).groupby(p["player_id"]).ffill()
        self.since_seen = ((p["frame"] - seen) / meta.fps).fillna(99.0).to_numpy(dtype=float)
        self.pos = p[["x", "y"]].to_numpy(dtype=float)
        self.vel = np.nan_to_num(p[["vx", "vy"]].to_numpy(dtype=float))
        gk = {i for i in np.unique(self.pid) if player_group(meta, int(i)) == "Goalkeeper"}
        self.gk = np.isin(self.pid, list(gk))
        b = ball.set_index("frame")
        self.period = b["period"]
        self.ball = b[["bx", "by"]]
        self.ball_det = b["ball_detected"]
        self.ball_z = b["bz"] if "bz" in b else pd.Series(np.nan, index=b.index)
        self.ball_speed = ball_speed(ball, meta.fps)
        per = self.period.reindex(self.frame).to_numpy()
        self.vmax = np.array([vmax.get((int(i), int(q)), params.vmax_default)
                              for i, q in zip(self.pid, per)])
        self.uframes, self.start = np.unique(self.frame, return_index=True)
        self.end = np.append(self.start[1:], len(self.frame))

    def has(self, f: int) -> bool:
        i = np.searchsorted(self.uframes, f)
        return i < len(self.uframes) and self.uframes[i] == f

    def state(self, f: int) -> PC.FrameState:
        i = np.searchsorted(self.uframes, f)
        a, b = self.start[i], self.end[i]
        return PC.FrameState(
            frame=int(f), period=int(self.period.loc[f]), player_id=self.pid[a:b],
            is_home=self.home[a:b], is_gk=self.gk[a:b], detected=self.det[a:b],
            pos=self.pos[a:b], vel=self.vel[a:b], vmax=self.vmax[a:b],
            ball=self.ball.loc[f].to_numpy(dtype=float), possession=None, since_seen=self.since_seen[a:b])


def match_threat(players: pd.DataFrame, ball: pd.DataFrame, possessions: pd.DataFrame,
                 meta: MatchMeta, vmax: dict, model: ThreatModel = ThreatModel(),
                 step: int = 2, phases: Optional[pd.DataFrame] = None,
                 comparisons: Optional[Comparisons] = None) -> pd.DataFrame:
    """Frame-level Threat Conceded for every team possession, every `step`
    frames (step=2 is 5 per second at 10 fps). `players` needs the
    `add_velocity` columns. Frames without tracking or ball position are
    skipped. With `phases`, each frame gets the attacking team's phase of
    play. Every frame also gets the ball's state (ball_speed, ball_height,
    att_to_ball, def_to_ball), `penalty`: a penalty kick up to the kick,
    where xg_now is `dsv.xg.PENALTY_XG`, and the carrier's run: carrier_id,
    carrier_vx, carrier_vy (m/s, attacking frame, from past positions only:
    `dsv.value.carrier_runs`) and rd_run (rd_run_xg_here)."""
    fx = _Frames(players, ball, meta, vmax, model.params)
    grid = PC.make_grid(meta.pitch_length, meta.pitch_width, model.cell)
    if phases is not None:
        ph = phases.sort_values("frame_start")
        ph_start, ph_end = ph["frame_start"].to_numpy(), ph["frame_end"].to_numpy()
        ph_type = ph["team_in_possession_phase_type"].to_numpy()
    todo = []
    for _, pos in possessions.iterrows():
        f0 = int(np.ceil(pos["frame_start"] / step) * step)
        for f in range(f0, int(pos["frame_end"]) + 1, step):
            if fx.has(f) and np.isfinite(fx.ball.loc[f]).all():
                todo.append((f, bool(pos["attacking_home"])))
    runs, run_ids = V.carrier_runs(players, ball, [t[0] for t in todo], [t[1] for t in todo], meta.fps,
                                   model.run.lag_s)
    run_of = {t: (runs[i], run_ids[i]) for i, t in enumerate(todo)}
    rows = []
    for _, pos in possessions.iterrows():
        f0 = int(np.ceil(pos["frame_start"] / step) * step)
        pen = pos.get("penalty", False)
        kick = pos["first_shot_frame"] if pd.notna(pen) and bool(pen) else None
        for f in range(f0, int(pos["frame_end"]) + 1, step):
            if not fx.has(f) or not np.isfinite(fx.ball.loc[f]).all():
                continue
            st = fx.state(f)
            ah = bool(pos["attacking_home"])
            cv, cid = run_of[(f, ah)]
            r = frame_threat(st, ah, grid, meta, model, comparisons, carrier_vel=cv)
            sgn = 1.0 if ah else -1.0
            att_d, def_d = to_ball(st, ah)
            penalty = kick is not None and (pd.isna(kick) or f <= kick)
            row = dict(match_id=meta.match_id, possession_id=int(pos["possession_id"]), frame=f,
                       period=st.period, t_in_possession=(f - pos["frame_start"]) / meta.fps,
                       attacking_team_id=int(pos["team_id"]), attacking_home=ah,
                       ball_x=sgn * st.ball[0], ball_y=sgn * st.ball[1],
                       ball_detected=bool(fx.ball_det.loc[f]), n_detected=int(st.detected.sum()),
                       ball_speed=float(fx.ball_speed.get(f, np.nan)), ball_height=float(fx.ball_z.get(f, np.nan)),
                       att_to_ball=att_d, def_to_ball=def_d, penalty=penalty, carrier_id=int(cid),
                       carrier_vx=sgn * float(cv[0]), carrier_vy=sgn * float(cv[1]), **r)
            if penalty and "xg_now" in row:
                row["xg_now"] = XG.PENALTY_XG
            if phases is not None:
                i = np.searchsorted(ph_start, f, side="right") - 1
                row["phase"] = ph_type[i] if i >= 0 and f <= ph_end[i] else None
            rows.append(row)
    return pd.DataFrame(rows)


def add_ball_state(frames: pd.DataFrame, players: pd.DataFrame, ball: pd.DataFrame, possessions: pd.DataFrame,
                   fps: float) -> pd.DataFrame:
    """The ball-state columns and the penalty flag of `match_threat` for a
    frame table computed without them, from the tracking alone (no pitch
    control): one match, `players` and `ball` as for `match_threat`,
    `possessions` from `team_possessions` (with `penalty`)."""
    fr = np.unique(frames["frame"].to_numpy())
    b = ball.drop_duplicates("frame").set_index("frame")
    here = b.reindex(fr)
    pl = players.loc[players["frame"].isin(fr), ["frame", "is_home", "x", "y"]].merge(
        here[["bx", "by"]].rename_axis("frame").reset_index(), on="frame")
    pl["d"] = np.hypot(pl["x"] - pl["bx"], pl["y"] - pl["by"])
    near = pl.groupby(["frame", "is_home"])["d"].min().unstack()
    st = pd.DataFrame(dict(frame=fr, ball_speed=ball_speed(ball, fps).reindex(fr).to_numpy(),
                           ball_height=(here["bz"] if "bz" in here else pd.Series(np.nan, index=fr)).to_numpy(),
                           d_home=near.reindex(fr).get(True, pd.Series(np.nan, index=fr)).to_numpy(),
                           d_away=near.reindex(fr).get(False, pd.Series(np.nan, index=fr)).to_numpy()))
    out = frames.drop(columns=[c for c in ("ball_speed", "ball_height", "att_to_ball", "def_to_ball", "penalty")
                               if c in frames.columns]).merge(st, on="frame", how="left")
    ah = out["attacking_home"].astype(bool).to_numpy()
    out["att_to_ball"] = np.where(ah, out["d_home"], out["d_away"])
    out["def_to_ball"] = np.where(ah, out["d_away"], out["d_home"])
    kick = possessions.loc[possessions["penalty"].fillna(False).astype(bool), ["possession_id", "first_shot_frame"]]
    pk = out[["possession_id", "frame"]].merge(kick, on="possession_id", how="left")["first_shot_frame"]
    out["penalty"] = (out["possession_id"].isin(kick["possession_id"])
                      & (pk.isna() | (out["frame"] <= pk)).to_numpy())
    if "xg_now" in out.columns:
        out.loc[out["penalty"], "xg_now"] = XG.PENALTY_XG
    return out.drop(columns=["d_home", "d_away"])


RUN_COLUMNS = ("carrier_id", "carrier_vx", "carrier_vy", "rd_run", "rd_run_xg_here")


def add_carrier_run(frames: pd.DataFrame, players: pd.DataFrame, ball: pd.DataFrame, meta: MatchMeta,
                    model: ThreatModel = ThreatModel(), xg_map=XG.xg_from_here) -> pd.DataFrame:
    """The carrier's-run columns of `match_threat` (RUN_COLUMNS) for a frame
    table computed without them, from the tracking alone (no pitch control):
    one match, `players` and `ball` as for `match_threat`. The same numbers
    `match_threat` gives."""
    out = frames.drop(columns=[c for c in RUN_COLUMNS if c in frames.columns]).reset_index(drop=True)
    ah = out["attacking_home"].astype(bool).to_numpy()
    v, ids = V.carrier_runs(players, ball, out["frame"].to_numpy(), ah, meta.fps, model.run.lag_s)
    L, W = meta.pitch_length, meta.pitch_width
    cells = PC.make_grid(L, W, model.cell).cells
    maps = {}
    rd, rdx = np.full(len(out), np.nan), np.full(len(out), np.nan)
    b = ball.drop_duplicates("frame").set_index("frame")[["bx", "by"]].astype(float)
    braw = b.reindex(out["frame"]).to_numpy()
    for i in range(len(out)):
        if not np.isfinite(braw[i]).all():
            continue
        s = 1.0 if ah[i] else -1.0
        if s not in maps:
            ca = s * cells
            maps[s] = (ca, V.zone_value_at(model.xt, ca[:, 0] / L + 0.5, ca[:, 1] / W + 0.5), xg_map(ca, L, W))
        ca, xt, xgv = maps[s]
        a = _transition_probs(model.transition, s * braw[i], ca, L, W)
        a_run = model.run.reach(a, cells, braw[i], v[i])
        rd[i], rdx[i] = float((a_run * xt).sum()), float((a_run * xgv).sum())
    sgn = np.where(ah, 1.0, -1.0)
    return out.assign(carrier_id=ids, carrier_vx=sgn * v[:, 0], carrier_vy=sgn * v[:, 1], rd_run=rd,
                      rd_run_xg_here=rdx)


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def possession_summary(frames: pd.DataFrame, possessions: pd.DataFrame, fps: float = 10.0,
                       lookback_s: float = 2.0, extra_columns=()) -> pd.DataFrame:
    """One row per possession with its Threat Conceded curve summarized.

    peak_tc / peak_rd / min_cover: over the whole possession.
    peak_tc_early / peak_rd_early: over frames at least `lookback_s` before
    the possession's first shot (or its end, if no shot), so the moment of
    the shot itself cannot drive the summary.
    exposure: sum of TC x frame spacing (goal-seconds).
    mean_tc, mean_cover, mean_def_extrap_share: averages over frames.
    For each name in `extra_columns`: peak_<name>_early and mean_<name>.
    """
    df = frames.merge(possessions[["match_id", "possession_id", "frame_end", "first_shot_frame"]],
                      on=["match_id", "possession_id"])
    cut = df["first_shot_frame"].fillna(df["frame_end"]) - lookback_s * fps
    df["early"] = df["frame"] <= cut
    spacing = df.groupby(["match_id", "possession_id"])["frame"].diff().median() / fps
    g = df.groupby(["match_id", "possession_id"])
    e = df[df["early"]].groupby(["match_id", "possession_id"])
    out = pd.DataFrame({
        "n_frames": g.size(),
        "peak_tc": g["tc"].max(),
        "mean_tc": g["tc"].mean(),
        "exposure": g["tc"].sum() * (spacing if np.isfinite(spacing) else 0.2),
        "peak_rd": g["rd"].max(),
        "min_cover": g["cover"].min(),
        "mean_cover": g["cover"].mean(),
        "mean_def_extrap_share": g["def_extrap_share"].mean(),
        "peak_tc_early": e["tc"].max(),
        "peak_rd_early": e["rd"].max(),
        "t_peak": g.apply(lambda d: d.loc[d["tc"].idxmax(), "t_in_possession"], include_groups=False),
        **{f"peak_{c}_early": e[c].max() for c in extra_columns},
        **{f"mean_{c}": g[c].mean() for c in extra_columns},
    }).reset_index()
    return possessions.merge(out, on=["match_id", "possession_id"], how="left")


def team_match_summary(possessions: pd.DataFrame, meta_by_match: dict) -> pd.DataFrame:
    """Per match and defending team: possessions faced, Threat Conceded
    exposure, mean peak, shots, goals and xG conceded. `possessions` is the
    output of `possession_summary` for one or more matches."""
    p = possessions.dropna(subset=["peak_tc"]).copy()
    p["defending_team_id"] = [
        meta_by_match[m].away_team_id if h else meta_by_match[m].home_team_id
        for m, h in zip(p["match_id"], p["attacking_home"])]
    g = p.groupby(["match_id", "defending_team_id"])
    out = pd.DataFrame({
        "possessions_faced": g.size(),
        "tc_exposure": g["exposure"].sum(),
        "mean_peak_tc": g["peak_tc"].mean(),
        "shots_conceded": g["n_shots"].sum(),
        "goals_conceded": g["goal"].sum(),
        "xg_conceded": g["xg"].sum(),
    }).reset_index()
    out["team"] = [meta_by_match[m].team_name(t) for m, t in zip(out["match_id"], out["defending_team_id"])]
    return out
