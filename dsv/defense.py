"""
dsv.defense
===========
The two-part model: the ball's situation and the defense's cover, combined
in a calibrated model of "a shot soon".

Threat Conceded multiplies the two parts, TC = RD x (1 - cover), so in logs
log TC = log RD + log(1 - cover): the ball's situation and the defense's
share are forced to count equally. On the SkillCorner open data that product
added little beyond a flexible model of where the ball is, while cover with
its own coefficient added clearly, at the moment level and, measured at the
moment of greatest danger, at the possession level
(reports/w6_two_part.md). So the defensive number is cover, read against the
situation, and a logistic model says how much it matters:

    logit P(shot within 5 s) = b0 + controls + f(ball) + g(situation) + beta * logit(cover)

f(ball) is a flexible function of the ball's position and its reachable
danger (`ball_features`); g(situation) describes the rest of the ball's
situation (`situation_features`): live play or a break, the ball's speed
and height, how close the nearest attacker is to it, the carrier's run (the
reachable danger with the next ball leaning the way the attacker nearest
the ball has been running, `dsv.value.CarrierRun`), and how much the ball's
state matters where the ball is dangerous: a ball in flight or with no
attacker on it in front of goal is a smaller chance than the same spot at
a striker's feet. Nothing in f or g measures the defense, so the defense's
credit stays with cover. A penalty kick is not open play: the model gives
it a shot for certain and is fitted without it. `TypicalCover` predicts the
cover an average defense holds in the same situation, which turns the model
into a counterfactual: how many shots the actual defense prevented, or
conceded, compared with a typical one (`shots_prevented`).

Cover counts both of the defense's jobs: reaching the ball first, and,
where it cannot, guarding the goal. Its odds are the danger the defense
takes away by reaching the ball first against the danger it leaves, the
second judged with the keeper and the blockers where they are
(`guarded_cover`). An empty net makes the danger left large and cover
small; with the goal guarded as usual it is the share of the reachable
danger the defense holds. The guarding counts in live play only: in a
break (no phase of play: the ball out, a restart being set up, the ball
not tracked) nobody can shoot and the keeper may stand anywhere, so there
cover is the share alone (`add_cover_columns`). Counted in breaks too, the
guarding made cover a worse predictor of shots (reports/w6_two_part.md).

Frames need the columns of `dsv.threat.match_threat` with comparisons:
ball_x, ball_y (attacking frame, goal at +L/2), rd, cover, rd_xg_here,
tc_xg_here, t_in_possession, def_goal_side, the ball's state (ball_speed,
ball_height, att_to_ball; `dsv.threat.add_ball_state` adds them to older
frame tables), the carrier's run (rd_run, rd_run_xg_here;
`dsv.threat.add_carrier_run`), penalty, and phase for the live-play rule
(without it every frame counts as live).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from . import metrics as M
from . import value as V
from . import xg as XG

EPS = 1e-6
FRAME_CONTROLS = ("t_in_possession", "def_goal_side")
# The ball's situation beyond its position (`situation_features`), in three
# groups, and the frame columns it needs:
#   state   live play or a break, log(1 + ball speed), ball height, log(0.3 +
#           the nearest attacker's distance to the ball)
#   run     log reachable danger with the carrier's run, xT and xG maps
#   danger  the ball's state times the xG of a typical shot from the ball
#           (`ball_danger`): the nearest attacker's distance, the height, the
#           speed, and whether the ball is moving free (`is_moving`)
# Where the tracking has no value: the open-data medians (4.3 m/s, 0.2 m,
# 1.7 m). A set-piece term (SkillCorner's set_play phase) added nothing on
# held-out matches once the state was in.
SITUATION_GROUPS = {
    "state": ("live", "log1p_ball_speed", "ball_height", "log_att_to_ball"),
    "run": ("log_rd_run", "log_rd_run_xg_here"),
    "danger": ("att_x_danger", "height_x_danger", "speed_x_danger", "moving_x_danger"),
}
SITUATION = tuple(n for g in SITUATION_GROUPS.values() for n in g)
SITUATION_COLUMNS = ("ball_speed", "ball_height", "att_to_ball", "rd_run", "rd_run_xg_here")
SITUATION_FILL = dict(ball_speed=4.3, ball_height=0.2, att_to_ball=1.7)
# A ball moving free: in the air above 1 m, or faster than 5 m/s with no
# attacker within 2.5 m (a pass or a shot on its way, a loose ball).
MOVING_HEIGHT_M, MOVING_SPEED_MPS, MOVING_ATT_M = 1.0, 5.0, 2.5


def logit(p, clip: float = 1e-4) -> np.ndarray:
    p = np.clip(np.asarray(p, float), clip, 1 - clip)
    return np.log(p / (1 - p))


def guarded_cover(rd, tc, tc_guard):
    """The defense's cover of the reachable shooting danger,

        covered = rd - tc       danger taken away by reaching the ball first
        left    = tc_guard      danger left where the attack would get the ball,
                                with the goal guarded as it is
        cover   = covered / (covered + left)

    rd and tc use the typical shot value at each spot (`dsv.xg.xg_from_here`),
    tc_guard the guarded one (`dsv.xg.xg_guarded`). With the goal guarded as
    usual (tc_guard = tc) it is 1 - tc / rd."""
    covered = np.maximum(np.asarray(rd, float) - np.asarray(tc, float), 0.0)
    return covered / np.maximum(covered + np.asarray(tc_guard, float), 1e-12)


def is_live(frames: pd.DataFrame) -> np.ndarray:
    """Live play: the frame has a phase of play (SkillCorner's
    team_in_possession_phase_type). Frames without one are breaks: the ball
    is off the pitch in 37% of them and not tracked in 54% (0.7% and 5% in
    live play). Without a phase column every frame counts as live."""
    if "phase" not in frames.columns:
        return np.ones(len(frames), bool)
    return frames["phase"].notna().to_numpy() & (frames["phase"].astype(str) != "none").to_numpy()


def add_cover_columns(frames: pd.DataFrame) -> pd.DataFrame:
    """The defense's cover under the xG-from-here map:

    cover_xg_space  1 - tc_xg_here / rd_xg_here, the share of the reachable
                    danger the defense would reach first (the goal guarded as
                    usual)
    cover_xg_guard  `guarded_cover`, counting the keeper and the blockers
                    where they are
    cover_xg_here   the cover used everywhere: cover_xg_guard in live play,
                    cover_xg_space in a break (`is_live`)

    Frames without tc_xg_guard get cover_xg_space throughout. `cover` itself
    is the xT version, without guarding."""
    f = frames.copy()
    f["cover_xg_space"] = 1 - f["tc_xg_here"] / f["rd_xg_here"]
    if "tc_xg_guard" in f.columns:
        f["cover_xg_guard"] = guarded_cover(f["rd_xg_here"], f["tc_xg_here"], f["tc_xg_guard"])
        f["cover_xg_here"] = np.where(is_live(f), f["cover_xg_guard"], f["cover_xg_space"])
    else:
        f["cover_xg_guard"] = f["cover_xg_space"]
        f["cover_xg_here"] = f["cover_xg_space"]
    return f


def ball_features(df: pd.DataFrame, length: float = 105.0) -> np.ndarray:
    """Flexible description of where the ball is: distance to goal and its
    square, the angle the goal mouth subtends, |y|, x, and the log reachable
    danger under both danger maps (xT and xG from here)."""
    gx = length / 2
    dx = gx - df["ball_x"].to_numpy(float)
    ay = np.abs(df["ball_y"].to_numpy(float))
    dist = np.hypot(dx, ay)
    angle = np.arctan2(7.32 * dx, dx ** 2 + ay ** 2 - (7.32 / 2) ** 2)
    return np.column_stack([dist, dist ** 2, angle, ay, df["ball_x"].to_numpy(float),
                            np.log(np.maximum(df["rd"].to_numpy(float), EPS)),
                            np.log(np.maximum(df["rd_xg_here"].to_numpy(float), EPS))])


def _groups(situation) -> tuple:
    """Situation groups from True (all), False or None (none) or names."""
    if situation is True:
        return tuple(SITUATION_GROUPS)
    if not situation:
        return ()
    bad = [g for g in situation if g not in SITUATION_GROUPS]
    if bad:
        raise ValueError(f"unknown situation groups {bad}; choose from {list(SITUATION_GROUPS)}")
    return tuple(g for g in SITUATION_GROUPS if g in situation)


def ball_danger(df: pd.DataFrame, length: float = 105.0) -> np.ndarray:
    """xG of a typical shot from where the ball is, nobody in the way
    (`dsv.xg.xg_from_here`; attacking frame, goal at x = length / 2), and 0
    with the ball behind the goal line it attacks: nobody shoots from there
    (the ball is out of play; the xG model's geometry would read it as a
    tap-in)."""
    x = df["ball_x"].to_numpy(float)
    v = XG.xg_from_here(np.column_stack([x, df["ball_y"].to_numpy(float)]), length, 68.0)
    return np.where(x > length / 2, 0.0, v)


def _state(df: pd.DataFrame):
    col = lambda c, hi: df[c].astype(float).fillna(SITUATION_FILL[c]).clip(0, hi).to_numpy()  # noqa: E731
    return col("ball_speed", 40), col("ball_height", 8), col("att_to_ball", 40)


def is_moving(df: pd.DataFrame) -> np.ndarray:
    """The ball moving free: higher than MOVING_HEIGHT_M, or faster than
    MOVING_SPEED_MPS with no attacker within MOVING_ATT_M (missing tracking:
    the medians, so not moving)."""
    speed, height, att = _state(df)
    return (height > MOVING_HEIGHT_M) | ((speed > MOVING_SPEED_MPS) & (att > MOVING_ATT_M))


def situation_features(df: pd.DataFrame, situation=True, length: float = 105.0) -> np.ndarray:
    """The ball's situation beyond its position (`SITUATION_GROUPS`; all
    groups by default, or the named ones): live play (a phase of play) or a
    break, log(1 + ball speed in m/s), ball height (m, capped at 8), log(0.3
    + distance in m from the ball to the nearest attacker); the log reachable
    danger with the carrier's run under xT and xG from here; and the
    attacker's distance (as above), the height, the speed (as above) and
    `is_moving`, each times `ball_danger`. The attack's side of the moment
    only: nothing here measures the defense."""
    groups = _groups(situation)
    need = (["ball_speed", "ball_height", "att_to_ball"] if {"state", "danger"} & set(groups) else []) + (
        ["rd_run", "rd_run_xg_here"] if "run" in groups else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"frames need {missing}: dsv.threat.match_threat adds them; for an older frame table, "
                       "dsv.threat.add_ball_state and dsv.threat.add_carrier_run")
    cols = []
    if {"state", "danger"} & set(groups):
        speed, height, att = _state(df)
        lspeed, latt = np.log1p(speed), np.log(0.3 + att)
    if "state" in groups:
        cols += [is_live(df).astype(float), lspeed, height, latt]
    if "run" in groups:
        cols += [np.log(np.maximum(df["rd_run"].astype(float).fillna(df["rd"]).to_numpy(), EPS)),
                 np.log(np.maximum(df["rd_run_xg_here"].astype(float).fillna(df["rd_xg_here"]).to_numpy(), EPS))]
    if "danger" in groups:
        v = ball_danger(df, length)
        cols += [latt * v, height * v, lspeed * v, is_moving(df) * v]
    return np.column_stack(cols) if cols else np.zeros((len(df), 0))


def design(df: pd.DataFrame, controls: Sequence[str] = FRAME_CONTROLS, cover_col: Optional[str] = "cover",
           length: float = 105.0, situation=True) -> np.ndarray:
    """Controls, ball features, the situation (`situation_features`: all
    groups if `situation` is True, none if False, or the named groups) and
    (unless `cover_col` is None) logit cover."""
    parts = [df[c].to_numpy(float)[:, None] for c in controls] + [ball_features(df, length)]
    if _groups(situation):
        parts.append(situation_features(df, situation, length))
    if cover_col is not None:
        parts.append(logit(df[cover_col])[:, None])
    return np.column_stack(parts)


def is_penalty(df: pd.DataFrame) -> np.ndarray:
    """Frames of a penalty kick (`dsv.threat.match_threat`'s `penalty`)."""
    if "penalty" not in df.columns:
        return np.zeros(len(df), bool)
    return df["penalty"].fillna(False).astype(bool).to_numpy()


@dataclass
class TwoPartModel:
    """Logistic model of a shot soon from controls, the ball's situation and
    the defense's cover. `coef` is [intercept, controls..., ball...,
    situation... (the groups in `situation`, `design`), cover]."""
    coef: np.ndarray
    controls: tuple
    cover_col: str
    length: float = 105.0
    situation: object = True

    @property
    def cover_effect(self) -> float:
        """Change in log-odds of a shot per unit of logit(cover); negative
        when more cover means fewer shots."""
        return float(self.coef[-1])

    def predict(self, df: pd.DataFrame, cover: Optional[np.ndarray] = None) -> np.ndarray:
        """P(shot soon); 1 for a penalty kick. With `cover`, use those values
        instead of the frames' own (e.g. a typical defense's)."""
        d = df if cover is None else df.assign(**{self.cover_col: cover})
        p = M.predict_logistic(self.coef, design(d, self.controls, self.cover_col, self.length, self.situation))
        return np.where(is_penalty(df), 1.0, p)


def fit_two_part(df: pd.DataFrame, y, cover_col: str = "cover", controls: Sequence[str] = FRAME_CONTROLS,
                 length: float = 105.0, l2: float = 1e-4, situation=True) -> TwoPartModel:
    X = design(df, controls, cover_col, length, situation)
    return TwoPartModel(M.fit_logistic(X, np.asarray(y, float), l2=l2), tuple(controls), cover_col, length, situation)


@dataclass
class TypicalCover:
    """Cover an average defense holds in a given situation: least squares of
    logit(cover) on the ball features, defenders goal-side and the rest of
    the situation (`situation_features`, the groups in `situation`)."""
    coef: np.ndarray
    cover_col: str
    length: float = 105.0
    situation: object = True

    def _X(self, df):
        parts = [np.ones(len(df)), ball_features(df, self.length), df["def_goal_side"].to_numpy(float)]
        if _groups(self.situation):
            parts.append(situation_features(df, self.situation, self.length))
        return np.column_stack(parts)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        z = self._X(df) @ self.coef
        return 1 / (1 + np.exp(-z))


def fit_typical_cover(df: pd.DataFrame, cover_col: str = "cover", length: float = 105.0,
                      ridge: float = 1e-6, situation=True) -> TypicalCover:
    tc = TypicalCover(np.zeros(0), cover_col, length, situation)
    X = tc._X(df)
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-12
    Z = np.column_stack([np.ones(len(X)), (X[:, 1:] - mu) / sd])
    w = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ logit(df[cover_col]))
    b = w[1:] / sd
    tc.coef = np.concatenate([[w[0] - np.sum(b * mu)], b])
    return tc


def shots_prevented(model: TwoPartModel, typical: TypicalCover, df: pd.DataFrame,
                    horizon_s: float = 5.0, frame_dt: float = 0.2) -> np.ndarray:
    """Per frame, shots prevented by the actual cover compared with a
    typical defense in the same situation (negative: conceded). The model
    gives P(shot within `horizon_s`); dividing by the horizon turns it into a
    rate per second, and each frame stands for `frame_dt` seconds, so sums
    over frames approximate shots. The approximation holds while the
    probabilities are small, as they are for nearly all frames.

    Zero is not the average defense: in the model a lapse below typical
    cover costs more shots than the same surplus saves, so a defense that
    swings around typical sums to less than zero. On the open data the
    average team-match is `OPEN_DATA_MEAN_SHOTS_PREVENTED`; compare with
    that (reports/w8_robustness.md)."""
    p_typ = model.predict(df, cover=typical.predict(df))
    p_act = model.predict(df)
    return (p_typ - p_act) * frame_dt / horizon_s


def shot_frames(frames: pd.DataFrame, possessions: pd.DataFrame, fps: float, horizon_s: float = 5.0,
                box_x: float = 52.5 - 16.5, box_y: float = 20.16) -> pd.DataFrame:
    """Frame table for the two-part model: frames up to each possession's
    first shot, with y (the shot comes within `horizon_s`), cover_xg_here,
    in_box (the ball is in the penalty area) and box_next (it enters the
    area within `horizon_s`, same possession). Penalty kicks are left out:
    they are not open play. `frames` is `dsv.threat.match_threat` output
    with the xg_here comparison."""
    f = frames.drop(columns=[c for c in ("first_shot_frame",) if c in frames.columns]).merge(
        possessions[["match_id", "possession_id", "first_shot_frame"]], on=["match_id", "possession_id"])
    lead = (f["first_shot_frame"] - f["frame"]) / fps
    f = f[~(lead < 0) & ~is_penalty(f)].copy()
    f["y"] = lead.loc[f.index].between(0, horizon_s, inclusive="right").astype(int)
    f = f.dropna(subset=["tc", "rd", "cover", "tc_xg_here", "rd_xg_here", "ball_x", "ball_y"])
    f = add_cover_columns(f).sort_values(["match_id", "possession_id", "frame"]).reset_index(drop=True)
    f["in_box"] = (f["ball_x"] > box_x) & (f["ball_y"].abs() < box_y)
    box_next = np.zeros(len(f), int)
    fr, ib = f["frame"].to_numpy(), f["in_box"].to_numpy().astype(int)
    for idx in f.groupby(["match_id", "possession_id"]).indices.values():
        c = np.concatenate([[0], np.cumsum(ib[idx])])
        hi = np.searchsorted(fr[idx], fr[idx] + horizon_s * fps, side="right")
        box_next[idx] = (c[hi] - c[np.arange(len(idx)) + 1]) > 0
    f["box_next"] = box_next
    return f


# --------------------------------------------------------------------------- #
# Critical moments
# --------------------------------------------------------------------------- #
def critical_moments(frames: pd.DataFrame, model: "TwoPartModel", typical: "TypicalCover",
                     top: Optional[int] = 10, by: Sequence[str] = ("match_id", "attacking_team_id")) -> pd.DataFrame:
    """The moments where the defense left the most open, compared with a
    typical defense in the same situation. Per frame,

        excess = P(shot soon | ball, actual cover) - P(shot soon | ball, typical cover)

    and each possession contributes its frame of greatest excess. Returns
    the `top` such moments per group of `by` (default: per match and
    attacking team, i.e. per defense; None keeps every possession), sorted
    by excess, with the frame's columns plus typical_cover, p_shot,
    p_typical and excess."""
    f = frames.copy()
    f["typical_cover"] = typical.predict(f)
    f["p_shot"] = model.predict(f)
    f["p_typical"] = model.predict(f, cover=f["typical_cover"].to_numpy())
    f["excess"] = f["p_shot"] - f["p_typical"]
    worst = f.loc[f.groupby(["match_id", "possession_id"])["excess"].idxmax()]
    worst = worst.sort_values("excess", ascending=False)
    if top is not None:
        worst = worst.groupby(list(by), sort=False).head(top)
    return worst.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Possession level
# --------------------------------------------------------------------------- #
def possession_moments(frames: pd.DataFrame, possessions: pd.DataFrame, fps: float,
                       lookback_s: float = 2.0, danger_col: str = "rd_xg_here",
                       length: float = 105.0) -> pd.DataFrame:
    """One row per possession with the moment of greatest danger: among
    frames at least `lookback_s` before the first shot (or the end), the one
    with the highest `danger_col`. Returns the possession columns plus
    y (shot or goal), log_duration, start_x, mean_def_goal_side_early,
    neg_min_dist, peak_rd_early, peak_rd_xg_here_early, dist_at_peak,
    abs_y_at_peak, cover_at_peak, cover_xg_here_at_peak,
    mean_cover_xg_here_early, peak_tc_early, peak_tc_xg_here_early."""
    f = frames.drop(columns=[c for c in ("frame_end", "first_shot_frame") if c in frames.columns]).merge(
        possessions[["match_id", "possession_id", "frame_end", "first_shot_frame"]], on=["match_id", "possession_id"])
    f = f[f["frame"] <= f["first_shot_frame"].fillna(f["frame_end"]) - lookback_s * fps].copy()
    f["dist"] = np.hypot(length / 2 - f["ball_x"], f["ball_y"])
    f = f.sort_values(["match_id", "possession_id", "frame"])
    g = f.groupby(["match_id", "possession_id"])
    at = f.loc[g[danger_col].idxmax().values,
               ["match_id", "possession_id", "dist", "ball_y", "cover", "cover_xg_here"]].rename(columns={
        "dist": "dist_at_peak", "ball_y": "y_at_peak", "cover": "cover_at_peak",
        "cover_xg_here": "cover_xg_here_at_peak"})
    at["abs_y_at_peak"] = at.pop("y_at_peak").abs()
    agg = pd.DataFrame({
        "neg_min_dist": -g["dist"].min(), "start_x": g["ball_x"].first(),
        "mean_def_goal_side_early": g["def_goal_side"].mean(),
        "peak_rd_early": g["rd"].max(), "peak_rd_xg_here_early": g["rd_xg_here"].max(),
        "peak_tc_early": g["tc"].max(), "peak_tc_xg_here_early": g["tc_xg_here"].max(),
        "mean_cover_xg_here_early": g["cover_xg_here"].mean(),
    }).reset_index()
    new = [c for c in list(agg.columns) + list(at.columns) if c not in ("match_id", "possession_id")]
    base = possessions.drop(columns=[c for c in new if c in possessions.columns])
    p = base.merge(agg, on=["match_id", "possession_id"]).merge(at, on=["match_id", "possession_id"])
    p["y"] = (p["shot"].astype(bool) | p["goal"].astype(bool)).astype(int)
    p["log_duration"] = np.log(p["duration_s"].clip(lower=0.5))
    return p.reset_index(drop=True)


POSSESSION_CONTROLS = ("log_duration", "mean_def_goal_side_early", "start_x")


def possession_design(p: pd.DataFrame, cover_col: Optional[str] = "cover_at_peak",
                      controls: Sequence[str] = POSSESSION_CONTROLS) -> np.ndarray:
    """Controls, the possession's ball features (closest distance and its
    square, log peak reachable danger under both maps, distance and |y| at
    the moment of peak danger) and logit cover at that moment."""
    nd = p["neg_min_dist"].to_numpy(float)
    parts = [p[c].to_numpy(float)[:, None] for c in controls] + [np.column_stack([
        nd, nd ** 2, np.log(np.maximum(p["peak_rd_early"].to_numpy(float), EPS)),
        np.log(np.maximum(p["peak_rd_xg_here_early"].to_numpy(float), EPS)),
        p["dist_at_peak"].to_numpy(float), p["abs_y_at_peak"].to_numpy(float)])]
    if cover_col is not None:
        parts.append(logit(p[cover_col])[:, None])
    return np.column_stack(parts)


# --------------------------------------------------------------------------- #
# Reachable danger from the ball position alone
# --------------------------------------------------------------------------- #
def reachable_danger(ball_x, ball_y, cells_att: np.ndarray, values: np.ndarray, length: float, width: float,
                     transition: V.TransitionModel = V.OPEN_DATA_TRANSITION, chunk: int = 2000,
                     run: Optional[V.CarrierRun] = None, vel=None) -> np.ndarray:
    """sum_x A(x | ball) * value(x) for many ball positions (attacking frame),
    the same quantity `frame_threat` reports as rd / rd_<name>; useful for
    frames computed before a danger map was added. With `run`, the reach
    leans the way the carrier runs (rd_run): `vel` (n, 2) in the attacking
    frame, or a carrier standing still."""
    bx, by = np.asarray(ball_x, float), np.asarray(ball_y, float)
    v = np.zeros((len(bx), 2)) if vel is None else np.asarray(vel, float).reshape(len(bx), 2)
    out = np.empty(len(bx))
    for s in range(0, len(bx), chunk):
        lp = transition.logpdf(bx[s:s + chunk, None], by[s:s + chunk, None], cells_att[None, :, 0],
                               cells_att[None, :, 1], length / 2, width / 2)
        if run is not None:
            dx, dy = cells_att[None, :, 0] - bx[s:s + chunk, None], cells_att[None, :, 1] - by[s:s + chunk, None]
            along = (dx * v[s:s + chunk, :1] + dy * v[s:s + chunk, 1:]) / np.maximum(np.hypot(dx, dy), 1.0)
            lp = run.mix * lp + run.run * along / run.scale_mps
        a = np.exp(lp - lp.max(axis=1, keepdims=True))
        out[s:s + chunk] = (a * values).sum(1) / a.sum(1)
    return out


__all__ = ["add_cover_columns", "guarded_cover", "is_live", "is_penalty", "shot_frames", "ball_features",
           "situation_features", "SITUATION", "SITUATION_GROUPS", "ball_danger", "is_moving", "design",
           "TwoPartModel", "fit_two_part", "TypicalCover",
           "fit_typical_cover", "shots_prevented", "critical_moments", "possession_moments", "possession_design",
           "reachable_danger", "logit", "OPEN_DATA_TWO_PART", "OPEN_DATA_TYPICAL_COVER",
           "OPEN_DATA_MEAN_SHOTS_PREVENTED"]


# --------------------------------------------------------------------------- #
# Fitted on the 20 SkillCorner open-data matches
# --------------------------------------------------------------------------- #
# Shot within 5 s from 308,003 frames (5 per second, penalty kicks left out),
# xG-from-here cover (scripts/08_two_part.py, reports/w6_two_part.md).
# Coefficients: intercept, time in possession, defenders goal-side, distance,
# distance^2, goal-mouth angle, |y|, x, log reachable danger (xT), log
# reachable danger (xG from here); the situation: live play, log(1 + ball
# speed), ball height, log(0.3 + nearest attacker's distance to the ball), log
# reachable danger with the carrier's run (xT, xG from here), and the xG of a
# typical shot from the ball times: log(0.3 + nearest attacker's distance),
# ball height, log(1 + ball speed), the ball moving free; logit cover.
OPEN_DATA_TWO_PART = TwoPartModel(coef=np.array([
    -0.953449948510058, 0.0007857169063506136, -0.047170981649631585, -0.018216992695371532,
    -0.0004659801369766341, 3.1157495790155316, -0.026516129794779002, 0.01983429993966904,
    -0.6876155147426011, 0.1386396231797194, 1.6637983864756658, 0.469931102870168,
    -0.10892312272528029, -0.13484133777371785, 0.08675718101490222, 1.1245634500511636,
    -3.046976895115722, 0.5002504190839159, -3.9427103458054416, -0.26943274971110287,
    -0.7812946986489353,
]), controls=FRAME_CONTROLS, cover_col="cover_xg_here")
# Typical cover in a situation: intercept, distance, distance^2, angle, |y|, x,
# log reachable danger (xT), log reachable danger (xG from here), defenders
# goal-side, then the situation as above; logit scale.
OPEN_DATA_TYPICAL_COVER = TypicalCover(coef=np.array([
    5.472224838673903, 0.03705955795011294, -0.00019279710861556623, -0.13525088204770466,
    0.008311543800720902, -0.0507248361244103, 1.1753484041825655, 0.5854578062710336,
    -0.09977381665694934, 0.00067533769084037, -0.030146641305967888, -0.0028727060691939154,
    0.022774660315724473, -1.1703114536840262, 0.5093597399979178, 1.0982826894389761,
    0.1571134637092216, -0.8057552156993564, -0.2069908304878454,
]), cover_col="cover_xg_here")
# Mean of `shots_prevented` summed over a team's match, across the 40
# team-matches, each scored by models fitted without that match
# (scripts/08_two_part.py, scripts/17_robustness.py). The reference point for
# a match total.
OPEN_DATA_MEAN_SHOTS_PREVENTED = -0.24
