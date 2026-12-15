"""
dsv.value
=========
The two weights Threat Conceded puts on the attacking team's pitch control:

- V(x), danger: Markov expected threat (xT, Singh 2018) fitted on SkillCorner
  player possessions, with each zone's shot value taken from the xG model.
- A(x | ball), accessibility: where the ball goes next given where it is now
  (Spearman 2017's transition model), fitted on SkillCorner possession changes.

and the same with the run of the attacker nearest the ball (`CarrierRun`):
where the ball goes next leans the way the ball carrier has been running.
Threat Conceded's cover keeps the neutral A; the run describes the attack's
side of a moment (`dsv.defense.situation_features`).

plus offside positions, for checking only (see `offside_players`).

Frames: zone grids are in the attacking team's frame normalized to [0, 1]
(x = 1 is the goal being attacked). Pitch surfaces use dsv.pitchcontrol.Grid
cells in metres, centre origin, attacking +x; flip them for a team attacking -x.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr

from .data import MatchMeta, player_group
from .pitchcontrol import make_grid


# --------------------------------------------------------------------------- #
# Expected threat
# --------------------------------------------------------------------------- #
def xt_actions(events: pd.DataFrame, meta: MatchMeta, max_gap_frames: int = 100) -> pd.DataFrame:
    """Moves and shots from one match's player possessions, in the acting
    team's frame normalized to [0, 1] (x = 1 at the goal attacked).

    Each possession gives up to two actions:
    - a carry from where it starts to where it ends, if they are >= 3 m apart
      (successful: the same player still has the ball);
    - a release where it ends: a shot, or a move that succeeds if the same
      team's next possession starts within `max_gap_frames` (it ends there)
      and fails otherwise. Fouls suffered and unknown endings are skipped.
    """
    pp = events[events["event_type"] == "player_possession"].sort_values("frame_start").reset_index(drop=True)
    nxt = pp[["team_id", "period", "frame_start", "x_start", "y_start"]].shift(-1)
    L, W = meta.pitch_length, meta.pitch_width
    nx = lambda x: np.clip(np.asarray(x, float) / L + 0.5, 0, 1 - 1e-9)  # noqa: E731
    ny = lambda y: np.clip(np.asarray(y, float) / W + 0.5, 0, 1 - 1e-9)  # noqa: E731
    rows = []
    carry = np.hypot(pp["x_end"] - pp["x_start"], pp["y_end"] - pp["y_start"]) >= 3.0
    c = pp[carry]
    rows.append(pd.DataFrame(dict(kind="move", success=True,
                                  x0=nx(c["x_start"]), y0=ny(c["y_start"]),
                                  x1=nx(c["x_end"]), y1=ny(c["y_end"]))))
    shot = pp["end_type"] == "shot"
    rows.append(pd.DataFrame(dict(kind="shot", success=False, x0=nx(pp.loc[shot, "x_end"]),
                                  y0=ny(pp.loc[shot, "y_end"]), x1=np.nan, y1=np.nan)))
    mv = pp["end_type"].isin(["pass", "possession_loss", "clearance"])
    keep = (mv & (nxt["team_id"] == pp["team_id"]) & (nxt["period"] == pp["period"])
            & ((nxt["frame_start"] - pp["frame_end"]) <= max_gap_frames))
    rows.append(pd.DataFrame(dict(
        kind="move", success=keep[mv].to_numpy(),
        x0=nx(pp.loc[mv, "x_end"]), y0=ny(pp.loc[mv, "y_end"]),
        x1=np.where(keep[mv], nx(nxt.loc[mv, "x_start"].fillna(0)), np.nan),
        y1=np.where(keep[mv], ny(nxt.loc[mv, "y_start"].fillna(0)), np.nan))))
    out = pd.concat(rows, ignore_index=True)
    out = out[np.isfinite(out["x0"]) & np.isfinite(out["y0"])].reset_index(drop=True)
    # a "successful" move whose end location is missing cannot be placed
    out.loc[out["success"] & ~(np.isfinite(out["x1"]) & np.isfinite(out["y1"])), "success"] = False
    out["match_id"] = meta.match_id
    return out


def zone_shot_value(nx: int, ny: int, xg_at: Callable[[np.ndarray, np.ndarray], np.ndarray],
                    length: float = 105.0, width: float = 68.0) -> np.ndarray:
    """(ny, nx) goal probability of a shot from each zone centre. `xg_at`
    maps arrays of (distance to goal centre, visible goal angle) to xG."""
    xc = (np.arange(nx) + 0.5) / nx * length - length          # metres from the goal line (< 0)
    yc = ((np.arange(ny) + 0.5) / ny - 0.5) * width
    gx, gy = np.meshgrid(xc, yc)
    dist = np.hypot(gx, gy)
    angle = np.abs(np.arctan2(3.66 - gy, -gx) - np.arctan2(-3.66 - gy, -gx))
    return xg_at(dist, angle)


def fit_xt(actions: pd.DataFrame, shot_value: np.ndarray, n_iter: int = 200,
           tol: float = 1e-8) -> np.ndarray:
    """Markov expected threat on the zone grid of `shot_value` (ny, nx).

    xT(z) = P(shot | z) * shot_value(z) + P(move | z) * sum_z' T(z -> z') xT(z'),
    where T counts only successful moves (a failed move is worth 0).
    """
    ny, nx = shot_value.shape
    zi = lambda x, y: (np.minimum((y * ny).astype(int), ny - 1) * nx  # noqa: E731
                       + np.minimum((x * nx).astype(int), nx - 1))
    z0 = zi(actions["x0"].to_numpy(), actions["y0"].to_numpy())
    n = np.bincount(z0, minlength=nx * ny).astype(float)
    is_shot = (actions["kind"] == "shot").to_numpy()
    s = np.bincount(z0[is_shot], minlength=nx * ny) / np.maximum(n, 1)
    m = np.bincount(z0[~is_shot], minlength=nx * ny) / np.maximum(n, 1)
    ok = (~is_shot) & actions["success"].to_numpy(dtype=bool)
    z1 = zi(actions.loc[ok, "x1"].to_numpy(), actions.loc[ok, "y1"].to_numpy())
    T = np.zeros((nx * ny, nx * ny))
    np.add.at(T, (z0[ok], z1), 1.0)
    T /= np.maximum(np.bincount(z0[~is_shot], minlength=nx * ny), 1)[:, None]
    g = shot_value.ravel()
    xt = np.zeros(nx * ny)
    for _ in range(n_iter):
        new = s * g + m * (T @ xt)
        if np.abs(new - xt).max() < tol:
            xt = new
            break
        xt = new
    return xt.reshape(ny, nx)


def zone_lookup(xt: np.ndarray, x01, y01) -> np.ndarray:
    """xT of the zones containing normalized points (x01, y01)."""
    ny, nx = xt.shape
    ix = np.minimum((np.asarray(x01) * nx).astype(int), nx - 1)
    iy = np.minimum((np.asarray(y01) * ny).astype(int), ny - 1)
    return xt[iy, ix]


def zone_value_at(zones: np.ndarray, x01, y01) -> np.ndarray:
    """Bilinear interpolation between zone centres at normalized points
    (x01, y01) in the attacking frame; constant beyond the outer centres."""
    ny, nx = zones.shape
    fx = np.clip(np.asarray(x01, float) * nx - 0.5, 0, nx - 1)
    fy = np.clip(np.asarray(y01, float) * ny - 0.5, 0, ny - 1)
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    x1, y1 = np.minimum(x0 + 1, nx - 1), np.minimum(y0 + 1, ny - 1)
    tx, ty = fx - x0, fy - y0
    return (zones[y0, x0] * (1 - tx) * (1 - ty) + zones[y0, x1] * tx * (1 - ty)
            + zones[y1, x0] * (1 - tx) * ty + zones[y1, x1] * tx * ty)


def zone_surface(zones: np.ndarray, grid, length: float, width: float) -> np.ndarray:
    """A zone grid (attacking frame, x = 1 at the goal attacked) on pitch
    grid cells (metres, attacking +x), bilinearly interpolated."""
    c = grid.cells
    return zone_value_at(zones, c[:, 0] / length + 0.5, c[:, 1] / width + 0.5).reshape(grid.shape)


# --------------------------------------------------------------------------- #
# Accessibility: where the ball goes next
# --------------------------------------------------------------------------- #
def ball_transitions(events: pd.DataFrame, ball_df: pd.DataFrame, meta: MatchMeta,
                     max_gap_frames: int = 100, players: Optional[pd.DataFrame] = None,
                     lag_s: float = 0.4) -> pd.DataFrame:
    """Each possession's release point and where the next possession (either
    team) starts, from tracked ball positions, in the releasing team's
    attacking frame (metres, centre origin, attacking +x). Shots and
    possessions with no tracked follow-up within `max_gap_frames` are dropped.
    With `players` (direction-normalized tracking), also vx, vy: the run of
    the releasing team's player nearest the ball at the release, from his
    positions over the `lag_s` before it (`carrier_runs`)."""
    pp = events[events["event_type"] == "player_possession"].sort_values("frame_start")
    nxt = pp[["frame_start", "period"]].shift(-1)
    ok = ((pp["end_type"] != "shot") & (nxt["period"] == pp["period"])
          & (nxt["frame_start"] - pp["frame_end"]).between(1, max_gap_frames))
    pp, nf = pp[ok], nxt.loc[ok, "frame_start"].astype(int)
    b = ball_df.drop_duplicates("frame").set_index("frame")[["bx", "by"]]
    p0 = b.reindex(pp["frame_end"]).to_numpy()
    p1 = b.reindex(nf).to_numpy()
    home = pp["team_id"].to_numpy() == meta.home_team_id
    s = np.where(home, 1.0, -1.0)[:, None]
    out = pd.DataFrame(dict(match_id=meta.match_id, bx=s[:, 0] * p0[:, 0], by=s[:, 0] * p0[:, 1],
                            tx=s[:, 0] * p1[:, 0], ty=s[:, 0] * p1[:, 1],
                            half_l=meta.pitch_length / 2, half_w=meta.pitch_width / 2))
    if players is not None:
        v, _ = carrier_runs(players, ball_df, pp["frame_end"].to_numpy(), home, meta.fps, lag_s)
        out["vx"], out["vy"] = s[:, 0] * v[:, 0], s[:, 0] * v[:, 1]
    return out.dropna().reset_index(drop=True)


def carrier_runs(players: pd.DataFrame, ball_df: pd.DataFrame, frames, attacking_home, fps: float,
                 lag_s: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    """The run of the ball carrier at each of `frames`: the attacking team's
    player nearest the ball (`attacking_home` per frame), and his velocity
    (m/s) from his position now and `lag_s` earlier, past positions only (the
    tracking's own velocities are smoothed over +-0.3 s, so they see ahead).
    Direction-normalized frame, like the tracking. Returns velocities (n, 2),
    0 where the ball, the carrier or his earlier position is missing, and the
    carrier's player_id (n,), -1 where there is none."""
    f = np.asarray(frames, dtype=np.int64)
    q = pd.DataFrame({"frame": f, "ah": np.asarray(attacking_home, bool), "row": np.arange(len(f))})
    b = ball_df.drop_duplicates("frame").set_index("frame")[["bx", "by"]].astype(float)
    q = q.join(b, on="frame").dropna(subset=["bx", "by"])
    pl = players[["frame", "player_id", "is_home", "x", "y"]].dropna(subset=["x", "y"])
    m = q.merge(pl[pl["frame"].isin(q["frame"])], on="frame")
    m = m[m["is_home"].astype(bool).to_numpy() == m["ah"].to_numpy()]
    vel, pid = np.zeros((len(f), 2)), np.full(len(f), -1, dtype=np.int64)
    if not len(m):
        return vel, pid
    m = m.assign(d=np.hypot(m["x"] - m["bx"], m["y"] - m["by"]))
    m = m.loc[m.groupby("row")["d"].idxmin()]
    lag = max(int(round(lag_s * fps)), 1)
    prev = pl[["frame", "player_id", "x", "y"]].rename(columns={"x": "x0", "y": "y0"})
    m = m.merge(prev.assign(frame=prev["frame"] + lag), on=["frame", "player_id"], how="left")
    v = (m[["x", "y"]].to_numpy(float) - m[["x0", "y0"]].to_numpy(float)) / (lag / fps)
    rows = m["row"].to_numpy()
    vel[rows] = np.nan_to_num(v)
    pid[rows] = m["player_id"].to_numpy()
    return vel, pid


@dataclass
class TransitionModel:
    """Mixture of axis-aligned Gaussians for the next ball location, centred
    on the ball plus a forward shift, truncated to the pitch.

    weights (k,), mu_x (k,) forward shift in m, sx (k,), sy (k,) spreads in m.
    """
    weights: np.ndarray
    mu_x: np.ndarray
    sx: np.ndarray
    sy: np.ndarray

    def _parts(self, bx, by, tx, ty, half_l, half_w):
        b = [np.asarray(a, float)[..., None] for a in (bx, by, tx, ty, half_l, half_w)]
        bx, by, tx, ty, hl, hw = b
        cx = bx + self.mu_x
        dens = (np.exp(-0.5 * ((tx - cx) / self.sx) ** 2 - 0.5 * ((ty - by) / self.sy) ** 2)
                / (2 * np.pi * self.sx * self.sy))
        mass = ((ndtr((hl - cx) / self.sx) - ndtr((-hl - cx) / self.sx))
                * (ndtr((hw - by) / self.sy) - ndtr((-hw - by) / self.sy)))
        return dens, mass

    def logpdf(self, bx, by, tx, ty, half_l, half_w) -> np.ndarray:
        dens, mass = self._parts(bx, by, tx, ty, half_l, half_w)
        return np.log(np.maximum((dens * self.weights).sum(-1), 1e-300)) - np.log((mass * self.weights).sum(-1))

    def surface(self, ball_xy, grid, length: float, width: float) -> np.ndarray:
        """(ny, nx) probability that the ball goes next to each grid cell
        (sums to 1), for a ball at ball_xy in the attacking frame."""
        c = grid.cells
        lp = self.logpdf(ball_xy[0], ball_xy[1], c[:, 0], c[:, 1], length / 2, width / 2)
        p = np.exp(lp - lp.max())
        return (p / p.sum()).reshape(grid.shape)


def fit_transition(tr: pd.DataFrame, k: int = 1, forward: bool = False, isotropic: bool = False,
                   init_sigma: float = 15.0) -> TransitionModel:
    """Maximum-likelihood fit of a k-component transition model.
    `forward` lets each component's centre shift along x; `isotropic` ties
    sx = sy."""
    cols = [tr[c].to_numpy(dtype=float) for c in ("bx", "by", "tx", "ty", "half_l", "half_w")]

    def build(z):
        w = np.exp(np.append(z[:k - 1], 0.0)); w /= w.sum()
        i = k - 1
        mu = z[i:i + k] if forward else np.zeros(k)
        i += k if forward else 0
        sx = np.exp(z[i:i + k])
        sy = sx if isotropic else np.exp(z[i + k:i + 2 * k])
        return TransitionModel(w, mu, sx, sy)

    spreads = np.log(init_sigma * (2.0 ** np.arange(k)) / 2 ** ((k - 1) / 2))
    z0 = np.concatenate([np.zeros(k - 1), np.full(k, 2.0) if forward else [],
                         spreads, [] if isotropic else spreads])
    nll = lambda z: -build(z).logpdf(*cols).mean()  # noqa: E731
    res = minimize(nll, z0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-4, fatol=1e-7))
    return build(res.x)


@dataclass(frozen=True)
class CarrierRun:
    """Where the ball goes next given the run of the player nearest it:

        A_run(x) proportional to A(x | ball)^mix * exp(run * along(x))
        along(x) = v . (x - ball) / max(|x - ball|, 1 m) / scale_mps

    A is the next-ball model (`TransitionModel`), v the carrier's velocity
    over the last lag_s from past positions only (`carrier_runs`); along is
    his speed towards x in units of scale_mps, damped within 1 m of the ball.
    `mix` and `run` are fitted on where the ball actually went
    (`fit_carrier_run`)."""
    mix: float
    run: float
    scale_mps: float = 8.0
    lag_s: float = 0.4

    def along(self, cells: np.ndarray, ball, vel) -> np.ndarray:
        d = np.asarray(cells, float) - np.asarray(ball, float)
        return (d @ np.asarray(vel, float)) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1.0) / self.scale_mps

    def reach(self, a: np.ndarray, cells: np.ndarray, ball, vel) -> np.ndarray:
        """A_run over `cells` from the next-ball probabilities `a` there (same
        frame for cells, ball and vel: either the tracking's or the attacking
        one). Sums to 1."""
        u = self.mix * np.log(np.maximum(np.asarray(a, float), 1e-300)) + self.run * self.along(cells, ball, vel)
        e = np.exp(u - u.max())
        return e / e.sum()


def _run_design(tr: pd.DataFrame, transition: TransitionModel, cell: float):
    """Per transition, over the cells of its pitch: log A and along at unit
    speed scale, float32 (n, cells) per pitch size, with the cell the ball went
    to. Cells off a smaller pitch do not exist, so each pitch size is a block."""
    blocks = []
    for (hl, hw), g in tr.groupby(["half_l", "half_w"]):
        grid = make_grid(2 * hl, 2 * hw, cell)
        c, nx, ny = grid.cells, len(grid.xs), len(grid.ys)
        la, al = np.empty((len(g), len(c)), np.float32), np.empty((len(g), len(c)), np.float32)
        for s in range(0, len(g), 1000):
            h = g.iloc[s:s + 1000]
            bx, by = h["bx"].to_numpy(float)[:, None], h["by"].to_numpy(float)[:, None]
            la[s:s + 1000] = transition.logpdf(bx, by, c[None, :, 0], c[None, :, 1], hl, hw)
            dx, dy = c[None, :, 0] - bx, c[None, :, 1] - by
            al[s:s + 1000] = ((dx * h["vx"].to_numpy(float)[:, None] + dy * h["vy"].to_numpy(float)[:, None])
                              / np.maximum(np.hypot(dx, dy), 1.0))
        ix = np.clip(np.floor((g["tx"].to_numpy(float) + hl) / (2 * hl / nx)), 0, nx - 1).astype(int)
        iy = np.clip(np.floor((g["ty"].to_numpy(float) + hw) / (2 * hw / ny)), 0, ny - 1).astype(int)
        blocks.append((g.index.to_numpy(), la, al, iy * nx + ix))
    return blocks


def _run_loglik(blocks, mix: float, run_per_mps: float, n: int, grad: bool = False):
    """Log-likelihood of each transition's cell under A_run (and the gradient
    of the total in mix and run_per_mps)."""
    ll, g = np.zeros(n), np.zeros(2)
    for idx, la, al, tgt in blocks:
        for s in range(0, len(idx), 2000):
            a, b, t = la[s:s + 2000], al[s:s + 2000], tgt[s:s + 2000]
            u = mix * a + run_per_mps * b
            mx = u.max(1, keepdims=True)
            e = np.exp(u - mx)
            z = e.sum(1)
            r = np.arange(len(t))
            ll[idx[s:s + 2000]] = u[r, t] - mx[:, 0] - np.log(z)
            if grad:
                p = e / z[:, None]
                g += [float((a[r, t] - (p * a).sum(1)).sum()), float((b[r, t] - (p * b).sum(1)).sum())]
    return (ll, g) if grad else ll


def fit_carrier_run(tr: pd.DataFrame, transition: TransitionModel, cell: float = 2.0,
                    scale_mps: float = 8.0, lag_s: float = 0.4) -> CarrierRun:
    """Maximum likelihood of `CarrierRun` on transitions with the carrier's
    run (`ball_transitions` with players): a choice among the `cell` m cells
    of the pitch, the next-ball model fixed."""
    tr = tr.reset_index(drop=True)
    blocks = _run_design(tr, transition, cell)

    def nll(z):
        ll, g = _run_loglik(blocks, z[0], z[1], len(tr), grad=True)
        return -ll.mean(), -g / len(tr)
    res = minimize(nll, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B")
    return CarrierRun(float(res.x[0]), float(res.x[1] * scale_mps), scale_mps, lag_s)


def carrier_run_loglik(tr: pd.DataFrame, transition: TransitionModel, run: Optional[CarrierRun],
                       cell: float = 2.0) -> np.ndarray:
    """Per transition, the log-likelihood of the cell the ball went to under
    A_run, or under the next-ball model alone with run=None."""
    tr = tr.reset_index(drop=True)
    blocks = _run_design(tr, transition, cell)
    if run is None:
        return _run_loglik(blocks, 1.0, 0.0, len(tr))
    return _run_loglik(blocks, run.mix, run.run / run.scale_mps, len(tr))


# --------------------------------------------------------------------------- #
# Fitted on the 20 SkillCorner open-data matches (scripts/05_value.py,
# reports/w3_value.md); shot values from the SkillCorner-only xG model
# --------------------------------------------------------------------------- #
# xT on 12 x 8 zones, rows from y = -width/2 to +width/2, columns from the own
# goal to the goal attacked. Read it with `zone_value_at` / `zone_surface`.
OPEN_DATA_XT = np.array([
    [0.00188, 0.00226, 0.00331, 0.00418, 0.00607, 0.00760, 0.00984, 0.01274, 0.01776, 0.02249, 0.02698, 0.03274],
    [0.00262, 0.00288, 0.00428, 0.00528, 0.00719, 0.00911, 0.01141, 0.01540, 0.02037, 0.03085, 0.03790, 0.05475],
    [0.00249, 0.00325, 0.00460, 0.00596, 0.00747, 0.00929, 0.01289, 0.01755, 0.02276, 0.02981, 0.06190, 0.06481],
    [0.00259, 0.00369, 0.00510, 0.00634, 0.00794, 0.01005, 0.01239, 0.01716, 0.02489, 0.03894, 0.09759, 0.30539],
    [0.00281, 0.00387, 0.00524, 0.00672, 0.00825, 0.01044, 0.01232, 0.01781, 0.02202, 0.03724, 0.08517, 0.29818],
    [0.00253, 0.00371, 0.00512, 0.00629, 0.00824, 0.00998, 0.01309, 0.01766, 0.02045, 0.03233, 0.05137, 0.06856],
    [0.00236, 0.00333, 0.00396, 0.00552, 0.00740, 0.00960, 0.01295, 0.01635, 0.02048, 0.02811, 0.04214, 0.04293],
    [0.00186, 0.00275, 0.00382, 0.00434, 0.00630, 0.00823, 0.01100, 0.01363, 0.01860, 0.02327, 0.02527, 0.02945],
])
# Next-ball-location model: 76% short (centred 1.1 m ahead of the ball, spread
# 8.9 m along / 12.0 m across), 24% long (17.6 m ahead, spread 21.1 / 20.1 m).
OPEN_DATA_TRANSITION = TransitionModel(
    weights=np.array([0.7593, 0.2407]), mu_x=np.array([1.1363, 17.6017]),
    sx=np.array([8.9247, 21.1406]), sy=np.array([11.9821, 20.0650]),
)
# The carrier's run on top of it (`fit_carrier_run`, 2 m cells, the same
# transitions with the run over the 0.4 s before the release): running at
# 8 m/s makes a spot straight ahead 29 times as likely as one to the side;
# held out by match, +0.260 log-likelihood per transition [+0.240, +0.280].
OPEN_DATA_CARRIER_RUN = CarrierRun(mix=0.9790, run=3.3833)


# --------------------------------------------------------------------------- #
# Offside
# --------------------------------------------------------------------------- #
def offside_players(state, meta: MatchMeta, attacking_home: bool) -> np.ndarray:
    """(n,) True for attackers in an offside position: in the opponents'
    half, ahead of the ball and ahead of the second-last defender (keeper
    included). Uses the frame's positions as they are, extrapolated or not.

    Not used in Threat Conceded: on SkillCorner broadcast tracking it rarely
    agrees with the referee (reports/w3_value.md), so excluding these players
    would mostly drop the wrong ones."""
    s = 1.0 if attacking_home else -1.0
    x = s * state.pos[:, 0]
    att = state.is_home == attacking_home
    dx = np.sort(x[~att])[::-1]
    second_last = dx[1] if len(dx) > 1 else meta.pitch_length / 2
    return att & (x > 0) & (x > s * state.ball[0]) & (x > second_last)
