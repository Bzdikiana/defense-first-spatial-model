import numpy as np
import pandas as pd
import pytest

from dsv import defense as DF, pitchcontrol as PC, threat as T, value as V, xg

N_DESIGN = 2 + 7 + len(DF.SITUATION)        # controls, ball features, situation


def frames(n=4000, seed=0, effect=-1.0):
    """Synthetic frames where shots depend on ball distance and on cover
    (the ball's state and the carrier's run are noise)."""
    rng = np.random.default_rng(seed)
    bx, by = rng.uniform(-50, 50, n), rng.uniform(-30, 30, n)
    dist = np.hypot(52.5 - bx, by)
    rd = np.exp(-dist / 15) * 0.05 + 1e-4
    cover = 1 / (1 + np.exp(-rng.normal(1.0, 0.8, n)))
    z = -1.5 - dist / 8 + effect * DF.logit(cover)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return pd.DataFrame({
        "match_id": rng.integers(0, 8, n), "possession_id": np.arange(n), "frame": np.arange(n),
        "ball_x": bx, "ball_y": by, "rd": rd, "rd_xg_here": rd / 3, "cover": cover,
        "tc": rd * (1 - cover), "tc_xg_here": rd / 3 * (1 - cover),
        "t_in_possession": rng.uniform(0, 20, n), "def_goal_side": rng.integers(3, 11, n),
        "ball_speed": rng.gamma(2.0, 2.5, n), "ball_height": rng.exponential(0.5, n),
        "att_to_ball": rng.exponential(2.0, n), "rd_run": rd * np.exp(rng.normal(0, 0.3, n)),
        "rd_run_xg_here": rd / 3 * np.exp(rng.normal(0, 0.3, n)), "y": y})


def test_cover_coefficient_recovered_and_counterfactual_sign():
    f = frames()
    m = DF.fit_two_part(f, f["y"])
    assert m.cover_effect == pytest.approx(-1.0, abs=0.35)
    typ = DF.fit_typical_cover(f)
    prevented = DF.shots_prevented(m, typ, f)
    # frames whose cover beats the typical cover prevent shots, and vice versa
    better = f["cover"].to_numpy() > typ.predict(f)
    assert prevented[better].mean() > 0 > prevented[~better].mean()
    # with typical cover substituted for the actual cover, nothing is prevented
    same = DF.shots_prevented(m, typ, f.assign(cover=typ.predict(f)))
    assert np.abs(same).max() < 1e-9


def test_design_shapes_and_cover_columns():
    f = DF.add_cover_columns(frames(200))
    assert np.allclose(f["cover_xg_here"], f["cover"])          # same construction in the synthetic data
    assert DF.design(f, cover_col=None).shape == (200, N_DESIGN)
    assert DF.design(f).shape == (200, N_DESIGN + 1)
    assert DF.design(f, situation=False).shape == (200, 2 + 7 + 1)
    assert DF.design(f, situation=("state",)).shape == (200, 2 + 7 + 4 + 1)
    assert DF.design(f, situation=("state", "run")).shape == (200, 2 + 7 + 6 + 1)
    with pytest.raises(KeyError, match="add_ball_state"):
        DF.design(f.drop(columns=["ball_speed"]))
    with pytest.raises(KeyError, match="add_carrier_run"):
        DF.design(f.drop(columns=["rd_run"]))
    with pytest.raises(ValueError, match="unknown situation"):
        DF.design(f, situation=("weather",))


def test_situation_features():
    f = pd.DataFrame(dict(ball_speed=[0.0, 12.0, np.nan, 7.0], ball_height=[0.0, 30.0, np.nan, 0.1],
                          att_to_ball=[0.4, 6.0, np.nan, 3.0], phase=["finish", "set_play", None, "build_up"],
                          ball_x=[40.0, 45.0, 0.0, 30.0], ball_y=[0.0, 5.0, 0.0, -10.0],
                          rd=0.02, rd_xg_here=0.01, rd_run=[0.03, np.nan, 0.01, 0.02], rd_run_xg_here=0.015))
    s = DF.situation_features(f)
    assert s.shape == (4, len(DF.SITUATION))
    col = {n: s[:, k] for k, n in enumerate(DF.SITUATION)}
    assert list(col["live"]) == [1.0, 1.0, 0.0, 1.0]                   # live, live, a break, live
    assert col["ball_height"][1] == 8.0                                  # height capped
    assert col["log1p_ball_speed"][2] == pytest.approx(np.log1p(DF.SITUATION_FILL["ball_speed"]))  # the median
    assert col["log_rd_run"][0] == pytest.approx(np.log(0.03))
    assert col["log_rd_run"][1] == pytest.approx(np.log(0.02))           # missing: the reach without the run
    # the danger terms: the state times the xG of a typical shot from the ball
    v = DF.ball_danger(f)
    assert np.allclose(v, xg.xg_from_here(f[["ball_x", "ball_y"]].to_numpy(float), 105.0, 68.0))
    assert np.allclose(col["att_x_danger"], col["log_att_to_ball"] * v)
    assert np.allclose(col["height_x_danger"], col["ball_height"] * v)
    # moving free: in the air above 1 m, or fast with no attacker within 2.5 m; missing tracking is not moving
    assert list(DF.is_moving(f)) == [False, True, False, True]
    assert np.allclose(col["moving_x_danger"], DF.is_moving(f) * v)
    assert DF.situation_features(f, ("run",)).shape == (4, 2)
    assert DF.situation_features(f, False).shape == (4, 0)
    # nobody shoots from behind the goal line the attack is aiming at (the xG geometry would say a tap-in)
    behind = pd.DataFrame(dict(ball_x=[52.0, 53.0, 56.0, -53.0], ball_y=[0.0, 0.0, 3.0, 0.0]))
    v = DF.ball_danger(behind)
    assert v[0] > 0.5 and v[1] == 0.0 and v[2] == 0.0 and 0.0 < v[3] < 0.01


def test_reachable_danger_with_the_run_matches_the_carrier_run_model():
    grid = PC.make_grid(105, 68, 2.0)
    vals = np.linspace(0, 1, len(grid.cells))
    run = V.OPEN_DATA_CARRIER_RUN
    for vel in [(0.0, 0.0), (6.0, -2.0)]:
        out = DF.reachable_danger([20.0], [5.0], grid.cells, vals, 105, 68, run=run, vel=[vel])
        a = np.exp(V.OPEN_DATA_TRANSITION.logpdf(20.0, 5.0, grid.cells[:, 0], grid.cells[:, 1], 52.5, 34))
        a_run = run.reach(a / a.sum(), grid.cells, np.array([20.0, 5.0]), np.array(vel))
        assert out[0] == pytest.approx((a_run * vals).sum())


def test_a_penalty_kick_is_certain_and_left_out_of_the_fit():
    f = frames(300)
    m = DF.fit_two_part(f, f["y"])
    pen = f.assign(penalty=np.arange(300) < 3)
    p = m.predict(pen)
    assert (p[:3] == 1.0).all() and (p[3:] < 1.0).all()
    assert np.allclose(m.predict(pen, cover=np.full(300, 0.99))[:3], 1.0)
    poss = pd.DataFrame(dict(match_id=f["match_id"], possession_id=f["possession_id"], first_shot_frame=np.nan))
    assert len(DF.shot_frames(pen.drop(columns=["y"]), poss, fps=10)) == 297


def test_ball_state_from_tracking():
    ball = pd.DataFrame(dict(frame=[1, 2, 3, 5], bx=[0.0, 1.0, 2.0, 4.0], by=0.0, bz=[0.1, 0.2, 0.3, 0.5]))
    v = T.ball_speed(ball, fps=10)
    assert v.loc[2] == pytest.approx(10.0)       # central: 2 m in 0.2 s
    assert v.loc[3] == pytest.approx(10.0)       # one-sided next to the gap
    assert np.isnan(v.loc[5])                    # nothing around it
    players = pd.DataFrame(dict(frame=[2, 2, 2], is_home=[True, True, False], x=[1.5, 9.0, 3.0], y=0.0))
    fr = pd.DataFrame(dict(match_id=7, possession_id=[1], frame=[2], attacking_home=[False], xg_now=[0.1]))
    poss = pd.DataFrame(dict(possession_id=[1], penalty=[True], first_shot_frame=[4.0]))
    out = T.add_ball_state(fr, players, ball, poss, fps=10).iloc[0]
    assert out["att_to_ball"] == pytest.approx(2.0) and out["def_to_ball"] == pytest.approx(0.5)
    assert out["ball_height"] == pytest.approx(0.2) and out["ball_speed"] == pytest.approx(10.0)
    assert bool(out["penalty"]) and out["xg_now"] == pytest.approx(0.76)


def test_possession_moments_uses_peak_danger_before_lookback():
    f = pd.DataFrame({
        "match_id": 1, "possession_id": 1, "frame": [0, 10, 20, 30, 40, 50],
        "ball_x": [0, 10, 30, 20, 45, 50.0], "ball_y": 0.0,
        "rd": [.01, .02, .05, .03, .09, .1], "rd_xg_here": [.001, .002, .02, .01, .05, .08],
        "tc": .01, "tc_xg_here": .001, "cover": [.5, .6, .7, .8, .9, .95],
        "cover_xg_here": [.5, .6, .7, .8, .9, .95], "def_goal_side": 8})
    poss = pd.DataFrame({"match_id": [1], "possession_id": [1], "frame_end": [50], "first_shot_frame": [50],
                         "shot": [True], "goal": [False], "duration_s": [5.0], "peak_tc_early": [99.0]})
    p = DF.possession_moments(f, poss, fps=10, lookback_s=2.0)
    assert len(p) == 1
    row = p.iloc[0]
    assert row["cover_at_peak"] == pytest.approx(0.7)       # frame 20: the most dangerous before frame 30
    assert row["peak_tc_early"] == pytest.approx(0.01)      # recomputed, not the stale column
    assert row["y"] == 1


def test_reachable_danger_matches_frame_weights():
    grid = PC.make_grid(105, 68, 2.0)
    vals = np.linspace(0, 1, len(grid.cells))
    out = DF.reachable_danger([20.0], [5.0], grid.cells, vals, 105, 68)
    a = np.exp(V.OPEN_DATA_TRANSITION.logpdf(20.0, 5.0, grid.cells[:, 0], grid.cells[:, 1], 52.5, 34))
    assert out[0] == pytest.approx((a * vals).sum() / a.sum())


def test_critical_moments_one_per_possession_ranked_by_excess():
    f = frames(600)
    f["possession_id"] = np.arange(600) // 6          # 100 possessions of 6 frames
    f["attacking_team_id"] = f["match_id"] % 2
    m = DF.fit_two_part(f, f["y"])
    typ = DF.fit_typical_cover(f)
    every = DF.critical_moments(f, m, typ, top=None)
    assert len(every) == f.groupby(["match_id", "possession_id"]).ngroups
    assert every["excess"].is_monotonic_decreasing
    assert np.allclose(every["excess"], every["p_shot"] - every["p_typical"])
    # each possession's row is its frame of greatest excess
    full = f.assign(excess=m.predict(f) - m.predict(f, cover=typ.predict(f)))
    best = full.groupby(["match_id", "possession_id"])["excess"].max()
    got = every.set_index(["match_id", "possession_id"])["excess"]
    assert np.allclose(got.sort_index(), best.sort_index())
    top = DF.critical_moments(f, m, typ, top=3)
    assert top.groupby(["match_id", "attacking_team_id"]).size().max() <= 3
    # less cover than typical gives positive excess
    assert (every.loc[every["excess"] > 0, "cover"] < every.loc[every["excess"] > 0, "typical_cover"]).all()
