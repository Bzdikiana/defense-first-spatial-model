import numpy as np
import pandas as pd
import pytest

from dsv import pitchcontrol as PC, value as V


def test_fit_xt_on_a_toy_chain():
    # 2 x 1 zones: in zone 1 (near goal) every action is a shot worth 0.5;
    # in zone 0 every action is a successful move into zone 1
    acts = pd.DataFrame({
        "kind": ["shot"] * 4 + ["move"] * 4,
        "success": [False] * 4 + [True] * 4,
        "x0": [0.75] * 4 + [0.25] * 4, "y0": 0.5,
        "x1": [np.nan] * 4 + [0.75] * 4, "y1": [np.nan] * 4 + [0.5] * 4,
    })
    xt = V.fit_xt(acts, np.array([[0.0, 0.5]]))
    assert xt[0].tolist() == pytest.approx([0.5, 0.5])
    # half the moves fail: zone 0 is worth half as much
    acts.loc[[4, 5], "success"] = False
    acts.loc[[4, 5], ["x1", "y1"]] = np.nan
    assert V.fit_xt(acts, np.array([[0.0, 0.5]]))[0, 0] == pytest.approx(0.25)


def test_zone_value_at_interpolates_between_centres():
    z = np.array([[0.0, 1.0]])
    assert V.zone_value_at(z, [0.25, 0.5, 0.75, 0.99], [0.5] * 4).tolist() == pytest.approx([0, 0.5, 1, 1])
    grid = PC.make_grid(105, 68, cell=1.0)
    s = V.zone_surface(V.OPEN_DATA_XT, grid, 105, 68)
    assert s.shape == (68, 105)
    assert s[:, -1].max() > s[:, 0].max()          # higher near the goal attacked (+x)


def test_transition_density_is_normalized_on_the_pitch():
    grid = PC.make_grid(105, 68, cell=0.5)
    c = grid.cells
    for ball in [(0.0, 0.0), (45.0, 25.0), (-50.0, -30.0)]:
        lp = V.OPEN_DATA_TRANSITION.logpdf(ball[0], ball[1], c[:, 0], c[:, 1], 52.5, 34.0)
        assert np.exp(lp).sum() * grid.cell_area == pytest.approx(1.0, abs=0.01)


def test_offside_players():
    meta = type("M", (), {"pitch_length": 105.0})()
    # home attacks +x; away defenders at x = 40 (second last) and 50 (keeper)
    s = PC.FrameState(0, 1, np.arange(5) + 1, np.array([True, True, True, False, False]),
                      np.array([False, False, False, False, True]), np.ones(5, bool),
                      np.array([[45.0, 0.0], [35.0, 0.0], [-10.0, 0.0], [40.0, 5.0], [50.0, 0.0]]),
                      np.zeros((5, 2)), np.full(5, 5.0), np.array([20.0, 0.0]), "home team")
    assert V.offside_players(s, meta, True).tolist() == [True, False, False, False, False]
    s.ball = np.array([46.0, 0.0])                   # ball ahead of the attacker: onside
    assert not V.offside_players(s, meta, True).any()


def _tracking(n_frames=12):
    """Two attackers (home) and a defender; attacker 1 runs +x at 5 m/s and has the ball at his feet."""
    rows, ball = [], []
    for f in range(n_frames):
        x1 = 0.5 * f                                        # 5 m/s at 10 fps
        rows += [dict(frame=f, player_id=1, is_home=True, x=x1, y=0.0),
                 dict(frame=f, player_id=2, is_home=True, x=-20.0, y=10.0 - 0.3 * f),
                 dict(frame=f, player_id=3, is_home=False, x=x1 + 2.0, y=1.0)]
        ball.append(dict(frame=f, bx=x1 + 0.3, by=0.0))
    return pd.DataFrame(rows), pd.DataFrame(ball)


def test_carrier_runs_from_past_positions_only():
    pl, ball = _tracking()
    v, pid = V.carrier_runs(pl, ball, [8, 8, 2, 50], [True, False, True, True], fps=10.0)
    assert pid.tolist() == [1, 3, 1, -1]                    # nearest of the attacking side; no ball at frame 50
    assert v[0] == pytest.approx([5.0, 0.0])               # 2 m in the last 0.4 s
    assert v[1] == pytest.approx([5.0, 0.0])               # the away side's nearest also runs +x
    assert v[2].tolist() == [0.0, 0.0]                      # no position 0.4 s before frame 2
    assert v[3].tolist() == [0.0, 0.0]
    later = pl.assign(x=np.where((pl["frame"] > 8) & (pl["player_id"] == 1), 99.0, pl["x"]))
    assert V.carrier_runs(later, ball, [8], [True], fps=10.0)[0][0] == pytest.approx([5.0, 0.0])


def test_carrier_run_reach_leans_the_way_he_runs():
    grid = PC.make_grid(105, 68, 2.0)
    c, ball = grid.cells, np.array([0.0, 0.0])
    lp = V.OPEN_DATA_TRANSITION.logpdf(0.0, 0.0, c[:, 0], c[:, 1], 52.5, 34.0)
    a = np.exp(lp - lp.max()); a /= a.sum()
    run = V.CarrierRun(mix=1.0, run=3.0)
    still = run.reach(a, c, ball, [0.0, 0.0])
    assert still.sum() == pytest.approx(1.0) and np.allclose(still, a)
    ahead = run.reach(a, c, ball, [6.0, 0.0])
    fwd = c[:, 0] > 5
    assert ahead[fwd].sum() > still[fwd].sum() + 0.1
    back = run.reach(a, c, ball, [-6.0, 0.0])
    assert back[fwd].sum() < still[fwd].sum() - 0.1


def test_fit_carrier_run_finds_a_run_that_is_there():
    rng = np.random.default_rng(0)
    n = 1500
    bx, by = rng.uniform(-30, 30, n), rng.uniform(-20, 20, n)
    vx, vy = rng.normal(0, 3, n), rng.normal(0, 3, n)
    tx = np.clip(bx + 1.2 * vx + rng.normal(0, 6, n), -52, 52)       # the ball goes the way he runs
    ty = np.clip(by + 1.2 * vy + rng.normal(0, 6, n), -33, 33)
    tr = pd.DataFrame(dict(match_id=0, bx=bx, by=by, tx=tx, ty=ty, half_l=52.5, half_w=34.0, vx=vx, vy=vy))
    run = V.fit_carrier_run(tr, V.OPEN_DATA_TRANSITION)
    assert run.run > 1.0
    assert (V.carrier_run_loglik(tr, V.OPEN_DATA_TRANSITION, run).mean()
            > V.carrier_run_loglik(tr, V.OPEN_DATA_TRANSITION, None).mean() + 0.05)
    shuffled = tr.assign(vx=rng.permutation(vx), vy=rng.permutation(vy))      # no run in the data
    assert abs(V.fit_carrier_run(shuffled, V.OPEN_DATA_TRANSITION).run) < 0.6
