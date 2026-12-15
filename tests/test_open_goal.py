"""The goal as it is guarded: an empty net, a keeper rounded or stranded,
blockers in the lane. The xG of a shot from each spot uses the actual keeper
and blockers, and the defense's cover counts it."""
import numpy as np
import pandas as pd
import pytest

from dsv import defense as DF, pitchcontrol as PC, threat as T, xg

L, W = 105.0, 68.0
NOBODY = np.zeros((0, 2))


class Meta:
    match_id, home_team_id, away_team_id = 7, 10, 20
    pitch_length, pitch_width, fps = L, W, 10.0


def at(spot_goal):
    """A spot given in the goal frame (goal line x = 0) in the attacking frame."""
    return np.array([[spot_goal[0] + L / 2, spot_goal[1]]])


def guarded(spot, opp, gk, ball=None):
    """Guarded xG of a shot from `spot`, the ball at `ball` (default: the spot itself)."""
    o = np.asarray(opp, float).reshape(-1, 2) + [L / 2, 0]
    b = at(spot if ball is None else ball)[0]
    return float(xg.xg_guarded(at(spot), L, o, None if gk is None else at(gk), b)[0])


def typical(spot):
    return float(xg.xg_from_here(at(spot), L, W)[0])


# --------------------------------------------------------------------------- #
# xG with the goal as it is guarded
# --------------------------------------------------------------------------- #
def test_empty_net_from_close_range_is_nearly_certain():
    keeper_in = guarded((-6, 0), NOBODY, (-1, 0))
    empty = guarded((-6, 0), NOBODY, (-52.5, 0))
    assert empty > 0.9 > keeper_in
    # and less so from farther out, as a shot can still miss the target
    assert guarded((-20, 0), NOBODY, (-52.5, 0)) < empty
    assert guarded((-20, 0), NOBODY, (-52.5, 0)) > 3 * guarded((-20, 0), NOBODY, (-1, 0))


def test_keeper_behind_the_ball_is_not_guarding():
    empty = guarded((-6, 0), NOBODY, (-52.5, 0))
    rounded = guarded((-6, 0), NOBODY, (-9, 0))           # 3 m behind the shooter, on the shot line
    level = guarded((-6, 0), NOBODY, (-6, 0.5))            # level with the ball: still in the play
    assert rounded == pytest.approx(empty)
    assert level < rounded
    # no jump as the keeper is beaten: values in between over the last 2 m
    path = [guarded((-6, 0), NOBODY, (-6 - d, 0.3)) for d in np.linspace(0, 2.5, 11)]
    assert np.all(np.diff(path) >= -1e-9) and np.max(np.diff(path)) < 0.25


def test_blockers_in_the_lane_lower_xg_and_outside_it_do_not():
    clear = guarded((-11, 0), NOBODY, (-0.5, 0))
    lane = guarded((-11, 0), [(-5, 0.8), (-3, -1.0)], (-0.5, 0))
    wide = guarded((-11, 0), [(-5, 12.0), (-3, -14.0)], (-0.5, 0))
    assert lane < clear
    assert wide == pytest.approx(clear)


def test_a_covered_goal_mouth_does_not_zero_xg_while_the_keeper_is_in_place():
    # a wall of defenders covering the whole mouth, the keeper a little deeper than usual
    spot = (-18.0, 0.0)
    wall = [(-9.0, y) for y in np.arange(-3.0, 3.01, 0.75)]
    tk = xg.typical_keeper(spot)
    cov = xg.goal_cover(np.array([spot]), np.array(wall), np.array([tk[0] + 0.4, tk[1]]))
    assert cov["c_out"][0] == pytest.approx(1.0) and cov["g_all"][0] == 0.0
    v = guarded(spot, wall, (tk[0] + 0.4, tk[1]))
    assert 0.3 * typical(spot) < v < typical(spot)


def test_a_keeper_where_keepers_stand_gives_the_typical_map():
    for s in [(-6.0, 0.0), (-11.0, 3.0), (-18.0, -6.0), (-25.0, 0.0), (-60.0, 5.0)]:
        assert guarded(s, NOBODY, tuple(xg.typical_keeper(s))) == pytest.approx(typical(s), abs=1e-9)


def test_keeper_up_the_pitch_is_normal_only_when_the_ball_is_far():
    far = (-60.0, 5.0)
    usual = tuple(xg.typical_keeper(far))                  # about 11 m off his line
    assert np.hypot(*usual) > 9
    # the same spot for the keeper with the ball 15 m out: he is out of his goal
    assert guarded((-15.0, 0.0), NOBODY, usual) > 1.5 * typical((-15.0, 0.0))
    # with the ball far away, only a keeper much higher than usual counts
    assert guarded(far, NOBODY, (-30.0, 2.5)) > guarded(far, NOBODY, usual)
    # every spot on the pitch is judged against the keeper for the ball's position
    assert guarded((-20.0, 0.0), NOBODY, usual, ball=far) == pytest.approx(
        guarded((-20.0, 0.0), NOBODY, tuple(xg.typical_keeper(far)), ball=far))


def test_blockers_for_many_spots_match_the_single_shot_test():
    rng = np.random.default_rng(1)
    spots = np.column_stack([rng.uniform(-40, -1, 50), rng.uniform(-30, 30, 50)])
    opp = np.column_stack([rng.uniform(-30, 0, 9), rng.uniform(-10, 10, 9)])
    many = xg._blockers(opp, spots)
    for i, s in enumerate(spots):
        one = xg._in_triangle(opp, s, np.array([0.0, xg.POST_Y]), np.array([0.0, -xg.POST_Y]))
        assert (many[i] == one).all()


def test_shot_now_uses_the_actual_pressure():
    gk = np.array([[L / 2 - 52.5, 0.0]])
    free = xg.xg_shot_now(at((-6, 0))[0], L, NOBODY, gk)
    pressed = xg.xg_shot_now(at((-6, 0))[0], L, np.array([[L / 2 - 6.5, 0.6], [L / 2 - 5.5, -0.8]]), gk)
    assert free > 0.9 and pressed < free


# --------------------------------------------------------------------------- #
# Cover counts the guarding
# --------------------------------------------------------------------------- #
def frame(keeper_x, ball=(46.5, 0.0)):
    """Home attacks +x: a forward on the ball 6 m out, team-mates around the
    box; the away defense in front of its goal, keeper at keeper_x."""
    att = [(ball[0] - 0.5, ball[1]), (40, 10), (38, -12), (30, 0), (25, 18), (20, -15)]
    dfn = [(43, 6), (43, -6), (39, 2), (36, -4), (33, 12), (33, -12), (28, 0)]
    pos = np.array(att + dfn + [(keeper_x, 0.0)], float)
    n = len(pos)
    home = np.array([True] * len(att) + [False] * (len(dfn) + 1))
    is_gk = np.zeros(n, bool)
    is_gk[-1] = True
    return PC.FrameState(0, 1, np.arange(n) + 1, home, is_gk, np.ones(n, bool), pos, np.zeros((n, 2)),
                         np.full(n, 7.0), np.asarray(ball, float), None)


def values(st):
    comps = T.Comparisons(values={"xg_here": xg.xg_from_here}, guard=True)
    r = T.frame_threat(st, True, PC.make_grid(L, W, 2.0), Meta(), comparisons=comps)
    row = DF.add_cover_columns(pd.DataFrame([dict(ball_x=st.ball[0], ball_y=st.ball[1], t_in_possession=5.0,
                                                   ball_speed=0.0, ball_height=0.0,
                                                   att_to_ball=T.to_ball(st, True)[0], **r)]))
    row["p_shot"] = DF.OPEN_DATA_TWO_PART.predict(row)
    return row.iloc[0]


def test_guarded_cover_reduces_to_the_share_when_the_goal_is_guarded_as_usual():
    rd, tc = np.array([0.2, 0.05]), np.array([0.08, 0.01])
    assert np.allclose(DF.guarded_cover(rd, tc, tc), 1 - tc / rd)
    assert (DF.guarded_cover(rd, tc, 3 * tc) < 1 - tc / rd).all()      # worse guarded: less cover
    assert (DF.guarded_cover(rd, tc, tc / 3) > 1 - tc / rd).all()      # better guarded: more


def test_the_guarding_counts_in_live_play_only():
    base = dict(rd_xg_here=[0.2] * 3, tc_xg_here=[0.05] * 3, tc_xg_guard=[0.15] * 3)
    f = DF.add_cover_columns(pd.DataFrame({**base, "phase": ["finish", None, "none"]}))
    assert f["cover_xg_here"].iloc[0] == pytest.approx(f["cover_xg_guard"].iloc[0])
    assert np.allclose(f["cover_xg_here"].iloc[1:], 1 - 0.05 / 0.2)       # a break: the share alone
    assert f["cover_xg_here"].iloc[0] < f["cover_xg_here"].iloc[1]
    # without a phase column every frame counts as live
    g = DF.add_cover_columns(pd.DataFrame(base))
    assert np.allclose(g["cover_xg_here"], g["cover_xg_guard"])


def test_empty_net_collapses_cover_and_makes_a_shot_nearly_certain():
    keeper = values(frame(51.5))
    empty = values(frame(0.0))
    assert empty["xg_now"] > 0.9 > keeper["xg_now"]
    assert empty["tc_xg_guard"] > 2 * keeper["tc_xg_guard"]
    assert empty["cover_xg_here"] < 0.5 * keeper["cover_xg_here"]
    # most of the drop is the guarding, not the keeper's lost reach of the ball
    assert keeper["cover_xg_space"] - empty["cover_xg_space"] < keeper["cover_xg_here"] - empty["cover_xg_here"]
    assert empty["p_shot"] > 0.9 and empty["p_shot"] > keeper["p_shot"]
