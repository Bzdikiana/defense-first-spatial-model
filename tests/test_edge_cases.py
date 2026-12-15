"""Edge cases: what a moment's numbers should do when the goal is empty, the
keeper is out of position, the ball is loose, in the air or out of play, an
attacker is offside, and so on.

Each test builds a moment by hand and runs the shipped model on it, end to
end: pitch control, the danger maps, cover, and the chance of a shot within
5 s with the fitted constants. The expected behaviour comes from the rules
and the physics of the game, not from the data: these are the situations the
20 matches hold too few of to learn from. Tests marked xfail are known gaps,
listed so that fixing one shows up (strict: an unexpected pass fails).

Coordinates are in the goal frame: the goal attacked is at x = 0 with the
posts at y = +-3.66, the pitch is x < 0. The attacking team is home.
"""
import numpy as np
import pandas as pd
import pytest

from dsv import defense as DF, pitchcontrol as PC, threat as T, xg

L, W = 105.0, 68.0
V_OUT, V_GK = 5.3, 3.0                      # typical vmax of outfield players and keepers (m/s)
FAR_ATT = [(-60.0, -10.0), (-60.0, 10.0), (-100.0, 0.0)]     # the attack's back line and keeper
GRID = PC.make_grid(L, W, 2.0)
COMPS = T.Comparisons(values={"xg_here": xg.xg_from_here}, guard=True)


class Meta:
    match_id, home_team_id, away_team_id = 7, 10, 20
    pitch_length, pitch_width, fps = L, W, 10.0


def P(g):
    return (g[0] + L / 2, g[1])


def scene(ball, att, dfn, gk, gk_detected=True):
    """A moment: the ball, attackers (`att`, the ball carrier first), outfield
    defenders and the defending keeper (`gk`), all standing still."""
    att_all = list(att) + FAR_ATT
    pos = [P(a) for a in att_all] + [P(d) for d in dfn] + [P(gk)]
    n, na = len(pos), len(att_all)
    home = np.array([True] * na + [False] * (n - na))
    is_gk = np.zeros(n, bool)
    is_gk[na - 1] = is_gk[-1] = True
    det = np.ones(n, bool)
    det[-1] = gk_detected
    return PC.FrameState(0, 1, np.arange(n) + 1, home, is_gk, det, np.array(pos, float), np.zeros((n, 2)),
                         np.where(is_gk, V_GK, V_OUT), np.array(P(ball), float), "home team")


def moment(st, phase="finish", speed=None, height=None):
    """The model's numbers for a moment: xG of a shot now, cover, cover from
    reaching the ball alone, P(shot within 5 s), and a typical defense's
    cover and P. `phase` None is a break; speed and height are the ball's,
    by default its typical motion (the open-data medians, which the model
    also uses when the tracking has none): a ball standing dead still in
    front of goal is rare in the data, and there the model runs high."""
    speed = DF.SITUATION_FILL["ball_speed"] if speed is None else speed
    height = DF.SITUATION_FILL["ball_height"] if height is None else height
    r = T.frame_threat(st, True, GRID, Meta(), comparisons=COMPS)
    att_d, def_d = T.to_ball(st, True)
    row = DF.add_cover_columns(pd.DataFrame([dict(
        ball_x=st.ball[0], ball_y=st.ball[1], t_in_possession=5.0, phase=phase, ball_speed=speed,
        ball_height=height, att_to_ball=att_d, def_to_ball=def_d, **r)]))
    ctyp = DF.OPEN_DATA_TYPICAL_COVER.predict(row)
    return dict(xg_now=r["xg_now"], cover=float(row["cover_xg_here"].iloc[0]),
                space=float(row["cover_xg_space"].iloc[0]), p=float(DF.OPEN_DATA_TWO_PART.predict(row)[0]),
                ctyp=float(ctyp[0]), ptyp=float(DF.OPEN_DATA_TWO_PART.predict(row, cover=ctyp)[0]))


def typical_gk(ball):
    return tuple(xg.typical_keeper(ball))


# A striker through on goal: the ball 12 m out, central, every defender beaten
A_BALL = (-12.0, 0.0)
A_ATT = [(-12.4, 0.0), (-20, -10), (-22, 12), (-28, 0), (-35, -20), (-35, 20), (-45, 0), (-50, -25)]
A_DEF = [(-17, -3), (-18, 4), (-20, 0), (-22, -8), (-24, 9), (-30, -15), (-30, 15), (-35, 0), (-40, -5), (-40, 5)]
STRANDED = (-45.0, 20.0)
# A set defense, the ball 18 m out with a midfielder 1.5 m goal-side of the carrier
B_BALL = (-18.0, 0.0)
B_ATT = [(-18.4, 0.0), (-9, -7), (-8, 6), (-13, -15), (-12, 16), (-25, 0), (-30, -20), (-30, 20)]
B_DEF = [(-10, -12), (-10, -4), (-10, 4), (-10, 12), (-16.5, 0.5), (-19, -9), (-19, 9), (-24, -3), (-26, 6), (-34, 0)]
# The ball 8 m out, slightly right of centre
H_BALL = (-8.0, 2.0)
H_ATT = [(-8.4, 2.2), (-10, -4), (-12, 8), (-16, -12), (-20, 3), (-28, -20), (-30, 18), (-40, 0)]
H_DEF = [(-5, -6), (-4, 8), (-12, -10), (-14, 9), (-18, 0), (-22, -15), (-22, 15), (-30, 0), (-35, -8), (-35, 8)]


@pytest.fixture(scope="module")
def through():
    """Scene A with the keeper where keepers stand, on his line, out to
    narrow the angle, rounded, and stranded."""
    out = {k: moment(scene(A_BALL, A_ATT, A_DEF, gk)) for k, gk in dict(
        typical=typical_gk(A_BALL), line=(-0.3, 0.0), narrowing=(-8.0, 0.0), rounded=(-13.5, 1.0),
        empty=STRANDED).items()}
    out["line1"] = moment(scene(A_BALL, A_ATT, A_DEF[:-1] + [(-0.5, 0.0)], STRANDED))
    out["line2"] = moment(scene(A_BALL, A_ATT, A_DEF[:-2] + [(-0.5, 1.2), (-0.5, -1.2)], STRANDED))
    return out


# --------------------------------------------------------------------------- #
# The goal and the keeper
# --------------------------------------------------------------------------- #
def test_an_empty_net_with_the_ball_at_a_strikers_feet_is_a_near_certain_shot(through):
    assert through["empty"]["xg_now"] > 0.85
    assert through["empty"]["p"] > 0.9
    assert through["empty"]["cover"] < 0.25 * through["typical"]["cover"]


def test_a_rounded_keeper_counts_as_absent(through):
    assert through["rounded"]["xg_now"] > 2.5 * through["typical"]["xg_now"]
    assert through["rounded"]["p"] > 0.9


def test_a_stranded_keeper_raises_the_danger_from_18_m():
    home = moment(scene(B_BALL, B_ATT, B_DEF, typical_gk(B_BALL)))
    away = moment(scene(B_BALL, B_ATT, B_DEF, (-30.0, -25.0)))
    assert away["xg_now"] > 5 * home["xg_now"]
    assert away["p"] > home["p"] + 0.3


def test_a_counter_into_an_empty_net_from_40_m():
    ball = (-40.0, 2.0)
    att = [(-40.4, 2.0), (-48, -15), (-55, 20), (-70, 0), (-75, -20), (-80, 15), (-85, -5), (-90, 10)]
    dfn = [(-44, 4), (-47, -3), (-52, 6), (-60, -10), (-65, 0), (-70, 12), (-80, -5), (-85, 8), (-90, 0), (-95, -12)]
    up = moment(scene(ball, att, dfn, (-92.0, 3.0)))          # the keeper went up for a corner
    back = moment(scene(ball, att, dfn, typical_gk(ball)))
    assert up["xg_now"] > 0.2 and up["p"] > 0.6
    assert back["p"] < 0.35


def test_pressure_on_the_shooter_lowers_the_chance_and_its_quality():
    free = moment(scene(H_BALL, H_ATT, H_DEF, typical_gk(H_BALL)))
    tight = [d for d in H_DEF if d not in [(-18, 0), (-30, 0)]] + [(-7.2, 2.0), (-7.6, 3.1)]
    pressed = moment(scene(H_BALL, H_ATT, tight, typical_gk(H_BALL)))
    assert pressed["xg_now"] < 0.75 * free["xg_now"]
    assert pressed["p"] < free["p"] and pressed["cover"] > free["cover"]


def test_a_defender_on_the_goal_line_of_an_empty_net_counts(through):
    assert through["line1"]["xg_now"] < 0.75 * through["empty"]["xg_now"]
    assert through["line2"]["xg_now"] < through["line1"]["xg_now"] - 0.05


def test_a_defender_on_the_line_matters_less_at_a_post_and_from_close_range():
    near = moment(scene((-6.0, 0.0), [(-6.4, 0.0)] + A_ATT[1:], A_DEF, STRANDED))
    near_line = moment(scene((-6.0, 0.0), [(-6.4, 0.0)] + A_ATT[1:], A_DEF[:-1] + [(-0.5, 0.0)], STRANDED))
    far = moment(scene(A_BALL, A_ATT, A_DEF, STRANDED))
    far_line = moment(scene(A_BALL, A_ATT, A_DEF[:-1] + [(-0.5, 0.0)], STRANDED))
    at_post = moment(scene(A_BALL, A_ATT, A_DEF[:-1] + [(-0.5, 3.0)], STRANDED))
    assert near_line["xg_now"] / near["xg_now"] > far_line["xg_now"] / far["xg_now"]
    assert at_post["xg_now"] > far_line["xg_now"] + 0.1


def test_a_defender_on_the_line_changes_nothing_when_the_keeper_is_in_place(through):
    # where keepers guard, the data decide: blockers count by the fitted cover feature only
    typical = through["typical"]
    with_one = moment(scene(A_BALL, A_ATT, A_DEF[:-1] + [(-0.5, 2.0)], typical_gk(A_BALL)))
    assert 0.8 * typical["xg_now"] < with_one["xg_now"] <= typical["xg_now"]


@pytest.mark.xfail(strict=True, reason="in the shots a keeper close to the shooter means a 1-v-1: the 60 shots with "
                                       "the keeper within 5 m scored 28%, so the data cannot separate narrowing the "
                                       "angle from the chance itself, and the fitted xG follows the data")
def test_a_keeper_narrowing_the_angle_makes_a_shot_harder(through):
    assert through["narrowing"]["xg_now"] < through["line"]["xg_now"]


@pytest.mark.xfail(strict=True, reason="the fitted xG depends on the angle only weakly: 37 tight-angle shots (3 goals) "
                                       "in the data are too few to pin it")
def test_a_tight_angle_is_a_low_chance():
    ball = (-3.0, -12.0)
    att = [(-3.4, -12.3), (-7, 2), (-10, -1), (-12, 6), (-18, -14), (-25, 0), (-30, 15), (-35, -20)]
    dfn = [(-4, -6), (-6, 0), (-5, 4), (-9, -3), (-10, 5), (-14, -10), (-16, 0), (-18, 8), (-28, -5), (-30, 10)]
    assert moment(scene(ball, att, dfn, (-0.8, -3.2)))["xg_now"] < 0.1


def test_penalty_kicks_are_found_from_the_events():
    spot = L / 2 - 11.0
    ev = pd.DataFrame(dict(
        end_type=["shot", "shot", "shot", "shot"], duration=[0.0, 0.0, 2.5, 0.0],
        start_type=["unknown", "pass_reception", "unknown", "unknown"],
        x_start=[spot + 0.3, spot, spot, spot - 6.0], y_start=[0.5, 0.0, 0.0, 0.0]))
    assert list(T.penalty_kicks(ev, L)) == [True, False, False, False]


def test_a_penalty_kick_is_a_certain_shot():
    st = scene((-11.0, 0.0), [(-12.2, 0.0), (-19, -4), (-19, 4), (-20, -12), (-20, 12)],
               [(-18, -10), (-18, -6), (-18.5, -2), (-18.5, 2), (-18, 6), (-18, 10)], (-0.2, 0.0))
    r = T.frame_threat(st, True, GRID, Meta(), comparisons=COMPS)
    row = DF.add_cover_columns(pd.DataFrame([dict(ball_x=st.ball[0], ball_y=st.ball[1], t_in_possession=0.0,
                                                   phase="set_play", ball_speed=0.0, ball_height=0.0,
                                                   att_to_ball=1.2, penalty=True, **r)]))
    assert DF.OPEN_DATA_TWO_PART.predict(row)[0] == 1.0
    assert DF.OPEN_DATA_TWO_PART.predict(row, cover=np.array([0.99]))[0] == 1.0
    assert 0.7 < xg.PENALTY_XG < 0.8


# --------------------------------------------------------------------------- #
# The ball: live or not, loose, in the air
# --------------------------------------------------------------------------- #
def test_in_a_break_a_shot_is_unlikely_even_with_the_goal_open():
    st = scene(B_BALL, B_ATT, B_DEF, (-30.0, -25.0))
    assert moment(st, phase=None)["p"] < 0.2 < 0.6 < moment(st)["p"]


def test_a_loose_ball_depends_on_who_is_on_it():
    dfn = [d for d in H_DEF if d != (-18, 0)]
    att = H_ATT[1:]
    ball, gk = (-9.0, 0.0), typical_gk((-9.0, 0.0))
    defender_on_it = moment(scene(ball, att + [(-12, 0)], dfn + [(-8.4, 0.4)], gk))
    attacker_on_it = moment(scene(ball, att + [(-8.4, 0.4)], dfn + [(-12, 0)], gk))
    # the attacker's distance is part of the situation; the defender's counts through cover only, so
    # that a defense gets the credit for being on the ball
    assert attacker_on_it["p"] > 1.4 * defender_on_it["p"]
    assert attacker_on_it["p"] > defender_on_it["p"] + 0.15


def test_a_cross_flying_across_an_open_goal_is_less_sure_than_the_ball_at_a_strikers_feet():
    # the ball's state counts more where the ball is dangerous (dsv.defense.situation_features): a ball flying
    # free in front of goal is a smaller chance than the same spot at a striker's feet
    at_feet = moment(scene(A_BALL, A_ATT, A_DEF, STRANDED))
    cross = moment(scene(A_BALL, [(-12.0, 4.0)] + A_ATT[1:], A_DEF, STRANDED), speed=14.0, height=1.0)
    assert cross["p"] < at_feet["p"] - 0.05


# --------------------------------------------------------------------------- #
# Offside and what the camera cannot see
# --------------------------------------------------------------------------- #
F_BALL = (-50.0, 0.0)
F_ATT = [(-50.4, 0.0), (-36, -10), (-36, 12), (-48, -22), (-48, 22), (-55, 8), (-58, -8)]
F_DEF = [(-35, -18), (-35, -6), (-35, 6), (-35, 18), (-46, -10), (-45, 1.5), (-46, 12), (-42, -20), (-42, 20),
         (-58, 0)]


def test_an_offside_attacker_is_no_passing_threat():
    gk = typical_gk(F_BALL)
    without = moment(scene(F_BALL, F_ATT, F_DEF, gk))
    onside = moment(scene(F_BALL, F_ATT + [(-36, 0)], F_DEF, gk))
    offside = moment(scene(F_BALL, F_ATT + [(-20, 0)], F_DEF, gk))       # 15 m beyond the line
    assert offside["cover"] == pytest.approx(without["cover"], abs=0.005)
    assert onside["cover"] < offside["cover"] - 0.03


def test_an_attacker_near_the_line_counts_partly():
    gk = typical_gk(F_BALL)
    without = moment(scene(F_BALL, F_ATT, F_DEF, gk))["cover"]
    level = moment(scene(F_BALL, F_ATT + [(-35, 0)], F_DEF, gk))["cover"]
    beyond = moment(scene(F_BALL, F_ATT + [(-34, 0)], F_DEF, gk))["cover"]
    clear = moment(scene(F_BALL, F_ATT + [(-31, 0)], F_DEF, gk))["cover"]
    assert level < beyond < clear
    assert clear == pytest.approx(without, abs=0.005)


def test_offside_needs_the_opponents_half_and_spares_the_player_on_the_ball():
    st = scene((-60.0, 0.0), [(-60.4, 0.0), (-56, 5)], [(-58, 0), (-59, 8), (-70, 0)], (-90.0, 0.0))
    assert np.allclose(T.onside(st, True), 1.0)        # attackers in their own half
    st = scene((-30.0, 0.0), [(-29.8, 0.0)], [(-31, 0), (-32, 8)], (-1.0, 0.0))
    p = T.onside(st, True)
    assert p[0] == 1.0                                  # on the ball, ahead of the line: still onside


def test_an_unseen_keepers_position_counts_less():
    gk_home = typical_gk(B_BALL)
    base = moment(scene(B_BALL, B_ATT, B_DEF, gk_home))
    seen = moment(scene(B_BALL, B_ATT, B_DEF, (-30.0, -25.0)))
    unseen = moment(scene(B_BALL, B_ATT, B_DEF, (-30.0, -25.0), gk_detected=False))
    assert unseen["xg_now"] - base["xg_now"] < 0.8 * (seen["xg_now"] - base["xg_now"])
    long_gone = scene(B_BALL, B_ATT, B_DEF, (-30.0, -25.0), gk_detected=False)
    long_gone.since_seen = np.where(long_gone.is_gk & ~long_gone.is_home, 5.0, 0.0)
    assert moment(long_gone)["xg_now"] < unseen["xg_now"]


# --------------------------------------------------------------------------- #
# Properties
# --------------------------------------------------------------------------- #
def test_the_mirror_image_gives_the_same_numbers():
    gk = typical_gk(B_BALL)
    a = moment(scene(B_BALL, B_ATT, B_DEF, gk))
    flip = lambda pts: [(x, -y) for x, y in pts]  # noqa: E731
    b = moment(scene((B_BALL[0], -B_BALL[1]), flip(B_ATT), flip(B_DEF), (gk[0], -gk[1])))
    assert max(abs(a[k] - b[k]) for k in a) < 1e-9


@pytest.mark.parametrize("name", ["A", "B", "H"])
def test_taking_a_defender_away_never_helps_the_defense(name):
    ball, att, dfn = dict(A=(A_BALL, A_ATT, A_DEF), B=(B_BALL, B_ATT, B_DEF), H=(H_BALL, H_ATT, H_DEF))[name]
    gk = typical_gk(ball)
    base = moment(scene(ball, att, dfn, gk))
    for i in range(len(dfn)):
        v = moment(scene(ball, att, dfn[:i] + dfn[i + 1:], gk))
        assert v["cover"] <= base["cover"] + 1e-9
        assert v["p"] >= base["p"] - 1e-9
        assert v["xg_now"] >= base["xg_now"] - 1e-9


def test_a_defender_moving_10_cm_changes_the_chance_smoothly():
    xs = []
    for y in np.arange(2.5, 3.25, 0.1):
        d = [dd for dd in H_DEF if dd != (-18, 0)] + [(-4.0, float(y))]
        xs.append(moment(scene(H_BALL, H_ATT, d, typical_gk(H_BALL)))["xg_now"])
    assert np.max(np.abs(np.diff(xs)) / np.array(xs[:-1])) < 0.02
