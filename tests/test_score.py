import pandas as pd

from dsv import data as D
from dsv.score import ball_place, describe_moments, match_clock, moments_table


def meta():
    return D.MatchMeta(match_id=1, home_team_id=10, away_team_id=20, home_name="Home", away_name="Away",
                       pitch_length=105.0, pitch_width=68.0, fps=10.0,
                       periods={1: {"start_frame": 10}, 2: {"start_frame": 30000}}, home_side=[], players={})


def test_match_clock_counts_from_each_half():
    m = meta()
    assert match_clock(m, 1, 10) == "0:00"
    assert match_clock(m, 1, 10 + 10 * 75) == "1:15"
    assert match_clock(m, 2, 30000 + 10 * 61) == "46:01"


def test_ball_place():
    assert ball_place(45, 5) == "in the box"
    assert ball_place(45, 30) == "final third, left"
    assert ball_place(0, -20) == "middle third, right"
    assert ball_place(-40, 0) == "own third, centre"


def test_describe_moments_names_the_defending_team():
    mom = pd.DataFrame({"period": [1, 2], "frame": [610, 30000], "attacking_team_id": [10, 20],
                        "ball_x": [45.0, 0.0], "ball_y": [0.0, 0.0], "cover_xg_here": [0.6, 0.7], "y": [1, 0]})
    d = describe_moments(mom, meta())
    assert d["defending_team"].tolist() == ["Away", "Home"]
    assert d["clock"].tolist() == ["1:00", "45:00"]
    t = moments_table(d)
    assert {"cover", "shot_within_5s", "where"} <= set(t.columns)
