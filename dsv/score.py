"""
dsv.score
=========
Score a whole match with the models shipped in the package: one call from a
SkillCorner match id to the defense's cover and the chance of a shot five
times a second, and the list of critical moments per defense.

    from dsv.score import score_match
    s = score_match(1925299)            # downloads the match if it is missing
    s.frames      # one row per moment: cover, typical cover, p_shot, p_typical
    s.moments     # the moments where each defense left the most open

or from a shell:

    python -m dsv score 1925299 --out scored/

The shipped constants were fitted on the 20 SkillCorner open-data matches
(A-League 2024/25), so scoring one of those matches is in-sample; the
held-out versions are in scripts/16_moments.py. On other SkillCorner matches
the constants apply as they are, with the caveat that "typical" then means a
typical A-League defense.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from . import data as D
from . import defense as DF
from . import pitchcontrol as PC
from . import threat as T
from . import xg


@dataclass
class ScoredMatch:
    meta: D.MatchMeta
    possessions: pd.DataFrame
    frames: pd.DataFrame
    moments: pd.DataFrame


def match_clock(meta: D.MatchMeta, period: int, frame: int) -> str:
    """Tracking clock as minutes:seconds, counted from the start of the half
    (second half from 45:00)."""
    s = (frame - meta.periods[int(period)]["start_frame"]) / meta.fps
    return f"{45 * (int(period) - 1) + int(s // 60)}:{int(s % 60):02d}"


def ball_place(x: float, y: float, length: float = 105.0) -> str:
    """The ball's place in words (attacking frame, goal at +length/2)."""
    if x > length / 2 - 16.5 and abs(y) < 20.16:
        return "in the box"
    depth = "final third" if x > length / 6 else "middle third" if x > -length / 6 else "own third"
    return f"{depth}, {'centre' if abs(y) < 11 else 'left' if y > 0 else 'right'}"


def describe_moments(moments: pd.DataFrame, meta: D.MatchMeta) -> pd.DataFrame:
    """Add clock, team names and the ball's place to `critical_moments` rows
    of one match."""
    m = moments.copy()
    m["clock"] = [match_clock(meta, p, f) for p, f in zip(m["period"], m["frame"])]
    m["attacking_team"] = m["attacking_team_id"].map(meta.team_name)
    m["defending_team"] = [meta.away_name if t == meta.home_team_id else meta.home_name
                           for t in m["attacking_team_id"]]
    m["where"] = [ball_place(x, y, meta.pitch_length) for x, y in zip(m["ball_x"], m["ball_y"])]
    return m


def score_match(match_id: int, data_dir: str | Path = "data", top: Optional[int] = 10, step: int = 2,
                download: bool = True, model: DF.TwoPartModel = DF.OPEN_DATA_TWO_PART,
                typical: DF.TypicalCover = DF.OPEN_DATA_TYPICAL_COVER) -> ScoredMatch:
    """Load (and by default download) a SkillCorner open-data match and
    score every possession every `step` frames. Nearly all the time is
    pitch control: about 2.5 minutes per match at step=5 (two moments a
    second) and several times that at the default step=2 (five a second).
    `frames` stops at each possession's first shot."""
    md = D.download_open_match(match_id, data_dir) if download else Path(data_dir) / "matches" / str(match_id)
    meta = D.load_match_metadata(md, match_id)
    players, ball = D.normalize_direction(*D.load_tracking(md, match_id, meta), meta)
    players = D.add_velocity(players)
    vmax = PC.vmax_lookup(PC.vmax_table(D.compute_v95(players, meta), floors=PC.SKILLCORNER_VMAX_FLOORS), match_id)
    poss = T.team_possessions(D.load_events(md, match_id), meta)
    frames = T.match_threat(players, ball, poss, meta, vmax, step=step, phases=D.load_phases(md, match_id),
                            comparisons=T.Comparisons(values={"xg_here": xg.xg_from_here}, guard=True))
    f = DF.shot_frames(frames, poss, meta.fps)
    moments = describe_moments(DF.critical_moments(f, model, typical, top=top), meta)
    f["typical_cover"] = typical.predict(f)
    f["p_shot"] = model.predict(f)
    f["p_typical"] = model.predict(f, cover=f["typical_cover"].to_numpy())
    f["shots_prevented"] = DF.shots_prevented(model, typical, f, frame_dt=step / meta.fps)
    return ScoredMatch(meta, poss, f, moments)


MOMENT_COLUMNS = ["defending_team", "attacking_team", "clock", "period", "frame", "possession_id", "where", "phase",
                  "cover_xg_here", "typical_cover", "p_shot", "p_typical", "excess", "y"]


def moments_table(moments: pd.DataFrame) -> pd.DataFrame:
    """The readable columns of a moments list (y renamed shot_within_5s)."""
    cols = [c for c in MOMENT_COLUMNS if c in moments.columns]
    return moments[cols].rename(columns={"y": "shot_within_5s", "cover_xg_here": "cover"})


__all__ = ["ScoredMatch", "score_match", "describe_moments", "moments_table", "match_clock", "ball_place"]
