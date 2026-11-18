"""Command line: `python -m dsv score <match_id>`."""
from __future__ import annotations

import argparse
from pathlib import Path

from .defense import OPEN_DATA_MEAN_SHOTS_PREVENTED
from .score import moments_table, score_match


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dsv", description="Defensive cover on SkillCorner tracking.")
    sub = ap.add_subparsers(dest="command", required=True)
    sc = sub.add_parser("score", help="score a SkillCorner open-data match and list its critical moments")
    sc.add_argument("match_id", type=int)
    sc.add_argument("--data", default="data", help="where matches are stored or downloaded to (default: data)")
    sc.add_argument("--out", default=None, help="directory for <match>_frames.csv and <match>_moments.csv")
    sc.add_argument("--top", type=int, default=10, help="moments listed per defense (default: 10)")
    sc.add_argument("--step", type=int, default=2,
                    help="score every N-th tracking frame (default 2: five moments a second; 5 is faster, two a second)")
    sc.add_argument("--no-download", action="store_true", help="fail instead of downloading a missing match")
    a = ap.parse_args(argv)

    s = score_match(a.match_id, a.data, top=a.top, step=a.step, download=not a.no_download)
    meta, t = s.meta, moments_table(s.moments)
    print(f"{meta.home_name} v {meta.away_name}: {len(s.possessions)} possessions, {len(s.frames):,} moments scored")
    home = s.frames["attacking_home"].to_numpy(bool)
    for team, defended in ((meta.home_name, ~home), (meta.away_name, home)):
        print(f"\n{team} defending: {s.frames.loc[defended, 'shots_prevented'].sum():+.2f} shots prevented "
              f"against a typical defense (open-data average team-match: {OPEN_DATA_MEAN_SHOTS_PREVENTED:+.2f})")
        m = t[t["defending_team"] == team]
        for i, r in enumerate(m.itertuples(), 1):
            print(f"  {i:>2}. {r.clock:>6}  {r.where:<22} cover {r.cover:.0%} (typical {r.typical_cover:.0%})  "
                  f"shot chance {r.p_shot:.0%} (typical {r.p_typical:.0%})"
                  + ("  -> shot within 5 s" if r.shot_within_5s else ""))
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        s.frames.to_csv(out / f"{a.match_id}_frames.csv", index=False)
        t.to_csv(out / f"{a.match_id}_moments.csv", index=False)
        print(f"\nwrote {out / f'{a.match_id}_frames.csv'} and {out / f'{a.match_id}_moments.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
