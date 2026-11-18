"""
Week 8: critical moments, a match report an analyst can use.

Cover predicts shots at the moment of greatest danger, not on average
(reports/w6_two_part.md). So for each match and each defense this lists the
moments where the defense left the most open compared with a typical defense
in the same situation (`dsv.defense.critical_moments`): the frame of each
possession where

    excess = P(shot in 5 s | ball, actual cover) - P(shot in 5 s | ball, typical cover)

is greatest, the ten largest per defense. The models are fitted without the
match being listed.

Check: at the listed moments, do shots follow as often as the model with the
actual cover says, and more often than a typical defense would concede?

Needs the outputs of script 06. Writes data/derived/critical_moments.csv,
reports/w8_moments.md and figs/w8_moments.png. About 4 minutes.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsv import data as D, defense as DF, metrics as M, pitchcontrol as PC, threat as T, viz as VZ  # noqa: E402
from dsv.score import describe_moments  # noqa: E402

DATA_DIR = Path(os.environ.get("DSV_DATA_DIR", ROOT / "data"))
DERIVED, REPORTS, FIGS = DATA_DIR / "derived", ROOT / "reports", ROOT / "figs"
FPS, TOP, FOCAL = 10.0, 10, 1925299
rng = np.random.default_rng(0)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s06 = _load("s06", ROOT / "scripts" / "06_threat.py")
s07 = _load("s07", ROOT / "scripts" / "07_validation.py")


def moments_lomo(f, poss, metas):
    parts = []
    for mid in f["match_id"].unique():
        tr, te = f[f["match_id"] != mid], f[f["match_id"] == mid]
        model = DF.fit_two_part(tr, tr["y"], cover_col="cover_xg_here")
        typical = DF.fit_typical_cover(tr, cover_col="cover_xg_here")
        # the yardstick: the same model without cover, calibrated to what follows from the ball's situation
        ball = M.fit_logistic(DF.design(tr, DF.FRAME_CONTROLS, None), tr["y"].to_numpy(float))
        te = te.assign(p_ball=M.predict_logistic(ball, DF.design(te, DF.FRAME_CONTROLS, None)))
        parts.append(DF.critical_moments(te, model, typical, top=None))
    m = pd.concat(parts, ignore_index=True)
    m["rank"] = m.groupby(["match_id", "attacking_team_id"])["excess"].rank(ascending=False, method="first").astype(int)
    m = m.merge(poss[["match_id", "possession_id", "shot", "goal"]], on=["match_id", "possession_id"], how="left")
    m = pd.concat([describe_moments(g, metas[mid]) for mid, g in m.groupby("match_id")], ignore_index=True)
    return m


def boot(sub, cols, n=2000):
    """Match-bootstrap means of several columns (same resamples)."""
    per = sub.groupby("match_id")[list(cols)].sum()
    size = sub.groupby("match_id").size().to_numpy()
    idx = rng.integers(0, len(per), (n, len(per)))
    return {c: per[c].to_numpy()[idx].sum(1) / size[idx].sum(1) for c in cols}


def check(m):
    """Realized shots at the moments against what the ball's situation alone
    predicts (held out), and the two-part model's two figures."""
    m = m.assign(gap=m["y"] - m["p_ball"])
    rows = []
    for label, s in (("ranks 1 to 3", m[m["rank"] <= 3]), ("ranks 4 to 10", m[m["rank"].between(4, TOP)]),
                     ("all listed (1 to 10)", m[m["rank"] <= TOP]), ("every other possession", m[m["rank"] > TOP])):
        b = boot(s, ["y", "gap"])
        rows.append(dict(group=label, n=len(s), p_ball=s["p_ball"].mean(), p_typical=s["p_typical"].mean(),
                         p_shot=s["p_shot"].mean(),
                         y=s["y"].mean(), y_lo=np.percentile(b["y"], 2.5), y_hi=np.percentile(b["y"], 97.5),
                         gap=s["gap"].mean(), gap_lo=np.percentile(b["gap"], 2.5), gap_hi=np.percentile(b["gap"], 97.5),
                         poss_shot=s["shot"].astype(bool).mean()))
    return pd.DataFrame(rows)


def figure(m, metas):
    """The three largest moments of the focal match."""
    top = m[m["match_id"] == FOCAL].sort_values("excess", ascending=False).head(3)
    meta, players, ball, _, _ = s06.load(FOCAL)
    vt = PC.vmax_table(pd.read_csv(DERIVED / "v95_by_player_half.csv"))
    fx = T._Frames(players, ball, meta, PC.vmax_lookup(vt, FOCAL), T.ThreatModel().params)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for ax, (_, r) in zip(axes, top.iterrows()):
        st = fx.state(int(r["frame"]))
        VZ.draw_pitch(ax, meta.pitch_length, meta.pitch_width)
        VZ.plot_players(ax, st, arrows=True)
        ax.set_title(f"{r['clock']}  {r['defending_team']} defending\ncover {r['cover_xg_here']:.0%} "
                     f"(typical {r['typical_cover']:.0%}), shot chance {r['p_shot']:.0%} (typical "
                     f"{r['p_typical']:.0%})" + ("; shot followed" if r["y"] else ""), fontsize=9)
    fig.suptitle(f"{meta.home_name} (red) v {meta.away_name} (blue): the three moments where a defense left the "
                 "most open; hollow: position extrapolated by SkillCorner", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "w8_moments.png", dpi=150)
    plt.close(fig)


def main():
    frames, poss = s07.load_frames(), pd.read_csv(DERIVED / "threat_possessions.csv")
    f = DF.shot_frames(frames, poss, FPS)
    metas = {m: D.load_match_metadata(DATA_DIR / "matches" / str(m), m) for m in f["match_id"].unique()}
    m = moments_lomo(f, poss, metas)
    keep = ["match_id", "defending_team", "attacking_team", "rank", "possession_id", "period", "frame", "clock",
            "where", "ball_x", "ball_y", "phase", "cover_xg_here", "typical_cover", "p_shot", "p_typical", "excess",
            "y", "shot", "goal"]
    listed = m[m["rank"] <= TOP].sort_values(["match_id", "defending_team", "rank"])
    listed[keep].rename(columns={"y": "shot_within_5s", "shot": "possession_shot", "goal": "possession_goal",
                                 "cover_xg_here": "cover"}).to_csv(DERIVED / "critical_moments.csv", index=False)
    chk = check(m)
    figure(m, metas)
    write_report(m, listed, chk, metas)
    print(chk.to_string(), flush=True)


def write_report(m, listed, chk, metas):
    L = []
    w = L.append
    w("# Critical moments\n")
    w("Cover predicts shots at the moment of greatest danger, not on average "
      "([w6_two_part.md](w6_two_part.md)). This turns that into a list an analyst can open before the video: "
      "for each match and each defense, the moments where the defense left the most open compared with a typical "
      "defense in the same situation (`dsv.defense.critical_moments`, `scripts/16_moments.py`).\n")
    w("For every moment (five a second) the two-part model gives the chance of a shot in the next 5 s with the "
      "cover the defense actually held, and with the cover a typical defense holds when the ball is there. "
      "**Excess** is the difference. Each possession contributes its moment of greatest excess, and the "
      f"{TOP} largest per defense are listed. Both models are fitted without the match being listed.\n")
    w("## Do shots follow?\n")
    w(f"{len(m):,} possessions in 20 matches; {len(listed)} listed moments.\n")
    w("The yardstick is the same model without cover, fitted on the other 19 matches: what usually follows "
      "from the ball's situation, whatever the defense did.\n")
    w("| moments | n | shot chance from the ball's situation alone | two-part model, typical cover | two-part "
      "model, actual cover | shot within 5 s, observed [95%] | observed minus ball alone [95%] | possession ended "
      "with a shot |")
    w("|---|---|---|---|---|---|---|---|")
    for _, r in chk.iterrows():
        w(f"| {r['group']} | {r['n']:,} | {r['p_ball']:.1%} | {r['p_typical']:.1%} | {r['p_shot']:.1%} | "
          f"{r['y']:.1%} [{r['y_lo']:.1%}, {r['y_hi']:.1%}] | {100 * r['gap']:+.1f} [{100 * r['gap_lo']:+.1f}, "
          f"{100 * r['gap_hi']:+.1f}] pts | {r['poss_shot']:.0%} |")
    a = chk[chk["group"].str.startswith("all listed")].iloc[0]
    verdict = ("more often than the ball's situation alone predicts, in the direction the model with the actual "
               "cover says" if a["gap_lo"] > 0 else
               "not clearly more often than the ball's situation alone predicts once the match bootstrap is taken "
               "into account")
    w(f"\nAt the listed moments the ball's situation alone predicts a shot within 5 s {a['p_ball']:.1%} of the "
      f"time; the model with the actual cover says {a['p_shot']:.1%}; shots followed {a['y']:.1%} of the time "
      f"({100 * a['gap']:+.1f} points [{100 * a['gap_lo']:+.1f}, {100 * a['gap_hi']:+.1f}]): {verdict}.\n")
    w("- The actual-cover figure runs high. The moments are chosen where the model's two figures differ most, "
      "which is also where any error in the model is largest; the observed rate is the honest one.")
    w("- The typical-cover figure runs low as a yardstick. It is the model's answer for a defense holding "
      "exactly the typical cover; real defenses swing around it, and a swing below typical costs more shots than "
      "a swing above saves, so the average outcome is above it. That is why the comparison is with the ball-only "
      "model.\n")
    meta = metas[FOCAL]
    w(f"## Example: {meta.home_name} v {meta.away_name}\n")
    w("![moments](../figs/w8_moments.png)\n")
    for team in (meta.home_name, meta.away_name):
        s = listed[(listed["match_id"] == FOCAL) & (listed["defending_team"] == team)]
        w(f"**{team} defending**\n")
        w("| # | clock | ball | phase | cover (typical) | shot chance (typical) | excess | what followed |")
        w("|---|---|---|---|---|---|---|---|")
        for _, r in s.iterrows():
            after = ("shot within 5 s" if r["y"] else "shot later in the possession" if bool(r["shot"]) else "no shot")
            after += ", goal" if bool(r["goal"]) else ""
            w(f"| {r['rank']} | {r['clock']} | {r['where']} | {r['phase'] if isinstance(r['phase'], str) else 'none'} | "
              f"{r['cover_xg_here']:.0%} ({r['typical_cover']:.0%}) | {r['p_shot']:.1%} ({r['p_typical']:.1%}) | "
              f"{100 * r['excess']:+.1f} pts | {after} |")
        w("")
    w("All 20 matches: `data/derived/critical_moments.csv` (one row per listed moment, with the frame number "
      "to find it in the tracking or the video).\n")
    w("## Limits\n")
    w("- A listed moment says the defense covered less of the danger than is typical there, not who was at "
      "fault or whether a better option existed.")
    w("- The clock is the tracking clock from the start of each half; SkillCorner positions off camera are "
      "extrapolated, so check the moment on video before drawing conclusions.")
    (REPORTS / "w8_moments.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
