"""
Week 8: what does a press win?

The pressing grade of script 12 counts only danger conceded, so a high press
scores near zero: its point, winning the ball for your own attack, is not in
it. Here every press is followed in both directions with realized outcomes:
within 15 s of the decision to press,

    conceded: did the team in possession shoot?
    created:  did the pressing team shoot?

each against what is typical from the same situation (all moments of the
other 19 matches, pressed or not; the same situation features as script 12).

    shots prevented = expected conceded - conceded
    shots created   = created - expected created
    net             = prevented + created        (shots per 100 presses)

Realized shots are noisier than the model values of script 12 but assume
nothing; the two should agree in sign where both apply.

Needs the outputs of scripts 06 and 12. Writes data/derived/press_payoff.csv,
reports/w8_press_payoff.md and figs/w8_press_payoff.png. About 20 minutes
(120 leave-one-match-out fits).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsv import counterfactual as CF, defense as DF, metrics as M  # noqa: E402

DATA_DIR = Path(os.environ.get("DSV_DATA_DIR", ROOT / "data"))
DERIVED, REPORTS, FIGS = DATA_DIR / "derived", ROOT / "reports", ROOT / "figs"
FPS = 10.0
HORIZON_S, SENSITIVITY_S = 15.0, (10.0, 20.0)
REGAIN_S = 5.0
ZONES = ["high (opponent's third)", "middle third", "own third"]
OUTCOMES = ["beaten", "stopped danger", "reduced danger", "forced backward", "no flagged outcome"]
PARTS = ("prevented", "created", "net")
rng = np.random.default_rng(0)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s07 = _load("s07", ROOT / "scripts" / "07_validation.py")


def situation(f):
    """The situation features of script 12: controls, ball features, logit
    cover and phase of play."""
    phases = sorted(f["phase"].fillna("none").unique())
    ph = np.column_stack([(f["phase"].fillna("none") == p).astype(float) for p in phases[1:]])
    return np.column_stack([DF.design(f, DF.FRAME_CONTROLS, "cover_xg_here"), ph])


def expected_at(f, X, y, rows, match_of_rows):
    """Leave-one-match-out expectation of y at the given frame rows."""
    out = np.full(len(rows), np.nan)
    fm = f["match_id"].to_numpy()
    for mid in np.unique(match_of_rows):
        sel = match_of_rows == mid
        coef = M.fit_logistic(X[fm != mid], y[fm != mid])
        out[sel] = M.predict_logistic(coef, X[rows[sel]])
    return out


def payoff(pr, f, X, shots, horizon_s):
    h = int(round(horizon_s * FPS))
    att = f["attacking_team_id"].to_numpy()
    y_con = CF.shots_within(f["match_id"], att, f["frame"], shots, h).astype(float)
    y_cre = CF.shots_within(f["match_id"], att, f["frame"], shots, h, by_opponent=True).astype(float)
    rows, mids = pr["row"].to_numpy(int), pr["match_id"].to_numpy()
    out = pd.DataFrame(index=pr.index)
    out["conceded"] = y_con[rows]
    out["created"] = y_cre[rows]
    out["exp_conceded"] = expected_at(f, X, y_con, rows, mids)
    out["exp_created"] = expected_at(f, X, y_cre, rows, mids)
    out["prevented"] = out["exp_conceded"] - out["conceded"]
    out["created_vs"] = out["created"] - out["exp_created"]
    out["net"] = out["prevented"] + out["created_vs"]
    return out, (y_con.mean(), y_cre.mean())


def regained(pr, poss):
    """The pressing team starts a possession of its own within REGAIN_S of
    the decision."""
    out = np.zeros(len(pr), bool)
    h = int(REGAIN_S * FPS)
    for (mid, tid), g in pr.groupby(["match_id", "team_id"]):
        st = np.sort(poss.loc[(poss["match_id"] == mid) & (poss["team_id"] == tid), "frame_start"].to_numpy())
        t = g["t_dec"].to_numpy()
        out[pr.index.get_indexer(g.index)] = np.searchsorted(st, t + h, side="right") > np.searchsorted(st, t, side="right")
    return out


def boot_mean(sub, col, n=2000):
    per = sub.groupby("match_id")[col].agg(["sum", "size"])
    idx = rng.integers(0, len(per), (n, len(per)))
    v = per["sum"].to_numpy()[idx].sum(1) / per["size"].to_numpy()[idx].sum(1)
    return sub[col].mean(), np.percentile(v, 2.5), np.percentile(v, 97.5)


COLS = {"prevented": "prevented", "created": "created_vs", "net": "net"}


def summary_by(pr, col, order):
    rows = []
    for g in order:
        s = pr[pr[col] == g]
        if len(s) < 20:
            continue
        r = dict(group=g, n=len(s), regained=s["regained"].mean(), conceded=s["conceded"].mean(),
                 created_raw=s["created"].mean(), model_value=s["value"].mean())
        for k, c in COLS.items():
            r[k], r[k + "_lo"], r[k + "_hi"] = boot_mean(s, c)
        rows.append(r)
    return pd.DataFrame(rows)


def figure(by_zone):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    yy = np.arange(len(by_zone))
    for k, off, col, lab in (("prevented", 0.27, "#2c7fb8", "shots prevented"),
                             ("created", 0.0, "#2a9d55", "shots created"), ("net", -0.27, "#333333", "net")):
        ax.barh(yy + off, 100 * by_zone[k], 0.25, color=col, label=lab)
        ax.errorbar(100 * by_zone[k], yy + off, fmt="none", color="k", lw=0.7,
                    xerr=[100 * (by_zone[k] - by_zone[k + "_lo"]), 100 * (by_zone[k + "_hi"] - by_zone[k])])
    ax.set_yticks(yy, [f"{g} (n={n:,})" for g, n in zip(by_zone["group"], by_zone["n"])])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(f"shots per 100 presses within {HORIZON_S:.0f} s, vs typical play")
    ax.set_title("What a press prevents and what it wins, by where the ball was", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGS / "w8_press_payoff.png", dpi=150)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    frames, poss = s07.load_frames(), pd.read_csv(DERIVED / "threat_possessions.csv")
    shots = pd.read_csv(DERIVED / "skillcorner_shots_xg.csv")[["match_id", "team_id", "frame"]]
    f = DF.shot_frames(frames, poss, FPS)
    X = situation(f)
    pr = pd.read_csv(DERIVED / "press_values.csv")
    pr = pr.merge(f.reset_index()[["match_id", "possession_id", "frame", "index"]].rename(
        columns={"frame": "t_dec", "index": "row"}), on=["match_id", "possession_id", "t_dec"], how="inner")
    pr["regained"] = regained(pr, poss)
    res, base = payoff(pr, f, X, shots, HORIZON_S)
    pr = pd.concat([pr, res], axis=1)
    print(f"{len(pr):,} presses, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    sens = {}
    for hs in SENSITIVITY_S:
        r, _ = payoff(pr[["row", "match_id"]], f, X, shots, hs)
        d = pd.concat([pr[["match_id", "zone", "value", "regained"]], r], axis=1)
        sens[hs] = summary_by(d, "zone", ZONES)
        print(f"  horizon {hs:.0f} s done, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    keep = ["match_id", "event_id", "player_id", "team_id", "team", "subtype", "outcome", "zone", "t_dec", "value",
            "regained", "conceded", "created", "exp_conceded", "exp_created", "prevented", "created_vs", "net"]
    pr[keep].to_csv(DERIVED / "press_payoff.csv", index=False)
    by_zone = summary_by(pr, "zone", ZONES)
    by_sub = summary_by(pr, "subtype", sorted(pr["subtype"].dropna().unique()))
    by_out = summary_by(pr, "outcome", OUTCOMES)
    figure(by_zone)
    write_report(pr, base, by_zone, by_sub, by_out, sens)
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


def _table(w, t, label):
    w(f"| {label} | presses | ball regained within {REGAIN_S:.0f} s | shots prevented | shots created | net | "
      "script 12 grade (3 s, model) |")
    w("|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        cells = " | ".join(f"{100 * r[c]:+.2f} [{100 * r[c + '_lo']:+.2f}, {100 * r[c + '_hi']:+.2f}]" for c in PARTS)
        w(f"| {r['group']} | {r['n']:,} | {r['regained']:.0%} | {cells} | {100 * r['model_value']:+.2f} |")


def write_report(pr, base, by_zone, by_sub, by_out, sens):
    L = []
    w = L.append
    H = f"{HORIZON_S:.0f}"
    w("# What does a press win?\n")
    w("The pressing grade in [w7_pressing.md](w7_pressing.md) counts only the danger a press concedes, so it "
      "cannot see the main point of a high press: winning the ball for your own attack. Here every press is "
      f"followed in both directions with realized outcomes. Within {H} s of the decision to press "
      "(`scripts/15_press_payoff.py`, `dsv.counterfactual.shots_within`):\n")
    w("- **Shots prevented**: how much less often the team in possession shot than is typical from the same "
      "situation.")
    w("- **Shots created**: how much more often the pressing team itself shot than is typical from the same "
      "situation.")
    w("- **Net**: the two together.\n")
    w("\"Typical\" is fitted on all moments of the other 19 matches, pressed or not, with the same situation "
      "features as the pressing grade (ball, cover, time in possession, defenders goal-side, phase). Units: shots "
      f"per 100 presses; intervals: 95% match bootstrap. Across all moments, the team in possession shoots within "
      f"{H} s {base[0]:.1%} of the time and the defending team {base[1]:.1%}.\n")
    m = {k: boot_mean(pr, c) for k, c in COLS.items()}
    ci = lambda k: f"{100 * m[k][0]:+.2f} [{100 * m[k][1]:+.2f}, {100 * m[k][2]:+.2f}]"  # noqa: E731
    w(f"**{len(pr):,} presses.** Shots prevented {ci('prevented')}, shots created {ci('created')}, net "
      f"{ci('net')} per 100. The pressing team had the ball again within {REGAIN_S:.0f} s after "
      f"{pr['regained'].mean():.0%} of presses; it shot within {H} s after {pr['created'].mean():.2%}, and the "
      f"team in possession after {pr['conceded'].mean():.2%}.\n")
    w("## By where the ball was\n")
    _table(w, by_zone, "ball at the decision")
    w("\n![press payoff](../figs/w8_press_payoff.png)\n")
    hi, own = by_zone[by_zone["group"] == ZONES[0]].iloc[0], by_zone[by_zone["group"] == ZONES[2]].iloc[0]
    fmt = lambda r, k: f"{100 * r[k]:+.2f} [{100 * r[k + '_lo']:+.2f}, {100 * r[k + '_hi']:+.2f}]"  # noqa: E731
    firm = all(t[t["group"] == ZONES[0]].iloc[0]["created_lo"] > 0 for t in sens.values())
    w(f"**High presses.** Pressing in the opponent's third wins {fmt(hi, 'created')} shots per 100 presses for "
      "the pressing team beyond what is typical there"
      + (", an interval that excludes zero" if hi["created_lo"] > 0 else ", an interval that includes zero")
      + (" at every horizon tried" if firm else f" at {H} s but not at every horizon tried (below)"
         if hi["created_lo"] > 0 else "")
      + f". Against that, shots prevented are {fmt(hi, 'prevented')} (negative: the team in possession shot more "
      f"often than typical), so the net is {fmt(hi, 'net')}: "
      + ("a gain." if hi["net_lo"] > 0 else "a loss." if hi["net_hi"] < 0 else
         "in 20 matches the two cannot be told apart from breaking even.")
      + (f" Whatever a high press wins in shots is small: about one extra shot per {1 / hi['created']:,.0f} "
         "presses." if hi["created"] > 0 else "") + "\n")
    w(f"**Own third.** Net {fmt(own, 'net')}, nearly all of it shots conceded. The realized count agrees with "
      "the model grade of the pressing report in sign and is larger (15 s of realized shots against a model "
      "value 3 s after the decision).\n")
    w("Where no press in a group was followed by a shot for the pressing team, \"shots created\" is just minus "
      "the expectation and its interval is narrow for that reason, not because the estimate is precise.\n")
    w("## By type and by SkillCorner's outcome flag\n")
    _table(w, by_sub, "SkillCorner subtype")
    w("")
    _table(w, by_out, "SkillCorner outcome")
    w("\n## Other horizons\n")
    w("| horizon | ball at the decision | shots prevented | shots created | net |")
    w("|---|---|---|---|---|")
    for hs, t in sens.items():
        for _, r in t.iterrows():
            cells = " | ".join(f"{100 * r[c]:+.2f} [{100 * r[c + '_lo']:+.2f}, {100 * r[c + '_hi']:+.2f}]"
                               for c in PARTS)
            w(f"| {hs:.0f} s | {r['group']} | {cells} |")
    w("\n## Limits\n")
    w("- Realized shots are rare, so the intervals are wide; read zones and types, not single presses or "
      "players.")
    w("- As in the pressing grade, defenders choose when to press, so the comparison with typical play is not "
      "randomized.")
    w("- A shot is the only currency: territory gained or a tired opponent are not counted.")
    (REPORTS / "w8_press_payoff.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
