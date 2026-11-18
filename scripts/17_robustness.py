"""
Week 8: how big is the effect of cover, how firm is it, and is it a team
trait?

1. Horizons. The two-part model was fitted for a shot within 5 s. The same
   held-out test (leave one match out, match bootstrap) at 3 s and 10 s.
2. Size in shots. The model's shot chance in the final third with
   lower-quartile and upper-quartile cover for the situation, and what that
   difference adds up to over a match.
3. Team trait. Shots prevented against a typical defense per team, split
   into alternate matches: do the two halves agree?

Needs the outputs of script 06. Writes reports/w8_robustness.md,
data/derived/team_cover.csv and data/derived/robustness_horizons.csv. About
30 minutes.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsv import data as D, defense as DF, metrics as M  # noqa: E402

DATA_DIR = Path(os.environ.get("DSV_DATA_DIR", ROOT / "data"))
DERIVED, REPORTS = DATA_DIR / "derived", ROOT / "reports"
FPS, FRAME_DT = 10.0, 0.2
HORIZONS = (3.0, 5.0, 10.0)
COVER = "cover_xg_here"
FINAL_THIRD_X = 17.5
rng = np.random.default_rng(0)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s07 = _load("s07", ROOT / "scripts" / "07_validation.py")


def design(f, cover, phase_col="first_phase"):
    """Baseline of reports/w6_two_part.md: controls, ball features and the
    phase of play the possession started in (`first_phase`); with
    phase_col="phase", the phase of play at the moment itself, a stricter
    control."""
    ph = f[phase_col].fillna("none")
    parts = [DF.design(f, DF.FRAME_CONTROLS, None)]
    parts += [(ph == p).astype(float).to_numpy()[:, None] for p in sorted(ph.unique())[1:]]
    if cover:
        parts.append(DF.logit(f[COVER])[:, None])
    return np.column_stack(parts)


# --------------------------------------------------------------------------- #
# 1. Horizons
# --------------------------------------------------------------------------- #
def horizons(frames, poss):
    rows = []
    for h, phase_col in [(h, "first_phase") for h in HORIZONS] + [(5.0, "phase")]:
        f = DF.shot_frames(frames, poss, FPS, horizon_s=h).merge(
            poss[["match_id", "possession_id", "first_phase"]], on=["match_id", "possession_id"], how="left")
        y = f["y"].to_numpy()
        p0 = s07.lomo(f, design(f, False, phase_col), y)
        p1 = s07.lomo(f, design(f, True, phase_col), y)
        b = s07.boot_diff(f, y, p1, p0, with_auc=False)
        coef = M.fit_logistic(design(f, True, phase_col), y)[-1]
        rows.append(dict(horizon=h, phase_col=phase_col, n=len(f), rate=y.mean(), ll0=M.log_loss(y, p0),
                         ll1=M.log_loss(y, p1), auc0=M.auc(y, p0), auc1=M.auc(y, p1), coef=coef, **b))
        print(f"  horizon {h:.0f} s ({phase_col}): {b['dll']:+.4f} [{b['dll_lo']:+.4f}, {b['dll_hi']:+.4f}]",
              flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 2. Size in shots
# --------------------------------------------------------------------------- #
def effect_size(f):
    """Shot chance in the final third with the cover a lower-quartile and an
    upper-quartile defense holds for the situation (quartiles of logit cover
    minus logit typical cover, final-third frames)."""
    model, typical = DF.fit_two_part(f, f["y"], cover_col=COVER), DF.fit_typical_cover(f, cover_col=COVER)
    ft = f[f["ball_x"] > FINAL_THIRD_X]
    zt = DF.logit(typical.predict(ft))
    resid = DF.logit(ft[COVER]) - zt
    q25, q75 = np.percentile(resid, [25, 75])
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    p_lo, p_hi = model.predict(ft, cover=sig(zt + q25)), model.predict(ft, cover=sig(zt + q75))
    n_tm = 2 * f["match_id"].nunique()
    typ_cover = float(np.median(typical.predict(ft)))
    # actual against typical cover over all moments, logit scale: zero on average by construction, so any
    # offset in shots prevented comes from the spread around typical, not from a biased "typical"
    gap_all = DF.logit(f[COVER]) - DF.logit(typical.predict(f))
    return dict(coef=model.cover_effect, odds=float(np.exp(model.cover_effect)), n=len(ft),
                gap_mean=float(gap_all.mean()), gap_sd=float(gap_all.std()),
                cover_lo=float(sig(DF.logit(typ_cover) + q25)), cover_hi=float(sig(DF.logit(typ_cover) + q75)),
                p_lo=float(p_lo.mean()), p_hi=float(p_hi.mean()), p_obs=float(ft["y"].mean()),
                shots_per_match=float((p_lo - p_hi).sum() * FRAME_DT / 5.0 / n_tm),
                shots_obs_per_match=None)


# --------------------------------------------------------------------------- #
# 3. Team trait
# --------------------------------------------------------------------------- #
def team_trait(f, metas):
    """Leave-one-match-out shots prevented per defended possession, by team;
    agreement between a team's alternate matches."""
    parts = []
    for mid in f["match_id"].unique():
        tr, te = f[f["match_id"] != mid], f[f["match_id"] == mid]
        model, typical = DF.fit_two_part(tr, tr["y"], cover_col=COVER), DF.fit_typical_cover(tr, cover_col=COVER)
        parts.append(te[["match_id", "possession_id", "attacking_team_id"]].assign(
            prevented=DF.shots_prevented(model, typical, te, frame_dt=FRAME_DT)))
    d = pd.concat(parts, ignore_index=True)
    meta = d["match_id"].map(metas)
    d["team"] = [m.away_name if t == m.home_team_id else m.home_name for m, t in zip(meta, d["attacking_team_id"])]
    tm = d.groupby(["team", "match_id"]).agg(prevented=("prevented", "sum"),
                                             possessions=("possession_id", "nunique")).reset_index()
    tm["per100"] = 100 * tm["prevented"] / tm["possessions"]
    tm["half"] = tm.sort_values("match_id").groupby("team").cumcount() % 2
    teams = tm.groupby("team").agg(matches=("match_id", "size"), prevented=("prevented", "sum"),
                                   possessions=("possessions", "sum")).reset_index()
    teams["per_match"] = teams["prevented"] / teams["matches"]
    teams["per100"] = 100 * teams["prevented"] / teams["possessions"]
    h = tm.groupby(["team", "half"])[["prevented", "possessions"]].sum()
    h = (100 * h["prevented"] / h["possessions"]).unstack().dropna()
    r = float(h[0].corr(h[1]))
    idx = rng.integers(0, len(h), (4000, len(h)))
    bs = np.array([np.corrcoef(h[0].to_numpy()[i], h[1].to_numpy()[i])[0, 1] for i in idx])
    bs = bs[np.isfinite(bs)]
    # how much of the spread between team-matches is the team: variance of
    # team means against what shuffling team labels gives
    multi = tm[tm["team"].isin(h.index)]
    obs = multi.groupby("team")["per100"].mean().var()
    lab = multi["team"].to_numpy()
    perm = np.array([multi["per100"].groupby(rng.permutation(lab)).mean().var() for _ in range(4000)])
    return teams.sort_values("per100", ascending=False), tm, dict(
        n=len(h), r=r, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
        p_perm=float((perm >= obs).mean()), sd_tm=float(tm["prevented"].std()),
        min_tm=float(tm["prevented"].min()), max_tm=float(tm["prevented"].max()),
        mean_tm=float(tm["prevented"].mean()), n_tm=len(tm))


def main():
    t0 = time.perf_counter()
    frames, poss = s07.load_frames(), pd.read_csv(DERIVED / "threat_possessions.csv")
    f = DF.shot_frames(frames, poss, FPS)
    metas = {m: D.load_match_metadata(DATA_DIR / "matches" / str(m), m) for m in f["match_id"].unique()}
    es = effect_size(f)
    es["shots_obs_per_match"] = float(poss["n_shots"].sum() / (2 * poss["match_id"].nunique()))
    print("effect size", es, flush=True)
    teams, tm, trait = team_trait(f, metas)
    teams.to_csv(DERIVED / "team_cover.csv", index=False)
    print("team trait", trait, f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    hz = horizons(frames, poss)
    hz.to_csv(DERIVED / "robustness_horizons.csv", index=False)
    write_report(hz, es, teams, trait)
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


def write_report(hz, es, teams, trait):
    L = []
    w = L.append
    w("# How big, how firm, whose trait\n")
    w("Three follow-ups to the two-part model ([w6_two_part.md](w6_two_part.md)), all on the xG-from-here "
      "cover (`scripts/17_robustness.py`).\n")
    w("## 1. Other horizons\n")
    w("The model was built for a shot within 5 s. The same held-out test (leave one match out, 95% match "
      "bootstrap; baseline: ball situation, time in possession, defenders goal-side, phase) with the window "
      "shortened and lengthened. Negative differences mean cover helps.\n")
    w("| shot within | phase control | frames (rate) | log loss without → with cover | difference [95%] | "
      "AUC without → with | cover coefficient |")
    w("|---|---|---|---|---|---|---|")
    label = {"first_phase": "phase the possession started in", "phase": "phase at the moment itself"}
    for _, r in hz.iterrows():
        w(f"| {r['horizon']:.0f} s | {label[r['phase_col']]} | {r['n']:,} ({r['rate']:.1%}) | "
          f"{r['ll0']:.4f} → {r['ll1']:.4f} | {r['dll']:+.4f} [{r['dll_lo']:+.4f}, {r['dll_hi']:+.4f}] | "
          f"{r['auc0']:.3f} → {r['auc1']:.3f} | {r['coef']:+.2f} |")
    main, strict = hz[hz["phase_col"] == "first_phase"], hz[hz["phase_col"] == "phase"].iloc[0]
    held = [f"{r['horizon']:.0f} s" for _, r in main.iterrows() if r["dll_hi"] < 0]
    w(f"\nWith the published baseline the interval excludes zero at "
      f"{', '.join(held) if held else 'no horizon'}" + (" (all three)" if len(held) == len(main) else "") + ".\n")
    five = main[main["horizon"] == 5.0].iloc[0]
    w("**A stricter control.** The published baseline knows the phase of play the possession started in. "
      "SkillCorner also labels the phase at every moment (create, finish, quick break, ...), which already "
      "describes how set the defense is. With that as the control instead, cover's contribution at 5 s goes "
      f"from {five['dll']:+.4f} to {strict['dll']:+.4f} [{strict['dll_lo']:+.4f}, {strict['dll_hi']:+.4f}]: "
      + ("smaller, and still clear of zero. Part of what cover measures is what the phase label already says; "
         "the rest is new." if strict["dll_hi"] < 0 and strict["dll"] > five["dll"] else
         "no longer clear of zero: what cover measures is largely what the phase label already says."
         if strict["dll_hi"] >= 0 else "at least as large.") + "\n")
    w("## 2. The size of the effect, in shots\n")
    w(f"The fitted coefficient ({es['coef']:+.2f} per unit of logit cover, odds × {es['odds']:.2f}) is hard to "
      f"picture. In the final third ({es['n']:,} moments), take the cover a typical defense holds for each "
      "situation and shift it to the lower and to the upper quartile of what defenses actually held relative to "
      f"typical (at the median situation: {es['cover_lo']:.0%} against {es['cover_hi']:.0%} of the reachable "
      "danger covered):\n")
    w("| defense | chance of a shot in the next 5 s, final third |")
    w("|---|---|")
    w(f"| lower-quartile cover | {es['p_lo']:.1%} |")
    w(f"| upper-quartile cover | {es['p_hi']:.1%} |")
    w(f"| observed, all defenses | {es['p_obs']:.1%} |")
    w(f"\nSummed over a match, a defense that held upper-quartile instead of lower-quartile cover whenever the "
      f"ball was in its final third would be expected to concede about **{es['shots_per_match']:.1f} fewer "
      f"shots per match** (teams concede {es['shots_obs_per_match']:.1f} on average here). Read it as a "
      "ceiling: the quartiles are of single moments, and no team sits at the upper quartile at every moment "
      f"(between whole team-matches the spread is far smaller, standard deviation {trait['sd_tm']:.1f} shots, "
      "section 3). It is also what the model's association implies, not an experiment: defenses with more "
      "cover may differ in other ways.\n")
    w("## 3. Is cover a team trait?\n")
    w("Shots prevented against a typical defense in the same situations, model fitted without the match "
      f"(`data/derived/team_cover.csv`). Across the {trait['n_tm']} team-matches it ranges from "
      f"{trait['min_tm']:+.1f} to {trait['max_tm']:+.1f} shots (standard deviation {trait['sd_tm']:.1f}).\n")
    w(f"**Zero is not the average.** The average team-match is {trait['mean_tm']:+.2f} shots. \"Typical\" is "
      "the cover a defense holds on average for the situation, and the gap between actual and typical cover "
      f"does average zero ({es['gap_mean']:+.3f} on the logit scale, standard deviation {es['gap_sd']:.2f}). "
      "But in the model a lapse below typical costs more shots than the same surplus above it saves, so a "
      "defense that swings around typical, as every real one does, concedes more than one holding exactly "
      "typical cover at every moment. Compare a team with the average, not with zero.\n")
    w("| defending team | matches | shots prevented per match | against the average team-match | per 100 "
      "possessions defended |")
    w("|---|---|---|---|---|")
    for _, r in teams.iterrows():
        w(f"| {r['team']} | {r['matches']} | {r['per_match']:+.2f} | {r['per_match'] - trait['mean_tm']:+.2f} | "
          f"{r['per100']:+.2f} |")
    stable = trait["lo"] > 0 or trait["p_perm"] < 0.05
    w(f"\nSplitting each team's matches into alternate halves ({trait['n']} teams with at least two matches), "
      f"the two halves correlate {trait['r']:+.2f} [{trait['lo']:+.2f}, {trait['hi']:+.2f}] across teams. "
      f"Shuffling team labels across team-matches gives a spread of team means at least as large as the "
      f"observed one {trait['p_perm']:.0%} of the time. "
      + ("So part of the difference between teams is a trait of the team, not of the match."
         if stable else
         "So with one to seven matches per team, a team's cover against typical cannot be told apart from "
         "match-to-match variation (opponent, game state): the table describes these matches, it does not rank "
         "the teams.") + "\n")
    (REPORTS / "w8_robustness.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
