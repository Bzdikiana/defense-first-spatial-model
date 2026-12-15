"""
An xG model fitted on the SkillCorner open-data shots alone.

The Analytics Cup allows only the SkillCorner data provided for the event, so
the model is fitted on the competition's own shots (penalties excluded), with
features from the tracking at the shot frame.

1. SkillCorner shots with features from tracking (distance, angle, header,
   the share of the goal mouth the outfield opponents cover, keeper
   position, nearest opponent).
2. Leave-one-match-out comparison of a geometry-only model and the full
   model at three ridge strengths; the best on held-out log loss is kept.
3. Final fit on all shots; per-shot xG (in-sample and held-out by match),
   calibration and a split by how many nearby opponents are extrapolated.
4. Where keepers stand: the defending keeper's depth along the line from
   the goal centre to the ball, by the ball's distance (one moment per second
   of every possession; cached in data/derived/keeper_depth.csv). Its bin
   medians are dsv.xg.TYPICAL_KEEPER_DEPTH, the reference for the guarded
   danger map.
   When the goal is not guarded: the model's xG for constructed moments
   (empty net, keeper rounded, keeper rushing out, blockers on the line),
   the values the guarded danger map uses (dsv.xg.xg_guarded).
5. An open-goal geometry: the largest gap the keeper and the blockers
   leave, tested as a feature and as a physical floor on xG and not kept
   where the data speak; used only where the keeper is not guarding, as a
   physical assumption (dsv.xg.AIM_ERROR).

Saves data/derived/skillcorner_shots_xg.csv, data/derived/xg_model.json, a
report (reports/w3_xg.md) and a figure. Run from the repo root:
py scripts/04_xg.py
"""
from __future__ import annotations

import json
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
from dsv import data as D, metrics as M, xg  # noqa: E402

DATA_DIR = Path(os.environ.get("DSV_DATA_DIR", ROOT / "data"))
FIGS, REPORTS, DERIVED = ROOT / "figs", ROOT / "reports", DATA_DIR / "derived"
GEOMETRY = ["dist", "log_dist", "angle", "header"]
PENALTY_XG = 0.76        # the usual penalty conversion rate; penalties are not modelled
L2S = (1e-4, 1e-2, 1e-1)


def skillcorner_shots() -> pd.DataFrame:
    path = DERIVED / "skillcorner_shots.csv"
    if path.exists() and not os.environ.get("REBUILD"):
        return pd.read_csv(path)
    parts = []
    for mid in D.list_open_matches(DATA_DIR):
        md = DATA_DIR / "matches" / str(mid)
        meta = D.load_match_metadata(md, mid)
        pl, ball = D.normalize_direction(*D.load_tracking(md, mid, meta), meta)
        parts.append(xg.skillcorner_shots(D.load_events(md, mid), pl, ball, meta))
    sc = pd.concat(parts, ignore_index=True)
    sc.to_csv(path, index=False)
    return sc


def lomo_xg(ev, feats, l2):
    oof = np.zeros(len(ev))
    m = ev["match_id"].to_numpy()
    for mid in np.unique(m):
        tr, te = m != mid, m == mid
        oof[te] = xg.predict_xg(xg.fit_xg(ev[tr], feats, l2=l2), ev[te])
    return oof


def poisson_binomial_interval(p, q=(0.025, 0.975), n=20000, seed=0):
    """Interval for the number of goals if the xG values were exactly right."""
    rng = np.random.default_rng(seed)
    sims = (rng.random((n, len(p))) < np.asarray(p)[None]).sum(1)
    return np.quantile(sims, q)


# --------------------------------------------------------------------------- #
# The open-goal geometry (tested, not kept)
# --------------------------------------------------------------------------- #
GK_REACH, DEF_REACH = (1.0, 0.15, 3.0), (0.5, 0.05, 1.5)   # r0 + rate * distance, capped (metres)
N_AIM = 25


def best_margin(spot, opp, is_gk):
    """Angular margin (radians) of the best direction to shoot from `spot`
    (goal frame): half the largest gap the keeper and the outfield players
    leave in the goal mouth, or minus the depth of the shallowest covered
    direction if there is none. Each opponent ahead of the ball covers the
    directions passing within their reach, which grows with distance."""
    lo = np.arctan2(-xg.POST_Y - spot[1], max(-spot[0], 1e-6))
    hi = np.arctan2(xg.POST_Y - spot[1], max(-spot[0], 1e-6))
    psi = lo + (hi - lo) * (np.arange(N_AIM) + 0.5) / N_AIM
    margin = np.minimum(psi - lo, hi - psi)
    if len(opp):
        rx, ry = opp[:, 0] - spot[0], opp[:, 1] - spot[1]
        r = np.hypot(rx, ry)
        ahead = (rx * -spot[0] + ry * -spot[1] > 0) & (opp[:, 0] < 1.0)
        reach = np.where(is_gk, np.minimum(GK_REACH[0] + GK_REACH[1] * r, GK_REACH[2]),
                         np.minimum(DEF_REACH[0] + DEF_REACH[1] * r, DEF_REACH[2]))
        d = np.abs(psi[:, None] - np.arctan2(ry, rx)[None]) - np.arctan(reach / np.maximum(r, 1e-6))[None]
        margin = np.minimum(margin, np.where(ahead[None], d, np.inf).min(1))
    return float(margin.max())


def open_goal_test(ev, oof_kept, l2):
    """The margin as an extra feature (and in place of the keeper terms), and
    the physical floor: a shot is at least as likely to score as it is to
    land in the largest gap (aim error sigma), compared with what happened."""
    from scipy.special import erf
    m = np.array([best_margin(np.array([r.sx, r.sy]), np.array(json.loads(r.opp_xy), float).reshape(-1, 2),
                              np.array(json.loads(r.opp_gk), bool)) for r in ev.itertuples()])
    d = ev.assign(margin=m)
    y = d["goal"].astype(int).to_numpy()
    rows = []
    for name, feats in (("kept model", xg.FEATURES), ("kept model + margin", xg.FEATURES + ["margin"]),
                        ("margin in place of the keeper terms",
                         [f for f in xg.FEATURES if f not in ("gk_off_line", "gk_dist_goal")] + ["margin"])):
        p = oof_kept if name == "kept model" else lomo_xg(d, feats, l2)
        rows.append(dict(test=name, log_loss=M.log_loss(y, p), auc=M.auc(y, p)))
    floor = erf(np.maximum(m, 0) / (np.sqrt(2) * 0.12))
    bind = floor > oof_kept
    rows.append(dict(test="kept model with the floor (aim error 0.12 rad)",
                     log_loss=M.log_loss(y, np.maximum(oof_kept, floor)), auc=M.auc(y, np.maximum(oof_kept, floor))))
    return pd.DataFrame(rows), dict(n=int(bind.sum()), goals=int(y[bind].sum()), floor=float(floor[bind].sum()),
                                    model=float(oof_kept[bind].sum()))


KEEPER_BINS = [0, 6, 10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 120]


def keeper_depth_table() -> pd.DataFrame:
    """One row per second of every team possession: the ball's distance from
    the goal the defense guards, and the defending keeper's depth along the
    line from the goal centre to the ball and offset from it (goal frame)."""
    from dsv import pitchcontrol as PC, threat as T
    path = DERIVED / "keeper_depth.csv"
    if path.exists() and not os.environ.get("REBUILD"):
        return pd.read_csv(path)
    rows = []
    for mid in D.list_open_matches(DATA_DIR):
        md = DATA_DIR / "matches" / str(mid)
        meta = D.load_match_metadata(md, mid)
        pl, ball = D.normalize_direction(*D.load_tracking(md, mid, meta), meta)
        poss = T.team_possessions(D.load_events(md, mid), meta)
        fx = T._Frames(pl.assign(vx=0.0, vy=0.0), ball, meta, {}, PC.SKILLCORNER_OPEN_DATA)
        L = meta.pitch_length
        for _, q in poss.iterrows():
            sgn = 1.0 if q["attacking_home"] else -1.0
            for f in range(int(q["frame_start"]), int(q["frame_end"]) + 1, 10):
                if not fx.has(f) or not np.isfinite(fx.ball.loc[f]).all():
                    continue
                st = fx.state(f)
                gk = (st.is_home != q["attacking_home"]) & st.is_gk
                if not gk.any():
                    continue
                k, b = sgn * st.pos[gk][0] - [L / 2, 0], sgn * st.ball - [L / 2, 0]
                db = float(np.hypot(*b))
                u = b / max(db, 1e-6)
                rows.append(dict(match_id=mid, db=db, by=b[1], depth=float(k @ u), off=float(u[0] * k[1] - u[1] * k[0]),
                                 kdist=float(np.hypot(*k)), det=bool(st.detected[gk][0])))
        print(f"  keeper depth {mid}: {len(rows):,} moments", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


def fit_keeper_depth(kd: pd.DataFrame) -> pd.DataFrame:
    """Median keeper depth per bin of ball distance (the knots of
    TYPICAL_KEEPER_DEPTH: bin midpoints, medians)."""
    b = pd.cut(kd["db"], KEEPER_BINS)
    t = kd.groupby(b, observed=True).agg(n=("depth", "size"), depth=("depth", "median"),
                                         q25=("depth", lambda x: x.quantile(.25)), q75=("depth", lambda x: x.quantile(.75)),
                                         off=("off", lambda x: x.abs().median()), detected=("det", "mean"))
    t["ball_dist"] = [(i.left + i.right) / 2 for i in t.index]
    return t.reset_index(drop=True)


EDGE_CASES = [  # label, ball (goal frame), outfield opponents, keeper
    ("6 m out, central, keeper 1 m off his line", (-6, 0), [], (-1, 0)),
    ("6 m out, keeper at the halfway line (empty net)", (-6, 0), [], (-52.5, 0)),
    ("6 m out, keeper rounded (2 m behind the ball)", (-6, 0), [], (-8, 0)),
    ("6 m out, keeper stranded 3.5 m to the side", (-6, 0), [], (-1, 3.5)),
    ("6 m out, empty net but a defender on the line", (-6, 0), [(-0.3, 0)], (-52.5, 0)),
    ("12 m out, empty net", (-12, 0), [], (-52.5, 0)),
    ("12 m out, empty net but a defender on the line", (-12, 0), [(-0.5, 0)], (-52.5, 0)),
    ("12 m out, empty net but a defender at the post", (-12, 0), [(-0.5, 3.0)], (-52.5, 0)),
    ("12 m out, empty net but two defenders on the line", (-12, 0), [(-0.5, 1.2), (-0.5, -1.2)], (-52.5, 0)),
    ("11 m out, keeper on his line", (-11, 0), [], (-0.5, 0)),
    ("11 m out, keeper rushing out, 2 m from the ball", (-11, 0), [], (-9, 0)),
    ("11 m out, two defenders in the shooting lane", (-11, 0), [(-5, 0.8), (-3, -1.0)], (-0.5, 0)),
    ("11 m out, keeper at the halfway line", (-11, 0), [], (-52.5, 0)),
    ("20 m out, keeper 1 m off his line", (-20, 0), [], (-1, 0)),
    ("20 m out, keeper at the halfway line", (-20, 0), [], (-52.5, 0)),
    ("20 m out, keeper at the halfway line, a defender on the line", (-20, 0), [(-0.5, 0)], (-52.5, 0)),
    ("35 m out, keeper at the halfway line", (-35, 0), [], (-52.5, 0)),
    ("55 m out, keeper 9.5 m off his line (usual for the ball there)", (-55, 0), [], (-9.5, 0)),
    ("55 m out, keeper 25 m off his line", (-55, 0), [], (-25, 0)),
]


def edge_cases(model):
    """xG of a shot from each constructed moment (not a header, pressure at its
    typical value): what the guarded danger map uses."""
    L = 105.0
    rows = []
    for label, ball, opp, gk in EDGE_CASES:
        b = np.array([[ball[0] + L / 2, ball[1]]])
        o = np.array(opp, float).reshape(-1, 2) + [L / 2, 0]
        g = np.array([[gk[0] + L / 2, gk[1]]])
        rows.append(dict(moment=label, xg=float(xg.xg_guarded(b, L, o, g, b[0], model)[0]),
                         typical=float(xg.xg_from_here(b, L, 68.0, model)[0])))
    return pd.DataFrame(rows)


def main():
    sc = skillcorner_shots()
    if "c_out" not in sc.columns:                       # a shot table from before the goal-mouth cover
        sc = xg.add_goal_cover(sc)
        sc.to_csv(DERIVED / "skillcorner_shots.csv", index=False)
    ev = sc[~sc["likely_penalty"].astype(bool)].reset_index(drop=True)
    y = ev["goal"].astype(int).to_numpy()
    print(f"SkillCorner {len(ev)} non-penalty shots / {int(y.sum())} goals, {ev['match_id'].nunique()} matches", flush=True)

    rows, oofs = [], {}
    for name, feats in (("geometry only", GEOMETRY), ("full model", xg.FEATURES)):
        for l2 in L2S:
            p = lomo_xg(ev, feats, l2)
            oofs[(name, l2)] = p
            rows.append(dict(model=name, l2=l2, **M.summary(y, p), xg_sum=float(p.sum())))
    base = np.zeros(len(ev))
    for mid in ev["match_id"].unique():
        te = (ev["match_id"] == mid).to_numpy()
        base[te] = y[~te].mean()
    rows.append(dict(model="constant (goal rate of the other matches)", l2=np.nan, **M.summary(y, base),
                     xg_sum=float(base.sum())))
    table = pd.DataFrame(rows)
    best = table.dropna(subset=["l2"]).sort_values("log_loss").iloc[0]
    feats = GEOMETRY if best["model"] == "geometry only" else xg.FEATURES
    final = xg.fit_xg(ev, feats, l2=float(best["l2"]))
    oof = oofs[(best["model"], best["l2"])]
    # for reference: blockers counted inside the shooter-posts triangle instead of the mouth they cover
    oof_count = lomo_xg(ev, [f if f != "c_out" else "n_block" for f in xg.FEATURES], float(best["l2"]))
    count_row = dict(log_loss=M.log_loss(y, oof_count), auc=M.auc(y, oof_count))
    lo, hi = poisson_binomial_interval(oof)
    ext = (ev["extrap_share"] > 0).to_numpy()
    strata = pd.DataFrame([dict(stratum=s, **M.summary(y[m], oof[m]), xg_sum=float(oof[m].sum()), goals=int(y[m].sum()))
                           for s, m in (("no nearby opponent extrapolated", ~ext),
                                        ("some nearby opponents extrapolated", ext))])

    out = sc.copy()
    out["xg"] = xg.predict_xg(final, out)
    out["xg_heldout"] = np.nan
    out.loc[~out["likely_penalty"].astype(bool), "xg_heldout"] = oof
    out.loc[out["likely_penalty"].astype(bool), ["xg", "xg_heldout"]] = PENALTY_XG
    out.to_csv(DERIVED / "skillcorner_shots_xg.csv", index=False)
    (DERIVED / "xg_model.json").write_text(json.dumps(
        dict(features=final["features"], extra_terms=["angle^2", "dist*header"], l2=float(best["l2"]),
             coef=[float(c) for c in final["coef"]], n_shots=int(len(ev)), n_goals=int(y.sum()),
             data="SkillCorner open data, A-League 2024/25, 20 matches"), indent=2))

    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    for (name, p), c in zip({"geometry only": oofs[("geometry only", best["l2"])],
                             f"{best['model']} (kept)": oof}.items(), ["#8a8f98", "#2b6cb0"]):
        bins = np.quantile(p, np.linspace(0, 1, 7))
        b = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, 5)
        d = pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"))
        ax.plot(d["p"], d["y"], "o-", ms=4, color=c, label=name)
    ax.plot([0, 0.6], [0, 0.6], "--", color="#bbbbbb", lw=1)
    ax.set_xlabel("held-out xG (sextiles)"); ax.set_ylabel("observed goal rate")
    ax.set_title(f"SkillCorner shots, leave-one-match-out (n={len(ev)})", fontsize=10)
    ax.legend(fontsize=8, frameon=False); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIGS / "w3_xg_calibration.png", dpi=130); plt.close(fig)

    og_table, og_floor = open_goal_test(ev, oof, float(best["l2"]))
    kd = fit_keeper_depth(keeper_depth_table())
    shipped = np.interp(kd["ball_dist"], xg.TYPICAL_KEEPER_DEPTH["ball_dist"], xg.TYPICAL_KEEPER_DEPTH["depth"])
    print("TYPICAL_KEEPER_DEPTH ball_dist:", [round(float(v), 1) for v in kd["ball_dist"]])
    print("TYPICAL_KEEPER_DEPTH depth:", [round(float(v), 2) for v in kd["depth"]],
          "| max difference from the shipped knots:", round(float(np.abs(shipped - kd["depth"]).max()), 3))
    edges = edge_cases(final)
    write_report(ev, table, best, final, strata, (lo, hi), oof, og_table, og_floor, edges, kd, count_row)
    print(og_table.round(4).to_string(index=False)); print(og_floor)
    print(edges.round(3).to_string(index=False))
    print(table.round(4).to_string(index=False))
    print("kept:", best["model"], best["l2"])
    print("OPEN_DATA_XG coef:", [float(c) for c in final["coef"]])


def write_report(ev, table, best, final, strata, interval, oof, og_table, og_floor, edges, kd, count_row):
    L = []
    w = L.append
    y = ev["goal"].astype(int)
    w("# xG for the SkillCorner open-data shots\n")
    w("The SkillCorner open data has shots but no xG, and the Analytics Cup allows only the SkillCorner data "
      f"provided for the event, so the model is fitted on the competition's own shots: {len(ev)} non-penalty "
      f"shots and {int(y.sum())} goals in {ev['match_id'].nunique()} A-League matches, with features from the "
      "tracking at the shot frame. Code: `dsv/xg.py`; script: `scripts/04_xg.py`.\n")
    w("## Features\n")
    w("Shot distance and log-distance to the goal centre, visible goal angle (and its square), header (and "
      "distance x header), the share of the goal mouth the outfield opponents cover, the keeper's distance from "
      "the shot line and from the goal centre, distance to the nearest opponent, and opponents within 3 m. "
      "The geometry-only model keeps the first four. Logistic regression with a ridge penalty.\n")
    w("The goal mouth seen from the shot spot is an angle; each outfield opponent ahead of the shooter covers "
      "the directions passing within his reach (0.5 m, growing by 1.5 m/s after 0.3 s of the ball's flight at "
      "25 m/s, up to 1 m; `dsv.xg.GOAL_COVER`). The covered share changes smoothly as a player moves, where a "
      "count of opponents inside the shooter-posts triangle jumps when one crosses its edge. Counting them "
      f"instead fits the same (held-out log loss {count_row['log_loss']:.4f}, AUC {count_row['auc']:.3f}, "
      "against the kept model's below).\n")
    w("A keeper who is not between the ball and the goal (rounded, or caught behind the play) is not "
      "guarding it: he counts as absent, the value the model gives a keeper far from both the goal and the "
      "shot line (20 m off the line, 30 m from goal), blended in from 2 m behind the ball to level with it. In "
      f"{int((ev['gk_ahead'] < 0.0).sum())} of the {len(ev)} shots the keeper was behind the "
      "ball.\n")
    w("## Which model (held out by match)\n")
    w("| model | ridge | log loss | Brier | AUC | ECE | total xG |")
    w("|---|---|---|---|---|---|---|")
    for _, r in table.iterrows():
        l2 = "" if pd.isna(r["l2"]) else f"{r['l2']:g}"
        w(f"| {r['model']} | {l2} | {r['log_loss']:.4f} | {r['brier']:.4f} | {r['auc']:.3f} | {r['ece']:.3f} | "
          f"{r['xg_sum']:.1f} |")
    lo, hi = interval
    w(f"\nKept: **{best['model']}**, ridge {best['l2']:g} (lowest held-out log loss). Held-out xG totals "
      f"{oof.sum():.1f} for {int(y.sum())} goals; if the xG values were exactly right, 95% of samples like this "
      f"would produce {lo:.0f}–{hi:.0f} goals. With {int(y.sum())} goals, differences in the second decimal of "
      "AUC are noise.\n")
    w("**Extrapolated positions.** Shots split by whether any opponent within 20 m of the shooter was "
      "extrapolated at the shot frame (held-out xG):\n")
    w("| shots | n | goals | xG | log loss | AUC |")
    w("|---|---|---|---|---|---|")
    for _, r in strata.iterrows():
        w(f"| {r['stratum']} | {r['n']} | {r['goals']} | {r['xg_sum']:.1f} | {r['log_loss']:.4f} | {r['auc']:.3f} |")
    w("\n![xG calibration](../figs/w3_xg_calibration.png)\n")
    w("## Where keepers stand\n")
    w("The defending keeper's depth along the line from the goal centre to the ball, by the ball's distance from "
      f"goal: one moment per second of every team possession ({int(kd['n'].sum()):,} moments). "
      "The medians are `dsv.xg.TYPICAL_KEEPER_DEPTH`, the reference the guarded danger map compares the actual "
      "keeper with. Far from the ball the keeper is mostly off camera, so his position is SkillCorner's "
      "extrapolation.\n")
    w("| ball distance (m) | moments | keeper depth, median (m) | quartiles | offset from the ball line, median (m) | detected |")
    w("|---|---|---|---|---|---|")
    for _, r in kd.iterrows():
        w(f"| {r['ball_dist']:.1f} | {int(r['n']):,} | {r['depth']:.2f} | {r['q25']:.1f}–{r['q75']:.1f} | "
          f"{r['off']:.2f} | {r['detected']:.0%} |")
    w("\n## When the goal is not guarded\n")
    w("The danger map that cover uses (`dsv.xg.xg_guarded`) is the typical map shifted by the difference the "
      "actual keeper and blockers make against a keeper standing where keepers stand for that ball position "
      "(table above) with nobody in the way, pressure at its typical value. A keeper up the pitch while the ball "
      "is far away changes nothing; a keeper out of his goal with the ball near it is an empty net. Constructed "
      "moments (central shots from the ball, not headers), against the map with a typical keeper and nobody in "
      "the way (`xg_from_here`):\n")
    w("| moment | xG | typical keeper, nobody in the way |")
    w("|---|---|---|")
    for _, r in edges.iterrows():
        w(f"| {r['moment']} | {r['xg']:.2f} | {r['typical']:.2f} |")
    n8 = ev["gk_dist_goal"] > 8
    w(f"\nThe data hold almost no unguarded shots: in {int(n8.sum())} of the {len(ev)} the keeper was more than "
      f"8 m from goal, and {int(y[n8].sum())} of those scored. So the empty-net values come from the model's "
      "shape (the keeper terms, capped), not from empty nets in the data: they are the direction and rough size "
      "of the effect, not measured rates.\n")
    w("For the same reason, defenders guarding an unguarded goal count by geometry rather than by the fit. "
      "Where the keeper covers less of the mouth than a keeper in his usual place would (`dsv.xg.keeper_away`, "
      "0 for a keeper doing his usual job, 1 for none), xG is scaled by the chance that a shot aimed at the "
      "middle of the largest open gap lands in it, against the gap the keeper alone leaves, with an angular aim "
      "error of 0.12 rad (`dsv.xg.AIM_ERROR`), to the power of that share. A defender on the line of an empty "
      "net then matters, more from far out than from close in and less near a post (rows above). This is a "
      "physical assumption, not a fit: fitted to the shots (strike quality times the chance of the gap), the "
      "same geometry predicts goals worse than their average rate, and the aim error runs to a degenerate 2 "
      "degrees.\n")
    gk_d = []
    for r in ev.itertuples():
        opp = np.array(json.loads(r.opp_xy), float).reshape(-1, 2)
        is_gk = np.array(json.loads(r.opp_gk), bool)
        gk_d.append(float(np.hypot(*(opp[is_gk][0] - [r.sx, r.sy]))) if is_gk.any() else np.nan)
    close = np.array(gk_d) < 5
    w("A keeper rushing out raises xG in this model, as keepers far off their line did in the bulk of the data. "
      "Physically a keeper closing the shooter down covers more of the goal, but in the shots a keeper close "
      f"to the shooter means a one-on-one: the {int(close.sum())} shots with the keeper within 5 m of the shooter "
      f"scored {y[close].mean():.0%}, against {y.mean():.0%} for all shots. The data cannot separate the keeper "
      "narrowing the angle from the chance itself, so the model follows the data.\n")
    w("## An open-goal geometry, tested and not kept as a fitted feature\n")
    w("A physical alternative to the keeper terms: from the shot spot, every opponent between the ball and the "
      "goal covers the directions within their reach (keeper 1 m plus 0.15 m per metre of ball travel, up to "
      "3 m; outfield players 0.5 m plus 0.05 m per metre, up to 1.5 m), and the shooter aims at the largest gap "
      "left. Its margin (half the gap, or minus the depth of cover if there is none) was tried as a feature, and "
      "as a floor on xG: a shot is at least as likely to score as it is to land in the gap with typical accuracy "
      "(angular error 0.12 rad). Held out by match:\n")
    w("| test | log loss | AUC |")
    w("|---|---|---|")
    for _, r in og_table.iterrows():
        w(f"| {r['test']} | {r['log_loss']:.4f} | {r['auc']:.3f} |")
    w(f"\nThe margin adds nothing, and the floor is contradicted by the shots: on the {og_floor['n']} shots "
      f"where the tracking shows a gap the floor expects {og_floor['floor']:.0f} goals, the model "
      f"{og_floor['model']:.0f}, and {og_floor['goals']} were scored. A gap in broadcast tracking at the shot "
      "frame is not an open goal: positions are approximate, the ball is often in the air, and the keeper is "
      "moving. So where keepers guard, the fitted model decides; the geometry is used only where the keeper is "
      "not guarding (above).\n")
    w("## Caveats\n")
    w(f"- {int(y.sum())} goals is a small sample for an xG model; the ridge penalty and the held-out choice keep "
      "it simple. The model is used for its shape (how danger rises toward goal), as the danger map and as the "
      "value of a shot in expected threat, more than for single-shot estimates.")
    w("- SkillCorner positions at the shot frame can be extrapolated (split above).")
    w(f"- Penalties are excluded from the model and set to {PENALTY_XG} xG. SkillCorner does not label them; "
      "shots from the spot at the start of a short possession are treated as penalties.")
    w("- Goals are possessions followed by `goal_for`. A few goals in the final scores are not on a shot-tagged "
      "possession and so are missing here (see the README).\n")
    w("Outputs: `data/derived/skillcorner_shots_xg.csv` (one row per shot, in-sample and held-out xG), "
      "`data/derived/xg_model.json` (coefficients).")
    (REPORTS / "w3_xg.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
