"""
Week 6: the two-part model on the 20 SkillCorner matches (exploratory: these
analyses came after the Week 5 test failed).

1. Why the product failed: log TC = log RD + log(1 - cover) forces the ball's
   situation and the defense's share to carry the same coefficient. Fitted
   freely, they do not.
2. Cover with its own coefficient, on top of a flexible ball-location model:
   moment level (shot within 5 s; ball into the box within 5 s) and
   possession level (cover at the moment of peak danger), with phase
   controls. Where it matters most: by phase of play and organised defense.
3. Benchmark: SkillCorner's own EPV (in the dynamic events).
4. Defensive engagements (SkillCorner's on-ball engagement events): how ball
   danger and the defense's cover change after a press, by outcome.
5. The fitted two-part model: how much cover changes the chance of a shot,
   and shots prevented by each defense relative to a typical one
   (leave-one-match-out).

Writes reports/w6_two_part.md, figs/w6_*.png and
data/derived/shots_prevented_team_matches.csv.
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
import matplotlib.ticker  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsv import data as D, defense as DF, metrics as M, pitchcontrol as PC, value as V  # noqa: E402

DATA_DIR = Path(os.environ.get("DSV_DATA_DIR", ROOT / "data"))
DERIVED, REPORTS, FIGS = DATA_DIR / "derived", ROOT / "reports", ROOT / "figs"
FPS, HORIZON_S = 10.0, 5.0
EPS = 1e-6


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s07 = _load("s07", ROOT / "scripts" / "07_validation.py")
rng = np.random.default_rng(0)


def load_skillcorner():
    """Frames of all 20 matches (scripts/06_threat.py) and their possessions."""
    return s07.load_frames(), pd.read_csv(DERIVED / "threat_possessions.csv")


def all_events():
    return pd.concat([D.load_events(DATA_DIR / "matches" / str(m), m) for m in D.list_open_matches(DATA_DIR)],
                     ignore_index=True)


def phase_dummies(df, phases):
    return [(df["first_phase"].fillna("none") == ph).astype(float).to_numpy() for ph in phases[1:]]


def boot_mean_by_match(df, col, n=2000):
    per = df.groupby("match_id")[col].agg(["sum", "size"])
    idx = rng.integers(0, len(per), (n, len(per)))
    v = per["sum"].to_numpy()[idx].sum(1) / per["size"].to_numpy()[idx].sum(1)
    return float(df[col].mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


# --------------------------------------------------------------------------- #
# 1. Product vs free coefficients
# --------------------------------------------------------------------------- #
def decomposition(f, phases, n_boot=100):
    """logit P(shot in 5 s) = controls + b_rd log RD + b_def log(1 - cover).
    Threat Conceded assumes b_rd = b_def. The controls include the ball's state
    but not the rest of the situation: the carrier's run and the danger terms
    are themselves measures of the ball's danger, so they would take b_rd's
    place."""
    y = f["y"].to_numpy()
    out = {}
    for name, rd, cov in (("xT", "rd", "cover"), ("xG from here", "rd_xg_here", "cover_xg_here")):
        X = np.column_stack([f["t_in_possession"], f["def_goal_side"], *phase_dummies(f, phases),
                             DF.situation_features(f, ("state",)), np.log(np.maximum(f[rd], EPS)),
                             np.log(np.maximum(1 - f[cov], 1e-4))])
        c = M.fit_logistic(X, y)
        mids = f["match_id"].unique()
        groups = f.groupby("match_id").indices
        bs = []
        for _ in range(n_boot):
            ii = np.concatenate([groups[m] for m in rng.choice(mids, len(mids))])
            bs.append(M.fit_logistic(X[ii], y[ii])[-2:])
        bs = np.array(bs)
        out[name] = dict(b_rd=c[-2], b_def=c[-1], b_rd_lo=np.percentile(bs[:, 0], 2.5),
                         b_rd_hi=np.percentile(bs[:, 0], 97.5), b_def_lo=np.percentile(bs[:, 1], 2.5),
                         b_def_hi=np.percentile(bs[:, 1], 97.5),
                         ratio_lo=np.percentile(bs[:, 1] / bs[:, 0], 2.5),
                         ratio_hi=np.percentile(bs[:, 1] / bs[:, 0], 97.5))
    return out


# --------------------------------------------------------------------------- #
# 2. Cover on top of a flexible ball model (with phase controls)
# --------------------------------------------------------------------------- #
def frame_cover_tests(f, phases):
    def X(d, cover):
        base = [DF.design(d, DF.FRAME_CONTROLS, None)] + [np.column_stack(phase_dummies(d, phases))]
        if cover is not None:
            base.append(DF.logit(d[cover])[:, None])
        return np.column_stack(base)

    out, oof_main, guard = {}, None, {}
    box = f[~f["in_box"] & (f["y"] == 0)].reset_index(drop=True)
    for label, d, ycol in (("shot within 5 s", f, "y"), ("ball into the box within 5 s", box, "box_next")):
        y = d[ycol].to_numpy()
        p0 = s07.lomo(d, X(d, None), y)
        oofs = {}
        for cov, cl in (("cover", "xT"), ("cover_xg_space", "xG from here, reaching the ball only"),
                        ("cover_xg_guard", "xG from here, guarding counted in every frame"),
                        ("cover_xg_here", "xG from here, guarding counted in live play")):
            p1 = s07.lomo(d, X(d, cov), y)
            oofs[cov] = p1
            b = s07.boot_diff(d, y, p1, p0, with_auc=False)
            out[(label, cl)] = dict(n=len(d), rate=y.mean(), ll0=M.log_loss(y, p0), ll1=M.log_loss(y, p1),
                                    auc0=M.auc(y, p0), auc1=M.auc(y, p1), **b)
            if ycol == "y" and cov == "cover_xg_here":
                oof_main = (p0, p1)
        # the guarding's own coefficient on top of reaching the ball, in live play and in breaks
        gt = np.log(np.maximum(d["tc_xg_guard"], EPS) / np.maximum(d["tc_xg_here"], EPS)).to_numpy()[:, None]
        Xf = np.column_stack([X(d, "cover_xg_space"), gt])
        live = DF.is_live(d)
        guard[label] = dict(
            every_vs_space=s07.boot_diff(d, y, oofs["cover_xg_guard"], oofs["cover_xg_space"], with_auc=False),
            live_vs_space=s07.boot_diff(d, y, oofs["cover_xg_here"], oofs["cover_xg_space"], with_auc=False),
            coef_live=M.fit_logistic(Xf[live], y[live])[-1], coef_break=M.fit_logistic(Xf[~live], y[~live])[-1])
    return out, oof_main, guard


SITUATION_STEPS = ((), ("state",), ("state", "run"), ("state", "run", "danger"))


def situation_tests(f, phases):
    """What the ball's situation beyond its position adds (`dsv.defense.situation_features`), one group at a
    time on top of cover: the ball's state (live play or a break, its speed and height, the nearest attacker),
    the carrier's run, and the state where the ball is dangerous; cover's increment without and with the
    whole situation; all held out by match. Then held-out calibration where the edge cases sit: breaks, and
    great chances by how close the nearest attacker is to the ball."""
    y = f["y"].to_numpy()
    ph = np.column_stack(phase_dummies(f, phases))

    def X(situation, cover):
        parts = [DF.design(f, DF.FRAME_CONTROLS, None, situation=situation), ph]
        if cover:
            parts.append(DF.logit(f["cover_xg_here"])[:, None])
        return np.column_stack(parts)

    full, none = SITUATION_STEPS[-1], SITUATION_STEPS[0]
    oof = {(g, True): s07.lomo(f, X(g, True), y) for g in SITUATION_STEPS}
    oof[(none, False)] = s07.lomo(f, X(none, False), y)
    oof[(full, False)] = s07.lomo(f, X(full, False), y)
    bd = lambda a, b: s07.boot_diff(f, y, oof[a], oof[b], with_auc=False)  # noqa: E731
    res = dict(state=bd((SITUATION_STEPS[1], True), (none, True)),
               run=bd((SITUATION_STEPS[2], True), (SITUATION_STEPS[1], True)),
               danger=bd((full, True), (SITUATION_STEPS[2], True)),
               situation=bd((full, True), (none, True)),
               cover_without=bd((none, True), (none, False)), cover_with=bd((full, True), (full, False)),
               coef_without=M.fit_logistic(X(none, True), y)[-1], coef_with=M.fit_logistic(X(full, True), y)[-1],
               auc={g: M.auc(y, oof[(g, True)]) for g in SITUATION_STEPS})
    d = f.assign(p_none=oof[(none, True)], p_old=oof[(SITUATION_STEPS[1], True)], p_new=oof[(full, True)])
    live = DF.is_live(d)
    rows = [("a break in play", ~live), ("live play", live)]
    big = live & (d["xg_now"] >= 0.3).to_numpy()
    a = d["att_to_ball"].to_numpy()
    rows += [("live, a shot from the ball worth 0.3 xG or more, an attacker within 1 m of it", big & (a <= 1)),
             ("the same, the nearest attacker 1 to 4 m away", big & (a > 1) & (a <= 4)),
             ("the same, no attacker within 4 m (a ball in flight or loose)", big & (a > 4))]
    res["calibration"] = pd.DataFrame([dict(group=lab, n=int(m.sum()), observed=float(d.loc[m, "y"].mean()),
                                            none=float(d.loc[m, "p_none"].mean()),
                                            before=float(d.loc[m, "p_old"].mean()), now=float(d.loc[m, "p_new"].mean()))
                                       for lab, m in rows])
    return res


def breaks_profile(f):
    """What the frames without a phase of play are, and how open the goal looks
    in them against live play (final third): shot rate by the danger left with
    the actual guarding over the danger left with a typical keeper."""
    live = DF.is_live(f)
    off = ((f["ball_x"].abs() > 52.5) | (f["ball_y"].abs() > 34)).to_numpy()
    nodet = ~f["ball_detected"].astype(bool).to_numpy()
    prof = {k: dict(frames=int(m.sum()), off=off[m].mean(), nodet=nodet[m].mean(), shot=f["y"].to_numpy()[m].mean())
            for k, m in (("live play", live), ("break (no phase of play)", ~live))}
    r = np.exp(np.log(np.maximum(f["tc_xg_guard"], EPS) / np.maximum(f["tc_xg_here"], EPS)).to_numpy())
    ft = (f["ball_x"] > 17.5).to_numpy()
    bins = ((0, 1, "guarded as usual or better"), (1, 2, "up to twice the danger left"),
            (2, np.inf, "more than twice"))
    rates = []
    for lo, hi, lab in bins:
        m = ft & (r > lo) & (r <= hi)
        rates.append(dict(open=lab, live_n=int((m & live).sum()), live_rate=f["y"].to_numpy()[m & live].mean(),
                          break_n=int((m & ~live).sum()), break_rate=f["y"].to_numpy()[m & ~live].mean()))
    open_ft = ft & (r > np.e)
    return prof, pd.DataFrame(rates), float((~live)[open_ft].mean()), int(open_ft.sum())


def heterogeneity(f, oof):
    y = f["y"].to_numpy()
    ll = lambda p: -(y * np.log(np.clip(p, EPS, 1 - EPS)) + (1 - y) * np.log(np.clip(1 - p, EPS, 1 - EPS)))  # noqa
    d = f[["match_id", "phase", "organised_defense", "y"]].copy()
    d["gain"] = ll(oof[1]) - ll(oof[0])
    rows = []
    for key, grp in (("phase of play", d["phase"].fillna("none")),
                     ("defense", d["organised_defense"].map({True: "organised", False: "not organised"})
                      .fillna("not labelled"))):
        for val, sub in d.groupby(grp):
            if sub["y"].sum() < 30:
                continue
            m, lo, hi = boot_mean_by_match(sub, "gain")
            rows.append(dict(split=key, value=val, frames=len(sub), shot_rate=sub["y"].mean(), dll=m, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def possession_cover_tests(p, phases):
    y = p["y"].to_numpy()
    ph = np.column_stack(phase_dummies(p, phases))
    X0 = np.column_stack([DF.possession_design(p, None), ph])
    p0 = s07.lomo(p, X0, y)
    out = {}
    for label, extra in (("cover (xT) at the moment of peak danger", DF.logit(p["cover_at_peak"])),
                         ("cover (xG from here) at the moment of peak danger", DF.logit(p["cover_xg_here_at_peak"])),
                         ("cover (xG from here) averaged over the possession", DF.logit(p["mean_cover_xg_here_early"])),
                         ("Threat Conceded (xT) peak, product form", np.log(np.maximum(p["peak_tc_early"], EPS))),
                         ("Threat Conceded (xG from here) peak, product form",
                          np.log(np.maximum(p["peak_tc_xg_here_early"], EPS)))):
        p1 = s07.lomo(p, np.column_stack([X0, extra]), y)
        out[label] = dict(ll1=M.log_loss(y, p1), auc1=M.auc(y, p1), **s07.boot_diff(p, y, p1, p0))
    base = dict(n=len(p), shots=int(y.sum()), ll0=M.log_loss(y, p0), auc0=M.auc(y, p0))
    p = p.copy()
    p["danger"] = pd.qcut(p["peak_rd_xg_here_early"], 4, labels=["Q1 (least)", "Q2", "Q3", "Q4 (most dangerous)"])
    p["cover_t"] = pd.qcut(p["cover_at_peak"], 3, labels=["low cover", "mid", "high cover"])
    rate = p.pivot_table(index="danger", columns="cover_t", values="y", aggfunc="mean", observed=False)
    n = p.pivot_table(index="danger", columns="cover_t", values="y", aggfunc="size", observed=False)
    return base, out, rate, n


# --------------------------------------------------------------------------- #
# 3. SkillCorner EPV
# --------------------------------------------------------------------------- #
def epv_benchmark(p, ev, phases):
    pp = ev[ev["event_type"] == "player_possession"].dropna(subset=["possession_epv_for_start"])
    pe = p[["match_id", "possession_id", "team_id", "frame_start", "frame_end", "first_shot_frame"]].merge(
        pp.rename(columns={"frame_start": "pf", "team_id": "pt"})[["match_id", "pf", "pt", "possession_epv_for_start"]],
        on="match_id")
    lim = pe["first_shot_frame"].fillna(pe["frame_end"]) - 2.0 * FPS
    pe = pe[(pe["pt"] == pe["team_id"]) & (pe["pf"] >= pe["frame_start"]) & (pe["pf"] <= lim)]
    epv = pe.groupby(["match_id", "possession_id"])["possession_epv_for_start"].max().rename("peak_epv_early")
    q = p.merge(epv.reset_index(), on=["match_id", "possession_id"]).reset_index(drop=True)
    y = q["y"].to_numpy()
    C = np.column_stack([q["log_duration"], q["mean_def_goal_side_early"], q["start_x"], *phase_dummies(q, phases)])
    feats = {"SkillCorner EPV (peak)": np.log(q["peak_epv_early"]),
             "ball distance to goal (closest)": q["neg_min_dist"].to_numpy(),
             "Threat Conceded, xG from here (peak)": np.log(np.maximum(q["peak_tc_xg_here_early"], EPS)),
             "Threat Conceded, xT (peak)": np.log(np.maximum(q["peak_tc_early"], EPS))}
    oof = {k: s07.lomo(q, np.column_stack([C, v]), y) for k, v in feats.items()}
    e = feats["SkillCorner EPV (peak)"]
    oof_both = s07.lomo(q, np.column_stack([C, e, feats["Threat Conceded, xG from here (peak)"]]), y)
    scores = pd.DataFrame([dict(measure=k, log_loss=M.log_loss(y, v), auc=M.auc(y, v)) for k, v in oof.items()])
    diffs = {"EPV vs ball distance": s07.boot_diff(q, y, oof["SkillCorner EPV (peak)"],
                                                   oof["ball distance to goal (closest)"]),
             "EPV + Threat Conceded (xG) vs EPV alone": s07.boot_diff(q, y, oof_both, oof["SkillCorner EPV (peak)"])}
    return len(q), int(y.sum()), scores, diffs


# --------------------------------------------------------------------------- #
# 4. Engagements
# --------------------------------------------------------------------------- #
def engagements(frames, ev):
    ob = ev[ev["event_type"] == "on_ball_engagement"][[
        "match_id", "event_id", "frame_start", "frame_end", "team_id", "event_subtype", "beaten_by_possession",
        "beaten_by_movement", "stop_possession_danger", "reduce_possession_danger", "force_backward"]].copy()
    flag = lambda c: ob[c].astype(bool).to_numpy()  # noqa: E731  (object dtype in the csv)
    ob["outcome"] = np.select(
        [flag("beaten_by_possession") | flag("beaten_by_movement"), flag("stop_possession_danger"),
         flag("reduce_possession_danger"), flag("force_backward")],
        ["beaten", "stopped danger", "reduced danger", "forced backward"], "no flagged outcome")
    cols = ["match_id", "possession_id", "frame", "attacking_team_id", "tc", "rd", "tc_xg_here", "rd_xg_here"]
    fr = frames[cols].sort_values("frame")
    a = pd.merge_asof(ob.sort_values("frame_start"), fr.rename(columns={"frame": "f0"}), left_on="frame_start",
                      right_on="f0", by="match_id", direction="nearest", tolerance=2)
    ob["t1"] = ob["frame_end"] + int(FPS)
    b = pd.merge_asof(ob.sort_values("t1"), fr.rename(columns={"frame": "f1"}), left_on="t1", right_on="f1",
                      by="match_id", direction="nearest", tolerance=2)
    key = ["match_id", "event_id"]
    m = a.merge(b[key + ["possession_id", "tc", "rd", "tc_xg_here", "rd_xg_here"]], on=key, suffixes=("_0", "_1"))
    m = m[(m["possession_id_0"] == m["possession_id_1"]) & (m["attacking_team_id"] != m["team_id"])].copy()
    lg = lambda c: np.log(np.maximum(m[f"{c}_1"], EPS)) - np.log(np.maximum(m[f"{c}_0"], EPS))  # noqa
    m["d_ball_xg"], m["d_ball_xt"] = lg("rd_xg_here"), lg("rd")
    m["d_def_xg"] = lg("tc_xg_here") - m["d_ball_xg"]      # change in log(1 - cover)
    m["d_def_xt"] = lg("tc") - m["d_ball_xt"]
    rows = []
    for g in ["beaten", "stopped danger", "reduced danger", "forced backward", "no flagged outcome"]:
        s = m[m["outcome"] == g]
        r = dict(outcome=g, n=len(s))
        for c in ("d_ball_xg", "d_def_xg", "d_def_xt"):
            r[c], r[c + "_lo"], r[c + "_hi"] = boot_mean_by_match(s, c)
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 5. Fitted model, cover effect, shots prevented
# --------------------------------------------------------------------------- #
def shots_prevented_lomo(f, metas):
    rows = []
    for mid in f["match_id"].unique():
        tr, te = f[f["match_id"] != mid], f[f["match_id"] == mid]
        model = DF.fit_two_part(tr, tr["y"], cover_col="cover_xg_here")
        typ = DF.fit_typical_cover(tr, cover_col="cover_xg_here")
        te = te.assign(prevented=DF.shots_prevented(model, typ, te, horizon_s=HORIZON_S, frame_dt=0.2))
        meta = metas[mid]
        for att_home, g in te.groupby("attacking_home"):
            rows.append(dict(match_id=mid, team=meta.away_name if att_home else meta.home_name,
                             opponent=meta.home_name if att_home else meta.away_name,
                             shots_prevented=g["prevented"].sum()))
    out = pd.DataFrame(rows)
    poss = pd.read_csv(DERIVED / "threat_possessions.csv")
    conceded = poss.assign(team_home=~poss["attacking_home"]).groupby(["match_id", "team_home"])["n_shots"].sum()
    out["shots_conceded"] = [conceded.get((m, metas[m].home_name == t), np.nan) for m, t in zip(out["match_id"], out["team"])]
    return out


def cover_effect_figure(model, typical, f, values):
    """P(shot within 5 s) against the defense's cover, three ball positions, in
    live play with the ball's state at its live-play median and the carrier
    standing still."""
    L, W = 105.0, 68.0
    cells = PC.make_grid(L, W, 2.0).cells
    xt = V.zone_value_at(V.OPEN_DATA_XT, cells[:, 0] / L + 0.5, cells[:, 1] / W + 0.5)
    xgh = values(cells, L, W)
    live = f[DF.is_live(f)]
    state = {c: float(live[c].median()) for c in ("ball_speed", "ball_height", "att_to_ball")}
    spots = [("edge of the box, central (x = 34 m)", 34.0, 0.0),
             ("wide in the final third (x = 30 m, y = 25 m)", 30.0, 25.0),
             ("halfway line, central (x = 0 m)", 0.0, 0.0)]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    cov = np.linspace(0.30, 0.97, 60)
    for (lab, x, y), col in zip(spots, ["#c0392b", "#e67e22", "#2c7fb8"]):
        d = pd.DataFrame({"ball_x": x, "ball_y": y, "t_in_possession": f["t_in_possession"].median(),
                          "def_goal_side": f["def_goal_side"].median(), "cover_xg_here": cov, **state})
        d["rd"] = DF.reachable_danger(d["ball_x"], d["ball_y"], cells, xt, L, W)
        d["rd_xg_here"] = DF.reachable_danger(d["ball_x"], d["ball_y"], cells, xgh, L, W)
        # the carrier standing still
        d["rd_run"] = DF.reachable_danger(d["ball_x"], d["ball_y"], cells, xt, L, W, run=V.OPEN_DATA_CARRIER_RUN)
        d["rd_run_xg_here"] = DF.reachable_danger(d["ball_x"], d["ball_y"], cells, xgh, L, W,
                                                  run=V.OPEN_DATA_CARRIER_RUN)
        ax.plot(cov, 100 * model.predict(d), color=col, lw=2, label=lab)
        t = typical.predict(d.iloc[:1])[0]
        ax.plot([t], [100 * model.predict(d.iloc[:1], cover=np.array([t]))[0]], "o", color=col)
    ax.set_xlabel("defense's cover of the reachable shooting danger (share)")
    ax.set_ylabel("chance of a shot within 5 s (%)")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title("Same ball position, different defensive cover\n(dots: a typical A-League defense there)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIGS / "w6_cover_effect.png", dpi=150)
    plt.close(fig)


def engagement_figure(eng):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    e = eng.set_index("outcome")
    yy = np.arange(len(e))
    ax.barh(yy + 0.2, e["d_ball_xg"], 0.38, color="#95a5a6", label="ball danger (where the ball can go)")
    ax.barh(yy - 0.2, e["d_def_xg"], 0.38, color="#c0392b", label="uncovered share (1 − cover)")
    for c, off in (("d_ball_xg", 0.2), ("d_def_xg", -0.2)):
        ax.errorbar(e[c], yy + off, xerr=[e[c] - e[c + "_lo"], e[c + "_hi"] - e[c]], fmt="none", color="k", lw=0.8)
    ax.set_yticks(yy, [f"{o} (n={n})" for o, n in zip(e.index, e["n"])])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("change from the start of the press to 1 s after it (log scale)")
    ax.set_title("What a press does: pushes the ball back, opens space behind", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "w6_engagements.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    frames, poss = load_skillcorner()
    ev = all_events()
    pp = ev[ev["event_type"] == "player_possession"][["match_id", "frame_start", "frame_end", "team_id",
                                                      "organised_defense"]]
    fr = pd.merge_asof(frames.sort_values("frame"), pp.sort_values("frame_start").rename(columns={
        "frame_start": "pp_start", "frame_end": "pp_end", "team_id": "pp_team"}), left_on="frame",
        right_on="pp_start", by="match_id", direction="backward")
    ok = (fr["frame"] <= fr["pp_end"] + FPS) & (fr["pp_team"] == fr["attacking_team_id"])
    fr.loc[~ok, "organised_defense"] = np.nan
    frames = fr.drop(columns=["pp_start", "pp_end", "pp_team"])
    f = DF.shot_frames(frames, poss, FPS).merge(poss[["match_id", "possession_id", "first_phase"]],
                                                 on=["match_id", "possession_id"], how="left")
    phases = sorted(f["first_phase"].fillna("none").unique())
    print(f"{len(f):,} frames", flush=True)

    dec = decomposition(f, phases)
    print("decomposition", dec, flush=True)
    ft, oof, guard = frame_cover_tests(f, phases)
    print("guarding", guard, flush=True)
    brk = breaks_profile(f)
    print("breaks", brk, flush=True)
    sit = situation_tests(f, phases)
    print("situation", {k: v for k, v in sit.items() if k != "calibration"}, flush=True)
    print(sit["calibration"].round(3).to_string(index=False), flush=True)
    print("frame tests done", flush=True)
    het = heterogeneity(f, oof)
    p = DF.possession_moments(f, poss, FPS).dropna(subset=["cover_at_peak", "cover_xg_here_at_peak"]
                                                   ).reset_index(drop=True)
    p["first_phase"] = p["first_phase"].fillna("none")
    pbase, pt, rate, n = possession_cover_tests(p, sorted(p["first_phase"].unique()))
    print("possession tests done", flush=True)
    epv = epv_benchmark(p, ev, sorted(p["first_phase"].unique()))
    eng = engagements(frames, ev)
    print("epv/engagements done", flush=True)

    metas = {m: D.load_match_metadata(DATA_DIR / "matches" / str(m), m) for m in f["match_id"].unique()}
    model = DF.fit_two_part(f, f["y"], cover_col="cover_xg_here")
    typical = DF.fit_typical_cover(f, cover_col="cover_xg_here")
    sp = shots_prevented_lomo(f, metas)
    sp.to_csv(DERIVED / "shots_prevented_team_matches.csv", index=False)
    values = _load("s06", ROOT / "scripts" / "06_threat.py").comparisons().values["xg_here"]
    cover_effect_figure(model, typical, f, values)
    engagement_figure(eng)
    write_report(f, dec, ft, het, pbase, pt, rate, n, epv, eng, model, sp, guard, brk, sit)
    print("OPEN_DATA_TWO_PART coef:", [float(c) for c in model.coef])
    print("OPEN_DATA_TYPICAL_COVER coef:", [float(c) for c in typical.coef])
    print("mean shots prevented per team-match:", float(sp["shots_prevented"].mean()))
    print("done", flush=True)


def write_report(f, dec, ft, het, pbase, pt, rate, n, epv, eng, model, sp, guard, brk, sit):
    L = []
    w = L.append
    w("# The two-part model: the ball's situation and the defense's cover\n")
    w("**Status: exploratory.** These analyses were run on the 20 SkillCorner matches after the pre-declared "
      "Week 5 test failed ([w5_validation.md](w5_validation.md)), so treat them as a well-supported lead rather "
      "than a confirmed result. Script: `scripts/08_two_part.py`; model: `dsv/defense.py`.\n")
    w("## 1. Why the product failed\n")
    w("Threat Conceded multiplies reachable danger (where the ball is and can go) by the share the defense "
      "leaves uncovered, so log TC = log RD + log(1 − cover). In a model of a shot within 5 s, that forces "
      "both to carry the same coefficient. Fitted freely (with time in possession, defenders goal-side, "
      "phase and the ball's state as controls; 95% match-bootstrap intervals):\n")
    w("| danger map | coefficient on log RD (situation) | coefficient on log(1 − cover) (defense) | ratio defense / situation |")
    w("|---|---|---|---|")
    for k, d in dec.items():
        w(f"| {k} | {d['b_rd']:.2f} [{d['b_rd_lo']:.2f}, {d['b_rd_hi']:.2f}] | {d['b_def']:.2f} "
          f"[{d['b_def_lo']:.2f}, {d['b_def_hi']:.2f}] | {d['ratio_lo']:.2f} to {d['ratio_hi']:.2f} |")
    xt, xgh = dec["xT"], dec["xG from here"]
    w("\nThe product is right only if the ratio is 1. Under xT, the danger map of the pre-declared test, it is "
      f"{xt['ratio_lo']:.2f} to {xt['ratio_hi']:.2f}: the ball's situation weighs about "
      f"{xt['b_rd'] / xt['b_def']:.1f} times as much as the defense's share, and the product buries the defense. "
      + ("Under xG from here, whose cover counts the goal's guarding, the interval reaches 1. "
         if xgh["ratio_lo"] <= 1 <= xgh["ratio_hi"] else "")
      + "Cover enters the model with a weight of its own, whatever the map.\n")
    w("## 2. Cover with its own coefficient\n")
    w("Held out by match. The baseline describes where the ball is flexibly (distance and its square, "
      "goal-mouth angle, |y|, x, log reachable danger under both maps) and the rest of its situation (the "
      "ball's state, the carrier's run, and the state where the ball is dangerous: "
      "`dsv.defense.situation_features`, below), with time in possession, defenders goal-side and phase of "
      "play. Negative differences mean cover helps.\n")
    s, cw, cwo = sit["situation"], sit["cover_with"], sit["cover_without"]
    st_, rn, dg = sit["state"], sit["run"], sit["danger"]
    au = sit["auc"]
    ci = lambda d: f"{d['dll']:+.4f} [{d['dll_lo']:+.4f}, {d['dll_hi']:+.4f}]"  # noqa: E731
    w("**The ball's situation beyond its position.** A ball at a striker's feet in front of goal, a cross flying "
      "through the same spot with nobody on it, and a ball waiting for a throw-in are different moments. The "
      "situation describes the attack's side of the moment in three parts, each added on top of the one before "
      "(with cover in the model; held-out log loss, AUC after):\n")
    w("| added | what it is | difference [95%] | AUC |")
    w("|---|---|---|---|")
    w(f"| the ball's state | live play or a break, the ball's speed and height, how far the nearest attacker is "
      f"| {ci(st_)} | {au[SITUATION_STEPS[1]]:.3f} |")
    w(f"| the carrier's run | the reachable danger with the next ball leaning the way the attacker nearest the "
      f"ball has been running, from his positions over the last 0.4 s only (`dsv.value.CarrierRun`) | {ci(rn)} | "
      f"{au[SITUATION_STEPS[2]]:.3f} |")
    w(f"| the state where it is dangerous | the same state times the xG of a typical shot from the ball: how far "
      f"the nearest attacker is, the height, the speed, and whether the ball is moving free (in the air, or "
      f"fast with no attacker within 2.5 m) | {ci(dg)} | {au[SITUATION_STEPS[3]]:.3f} |")
    w(f"\nWithout any of it the AUC is {au[SITUATION_STEPS[0]]:.3f}; all three together improve held-out log loss "
      f"by {ci(s)}. Without the situation, cover improves it by {ci(cwo)}; with it, by {ci(cw)}: the difference "
      "is what cover shared with the situation, mostly whether play is live and where the attack was heading. "
      f"Its coefficient is {sit['coef_without']:+.2f} without the situation and {sit['coef_with']:+.2f} with it "
      f"(each unit of logit cover multiplies the odds of a shot by {np.exp(sit['coef_with']):.2f}). Nothing in "
      "the situation measures the defense, so the defense keeps its credit; for that reason the nearest "
      "defender's distance to the ball is not part of it, and the run is the attacker's, measured from where "
      "he has been, not from where the defense lets him go. Held-out calibration where the edge cases sit "
      "(chance of a shot within 5 s; \"state only\" is the model before the run and the danger terms):\n")
    w("| moments | n | shot within 5 s | no situation | state only | model now |")
    w("|---|---|---|---|---|---|")
    for _, r in sit["calibration"].iterrows():
        w(f"| {r['group']} | {r['n']:,} | {r['observed']:.1%} | {r['none']:.1%} | {r['before']:.1%} | "
          f"{r['now']:.1%} |")
    cal = sit["calibration"].reset_index(drop=True)
    near, mid_, far = cal.iloc[2], cal.iloc[3], cal.iloc[4]
    ranked = near["now"] > mid_["now"] > far["now"]
    over = (mid_["now"] - mid_["observed"] > 0.05) and (far["now"] - far["observed"] > 0.05)
    w(f"\nA great chance ended in a shot {near['observed']:.0%} of the time with an attacker on the ball, "
      f"{mid_['observed']:.0%} with the nearest attacker 1 to 4 m away and {far['observed']:.0%} with none within "
      f"4 m. The model now gives {near['now']:.0%}, {mid_['now']:.0%} and {far['now']:.0%}"
      + (", in the right order" if ranked else ", not yet in the right order")
      + ("; it still overrates the moments without an attacker on the ball, because it judges the danger where "
         "the ball is, not where it will be received.\n" if over else
         ", close to what happened: the danger terms let a free ball in front of goal count for less than the "
         "same spot at a striker's feet.\n"))
    w("| outcome | cover | frames (rate) | log loss without → with | difference [95%] | AUC without → with |")
    w("|---|---|---|---|---|---|")
    for (lab, cl), d in ft.items():
        w(f"| {lab} | {cl} | {d['n']:,} ({d['rate']:.1%}) | {d['ll0']:.4f} → {d['ll1']:.4f} | "
          f"{d['dll']:+.4f} [{d['dll_lo']:+.4f}, {d['dll_hi']:+.4f}] | {d['auc0']:.3f} → {d['auc1']:.3f} |")
    prof, rates, open_break, open_n = brk
    w("\n**Guarding the goal.** The xG-from-here cover counts both of the defense's jobs. Its odds are the "
      "danger the defense takes away by reaching the ball first against the danger it leaves where the attack "
      "would get the ball, and the second is judged with the keeper and the blockers where they are, against a "
      "keeper standing where keepers stand for that ball position (`dsv.xg.xg_guarded`). So an empty net with the "
      "ball near it makes the danger left large and cover small, while a keeper up the pitch with the ball far "
      "away changes nothing. With the goal guarded as usual it is the share of the reachable danger the defense "
      "holds (\"reaching the ball only\" above, the definition before the guarding was added).\n")
    w("Counted in every frame, the guarding made cover a worse predictor. The reason is the frames with no phase of "
      "play: breaks, when nobody can shoot and the keeper may stand anywhere.\n")
    w("| frames | n | ball off the pitch | ball not tracked | shot within 5 s |")
    w("|---|---|---|---|---|")
    for k, d in prof.items():
        w(f"| {k} | {d['frames']:,} | {d['off']:.1%} | {d['nodet']:.1%} | {d['shot']:.1%} |")
    w(f"\nOf the {open_n:,} final-third moments where the actual guarding leaves more than e (2.7) times the danger "
      f"a typical keeper leaves, {open_break:.0%} are breaks. Shot within 5 s in the final third, by how open the "
      "goal is (danger left with the actual guarding over a typical keeper's):\n")
    w("| goal | live play: moments | shot within 5 s | breaks: moments | shot within 5 s |")
    w("|---|---|---|---|---|")
    for _, r in rates.iterrows():
        w(f"| {r['open']} | {r['live_n']:,} | {r['live_rate']:.1%} | {r['break_n']:,} | {r['break_rate']:.1%} |")
    gl = guard["shot within 5 s"]["coef_live"]
    w("\nGiven its own coefficient on top of reaching the ball (log of that ratio), the guarding goes with "
      + ("more shots in live play" if gl > 0.1 else "fewer shots in live play" if gl < -0.1 else
         "about the same number of shots in live play")
      + " and far fewer in breaks:\n")
    w("| outcome | coefficient in live play | in breaks | guarding in every frame vs reaching the ball only [95%] "
      "| guarding in live play vs reaching the ball only [95%] |")
    w("|---|---|---|---|---|")
    for lab, g in guard.items():
        a, b = g["every_vs_space"], g["live_vs_space"]
        w(f"| {lab} | {g['coef_live']:+.2f} | {g['coef_break']:+.2f} | {a['dll']:+.4f} [{a['dll_lo']:+.4f}, "
          f"{a['dll_hi']:+.4f}] | {b['dll']:+.4f} [{b['dll_lo']:+.4f}, {b['dll_hi']:+.4f}] |")
    w("\nSo the cover used everywhere counts the guarding in live play only (`dsv.defense.add_cover_columns`). "
      "This rule was found after the results above, by looking at why the guarding failed: treat it as exploratory, "
      "like the rest of this report. Also tried and not kept: counting the guarding only when it makes the goal "
      "less guarded than usual, or only beyond twice or e times a typical keeper's danger left; each did worse than "
      "reaching the ball only. The matches hold almost no real empty nets, so how much an empty net raises the "
      "chance of a shot comes from the structure (one cover, one coefficient), not from measured empty-net rates.\n")
    w(f"\n**Per possession** ({pbase['n']:,} possessions, {pbase['shots']} with a shot or goal; baseline log loss "
      f"{pbase['ll0']:.4f}, AUC {pbase['auc0']:.3f}):\n")
    w("| added to the baseline | log loss | AUC | difference [95%] |")
    w("|---|---|---|---|")
    for k, d in pt.items():
        w(f"| {k} | {d['ll1']:.4f} | {d['auc1']:.3f} | {d['dll']:+.4f} [{d['dll_lo']:+.4f}, {d['dll_hi']:+.4f}] |")
    w("\nThe defense's cover counts at the moment of greatest danger; averaged over the whole possession it "
      "carries nothing. Defending is decided at the critical moments.\n")
    w("Shot or goal rate (%) by how dangerous the possession got and the cover at that moment:\n")
    t = (rate * 100).round(1).astype(str) + " (n=" + n.astype(int).astype(str) + ")"
    w("| danger | " + " | ".join(map(str, t.columns)) + " |")
    w("|---|" + "---|" * len(t.columns))
    for idx, row in t.iterrows():
        w(f"| {idx} | " + " | ".join(row.values) + " |")
    w("\n**Where cover matters** (moment level, xG-from-here cover; difference in held-out log loss within each "
      "group, negative = cover helps):\n")
    w("| split | group | frames | shot rate | difference [95%] |")
    w("|---|---|---|---|---|")
    for _, r in het.iterrows():
        w(f"| {r['split']} | {r['value']} | {r['frames']:,} | {r['shot_rate']:.1%} | {r['dll']:+.4f} "
          f"[{r['lo']:+.4f}, {r['hi']:+.4f}] |")
    nq, nshots, sc, dif = epv
    w(f"\n## 3. Benchmark: SkillCorner's own EPV\n")
    w(f"SkillCorner's dynamic events carry an expected possession value built from full tracking context "
      f"(chance of scoring in the next 30 s), recorded at the start of each player possession. Same "
      f"possession test ({nq:,} possessions, {nshots} with a shot), peak at least 2 s before any shot, with "
      "the Week 5 controls:\n")
    w("| measure | log loss | AUC |")
    w("|---|---|---|")
    for _, r in sc.iterrows():
        w(f"| {r['measure']} | {r['log_loss']:.4f} | {r['auc']:.3f} |")
    for k, d in dif.items():
        w(f"\n{k}: difference {d['dll']:+.4f} [{d['dll_lo']:+.4f}, {d['dll_hi']:+.4f}].")
    w("\nEPV is only recorded when a player receives the ball, while Threat Conceded is measured five times a "
      "second, so the peak comparison favours ours; EPV also targets goals, not shots.\n")
    w("## 4. What a press does\n")
    w("For each of SkillCorner's on-ball engagements (a defender pressing the ball carrier), the change from the "
      "start of the engagement to 1 s after it, within the same possession, of the ball's reachable shooting "
      "danger and of the share the defense leaves uncovered (both log scale, xG-from-here map; 95% match-"
      "bootstrap intervals). Outcome flags are SkillCorner's.\n")
    w("| outcome | engagements | ball danger | uncovered share (xG map) | uncovered share (xT map) |")
    w("|---|---|---|---|---|")
    for _, r in eng.iterrows():
        w(f"| {r['outcome']} | {r['n']:,} | {r['d_ball_xg']:+.2f} [{r['d_ball_xg_lo']:+.2f}, {r['d_ball_xg_hi']:+.2f}] | "
          f"{r['d_def_xg']:+.2f} [{r['d_def_xg_lo']:+.2f}, {r['d_def_xg_hi']:+.2f}] | "
          f"{r['d_def_xt']:+.2f} [{r['d_def_xt_lo']:+.2f}, {r['d_def_xt_hi']:+.2f}] |")
    e = eng.set_index("outcome")
    flagged = e.drop(index="no flagged outcome")
    top = flagged["d_def_xg"].idxmax()
    opens = (flagged["d_def_xg_lo"] > e.loc["no flagged outcome", "d_def_xg_hi"]).all()
    w(f"\nThe largest rise in the uncovered share follows presses flagged \"{top}\" "
      f"({e.loc[top, 'd_def_xg']:+.2f}); after a beaten press it is {e.loc['beaten', 'd_def_xg']:+.2f}, against "
      f"{e.loc['no flagged outcome', 'd_def_xg']:+.2f} when no outcome is flagged. "
      + ("Every flagged outcome opens more space than an unflagged engagement: " if opens else
         "Most flagged outcomes open some space: ")
      + "a press that forces the ball backward cuts ball danger sharply but leaves the defense covering a smaller "
      "share of what remains. That trade-off is what the pressing analysis weighs ([w7_pressing.md](w7_pressing.md)). "
      "\"Stopped danger\" engagements usually end the possession, so the few that remain are not typical.\n")
    w("![engagements](../figs/w6_engagements.png)\n")
    w("## 5. The fitted model\n")
    w(f"Fitted on all frames with the xG-from-here cover, the cover coefficient is {model.cover_effect:.2f}: "
      f"each unit of logit cover multiplies the odds of a shot in the next 5 s by "
      f"{np.exp(model.cover_effect):.2f}.\n")
    w("![cover effect](../figs/w6_cover_effect.png)\n")
    w("**Shots prevented** compares each defense with a typical A-League defense in the same situations: the "
      "model's shot chance with the cover a typical defense holds there, minus the chance with the actual "
      "cover, summed over the match (fitted without the match being scored). Positive: fewer shots than a "
      "typical defense would have allowed. The average team-match is "
      f"{sp['shots_prevented'].mean():+.2f}, not zero, because lapses below typical cover cost more than "
      "surpluses save ([w8_robustness.md](w8_robustness.md), section 3): compare with the average. Per team and "
      "match (`data/derived/shots_prevented_team_matches.csv`):\n")
    s = sp.sort_values("shots_prevented", ascending=False)
    w("| defending team | opponent | shots prevented | shots conceded |")
    w("|---|---|---|---|")
    for _, r in pd.concat([s.head(5), s.tail(5)]).iterrows():
        w(f"| {r['team']} | {r['opponent']} | {r['shots_prevented']:+.2f} | {r['shots_conceded']:.0f} |")
    rho = sp[["shots_prevented", "shots_conceded"]].corr(method="spearman").iloc[0, 1]
    w(f"\nAcross the {len(sp)} team-matches, Spearman correlation between shots prevented and shots conceded: "
      f"{rho:.2f}. " + ("Negative, as expected, but far from −1: " if rho < 0 else "Not negative: ")
      + "shots conceded also depend on how often the opponent reached dangerous positions, which cover does not "
      "measure.\n")
    (REPORTS / "w6_two_part.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
