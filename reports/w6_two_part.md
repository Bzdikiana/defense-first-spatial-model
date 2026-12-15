# The two-part model: the ball's situation and the defense's cover

**Status: exploratory.** These analyses were run on the 20 SkillCorner matches after the pre-declared Week 5 test failed ([w5_validation.md](w5_validation.md)), so treat them as a well-supported lead rather than a confirmed result. Script: `scripts/08_two_part.py`; model: `dsv/defense.py`.

## 1. Why the product failed

Threat Conceded multiplies reachable danger (where the ball is and can go) by the share the defense leaves uncovered, so log TC = log RD + log(1 − cover). In a model of a shot within 5 s, that forces both to carry the same coefficient. Fitted freely (with time in possession, defenders goal-side, phase and the ball's state as controls; 95% match-bootstrap intervals):

| danger map | coefficient on log RD (situation) | coefficient on log(1 − cover) (defense) | ratio defense / situation |
|---|---|---|---|
| xT | 2.55 [2.34, 2.71] | 1.03 [0.67, 1.44] | 0.27 to 0.57 |
| xG from here | 1.83 [1.72, 1.98] | 1.31 [1.02, 1.61] | 0.54 to 0.89 |

The product is right only if the ratio is 1. Under xT, the danger map of the pre-declared test, it is 0.27 to 0.57: the ball's situation weighs about 2.5 times as much as the defense's share, and the product buries the defense. Cover enters the model with a weight of its own, whatever the map.

## 2. Cover with its own coefficient

Held out by match. The baseline describes where the ball is flexibly (distance and its square, goal-mouth angle, |y|, x, log reachable danger under both maps) and the rest of its situation (the ball's state, the carrier's run, and the state where the ball is dangerous: `dsv.defense.situation_features`, below), with time in possession, defenders goal-side and phase of play. Negative differences mean cover helps.

**The ball's situation beyond its position.** A ball at a striker's feet in front of goal, a cross flying through the same spot with nobody on it, and a ball waiting for a throw-in are different moments. The situation describes the attack's side of the moment in three parts, each added on top of the one before (with cover in the model; held-out log loss, AUC after):

| added | what it is | difference [95%] | AUC |
|---|---|---|---|
| the ball's state | live play or a break, the ball's speed and height, how far the nearest attacker is | -0.0053 [-0.0068, -0.0039] | 0.939 |
| the carrier's run | the reachable danger with the next ball leaning the way the attacker nearest the ball has been running, from his positions over the last 0.4 s only (`dsv.value.CarrierRun`) | -0.0021 [-0.0026, -0.0017] | 0.943 |
| the state where it is dangerous | the same state times the xG of a typical shot from the ball: how far the nearest attacker is, the height, the speed, and whether the ball is moving free (in the air, or fast with no attacker within 2.5 m) | -0.0007 [-0.0009, -0.0004] | 0.944 |

Without any of it the AUC is 0.929; all three together improve held-out log loss by -0.0081 [-0.0098, -0.0064]. Without the situation, cover improves it by -0.0026 [-0.0036, -0.0016]; with it, by -0.0009 [-0.0015, -0.0003]: the difference is what cover shared with the situation, mostly whether play is live and where the attack was heading. Its coefficient is -0.97 without the situation and -0.75 with it (each unit of logit cover multiplies the odds of a shot by 0.47). Nothing in the situation measures the defense, so the defense keeps its credit; for that reason the nearest defender's distance to the ball is not part of it, and the run is the attacker's, measured from where he has been, not from where the defense lets him go. Held-out calibration where the edge cases sit (chance of a shot within 5 s; "state only" is the model before the run and the danger terms):

| moments | n | shot within 5 s | no situation | state only | model now |
|---|---|---|---|---|---|
| a break in play | 53,463 | 0.9% | 3.9% | 0.9% | 0.9% |
| live play | 254,540 | 3.8% | 3.1% | 3.7% | 3.8% |
| live, a shot from the ball worth 0.3 xG or more, an attacker within 1 m of it | 23 | 69.6% | 54.9% | 69.8% | 80.0% |
| the same, the nearest attacker 1 to 4 m away | 182 | 48.9% | 57.5% | 66.2% | 50.0% |
| the same, no attacker within 4 m (a ball in flight or loose) | 113 | 19.5% | 49.7% | 55.8% | 24.3% |

A great chance ended in a shot 70% of the time with an attacker on the ball, 49% with the nearest attacker 1 to 4 m away and 19% with none within 4 m. The model now gives 80%, 50% and 24%, in the right order, close to what happened: the danger terms let a free ball in front of goal count for less than the same spot at a striker's feet.

| outcome | cover | frames (rate) | log loss without → with | difference [95%] | AUC without → with |
|---|---|---|---|---|---|
| shot within 5 s | xT | 308,003 (3.3%) | 0.0863 → 0.0855 | -0.0009 [-0.0015, -0.0001] | 0.942 → 0.944 |
| shot within 5 s | xG from here, reaching the ball only | 308,003 (3.3%) | 0.0863 → 0.0853 | -0.0010 [-0.0018, -0.0003] | 0.942 → 0.945 |
| shot within 5 s | xG from here, guarding counted in every frame | 308,003 (3.3%) | 0.0863 → 0.0856 | -0.0007 [-0.0012, -0.0002] | 0.942 → 0.944 |
| shot within 5 s | xG from here, guarding counted in live play | 308,003 (3.3%) | 0.0863 → 0.0854 | -0.0009 [-0.0015, -0.0003] | 0.942 → 0.944 |
| ball into the box within 5 s | xT | 288,896 (5.0%) | 0.1295 → 0.1273 | -0.0023 [-0.0031, -0.0014] | 0.914 → 0.918 |
| ball into the box within 5 s | xG from here, reaching the ball only | 288,896 (5.0%) | 0.1295 → 0.1273 | -0.0023 [-0.0031, -0.0015] | 0.914 → 0.918 |
| ball into the box within 5 s | xG from here, guarding counted in every frame | 288,896 (5.0%) | 0.1295 → 0.1279 | -0.0017 [-0.0024, -0.0010] | 0.914 → 0.917 |
| ball into the box within 5 s | xG from here, guarding counted in live play | 288,896 (5.0%) | 0.1295 → 0.1274 | -0.0021 [-0.0029, -0.0013] | 0.914 → 0.918 |

**Guarding the goal.** The xG-from-here cover counts both of the defense's jobs. Its odds are the danger the defense takes away by reaching the ball first against the danger it leaves where the attack would get the ball, and the second is judged with the keeper and the blockers where they are, against a keeper standing where keepers stand for that ball position (`dsv.xg.xg_guarded`). So an empty net with the ball near it makes the danger left large and cover small, while a keeper up the pitch with the ball far away changes nothing. With the goal guarded as usual it is the share of the reachable danger the defense holds ("reaching the ball only" above, the definition before the guarding was added).

Counted in every frame, the guarding made cover a worse predictor. The reason is the frames with no phase of play: breaks, when nobody can shoot and the keeper may stand anywhere.

| frames | n | ball off the pitch | ball not tracked | shot within 5 s |
|---|---|---|---|---|
| live play | 254,540 | 0.6% | 4.8% | 3.8% |
| break (no phase of play) | 53,463 | 37.1% | 52.8% | 0.9% |

Of the 440 final-third moments where the actual guarding leaves more than e (2.7) times the danger a typical keeper leaves, 64% are breaks. Shot within 5 s in the final third, by how open the goal is (danger left with the actual guarding over a typical keeper's):

| goal | live play: moments | shot within 5 s | breaks: moments | shot within 5 s |
|---|---|---|---|---|
| guarded as usual or better | 47,951 | 13.5% | 19,848 | 2.1% |
| up to twice the danger left | 11,828 | 18.2% | 5,327 | 0.0% |
| more than twice | 412 | 19.9% | 499 | 0.0% |

Given its own coefficient on top of reaching the ball (log of that ratio), the guarding goes with about the same number of shots in live play and far fewer in breaks:

| outcome | coefficient in live play | in breaks | guarding in every frame vs reaching the ball only [95%] | guarding in live play vs reaching the ball only [95%] |
|---|---|---|---|---|
| shot within 5 s | -0.06 | -5.12 | +0.0003 [+0.0000, +0.0006] | +0.0001 [-0.0001, +0.0004] |
| ball into the box within 5 s | -0.18 | -0.35 | +0.0006 [+0.0004, +0.0009] | +0.0001 [-0.0001, +0.0004] |

So the cover used everywhere counts the guarding in live play only (`dsv.defense.add_cover_columns`). This rule was found after the results above, by looking at why the guarding failed: treat it as exploratory, like the rest of this report. Also tried and not kept: counting the guarding only when it makes the goal less guarded than usual, or only beyond twice or e times a typical keeper's danger left; each did worse than reaching the ball only. The matches hold almost no real empty nets, so how much an empty net raises the chance of a shot comes from the structure (one cover, one coefficient), not from measured empty-net rates.


**Per possession** (2,931 possessions, 416 with a shot or goal; baseline log loss 0.2539, AUC 0.899):

| added to the baseline | log loss | AUC | difference [95%] |
|---|---|---|---|
| cover (xT) at the moment of peak danger | 0.2478 | 0.907 | -0.0061 [-0.0108, -0.0013] |
| cover (xG from here) at the moment of peak danger | 0.2488 | 0.906 | -0.0051 [-0.0096, -0.0004] |
| cover (xG from here) averaged over the possession | 0.2527 | 0.900 | -0.0012 [-0.0035, +0.0013] |
| Threat Conceded (xT) peak, product form | 0.2519 | 0.902 | -0.0020 [-0.0039, -0.0000] |
| Threat Conceded (xG from here) peak, product form | 0.2504 | 0.904 | -0.0035 [-0.0061, -0.0010] |

The defense's cover counts at the moment of greatest danger; averaged over the whole possession it carries nothing. Defending is decided at the critical moments.

Shot or goal rate (%) by how dangerous the possession got and the cover at that moment:

| danger | low cover | mid | high cover |
|---|---|---|---|
| Q1 (least) | 0.0 (n=435) | 0.0 (n=198) | 0.0 (n=100) |
| Q2 | 0.0 (n=194) | 0.0 (n=251) | 0.0 (n=288) |
| Q3 | 20.5 (n=171) | 17.5 (n=263) | 11.4 (n=298) |
| Q4 (most dangerous) | 45.2 (n=177) | 47.2 (n=265) | 33.0 (n=291) |

**Where cover matters** (moment level, xG-from-here cover; difference in held-out log loss within each group, negative = cover helps):

| split | group | frames | shot rate | difference [95%] |
|---|---|---|---|---|
| phase of play | create | 109,072 | 0.6% | +0.0001 [-0.0003, +0.0007] |
| phase of play | direct | 3,972 | 2.0% | -0.0048 [-0.0145, +0.0018] |
| phase of play | finish | 59,128 | 9.5% | -0.0011 [-0.0028, +0.0006] |
| phase of play | none | 53,463 | 0.9% | -0.0034 [-0.0051, -0.0019] |
| phase of play | quick_break | 3,898 | 24.6% | +0.0010 [-0.0125, +0.0153] |
| phase of play | set_play | 6,186 | 18.7% | -0.0030 [-0.0101, +0.0034] |
| phase of play | transition | 9,851 | 10.9% | -0.0004 [-0.0060, +0.0052] |
| defense | not labelled | 126,851 | 4.2% | -0.0020 [-0.0033, -0.0007] |
| defense | not organised | 64,080 | 6.1% | -0.0005 [-0.0018, +0.0007] |
| defense | organised | 117,072 | 0.7% | +0.0001 [-0.0003, +0.0005] |

## 3. Benchmark: SkillCorner's own EPV

SkillCorner's dynamic events carry an expected possession value built from full tracking context (chance of scoring in the next 30 s), recorded at the start of each player possession. Same possession test (2,890 possessions, 416 with a shot), peak at least 2 s before any shot, with the Week 5 controls:

| measure | log loss | AUC |
|---|---|---|
| SkillCorner EPV (peak) | 0.3030 | 0.865 |
| ball distance to goal (closest) | 0.2867 | 0.884 |
| Threat Conceded, xG from here (peak) | 0.2828 | 0.885 |
| Threat Conceded, xT (peak) | 0.2917 | 0.880 |

EPV vs ball distance: difference +0.0163 [+0.0085, +0.0243].

EPV + Threat Conceded (xG) vs EPV alone: difference -0.0208 [-0.0280, -0.0135].

EPV is only recorded when a player receives the ball, while Threat Conceded is measured five times a second, so the peak comparison favours ours; EPV also targets goals, not shots.

## 4. What a press does

For each of SkillCorner's on-ball engagements (a defender pressing the ball carrier), the change from the start of the engagement to 1 s after it, within the same possession, of the ball's reachable shooting danger and of the share the defense leaves uncovered (both log scale, xG-from-here map; 95% match-bootstrap intervals). Outcome flags are SkillCorner's.

| outcome | engagements | ball danger | uncovered share (xG map) | uncovered share (xT map) |
|---|---|---|---|---|
| beaten | 183 | +1.12 [+1.02, +1.21] | +0.10 [+0.06, +0.14] | +0.01 [-0.02, +0.04] |
| stopped danger | 80 | +0.59 [+0.42, +0.80] | +0.08 [-0.00, +0.16] | +0.02 [-0.07, +0.10] |
| reduced danger | 241 | +0.12 [+0.03, +0.22] | +0.10 [+0.06, +0.15] | +0.09 [+0.06, +0.13] |
| forced backward | 933 | -0.42 [-0.45, -0.39] | +0.19 [+0.17, +0.21] | +0.19 [+0.17, +0.21] |
| no flagged outcome | 10,489 | +0.21 [+0.19, +0.23] | -0.01 [-0.02, -0.00] | -0.03 [-0.04, -0.02] |

The largest rise in the uncovered share follows presses flagged "forced backward" (+0.19); after a beaten press it is +0.10, against -0.01 when no outcome is flagged. Most flagged outcomes open some space: a press that forces the ball backward cuts ball danger sharply but leaves the defense covering a smaller share of what remains. That trade-off is what the pressing analysis weighs ([w7_pressing.md](w7_pressing.md)). "Stopped danger" engagements usually end the possession, so the few that remain are not typical.

![engagements](../figs/w6_engagements.png)

## 5. The fitted model

Fitted on all frames with the xG-from-here cover, the cover coefficient is -0.78: each unit of logit cover multiplies the odds of a shot in the next 5 s by 0.46.

![cover effect](../figs/w6_cover_effect.png)

**Shots prevented** compares each defense with a typical A-League defense in the same situations: the model's shot chance with the cover a typical defense holds there, minus the chance with the actual cover, summed over the match (fitted without the match being scored). Positive: fewer shots than a typical defense would have allowed. The average team-match is -0.24, not zero, because lapses below typical cover cost more than surpluses save ([w8_robustness.md](w8_robustness.md), section 3): compare with the average. Per team and match (`data/derived/shots_prevented_team_matches.csv`):

| defending team | opponent | shots prevented | shots conceded |
|---|---|---|---|
| Auckland FC | Melbourne Victory Football Club | +1.18 | 15 |
| Auckland FC | Central Coast Mariners Football Club | +1.05 | 11 |
| Auckland FC | Macarthur FC | +0.77 | 13 |
| Melbourne City FC | Central Coast Mariners Football Club | +0.43 | 5 |
| Auckland FC | Wellington Phoenix FC | +0.38 | 8 |
| Central Coast Mariners Football Club | Auckland FC | -0.91 | 12 |
| Melbourne Victory Football Club | Auckland FC | -0.94 | 17 |
| Melbourne Victory Football Club | Western United | -0.96 | 18 |
| Sydney Football Club | Western United | -1.15 | 14 |
| Adelaide United Football Club | Sydney Football Club | -1.48 | 16 |

Across the 40 team-matches, Spearman correlation between shots prevented and shots conceded: -0.32. Negative, as expected, but far from −1: shots conceded also depend on how often the opponent reached dangerous positions, which cover does not measure.

