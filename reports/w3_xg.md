# xG for the SkillCorner open-data shots

The SkillCorner open data has shots but no xG, and the Analytics Cup allows only the SkillCorner data provided for the event, so the model is fitted on the competition's own shots: 524 non-penalty shots and 60 goals in 20 A-League matches, with features from the tracking at the shot frame. Code: `dsv/xg.py`; script: `scripts/04_xg.py`.

## Features

Shot distance and log-distance to the goal centre, visible goal angle (and its square), header (and distance x header), the share of the goal mouth the outfield opponents cover, the keeper's distance from the shot line and from the goal centre, distance to the nearest opponent, and opponents within 3 m. The geometry-only model keeps the first four. Logistic regression with a ridge penalty.

The goal mouth seen from the shot spot is an angle; each outfield opponent ahead of the shooter covers the directions passing within his reach (0.5 m, growing by 1.5 m/s after 0.3 s of the ball's flight at 25 m/s, up to 1 m; `dsv.xg.GOAL_COVER`). The covered share changes smoothly as a player moves, where a count of opponents inside the shooter-posts triangle jumps when one crosses its edge. Counting them instead fits the same (held-out log loss 0.3271, AUC 0.721, against the kept model's below).

A keeper who is not between the ball and the goal (rounded, or caught behind the play) is not guarding it: he counts as absent, the value the model gives a keeper far from both the goal and the shot line (20 m off the line, 30 m from goal), blended in from 2 m behind the ball to level with it. In 3 of the 524 shots the keeper was behind the ball.

## Which model (held out by match)

| model | ridge | log loss | Brier | AUC | ECE | total xG |
|---|---|---|---|---|---|---|
| geometry only | 0.0001 | 0.3396 | 0.0988 | 0.681 | 0.030 | 59.5 |
| geometry only | 0.01 | 0.3342 | 0.0972 | 0.692 | 0.007 | 59.9 |
| geometry only | 0.1 | 0.3368 | 0.0975 | 0.692 | 0.028 | 60.0 |
| full model | 0.0001 | 0.3369 | 0.0982 | 0.703 | 0.044 | 59.3 |
| full model | 0.01 | 0.3279 | 0.0958 | 0.720 | 0.020 | 59.8 |
| full model | 0.1 | 0.3303 | 0.0957 | 0.718 | 0.029 | 59.9 |
| constant (goal rate of the other matches) |  | 0.3586 | 0.1020 | 0.308 | 0.000 | 60.0 |

Kept: **full model**, ridge 0.01 (lowest held-out log loss). Held-out xG totals 59.8 for 60 goals; if the xG values were exactly right, 95% of samples like this would produce 47–74 goals. With 60 goals, differences in the second decimal of AUC are noise.

**Extrapolated positions.** Shots split by whether any opponent within 20 m of the shooter was extrapolated at the shot frame (held-out xG):

| shots | n | goals | xG | log loss | AUC |
|---|---|---|---|---|---|
| no nearby opponent extrapolated | 294 | 29 | 32.2 | 0.2918 | 0.752 |
| some nearby opponents extrapolated | 230 | 31 | 27.6 | 0.3740 | 0.686 |

![xG calibration](../figs/w3_xg_calibration.png)

## Where keepers stand

The defending keeper's depth along the line from the goal centre to the ball, by the ball's distance from goal: one moment per second of every team possession (68,586 moments). The medians are `dsv.xg.TYPICAL_KEEPER_DEPTH`, the reference the guarded danger map compares the actual keeper with. Far from the ball the keeper is mostly off camera, so his position is SkillCorner's extrapolation.

| ball distance (m) | moments | keeper depth, median (m) | quartiles | offset from the ball line, median (m) | detected |
|---|---|---|---|---|---|
| 3.0 | 555 | 2.05 | 0.3–3.7 | 1.47 | 54% |
| 8.0 | 928 | 3.78 | 2.0–6.0 | 1.28 | 65% |
| 12.5 | 1,019 | 3.45 | 2.2–4.7 | 0.98 | 77% |
| 17.5 | 1,167 | 3.54 | 2.7–4.2 | 0.64 | 84% |
| 22.5 | 1,913 | 3.35 | 2.7–4.0 | 0.60 | 78% |
| 27.5 | 2,732 | 3.24 | 2.6–4.0 | 0.84 | 63% |
| 32.5 | 4,937 | 3.06 | 2.0–4.2 | 1.28 | 52% |
| 37.5 | 5,085 | 4.02 | 3.1–5.5 | 1.44 | 38% |
| 45.0 | 9,314 | 6.33 | 4.8–8.4 | 1.54 | 23% |
| 55.0 | 9,755 | 9.76 | 7.9–12.3 | 1.53 | 5% |
| 65.0 | 9,566 | 13.41 | 11.4–16.0 | 1.65 | 0% |
| 75.0 | 8,694 | 16.73 | 14.8–19.2 | 1.71 | 0% |
| 85.0 | 6,414 | 19.38 | 17.5–21.7 | 1.79 | 0% |
| 105.0 | 6,507 | 21.85 | 19.8–25.0 | 1.54 | 0% |

## When the goal is not guarded

The danger map that cover uses (`dsv.xg.xg_guarded`) is the typical map shifted by the difference the actual keeper and blockers make against a keeper standing where keepers stand for that ball position (table above) with nobody in the way, pressure at its typical value. A keeper up the pitch while the ball is far away changes nothing; a keeper out of his goal with the ball near it is an empty net. Constructed moments (central shots from the ball, not headers), against the map with a typical keeper and nobody in the way (`xg_from_here`):

| moment | xG | typical keeper, nobody in the way |
|---|---|---|
| 6 m out, central, keeper 1 m off his line | 0.35 | 0.39 |
| 6 m out, keeper at the halfway line (empty net) | 0.94 | 0.39 |
| 6 m out, keeper rounded (2 m behind the ball) | 0.94 | 0.39 |
| 6 m out, keeper stranded 3.5 m to the side | 0.45 | 0.39 |
| 6 m out, empty net but a defender on the line | 0.89 | 0.39 |
| 12 m out, empty net | 0.82 | 0.16 |
| 12 m out, empty net but a defender on the line | 0.55 | 0.16 |
| 12 m out, empty net but a defender at the post | 0.79 | 0.16 |
| 12 m out, empty net but two defenders on the line | 0.34 | 0.16 |
| 11 m out, keeper on his line | 0.15 | 0.18 |
| 11 m out, keeper rushing out, 2 m from the ball | 0.25 | 0.18 |
| 11 m out, two defenders in the shooting lane | 0.13 | 0.18 |
| 11 m out, keeper at the halfway line | 0.84 | 0.18 |
| 20 m out, keeper 1 m off his line | 0.06 | 0.07 |
| 20 m out, keeper at the halfway line | 0.63 | 0.07 |
| 20 m out, keeper at the halfway line, a defender on the line | 0.30 | 0.07 |
| 35 m out, keeper at the halfway line | 0.31 | 0.02 |
| 55 m out, keeper 9.5 m off his line (usual for the ball there) | 0.00 | 0.00 |
| 55 m out, keeper 25 m off his line | 0.01 | 0.00 |

The data hold almost no unguarded shots: in 20 of the 524 the keeper was more than 8 m from goal, and 1 of those scored. So the empty-net values come from the model's shape (the keeper terms, capped), not from empty nets in the data: they are the direction and rough size of the effect, not measured rates.

For the same reason, defenders guarding an unguarded goal count by geometry rather than by the fit. Where the keeper covers less of the mouth than a keeper in his usual place would (`dsv.xg.keeper_away`, 0 for a keeper doing his usual job, 1 for none), xG is scaled by the chance that a shot aimed at the middle of the largest open gap lands in it, against the gap the keeper alone leaves, with an angular aim error of 0.12 rad (`dsv.xg.AIM_ERROR`), to the power of that share. A defender on the line of an empty net then matters, more from far out than from close in and less near a post (rows above). This is a physical assumption, not a fit: fitted to the shots (strike quality times the chance of the gap), the same geometry predicts goals worse than their average rate, and the aim error runs to a degenerate 2 degrees.

A keeper rushing out raises xG in this model, as keepers far off their line did in the bulk of the data. Physically a keeper closing the shooter down covers more of the goal, but in the shots a keeper close to the shooter means a one-on-one: the 60 shots with the keeper within 5 m of the shooter scored 28%, against 11% for all shots. The data cannot separate the keeper narrowing the angle from the chance itself, so the model follows the data.

## An open-goal geometry, tested and not kept as a fitted feature

A physical alternative to the keeper terms: from the shot spot, every opponent between the ball and the goal covers the directions within their reach (keeper 1 m plus 0.15 m per metre of ball travel, up to 3 m; outfield players 0.5 m plus 0.05 m per metre, up to 1.5 m), and the shooter aims at the largest gap left. Its margin (half the gap, or minus the depth of cover if there is none) was tried as a feature, and as a floor on xG: a shot is at least as likely to score as it is to land in the gap with typical accuracy (angular error 0.12 rad). Held out by match:

| test | log loss | AUC |
|---|---|---|
| kept model | 0.3279 | 0.720 |
| kept model + margin | 0.3292 | 0.717 |
| margin in place of the keeper terms | 0.3319 | 0.702 |
| kept model with the floor (aim error 0.12 rad) | 0.4383 | 0.732 |

The margin adds nothing, and the floor is contradicted by the shots: on the 116 shots where the tracking shows a gap the floor expects 57 goals, the model 22, and 26 were scored. A gap in broadcast tracking at the shot frame is not an open goal: positions are approximate, the ball is often in the air, and the keeper is moving. So where keepers guard, the fitted model decides; the geometry is used only where the keeper is not guarding (above).

## Caveats

- 60 goals is a small sample for an xG model; the ridge penalty and the held-out choice keep it simple. The model is used for its shape (how danger rises toward goal), as the danger map and as the value of a shot in expected threat, more than for single-shot estimates.
- SkillCorner positions at the shot frame can be extrapolated (split above).
- Penalties are excluded from the model and set to 0.76 xG. SkillCorner does not label them; shots from the spot at the start of a short possession are treated as penalties.
- Goals are possessions followed by `goal_for`. A few goals in the final scores are not on a shot-tagged possession and so are missing here (see the README).

Outputs: `data/derived/skillcorner_shots_xg.csv` (one row per shot, in-sample and held-out xG), `data/derived/xg_model.json` (coefficients).