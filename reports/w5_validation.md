# Does Threat Conceded predict shots?

**Result: NOT PASSED** the pre-declared test: Threat Conceded must beat every baseline on held-out log loss, with the 95% match-bootstrap interval of the difference below zero.

Unit: 2,931 team possessions from 20 matches that have frames at least 2 s before any shot; 416 (14.2%) produced a shot or goal. Each model is a logistic regression with the same controls (log possession length, first phase of play, mean defenders goal-side, where the possession started) plus one danger measure, taken as its peak at least 2 s before any shot so the shot itself cannot drive it. Every prediction is for a match the model did not see (leave-one-match-out). Script: `scripts/07_validation.py`.

## Main comparison

| model (controls + ...) | log loss | Brier | AUC | ECE |
|---|---|---|---|---|
| controls only | 0.3146 | 0.0999 | 0.842 | 0.032 |
| ball distance to goal (closest point) | 0.2831 | 0.0953 | 0.885 | 0.056 |
| reachable danger (ball location only) | 0.2896 | 0.0966 | 0.879 | 0.053 |
| raw space conceded (m², unweighted) | 0.3092 | 0.0998 | 0.850 | 0.036 |
| control × xT, no reachability (Fernández-style) | 0.2963 | 0.0968 | 0.864 | 0.032 |
| Threat Conceded with nearest-player-wins | 0.2987 | 0.0977 | 0.872 | 0.045 |
| **Threat Conceded** | 0.2880 | 0.0954 | 0.882 | 0.047 |

Threat Conceded minus each alternative (negative log loss and positive AUC favour Threat Conceded):

| vs | Δ log loss [95% interval] | Δ AUC [95% interval] |
|---|---|---|
| ball distance to goal (closest point) | +0.0049 [+0.0013, +0.0085] | -0.004 [-0.008, +0.000] |
| reachable danger (ball location only) | -0.0016 [-0.0048, +0.0019] | +0.003 [-0.000, +0.007] |
| raw space conceded (m², unweighted) | -0.0212 [-0.0284, -0.0139] | +0.032 [+0.023, +0.040] |
| control × xT, no reachability (Fernández-style) | -0.0084 [-0.0144, -0.0030] | +0.017 [+0.011, +0.024] |
| Threat Conceded with nearest-player-wins | -0.0107 [-0.0141, -0.0077] | +0.010 [+0.006, +0.014] |
| controls only | -0.0267 [-0.0357, -0.0179] | +0.039 [+0.029, +0.051] |

![comparison](../figs/w5_comparison.png)

## Does the defense's shape add anything beyond where the ball is?

Reachable danger depends only on the ball's location. Adding Threat Conceded on top of it (same controls) changes held-out log loss by -0.0017 [-0.0041, +0.0010] and AUC by +0.003 [+0.000, +0.005]. An interval below zero for log loss means the defense's control of the space adds information that ball location alone does not have.

![calibration](../figs/w5_calibration.png)

## Post hoc: after seeing the main result

These two analyses were added after the pre-declared test failed. They do not change its verdict.

**A. On top of the best baseline.** Controls plus ball distance to goal, then adding ball-location danger or Threat Conceded. If Threat Conceded adds more than ball-location danger, the extra comes from the defense's control of the space.

| model (controls + ball distance + ...) | log loss | AUC |
|---|---|---|
| nothing more | 0.2831 | 0.885 |
| reachable danger | 0.2774 | 0.891 |
| Threat Conceded | 0.2834 | 0.885 |

| comparison | Δ log loss [95% interval] | Δ AUC [95% interval] |
|---|---|---|
| + reachable danger vs ball distance alone | -0.0057 [-0.0081, -0.0033] | +0.005 [+0.003, +0.008] |
| + Threat Conceded vs ball distance alone | +0.0003 [-0.0003, +0.0009] | -0.000 [-0.001, +0.000] |
| + Threat Conceded vs + reachable danger | +0.0060 [+0.0034, +0.0087] | -0.005 [-0.009, -0.003] |

**B. Danger surface chosen fairly.** In each fold the danger surface (A-League xT or xG from here) is chosen on the training matches only, then the held-out match is predicted with it. Chosen: xG from here in 20 of 20 folds. Held-out log loss 0.2792, AUC 0.887. Against ball distance to goal: Δ log loss -0.0040 [-0.0070, -0.0009], Δ AUC +0.001 [-0.003, +0.004].

**C. Is the xG-from-here gain the defense, or a better ball-location map?** Reachable danger built with the same map (ball position only, no pitch control) against Threat Conceded built with it:

| model (controls + ...) | log loss | AUC |
|---|---|---|
| nothing more | 0.3146 | 0.842 |
| reachable danger (xG from here) | 0.2838 | 0.882 |
| Threat Conceded (xG from here) | 0.2792 | 0.887 |

| comparison | Δ log loss [95% interval] | Δ AUC [95% interval] |
|---|---|---|
| Threat Conceded vs its reachable danger (separately) | -0.0046 [-0.0074, -0.0016] | +0.004 [+0.001, +0.008] |
| reachable danger + Threat Conceded vs reachable danger alone | -0.0044 [-0.0073, -0.0012] | +0.004 [+0.001, +0.008] |
| reachable danger alone vs ball distance | +0.0007 [-0.0005, +0.0018] | -0.003 [-0.005, -0.002] |

## Sensitivity

Same test, rebuilding Threat Conceded with other ingredients:

| version | log loss | AUC |
|---|---|---|
| Threat Conceded (A-League xT, fitted next-ball model) | 0.2880 | 0.882 |
| with xG-from-here as danger | 0.2792 | 0.887 |
| with a single-Gaussian next-ball model | 0.2874 | 0.881 |

**Tracking quality.** Restricted to possessions where extrapolated players hold at most the median share (38%) of the defense's weighted control:

| model | log loss | AUC |
|---|---|---|
| controls only | 0.3995 | 0.820 |
| + reachable danger | 0.3846 | 0.840 |
| + Threat Conceded | 0.3833 | 0.841 |

## xG

Among possessions with a shot, Spearman correlation with the possession's xG: Threat Conceded 0.34; reachable danger 0.29.

| peak Threat Conceded decile | possessions | shot or goal | share of all xG |
|---|---|---|---|
| 1 | 294 | 0.0% | 0.0% |
| 2 | 293 | 0.0% | 0.0% |
| 3 | 293 | 0.3% | 0.1% |
| 4 | 293 | 0.0% | 0.0% |
| 5 | 293 | 1.4% | 1.6% |
| 6 | 293 | 7.5% | 2.6% |
| 7 | 293 | 14.7% | 6.7% |
| 8 | 293 | 31.7% | 18.1% |
| 9 | 293 | 43.0% | 31.7% |
| 10 | 293 | 43.3% | 39.3% |

## Frame level

308,004 frames; 3.3% are followed by a shot within 5 s. Same approach (controls: time into the possession, defenders goal-side, ball position, phase), leave-one-match-out:

| model (controls + ...) | log loss | AUC |
|---|---|---|
| controls only | 0.1111 | 0.880 |
| ball distance to goal | 0.0994 | 0.919 |
| reachable danger (ball location only) | 0.1032 | 0.910 |
| raw space conceded | 0.1111 | 0.879 |
| control × xT, no reachability | 0.1094 | 0.886 |
| Threat Conceded with nearest-player-wins | 0.1080 | 0.894 |
| Threat Conceded | 0.1035 | 0.908 |

Threat Conceded minus each alternative (at frame level the AUC difference has no interval):

| vs | Δ log loss [95% interval] | Δ AUC |
|---|---|---|
| ball distance to goal | +0.0041 [+0.0018, +0.0064] | -0.011 |
| reachable danger (ball location only) | +0.0002 [-0.0015, +0.0019] | -0.002 |
| raw space conceded | -0.0076 [-0.0093, -0.0059] | +0.029 |
| control × xT, no reachability | -0.0059 [-0.0070, -0.0047] | +0.022 |
| Threat Conceded with nearest-player-wins | -0.0045 [-0.0055, -0.0035] | +0.014 |

Frames within a possession are strongly correlated; the match bootstrap accounts for this at the match level.

## Caveats

- The baselines share the same pitch-control and next-ball computations where relevant, so they isolate one ingredient at a time.
- Very short possessions (no frame 2 s before a shot or the end) are excluded.
- Velocities use ±0.3 s of smoothing; the 2 s lookback keeps this well clear of the shot.
- 20 matches: differences are judged by match-bootstrap intervals, not by point estimates.