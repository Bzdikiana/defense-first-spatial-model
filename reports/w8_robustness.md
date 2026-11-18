# How big, how firm, whose trait

Three follow-ups to the two-part model ([w6_two_part.md](w6_two_part.md)), all on the xG-from-here cover (`scripts/17_robustness.py`).

## 1. Other horizons

The model was built for a shot within 5 s. The same held-out test (leave one match out, 95% match bootstrap; baseline: ball situation, time in possession, defenders goal-side, phase) with the window shortened and lengthened. Negative differences mean cover helps.

| shot within | phase control | frames (rate) | log loss without → with cover | difference [95%] | AUC without → with | cover coefficient |
|---|---|---|---|---|---|---|
| 3 s | phase the possession started in | 308,004 (2.0%) | 0.0616 → 0.0599 | -0.0017 [-0.0023, -0.0010] | 0.950 → 0.955 | -1.02 |
| 5 s | phase the possession started in | 308,004 (3.3%) | 0.0961 → 0.0935 | -0.0026 [-0.0035, -0.0017] | 0.922 → 0.929 | -0.99 |
| 10 s | phase the possession started in | 308,004 (5.9%) | 0.1762 → 0.1730 | -0.0032 [-0.0044, -0.0020] | 0.846 → 0.853 | -0.82 |
| 5 s | phase at the moment itself | 308,004 (3.3%) | 0.0887 → 0.0873 | -0.0014 [-0.0022, -0.0006] | 0.937 → 0.941 | -0.90 |

With the published baseline the interval excludes zero at 3 s, 5 s, 10 s (all three).

**A stricter control.** The published baseline knows the phase of play the possession started in. SkillCorner also labels the phase at every moment (create, finish, quick break, ...), which already describes how set the defense is. With that as the control instead, cover's contribution at 5 s goes from -0.0026 to -0.0014 [-0.0022, -0.0006]: smaller, and still clear of zero. Part of what cover measures is what the phase label already says; the rest is new.

## 2. The size of the effect, in shots

The fitted coefficient (-1.04 per unit of logit cover, odds × 0.35) is hard to picture. In the final third (85,866 moments), take the cover a typical defense holds for each situation and shift it to the lower and to the upper quartile of what defenses actually held relative to typical (at the median situation: 64% against 75% of the reachable danger covered):

| defense | chance of a shot in the next 5 s, final third |
|---|---|
| lower-quartile cover | 11.8% |
| upper-quartile cover | 7.5% |
| observed, all defenses | 10.6% |

Summed over a match, a defense that held upper-quartile instead of lower-quartile cover whenever the ball was in its final third would be expected to concede about **3.6 fewer shots per match** (teams concede 13.2 on average here). Read it as a ceiling: the quartiles are of single moments, and no team sits at the upper quartile at every moment (between whole team-matches the spread is far smaller, standard deviation 0.9 shots, section 3). It is also what the model's association implies, not an experiment: defenses with more cover may differ in other ways.

## 3. Is cover a team trait?

Shots prevented against a typical defense in the same situations, model fitted without the match (`data/derived/team_cover.csv`). Across the 40 team-matches it ranges from -2.7 to +1.1 shots (standard deviation 0.9).

**Zero is not the average.** The average team-match is -0.79 shots. "Typical" is the cover a defense holds on average for the situation, and the gap between actual and typical cover does average zero (+0.000 on the logit scale, standard deviation 0.39). But in the model a lapse below typical costs more shots than the same surplus above it saves, so a defense that swings around typical, as every real one does, concedes more than one holding exactly typical cover at every moment. Compare a team with the average, not with zero.

| defending team | matches | shots prevented per match | against the average team-match | per 100 possessions defended |
|---|---|---|---|---|
| Melbourne City FC | 3 | +0.20 | +0.99 | +0.24 |
| Auckland FC | 7 | -0.03 | +0.76 | -0.03 |
| Central Coast Mariners Football Club | 4 | -0.40 | +0.38 | -0.47 |
| Brisbane Roar FC | 3 | -0.45 | +0.33 | -0.51 |
| Western United | 4 | -0.70 | +0.09 | -0.66 |
| Perth Glory Football Club | 2 | -0.82 | -0.03 | -0.93 |
| Wellington Phoenix FC | 3 | -1.14 | -0.35 | -1.21 |
| Sydney Football Club | 2 | -1.37 | -0.58 | -1.33 |
| Melbourne Victory Football Club | 4 | -1.19 | -0.41 | -1.35 |
| Macarthur FC | 2 | -1.49 | -0.70 | -1.63 |
| Western Sydney Wanderers FC | 2 | -1.42 | -0.63 | -1.64 |
| Adelaide United Football Club | 3 | -1.68 | -0.89 | -1.68 |
| Newcastle United Jets FC | 1 | -2.74 | -1.95 | -3.08 |

Splitting each team's matches into alternate halves (12 teams with at least two matches), the two halves correlate +0.18 [-0.39, +0.66] across teams. Shuffling team labels across team-matches gives a spread of team means at least as large as the observed one 18% of the time. So with one to seven matches per team, a team's cover against typical cannot be told apart from match-to-match variation (opponent, game state): the table describes these matches, it does not rank the teams.

