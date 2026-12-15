# How big, how firm, whose trait

Three follow-ups to the two-part model ([w6_two_part.md](w6_two_part.md)), all on the xG-from-here cover (`scripts/17_robustness.py`).

## 1. Other horizons

The model was built for a shot within 5 s. The same held-out test (leave one match out, 95% match bootstrap; baseline: ball situation, time in possession, defenders goal-side, phase) with the window shortened and lengthened. Negative differences mean cover helps.

| shot within | phase control | frames (rate) | log loss without → with cover | difference [95%] | AUC without → with | cover coefficient |
|---|---|---|---|---|---|---|
| 3 s | phase the possession started in | 308,003 (2.0%) | 0.0530 → 0.0525 | -0.0005 [-0.0008, -0.0001] | 0.966 → 0.968 | -0.70 |
| 5 s | phase the possession started in | 308,003 (3.3%) | 0.0863 → 0.0854 | -0.0009 [-0.0015, -0.0003] | 0.942 → 0.944 | -0.75 |
| 10 s | phase the possession started in | 308,003 (5.9%) | 0.1650 → 0.1638 | -0.0011 [-0.0019, -0.0004] | 0.870 → 0.873 | -0.58 |
| 5 s | phase at the moment itself | 308,003 (3.3%) | 0.0844 → 0.0836 | -0.0007 [-0.0013, -0.0002] | 0.946 → 0.948 | -0.69 |

With the published baseline the interval excludes zero at 3 s, 5 s, 10 s (all three).

**A stricter control.** The published baseline knows the phase of play the possession started in. SkillCorner also labels the phase at every moment (create, finish, quick break, ...), which already describes how set the defense is. With that as the control instead, cover's contribution at 5 s goes from -0.0009 to -0.0007 [-0.0013, -0.0002]: smaller, and still clear of zero. Part of what cover measures is what the phase label already says; the rest is new.

## 2. The size of the effect, in shots

The fitted coefficient (-0.78 per unit of logit cover, odds × 0.46) is hard to picture. In the final third (85,865 moments), take the cover a typical defense holds for each situation and shift it to the lower and to the upper quartile of what defenses actually held relative to typical (at the median situation: 64% against 75% of the reachable danger covered):

| defense | chance of a shot in the next 5 s, final third |
|---|---|
| lower-quartile cover | 11.8% |
| upper-quartile cover | 8.8% |
| observed, all defenses | 10.6% |

Summed over a match, a defense that held upper-quartile instead of lower-quartile cover whenever the ball was in its final third would be expected to concede about **2.5 fewer shots per match** (teams concede 13.2 on average here). Read it as a ceiling: the quartiles are of single moments, and no team sits at the upper quartile at every moment (between whole team-matches the spread is far smaller, standard deviation 0.6 shots, section 3). It is also what the model's association implies, not an experiment: defenses with more cover may differ in other ways.

## 3. Is cover a team trait?

Shots prevented against a typical defense in the same situations, model fitted without the match (`data/derived/team_cover.csv`). Across the 40 team-matches it ranges from -1.5 to +1.2 shots (standard deviation 0.6).

**Zero is not the average.** The average team-match is -0.24 shots. "Typical" is the cover a defense holds on average for the situation, and the gap between actual and typical cover does average zero (+0.000 on the logit scale, standard deviation 0.37). But in the model a lapse below typical costs more shots than the same surplus above it saves, so a defense that swings around typical, as every real one does, concedes more than one holding exactly typical cover at every moment. Compare a team with the average, not with zero.

| defending team | matches | shots prevented per match | against the average team-match | per 100 possessions defended |
|---|---|---|---|---|
| Auckland FC | 7 | +0.41 | +0.66 | +0.44 |
| Melbourne City FC | 3 | +0.13 | +0.37 | +0.15 |
| Wellington Phoenix FC | 3 | +0.01 | +0.26 | +0.01 |
| Brisbane Roar FC | 3 | -0.04 | +0.20 | -0.05 |
| Western United | 4 | -0.21 | +0.03 | -0.20 |
| Perth Glory Football Club | 2 | -0.33 | -0.08 | -0.37 |
| Western Sydney Wanderers FC | 2 | -0.38 | -0.14 | -0.44 |
| Central Coast Mariners Football Club | 4 | -0.48 | -0.24 | -0.56 |
| Melbourne Victory Football Club | 4 | -0.62 | -0.37 | -0.70 |
| Sydney Football Club | 2 | -0.77 | -0.53 | -0.75 |
| Newcastle United Jets FC | 1 | -0.67 | -0.43 | -0.76 |
| Macarthur FC | 2 | -0.76 | -0.52 | -0.84 |
| Adelaide United Football Club | 3 | -0.85 | -0.61 | -0.86 |

Splitting each team's matches into alternate halves (12 teams with at least two matches), the two halves correlate +0.31 [-0.22, +0.67] across teams. Shuffling team labels across team-matches gives a spread of team means at least as large as the observed one 30% of the time. So with one to seven matches per team, a team's cover against typical cannot be told apart from match-to-match variation (opponent, game state): the table describes these matches, it does not rank the teams.

