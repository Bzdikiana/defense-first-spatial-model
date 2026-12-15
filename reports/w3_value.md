# Week 3: danger and accessibility

Threat Conceded weights the attacking team's pitch control by **danger** V(x) (how much a location is worth) and **accessibility** A(x | ball) (how likely the ball is to go there next). Both are fitted on the 20 SkillCorner open-data matches. Code: `dsv/value.py`; script: `scripts/05_value.py`.

## Danger: expected threat

Markov xT (Singh 2018) on 12 x 8 zones from 26,164 actions in player possessions (526 shots; 84% of moves kept the ball). Each possession contributes a carry (start to end, if at least 3 m) and a release (a shot, or a move to where the team's next possession starts; failed if the other team gets the ball). A zone's shot value is the xG model's value for a typical A-League shot from the zone centre (median blockers, keeper position and pressure; not a header), which avoids sparse zone-level goal counts.

The grid's maximum is 0.305, in the zones just in front of goal, where the shot value comes from the xG model rather than from sparse goal counts.

Does a possession's starting xT rank whether that team possession produces a shot? (18,697 player possessions, 8% in team possessions that led to a shot; the A-League fit is out of fold by match.)

| model | AUC |
|---|---|
| xT fitted on A-League, interpolated (used for TC; out of fold) | 0.859 |
| xT fitted on A-League, zone value (out of fold) | 0.856 |
| xG of a typical shot from here | 0.861 |
| distance to goal (closer = higher) | 0.861 |

All danger surfaces rank possessions within about 0.01 AUC of each other, and none clearly beats plain distance to goal: for this question, closeness to goal explains nearly everything, and finer xT grids (16 x 12, 24 x 16) do not change that. xT is kept as V because it values every location (including progression through midfield) in goal units. Whether the choice of V matters for Threat Conceded is tested where it counts, in the Week 5 shot-prediction gate, by rebuilding TC with each surface.

![xT](../figs/w3_xt.png)

## Accessibility: where the ball goes next

16,785 transitions: the ball at a possession's release to the ball where the next possession (either team) starts, in the releasing team's attacking frame. Shots and gaps over 10 s are excluded. Each model is truncated to the pitch (closed form for axis-aligned Gaussians) and scored by held-out log-likelihood per transition (match-grouped 5-fold).

| model | held-out log-likelihood |
|---|---|
| isotropic Gaussian (Spearman-style) | -7.7063 |
| forward-shifted Gaussian | -7.6671 |
| 2-component mixture (selected) | -7.5744 |
| 3-component mixture | -7.5750 |

The selected model beats the isotropic Gaussian in 20 of 20 matches. Fitted on all transitions:

| component | weight | forward shift (m) | spread along x (m) | spread across (m) |
|---|---|---|---|---|
| 1 | 0.76 | 1.1 | 8.9 | 12.0 |
| 2 | 0.24 | 17.6 | 21.1 | 20.1 |

Most next touches are short and roughly centred on the ball; a minority are long and played forward. A single Gaussian has to compromise between the two.

![transition](../figs/w3_transition.png)

**The carrier's run.** The ball tends to go the way the player on it has been running. On top of the selected model, A_run(x) is proportional to A(x)^a exp(b along(x)), where along(x) is the speed of the releasing team's player nearest the ball towards x, over 8 m/s, measured from his positions over the 0.4 s before the release only (`dsv.value.CarrierRun`). Fitted as a choice among 2 m cells: a = 0.98, b = 3.38, so a carrier running at 8 m/s makes a spot straight ahead of him 29 times as likely as a spot as far away to his side. Held out by match, the log-likelihood per transition on the same cells goes from -6.185 to -5.926, +0.260 [+0.240, +0.280]: +0.357 when the carrier was moving faster than 2 m/s (58% of transitions), +0.123 otherwise. Threat Conceded's cover keeps A: weighting cover by where the attack is likely to play washes out the defense's part (a prototype did worse at predicting shots). The run enters the ball's situation in the two-part model instead (`dsv.defense.situation_features`, [w6_two_part.md](w6_two_part.md)).

## Putting it together on one frame

Attacking control uses `SKILLCORNER_OPEN_DATA`. Threat Conceded for the frame is the sum over cells of control x V x A. A sums to 1, so TC is the expected xT of where the ball goes next, counted only where the attack would control it.

Frame 60623 (21/22 players detected): TC = 0.0111 xT.

![decomposition](../figs/w3_tc_decomposition.png)

## Why Threat Conceded's offside rule is soft

A natural refinement is to drop attackers in offside positions (in the opponents' half, ahead of the ball and of the second-last defender) from attacking control. Checked against the referee, for passes to a receiver in the opponents' half, using positions at the pass frame:

| passes | n | receiver in offside position | any attacker in offside position |
|---|---|---|---|
| called offside | 51 | 11.8% | 35.3% |
| completed | 6,181 | 1.5% | 25.1% |

Broadcast tracking cannot place players precisely enough along the pitch to judge offside, which is decided by centimetres: even when the receiver was detected, the tracking puts them in an offside position in 6% of called offsides (n=36). A hard rule would mostly remove the wrong players at the close calls. So the rule is soft (`dsv.threat.onside`): an attacker beyond the line counts as onside with probability Phi((line + 1 m - x) / 1 m), 84% level with the line, 50% a metre beyond it, 2% three metres beyond. Clear offsides, an attacker standing well beyond the line while the ball is elsewhere, are taken out of the attack's control; close calls count in part. Taken out, what he would have reached goes to whoever reaches it next (`dsv.threat.control_onside`).

## Caveats

- xT is fitted on 20 matches; zones far from goal rest on many actions, zones in the box on few. The xG-based shot value keeps those zones stable.
- The transition model ignores who has the ball and the game state, apart from the carrier's run; Week 4 can test whether conditioning on phase of play helps.
- V is the value of the ball being at x for the team in possession; TC does not yet account for what the attack does after reaching x beyond that.

Outputs: `data/derived/value_fit.json` (xT grid, transition and carrier's-run parameters).