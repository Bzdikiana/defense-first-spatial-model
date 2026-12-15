# What did the press do?

Every on-ball engagement SkillCorner records during an opponent possession (a defender pressing the ball carrier) is measured 3 s after the decision to press, against what typically happens from the same situation. Unit: the two-part model's chance of a shot in the next 5 s, with a won ball or a ball out of play counting as no danger and a shot as certain danger (`dsv/counterfactual.py`, `scripts/12_pressing.py`).

- **On the ball**: how much less dangerous the ball's position is than is typical from that situation, scored with a typical defense around it. Forcing the carrier back, winning the ball or kicking it out show up here.
- **In the shape**: how much better the defense covers the danger at that moment than a typical defense would with the ball where it now is, relative to what is typical after such situations. Space opened behind a press shows up here.
- **Total**: the two together; positive means the attack ended up less likely to shoot than is typical.

"Typical" comes from all moments in the other 19 matches, pressed or not, with the same ball situation, cover, time in possession, defenders goal-side and phase of play. Units: shots prevented per 100 presses. The decision point is 1 s before SkillCorner's engagement starts (the presser is then a median 9 m from the ball). Intervals: 95% match bootstrap.

**14,872 presses.** Mean on the ball -1.36, in the shape -0.03, total -1.39 per 100; 75% left the attack worse off than typical; 17% ended with the ball won or out of play within 3 s, 3.2% with a shot.

## Against SkillCorner's outcome flags

SkillCorner flags the outcome of each engagement from its own tracking rules, independently of this model.

| SkillCorner outcome | presses | on the ball | in the shape | total | attack worse off than typical | ball won or out by 3 s |
|---|---|---|---|---|---|---|
| beaten | 311 | -16.36 [-19.56, -13.41] | -1.18 [-1.87, -0.56] | -17.54 [-20.85, -14.09] | 22% | 10% |
| stopped danger | 195 | +2.76 [-0.68, +6.26] | +0.00 [-0.55, +0.55] | +2.76 [-0.77, +6.41] | 57% | 36% |
| reduced danger | 424 | +5.06 [+2.16, +8.16] | -0.54 [-1.18, +0.03] | +4.52 [+1.40, +7.43] | 61% | 28% |
| forced backward | 871 | +1.86 [+1.56, +2.17] | +0.07 [+0.03, +0.11] | +1.93 [+1.62, +2.23] | 96% | 0% |
| no flagged outcome | 13,071 | -1.48 [-1.87, -1.07] | +0.00 [-0.05, +0.05] | -1.48 [-1.86, -1.08] | 76% | 17% |

![press value](../figs/w7_press_value.png)

## By type and by zone

| SkillCorner subtype | presses | on the ball | in the shape | total | attack worse off than typical | ball won or out by 3 s |
|---|---|---|---|---|---|---|
| counter_press | 1,369 | +0.05 [-0.18, +0.28] | -0.03 [-0.14, +0.06] | +0.02 [-0.27, +0.29] | 84% | 7% |
| other | 2,063 | -3.54 [-4.62, -2.56] | -0.09 [-0.21, +0.04] | -3.63 [-4.74, -2.59] | 64% | 20% |
| pressing | 3,647 | +0.40 [+0.34, +0.46] | +0.03 [+0.01, +0.04] | +0.42 [+0.36, +0.49] | 93% | 11% |
| pressure | 4,059 | -0.44 [-1.00, +0.13] | -0.03 [-0.11, +0.05] | -0.47 [-1.05, +0.09] | 76% | 20% |
| recovery_press | 3,734 | -3.38 [-4.00, -2.71] | -0.07 [-0.22, +0.07] | -3.45 [-4.12, -2.74] | 59% | 20% |

| ball at the decision | presses | on the ball | in the shape | total | attack worse off than typical | ball won or out by 3 s |
|---|---|---|---|---|---|---|
| high (opponent's third) | 3,832 | +0.02 [+0.01, +0.02] | +0.01 [+0.01, +0.02] | +0.03 [+0.02, +0.04] | 89% | 20% |
| middle third | 6,810 | -0.32 [-0.56, -0.10] | -0.05 [-0.14, +0.03] | -0.37 [-0.65, -0.10] | 77% | 15% |
| own third | 4,230 | -4.27 [-5.43, -3.15] | -0.05 [-0.20, +0.09] | -4.31 [-5.53, -3.18] | 60% | 17% |

The own third dominates: a press there is a last line of defense, and its outcomes swing between a cleared ball and a shot. Far from goal the immediate danger is small either way; the main point of a high press, winning the ball for your own attack, is not counted by a measure of danger conceded; [w8_press_payoff.md](w8_press_payoff.md) follows every press in both directions.

## By team

| pressing team | matches | presses | on the ball | in the shape | total | total vs same type and zone |
|---|---|---|---|---|---|---|
| Newcastle United Jets FC | 1 | 441 | +0.84 | -0.22 | +0.62 | +2.11 |
| Melbourne City FC | 3 | 943 | +0.18 [-0.35, +0.62] | +0.19 [+0.15, +0.26] | +0.36 [-0.09, +0.79] | +1.18 |
| Perth Glory Football Club | 2 | 848 | -0.40 | -0.02 | -0.42 | +1.28 |
| Macarthur FC | 2 | 775 | -0.74 | -0.23 | -0.97 | +0.33 |
| Adelaide United Football Club | 3 | 1,177 | -1.00 [-1.95, -0.14] | -0.43 [-0.60, -0.34] | -1.42 [-2.55, -0.50] | +0.30 |
| Auckland FC | 7 | 2,566 | -1.76 [-2.35, -1.21] | +0.26 [+0.09, +0.42] | -1.50 [-2.17, -0.93] | -0.30 |
| Central Coast Mariners Football Club | 4 | 1,539 | -1.41 [-2.74, -0.21] | -0.12 [-0.32, +0.05] | -1.53 [-2.86, -0.29] | -0.07 |
| Sydney Football Club | 2 | 756 | -1.59 | +0.01 | -1.59 | -0.33 |
| Melbourne Victory Football Club | 4 | 1,223 | -1.44 [-3.39, +0.72] | -0.17 [-0.37, +0.00] | -1.61 [-3.77, +0.67] | -0.16 |
| Western Sydney Wanderers FC | 2 | 705 | -1.55 | -0.12 | -1.67 | -0.26 |
| Brisbane Roar FC | 3 | 1,064 | -1.87 [-2.59, -1.19] | +0.13 [-0.01, +0.24] | -1.74 [-2.35, -1.20] | -0.34 |
| Western United | 4 | 1,665 | -1.88 [-2.37, -1.45] | -0.13 [-0.46, +0.05] | -2.02 [-2.39, -1.79] | -0.77 |
| Wellington Phoenix FC | 3 | 1,170 | -2.36 [-3.67, -0.72] | +0.01 [-0.36, +0.19] | -2.36 [-3.49, -1.07] | -0.50 |

Intervals only for teams in at least 3 of the 20 matches.

## Players: role, not yet individual skill

Raw values mostly sort players by where they press: per position group (all presses),

| position | presses | share in own third | total | vs same type and zone |
|---|---|---|---|---|
| Central Defender | 1,229 | 48% | -9.42 | -6.85 |
| Full Back | 2,204 | 38% | -1.63 | +0.18 |
| Midfield | 4,971 | 31% | -1.43 | +0.08 |
| Other | 402 | 25% | -1.09 | +0.19 |
| Wide Attacker | 2,914 | 26% | +0.24 | +1.51 |
| Center Forward | 3,152 | 13% | +0.43 | +0.99 |

Central defenders stand out even against presses of the same type in the same zone. When they engage they are usually the last defender, so a lost duel is a chance at goal; comparing with typical play from the same ball situation does not see that role.

So players are compared on each press **against presses of the same SkillCorner type in the same zone** ("relative"). Players with at least 30 presses (164); 95% bootstrap intervals over their presses. **Is it a stable trait?** Splitting each player's presses into alternate halves, the correlation of the two halves' means across players is 0.39 for the relative value (Spearman-Brown reliability of a player's full mean 0.57); -0.02 (-0.05) after also removing position-group means. For the raw total it is 0.48, much of it position.

**Within a position group the two halves barely agree**, so with 20 matches a player's pressing value cannot yet be told apart from noise once their role is accounted for. The table is shown for transparency, not as a ranking; a season of data per player would be needed.

| player | team | position | presses | in own third | relative [95%] | total | on the ball | in the shape |
|---|---|---|---|---|---|---|---|---|
| Leonardo de Souza Sena | Sydney Football Club | Midfield | 34 | 24% | +5.04 [+0.67, +11.13] | +3.88 | +3.81 | +0.06 |
| Callum Timmins | Newcastle United Jets FC | Midfield | 41 | 44% | +4.91 [-0.86, +11.18] | +3.06 | +3.32 | -0.26 |
| Dean Bosnjak | Macarthur FC | Wide Attacker | 40 | 42% | +4.84 [+1.69, +7.85] | +2.70 | +2.37 | +0.33 |
| Sam Sutton | Wellington Phoenix FC | Full Back | 73 | 37% | +4.78 [+0.93, +8.20] | +2.98 | +3.31 | -0.33 |
| Joel  Anasmo | Perth Glory Football Club | Wide Attacker | 32 | 53% | +4.62 [+2.40, +7.00] | +2.45 | +1.83 | +0.62 |
| Lachlan Wales | Perth Glory Football Club | Wide Attacker | 30 | 30% | +4.13 [+1.84, +6.85] | +3.08 | +3.20 | -0.13 |
| Fabian Talladira | Adelaide United Football Club | Full Back | 38 | 63% | +4.01 [-1.43, +9.65] | +0.62 | +1.55 | -0.93 |
| Bozhidar Kraev | Western Sydney Wanderers FC | Wide Attacker | 60 | 30% | +3.93 [+2.13, +6.12] | +2.69 | +2.78 | -0.09 |
| Roderick Jefferson Gonçalves Miranda | Melbourne Victory Football Club | Central Defender | 35 | 51% | -8.65 [-17.77, -0.27] | -11.45 | -11.89 | +0.44 |
| Brian Kaltak | Central Coast Mariners Football Club | Central Defender | 70 | 47% | -8.78 [-14.81, -2.96] | -11.58 | -10.41 | -1.17 |
| Panagiotis Kikianis | Adelaide United Football Club | Central Defender | 51 | 53% | -9.47 [-17.63, -1.61] | -12.66 | -10.77 | -1.88 |
| Brendan Hamill | Melbourne Victory Football Club | Central Defender | 30 | 47% | -9.52 [-16.92, -2.07] | -12.52 | -11.37 | -1.15 |
| Scott Wootton | Wellington Phoenix FC | Central Defender | 47 | 74% | -9.60 [-19.64, +0.13] | -13.40 | -12.21 | -1.20 |
| Dylan Leonard | Western United | Central Defender | 71 | 48% | -11.28 [-18.20, -4.88] | -14.10 | -13.68 | -0.42 |
| Nando Pijnaker | Auckland FC | Central Defender | 54 | 44% | -11.36 [-18.40, -4.90] | -13.79 | -14.35 | +0.56 |
| James Donachie | Western United | Central Defender | 34 | 38% | -14.55 [-25.44, -3.56] | -17.10 | -15.08 | -2.02 |

## Two presses

![cases](../figs/w7_press_cases.png)

## Why not "what if they had held their position?"

The brief's first design moved only the presser: same moment, presser carried back into the shape (their position at the decision, moved along with their teammates), everyone else and the ball where they really were. Over 11,947 presses still live 3 s later, that comparison says pressing gave better cover than holding 59% of the time (mean -0.08 shots per 100 against pressing; holding from 2 s before instead: -0.10, correlation 0.95; dropping toward goal instead: +0.00). The reason is built in: the teammates who shifted to cover for the presser stay where they are, so a presser who "holds" only duplicates their cover and nobody is near the ball. A fair counterfactual would have to move the whole defense, which needs a model of how teams reorganize. Measuring against typical play from the same situation sidesteps that, at the price below.

## Limits

- The grade compares what happened with what is typical, so a single press's value includes the luck of how it went; averages over many presses (player, team, zone) are the measurement, single presses are illustrations.
- Defenders choose when to press, so "typical play from the same situation" is not a randomized comparison; the situation features (ball, cover, time, defenders goal-side, phase) remove only what they describe.
- SkillCorner's engagements include light pressure as well as full presses ("no flagged outcome" is most of them).
