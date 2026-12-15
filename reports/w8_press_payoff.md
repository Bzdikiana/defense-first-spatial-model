# What does a press win?

The pressing grade in [w7_pressing.md](w7_pressing.md) counts only the danger a press concedes, so it cannot see the main point of a high press: winning the ball for your own attack. Here every press is followed in both directions with realized outcomes. Within 15 s of the decision to press (`scripts/15_press_payoff.py`, `dsv.counterfactual.shots_within`):

- **Shots prevented**: how much less often the team in possession shot than is typical from the same situation.
- **Shots created**: how much more often the pressing team itself shot than is typical from the same situation.
- **Net**: the two together.

"Typical" is fitted on all moments of the other 19 matches, pressed or not, with the same situation features as the pressing grade (ball, cover, time in possession, defenders goal-side, phase). Units: shots per 100 presses; intervals: 95% match bootstrap. Across all moments, the team in possession shoots within 15 s 8.2% of the time and the defending team 0.7%.

**14,872 presses.** Shots prevented -1.79 [-3.10, -0.54], shots created +0.19 [-0.03, +0.42], net -1.60 [-2.83, -0.36] per 100. The pressing team had the ball again within 5 s after 17% of presses; it shot within 15 s after 1.12%, and the team in possession after 11.59%.

## By where the ball was

| ball at the decision | presses | ball regained within 5 s | shots prevented | shots created | net | script 12 grade (3 s, model) |
|---|---|---|---|---|---|---|
| high (opponent's third) | 3,832 | 16% | -0.69 [-1.52, +0.11] | +0.44 [-0.14, +1.00] | -0.26 [-1.02, +0.49] | +0.03 |
| middle third | 6,810 | 15% | -0.20 [-1.14, +0.74] | +0.15 [-0.19, +0.51] | -0.05 [-0.96, +0.81] | -0.37 |
| own third | 4,230 | 20% | -5.35 [-8.32, -2.42] | +0.04 [-0.30, +0.45] | -5.32 [-8.50, -2.31] | -4.31 |

![press payoff](../figs/w8_press_payoff.png)

**High presses.** Pressing in the opponent's third wins +0.44 [-0.14, +1.00] shots per 100 presses for the pressing team beyond what is typical there, an interval that includes zero. Against that, shots prevented are -0.69 [-1.52, +0.11] (negative: the team in possession shot more often than typical), so the net is -0.26 [-1.02, +0.49]: in 20 matches the two cannot be told apart from breaking even. Whatever a high press wins in shots is small: about one extra shot per 229 presses.

**Own third.** Net -5.32 [-8.50, -2.31], nearly all of it shots conceded. The realized count agrees with the model grade of the pressing report in sign and is larger (15 s of realized shots against a model value 3 s after the decision).

Where no press in a group was followed by a shot for the pressing team, "shots created" is just minus the expectation and its interval is narrow for that reason, not because the estimate is precise.

## By type and by SkillCorner's outcome flag

| SkillCorner subtype | presses | ball regained within 5 s | shots prevented | shots created | net | script 12 grade (3 s, model) |
|---|---|---|---|---|---|---|
| counter_press | 1,369 | 7% | -1.97 [-4.31, +0.29] | -0.76 [-1.11, -0.31] | -2.74 [-5.06, -0.47] | +0.02 |
| other | 2,063 | 21% | -3.80 [-6.31, -1.64] | +0.17 [-0.29, +0.62] | -3.64 [-5.95, -1.47] | -3.63 |
| pressing | 3,647 | 9% | +1.18 [+0.52, +1.79] | +0.33 [-0.14, +0.82] | +1.52 [+0.77, +2.18] | +0.42 |
| pressure | 4,059 | 19% | -1.47 [-3.36, +0.43] | +0.34 [-0.09, +0.89] | -1.13 [-2.94, +0.69] | -0.47 |
| recovery_press | 3,734 | 22% | -3.87 [-5.53, -2.16] | +0.25 [-0.05, +0.57] | -3.62 [-5.27, -1.84] | -3.45 |

| SkillCorner outcome | presses | ball regained within 5 s | shots prevented | shots created | net | script 12 grade (3 s, model) |
|---|---|---|---|---|---|---|
| beaten | 311 | 16% | -25.85 [-30.95, -20.22] | -0.37 [-0.42, -0.33] | -26.22 [-31.51, -20.44] | -17.54 |
| stopped danger | 195 | 38% | +9.98 [+5.62, +14.75] | +0.15 [-0.41, +1.19] | +10.14 [+5.41, +14.70] | +2.76 |
| reduced danger | 424 | 40% | +4.33 [+0.17, +8.87] | +0.40 [-0.32, +1.90] | +4.73 [+0.75, +8.84] | +4.52 |
| forced backward | 871 | 0% | +5.68 [+5.02, +6.35] | -0.67 [-0.71, -0.62] | +5.01 [+4.32, +5.68] | +1.93 |
| no flagged outcome | 13,071 | 17% | -2.09 [-3.23, -0.85] | +0.26 [+0.03, +0.48] | -1.84 [-3.01, -0.65] | -1.48 |

## Other horizons

| horizon | ball at the decision | shots prevented | shots created | net |
|---|---|---|---|---|
| 10 s | high (opponent's third) | -0.18 [-0.53, +0.11] | +0.07 [-0.36, +0.53] | -0.10 [-0.47, +0.32] |
| 10 s | middle third | -0.48 [-1.14, +0.19] | -0.07 [-0.15, +0.04] | -0.55 [-1.27, +0.16] |
| 10 s | own third | -4.76 [-7.16, -2.27] | -0.07 [-0.07, -0.07] | -4.83 [-7.13, -2.52] |
| 20 s | high (opponent's third) | -0.85 [-2.06, +0.38] | +0.47 [-0.25, +1.17] | -0.39 [-1.36, +0.61] |
| 20 s | middle third | -0.20 [-1.26, +0.91] | +0.34 [-0.15, +0.84] | +0.13 [-0.84, +1.23] |
| 20 s | own third | -5.63 [-9.03, -2.16] | +0.13 [-0.50, +0.94] | -5.50 [-8.79, -1.96] |

## Limits

- Realized shots are rare, so the intervals are wide; read zones and types, not single presses or players.
- As in the pressing grade, defenders choose when to press, so the comparison with typical play is not randomized.
- A shot is the only currency: territory gained or a tired opponent are not counted.
