# What does a press win?

The pressing grade in [w7_pressing.md](w7_pressing.md) counts only the danger a press concedes, so it cannot see the main point of a high press: winning the ball for your own attack. Here every press is followed in both directions with realized outcomes. Within 15 s of the decision to press (`scripts/15_press_payoff.py`, `dsv.counterfactual.shots_within`):

- **Shots prevented**: how much less often the team in possession shot than is typical from the same situation.
- **Shots created**: how much more often the pressing team itself shot than is typical from the same situation.
- **Net**: the two together.

"Typical" is fitted on all moments of the other 19 matches, pressed or not, with the same situation features as the pressing grade (ball, cover, time in possession, defenders goal-side, phase). Units: shots per 100 presses; intervals: 95% match bootstrap. Across all moments, the team in possession shoots within 15 s 8.2% of the time and the defending team 0.7%.

**14,872 presses.** Shots prevented -1.98 [-3.37, -0.66], shots created +0.24 [+0.02, +0.46], net -1.74 [-3.06, -0.41] per 100. The pressing team had the ball again within 5 s after 17% of presses; it shot within 15 s after 1.12%, and the team in possession after 11.59%.

## By where the ball was

| ball at the decision | presses | ball regained within 5 s | shots prevented | shots created | net | script 12 grade (3 s, model) |
|---|---|---|---|---|---|---|
| high (opponent's third) | 3,832 | 16% | -0.69 [-1.52, +0.10] | +0.58 [+0.02, +1.14] | -0.11 [-0.85, +0.62] | +0.02 |
| middle third | 6,810 | 15% | +0.12 [-0.82, +1.09] | +0.19 [-0.15, +0.54] | +0.31 [-0.66, +1.22] | -0.21 |
| own third | 4,230 | 20% | -6.52 [-9.68, -3.43] | +0.02 [-0.32, +0.43] | -6.50 [-9.98, -3.23] | -3.46 |

![press payoff](../figs/w8_press_payoff.png)

**High presses.** Pressing in the opponent's third wins +0.58 [+0.02, +1.14] shots per 100 presses for the pressing team beyond what is typical there, an interval that excludes zero at 15 s but not at every horizon tried (below). Against that, shots prevented are -0.69 [-1.52, +0.10] (negative: the team in possession shot more often than typical), so the net is -0.11 [-0.85, +0.62]: in 20 matches the two cannot be told apart from breaking even. Whatever a high press wins in shots is small: about one extra shot per 172 presses.

**Own third.** Net -6.50 [-9.98, -3.23], nearly all of it shots conceded. The realized count agrees with the model grade of the pressing report in sign and is larger (15 s of realized shots against a model value 3 s after the decision).

Where no press in a group was followed by a shot for the pressing team, "shots created" is just minus the expectation and its interval is narrow for that reason, not because the estimate is precise.

## By type and by SkillCorner's outcome flag

| SkillCorner subtype | presses | ball regained within 5 s | shots prevented | shots created | net | script 12 grade (3 s, model) |
|---|---|---|---|---|---|---|
| counter_press | 1,369 | 7% | -1.27 [-3.62, +1.04] | -0.61 [-0.96, -0.15] | -1.88 [-4.20, +0.39] | +0.15 |
| other | 2,063 | 21% | -4.95 [-7.55, -2.68] | +0.21 [-0.23, +0.66] | -4.74 [-7.12, -2.48] | -3.12 |
| pressing | 3,647 | 9% | +1.42 [+0.74, +2.05] | +0.39 [-0.09, +0.87] | +1.81 [+1.05, +2.48] | +0.36 |
| pressure | 4,059 | 19% | -1.25 [-3.21, +0.75] | +0.38 [-0.06, +0.93] | -0.87 [-2.76, +1.03] | -0.10 |
| recovery_press | 3,734 | 22% | -4.70 [-6.46, -2.86] | +0.27 [-0.03, +0.59] | -4.43 [-6.20, -2.52] | -2.85 |

| SkillCorner outcome | presses | ball regained within 5 s | shots prevented | shots created | net | script 12 grade (3 s, model) |
|---|---|---|---|---|---|---|
| beaten | 311 | 16% | -27.16 [-32.00, -21.85] | -0.41 [-0.45, -0.36] | -27.57 [-32.53, -22.05] | -13.14 |
| stopped danger | 195 | 38% | +7.62 [+2.99, +12.77] | +0.14 [-0.41, +1.16] | +7.76 [+2.87, +12.70] | +3.55 |
| reduced danger | 424 | 40% | +0.69 [-3.84, +5.31] | +0.36 [-0.35, +1.86] | +1.05 [-3.07, +5.39] | +5.13 |
| forced backward | 871 | 0% | +6.20 [+5.50, +6.90] | -0.62 [-0.66, -0.58] | +5.58 [+4.86, +6.26] | +1.63 |
| no flagged outcome | 13,071 | 17% | -2.15 [-3.36, -0.86] | +0.31 [+0.09, +0.53] | -1.84 [-3.11, -0.58] | -1.24 |

## Other horizons

| horizon | ball at the decision | shots prevented | shots created | net |
|---|---|---|---|---|
| 10 s | high (opponent's third) | -0.19 [-0.55, +0.10] | +0.20 [-0.23, +0.65] | +0.01 [-0.36, +0.44] |
| 10 s | middle third | -0.27 [-0.94, +0.40] | -0.06 [-0.14, +0.05] | -0.33 [-1.06, +0.38] |
| 10 s | own third | -5.79 [-8.37, -3.20] | -0.08 [-0.09, -0.08] | -5.87 [-8.29, -3.40] |
| 20 s | high (opponent's third) | -0.83 [-2.03, +0.39] | +0.58 [-0.15, +1.28] | -0.26 [-1.23, +0.74] |
| 20 s | middle third | +0.14 [-0.94, +1.26] | +0.39 [-0.11, +0.90] | +0.53 [-0.51, +1.69] |
| 20 s | own third | -6.85 [-10.49, -3.16] | +0.14 [-0.48, +0.94] | -6.71 [-10.17, -2.99] |

## Limits

- Realized shots are rare, so the intervals are wide; read zones and types, not single presses or players.
- As in the pressing grade, defenders choose when to press, so the comparison with typical play is not randomized.
- A shot is the only currency: territory gained or a tired opponent are not counted.
