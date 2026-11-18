# Critical moments

Cover predicts shots at the moment of greatest danger, not on average ([w6_two_part.md](w6_two_part.md)). This turns that into a list an analyst can open before the video: for each match and each defense, the moments where the defense left the most open compared with a typical defense in the same situation (`dsv.defense.critical_moments`, `scripts/16_moments.py`).

For every moment (five a second) the two-part model gives the chance of a shot in the next 5 s with the cover the defense actually held, and with the cover a typical defense holds when the ball is there. **Excess** is the difference. Each possession contributes its moment of greatest excess, and the 10 largest per defense are listed. Both models are fitted without the match being listed.

## Do shots follow?

3,704 possessions in 20 matches; 400 listed moments.

The yardstick is the same model without cover, fitted on the other 19 matches: what usually follows from the ball's situation, whatever the defense did.

| moments | n | shot chance from the ball's situation alone | two-part model, typical cover | two-part model, actual cover | shot within 5 s, observed [95%] | observed minus ball alone [95%] | possession ended with a shot |
|---|---|---|---|---|---|---|---|
| ranks 1 to 3 | 120 | 31.7% | 27.4% | 53.4% | 37.5% [30.0%, 45.0%] | +5.8 [-1.3, +13.7] pts | 55% |
| ranks 4 to 10 | 280 | 26.3% | 22.9% | 37.3% | 31.4% [25.0%, 38.6%] | +5.2 [-1.2, +12.1] pts | 48% |
| all listed (1 to 10) | 400 | 27.9% | 24.3% | 42.1% | 33.2% [28.5%, 38.8%] | +5.3 [+0.6, +10.8] pts | 50% |
| every other possession | 3,304 | 4.4% | 3.9% | 5.3% | 4.7% [3.9%, 5.5%] | +0.3 [-0.3, +0.9] pts | 7% |

At the listed moments the ball's situation alone predicts a shot within 5 s 27.9% of the time; the model with the actual cover says 42.1%; shots followed 33.2% of the time (+5.3 points [+0.6, +10.8]): more often than the ball's situation alone predicts, in the direction the model with the actual cover says.

- The actual-cover figure runs high. The moments are chosen where the model's two figures differ most, which is also where any error in the model is largest; the observed rate is the honest one.
- The typical-cover figure runs low as a yardstick. It is the model's answer for a defense holding exactly the typical cover; real defenses swing around it, and a swing below typical costs more shots than a swing above saves, so the average outcome is above it. That is why the comparison is with the ball-only model.

## Example: Brisbane Roar FC v Perth Glory Football Club

![moments](../figs/w8_moments.png)

**Brisbane Roar FC defending**

| # | clock | ball | phase | cover (typical) | shot chance (typical) | excess | what followed |
|---|---|---|---|---|---|---|---|
| 1 | 22:48 | in the box | set_play | 62% (79%) | 45.5% (25.4%) | +20.1 pts | shot within 5 s |
| 2 | 81:03 | final third, right | finish | 55% (78%) | 36.2% (16.4%) | +19.8 pts | no shot |
| 3 | 37:21 | in the box | finish | 63% (76%) | 51.3% (34.6%) | +16.7 pts | no shot |
| 4 | 68:25 | in the box | finish | 59% (71%) | 50.1% (36.7%) | +13.4 pts | shot within 5 s, goal |
| 5 | 26:20 | in the box | finish | 63% (74%) | 33.6% (23.4%) | +10.2 pts | shot within 5 s |
| 6 | 9:22 | final third, right | finish | 59% (75%) | 20.5% (11.0%) | +9.5 pts | shot within 5 s |
| 7 | 89:40 | final third, left | quick_break | 68% (79%) | 25.6% (16.2%) | +9.4 pts | shot within 5 s |
| 8 | 18:34 | final third, centre | quick_break | 67% (77%) | 27.7% (19.0%) | +8.7 pts | shot within 5 s |
| 9 | 26:30 | final third, left | quick_break | 70% (78%) | 28.9% (20.8%) | +8.1 pts | shot within 5 s |
| 10 | 91:41 | final third, centre | finish | 64% (72%) | 29.9% (22.3%) | +7.6 pts | no shot |

**Perth Glory Football Club defending**

| # | clock | ball | phase | cover (typical) | shot chance (typical) | excess | what followed |
|---|---|---|---|---|---|---|---|
| 1 | 52:55 | in the box | quick_break | 54% (78%) | 59.0% (31.2%) | +27.8 pts | shot within 5 s |
| 2 | 5:05 | final third, right | finish | 55% (80%) | 30.3% (11.5%) | +18.8 pts | shot later in the possession |
| 3 | 43:21 | in the box | none | 64% (76%) | 48.3% (33.0%) | +15.3 pts | no shot |
| 4 | 92:23 | in the box | finish | 68% (78%) | 51.0% (37.9%) | +13.0 pts | shot later in the possession |
| 5 | 78:51 | in the box | quick_break | 60% (73%) | 35.7% (22.8%) | +12.9 pts | shot later in the possession |
| 6 | 8:12 | final third, centre | finish | 57% (70%) | 28.4% (17.5%) | +10.8 pts | no shot |
| 7 | 29:10 | final third, centre | finish | 63% (75%) | 26.6% (16.9%) | +9.7 pts | shot within 5 s |
| 8 | 87:52 | in the box | finish | 67% (77%) | 33.8% (24.1%) | +9.6 pts | shot within 5 s |
| 9 | 14:37 | final third, left | quick_break | 52% (76%) | 14.8% (5.3%) | +9.4 pts | no shot |
| 10 | 57:07 | in the box | finish | 67% (74%) | 47.2% (38.0%) | +9.2 pts | shot later in the possession |

All 20 matches: `data/derived/critical_moments.csv` (one row per listed moment, with the frame number to find it in the tracking or the video).

## Limits

- A listed moment says the defense covered less of the danger than is typical there, not who was at fault or whether a better option existed.
- The clock is the tracking clock from the start of each half; SkillCorner positions off camera are extrapolated, so check the moment on video before drawing conclusions.
