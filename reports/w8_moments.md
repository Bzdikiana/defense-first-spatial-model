# Critical moments

Cover predicts shots at the moment of greatest danger, not on average ([w6_two_part.md](w6_two_part.md)). This turns that into a list an analyst can open before the video: for each match and each defense, the moments where the defense left the most open compared with a typical defense in the same situation (`dsv.defense.critical_moments`, `scripts/16_moments.py`).

For every moment (five a second) the two-part model gives the chance of a shot in the next 5 s with the cover the defense actually held, and with the cover a typical defense holds when the ball is there. **Excess** is the difference. Each possession contributes its moment of greatest excess, and the 10 largest per defense are listed. Both models are fitted without the match being listed.

## Do shots follow?

3,703 possessions in 20 matches; 400 listed moments.

The yardstick is the same model without cover, fitted on the other 19 matches: what usually follows from the ball's situation, whatever the defense did.

| moments | n | shot chance from the ball's situation alone | two-part model, typical cover | two-part model, actual cover | shot within 5 s, observed [95%] | observed minus ball alone [95%] | possession ended with a shot |
|---|---|---|---|---|---|---|---|
| ranks 1 to 3 | 120 | 34.2% | 30.3% | 49.6% | 36.7% [30.0%, 43.3%] | +2.5 [-5.6, +10.3] pts | 49% |
| ranks 4 to 10 | 280 | 28.1% | 25.8% | 35.3% | 32.9% [28.6%, 36.8%] | +4.8 [+0.1, +9.0] pts | 46% |
| all listed (1 to 10) | 400 | 29.9% | 27.2% | 39.6% | 34.0% [30.2%, 37.8%] | +4.1 [-0.0, +8.2] pts | 47% |
| every other possession | 3,303 | 4.7% | 4.4% | 5.3% | 5.0% [4.1%, 5.8%] | +0.3 [-0.4, +0.9] pts | 8% |

At the listed moments the ball's situation alone predicts a shot within 5 s 29.9% of the time; the model with the actual cover says 39.6%; shots followed 34.0% of the time (+4.1 points [-0.0, +8.2]): not clearly more often than the ball's situation alone predicts once the match bootstrap is taken into account.

- The actual-cover figure runs high. The moments are chosen where the model's two figures differ most, which is also where any error in the model is largest; the observed rate is the honest one.
- The typical-cover figure runs low as a yardstick. It is the model's answer for a defense holding exactly the typical cover; real defenses swing around it, and a swing below typical costs more shots than a swing above saves, so the average outcome is above it. That is why the comparison is with the ball-only model.

## Example: Brisbane Roar FC v Perth Glory Football Club

![moments](../figs/w8_moments.png)

**Brisbane Roar FC defending**

| # | clock | ball | phase | cover (typical) | shot chance (typical) | excess | what followed |
|---|---|---|---|---|---|---|---|
| 1 | 81:02 | final third, right | finish | 56% (69%) | 57.9% (46.5%) | +11.4 pts | no shot |
| 2 | 37:20 | in the box | finish | 62% (76%) | 36.9% (25.8%) | +11.1 pts | no shot |
| 3 | 89:40 | final third, centre | quick_break | 57% (78%) | 21.1% (10.9%) | +10.2 pts | shot within 5 s |
| 4 | 46:52 | middle third, left | create | 49% (79%) | 15.6% (5.6%) | +9.9 pts | shot later in the possession |
| 5 | 26:18 | final third, right | finish | 57% (71%) | 30.9% (21.1%) | +9.8 pts | shot within 5 s |
| 6 | 9:21 | final third, right | finish | 58% (71%) | 29.8% (21.1%) | +8.7 pts | shot within 5 s |
| 7 | 91:41 | final third, centre | finish | 65% (78%) | 25.2% (17.0%) | +8.2 pts | no shot |
| 8 | 22:48 | in the box | set_play | 65% (72%) | 56.3% (49.2%) | +7.1 pts | shot within 5 s |
| 9 | 68:25 | in the box | finish | 64% (70%) | 48.8% (43.0%) | +5.9 pts | shot within 5 s, goal |
| 10 | 18:34 | final third, centre | quick_break | 66% (74%) | 27.9% (22.1%) | +5.9 pts | shot within 5 s |

**Perth Glory Football Club defending**

| # | clock | ball | phase | cover (typical) | shot chance (typical) | excess | what followed |
|---|---|---|---|---|---|---|---|
| 1 | 4:55 | final third, right | finish | 16% (72%) | 53.8% (12.6%) | +41.2 pts | shot later in the possession |
| 2 | 52:55 | in the box | quick_break | 58% (76%) | 59.1% (43.0%) | +16.1 pts | shot within 5 s |
| 3 | 78:34 | final third, right | quick_break | 55% (76%) | 28.5% (15.4%) | +13.0 pts | shot later in the possession |
| 4 | 43:51 | final third, right | set_play | 56% (70%) | 29.8% (20.6%) | +9.1 pts | no shot |
| 5 | 29:10 | final third, centre | finish | 63% (72%) | 35.3% (28.5%) | +6.7 pts | shot within 5 s |
| 6 | 14:45 | in the box | quick_break | 69% (76%) | 34.1% (27.7%) | +6.4 pts | no shot |
| 7 | 75:15 | final third, right | finish | 55% (71%) | 15.5% (9.3%) | +6.2 pts | no shot |
| 8 | 87:49 | in the box | finish | 63% (71%) | 36.7% (30.6%) | +6.2 pts | shot within 5 s |
| 9 | 88:12 | final third, left | quick_break | 66% (75%) | 23.9% (18.1%) | +5.7 pts | no shot |
| 10 | 29:45 | final third, centre | finish | 69% (78%) | 20.1% (14.8%) | +5.2 pts | shot later in the possession |

All 20 matches: `data/derived/critical_moments.csv` (one row per listed moment, with the frame number to find it in the tracking or the video).

## Limits

- A listed moment says the defense covered less of the danger than is typical there, not who was at fault or whether a better option existed.
- The clock is the tracking clock from the start of each half; SkillCorner positions off camera are extrapolated, so check the moment on video before drawing conclusions.
