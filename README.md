# Defensive Cover

**How much danger does a defense leave open, and does it change what happens next?**
A tracking-based measure of defending for the SkillCorner X PySport Analytics Cup (research
track), built on the SkillCorner open data (A-League 2024/25, 20 matches) and shipped as the
`dsv` Python package.

Video (1 minute): https://youtu.be/71fOXHzGH5E

## Introduction

Most defending never appears in event data: the best defensive work is the pass that is
never played. Tracking data can see it; many space metrics exist, few are tested against
what happens next. We ask a narrow question: at a given moment, does the share of the
dangerous space the defense covers predict whether the attack gets a shot, beyond where the
ball is? And what does it say about pressing?

## Methods

1. **Pitch control fitted to the open data.** Spearman's arrival-time model with parameters
   fitted to 15,078 open-data passes, each player's measured top speed, and extra
   uncertainty for positions SkillCorner extrapolates off camera (held-out log loss 0.224;
   published defaults 0.262). Offside attackers count only as far as they may be onside.
2. **Danger and cover.** An xG model fitted on the competition's 524 shots from the
   tracking at the shot frame, expected threat (xT), and a fitted model of where the ball
   goes next. *Reachable danger* is the danger of the places the ball can reach next. The
   defense's *cover* sets the danger it takes away by reaching the ball first against the
   danger it leaves, judged in live play with the goal as it is guarded: the real keeper
   against where keepers usually stand. An empty net collapses it.
3. **A pre-declared test, and why it failed.** Our first metric multiplied the two
   (reachable danger × uncovered share). Declared in advance: it must beat ball distance to
   goal at predicting shots. It did not (held-out log loss 0.288 vs 0.283).
   Fitted freely, the ball's situation weighs 2.5 times the defense's share.
4. **The two-part model.** A logistic model of a shot in the next 5 s, five times a
   second, from the ball's position and situation plus the defense's cover, with a
   typical-cover model as the reference. The situation is the attack's side: live play,
   the ball's speed and height, the nearest attacker, the carrier's run (from his last
   0.4 s only), and how much these count where the ball is dangerous.
5. **Pressing.** Each of SkillCorner's 14,872 on-ball engagements is measured 3 s after the
   decision to press against typical play from the same situation.

Everything is evaluated on held-out matches, with match-bootstrap intervals.

## Results

| does the defense's cover predict what happens next? | held-out log loss difference [95%] |
|---|---|
| shot within 5 s, moment by moment (308,003 frames) | −0.0009 [−0.0015, −0.0003] |
| ball into the box within 5 s | −0.0021 [−0.0029, −0.0013] |
| shot in the possession, cover at the moment of peak danger | −0.0051 [−0.0096, −0.0004] |
| shot in the possession, cover averaged over the possession | −0.0012 [−0.0035, +0.0013] |

- **At a given ball situation, more cover means fewer shots.** Each unit of cover on the
  logit scale multiplies the odds of a shot in the next 5 s by 0.46; it helps at 3 and 10 s
  too. The ball's situation matters more (−0.0081; AUC 0.929 to 0.944).
- **Defending is decided at the critical moment.** Cover at peak danger predicts shots;
  cover averaged over a possession does not.
- **Edge cases follow the rules of the game.** A striker 12 m out with every defender
  beaten: 84% chance of a shot within 5 s, 98% into an empty net, 90% for a cross flying
  across it. A defender on an empty net's line cuts xG from 0.82 to 0.55; a striker 15 m
  offside adds no threat. These are package tests; open: keepers narrowing the angle, tight
  angles.
- **Presses.** The grades match SkillCorner's outcome flags: a beaten press costs 17.5
  shots per 100 [14.1, 20.9]; reducing the danger saves 4.5, forcing the ball back 1.9.
  The losses come from the own third.
- **Critical moments.** Each defense's ten moments per match with the most left open led
  to a shot 34% of the time on held-out matches, against 30% expected from the ball's
  situation (+4.1 points [−0.0, +8.2]): a lead, not yet proof.
- **What does not work yet.** Blaming the presser by lost cover does not single out beaten
  presses (AUC 0.54), and pressing values do not repeat within a position over 20 matches
  (split-half −0.02): the data measures role, not skill.

![A beaten press: the danger left open, each defender's share of the cover, and the chance of a shot](figs/w8_beaten.gif)

## Conclusion

The defense's cover of reachable danger predicts shots on held-out matches once it is kept
apart from where the ball is and what the attack is doing. Multiplying the two, as most
space-value metrics do, hid it. Describing the attack better shrank cover's share, but it
stays clear of zero. The package ships every fitted model, its edge-case tests and a
website that recomputes the model as you drag a player. Next: keepers narrowing the angle,
and more matches per player.

## Run it

Python 3.10 or newer. In a clean environment:

```
git clone https://github.com/Bzdikiana/defensive-cover.git && cd defensive-cover
python -m pip install -e .
python -m pip install notebook
jupyter notebook submission.ipynb
```

[`submission.ipynb`](submission.ipynb) downloads one match (about 90 MB) from the
[SkillCorner open data](https://github.com/SkillCorner/opendata) and replays a possession
through the whole model in a few minutes. The 20-match analysis (several hours) is
`python scripts/00_fetch_data.py`, then scripts `01` to `17`, each writing a report to
[`reports/`](reports). `python -m dsv score <match_id>` lists a match's critical moments;
`python -m dsv site --zip` builds the website. Models, validation and data notes:
[docs/RESEARCH.md](docs/RESEARCH.md).

## Repository

`dsv/` the package, `dsv/web/` the website, `scripts/` the pipeline, `reports/` and `figs/`
the outputs, `tests/` the tests. MIT licence ([LICENSE.md](LICENSE.md)). Data: SkillCorner
open data, downloaded from GitHub, not included here.
