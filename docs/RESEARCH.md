# Defensive Space Value: research notes

The full documentation behind the [README](../README.md): every model, how it was fitted,
how it was tested, and what the SkillCorner open data taught us. Everything here uses only
the 20 A-League 2024/25 matches of the SkillCorner open data. Each section links to its
generated report in [`reports/`](../reports).

## Pitch control fitted to SkillCorner open data

Most public pitch-control code ships with parameters from Spearman (2017), set on
different data. Here the model is **fitted to 15,078 passes from all 20 matches and
validated on held-out matches** (match-grouped 5-fold cross-validation;
[w2_parameter_fit.md](../reports/w2_parameter_fit.md)).

| model, scored on held-out matches | log loss | AUC |
|---|---|---|
| `SKILLCORNER_OPEN_DATA` (fitted, detection-aware) | **0.224** | **0.937** |
| `SKILLCORNER_OPEN_DATA_NO_FLAGS` (fitted, no detection flags needed) | 0.225 | 0.937 |
| logistic on nearest-teammate vs nearest-opponent distance + pass length | 0.243 | 0.907 |
| `SPEARMAN_SHAW` (literature defaults, 5 m/s for everyone) | 0.262 | 0.932 |
| Voronoi: is the nearest player to the destination a teammate? | 0.274 | 0.800 |

The score is the passing team's control where the ball ended up, used as the probability
that the pass is completed.

| parameter | literature | fitted |
|---|---|---|
| reaction time `t_react` | 0.7 s | 0.770 s |
| arrival-time spread `sigma` | 0.45 s | 0.335 s |
| spread for extrapolated positions `sigma_extrap` | – | 0.431 s |
| ball speed | 15 m/s | 14.7 m/s |
| control rate `lam` | 4.3 /s | 40 /s (bounded only from below) |
| top speed | 5 m/s | each player's v95 per half, floored at their position group's 25th percentile |

- **The literature defaults are miscalibrated on this data.** The fitted model has 14% lower
  held-out log loss: about half from refitting the parameters, half from per-player top
  speed. It also beats the best simple baseline (95% match-bootstrap interval of the
  log-loss difference: −0.026 to −0.012).
- **Per-player top speed matters.** Against the same fitted model with 5 m/s for everyone,
  it lowers log loss by 0.020 (0.015–0.025). Goalkeepers predict better with their own v95
  (about 3 m/s) than with 5 m/s.
- **Extrapolated positions are less certain, and the model can say so.** Players whose
  position is SkillCorner's fill-in get 29% more arrival-time spread.
- **The control rate is not identified.** Any `lam` from about 40/s upward fits equally well.
- **Control is not a calibrated pass probability.** Out of fold, the model is underconfident
  between 0.5 and 0.8. Add a recalibration step if you need pass probabilities.

### Quickstart

```python
from dsv import data as D, pitchcontrol as PC

match_id = 1925299
match_dir = D.download_open_match(match_id, "data")            # ~95 MB
meta = D.load_match_metadata(match_dir, match_id)
players, ball = D.normalize_direction(*D.load_tracking(match_dir, match_id, meta), meta)
players = D.add_velocity(players)

v95 = D.compute_v95(players, meta)                               # per player and half
vmax = PC.vmax_lookup(PC.vmax_table(v95, floors=PC.SKILLCORNER_VMAX_FLOORS), match_id)
params = PC.SKILLCORNER_OPEN_DATA

# one frame, whole pitch
frame = int(ball.loc[ball["possession_group"].notna(), "frame"].iloc[2000])
state = PC.frame_state(players, ball, frame, meta, vmax, params)
surface = PC.pitch_control(state, PC.make_grid(meta.pitch_length, meta.pitch_width), params)
surface.attack                                                   # (68, 105) team in possession

# many (frame, point) queries at once, e.g. every pass in the match (~0.02 s)
passes = D.passes_with_destination(D.load_events(match_dir, match_id), ball, meta)
batch = PC.point_batch(players, ball, passes["frame_end"], passes[["dest_x", "dest_y"]],
                       meta, vmax, params)
p_complete = PC.team_control_at_points(batch, passes["passer_home"].to_numpy(), params)
```

A runnable version is [examples/pitch_control_quickstart.py](../examples/pitch_control_quickstart.py).
With other tracking data, fill a `PC.PointBatch` or a `PC.FrameState` directly, and use
`SKILLCORNER_OPEN_DATA_NO_FLAGS` unless your data marks extrapolated positions. To refit on
your own passes: `PC.fit_params(batch, passer_home, success)`.

## xG from the open-data shots

The open data has shots but no xG. `dsv.xg` fits one on the competition's own 524
non-penalty shots (60 goals), with features from the tracking at the shot frame: geometry,
headers, the share of the goal mouth the outfield opponents cover from the shot spot, keeper
position (distance from the shot line and from the goal centre), and the nearest opponents
([w3_xg.md](../reports/w3_xg.md)). Seen from the spot the mouth is an angle and each
opponent ahead of the shooter covers the directions within his reach (`goal_cover`); the
share changes smoothly as a player moves, where a count of opponents inside the
shooter-posts triangle jumps (it fits the same: 0.327). A keeper behind the ball (rounded,
or caught upfield) is not guarding the goal and counts as absent, blended in from 2 m behind
the ball to level with it. The feature set and ridge penalty were chosen by
leave-one-match-out log loss.

| held out by match | log loss | AUC | total xG vs goals |
|---|---|---|---|
| full features, ridge 0.01 (kept: `OPEN_DATA_XG`) | 0.328 | 0.720 | 59.8 vs 60 |
| geometry only | 0.334 | 0.692 | 59.9 vs 60 |
| constant goal rate | 0.359 | – | 60.0 vs 60 |

```python
from dsv import xg
shots = xg.skillcorner_shots(events, players, ball, meta)   # one row per shot, with features
shots["xg"] = xg.xg_for_shots(shots)
danger = xg.xg_from_here(cells_attacking_frame, length, width)  # typical keeper, nobody in the way
guarded = xg.xg_guarded(cells_attacking_frame, length, outfield_att, keeper_att, ball_att)  # as guarded now
now = xg.xg_shot_now(ball_att, length, outfield_att, keeper_att)                  # a shot from the ball now
```

Sixty goals make this a small model. It is used mainly for its shape (how danger rises
toward goal and how a keeper out of position raises it), as the danger maps and as the
shot value inside expected threat.

**The goal as it is guarded.** `xg_from_here` reads the model with a typical keeper and
nobody in the shooting lane: the ball's situation, whoever defends. `xg_guarded` shifts it at
every spot by what the real keeper and the real defenders in the lane change against a keeper
standing where keepers stand for the ball's position (`TYPICAL_KEEPER_DEPTH`, measured on
68,586 moments: about 3 m off the line while the ball is within 35 m, about 9 m with the ball
on the halfway line, 20 m with it deep in the other half). A keeper sweeping behind a high
line is normal; the same keeper caught out with the ball near goal is an empty net. Central
shots, keeper in place, keeper gone, and keeper gone with one defender in the middle of the
goal line:

| shot from | keeper in place | empty net | empty net, a defender on the line |
|---|---|---|---|
| 6 m | 0.39 | 0.94 | 0.89 |
| 11 m | 0.18 | 0.84 | 0.60 |
| 20 m | 0.07 | 0.63 | 0.30 |
| 35 m | 0.02 | 0.31 | 0.12 |

The shots hold almost no empty nets (in 20 of 524 the keeper was more than 8 m from goal; one
scored), so these values come from the model's shape, not from measured empty-net rates.
A geometric model of every shot (the largest gap the keeper and the blockers leave in the
goal mouth) added nothing held out (0.329 against 0.328), and as a floor on xG it was
contradicted by the shots: where the tracking showed a gap it expected 57 goals, the model
22, and 26 were scored. Broadcast positions at the shot frame are too rough to call a goal
open. So where keepers guard, the fit decides; the geometry decides only where the shots are
silent, with the keeper away (`keeper_away`: how much less of the mouth he covers than a
keeper in his usual place). There xG is scaled by 1 − a (1 − g), with a that share and g the
chance a shot aimed at the largest gap everyone leaves lands in it over the same for the
keeper's gap alone (aim error 0.12 rad, `AIM_ERROR`). A defender on the line of an empty net
then matters more from far out than from close in and less at a post (from 12 m: 0.82 empty,
0.55 with him in the middle, 0.79 at a post, 0.34 with two). This is a physical assumption,
not a fit: fitted to the shots, the same geometry predicts goals worse than their base rate.

Two cases the shots cannot settle, left as the fit has them: a keeper rushing out raises xG
(in these shots a keeper within 5 m of the shooter means a one-on-one, which scored 28% of
60 times), and xG depends on the angle only weakly (37 tight-angle shots, 3 goals).

## Danger and where the ball goes next

`dsv.value` ships two surfaces fitted on the 20 matches ([w3_value.md](../reports/w3_value.md)):

- `OPEN_DATA_XT`: Markov expected threat (Singh's method, 12 x 8 zones), each zone's shot
  value from the xG model. For ranking which possessions lead to shots, xT, xG from the
  location, and plain distance to goal are within 0.003 AUC of each other.
- `OPEN_DATA_TRANSITION`: where the ball goes next given where it is. A two-part mixture
  (76% short and centred on the ball, 24% long and about 18 m forward) beats the single
  Gaussian used in Spearman-style models on held-out log-likelihood in all 20 matches.
- `OPEN_DATA_CARRIER_RUN`: the same, leaning the way the player nearest the ball has been
  running (`CarrierRun`). His velocity comes from his positions over the last 0.4 s only:
  the tracking's own velocities are smoothed over ±0.3 s, so they see ahead. A carrier
  running at 8 m/s makes a spot straight ahead of him 29 times as likely as one as far
  away to his side. Held out by match it improves the log-likelihood of where the ball went
  by +0.260 per transition [+0.240, +0.280] (+0.357 when he was moving faster than 2 m/s).
  Cover keeps the neutral model: weighting cover by where the attack is likely to play
  washed out the defense's part in a prototype (worse at predicting shots). The run belongs
  to the attack's side of the moment, the ball's situation (next section).

## Does Threat Conceded predict shots? The pre-declared test

Threat Conceded (TC) is the danger a defense allows at a moment: the attack's pitch control,
weighted by where the ball can go next and how dangerous each spot is (`dsv.threat`). The
test was declared before it was run: on 2,931 possessions, does peak TC (at least 2 s
before any shot) predict a shot or goal better than every baseline? Logistic regression,
same controls for every measure, held out by match ([w5_validation.md](../reports/w5_validation.md)).

| measure (controls + ...) | held-out log loss | AUC |
|---|---|---|
| ball distance to goal (closest point) | **0.283** | 0.885 |
| TC, xT as the danger map | 0.288 | 0.882 |
| ball-location danger only (no defense) | 0.290 | 0.879 |
| TC with nearest-player-wins instead of pitch control | 0.299 | 0.872 |
| control × xT without reachability (Fernández-style) | 0.296 | 0.864 |
| raw space conceded (m²) | 0.309 | 0.850 |

**The test failed.** TC beats every other space measure but not ball distance (+0.0049
[+0.0013, +0.0085] in log loss). Added after the test: with "xG from here" as the danger map,
chosen on the training matches in each fold, TC beats ball distance (−0.0040 [−0.0070,
−0.0009]) and the defense adds beyond its own ball-location version (−0.0046 [−0.0074,
−0.0016]). That map came after the verdict, so it does not overturn it. The next section
explains why the declared version failed.

## The two-part model: the ball's situation and the defense's cover

**Why the product failed.** TC = RD × (1 − cover), so log TC = log RD + log(1 − cover):
the ball's situation (reachable danger RD) and the share the defense leaves uncovered are
forced to carry the same weight. Fitted freely in a model of a shot within 5 s, the
situation weighs about 2.5 times as much (coefficients 2.55 vs 1.03 on the log scale, xT
map; [w6_two_part.md](../reports/w6_two_part.md)). So the defense's share, **cover**, enters
with its own coefficient (`dsv.defense`):

    logit P(shot within 5 s) = controls + f(ball position) + g(ball's situation) + β · logit(cover)

f(ball position) is flexible (distance and its square, goal-mouth angle, |y|, x, log
reachable danger under both maps). g(ball's situation) (`situation_features`) has three
parts:

- **the ball's state:** whether play is live, log(1 + ball speed), ball height and
  log(0.3 + distance from the ball to the nearest attacker);
- **the carrier's run:** log reachable danger with the next ball leaning the way the
  attacker nearest the ball has been running (`OPEN_DATA_CARRIER_RUN`, previous section);
- **the state where the ball is dangerous:** the nearest attacker's distance, the height,
  the speed and whether the ball is moving free (higher than 1 m, or faster than 5 m/s with
  no attacker within 2.5 m), each times the xG of a typical shot from the ball (none from
  behind the goal line it attacks, where the xG geometry would read a tap-in).

A ball at a striker's feet in front of goal, a cross flying through the same spot and a ball
waiting for a throw-in are different moments. Nothing in g measures the defense, so the
defense keeps its credit: the nearest defender's distance is not in it, and the run is
measured from where the carrier has been, not from where the defense lets him go. A penalty
kick is a certain shot (xG 0.76) and is left out of the fit. All results below are held out
by match; they were found after the failed test, so treat them as a strong lead rather than
a confirmed result.

| adding cover to the ball's position and situation | held-out log loss difference [95%] |
|---|---|
| moment level: shot within 5 s (308,003 frames) | −0.0009 [−0.0015, −0.0003] |
| moment level: ball into the box within 5 s | −0.0021 [−0.0029, −0.0013] |
| possession level: cover at the moment of peak danger | −0.0051 [−0.0096, −0.0004] |
| possession level: cover averaged over the possession | −0.0012 [−0.0035, +0.0013] |

- **Cover predicts shots at a given ball situation**, moment by moment and per possession.
- **It counts at the critical moment.** Averaged over a possession it adds nothing.
- **The ball's situation matters more.** Each part improves held-out log loss on top of the
  one before: the state −0.0053 [−0.0068, −0.0039], the carrier's run −0.0021 [−0.0026,
  −0.0017], the state where the ball is dangerous −0.0007 [−0.0009, −0.0004] (AUC 0.929 →
  0.939 → 0.943 → 0.944). Cover's own gain falls from −0.0026 without the situation to
  −0.0009 with it: part of what cover carried was whether play is live and where the attack
  was heading. What is left stays clear of zero.
- **Where it matters:** not at all in patient build-up (create phase +0.0001) or against an
  organised block (+0.0001); clearest in breaks in play (−0.0034 [−0.0051, −0.0019]) and in
  moments SkillCorner leaves unlabelled (−0.0020 [−0.0033, −0.0007]); in the finishing phase
  and against an unorganised defense it points the same way, with intervals reaching zero.
- `DF.OPEN_DATA_TWO_PART` and `DF.OPEN_DATA_TYPICAL_COVER` ship the fitted model and what a
  typical A-League defense covers in a given situation (the cover coefficient is −0.78:
  each unit of logit cover multiplies the odds of a shot by 0.46).

**Cover counts how the goal is guarded, in live play.** Cover's odds are the danger the
defense takes away by reaching the ball first against the danger it leaves, judged with the
goal as it is guarded (`xg_guarded`), so an empty net makes cover small. Counted in every
frame, the guarding made cover a worse predictor of shots (+0.0003 [+0.0000, +0.0006] in
held-out log loss against reaching the ball only). The cause was the frames with no phase of
play: breaks, with the ball off the pitch in 37% of them and not tracked in 53% (0.6% and 5%
in live play), when nobody can shoot and the keeper may stand anywhere. Two in three
final-third moments where the goal looked open were breaks. Given its own coefficient on top
of reaching the ball, the guarding goes with far fewer shots in breaks (−5.1) and about as
many in live play (−0.06). So `add_cover_columns` counts it in live play only (`is_live`):

| adding cover to the ball's position and situation | reaching the ball only | guarding in every frame | guarding in live play (used) |
|---|---|---|---|
| shot within 5 s | −0.0010 | −0.0007 | −0.0009 |
| ball into the box within 5 s | −0.0023 | −0.0017 | −0.0021 |

In live play the guarding ties reaching the ball only (+0.0001 [−0.0001, +0.0004] for
shots and for the box). It is kept because it is what makes cover answer an empty net or a
keeper caught out, cases these matches hold almost none of, so how much they raise the
chance of a shot comes from the model's structure, not from measured rates. The live-play
rule was found by asking why the guarding failed, after these results, so it is exploratory
like the rest of this section. Also tried, before the ball's state was added, and dropped
(each worse than reaching the ball only): counting the guarding only where it makes the goal
less guarded than usual, or only beyond two or e times a typical keeper's danger left.

## Edge cases: what the model is held to

The rules of the game and moments with an obvious answer, built by hand and written as tests
(`tests/test_edge_cases.py`). With the shipped constants, the ball moving at its typical
speed and height (the open-data medians) unless stated:

| hand-built moment | xG of a shot now | cover | P(shot within 5 s) |
|---|---|---|---|
| striker on the ball 12 m out, keeper in place | 0.25 | 0.54 | 0.84 |
| the same, empty net | 0.89 | 0.05 | 0.98 |
| the same, keeper rounded | 0.70 | 0.10 | 0.97 |
| empty net, a defender on the line | 0.60 | 0.30 | 0.92 |
| empty net, two defenders on the line | 0.36 | 0.42 | 0.88 |
| empty net, a cross flying across it instead (14 m/s, 1 m up, nearest attacker 4 m away) | 0.89 | 0.09 | 0.90 |
| striker on the ball 18 m out, set defense, keeper in place | 0.07 | 0.79 | 0.43 |
| the same, keeper stranded wide | 0.46 | 0.32 | 0.80 |
| the same, play stopped | 0.46 | 0.77 | 0.15 |
| the same, keeper out of the camera's view for 1 s | 0.27 | 0.43 | 0.74 |
| loose ball 9 m out, a defender on it | 0.20 | 0.76 | 0.43 |
| the same, an attacker on it | 0.29 | 0.71 | 0.73 |
| ball on the halfway line, an onside runner | 0.01 | 0.75 | 0.01 |
| the same, the runner 15 m offside instead (no runner: cover 0.80) | 0.01 | 0.80 | 0.01 |

- **Empty net, rounded or stranded keeper, a defender on the line:** the goal as it is
  guarded (xG section). A keeper behind the ball counts as absent.
- **Play stopped:** whether play is live is part of the ball's state, and the guarding counts
  in live play only (previous section).
- **Penalty kicks:** a team possession whose first action is a shot within 1 s, from within
  1.5 m of the spot (`dsv.threat.penalty_kicks`). The chance of a shot is 1 and its xG 0.76,
  a conversion rate typical of top leagues: these matches hold one penalty (scored), too few to
  fit. Penalties are left out of the xG and two-part fits.
- **Offside:** an attacker's chance of being onside is Φ((line + 1 m − x) / 1 m), the line
  being the furthest forward of the second-last defender, the ball and the halfway line; the
  attacker on the ball is exempt (`dsv.threat.onside`). Below 95% he is taken out of the
  pitch control in proportion, the most clearly offside first, so what he would have reached
  goes to the next player (`control_onside`). Soft because the tracking places players to
  about a metre (data notes).
- **A keeper the camera has not seen:** his estimated position counts half as much for every
  second out of view, the rest being where keepers usually stand (`keeper_trust`). Without
  this, an estimate could open the goal on its own.
- **Loose balls and balls in flight:** the ball's state counts more where the ball is
  dangerous (the third part of the situation), so a ball flying free in front of goal is a
  smaller chance than the same spot at a striker's feet. Held out, for live moments where a
  shot from the ball would be worth 0.3 xG or more:

| nearest attacker to the ball | moments | shot within 5 s | model without the situation | with the ball's state | now |
|---|---|---|---|---|---|
| within 1 m | 23 | 70% | 55% | 70% | 80% |
| 1 to 4 m | 182 | 49% | 57% | 66% | 50% |
| more than 4 m (a ball in flight or loose) | 113 | 19% | 50% | 56% | 24% |

The tests also hold properties any version must keep: the mirror image of a moment gives the
same numbers, taking a defender away never helps the defense, and a defender moving 10 cm
changes the chance of a shot smoothly. Two known gaps are tests marked as expected
failures, so a fix will show up:

- **A keeper narrowing the angle** raises xG: in these shots a keeper close to the shooter
  means a one-on-one, which scored 28% of 60 times.
- **Tight angles** are not low enough chances: the fitted xG depends on the angle only weakly
  (37 tight-angle shots, 3 goals).

And one weak spot that is not a rule of the game: a ball standing dead still in front of goal
is rare (19 live moments in 20 matches where a typical shot from the ball is worth 0.15 xG
or more), and there the model runs high (64% predicted, 37% observed, in sample). A loose ball standing still 9 m out with a defender on
it gets 0.63, against 0.43 when it moves as balls usually do.

## Who holds the cover, and who loses it

Pitch control sums over players, so cover splits exactly across defenders
(`dsv.attribution`): each defender's share is the part of the reachable shooting danger
they would reach first. Checked against SkillCorner's flags for pressing defenders who were
beaten ([w6_attribution.md](../reports/w6_attribution.md)), blame by lost share does not single
out the beaten presser: their own loss separates beaten presses with AUC 0.54, and after a
beaten press they hold only 15% of the team's drop in cover. The rest belongs to the
teammates behind. Shares are a description of who holds the danger, not a verdict on a
press.

## What did the press do?

Each of the 14,872 on-ball engagements SkillCorner records during an opponent possession is
measured 3 s after the decision to press, against typical play from the same situation, in
the two-part model's chance of a shot ([w7_pressing.md](../reports/w7_pressing.md),
`dsv.counterfactual`): **on the ball** (less dangerous than usual, won, or out of play?) and
**in the shape** (better cover than a typical defense with the ball where it now is?).

| SkillCorner outcome | presses | on the ball | in the shape | total, shots prevented per 100 presses [95%] |
|---|---|---|---|---|
| beaten | 311 | −16.4 | −1.2 | −17.5 [−20.9, −14.1] |
| reduced danger | 424 | +5.1 | −0.5 | +4.5 [+1.4, +7.4] |
| stopped danger | 195 | +2.8 | +0.0 | +2.8 [−0.8, +6.4] |
| forced backward | 871 | +1.9 | +0.1 | +1.9 [+1.6, +2.2] |
| no flagged outcome | 13,071 | −1.5 | +0.0 | −1.5 [−1.9, −1.1] |

- **The grades agree with SkillCorner's independent outcome flags.** A beaten press also
  costs the shape: space opens behind it.
- **Most presses work, a few fail badly.** 75% leave the attack worse off than typical; the
  average is slightly negative (−1.4 per 100), pulled down by the beaten ones. The losses
  sit in the own third (−4.3 per 100); elsewhere the average is close to zero.
- **Players: role, not individual skill.** Raw values sort players by role (centre-backs
  lowest). Compared with presses of the same type in the same zone, a player's two halves of
  presses agree 0.39 across players, but −0.02 within a position group: with 20 matches
  individual pressing skill cannot be separated from noise.
- **Why not "what if only the presser had held?"** That first-order counterfactual keeps the
  teammates who shifted to cover in place, so a presser who "holds" only duplicates their
  cover. It is computed and reported, not used as the grade.

## What does a press win?

The pressing grade counts only danger conceded, so it cannot see the point of a high press:
winning the ball for your own attack. `scripts/15_press_payoff.py` follows every press in
both directions with realized outcomes: within 15 s of the decision, did the team in
possession shoot (**shots prevented**, against typical play from the same situation) and
did the pressing team shoot (**shots created**)? ([w8_press_payoff.md](../reports/w8_press_payoff.md),
`dsv.counterfactual.shots_within`.)

| ball at the decision | presses | shots prevented | shots created | net, per 100 presses [95%] |
|---|---|---|---|---|
| high (opponent's third) | 3,832 | −0.69 | +0.44 [−0.14, +1.00] | −0.26 [−1.02, +0.49] |
| middle third | 6,810 | −0.20 | +0.15 [−0.19, +0.51] | −0.05 [−0.96, +0.81] |
| own third | 4,230 | −5.35 | +0.04 [−0.30, +0.45] | −5.32 [−8.50, −2.31] |

- **A high press wins few shots.** About one extra shot per 230 presses, an interval that
  includes zero at 10, 15 and 20 s, and what the attack gains when the press is played
  through offsets it. In 20 matches a high press cannot be told apart from breaking even in
  shots.
- **The realized counts agree with the model grade** in sign for every SkillCorner outcome
  flag and for the own third, and are mostly larger (a window five times as long).

## Critical moments

Cover matters at the moment of greatest danger, so `dsv.defense.critical_moments` lists,
per match and defense, the moments where the defense left the most open compared with a
typical defense in the same situation: each possession's moment of greatest
*excess* = P(shot | ball, actual cover) − P(shot | ball, typical cover), the ten largest per
defense ([w8_moments.md](../reports/w8_moments.md), `scripts/16_moments.py`, models fitted
without the match listed).

| moments | n | shot chance from the ball's situation alone | shot within 5 s, observed [95%] | difference [95%] |
|---|---|---|---|---|
| listed (ten per defense) | 400 | 29.9% | 34.0% [30.2%, 37.8%] | +4.1 pts [−0.0, +8.2] |
| every other possession | 3,303 | 4.7% | 5.0% [4.1%, 5.8%] | +0.3 pts [−0.4, +0.9] |

- **Shots follow, but not clearly.** At the listed moments shots came 4.1 points more often
  than the ball's situation alone predicts (the same model without cover, held out), an
  interval whose lower end touches zero. Elsewhere the ball-only model is on target. The
  difference was +5.0 [+0.5, +9.7] with the first two-part model and −1.0 [−6.3, +4.5] with
  the one before the carrier's run: it moves with how the ball's situation is described, so
  use the list to find moments to watch, not as evidence on its own.
- **The model's own figure runs high** (39.6% at the listed moments): they are chosen where
  the model's two figures differ most, which is also where its error is largest. Use the
  list to find moments, and the observed rate to judge them.

## How big, how firm, whose trait

Three follow-ups to the two-part model ([w8_robustness.md](../reports/w8_robustness.md),
`scripts/17_robustness.py`).

| adding cover to the ball's situation, moment level | held-out log loss difference [95%] |
|---|---|
| shot within 3 s | −0.0005 [−0.0008, −0.0001] |
| shot within 5 s (the published test) | −0.0009 [−0.0015, −0.0003] |
| shot within 10 s | −0.0011 [−0.0019, −0.0004] |
| shot within 5 s, controlling for the phase of play at the moment itself | −0.0007 [−0.0013, −0.0002] |

- **The window does not matter.** Cover helps at 3, 5 and 10 s.
- **A stricter control barely changes it.** The published baseline knows the phase of play
  the possession started in. With SkillCorner's phase label at the moment itself, which
  already says how set the defense is, cover's contribution goes from −0.0009 to −0.0007 and
  stays clear of zero. Before the ball's state was in the situation this control halved it:
  the situation now describes much of what the phase label did.
- **Size in shots.** In the final third the model gives an 11.8% chance of a shot in the
  next 5 s with lower-quartile cover for the situation and 8.8% with upper-quartile cover
  (64% against 75% of the reachable danger covered at the median situation). Held all
  match, that difference is about 2.5 shots of the 13.2 a team concedes. It is a ceiling
  (no team sits at a quartile every moment) and an association, not an experiment.
- **Zero is not the average defense.** The average team-match is −0.24 shots prevented
  against "typical", although actual cover equals typical cover on average: in the model a
  lapse below typical costs more shots than the same surplus saves. Compare a match total
  with −0.24 (`DF.OPEN_DATA_MEAN_SHOTS_PREVENTED`), not with zero.
- **Not yet a team trait.** A team's shots prevented in alternate matches correlate +0.31
  [−0.22, +0.67] across the 12 teams with two or more matches, and shuffled team labels
  spread the team means as widely 30% of the time. With one to seven matches per team the
  table describes these matches; it does not rank the teams.

## Score a match in one command

```
python -m dsv score 1925299 --out scored/
```

downloads the match if it is missing, scores every possession five times a second with the
shipped constants and prints each defense's shots prevented and its ten critical moments
(clock, where the ball was, cover against typical, shot chance against typical); `--out`
writes the frame table and the moments as CSV. The same from Python:
`dsv.score.score_match(match_id)` returns `frames`, `moments`, `possessions` and `meta`.
On a laptop a match took about 2.5 minutes with `--step 5` (two moments a second) and up to
about 11 at the default five a second; nearly all of it is pitch control. A match total of
shots prevented is printed next to the open-data average (−0.24), which is the reference
point, not zero. The shipped constants were fitted on the 20 open-data
matches, so scoring one of them is in-sample (the held-out lists are in
`data/derived/critical_moments.csv`); on other SkillCorner matches "typical" means a typical
A-League defense.

## The website

`python -m dsv site` (or `scripts/18_site.py`, which adds five stories) builds a static
website, `website/` plus `website.zip` (about 52 MB, 39 MB zipped), that opens from disk
with no server: a home page, the explorer and a plain-language method page
(`dsv/web/` holds the pages and scripts, `dsv.website` the builder).

- **Any match, any moment.** Every possession of every match, five moments a second, is
  shipped compactly (about 2.6 MB per match, loaded only when the match is opened). A strip
  of the whole match shows each team's chance of a shot over time with shots, goals and
  critical moments; click to jump. Possessions and critical moments are listed and
  filterable; `Go to 52:55` jumps by clock.
- **The model in the browser.** Pitch control, cover, typical cover, the carrier's run and
  the chance of a shot are recomputed from the tracking and the fitted constants
  (`dsv/web/assets/model.js`, about 20 ms a moment), so any player or the ball can be
  dragged and the numbers respond. The carrier's run is the one recorded (his last 0.4 s);
  drag another attacker onto the ball and his own running direction counts. Moved players
  keep their run unless "stand still" is ticked. With "the defense adjusts" ticked, the
  defending block follows a moved ball and team-mates follow a dragged defender, by how
  defenses moved together in these matches; otherwise nobody else reacts. Either way a
  what-if shows what the model makes of a shape, not what would have happened (the same
  reason the held-position counterfactual is not used to grade presses).
- **Views.** The danger left open as a continuous field, summed into the 18 classic zones
  (same total), or raised into terrain in a 3D view that can be turned; who controls space;
  xG or xT danger; each defender's share of the cover; press grades on the timeline.
- **Checked against the package.** `explorer.html#selftest=all` recomputes 60 moments per
  match and compares them with the pipeline's values: over the 20 matches the chance of a
  shot agrees within 0.0005 and cover typically within 0.0002 (worst 0.0046 for the xG map,
  0.017 for xT); the browser picks the same ball carrier at every moment checked.
- **Links.** The address carries the state, e.g.
  `explorer.html#m=1925299&f=35002&p=131&view=3d&mv=<player id>:<x>:<y>&b=<x>:<y>`.
- **Other matches.** `python -m dsv site --matches <ids> --download` computes any SkillCorner
  match from scratch (a few minutes each); the 20 open-data matches reuse the cache of
  `scripts/06_threat.py`.

`scripts/13_explorer.py` keeps the five stories' data (`data/derived/explorer.json`), from
which `scripts/14_animate.py` renders the GIFs (`figs/w8_*.gif`).

**Continuous or discrete?** Time is continuous (every number recomputed five times a
second; possession summaries take the moment of peak danger). Space is a continuous field
(pitch control and xG from here are smooth functions of position, evaluated on 2 m cells);
zones only add the same cells up. Expected threat is estimated on 12 x 8 zones and
interpolated between their centres.

## SkillCorner open data: things to know

Found while auditing all 20 matches ([w1_data_audit.md](../reports/w1_data_audit.md)).
`dsv.data` handles each of these.

- **Positions are often extrapolated, not observed.** Every frame carries all 22 players,
  but only about 57% of positions are detected (49–66% per match), falling from about 90%
  within 5 m of the ball to almost nothing beyond 60 m. Use the `is_detected` flag.
- **Defenders are well tracked where it matters.** With the ball in their own third,
  centre-backs are detected 90% of the time and goalkeepers 63%.
- **You cannot judge close offsides from it.** For the 51 passes called offside, the tracking
  puts the receiver offside at the pass frame only 12% of the time, so Threat Conceded's
  offside rule is soft: clear offsides are out, close calls count in part
  ([w3_value.md](../reports/w3_value.md), `dsv.threat.onside`).
- **The keeper is often off camera.** Goalkeepers are detected in 19% of frames (63% with
  the ball in their own third), so most of the time a keeper's position is SkillCorner's
  estimate; the guarding trusts it less the longer he has been out of view
  (`dsv.threat.keeper_trust`).
- **Some frames have no detections at all** (replays, camera cuts).
- **Goalkeepers have no position group of their own**; use `player_role.acronym == "GK"`.
- **Pitch size varies by match**: 104, 105 or 106 m long.
- **Teams switch ends at half-time**; `normalize_direction` makes the home team attack +x.
- **Event coordinates are rotated per event**; `orient_events` maps them into the tracking frame.
- **Events and tracking share one frame clock**, with no offset.
- **Goals are not always shots.** The final scores add up to 66 goals; 61 are on
  shot-tagged possessions.
- **The tracking file's possession flag** is empty in about a quarter of frames; prefer the
  event layer for who is in possession.
- **Files contain non-ASCII names**: open them as UTF-8.

## Full reproduction

```
py -m pip install -e .[dev]
py scripts/00_fetch_data.py         # ~1.8 GB into data/ from github.com/SkillCorner/opendata
py scripts/01_data_audit.py         # coverage audit, v95   -> reports/w1_data_audit.md
py scripts/02_pitch_control.py      # pitch-control sanity  -> reports/w2_pitch_control.md
py scripts/03_fit_pitch_control.py  # parameter fit, ~40 min -> reports/w2_parameter_fit.md
py scripts/04_xg.py                 # xG on the open-data shots -> reports/w3_xg.md
py scripts/05_value.py              # xT, ball transitions, the carrier's run -> reports/w3_value.md
py scripts/06_threat.py             # Threat Conceded, all matches, ~40 min -> reports/w4_threat.md
py scripts/07_validation.py         # the pre-declared test -> reports/w5_validation.md
py scripts/08_two_part.py           # ball situation + cover, ~25 min -> reports/w6_two_part.md
py scripts/11_attribution.py        # who loses the cover -> reports/w6_attribution.md
py scripts/12_pressing.py           # what did each press do? ~15 min -> reports/w7_pressing.md
py scripts/13_explorer.py           # the five stories' data for the GIFs, ~5 min
py scripts/14_animate.py            # GIF replays -> figs/w8_*.gif
py scripts/15_press_payoff.py       # what a press wins, both directions, ~20 min -> reports/w8_press_payoff.md
py scripts/16_moments.py            # critical moments per match, ~4 min -> reports/w8_moments.md
py scripts/17_robustness.py         # horizons, effect size, team trait, ~30 min -> reports/w8_robustness.md
py scripts/18_site.py               # the website, ~4 min -> website/ and website.zip
py -m pytest
```

## Layout

| path | what |
|---|---|
| `dsv/data.py` | fetch, parse tracking / events / phases, direction normalization, kinematics, v95, coverage audit |
| `dsv/pitchcontrol.py` | Spearman pitch control (grid and batched points), per-player vmax, detection-aware uncertainty, parameter fitting |
| `dsv/xg.py` | xG from tracking at the shot frame, fitted on the open-data shots; goal-mouth cover; the danger maps as usually and as actually guarded |
| `dsv/value.py` | expected threat, next-ball-location model and the carrier's run, fitted surfaces |
| `dsv/threat.py` | Threat Conceded per frame (reachable danger, cover) with offside and the keeper's trust; the ball's state and the carrier's run; team possessions, penalty kicks, summaries |
| `dsv/defense.py` | the two-part model (the ball's position and situation + cover), typical cover, shots prevented, critical moments, moments of peak danger |
| `dsv/attribution.py` | each defender's share of the cover, blame, leave-one-out |
| `dsv/counterfactual.py` | what a press did vs typical play (on the ball, in the shape); shots within a window, both directions; held-position comparison |
| `dsv/score.py`, `dsv/__main__.py` | score a match with the shipped constants; `python -m dsv score <match_id>`, `python -m dsv site` |
| `dsv/website.py`, `dsv/web/` | the website: builder, pages, the model in JavaScript |
| `dsv/metrics.py`, `dsv/viz.py` | scores and plots |
| `scripts/` | the pipeline, `reports/` and `figs/` the outputs |
