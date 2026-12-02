# XB deep dive: what goes wrong on RoboCasa365 and RoboTwin 2.0 (EXPLORATORY, post hoc)

Script `experiments/xb_deep_rcrt.py` (plan in its docstring, written before the first run), results `results/bench/xb/deep_rcrt.json`.
Nothing here is registered. Cell = RoboCasa family x object (46 cells, 20 eps/cell/model, 920 eps/model, models groot15 / pi0 / pi05) or
RoboTwin task x A-instance x B-instance (80 cells, 10 eps/cell/model, 800 eps/model, models pi05 / smolvla / xvla). CIs = cell bootstrap,
B=1000, `default_rng(0)`; `*` = CI excludes 0. Classes are the unchanged `cls_rc` / `cls_rt` of `xb_classes.py`.

## Data problems (read first)
1. RoboCasa `eef` is frozen: max ||eef_t - eef_0|| = 0.000 m in all 2760 episodes (successes included; the gripper width and object tracks are live).
   So `cls_rc` H means "object ended within 8 cm of the INITIAL hand pose", and the planned eef-proximity rule for G (fumbled / reached distractor) is
   invalid. Its output is stored in the JSON only for the record (it labels 90-95% of G "none"). Replacement used: gripper width from `grip`
   (never closed: min width >= 4 cm; closed on nothing: < 1 cm; otherwise partial). Spot-checked on 3 episodes (below).
2. RoboCasa H check: of H episodes, only 4/22 (groot15), 7/25 (pi0), 39/133 (pi05) have the object lifted >= 2 cm and the gripper still holding at the end;
   15/22, 15/25, 76/133 end with the gripper open. pi05's 14.5% "H" is therefore mostly something else (object put down near the start hand pose). Treat H on RoboCasa as unreliable.
3. No object size in `object_registry.json` (graspable flags only) and none encoded in RoboTwin instance ids: size covariate skipped. RoboTwin has no W class (no competing receptacle) and 0 error episodes.
4. RoboCasa receptacle covariates take 3 values (one per family): they are confounded with family, within-family correlation undefined.
5. RoboCasa target position proxy: `container` for microwave, the distractor placed in the receptacle (`distr_sink`, `distr_cab`) otherwise. Robot position proxy = initial eef (the only robot pose logged).
6. RoboTwin `track` columns 7, 8 are undocumented; read as left/right gripper opening (1 open, 0 closed) from spot checks; validated: successful episodes close the gripper on the side of A's start (555/572 pi05, 222/243 smolvla, 419/443 xvla single-arm episodes).
7. Cell success is noisy: expected binomial noise is 15% (RoboCasa) and 26% (RoboTwin) of the model x cell success variance.
8. The first two script runs wrote JSONs that were later superseded (eef-based E; mislabelled arm columns); the superseded files are in `.claude_tmp/pp/`, not committed.

## A. Failure-mode atlas
Class shares over all cells (n = episodes per model):

| bench | model | n | S | G | H | W | O | X |
|---|---|---|---|---|---|---|---|---|
| RoboCasa | groot15 | 920 | .751 | .109 | .024 | .076 | .040 | 0 |
| RoboCasa | pi0 | 920 | .547 | .322 | .027 | .089 | .015 | 0 |
| RoboCasa | pi05 | 920 | .634 | .132 | .145 | .059 | .032 | 0 |
| RoboTwin | pi05 | 800 | .730 | .159 | .049 | 0 | .062 | 0 |
| RoboTwin | smolvla | 800 | .307 | .611 | .045 | 0 | .036 | 0 |
| RoboTwin | xvla | 800 | .564 | .264 | .098 | 0 | .075 | 0 |

RoboCasa success by family (groot15 / pi0 / pi05; n = 380 cabinet, 240 microwave, 300 sink per model): cabinet .82 / .66 / .79, microwave .47 / .29 / .20, sink .89 / .61 / .78.
Dominant failure class: G for all models except groot15 on cabinet and sink (W) and pi05 on microwave (H). All 10 worst RoboCasa cells are counter->microwave
(mean success .18 to .37; worst: canned food (held-out) .18, potato .28, mushroom .30, kebab skewer .30); dominant class G (H for pi05 on 5 of them).
Hard objects across families (mean of models): canned food .18, eggplant .32, potato .28, hotdog bun .32, carrot .42, tupperware .32; easy: mug, rolling pin, whisk (groot15 1.00), avocado, cucumber.
RoboTwin: left .69 / .27 / .59 vs right .77 / .35 / .54 (pi05 / smolvla / xvla, n = 400 per task per model). The 10 worst cells (mean .17 to .37) are 7 held-out and 3 partner, all dominated by G; worst: phone/base0 left of stapler/base2 (.17), coffee-box/base4 left of rubikscube/base0 (.23).
By A category: bell is worst for pi05 (.52, n = 60) and smolvla (.13); tea-box worst for xvla (.20, n = 50); stapler best for pi05 (.88, n = 80). Per-object / per-B tables and example episode paths (2 per class for each worst cell) are in the JSON (`A_atlas`).

## B. Shared cell difficulty
| bench | pairwise Spearman of cell success [CI] | within-model odd/even split-half | variance share cell / model / residual | binomial-noise ceiling |
|---|---|---|---|---|
| RoboCasa (46 cells) | groot15~pi0 .61 [.35,.80]*; groot15~pi05 .71 [.48,.84]*; pi0~pi05 .81 [.64,.90]* | .60 / .60 / .73 | .75 [.66,.83] / .12 [.08,.19] / .12 [.09,.17] | .15 |
| RoboTwin (80 cells) | pi05~smolvla .28 [.06,.48]*; pi05~xvla .26 [.02,.45]*; smolvla~xvla .20 [-.00,.38] | .36 / .20 / .55 | .28 [.21,.35] / .44 [.38,.52] / .28 [.23,.33] | .26 |

RoboCasa failures are properties of the cell (object x receptacle): the three models agree about as well as a model agrees with itself, and the residual is about the noise ceiling.
RoboTwin cell difficulty is weakly shared; most variance is between models (SmolVLA .31 vs pi05 .73).

## C. Correlates (Spearman of cell success; pooled = mean over models; raw / within family or task)
| covariate | RoboCasa pooled raw | RoboCasa pooled within-family | RoboTwin pooled raw | RoboTwin per model (raw) |
|---|---|---|---|---|
| object training eps (RC: object; RT: A category) | +.02 [-.30,+.31] | +.02 [-.29,+.31] | A cat +.38 [.16,.56]* | pi05 +.35*, smolvla +.30*, xvla +.18 |
| object training eps, instance level (RT) | n/a | n/a | +.06 [-.19,+.29] | -.06, -.08, +.23* |
| receptacle / B training eps | RC family eps +.06 [-.23,+.35] (family-confounded) | undefined | B cat -.11 [-.31,+.12]; B inst -.03 [-.26,+.18] | pi05 B cat -.22*, others ns |
| object partner count | +.03 [-.26,+.35] | +.30 [.05,.52]* (pi0 +.32*, pi05 +.33*, groot15 -.05) | +.03 [-.21,+.27] | xvla +.23*, pi05 -.08, smolvla -.12 |
| receptacle partner count | +.61 [.34,.79]* (family-confounded) | undefined | -.05 [-.26,+.16] | all ns |
| object -> target xy distance | +.02 [-.36,+.37] | -.01 [-.39,+.32] | n/a | n/a |
| object -> robot (initial eef) xy distance | -.60 [-.77,-.33]* | -.14 [-.42,+.24] | n/a | n/a |
| nearest distractor distance | -.56 [-.75,-.26]* | +.03 [-.31,+.39] | n/a | n/a |
| A-B reset xy distance | n/a | n/a | -.07 [-.28,+.13] (within task -.15 [-.38,+.07]) | smolvla within-task -.32 [-.51,-.09]*, others ns |
| instruction words | n/a (template) | n/a | -.08 [-.30,+.16] | all ns |

The RoboCasa raw geometry correlations disappear within family: they come from the microwave family (hard, objects farther from the robot) and are not an object-level effect.
Object training frequency does not predict RoboCasa success at all. On RoboTwin, only the A-category training count has a consistent positive sign (3/3 models, 2/3 CIs exclude 0).

Why RoboCasa held-out cells look easier (cell means, n = 16 held-out / 30 partner cells): mean-over-models success .684 vs .622 (diff +.062 [-.063,+.182], ns; per model +.070, +.029, +.087, all ns).
Held-out objects are NOT more frequent in training (object training eps 44.8 vs 48.4, diff -3.6 [-25.0,+23.5]); they are placed closer (object -> target -.14 m [-.27,-.00]*, nearest distractor -.10 m [-.17,-.02]*, object -> robot -.16 m [-.33,+.02]) because held-out cells sit in the easier families:
held-out cells are 2/16 microwave, 9/16 cabinet, 5/16 sink; partner cells are 10/30 each. With family dummies the held-out coefficient is -.03 [-.09,+.03]; adding all covariates, +.02 [-.09,+.10]. So within a family held-out is about partner; the apparent advantage is family composition (ns anyway).
RoboTwin: held-out instances have fewer training episodes (A instance 9.95 vs 16.15, diff -6.2*; partner count 8.9 vs 13.1, diff -4.2*) yet success differs by -.024 [-.084,+.042]; OLS held-out coefficient -.02 -> +.02 with covariates (all ns). Training counts at instance level barely predict success, which is why the held-out cost is ~0.

## D. Timing
Every failure on both benchmarks runs to the horizon (RoboCasa 229/229 groot15, 417/417 pi0, 337/337 pi05; RoboTwin 216/216 pi05, 554/554 smolvla, 349/349 xvla); 0 early-terminated failures, 0 error episodes.
Successes take about 37-51% of the horizon (RoboCasa mean fraction .37 / .44 / .51; RoboTwin about 150 steps of 400, .37-.40). Held-out minus partner steps-to-success fraction: RoboCasa -.003 [-.04,+.03], +.005 [-.04,+.05], -.001 [-.07,+.08]; RoboTwin -.012 [-.034,+.007], +.006 [-.022,+.033], +.027 [-.003,+.059]. No timing difference.

## E. G failures and geometry
RoboCasa G (gripper width; eef is frozen): pi0 296 G: 224 closed on nothing, 70 never closed, 2 partial; pi05 121 G: 88 / 33 / 0; groot15 100 G: 40 / 58 / 2. The object moved > 2 cm in 21% (groot15), 27% (pi0), 36% (pi05) of G episodes.
Never-closing is concentrated in microwave (groot15 49 of 67 G; pi0 55 of 123; pi05 30 of 47); cabinet and sink G are almost all grasp attempts that closed on nothing (pi0 cabinet 80/82, sink 77/91; pi05 sink 41/41). Held-out vs partner G mix is similar (e.g. pi0 closed-empty 83/98 vs 141/198).
RoboTwin G (n = 127 pi05, 489 smolvla, 211 xvla): a grasp was attempted (a gripper closed) in 125, 489, 211 of them, so G is a missed or failed grasp, not inaction. A was pushed > 2 cm in 67 (53%), 170 (35%), 95 (45%); B was displaced > 2 cm in 53 (42%), 175 (36%), 139 (66%).
RoboTwin O/H final A relative to B (side by the successes' convention: left task A.x < B.x for 620/620 successes, right task A.x > B.x for 661/661): side correct in O 24/50, 23/29, 37/60 and H 32/39, 33/36, 60/78 (pi05, smolvla, xvla). Median final A-B xy distance in O/H .11-.26 m vs .12-.13 m in successes. pi05's O failures use the arm on the opposite side from A in 20 of 43 single-arm episodes (successes: 17/572).

## F. RoboCasa W
W n = 70 groot15, 82 pi0, 54 pi05. The wrong fixture is always a different class from the instructed one (same class 0 by the rule) and almost always adjacent: median 0.12-0.15 m from the instructed fixture, within 1 m in 70/70, 77/82, 50/54.
Microwave W lands on the stove (14, 8, 13), drawers (10, 3, 6) or oven/side cabinet; sink W lands on a hinge cabinet (17, 16, 7); cabinet W lands on drawers (6, 22, 7), boxes or the toaster oven. The object is placed on the neighbouring surface, not put in the instructed receptacle.

## Spot checks (rules in E; raw positions printed in the job output)
- `roll/robocasa/pi0/counter_to_microwave__tomato/ep1`: eef identical (3.131, -0.798, 1.177) in all printed rows; grip width .047 -> .079 -> .001 (closed on nothing); tomato stays at (2.79, -0.61, 0.97) within 2 cm: G / closed_empty confirmed, eef frozen confirmed.
- `roll/robocasa/pi0/counter_to_microwave__hotdog_bun/ep4`: grip width .08 throughout (never closed), object unmoved: never_closed confirmed.
- `roll/robotwin/pi05/place_a2b_left/047_mouse-base0__073_rubikscube-base1/ep9`: A at (-.188, -.028, .741) -> (-.081, -.342, .741), z never rises, left gripper closes at step 101: G / pushed (A moved 31 cm) confirmed; and the success `place_a2b_right/...048_stapler-base1/ep2` has A.x - B.x = +.12 at the end (right = A at larger x) with only the right gripper closing, confirming the side and arm columns.

## Reading
On RoboCasa365 the failures are mostly property of the task cell rather than of the model: cell identity carries 75% of the success variance and the three models rank cells alike (rho .61-.81, about their split-half reliability), with the counter->microwave family the clear failure region (success .20-.47 vs .61-.89 in cabinet and sink, and all 10 worst cells).
The dominant failure is G, the object never leaves the counter, and the gripper log shows it is mostly a grasp attempt that closes on nothing (pi0 and pi05 on cabinet and sink), while in the microwave family much of G is no grasp attempt at all (gripper never closes in 49/67 groot15 and 55/123 pi0 G episodes), which fits a task-level (door / reach) problem; this is a descriptive reading, not tested.
Wrong-receptacle failures (W, 6-9%) are placements on the neighbouring fixture a few centimetres to a decimetre from the instructed one, never the same class, so the instruction is followed to the right neighbourhood and missed by placement precision, not by confusing receptacle types.
Object training frequency does not predict RoboCasa success (rho +.02, CI [-.30,+.31]) and held-out objects are not more frequent, so the held-out advantage is not a data-count effect: held-out cells are over-represented in the easier families (2/16 microwave vs 10/30 for partner cells) and the within-family difference is -.03 [-.09,+.03].
RoboTwin 2.0 is different in kind: the models mostly differ in overall competence (model share .44 vs cell .28; SmolVLA .31 vs pi05 .73, with 61% G for SmolVLA), cell difficulty is only weakly shared (rho .20-.28) and about as large as the noise ceiling, so most per-cell differences cannot be told from sampling noise at 10 episodes per cell.
Nearly every RoboTwin failure is a grasp that was attempted and missed or that pushed the object (G; gripper closed in >98% of G episodes, A pushed > 2 cm in 35-53%, B knocked in up to 66% for X-VLA), and failures that do lift the object mostly end on the correct side (H 77-92%, O 48-79%) but off the target distance; nothing in the data points to the pairing being misunderstood.
Robust (CI excludes 0, consistent across models): RoboCasa cell-level agreement between models, microwave as the failure region, all failures run to the horizon with no timing difference between held-out and partner cells, RoboTwin A-category training count positive (3/3 signs, 2/3 CIs excluding 0, pooled +.38 [.16,.56]).
Weak or single-model (do not lean on them): RoboCasa object partner count within family (2 of 3 models), RoboTwin B-category count for pi05 only, the SmolVLA within-task A-B distance, X-VLA instance-level effects, and the RoboCasa H class (the eef log is frozen).
