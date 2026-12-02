# Adversarial review (ICML 2027), 2026-12-02, after the XB fold-in

Paper: "Routed by Cues: A Failure Atlas of Vision-Language-Action Models on New Pairings" (main.tex, parts/appendix.tex, parts/xb_tables.tex).
Checked against: results/bench/xb/read_main_fix1.json, classes.json, gsplit_exploratory.json, experiments/prereg/xb_pred.txt, docs/notes/xb_status.md, experiments/xb_read.py (read only).

## 1. Score

**4/10 (weak reject). Confidence 4/5.**

The paper now claims: (A) on one LIBERO-Goal-derived kitchen and one LIBERO-10 scene, five frozen LIBERO-trained VLAs fail held-out object-target pairings, and a cue drives three of the failures (F1 place, F1m carry, F2 grasp), each backed by an excess-failure estimate, a cue edit and a same-state planner. F1m, F6 and F7 use development states only. (B) A retrained pi0 that is given a privileged target token reads it (share .542, one seed) and still trails a servo-kept twin by .21-.26. Its failures are class O, which is not cue routing. A servo-distilled head recovers +.191 over four seeds. (C) A hypothesis that behavior cloning leaves function separation to the data. (D) New: a registered audit of 12 released model-benchmark pairs on MESA, BiMESA, RoboCasa365 and RoboTwin 2.0. No registered benchmark contrast holds. The partner-count rho is -.219 and fails Holm. The LIBERO-fitted predictor does not transfer. Where any excess exists it is mostly missed grasps and not wrong places. The XB fold-in is honest, but it removes the one result that could have lifted the paper above "a careful LIBERO case study". The title and the opening framing do not yet absorb that.

## 2. The core question: do the title, abstract and framing still hold?

They overclaim. The title promises "A Failure Atlas of VLAs", and "Routed by Cues" names a general mechanism. The paper's own registered test of generality finds that:
- the cue-routed place failure (F1, class W) does not reappear on any of the four benchmarks (W excess at most +.021, Table xb-classes);
- no benchmark-level E has a 95% interval that excludes zero (read_main_fix1.json: every `E_ci[0]` < 0);
- the one cross-benchmark trend (x5) fails Holm, and its pooled rho mixes benchmark, simulator, model family and dataset size (see W2);
- on MESA, with a median of one partner (as sparse as LIBERO scene 1), E is +.13, against +.45 for pi0.5 on LIBERO, and the extra failure is G/O and not W. So pairing-graph sparsity alone does not reproduce the atlas. That contradicts the discussion's sentence "The atlas therefore describes training sets whose pairing graph is sparse".

The cue-routing mechanism is therefore shown in one LIBERO scene family with privileged repairs, and the paper's own audit fails to find it elsewhere. A skeptical reviewer would accept the paper only if it is framed as a LIBERO case study plus a registered negative transfer result.

**Proposed title:** "Cue-Routed Failures on New Pairings in LIBERO, and a Registered Audit That Does Not Find Them Elsewhere". A shorter option: "New Pairings in Frozen VLAs: A LIBERO Failure Atlas and a Registered Four-Benchmark Audit".

**Abstract skeleton (only results already in the paper):**
> We study how frozen VLAs fail on held-out pairings of known objects and targets. In two LIBERO-derived scenes, five frozen VLAs show recurrent failures. For three of them, editing a candidate cue moves the outcome (pi0.5: .450 to .817 with role views, development states; pi0 grasp +.183), and a scripted planner succeeds on the same states (.894). We then ask whether this atlas transfers. A registered audit of 12 released model-benchmark pairs on MESA, BiMESA, RoboCasa365 and RoboTwin 2.0 (25,860 episodes) finds no registered excess-failure contrast. The largest excess is +.13 with an interval touching zero. Held-out pairings on RoboCasa365 are easier than their partners. The wrong-place failure that defines the LIBERO atlas does not appear (wrong-receptacle releases ≤ .04). A LIBERO-fitted failure predictor ranks failing cells below the models' base rates. Excess failure trends down with partner count (rho -.22), and the trend does not survive Holm correction. Separately, a retrained pi0 that reads a privileged target token still places .21-.26 worse than a servo-kept twin, and a servo-distilled head recovers +.191 over four seeds. These failures are control failures, not cue routing. We release the registrations, the atlas protocol and the null audit as a template for testing failure claims across benchmarks.

That framing uses only results already in the paper. It makes the audit a contribution (a registered protocol that falsified its own predictions) and drops "Routed by Cues" as a claim about VLAs in general. It also demotes the hypothesis to a single sentence in the discussion.

## 3. Number audit (XB text against the JSON files)

Verified correct (matches read_main_fix1.json, classes.json or gsplit_exploratory.json):
1. 12 model-benchmark pairs (3+3+3+3). OK.
2. 25,860 episodes = MESA 76x50x3 + BiMESA 62x50x3 + RoboCasa 46x20x3 + RoboTwin 80x10x3. OK.
3. MESA pi0 E +.130 [-.006, +.257]. OK.
4. MESA pi0.5 E +.126 [-.002, +.262]. OK (main text rounds to .13, OK).
5. GR00T N1.6 MESA partner success .290 (untestable). OK.
6. BiMESA E +.067 to +.119. OK.
7. RoboCasa365 E -.087 to -.029. OK.
8. RoboTwin SmolVLA TOST .031. OK.
9. x5 rho -.219 [-.403, -.024], one-sided p .013, Holm-adjusted .065. OK.
10. p1 AUCs .612/.706, .265/.667, .764/.859. OK.
11. RoboTwin p1 deficit -.093 [-.164, -.027]. OK (this is the bootstrap mean; the point estimate is -.095).
12. p2 AUC .530 [.446, .608], n 202. OK as computed (but see item E).
13. G excess: BiMESA pi0 +.163, GR00T +.096; MESA pi0 +.071. OK.
14. W ≤ .04 in every MESA/BiMESA cell type (max .040, BiMESA pi0 held-out). OK.
15. Per-benchmark mean E +.09 (BiMESA), -.06 (RoboCasa), +.02 (RoboTwin). OK.
16. G-split MESA reach-to-other per-episode rate +.040 to +.071, lower bounds -.002 to +.004. OK.
17. Abstract "+.13 at most". OK.

Mismatches and mislabels:
- A. **appendix.tex l.1015**: "on MESA by .110 for GR00T". classes.json gives .5847 - .4753 = .1095, and xb_tables.tex prints +.109. Use .109. This row is also the untestable GR00T, so it should not be cited as evidence (see C).
- B. **main.tex l.192**: "the object never leaves the table in .05 to .16 more". The smallest positive-E G excess is BiMESA pi0.5, .1575 - .1022 = .0553, which rounds to .06 (MESA pi0.5 .0575, also .06). Use ".06 to .16".
- C. **main.tex l.192**: "positive mean excess failure (+.11 ...)" for MESA. +.11 averages in the untestable GR00T (.084). The mean over the two testable models is +.128. Either state that GR00T is included or report +.13.
- D. **xb_tables.tex, p1 RoboCasa365 row**: "diff -.368" while the same row gives AUC .265 and .667 (point difference -.402). xb_read.py stores `diff=np.mean(bootstrap diffs)`, not the point estimate. Report the point difference (MESA -.094, RoboCasa -.402, RoboTwin -.095) with the percentile interval.
- E. **p2 scope (xb_tables.tex p2 row; appendix l.1013; xb_read.py l.179-199)**: the registration says p2 is "pooled over all benchmarks". The read loops only over mesa/robocasa/robotwin, so BiMESA is dropped although `results/bench/xb/pred_bimesa.json` exists. This deviation is not in xb_status.md or the paper. Rerun p2 with BiMESA, or document the deviation.
- F. **main.tex l.192 and appendix l.1011**: "226 held-out cells". 226 are (model, cell) rows over 81 distinct cells (17+8+16+40). The bootstrap correctly resamples (bench, cell), but the text should say "226 model-cell pairs over 81 held-out cells".
- G. **appendix l.1009 vs xb_tables.tex**: pi0.5 RoboTwin TOST is ".055" in the text and ".054" in the table (JSON .0545). Pick one.
- H. **main.tex l.192 / appendix l.1015**: "Where the excess is positive it comes from missed grasps". This is false for RoboTwin X-VLA (E +.073, G +.028, O +.025, H +.020). On MESA pi0.5 G (+.058) and O (+.059) contribute equally, and O ("lifted, released on no receptacle") can contain mis-places that the receptacle matcher missed. The defensible statement is: "on BiMESA mostly G; on MESA G and O about equally; W never".
- I. **appendix l.1015**: "On BiMESA ... the held-out pairings do not shift that pattern". In gsplit_exploratory.json, BiMESA pi0 has a reach-to-other per-episode rate of +.056 [+.012, +.106] and a no-object-reached rate of +.107 [+.008, +.216]. Both lower bounds exceed zero, so they are stronger than any MESA value the text calls weak evidence. The BiMESA "near" share is about 0 for every model (.000-.033), which suggests the 5 cm end-effector criterion does not fit the YAM gripper frame (see W5).
- J. **Unverifiable from the listed JSON files**: the partner-count medians 1/2/4/7 (main l.192) appear only in xb_status.md. No JSON listed here carries them. Add them to read_main_fix1.json or to a table.
- K. **abstract**: "loses to each model's base rate". b2 is one base rate per (model, benchmark) pooled over testable models, so it is constant within a model and its AUC reflects only between-model differences. The deficit is significant on 1 of 3 benchmarks. Write "does not beat a base-rate baseline (significantly worse on RoboTwin 2.0)".
- L. **main.tex l.192 wording**: "the excess failure falls with the smaller partner count" reads as the opposite sign. The appendix wording ("falls as its smaller partner count grows") is correct.

## 4. Top 5 weaknesses (ranked by damage to acceptance)

**W1. Generality: the headline mechanism is LIBERO-only, and the paper's own audit says so.** Cue routing (F1/F1m/F2) rests on one scene family, five checkpoints all fine-tuned on the same 40 LIBERO tasks, and partly on development states (F1m, F6, F7). XB finds no W excess anywhere, including MESA, which is as sparse as LIBERO. The title, abstract opening and discussion still present a general VLA mechanism.
*Smallest fix:* retitle and reframe as in Section 2. Delete "The atlas therefore describes training sets whose pairing graph is sparse". Text only, no GPU.

**W2. The XB positive reading is confounded and overstated.** "Appears only where an object has one or two partners" rests on four benchmark means, none with an interval excluding zero (RoboTwin X-VLA +.073 equals BiMESA pi0.5/GR00T). The pooled x5 rho mixes four simulators, model families and data sizes, and is probably a between-benchmark effect. Missed grasps on rare-partner objects are also predicted by plain data scarcity: fewer demonstrations of the object lead to worse grasps, with no pairing and no cue involved. Partner cells that share only the receptacle contain other objects, so G excess may be an object-difficulty effect.
*Smallest fix (existing logs, CPU sbatch):* (a) within-benchmark Spearman, or a stratified permutation test of x5 (benchmark x model strata), labelled exploratory; (b) object-matched E: held-out versus partner cells that share the object only, which removes object difficulty from the G excess; (c) add object demonstration count (from the audit files) as a covariate or partial correlation. If (b) removes the G excess, say that the residual is object difficulty, not pairing.

**W3. The hypothesis has no supporting evidence and is partly contradicted.** It predicts that frozen VLAs fall back on the cue (W-type) on new pairings. XB shows G/O and no W. Finding B's failures are class O and the paper says they are not cue routing (main l.207). The intro says no experiment links A and B, yet the appendix calls the hypothesis "consistent with the data". The partner-count direction is equally predicted by data scarcity.
*Smallest fix:* move the hypothesis to the discussion as a conjecture and state plainly that XB does not support its mechanism outside LIBERO. As an optional existing-log test of the F2 analogue, use gsplit `other_trained` (the reached object is a trained partner of the instructed receptacle) for held-out G-other against the chance share of such objects in the scene. A positive result would be the only cross-benchmark trace of cue routing. CPU only.

**W4. Finding B and the repairs still carry the earlier review's problems.** The token is privileged, the controller is fixed-form, most arms have one seed, separation is confounded with form (conceded at main l.257), the learned free-form head is not significant, and repairs use simulator masks or depth. With the atlas now local to LIBERO, Finding B is a second LIBERO-only result with no stated generality.
*Smallest fix:* text only. Label B a LIBERO-specific mechanistic case study and cut the "what the network lacks" framing. A multi-seed free-form head would need GPU and is out of scope for a text revision.

**W5. XB execution and reporting gaps a reviewer will find.**
- (i) p2 drops BiMESA against the registration (item E).
- (ii) The pi0-FAST budget exclusion made x1 impossible as registered (3 of 4 needed, then 2 testable). The paper calls x1 "untestable" without saying that the cause is a deviation, and that the budget was later raised and the supplement is pending (xb_status 11:10).
- (iii) RoboCasa365 has 16 of 30 registered held-out cells. xb_status says most zero-count candidates are zero because the object is ineligible for the family, so the survivors are a selected set. That plausibly explains "held-out easier than partners", and neither the shortfall nor the selection is in the paper.
- (iv) The G/W/O/H classifier thresholds (2 cm lift, 10 cm receptacle radius, 8 cm hold) were fixed after registration (xb_status #9), and no validity gate exists, unlike LIBERO's 60/60. The BiMESA near-share of about 0 points to a frame or threshold problem, so "W ≤ .04, the place failure does not reappear" rests on an unvalidated classifier.
- (v) p1 diff is reported as a bootstrap mean (item D).

*Smallest fixes (all existing logs, CPU):* rerun p2 including BiMESA. Add a deviation paragraph in app:xb covering pi0-FAST/x1, the RoboCasa 16/30 shortfall and selection, the classifier thresholds and the p2 scope. Validate the classifier by hand-labelling about 30 rendered episodes per benchmark, or by cross-checking with the benchmarks' own success predicates. Report point AUC differences. Report the pi0-FAST supplement when it lands, or state that it is pending.

GPU need: none of W1-W3 or W5 needs new rollouts. Rendering frames for (iv) is a small sbatch job and needs no new policy rollouts. Only a substantive fix of W4 needs GPU training.

## 5. Internal inconsistencies after the XB fold-in

1. **x5 status.** xb_tables.tex marks x5 "SUPPORTED". main l.190 says "None of the five benchmark contrasts holds as registered" (and calls x5 a benchmark contrast). The intro (l.67) says "no significant effect", and the appendix (l.1011) says "consistent with the data". Use one wording: "nominally supported, fails Holm (adj .065)".
2. **Sparsity explains the atlas, versus the atlas does not reappear.** Discussion l.301 says "The atlas therefore describes training sets whose pairing graph is sparse". sec:xb l.192, the limitations (l.295) and appendix l.1015 say the cue-routed place failure does not reappear, including on MESA and BiMESA, the sparse benchmarks.
3. **Where the excess appears.** The abstract says "appears only where an object has one or two training partners". No E interval excludes zero on any benchmark, and RoboTwin X-VLA (+.073, 7 partners) ≥ BiMESA pi0.5/GR00T.
4. **Source of the excess.** The abstract and l.192 say the extra failures are missed grasps. On MESA pi0.5, G and O contribute equally, and RoboTwin X-VLA is not G-dominated.
5. **x1 status.** The appendix calls x1 "untestable as registered". The tests table also gives x1 an outcome row of "0 of 2 testable satisfy" with p 1.000, and the main text counts it among the contrasts that do not hold. x1 is untestable only because of the budget exclusion, which is not disclosed in the paper.
6. **Untestable model as evidence.** GR00T on MESA is excluded from the registered counts but enters the "+.11" MESA mean (main l.192) and the G-excess evidence (appendix l.1015).
7. **Hypothesis framing.** The intro (l.67) says "no experiment here links Findings A and B" and that the audit finds "the predicted direction". The appendix says the audit leaves the hypothesis "consistent with the data". Yet the mechanism the hypothesis names (falling back on the cue, i.e. W) is absent in XB.
8. **Rounding mismatches:** TOST .055 (text) vs .054 (table); GR00T G .110 (text) vs .109 (table); p1 RoboCasa diff -.368 vs AUCs implying -.402.
9. **Structure.** XB sits as a subsection of "Finding A: the atlas" (sec:xb). Its result is that Finding A does not transfer, and the limitations say "The atlas itself does not transfer as a whole". Move it to its own section after the atlas, or into a "Scope" section.
10. **Typo:** main l.171 "trained tasks,." (stray comma).
11. **Vague verb:** the abstract says the audit "bounds the atlas" without saying what the bound is. State the result: it does not reproduce outside LIBERO.
