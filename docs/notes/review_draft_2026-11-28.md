# Review draft: "Routed by Cues: A Failure Atlas of VLAs on New Pairings" (ICML 2027)

Reviewer stance: area-chair-level, read cold from `paper/icml2027/main.tex` (abstract to conclusion), with `parts/appendix.tex` and `parts/matrix.tex` checked for every claim I cite. I did not build the PDF. Section numbers below follow the LaTeX order: 1 Intro, 2 Related, 3 Setting, 4 Atlas (4.1 F1, 4.2 F1m, 4.3 F2, 4.4 F7, 4.5 F6), 5 Why (5.1 input, 5.2 pi0, 5.3 patching, 5.4 training alone, 5.5 separation, 5.6 majority rule, 5.7 evidence), 6 Across benchmarks, 7 Limitations, 8 Conclusion.

---

## 1. Summary

The paper evaluates five frozen LIBERO-fine-tuned VLAs (pi0.5, pi0, GR00T N1, X-VLA, SmolVLA) on held-out object-target pairings in a LIBERO-Goal kitchen (scene 1) and a LIBERO-10 living room (scene 2). It catalogues five failure types: the place follows a cue (F1), the held object's outline triggers a high carry (F1m), the habitual object is grasped (F2), a covered target is lost (F6), and relational language is ignored (F7). An entry needs a positive excess failure E over known-partner tasks, a scripted planner reaching .80 on the same states, and an input edit that moves the outcome. The paper then argues that the failures come from "unseparated function in one distributed policy". The evidence for this comes from retrained action experts (frozen VLM, 6k steps, one recipe) fed a privileged target token: (i) pi0 reads the token (share .542) yet places worse than the same network plus a fixed-gain servo (-.256 dev, replicated on three held-out sets); (ii) activation patching on frozen pi0.5 finds no single write above .189; (iii) a newly added pathway on pi0.5 stays unread unless relabelled data force it; (iv) a servo-distilled head outside the network beats the servo-off network by +.191 over four seeds; (v) removing the servo, resolver or pose memory lowers success. A pre-registered three-cue majority rule predicts placement in scene 2 on pi0.5. A cross-benchmark section is a placeholder.

The empirical work is careful, much of it pre-registered, and honestly caveated in the appendix. The body, however, states a causal, architecture-level thesis that the evidence does not reach. The "why" experiments run on a different system (retrained, privileged-token policies) and explain a different failure (lost objects and centimetre misses, not cue-routed mis-placements) than the atlas reports. The paper's own Section 5.4 concedes that a distributed policy separates the function when training demands it, which is what CRAFT shows in-network.

## 2. Scores

| criterion | score |
|---|---|
| Soundness | 2 / 4 |
| Clarity | 2 / 4 |
| Significance | 2 / 4 |
| Originality | 2 / 4 |
| Overall | 4 / 10 (borderline reject) |
| Confidence | 4 / 5 |

## 3. Strongest points

1. **Protocol design.** The three-part atlas criterion (excess failure over known partners, a same-state planner, a causal input edit) is a good template. It separates pairing-specific failure from task difficulty, and the paper applies it honestly: it demotes the new-layout item and scene-2 F1 to limits when the planner misses .80.
2. **Pre-registration and negative results.** Registered predictions, decision rules and deviations are reported, including failed ones: the steerability predictor (App. G), the patching participation ratio (App. D), the H/H* single-seed reads, and the RAA-sL seed-1 memory reversal. That candour is rare and valuable.
3. **The pi0 read-without-control contrast.** The servo-off minus servo-kept gap replicates on four state sets (-.256, -.222, -.208, -.227). The last set uses four seeds with Holm control (App. M2, M5, M6). It is the most robust "why" result in the paper.
4. **The four-seed H\* study.** It is positive on every seed (+.086 to +.256), and the paper explicitly flags its residual confound (form versus separation).
5. **Cross-model breadth.** Running five frozen VLAs is useful, and Table B1 / fig_atlas give a reusable measured-break table.
6. **The scene-2 majority rule.** A pre-registered cue law confirmed on new layouts (.912 of 445) is a genuine predictive result, even if it holds on one model.

## 4. Weaknesses, ranked

### W1 (critical). The architectural causal thesis is not earned, and the paper's own Section 5.4 contradicts it

- **Claims.**
  - Abstract: "Four results show that the failures come from unseparated function in one distributed policy."
  - Section 1: "The failures therefore belong to distributed, unseparated function under behavior cloning, and they appear across five VLAs…"
  - Section 8: "We read this as a property of distributed policies under behavior cloning…"
  - Against these, Section 5.4 says: "CRAFT updates the VLM too and reaches new pairings in-network. We conclude only that a distributed policy separates the function when its training demands it."
- **Why it fails.**
  - A distributed policy that separates the function when its training demands it locates the cause in the training data and recipe, not in the architecture.
  - CRAFT (8.4% to 84.2% on pi0.5, Section 2) fixes the pairings in-network. The Limitations add: "a longer or unfrozen schedule lies outside it."
  - Every "why" experiment uses one recipe: frozen VLM, 6k-step action-expert fine-tune, LIBERO. Each module that "separates" the function also adds structure or privileged information. Section 7 says: "An explicit owner also adds information that an RGB-only VLA lacks."
  - The "therefore" in Section 1 asserts the conclusion before any evidence appears. The causal-confusion step ("so the policy learns the cue") is never tested by manipulating training covariance.
  - The abstract says "Four results" and then lists five.
- **Minimal fix.**
  - Rescope the thesis to the recipe: "Under behavior cloning with a frozen VLM and a short action-expert fine-tune, the policy does not use an exact target it reads. An external owner of the where recovers the gap, so the failures are consistent with unseparated function under this recipe."
  - Cut "therefore belong to distributed, unseparated function" from Section 1.
  - Change "Four results show" to "Five results under one recipe support".
  - Missing evidence, if the architectural claim is kept: an in-network control under the same recipe trained on pairing-covering or cue-decorrelated data (a CRAFT-style split). If that closes the gap, the cause is data coverage; if it does not, the thesis gains real support.

### W2 (critical). The "why" experiments explain a different failure on a different system than the atlas reports

- **Claims.**
  - Section 8: "The input holds the correct answer, a network such as pi0 reads it, and the policy still follows the cue."
  - Section 1 (Contributions): "On pi0 the network reads the target and still fails (read without control)…"
- **Why it fails.**
  - The atlas failures are cue-routed mis-placements by frozen VLAs: the object goes to the trained partner's target.
  - The read-without-control result comes from a retrained pi0 whose state dimensions 0-3 are overwritten by a privileged target token.
  - Its failures are not cue-routed. In Table M1 the W class (object at a known partner's target, i.e. the cue wins) is .03 for pi0 servo-off, .00 for RAA-sL and .12 for A0. The gain sits in class O (lost or far, +.194). App. M1 states that the pre-registered "routing" rule fails on both sets.
  - On pi0.5, the residual failures of the retrained ladder are centimetre release misses: "47 of 51 … releases outside LIBERO's tolerance", and the M class is .42-.54.
  - So "still follows the cue" is contradicted by the appendix. The why-chain explains a release/transport gap in privileged-token retrains, not the F1 routing in frozen VLAs.
- **Minimal fix.**
  - Rewrite the Section 8 sentence to: "a retrained pi0 that reads an exact target token still fails to bring the object there."
  - In Section 5.2, add one sentence reporting the class split: few W, mostly O.
  - Missing evidence: a read-without-control test whose failures are cue-routed (W class). One option is the frozen VLAs with a counterfactual instruction probe on the F1 cells. Another is to show that the retrained policies' residual failures on the F1 pairings are W-class.

### W3 (critical). The activation-patching result is misreported as evidence for distribution

- **Claims.**
  - Section 5.3: "Activation patching on frozen pi0.5 finds no single write that carries the effect … The function is spread over many components."
  - Table 3 row: "the effect is distributed".
  - Abstract: "No single activation write carries the effect."
- **Why it fails.**
  - App. D gives the registered criterion as "largest write under .3 … and a participation ratio … of at least .2". The participation ratio is .155 [.133, .185], "below .2, so the criterion is not met". The registered distributed-binding claim failed, and the body reports it as a success.
  - The same section finds a narrow read site: the residual drops from 1.21 to .10 between layers 13 and 14, so the expert reads the prefix through layer-14 keys and values. The late expert band carries .502. That is evidence for localization of the read.
  - The F7 set is untestable: a left-right swap moves the chunk by .004. Single writes sum to 2.13 times the total.
  - "No single write" is true of nearly every transformer behaviour, including the trained tasks that compose fine. With no contrast against a model that composes, the result cannot bear on the thesis.
  - The Contributions also misattribute it: "On pi0 … the effect spreads over many writes". The patching was run on pi0.5.
- **Minimal fix.**
  - Rewrite 5.3 as: "The registered distributed-binding criterion was not met (participation ratio .155 against .2). The target enters the expert at a narrow site, the keys and values of expert layer 14."
  - Drop "the effect is distributed" from the abstract and Table 3, or replace it with "read site at expert L14".
  - Fix "On pi0" to "On pi0.5" for the patching clause.

### W4 (major). "Separation restores composition" is confounded with a hand-designed controller, and the removal evidence shows dependence, not ownership

- **Claims.**
  - Abstract: "A separate where-head beats the in-network route by +.191 … and removing a module returns the failure it repairs."
  - Section 5.5: "It reaches .892, .931 and .894 on three held-out sets…" and "Removing the servo lowers held-out success by .678 [.492, .864]."
  - Table 3, row "separation restores composition": "remove servo +.678".
- **Why it fails.**
  - (a) The "servo-kept policy" is the network plus a fixed-gain P-controller on the exact target. H\* is an MLP distilled from "the clipped servo law". Section 5.5 itself concedes: "separation and form stay confounded."
  - (b) W5 adds almost nothing on held-out pairings over the servo-kept RAA-sL: +.017 [-.067, +.086] on set 1 and +.008 [-.092, +.086] on set 5 (App. C, M4). The .892/.931/.894 figures are mostly the servo, not the "where-module".
  - (c) Removing the servo drops the checkpoint .503 below a network trained without a servo and collapses trained tasks (.272 against .956). App. M2's own pre-fixed reading rule says this "shows engineering dependence … and says nothing on whether a network can own the where". It does not "return the failure it repairs"; it breaks everything.
  - (d) The resolver and memory removals verify construction (App. L2: "their removal restoring them verifies that they work as built").
  - (e) The F6 that the memory repairs in RAA-sL (.017-.05) is induced by the servo. Frozen pi0.5 scores .517 and fails by centimetre precision.
  - (f) "neither removal moves the other cell" is false on set 1: the memory cross term is -.054 [-.100, -.012], an interval that excludes zero, although it is within the equivalence bound.
  - (g) The residual-policy-learning literature, which shows exactly that a hand-coded controller plus a learned residual beats pure learning, is not cited (Silver et al. 2018; Johannink et al. 2019).
- **Minimal fix.**
  - Drop "removing a module returns the failure it repairs" from the abstract, or restrict it to the resolver and memory, labelled as tests of the system as built.
  - Relabel the Table 3 servo-removal entry as "dependence (noW below A0 by .503)".
  - In 5.5, state that W5 adds +.008/+.017 over the servo-kept policy on N.
  - Change "neither removal moves the other cell" to "both cross terms stay within the equivalence bound".
  - Cite residual RL.
  - Missing evidence: a separate head with a non-servo form (end-to-end trained or class-conditioned), run on multiple seeds, to break the form confound.

### W5 (major). The atlas entries do not meet the atlas's own entry criteria, and two entries are not "new pairings"

- **Claims.**
  - Section 1 (Contributions): "Each entry has an excess failure over known partners, a causal cue test and a same-state reference planner."
  - Abstract: "In each case, changing one visual cue changes the outcome."
  - Section 3: "A cue is any visual feature that covaried with a sub-goal in training."
- **Why it fails.**
  - **Missing E.** F1m, F6 and F7 have no E. They use the high-carry share, the covering cost and agreement shares instead.
  - **F7.** Its "cue" is "ambiguous choice", which is not a visual feature, and its repair is a language resolver, not a cue edit. The cue test fails or is untestable on 3 of 5 models. The appendix also contradicts the body: App. B says "F7 holds on all five VLAs on at least one family", while Section 4.4 says "F7 stays untested on them".
  - **F2.** The cue test fails on SmolVLA ("SmolVLA by nothing").
  - **F1.** There is no cue test on pi0 or X-VLA, and tvpb costs pi0 -.485 on trained tasks.
  - **The F1 cue test adds information.** Role views "paint the active role's entity" and role phrases "restate the instruction". That highlights the answer; it does not remove or move the held-object cue.
  - **F1m.** The cue test runs on pi0.5 only, and App. B says "does not transfer" (GR00T +.025, UNRESOLVED), yet Table 1 lists four models.
  - **Scope.** F6 runs on trained task K1 under occlusion, and F7 runs on relational referents. Neither is "a known object paired with a known target in a new way" (the abstract's definition).
  - **Development states.** Section 7 says "only F1 and F2 replicate on held-out states". The body atlas does not say that F1m, F6 and F7 are development-only.
- **Minimal fix.**
  - Add a criteria-met column to Table 1, one tick per (failure, model) cell for E>0 (interval), planner ≥.80, cue test and held-out replication.
  - Rewrite the abstract sentence as "In F1, F1m, F2 and F6, editing a visual cue changes the outcome; in F7 resolving the referent does".
  - Present F6 and F7 as "adjacent failures beyond new pairings", or redefine the scope.
  - Fix the App. B/body F7 contradiction.
  - Mark F1m, F6 and F7 as development-only in Section 4.

### W6 (major). Section 5.4's title is not supported by its own numbers

- **Claims.**
  - Section 5.4 heading: "Training alone does not separate the function."
  - Section 5.7: "Every repair that reached .80 on held-out pairings with an interval that excludes zero places an explicit component outside the trained weights… Under our recipe no training-only repair reached that level."
- **Why it fails.**
  - The best servo-free route is "−.100 [−.261, +.050]" and "−.086 [−.244, +.056]". Both intervals include zero.
  - The section concludes "The layer can be learned when the data force it", and servo-free routes follow the token on oracle frames (.771, .662).
  - The pi0.5 null is specific to a newly initialised pathway (App. K5); pi0 reads natively at .542.
  - The .80 threshold sits just above A (.778) and is never motivated. CRAFT reaches 84.2% training-only.
  - The ladder steps that build the comparator are themselves non-significant: RAA-s over RAA is +.061 [-.117, +.253], and RAA-sL over RAA-s is +.161 [-.017, +.311]. App. L1: "we attribute part of it to the initialisation". The comparator's edge may come from the LIBERO-fine-tuned initialisation.
  - Section 7 says single-seed gaps of .056 "fall within seed noise". Several body contrasts are of that size: W5 vs ReGuide -.022, RAA-s +.061, best servo-free -.100.
- **Minimal fix.**
  - Retitle 5.4 "A newly added target pathway is used only under data dose".
  - Replace the .80 sentence with "No training-only route was significantly worse than the servo-kept policy on held-out sets, and none matched it at the point estimate", or justify .80 in advance.
  - State that A0 and A share RAA-sL's initialisation, if they do; it is unclear from the text.

### W7 (major). Statistical reporting in the body does not match the protocol, and labels are missing where they matter

- **Claims.**
  - Section 3: "We compute every contrast by a paired bootstrap that resamples tasks and states jointly."
  - Section 5.2: "…(−.222 [−.383, −.069], −.208 [−.317, −.100] and −.227 [−.287, −.164]). The first survives Holm correction over its three registered primaries (adjusted one-sided p = .003)."
- **Why it fails.**
  - **Intervals.** The -.208 interval quoted is the seed-widened, tasks-fixed one. The registered tasks-and-states interval is [-.347, -.069] (Table M6). The four-seed intervals (+.191 [+.107, +.267], -.227) resample "seeds within each arm, then states within each task", so tasks are fixed. Both contradict the Section 3 claim.
  - **Holm family.** It was expanded from three primaries (Table M5, d1' adjusted .0030) to four (Table M7, .0045). The body quotes the smaller value and the three-primary family. Section 3 also says "Holm correction applies once per registration".
  - **Development labels.** Section 3 promises that development reads "carry that label". The body omits the label for the -.256 contrast, the .542 share (development and capture states), F1 .817 (labelled), and the whole of F1m, F6 and F7.
  - **Single seed.** Abstract: "mostly one training seed per policy". In the body, the pi0.5 ladder, every module result, the patching and all removal tests are single-seed. Section 5.5 does not say so.
- **Minimal fix.**
  - Section 3: add "Multi-seed studies resample seeds, then states within tasks (tasks fixed)".
  - Quote the registered interval for -.208.
  - Report the four-primary Holm value, or say both.
  - Add "(development states, one seed)" after -.256, .542 and each F1m/F6/F7 number.
  - Add "one seed" in Section 5.5.

### W8 (major). An unfinished section and inconsistent figure captions

- **Claims.**
  - Section 6 is "\pending{cross-benchmark results…}", and its text is in the present tense: "We evaluate released checkpoints frozen on MESA, BiMESA, RoboCasa365 and RoboTwin 2.0."
  - Section 1 (Contributions): "A final section reserves a slot for the same audit on four further benchmarks."
  - Figure 1 caption: "the architecture of Figure 3 with the failure's site marked."
  - Figure 3 caption: "A separable decomposition built on frozen pi0.5 … Right: the same frozen network with the resolver R, the pose memory M…" and "The tags mark what each module repairs … and say nothing about where failures sit inside a VLA."
- **Why it fails.**
  - A submission cannot carry a placeholder section, and the present tense implies that the experiments ran.
  - Figure 1 claims a failure site; Figure 3 disclaims one.
  - The module system is served on the retrained RAA-sL expert (W5 "of the servo-kept policy"), not on "the same frozen network".
  - "Red tags mark the function each failure lacks" is itself a claim about the VLA.
- **Minimal fix.**
  - Cut Section 6 and the Contributions sentence, or fill them.
  - Figure 3: "the RAA-sL checkpoint (frozen VLM, retrained expert) served with R, M, the role channel and W5". Replace "the function each failure lacks" with "the module that repairs each failure in our system".
  - Figure 1: change "with the failure's site marked" to "with the repairing module marked".

### W9. Numbers in the body against the appendix (37 checked)

| # | body (section) | appendix | status |
|---|---|---|---|
| 1 | share .542 [.478, .609] (Abs, 5.2) | Tab K3b | match |
| 2 | +.191 [+.107, +.267] (Abs, 5.5) | Tab M8 | match (tasks-fixed CI, see W7) |
| 3 | .98-1.00 trained success (1) | App B F1 | match |
| 4 | F1 E pi0.5 +.450 [.28,.61]; pi0 +.225 [.05,.43]; GR00T +.500 [.26,.74]; X-VLA +.379 [.04,.73] (Tab 1) | Tab B1 | match |
| 5 | F1m .625 to .812, +.188 [+.075, +.325] (Tab 1, 4.2) | App B F1m | match |
| 6 | F2 +.650 [.39,.88], +.833 [.67,.96]; role views +.183 [+.021,+.412] (4.3) | Tab B1, App B F2 | match |
| 7 | F6 cost .38 [.28,.48], .60 [.51,.68]; control .967; 44 of 50 within 3 cm (4.5) | App B F6 | match |
| 8 | F7 .40 to 1.00, .20 to .775; 92.5-100% (4.4) | App B F7 | match; body omits that the resolver is paired with a role view ("A resolver plus a role view paints the other bowl") |
| 9 | F7 "others fail the named-bowl control, 0 of 20" (Tab 1) | App B F7: "named plate bowl on 0 of 20"; "F7 holds on all five VLAs on at least one family" | **conflict** (W5) |
| 10 | tvpb .938 vs .454 "on 40 new states"; ReGuide .929 (Fig 1, Tab 1) | App B: .938 vs .454, EQUIVALENT +.008; no state count | "40 new states" **not in appendix** |
| 11 | planner .894 / .883 / .881 (3, 5.1) | App A | match |
| 12 | -.256 [-.386,-.128], K +.094 [+.003,+.208] (5.2) | App K4 | match, but development label missing |
| 13 | -.222 [-.383,-.069] | Tab M3 | match |
| 14 | -.208 [-.317,-.100] | Tab M6: seed-widened; registered [-.347, -.069] | **non-registered interval quoted** |
| 15 | -.227 [-.287,-.164] | Tab M8 | match |
| 16 | Holm adjusted p = .003, "three registered primaries" | Tab M5 .0030; Tab M7 (four primaries) .0045 | **family-dependent** |
| 17 | largest write .189 [.167,.209]; residual 1.21 to .10 (5.3) | App D | numbers match; **verdict misreported** (PR .155 < .2, criterion failed) |
| 18 | ladder: right-grasp .972, placed .400 (5.4) | Tab ladder | match |
| 19 | "+.267 [+.092, +.467] on held-out pairings" (5.4) | Tab ladder implies .656-.389 = .267; CI **not found**; App H gives +.256 [+.077, +.461] on placed-given-grasp | **unsourced CI** |
| 20 | "52,181 frames" (5.4) | not in appendix | **unsourced** |
| 21 | "In 47 of 51 remaining failures" (5.4) | App H: exploratory diagnostic of 160 episodes; RAA has about 124 N failures | **subset not stated** |
| 22 | .717, .878, (.878, .822) (5.4) | Tab ladder | match; RAA-s step n.s. (+.061 [-.117,+.253]) not stated |
| 23 | servo+token .871 [.834,.914]; servo .878; token -.007; seed 2 -.002 (5.4) | App D, Tab share | match |
| 24 | relabel +.272 [+.238,+.312]; crop +.030 [-.034,+.089] (5.4) | App E | match |
| 25 | relabel .778; -.100 [-.261,+.050]; -.086 [-.244,+.056] (5.4) | Tab E1, matrix, Tab M3 | match |
| 26 | phi .771 [.605,.887], .662 [.542,.783]; "follow it on no frame" (5.4) | Tab K1: A+ -.068 [-.210,.042], RAA-sL -.006 | numbers match; "no frame" **overstates** a mean share |
| 27 | W5 .892/.931/.894; ReGuide .914/.883/.917 (5.5) | Tab C2 | match; set 2 removal ran on W6 (Tab removal), body attributes all three to W5 |
| 28 | servo removal .678 [.492,.864]; -.503 [-.806,-.217]; .272 vs .956 (5.5) | Tab M3, App M4 | match |
| 29 | resolver removal -.483/-.504/-.408; memory -.217/-.400/-.367 (5.5) | Tab removal: +.483 ... as "drop" | **sign convention flips**; Table 3 mixes "+.678" and "-.483" |
| 30 | H\* .674 / .483 / .710; -.036 [-.103,+.028]; +.094; +.089 (5.5) | Tab M8, M6, M4 | match |
| 31 | 720 episodes, 0 success (5.6) | App B F1 | match |
| 32 | .912 [.883,.942] of 445 (5.6) | Fig A10, App B | match |
| 33 | "Appendix L0" for partner-count law (5.6) | the text is in App I, not L0 | **wrong cross-reference** |
| 34 | seed gaps .056, .081 (7) | Tab J1 | match |
| 35 | Fig probe caption shares -.007, -.007 [-.013,-.000], -.001, .274 [.239,.314], .124 [.089,.164]; crop .022 [-.046,.089] | Tab share | match |
| 36 | Scene 1 "six trained tasks (K1 to K6)" (3) and "eight known tasks" (5.4) | App A: "Scene 1 has 11 tasks: K1–K4 and K6, and N1–N6" | **internal conflict** (5 or 6 trained; 6 or 8 known) |
| 37 | W6 on "set 2" (Tab C1, C2) | App L5: "(.764 against .931 on a third set)" | **appendix-internal conflict** |

Also: the appendix opens "This part holds every result removed from the main text, with every number unchanged". Items 10, 19 and 20 are body numbers with no appendix source.

### W10. Jargon and undefined terms in the body

Terms that are used before definition or never defined in the body:
- the where, the which, the when (as nouns)
- where-input, where-share (defined loosely in 5.2), where-head, where-module, where channel
- owner, own (a function)
- role views, role phrases, role channel, active role
- servo, servo-kept, servo-off, servo gain
- data dose, relabel route, plain route, crop route, planner-shift route
- "the reference value" (5.4), "the .70 bar" (5.4)
- held-phase, high carry, carry, hand off / hands back, release point for the target's class
- input-only front end
- named-bowl control, spatial and negated family
- testability floor (5.6)
- development reads and states; held-out set numbers ("a seventh held-out set" with no list of sets 1-6 in the body)
- known partners (defined), cross-chunk (Tab 1 header in App), read cliff (Tab 3)
- write (one of 72 attention or MLP writes, defined only in the Fig 2 caption)
- "a broader initialisation" (means LIBERO-fine-tuned)
- "the layer" (5.4, means the state projection)
- W5 (an internal version name)
- privileged perception, perceived poses
- F1m (why "m"?)

Fix: add a five-line terminology paragraph to Section 3 covering roles, the where, the servo, where-share, routes and development versus held-out sets. Rename W5 "the where-module" throughout. Replace "a broader initialisation" with "the LIBERO-fine-tuned initialisation".

Spelling is mixed: "centre", "initialisation" and "labelled" sit beside "behavior" and "summarizes". Pick American spelling for ICML.

### W11. Paragraphs that firehose numbers

- **Section 5.4, paragraph 3** ("With no data dose…"): 14 numbers in 7 sentences across four routes and two sets. Keep the relabel +.272, the best route -.100 and phi .771. Move the rest to Table share.
- **Section 5.4, paragraph 1**: 12 numbers (52,181; 6,001; .972; .400; +.267 [..]; 47/51; 3.7-7.9; 0.9-1.7; .717; .878; .822). Cut it to the R2-to-RAA step and the servo comparator.
- **Section 5.5, paragraph 1**: 11 numbers. Keep the W5 vs ReGuide sentence and the dependence sentence.
- **Section 5.2, paragraph 3**: 11 numbers. Move the three replication intervals to a small table or figure (see section 4b below).
- **Figure 2 caption**: 13 numbers. Move them to the figure itself.
- **Figure 1 caption**: 5 numbers, including "+.450 [.28, .61]", which collides with the .454 success. Section 4.1 then needs "The .450 success rate and the +.450 excess failure are two unrelated quantities that happen to match." Report frozen success on the cue-test states once and drop that sentence.
- **Table 3 rows 4, 6 and 7**: each carries 4-6 intervals. Keep one headline number per row.

### W12. Missing figures (about 2 pages of slack)

The atlas is the headline contribution, yet the body shows frames for only one failure (Fig 1). Section 1 (Contributions), Section 4 and Table 1 cite fig_gallery and fig_atlas as if they were in the body.

- **Move `fig_gallery` into Section 4 (must).** The contributions cite it as the atlas's evidence. Its frames make F1m, F2, F6 and F7 legible, and the section titles alone do not.
- **Move `fig_atlas` into Section 4 (must).** It substantiates "recurrent across five VLAs". It can replace the "models and excess failure" column of Table 1, which then shrinks.
- **`fig_removal2` (optional).** Move it only if the removal claim stays in the abstract. It honestly shows the RAA-sL seed-1 reversal (-.367) and the seed-2 null, which the body omits. If W4's fix demotes the removal claim, leave it in the appendix.
- **`fig_arms` stays in the appendix.** It is per-task ladder detail.
- **A new figure is needed (not in the repo).** The central "why" result, read without control on pi0, has no figure. It should be a small panel of N success for servo-off, servo-kept and H\* across dev and sets 5/6/7, with the four seeds as dots, plus the token share. It fits in one column and could replace the right half of fig_probe, which shows the weaker pi0.5 dose grid.

### W13. Related work misses the closest framings

- Residual policy learning is the direct precedent for "network plus fixed controller beats network": Silver et al. 2018, *Residual Policy Learning*; Johannink et al. 2019, *Residual RL for Robot Control*.
- Modular and compositional generalization: neural module networks (Andreas et al. 2016); SCAN (Lake and Baroni 2018).
- The CRAFT in-network result appears in Section 2 but is never reconciled with the thesis there; it surfaces only in one sentence in 5.4. Fix: one paragraph in Section 2 that states the tension and how the recipe scope resolves it.

### W14. Smaller issues

- Section 5.6: "In scene 2 the cue is position, and the grasp needs it, so painting it out removes required information." This is untested. "An input edit helps only when the cue is not needed" generalizes from one scene. Fix: "We conjecture…", or cut.
- Section 5.6 belongs in Section 4 (descriptive cue law), not in "Why".
- Section 5.1 repeats the Section 3 protocol and ends with a summary closer. Fold it into one sentence of 5.2.
- Section 5.2: "The servo-off network learns from the token alone." It also sees images and language. Fix: "learns the where from the token, with no servo".
- Section 5.2: "Reading the token gives no control." Servo-free routes follow it on oracle frames (.66-.77). Fix: "Reading the token does not buy the servo's success."
- Section 3: "E is positive" does not say whether that means the point estimate or an interval excluding 0 (SmolVLA F1 +.054 [-.00, .14] is "no break"). Fix: state the rule.
- Section 3: "a scripted reference planner that reads simulator state … shows that the input holds the information". Simulator state is not the VLA's input. Fix: lead with the camera-pose (.883) and segmenter (.881) planners.
- Section 2, paragraph 1 cites the authors' own failed steerability predictor as related work. Move it to Section 7.
- Section 2, "In-network and modular fixes": the CRAFT citation is missing from the parenthetical \citealp.

## 5. Prose audit (body: abstract to conclusion, including captions and tables)

### "X rather than Y" / "X, not Y" / "X but not Y"

There are no literal instances. Disguised contrast hedges with the same effect:
1. Section 5.2: "It differs from the encoded-but-unused target of \citet{jiang2610} because here the network uses the token and still places worse."
2. Section 5.4: "We conclude only that a distributed policy separates the function when its training demands it."
3. Section 5.4: "…and the servo-kept networks follow it on no frame."
4. Section 5.5: "The memory result is a location-memory result in the retrained models and says nothing about memory in frozen \pifive{}."
5. Figure 3 caption: "The tags mark what each module repairs in the system we built and say nothing about where failures sit inside a VLA."
6. Section 5.6: "An input edit helps only when the cue is not needed."
7. Section 4.3: "Role views lift \pizero{} by +.183 … and SmolVLA by nothing" (Table 1).

### Passive voice (finite)

1. Abstract: "the habitual object is grasped"
2. Abstract: "a covered target is lost"
3. Abstract: "relational language is ignored". The same three are repeated as the 4.3/4.4/4.5 titles and the Table 1 rows.
4. Section 2: "to places the object was paired with before"
5. Section 5.2: "in which the target is shifted"
6. Figure 2 caption: "from a counterfactual run that names target Y is pasted into the clean run"
7. Figure 2 caption: "The crop route (.022 …) is not drawn."
8. Section 5.4: "The layer can be learned when the data force it"
9. Figure 3 caption: "the state input is dashed because the served model does not read it"
10. Section 5.6: "when the cue is not needed"

Reduced passives, listed for completeness:
- "trained on LIBERO's 40 tasks" (3)
- "painted as its box" (Fig 1, 4.1)
- "chosen by outcome" (Fig 1)
- "trained without a servo" (5.5)
- "trained on the clipped servo law and aimed at a release point learned from the demonstrations" (5.5)
- "built on frozen \pifive" (Fig 3)
- "frozen on MESA…" (6)

### Causal "since"

None.

### "what" as a noun clause

1. Abstract: "We ask how many distinct failures this covers, what routes each one, and why a VLA produces them."
2. Section 1: "We ask how many distinct failures this diagnosis covers, what routes each one, and why a VLA produces them." This is a near-verbatim repeat of the abstract.
3. Figure 3 caption: "The tags mark what each module repairs…"

Related "how much / whether / where" noun clauses:
- Section 5.2: "We measure how much a network's behavior depends on a given input."
- Section 5.4: "…raises the question of whether the network reads the number at all."
- Figure 3 caption: "say nothing about where failures sit inside a VLA."

### Sentences over 35 words

1. Abstract (36): "On five frozen VLAs we find five recurrent failures: the place follows a cue, the held object's outline starts the carry, the habitual object is grasped, a covered target is lost, and relational language is ignored."
2. Section 4.4 (36): "A resolver that turns the relation into one entity lifts \pifive{} from .40 to 1.00 on the spatial family and from .20 to .775 on the negated family (``the bowl that is not on the plate'')."
3. Section 5.4 (36): "In 47 of 51 remaining failures the policy carries the right object to the right target and releases outside LIBERO's tolerance, with misses of 3.7 to 7.9 cm against ReGuide's median of 0.9 to 1.7 cm."
4. Figure 3 caption (37): "Left: standard \pifive{} (VLM prefix of 18 layers feeding an 18-layer flow-matching action expert that outputs a 50-step chunk, 5 steps executed per query; the state input is dashed because the served model does not read it)."

Borderline at 33-35 words:
- Section 1: "On every trained pairing some cue already fixes the answer, … so the policy learns the cue." (35)
- Figure 2 caption: "The servo-kept policy has −.007, … (post hoc)." (34)
- Section 5.7: "Every repair that reached .80 … or a servo)." (34)
- Section 5.1: "A reference planner … (Appendix A)." (33)

### Summary closers and self-answered questions

Summary closers:
1. Section 5.1: "The information sits in the input."
2. Section 5.1: "The failure lies in the use of the information."
3. Section 5.3: "The function is spread over many components." This one is also wrong (W3).
4. Section 5.4: "This servo-kept policy is our comparator below."
5. Section 5.4: "The layer can be learned when the data force it, and otherwise the servo carries the where."
6. Section 5.4: "We conclude only that a distributed policy separates the function when its training demands it."
7. Section 5.5: "…, so the retrained expert depends on the module."
8. Section 4.1: "The .450 success rate and the +.450 excess failure are two unrelated quantities that happen to match."
9. Section 8: "We read this as a property of distributed policies under behavior cloning, and the cross-benchmark audit tests how far it extends."

Self-answered questions:
10. Section 1: "We ask how many distinct failures this diagnosis covers, what routes each one, and why a VLA produces them." The paper then answers it.
11. Section 5.4: "We train the binding into a policy on the same demonstrations and ask whether the place gap closes."
12. Section 5.4: "The servo gain raises the question of whether the network reads the number at all." The next sentence answers it.
13. Section 5.5: "If a failure is a missing function, a module that owns the function should repair the failure, and removing the module should return it." This states the test's premise as if it were the logic. The converse does not establish cause.

Boilerplate signposts:
14. Section 2: "In this section, we place the atlas among benchmarks, diagnoses and fixes."
15. Section 3: "In this section, we define the models, scenes, measures and tests."
16. Section 4: "In this section, we list each failure, the cue that routes it and the result of the cue test."
17. Section 5: "In this section, we test the thesis step by step."
18. Section 6: "In this section, we describe the audit that extends the atlas beyond LIBERO."

## 6. Verdict and what would move the score by 2 points (4 to 6)

As written, the paper is a solid, honest empirical atlas wrapped in a causal architectural thesis that its evidence does not carry. The appendix is more accurate than the body. The four largest problems are:
- the "distributed" claim, which the paper's own Section 5.4 and CRAFT undercut;
- "why" experiments that explain lost-object and centimetre misses in privileged-token retrains, not cue routing in frozen VLAs;
- a failed registered patching criterion reported as support;
- an unfinished Section 6.

To reach 6, do all of these (mostly text, plus one experiment):
1. **Rescope the thesis** to the recipe. Abstract, introduction and conclusion should state the frozen-VLM, short-fine-tune, privileged-token scope, and drop "therefore belong to distributed …" (W1).
2. **Report the patching result as registered** (criterion not met; narrow L14 read site) and remove "distributed" from the evidence chain (W3).
3. **Connect the why to the atlas.** Either report that the retrained policies' residual failures are O/M, not W, and stop claiming "still follows the cue", or add one experiment in which read-without-control failures are W-class (W2).
4. **Demote the servo-removal claim** to dependence and state W5's +.008/+.017 over the servo-kept policy (W4).
5. **Add a criteria-met table** for each (failure, model) cell, mark F1m/F6/F7 as development-only, and fix the abstract's "in each case" (W5).
6. **Cut or fill Section 6**, and fix the Figure 1/Figure 3 captions (W8).
7. **Fix the statistical reporting**: the registered -.208 interval, the Holm family and the tasks-fixed intervals (W7).
8. **Move fig_gallery and fig_atlas into the body** and add a pi0 read-without-control figure (W12).

To reach 7 or above, add the in-network control under the same recipe with pairing-covering or cue-decorrelated data (a CRAFT-style split on matched data, at least two seeds). If the gap persists, the architectural claim earns its place. If it closes, the paper becomes a clean data-coverage result, which is also publishable.
