# Review draft: "Routed by Cues: A Failure Atlas of Vision-Language-Action Models on New Pairings"

Reviewer read: cold, 2026-12-01. I read the body (main.tex lines 51-287), the repair matrix (parts/matrix.tex) and all of parts/appendix.tex. I could not render the PDF figures (no poppler on this machine), so I judge the figures only by their captions and by what they claim to show.

---

## 1. Summary

The paper studies five frozen LIBERO-trained VLAs (pi0.5, pi0, GR00T N1, X-VLA, SmolVLA) on held-out pairings of known objects and targets in a LIBERO-Goal kitchen (scene 1) and a LIBERO-10 living room (scene 2). It catalogues five failures (F1 place follows a cue, F1m held outline starts the carry, F2 habitual object grasped, F6 covered target lost, F7 relational language unresolved). A failure enters the atlas if it shows (i) a positive excess failure E over known partners, (ii) a scripted reference planner that reaches .80 on the same states, and (iii) a causal cue test. Section 5 then argues why the failures happen. It reports a token-reading pi0 retrain that still trails a servo-assisted twin by about .22 on four held-out sets, activation patching on pi0.5, a dose-by-servo grid of pi0.5 retrains, a serving-time where-module (W5) on the servo-kept checkpoint with removal tests, a servo-distilled where-head (H*) on pi0 that beats the servo-free network by +.191 over four seeds, and a pre-registered majority rule for the winning cue in scene 2. The stated thesis is that behaviour cloning gives a distributed policy no built-in separation of the functions a new pairing needs, so separation is left to the data and the recipe.

The experimental hygiene is unusually careful: pre-registration, Holm families, held-out state sets, deviations listed, failed predictions reported. The atlas half is useful. The "why" half does not connect to the atlas. Its main retrained systems fail by a different mechanism, which the paper itself says is not cue-routed (Sec. 5.2). Its "explicit component" is a privileged fixed-gain controller, and its central separation-versus-form question stays confounded by the paper's own account. Two of the five atlas entries (F6 and F7) do not fit the paper's definition of either "new pairing" or "cue".

---

## 2. Scores

| Axis | Score |
|---|---|
| Soundness | 2 / 4 |
| Clarity / presentation | 2 / 4 |
| Significance | 2 / 4 |
| Originality | 2 / 4 |
| **Overall** | **4 / 10 (weak reject)** |
| Confidence | 4 / 5 |

The overall is between 4 and 5. The rigour and honest reporting push it up. The gap between the thesis and the evidence, the internal number errors and the dense, number-first prose push it down.

---

## 3. Strengths

1. **Pre-registration and honesty.** Every confirmatory read has a registered record, Holm families are named, and failed predictions and deviations are listed in full (App. K6, M2, M3, M5, M6). Few empirical robotics papers do this.
2. **The planner criterion.** The scripted reference planner that has to reach .80 on the same states cleanly separates task-hard cases (the new-layout limit, the scene-2 N1 pairing) from model failures. This is a good methodological contribution.
3. **Causal cue tests.** Editing the candidate cue (painting the bottle as a box, role views, moving or swapping plates) is a clear way to identify the cue, and the scene-2 majority rule (.912 of 445 two-against-one placements, pre-registered on new layouts) is a crisp, falsifiable finding.
4. **Multi-model coverage.** The atlas covers five VLAs and shows that the failures do not all transfer (F2 on pi0 and SmolVLA only; F1m outline edit on pi0.5 only). This heterogeneity is itself informative.
5. **The pi0 "read but not in control" result** replicates on three new held-out sets and four seeds (-.222, -.208, -.227). It is a clean, well-powered negative about learned control from an exact target token.
6. **Self-limiting language.** The paper repeatedly scopes claims to "one recipe" and states that it does not show that the architecture cannot separate.

---

## 4. Weaknesses (ranked)

### W1. The "why" evidence does not explain the atlas failures (claims beyond the evidence; structure)

> "Behavior cloning gives a VLA no built-in separation of the functions a new pairing needs. Every trained pairing has a cue that fixes the answer, so the frozen VLAs fall back on the cue." (Abstract; also Sec. 1, Sec. 5 opener, Conclusion)

> "The pattern differs from the cue-routed failures of the atlas, and we do not claim that the policy follows the cue here." (Sec. 5.2)

**Problem.** The thesis is about why *frozen* VLAs fall back on cues. The evidence in Sec. 5.2-5.5 comes from *retrained* systems (frozen VLM, a 6k-step expert retrain, a privileged target token). By the paper's own account these fail by a different mechanism: only .03 of the pi0 servo-off failures end at a partner's target, and the gain sits in class O. No experiment links the absence of separation to cue fallback in the frozen models. The only frozen-model mechanistic evidence is the patching study (W3), which did not meet its registered criterion. The scene-2 majority rule (Sec. 5.6) describes *which* cue wins and is atlas material, not a "why". So the thesis rests on an argument by analogy across two different systems.

**Minimal fix.** Split the claims explicitly. (a) Atlas: frozen VLAs show cue-routed failures F1, F1m and F2. (b) A separate finding: in a frozen-VLM retrain, a network that reads an exact target token does not convert it into control, and an external controller does. Drop "so the frozen VLAs fall back on the cue" as a causal clause, or state it as a hypothesis. Move Sec. 5.6 into Sec. 4.

### W2. F6 and F7 do not meet the paper's own definitions of "new pairing" and "cue" (claims beyond the evidence; undefined terms)

> "A cue is any visual feature that covaried with a sub-goal in training." (Sec. 3)

> "F6, a covered target is lost | cover over the plate" (Table 1); "The routing cue here is the phrase" (Sec. 4.4)

**Problem.** F6 runs on K1, a *trained* task, with a displaced and covered plate (Fig. A7 caption). It is a partial-observability failure, not a new-pairing failure, and the cover never covaried with anything in training. F7 uses two identical bowls, which is a new scene configuration and not a new pairing of known parts, and its "cue" is a phrase, not a visual feature. Table 1 still lists both as cue-routed failures on new pairings, and the abstract says "A cue routes ... the loss of a covered target". Including them inflates the count from three cue-routed pairing failures to five.

**Minimal fix.** Either broaden the definitions explicitly (for example, "a shortcut the policy uses in place of the instruction or the hidden state") and retitle the atlas, or present F6 and F7 as two adjacent failures (memory and reference resolution) that share the repair framework but are not cue-routed failures on new pairings.

### W3. The patching section claims a narrow read site that the appendix does not support (body-appendix disagreement)

> "The target enters the expert at a narrow site. The residual stream drops from 1.21 at layer 13 to .10 at layer 14, which marks the keys and values of expert layer 14 as the read site." (Sec. 5.3); "Patching on pi0.5 locates a narrow read site." (Contributions)

**Problem.** App. D states: "the effect does not localise (largest write far under .5)". It also says the F7 set is untestable (a left-right swap moves the chunk by .004), single writes sum to 2.13 times the total, there is one noise draw per observation, and none of 10 band-by-set cells is selective (4 are inverse). The residual-stream profile is labelled "descriptive". Failing the *distributed* criterion is not evidence of a *narrow* site, because the registered test was not a localisation test. The layer-14 cliff shows where the expert reads the prefix. It does not show where the *target* is read, as opposed to everything in the prefix.

**Minimal fix.** Rewrite as: "Patching did not meet the registered criterion for a distributed binding, and no single write localises the effect. A descriptive residual-stream profile shows that the expert reads the prefix through the keys and values of layer 14." Remove the contribution bullet or reword it to match.

### W4. The "explicit component" is a privileged hand-coded controller, and separation versus form stays confounded (claims beyond the evidence)

> "Under one recipe ..., training on the same data did not separate the function, and an explicit component did." (Abstract, Sec. 1, Conclusion)

> "Because the head inherits the servo's form, separation and form stay confounded." (Sec. 5.5)

**Problem.** The servo is a saturating P-controller on the exact target position, which is privileged (rendered depth, simulator masks, and zero channel error in scene 2). W5 over the servo-kept policy adds +.017 (set 1), +.017 (set 3) and +.008 (fifth set), all null, so "the explicit component did" in practice means "the servo did". The H* head is distilled from the clipped servo law, and E4's head H, which was learned from demonstrations, is not significant (+.089, p .262). App. K5 concedes that the inductive-bias account "does not explain the behavioural gap" and App. M3 says that the result "neither confirms nor refutes 'separation, not form'". The body sentence asserts the stronger reading.

**Minimal fix.** Replace "an explicit component did" with "a fixed-form controller on a privileged target token did, and a head distilled from that controller recovers most of its gain. Whether separation without the controller's form helps is not shown."

### W5. Body numbers that misstate or misattribute appendix results (number disagreements)

I spot-checked 29 body numbers against the appendix. 23 match. These do not:

| # | Body (section) | Appendix | Problem |
|---|---|---|---|
| a | "Over the servo-kept policy it adds only +.017 and +.037 on the two sets that compare them" (Sec. 5.5) | Set 1 +.017; set 3 +.017 (registered replication); +.037 is the *pooled* secondary over sets 1 and 2 (App. C); fifth set +.008 (App. M2) | There are three set-level comparisons and one pooled value. +.037 is not a set. |
| b | "In an exploratory diagnostic of failure episodes, 47 of 51 releases miss the tolerance by 3.7 to 7.9 cm" placed after the R2 sentence (Sec. 5.4) | App. L1: "In 47 of 51 failures, RAA carries the right object ..." | It reads as R2. It is RAA, a model the body never names in this paragraph. |
| c | "It still places worse than the same network with a fixed-gain controller" (Abstract) | pi0-sL and pi0-A0 are two separately trained policies (App. K, Sec. 5.2 "train two policies") | It is not the same network. |
| d | "These failures are mostly precision and control failures" (Sec. 5.2); "its failures are mostly lost or far objects" (Abstract) | Class O share .47 [.22, .66], M .25. The registered "read but imprecise" rule (M at least half the gain) **failed** on both sets (App. M1, M2) | "Precision" contradicts the failed registered rule, and .47 is not "mostly". |
| e | "Removing the resolver lowers success ... on three sets, and removing the memory lowers F6 success by .217, .400 and .367" (Sec. 5.5, described as the W5 module) | Set 2 runs W6, not W5 (Tables C2, removal). The development read on RAA-sL **reversed** (-.367), and a second seed gave -.067 | The variant is undisclosed and a reversed registered result is omitted from the body. |
| f | "The front end ... matches ReGuide (.929) with no cost on trained tasks" (Sec. 4.1) | On pi0 and SmolVLA, tvpb costs trained tasks -.485 [-.725, -.220] and -.935 (App. B) | "No cost" holds on pi0.5 only. |
| g | "It reaches .892, .931 and .894 ... within a few points of ReGuide" (Sec. 5.5) | Non-inferiority at -.10 NOT SHOWN in both registered tests (App. C, L5) | It omits the registered verdict. |
| h | Table 3 row 1: "five failures; E from +.225 to +.833" | E exists only for F1 and F2; SmolVLA F1 +.054 (no break); F2 E is .000, .017 and .192 (n.s.) on pi0.5, GR00T and X-VLA (Table B1) | The range is selected, and F1m, F6 and F7 have no E. |
| i | Table 2, row F1 pi0.5, "states: held-out", cue test +.367 | Sec. 4.1 says the cue test ran on development states | The states column conflates E with the cue test. |
| j | "The fifth set has an adjusted one-sided p = .003 over its three registered primaries" (Sec. 5.2) | Table M7 gives .0045 for the same d1' over four primaries | Two Holm families for one contrast. State which family governs. |
| k | Glossary: "sets 1-3 ... (set 2 runs the W6 variant)" | Table C2 and Sec. 5.5 report W5 = .931 on set 2, and App. L5 calls set 2 "a third set" | Internal inconsistency about what ran on set 2. |

**Minimal fix.** Correct (a)-(e) and (h) in the text, add the registered verdicts in (f) and (g), split the states column in Table 2, and reconcile the set-2 labelling across the glossary, Table C2 and App. L5.

### W6. Mostly development-state, single-seed, privileged-perception evidence (soundness)

> "The atlas runs mostly on development states, and only F1 and F2 replicate on held-out states." (Sec. 6)

**Problem.** F1m, F6 and F7, three of five entries, are development-only, and their frame figures are chosen by outcome. Every pi0.5 retrain has one seed except RAA-sL (two), and the paper's own seed gap (.056 on N, .081 on K) is as large as several contrasts it interprets (for example W5 minus RAA-sL, and the "-.100" best route). All repairs use rendered depth or simulator masks. The pi0 arms overwrite state dimensions 0-3 and drop delta actions, so they deviate from pi0 as shipped (App. K6). This is in the limitations section, but the abstract and contributions do not reflect it.

**Minimal fix.** Mark F1m, F6 and F7 as "provisional (development states)" in Table 1 and the abstract. State the seed count in every retrain sentence, and mention the pi0 state-overwrite deviation in Sec. 5.2.

### W7. Unclear or undefined terms carry the argument (clarity)

- "**separation**" (Abstract, Sec. 1, Sec. 5) is the central concept and has no operational definition. Is it a where-share above .70, a module boundary, or a learned factorisation?
- "**the where**", "**owner**", "**sole ownership**", "**form**" (Sec. 5.5-5.6) are used as technical terms without definitions.
- "**cross-chunk E**" and "**within-chunk E**" appear in Table B1 and App. B. The body defines only a plain E.
- "**cross terms**" and "**equivalence bound**" (Sec. 5.5): "Both cross terms stay within the equivalence bound". Neither is defined in the body.
- "**seed-widened**" interval for a single-seed sixth set (Sec. 5.2).
- "**held-out pairings**" versus "**held-out sets**" versus "**development states**": "-.256 ... development states" sits next to "on held-out pairings", which confuses a cold reader.
- "**data dose**", "**relabel route**", "**planner-shift route**", "**role channel**", "**high carry**" are first used without definition or are defined only in the appendix.
- "**testability floor**" (Sec. 5.6) is defined only in App. A.

**Minimal fix.** Expand the Terms paragraph in Sec. 3 to cover separation (operationally), owner and form, E variants, cross term and equivalence bound, data dose, and the difference between state sets and pairings.

### W8. Section 5 paragraphs fire off numbers instead of making one point (clarity, structure)

> "Reading the token does not buy the servo's success. The servo-off network scores .506 ... (-.256 [-.386, -.128], ...) ... -.222 [-.383, -.069] on the fifth, -.208 on the sixth (registered interval [-.347, -.069]; seed-widened [-.317, -.100]) and -.227 [-.287, -.164] on the seventh. The fifth set has an adjusted one-sided p = .003 ..." (Sec. 5.2, para. 2)

**Problem.** This paragraph and those in Sec. 5.4 (para. 1-3), Sec. 5.5 (para. 1-2) and Sec. 5.6 carry 8-15 numbers each. Sec. 5.4 para. 1 walks R2, then RAA (unnamed), then RAA-s, then RAA-sL, and never says what the paragraph establishes. The reader cannot tell which number carries the point.

**Minimal fix.** One claim per paragraph, one headline number with its interval, and a pointer to a table. For example, Sec. 5.2: "Across four held-out sets and up to four seeds, the servo-off network trails its servo-kept twin by .21-.26 (Table X)."

### W9. Missing related work (significance, originality)

**Problem.** Missing items:
- **CLIPort** (Shridhar et al., 2021) and **Transporter Networks** (Zeng et al., 2020), which separate *what* from *where* architecturally in language-conditioned manipulation. They are the closest precedent for the "explicit where-owner" thesis.
- **VIMA** (Jiang et al., 2022), with explicit systematic-generalisation levels for novel object-target combinations.
- **Bahdanau et al. (2019)**, "Systematic Generalization: What Is Required and Can It Be Learned?", which asks this same inductive-bias question for modular versus distributed networks.
- **Neural module networks** (Andreas et al., 2016) and **Recurrent Independent Mechanisms** (Goyal et al., 2021).
- On causal confusion: **OREO** (Park et al., 2021) and other object-aware regularisation against copycat shortcuts.
- **Activation patching methodology**: Meng et al. (2022), Wang et al. (2023, IOI), and Zhang and Nanda (2024) on best practices, which matter given the noise and coverage caveats in App. D.
- **Compositional generalisation** framing: Lake and Baroni (2018, SCAN) and Hupkes et al. (2020).

Object-centric architectures are pushed to the appendix (App. L0), even though OA-WAM is called "the closest precedent for our channel" (App. I).

**Minimal fix.** Add a paragraph on modular and inductive-bias approaches (CLIPort, Transporter, NMN, Bahdanau et al.) and one on systematic-generalisation benchmarks in manipulation (VIMA). Move OA-WAM and FOCI into the body.

### W10. Negative results relevant to the thesis are in the appendix only (soundness, selective reporting)

**Problem.** App. L3 and the repair matrix show that RAA, the role-channel retrain, drops to .100 on a moved plate where frozen pi0.5 scores .975 (-.875). A narrow retrain R2 releases at the trained position on 31 of 40. The repair therefore induces a new failure. The memory-removal reversal (W5e), the tvpb collapse on pi0 and SmolVLA (W5f), and the failure of the learned head H (+.089, n.s.) are also missing from the body. Together they weaken the reading that explicit structure is a clean fix.

**Minimal fix.** Add one sentence each in Sec. 5.4 and 5.5, and add a "costs" column to Table 3.

### W11. Figures and tables: captions are not self-contained, and tables are redundant (clarity)

- **Fig. 1** caption: "The same state with the cue removed (ReGuide with perceived poses)". ReGuide does not remove the cue. It transports the arm with an external controller. The caption also refers to "the architecture of Figure 6", which comes three pages later.
- **Fig. 3** (atlas panels) mixes four different measures (E, high-carry share, agreement share, covering cost) on one figure, with "a blank row means no read". The reader needs the measure and its direction per panel. The caption defers numbers to an appendix table.
- **Fig. 4** (probe) packs patching, a residual profile, band shares and a 2x3 dose-by-servo grid. The caption lists seven numbers and the unexplained "pass bar is .70". It should define where-share and say what the bar means.
- **Fig. 5** (arch) uses R, M, "closed-gripper command" and "share -.007" without defining them. The note "the state input is dashed because the served model ignores it" applies to pi0.5 base, while the right panel is a retrained checkpoint, which is confusing.
- **Tables 1, 2 and 3** repeat the same cue-test numbers three times (.450 to .817; +.188; +.183). Table 2 uses "no E" in the E column for three of five failures.
- **Matrix (App.)** labels "servo off -.678", but that number is W5 minus noW, not a servo-off retrain.

**Minimal fix.** Merge Tables 1 and 2 into one atlas table, with columns for the cue, E or break measure, the cue test, the planner and the states. Split Fig. 4 into patching and dose grid. Make each caption define its measure and direction, and fix the Fig. 1 "cue removed" wording.

### W12. Structure and flow (clarity)

- The intro asks three questions ("how many distinct failures..., which cue routes each, and why") and answers them in the next paragraph ("Our answer has two parts"). The two parts are not clearly delineated.
- The contributions paragraph is a list of results rather than contributions and does not mention the planner criterion, which is arguably the main methodological contribution.
- Sec. 5.1 is two sentences and repeats the entry criterion from Sec. 3.
- Sec. 5 alternates between frozen pi0.5 (5.3), retrained pi0 (5.2, 5.5 end), retrained pi0.5 (5.4, 5.5) and frozen scene 2 (5.6). The reader loses track of which system each claim is about.
- Sec. 5.7 repeats the evidence. The Conclusion repeats the abstract almost verbatim.
- The cross-benchmark appendix is a pending placeholder (App. xb, red \pending macro). It should not appear in a submission.

**Minimal fix.** Reorder Sec. 5 by system: frozen models (patching, then the scene-2 rule moved to Sec. 4) followed by retrained models (pi0 read, pi0.5 dose grid, owner and head). Cut Sec. 5.1 and 5.7 to one sentence each. Remove the pending appendix.

---

## 5. Prose audit of the body (main.tex lines 51-287)

Line numbers refer to main.tex.

### "X rather than Y", "X, not Y", "X but not Y"
No literal instances. Near-equivalent contrast constructions:
- l.52, 63, 287: "training on the same data did not separate the function, and an explicit component did" ("not A, B" in two clauses; appears three times).
- l.166: "the edit may supply the answer in place of removing the cue" ("X in place of Y").
- l.63, 287: "and our experiments do not show that the architecture cannot separate" / "The architecture itself is not shown to be unable to separate" (double negative).

### Passive voice
- l.61: "the instructed target is encoded in the network"
- l.80: "the instructed target is encoded"; "places the object was paired with before"
- l.92: "Development states are the start states used while we built each test" (reduced passive)
- l.153, 68: "chosen by outcome" (captions)
- l.172 (subsection title): "The habitual object is grasped"; also Table 1 row and Fig. 2 caption
- l.178: "The relation is ignored on 4 of 6 cells"
- l.212: "The crop route (.022) is omitted"
- l.216 (subsection title): "A new pathway is used only under data dose"
- l.238: "the state input is dashed"
- l.287: "The architecture itself is not shown to be unable to separate"

### Causal "since"
None found.

### "What" as a noun clause
None found.

### Sentences over 35 words
- l.225: "On oracle frames where only the token names the target, two routes follow it (relabel and planner-shift: .662 [.542, .783] and .771 [.605, .887]) and the servo-kept networks follow it at a share near zero (Appendix L4)." (about 37 words)

Borderline (30-35 words, with intervals counted as one token each): l.59 (VLAs reach .98 to 1.00 ...), l.78 (LIBERO-PRO and LIBERO-Plus ...), l.82 (Other fixes add a planner ...), l.94 (It reaches .883 from camera poses ...), l.200 (The gap replicates on three new held-out sets ...), l.207 (Activation patching on frozen pi0.5 ...), l.247 (In scene 2, none of the 720 episodes ...), l.281 (The entity estimator and ReGuide's runs ...).

### Summary closers
- l.63: "The failures therefore point at a missing inductive bias in distributed policies. Separation is left to the data and the recipe, ..."
- l.102: "F1, F1m, F2, F6 and F7 are cue-routed failures of frozen VLAs."
- l.178: "The routing cue here is the phrase, and the test resolves the referent in language."
- l.193: "The information sits in the input, and the policy fails to use it."
- l.202: "The pattern differs from the cue-routed failures of the atlas, ..."
- l.225: "The state projection can learn the token when the data force it, and otherwise the servo carries the where. CRAFT ... so separation depends on the recipe."
- l.233: "These removals verify that the modules work as built."
- l.252: "The repairs that matched ReGuide place an explicit component outside the trained weights."
- l.287: "The architecture itself is not shown to be unable to separate."

### Self-answered questions
- l.61-63: "We ask how many distinct failures this diagnosis covers, which cue routes each, and why a VLA produces them. Our answer has two parts." (an embedded question answered immediately)
- l.231: "Removing the servo is a dependence test." (it answers an unstated "what does removal show?")

### Choppy runs of short sentences
- l.52 (abstract, end): "A retrained pi0 reads ... It still places worse ... A separate where-head ... CRAFT ... shows a recipe that can separate. The failures point at a missing inductive bias: ... All results come from LIBERO with privileged perception."
- l.72 (Contributions): "The atlas failures of frozen VLAs are cue-routed. We then give evidence on why. ..."
- l.170: "On pi0.5, the high carry follows the outline ... Painting the held bottle ... The edit does not transfer to GR00T (+.025, unresolved)." (three short sentences, no connective)
- l.174 (Sec. 4.3, whole subsection): three short sentences.
- l.182: "A cylinder covers a displaced plate. ... A control with the cylinder ... All F6 reads use development states."
- l.193: "The information sits in the input, and the policy fails to use it." after a two-sentence section
- l.287 (Conclusion): "The input holds the answer. Under one recipe, ... CRAFT shows ... The failures therefore point ... The architecture itself is not shown ..."

---

## 6. What would move the score by 2 points (4 to 6)

### No new experiments
1. **Rescope the thesis** to what the evidence shows. Split the paper into (a) an atlas of cue-routed failures F1, F1m and F2, plus adjacent failures F6 (memory) and F7 (reference), and (b) a frozen-VLM retrain finding that an exact target token is read but not converted into control. State the inductive-bias reading as a hypothesis (W1, W2, W4).
2. **Fix every number in W5**: (a)-(k), especially the "+.017 and +.037 on two sets" sentence, the 47-of-51 misattribution, "the same network", and "mostly precision" against the failed registered rule.
3. **Rewrite the patching claim** to match App. D (W3).
4. **Report the costs in the body**: the RAA moved-plate collapse, the memory-removal reversal, tvpb on pi0 and SmolVLA, and the non-significant head H (W10).
5. **Define separation operationally** and add the missing terms to Sec. 3 (W7).
6. **Restructure Sec. 5** by system, merge Tables 1 and 2, apply one point per paragraph, add the missing related work, and remove the pending appendix (W8, W9, W11, W12).

### New experiments
1. **Separation without servo form.** Train a separate where-head from demonstrations only (not distilled from the servo law) that passes the G1-G3 gates. Compare it to the in-network route on the four-seed protocol. This is the experiment that would test the thesis directly.
2. **An unfrozen-VLM recipe**, or one CRAFT/ACT-VLA split, under matched data. Without it, "separation is left to the data and the recipe" says nothing about recipes that matter in practice.
3. **Link the mechanism to frozen-VLA cue routing.** For example, a targeted patching test of instruction tokens versus cue tokens at expert layer 14 (proposed in App. D), with a registered localisation criterion on F1 states.
4. **Held-out-state replication of F1m, F6 and F7**, and multi-seed pi0.5 routes (at least three seeds for A, A0 and RAA-sL).
5. **Non-privileged perception** for the servo and W5 (learned segmenter plus RGB depth estimate), to show that the repair does not depend on privileged inputs.
6. **The cross-benchmark audit** (MESA, RoboCasa, RoboTwin) already protocolled in App. xb, to show the atlas is not a LIBERO artefact.
