# Novelty and value analysis, "Routed by Cues" (2026-11-28)

Reviewer stance: an independent senior ML/robotics reviewer. Target: ICML 2027 (deadline 22 Jan 2027).
Inputs read: `paper/icml2027/main.tex` (full), `parts/matrix.tex`, the appendix section headers, `docs/PLAN_GOAL3.md`,
`experiments/prereg/xb_pred.txt`, `docs/notes/{fp_dev_results,bench_audit,xr_port_plan,xb_status,review_atlas_adv2,novelty_review_adv}.md`,
`docs/NOVELTY.md`, `reports/novelty_predictor.md`, and the sections of `reports/CoRL 2026 VLA literature review.md` on composition and benchmarks.
I re-fetched these on the web this session: MESA (arXiv HTML), Robust Skills/Brittle Grounding, ReGuide, Encoded-but-Not-in-Control, Spa-Bench,
FATE-VLA, VLA-Tug, Tri-Info, "Do VLAs Know They Will Fail?", "How VLAs Fail Differently", Unmasking the Illusion, and Wang et al. 2607.29687.
I also ran searches for FIPER, SAFE, FAIL-Detect, PEEK, w2VLA/AVP, Schmalz, LIBERO-CF/ICBench, CRAFT, ACT-VLA and AC-VLA.
The internal novelty notes are treated as claims to check. Section 6 marks every number I did not verify myself.
I did not open any `results/` file, and the XB rollouts are still running, so no XB outcome appears below.

The paper is at 40 pages in the 2026-11-24 build (`main.log`). The main body has to be checked against the 8-page limit.

---

## 1. What the paper claims today

The ICML draft, "Routed by Cues: A Failure Atlas of VLAs on New Pairings", claims three things. All of it is on LIBERO, in two scenes, with privileged perception and mostly one training seed.

1. **Atlas.** Five frozen VLAs (pi0.5, pi0, GR00T N1, X-VLA, SmolVLA) fail held-out object-target pairings in a few kinds of way. Each kind comes with three things:
   - an excess-over-known-partners measure E;
   - a same-state scripted planner that shows the input holds the needed information;
   - a causal cue edit.

   The kinds are:
   - F1: the place follows a cue;
   - F1m: the held outline starts the carry;
   - F2: the habitual object is grasped;
   - F6: a covered target is lost;
   - F7: relational language is ignored.

   There is also a pre-registered majority-of-three-cues law for scene 2 on pi0.5 (.912 of 445 placements).
2. **Repair matrix.** Every repair that "worked" (.80 on held-out pairings, with a CI that excludes zero) puts an explicit component outside the trained weights: an input edit, ReGuide, a resolver, a pose memory or a servo. No training-only repair reached that level under one recipe (frozen VLM, 6k-step action-expert fine-tune).
3. **"Read but not in control."** On pi0, the network reads a target token (share .542) yet fails more held-out pairings than its servo-kept twin (-.222/-.208/-.227 on three new sets). A servo-distilled head with a learned release point beats the in-network route by +.191 [+.107, +.267] over four seeds. On pi0.5 a newly added pathway stays unread unless the data force it, and the in-network gap is not significant.

The paper scopes necessity explicitly to its recipe. It notes that CRAFT, which updates both the VLM and the expert, lies outside that recipe.

`PLAN_GOAL3.md` adds a new direction that is not yet in the paper:
- (A) the same atlas on MESA, BiMESA, RoboCasa365 and RoboTwin 2.0, using released checkpoints evaluated frozen (XB, registered, running);
- (B) a rollout-free failure predictor (frozen v0/v1/v2), tested across benchmarks;
- (C) porting the where-module to MESA (XR, designed, nothing trained).

## 2. Contribution by contribution

| Contribution | Novelty | Closest prior / concurrent work | Strength of current evidence | What is missing |
|---|---|---|---|---|
| **Failure atlas on LIBERO, five VLAs** (F1, F1m, F2, F6, F7; E over known partners; reference-planner gate) | **Low-medium.** The behaviour is published. The new parts are the measurement protocol (E over partners, the same-state planner gate) and five-model coverage including X-VLA and SmolVLA. | CRAFT 2610.00524, Table A.4: pi0.5 completes a share-object trained task on 38.4% of held-out rollouts, which is F1 as an outcome class. ReGuide 2609.38616 ("global grounding fails, local skill intact"). Robust Skills/Brittle Grounding 2602.24143 (held-out object-location pairings, skill decoupled from grounding: F2 on SmolVLA). Schmalz & Gupta (NeurIPS 2026 workshop): SmolVLA's wrong destinations go to places the object was paired with before, which is F1 on SmolVLA with a null-controlled patching sweep. Encoded-but-Not-in-Control 2610.06235. LIBERO-CF 2602.17659, LIBERO-PRO 2510.03827, LIBERO-Plus 2510.13626 (language ignored; F7's negation half). MESA 2611.05567 (composite drop for four models, language-following 81.5% for pi0.5, explicitly no failure breakdown). | **Moderate within LIBERO.** Bootstrap CIs, five models, a planner gate. However:<br>- only F1 and F2 replicate on held-out states; the rest are development reads;<br>- scene 1 has 6 held-out pairings and scene 2 has 2;<br>- scene-2 F1 misses the planner gate;<br>- LIBERO itself is discounted by the shortcut audit 2606.04233, though the paper's paired statistics are a partial answer to that. | A second benchmark is the decisive gap, and XB targets it. Also missing: more pairings per scene, and held-out-state replication of F1m, F6 and F7. |
| **Cue tests and failure classes** (causal input edits; scene-2 majority cue law; F1m outline; F7 "relational = ambiguous choice" statistic) | **Medium.** This is the most distinctive part of the atlas. The pre-registered scene-2 cue law, a falsifiable rule for where the place goes when nearer, salient and trained cues disagree, has no prior statement that I found. | "Vision overrides language" (LIBERO-CF/CAG). Scene-cue routing and the null-controlled finding that it does not localise (Schmalz; Grant et al. 2603.19233; Wulff & Cangelosi 2610.10178). Visual-cue scrubbing (Gerigk 2610.10912) and deconfounding (CofactVLA 2608.04396). ICBench "linguistic blindness" 2603.06001. Shortcut taxonomies ("Unmasking the Illusion" 2604.18000: lexical-kinematic shortcuts, behavioural inertia; abstract only). | **Moderate, narrow.**<br>- The cue law covers pi0.5 only, in one LIBERO-10 scene with two plates.<br>- In the scene-2 dev fit, the cue-vote v0 is the better within-new-pairing predictor (LOSO .69).<br>- Class labels predicted by any model do not beat the novelty baseline (fp_dev).<br>- F7 is testable on two of five models only. | The cue law on more than one model and benchmark. XB's W class ("released on a non-instructed receptacle") plus reset-state geometry is exactly the data needed. Checking whether the W-class receptacle is the nearer one and/or the trained partner is a CPU-only analysis of the XB logs. |
| **"Every repair that worked is an explicit component outside the weights"**, plus the pi0 necessity evidence | **Low for the principle, medium for the controlled pi0 contrast.** Putting grounding outside the motor policy is the common 2026 move. The matched "same token, network vs separate owner" contrast on pi0, across four seeds and three fresh sets, is new as a controlled experiment. "Read but not in control" is a useful sharpening of Jiang et al.'s "encoded but not in control". | Outside-weights repairs: ReGuide (training-free, "Correcting WHERE, Preserving HOW"); Harness VLA 2607.08448; LiLo-VLA 2602.21531; PEEK 2509.18282 (VLM-drawn paths and masks for any RGB policy); w2VLA 2606.21496 (where-module before what-module, oracle localiser); AVP 2605.22183; the agent stacks (CaP-X, URAI).<br>In-network fixes that do work: CRAFT (pi0.5 8.4 to 84.2, pi0 2.8 to 64.3, VLM and expert both updated); ACT-VLA 2607.00351 (Goal-OOD 46.6 to 95.6, unverified secondary); AC-VLA 2607.15714 (+28 pts).<br>Shortcut theory: de Haan 2019 causal confusion; Wen 2020 copycat. | **Pi0 half solid in direction and size:**<br>- +.191 over four seeds, positive on every seed;<br>- the servo contrast replicates on sets 5, 6 and 7.<br>**The claim as a whole is weak:**<br>- (i) The recipe excludes the method known to work (CRAFT).<br>- (ii) The pi0 token overwrites trained state dims 0-3.<br>- (iii) H* is trained on the clipped servo law, so "separation vs form" is open, as the paper concedes.<br>- (iv) The pi0.5 half is null.<br>- (v) "Worked" counts input edits as explicit components, which makes the headline sentence close to definitional.<br>- (vi) Every repair uses privileged depth or masks. | A training-budget/capacity control on pi0 A0: 4x steps and/or LoRA on the VLM. A token alongside native state rather than overwriting it. A jointly trained structured branch or a learned-form head. Without at least the first, a reviewer reads the result as "an inductive prior helps at 6k steps". |
| **Failure predictor** (pre-rollout P(fail) and class from task spec plus training-demo index; v0 cue vote, v1 logistic, v2 + language probe) | **Medium as framing, low as a result so far.** Almost all VLA failure prediction is runtime and introspective: SAFE (NeurIPS 2025), FIPER (NeurIPS 2025), FAIL-Detect (RSS 2025), VLA-Tug 2611.08425 (predicts and classifies failure modes from latents), Tri-Info 2606.19998, P^2 2610.31613, "Predictable Before Action" (NeurIPS 2026), Yang & Mokalla (ICML 2026), Rogers et al. 2610.32208. Pre-deployment alternatives either need rollouts (world-model evaluators such as Veo 2512.10675, and FATE-VLA 2606.02307, whose surrogates are fit on executed tests) or are coverage diagnoses in small policies (Wang et al. 2607.29687; Qi et al. 2607.21582). I found no rollout-free, training-data-coverage predictor validated across VLAs and benchmarks, so the slot is open. | **Weak (LIBERO dev only):**<br>- v1 is the novelty indicator plus the model base rate: v1 minus (b1+b2) is +.005 under LOMO and -.016 under LOPO.<br>- Within new pairings, v1 does not beat the cue vote v0 under LOPO (.547 vs .627 pooled).<br>- v1 anti-predicts under LOSO (.263).<br>- v2's probe has no within-model signal (all per-model AUCs .5 or lower).<br>- Class prediction does not beat novelty.<br>- **The registered p1 compares v1 against b2, the base rate alone.** On held-out cells the novelty feature is constant and b2 is constant within each (model, benchmark), so p1 effectively asks whether partner counts plus geometry rank held-out cells better than a model-level constant. That is a low bar, and the authors gave it 30%. | A within-held-out-cell ranking result against partner-count-only and geometry-only baselines, reported as secondary. An honest negative if p1 fails. The VLM-prompt baseline b3 (cheap) was never run. Calibration and class accuracy on new benchmarks. |
| **Cross-benchmark extension (XB, running; XR repair not started)** | **Medium-high if it lands.** It would be the first frozen multi-benchmark, multi-checkpoint held-out-pairing audit in which held-out cells are defined from co-occurrence in the checkpoint's own released training data. The audit is a community-useful finding in its own right: for example, MESA's 806-task "aux" set contains 16 of 24 composite slots under other task variants. The registered RoboTwin equivalence prediction (x2) and the partner-count law (x5) make the shortcut theory falsifiable across benchmarks. | MESA itself: composite suite, four models, explicitly no failure taxonomy or coverage analysis (verified this session). RoboCasa365 composite-unseen. Spa-Bench 2610.12696 (real-robot withheld cells; it warns that a withheld cell does not mean its concept is absent from training). Wang et al. and Qi et al. on coverage. RoboCombine 2610.15425. | **None yet.** Authors' own priors: x1 55%, x2 45%, x3 35%, x5 50%, p1 30%. Design risks I see:<br>- (a) RoboCasa zero cells are often zeros because the object is ineligible for the family (the microwave family samples microwavable food only), so held-out cells are partly harder or atypical objects. Only 16 of 30 cells spawned.<br>- (b) RoboTwin instance-level zeros are chance zeros at about 0.2 demos per random pair, and category-level cells number 6, so x2 "equivalence" is close to expected by construction.<br>- (c) On MESA, 11 of 17 held-out tasks are multi-step (open/close). If partner tasks differ in structure, E confounds pairing novelty with horizon.<br>- (d) MESA's own Table 4: co-training on the aux data, which contains many composite slots, did not raise composite success (pi0 27.5 to 28.8; pi0.5 46.7 to 45.6). That is evidence against a simple pair-coverage account and must be addressed. | The results. A structure-matched E for MESA (partners matched on step count and phase). A per-phase failure split (the W class is the F1 signature). XR: about 120 GPU-h for one seed on two models, plus an unvalidated Jacobian servo in joint-space action, a token in untrained state dims, and a module that does not own the open/close phases of 11 of 17 cells. It is high risk for the time left. |

## 3. Overall value now

**ICML 2027 acceptance likelihood as the draft stands: about 10-20%.** This matches the two internal adversarial reads (3/10 and 4/10) and my own.

- **Strengths reviewers will credit:**
  - unusually careful pre-registration, honest reporting of failed predictions, and paired bootstrap statistics;
  - causal cue tests and the same-state planner gate;
  - the four-seed pi0 study.
- **Why it still falls short:**
  1. The diagnosis is already in print. It is ReGuide's title; CRAFT A.4 and Schmalz give the outcome classes; Jiang et al. give the mechanism.
  2. The thesis that does differ (necessity of an outside owner) is scoped to a recipe that excludes the in-network method known to reach 64-84%.
  3. The evidence is LIBERO-only, in two scenes, with privileged inputs.
  4. The text is dense internal shorthand. The abstract opens with "Under one recipe (frozen VLM, 6k-step...)" and needs a glossary to parse. The body likely exceeds 8 pages.

**With XB landing cleanly plus a reframe: about 25-35%.** "Lands cleanly" means x1 and x3 positive, x2 equivalent, x5 negative, and the W-class share showing cue routing on at least one non-LIBERO benchmark. The reframe makes the paper an evaluation/diagnosis paper across four benchmarks and about ten released checkpoints. The pi0 "read but not in control" study becomes one controlled section, and necessity is demoted. If XB comes back null or confounded, the paper stays around 15%. A cross-benchmark null on x1/x3 would actually undercut the atlas's generality claim.

**Strongest venue and framing given current evidence.**
- *Framing.* "Held-out pairings across benchmarks: a training-data-audited failure atlas, a cue law, and a controlled test of whether the action expert can own the target." That is an evaluation/science paper, not a methods paper.
- *Venues.* As a benchmark-and-diagnosis paper, it fits NeurIPS 2027 Datasets & Benchmarks or CoRL 2027 better than ICML main track. RSS 2027 is a plausible nearer alternative. I did not verify its deadline; it is usually late January to early February.
- *If ICML.* It needs the ML-general hook to be the lead: behaviour cloning does not build a function that the training tasks never demand (causal confusion at VLA scale), tested across benchmarks via the RoboTwin-vs-MESA coverage contrast (x2 vs x1) and the partner-count law (x5). That is what ICML reviewers will value, and only XB can supply it.

## 4. Biggest threats

**Biggest threat to novelty: the paper's two big ideas are already published.**
- The diagnosis ("skill intact, where-binding wrong") is ReGuide's title, CRAFT's Table A.4, Robust Skills/Brittle Grounding, and Schmalz's "partial composition" result.
- The remedy ("put the where outside the motor policy") is ReGuide, Harness VLA, PEEK, w2VLA and LiLo-VLA.
- What is left (E over partners, the planner gate, the cue law, "read but not in control") is protocol and a narrow controlled contrast. A reviewer can call that incremental.

The only way to lift novelty materially before January is the cross-benchmark, training-data-audited extension: nobody has published that, and MESA explicitly leaves the failure breakdown and coverage analysis open.

**Biggest threat to soundness: the pi0 necessity result cannot separate "a separate owner is needed" from "the in-network arm was under-trained or handicapped".**
- The recipe freezes the VLM and trains the expert for 6k steps at batch 32.
- The token overwrites trained end-effector state dims 0-3.
- The winning head H* is distilled from the servo's own clipped law.
- CRAFT shows that an unfrozen in-network recipe reaches 64% on pi0 and 84% on pi0.5 on comparable LIBERO-derived splits.

The abstract leads with this result, so a reviewer who doubts it will discount the whole paper.

The runner-up, which applies once XB is folded in: held-out cells defined by co-occurrence zeros are partly accidental or eligibility-driven (RoboCasa, RoboTwin), and on MESA they are partly multi-step. E can then measure object or task difficulty rather than pairing novelty. MESA's own co-training null (Table 4) is a direct challenge to the coverage story.

## 5. Top 5 actions before 22 Jan, ranked by value per GPU-day and writing-day

The budget assumes about 7.5 weeks.

1. **Reframe and cut. 0 GPU, about 4-5 writing days. Highest value per day.**
   - *Lead:* the atlas across benchmarks and the cue law. Write a readable abstract in plain words, rename arms descriptively (pi0-noServo, pi0-servo, pi0-servoHead), and add a state-set table.
   - *Demote:* necessity to one hedged section headed "read but not in control".
   - *Cut from the main text:*
     - the separable-decomposition removal test (the resolver's cross terms hold by construction; it verifies a system the authors built);
     - activation patching (Grant et al. and Wulff & Cangelosi own this);
     - the moved plate;
     - F6/pose memory (a crowded area, and on pi0.5 it is not a memory failure);
     - the W5 variant history;
     - the dose-by-servo grid detail;
     - the steerability predictor.
   - *Fix:* stale seed and set counts, the Holm families, and the matrix sign convention (per review_atlas_adv2). Make the body fit 8 pages.
2. **Finish XB and read it with two CPU-only additions. About 0 extra GPU, since the budget is already committed; 3-4 analysis and writing days.**
   - (a) Per benchmark, the share of failures in the W class (non-instructed receptacle), and whether that receptacle is the nearer one and/or the object's trained partner. This tests the cue law across models and benchmarks.
   - (b) A structure-matched E on MESA (partners matched on open/close phase count), plus a per-phase first-failure split.
   - Label both as exploratory deviations of the registration.
   - Address MESA's Table 4 co-training null explicitly in the text.
   - This is the step that turns "LIBERO-only" into the paper's main contribution.
3. **pi0 training-budget/capacity control. About 2-3 GPU-days (45-65 GPU-h), 1 writing day.**
   - A0 at 24k steps on 2 seeds, plus one seed with LoRA on the VLM, all on set 7, reusing the existing servo-kept and H* comparators. If budget remains, add A0 with the token appended alongside native state rather than overwriting dims 0-3 (about 18 GPU-h).
   - Either outcome is publishable. A persisting gap makes "read but not in control" robust. A closing gap is an honest sample-efficiency result that defuses the strongest objection.
   - This is the single best GPU spend for the existing claims.
4. **Re-scope the failure predictor. CPU only, about 2 writing days.**
   - Keep the registered p1 and p2 as they are.
   - Add, as clearly labelled secondary analyses, within-held-out-cell AUC against partner-count-only, geometry-only and b1+b2 baselines, and run the cheap VLM-prompt baseline b3.
   - If v1 shows no within-held-out skill, shrink the predictor to one paragraph: "novelty plus base rate is all you need; finer prediction failed", with the frozen hashes cited. Do not spend more GPU on the v2 language probe, whose dev fit showed no within-model signal.
   - An honest negative is fine; an oversold predictor will be caught.
5. **Decide on XR (the where-module port to MESA) by about 10 December, and probably cut it to a minimal form or drop it.**
   - Run the offline Jacobian variance-ratio gate first (CPU).
   - If it passes, run one model (pi0), one seed, three arms (A0, servo-kept, H*) on the 6 held-out MESA cells that are single-phase pick-place: about 40-50 GPU-h.
   - If it fails, drop "architectural repair across benchmarks" from the claims. Keep the LIBERO repair matrix as the repair evidence, with ReGuide parity reported as parity.
   - Cut entirely: the pi0.5 XR arms, J and the label-coverage replay of demos 40:100, unless the gate passes early.

**What to cut, in summary:**
- From the main text: the removal test, patching, moved plate, F6, W5 history, steerability predictor and v2 probe.
- From the plan: XR on pi0.5, full multi-seed XR, and any new LIBERO atlas rounds.
- From the claims: "necessity" in the abstract's first sentence, and "every repair that worked is outside the weights" as a headline, since it is near-definitional when input edits count.

## 6. Sources

"Verified this session" means I read the arXiv abstract or HTML page through a fetch tool. "Abstract only" means numbers beyond the abstract were not checked. "Internal" means the figure comes from the repo's earlier notes and I did not re-check it.

**Benchmarks and diagnosis of held-out pairings**
- MESA, Wilcox et al., arXiv 2611.05567. Verified this session from the HTML: composite numbers, the language-following table, the co-training null (Table 4) and the absence of a failure taxonomy. https://arxiv.org/abs/2611.05567 , https://arxiv.org/html/2611.05567
- Robust Skills, Brittle Grounding, Emukpere, Deffayet & Renders, 2602.24143. Verified, abstract only; the 44% vs 0% figure is internal. https://arxiv.org/abs/2602.24143
- CRAFT, "Same Scene, Different Task", 2610.00524. The numbers (8.4 to 84.2, 2.8 to 64.3, Table A.4 38.4%) are internal, from review_atlas_adv2, which reports verifying them. I saw appendix excerpts only. https://arxiv.org/abs/2610.00524
- ReGuide, "Correcting WHERE, Preserving HOW", 2609.38616. Verified, abstract only: +56.8 pts sim, +75.0 real; backbones not named in the abstract. https://arxiv.org/abs/2609.38616
- ACT-VLA, 2607.00351. Goal-OOD 95.6 is unverified (secondary summary). https://arxiv.org/abs/2607.00351
- AC-VLA, 2607.15714. About +28 pts from a search summary of the abstract. https://huggingface.co/papers/2607.15714
- Encoded but Not in Control, Jiang et al., 2610.06235. Verified, abstract only. https://arxiv.org/abs/2610.06235
- Partial Composition, Not Blind Substitution (Schmalz & Gupta), NeurIPS 2026 workshop listing. Abstract via search only. https://neurips.cc/virtual/2026/162908
- LIBERO-CF, 2602.17659. https://arxiv.org/abs/2602.17659 ; LIBERO-PRO, 2510.03827. https://arxiv.org/abs/2510.03827 ; LIBERO-Plus, 2510.13626. https://arxiv.org/abs/2510.13626 . These numbers are internal (lit review).
- LIBERO shortcut audit, "What Are We Actually Benchmarking in Robot Manipulation?", 2606.04233. Internal. https://arxiv.org/abs/2606.04233
- ICBench / linguistic blindness, 2603.06001. Search snippet only. https://arxiv.org/abs/2603.06001
- Spa-Bench, 2610.12696. Verified, abstract only. https://arxiv.org/abs/2610.12696
- Wang et al., Diagnosing Compositional Generalization in Sequential Robot Tasks, 2607.29687. Verified, abstract only; the abstract states no quantitative coverage law, and the B=4/8/16 numbers are internal. https://arxiv.org/abs/2607.29687
- Qi et al., Scale Up Strategically, 2607.21582. Internal. https://arxiv.org/abs/2607.21582
- RoboCombine, 2610.15425. Internal. https://arxiv.org/abs/2610.15425
- Unmasking the Illusion of Embodied Reasoning in VLAs (failure taxonomy), 2604.18000. Verified, abstract only. https://arxiv.org/abs/2604.18000

**Mechanism and shortcuts**
- Grant et al., 2603.19233. https://arxiv.org/abs/2603.19233 ; Wulff & Cangelosi, 2610.10178. https://arxiv.org/abs/2610.10178 . Both internal.
- Gerigk et al., visual-cue scrubbing, 2610.10912. https://arxiv.org/abs/2610.10912 ; CofactVLA, 2608.04396. https://arxiv.org/abs/2608.04396 . Both internal.
- de Haan et al., Causal Confusion in Imitation Learning, 1905.11979. https://arxiv.org/abs/1905.11979

**Explicit-where and object-centric repairs**
- w2VLA, 2606.21496 (where module with an oracle localiser). Search summary. https://arxiv.org/abs/2606.21496
- Action with Visual Primitives (AVP), 2605.22183. Search summary; date metadata inconsistent, check before citing. https://arxiv.org/abs/2605.22183
- PEEK, 2509.18282. Search summary. https://arxiv.org/abs/2509.18282
- Harness VLA, 2607.08448. https://arxiv.org/abs/2607.08448 ; LiLo-VLA, 2602.21531. https://arxiv.org/abs/2602.21531 ; VP-VLA, 2603.22003. https://arxiv.org/abs/2603.22003 . All internal.

**Failure prediction and runtime monitoring**
- SAFE, Gu et al., NeurIPS 2025, 2506.09937. Search summary. https://arxiv.org/abs/2506.09937
- FIPER, Römer et al., NeurIPS 2025, 2510.09459. Search summary; single-task policies only, VLAs left as future work. https://arxiv.org/abs/2510.09459
- FAIL-Detect, Xu et al., RSS 2025, 2503.08558. Search summary. https://arxiv.org/abs/2503.08558
- VLA-Tug, failure prediction and classification by latent probing, 2611.08425. Verified, abstract only. https://arxiv.org/abs/2611.08425
- Tri-Info, 2606.19998. Verified, abstract only. https://arxiv.org/abs/2606.19998
- FATE-VLA, 2606.02307 (surrogates fit on executed tests). Verified, abstract only. https://arxiv.org/abs/2606.02307
- Do VLAs Know They Will Fail?, 2610.32208 (OpenVLA SAE, runtime, CoRL 2026 workshop). Verified, abstract only. https://arxiv.org/abs/2610.32208
- How VLAs Fail Differently, 2605.28726 (ICRA 2026 workshop; VQ-BeT, Diffusion Policy and ACT, not VLAs proper). Verified, abstract only. https://arxiv.org/abs/2605.28726
- Predictable Before Action, Resistant to Correction (NeurIPS 2026). Search listing only. https://neurips.cc/virtual/2026/162894
- Yang & Mokalla, Interpretable Signals Reveal Failure-Relevant Representations (ICML 2026). Search listing only. https://icml.cc/virtual/2026/79411
- Progress Probes P^2, 2610.31613. Search listing only. https://arxiv.org/abs/2610.31613
- Veo world-simulator policy evaluation, 2512.10675. Internal (novelty_predictor.md). https://arxiv.org/abs/2512.10675

**Not verified at all.** Whether the CRAFT/ACT-VLA/AC-VLA splits match the paper's re-pairing lists. ReGuide's backbones and placement handling. The RSS 2027 and NeurIPS 2027 D&B deadlines. Whether any ICLR 2027 OpenReview submission overlaps, since OpenReview was not searched.
