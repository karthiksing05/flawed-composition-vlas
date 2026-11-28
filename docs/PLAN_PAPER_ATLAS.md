# Paper rewrite plan: the atlas and the why (2026-11-28)

User direction (2026-11-28): "focus on writing a good paper: a set of well-anthologized failures
and the why behind those failures (which hopefully points at flaws of distributed architectures)."
Repairs and the predictor are no longer headline contributions; repairs survive as evidence for
the why. Title stays "Routed by Cues: A Failure Atlas of Vision-Language-Action Models on New
Pairings" (user-directed). ICML 2027 format, body <= 8 pages, anonymous.

## Thesis, in one paragraph
A VLA carries every function a manipulation task needs (which object, where it goes, when to
let go, which of two look-alike entities a phrase means, where a hidden target is) in one shared
set of weights from the VLM prefix to the action expert. Training on pairs gives the network no
reason to separate these functions: on every trained pairing some cue (the held object, the
nearer or more salient receptacle, the object's trained partner, the ambiguous referent)
already fixes the answer, so the policy learns the cue (the causal-confusion pattern of de Haan
et al.). On a new pairing the cue and the instruction disagree and the cue wins. The failures
are therefore a property of distributed, unseparated function under behaviour cloning, and they
appear across five VLAs that differ in backbone, action head and training data.

## Evidence chain (all numbers already in main.tex / parts/appendix.tex; no new numbers)
1. **The failures are distinct and recurrent** (atlas): F1 place follows a cue; F1m held outline
   starts the carry; F2 habitual object grasped; F6 covered target lost; F7 relational language
   ignored. Each: models affected, excess failure E with CI, the cue.
2. **A cue routes each failure** (causal cue tests): changing only the cue flips the outcome.
3. **The input holds the answer** (same-state reference planner succeeds; the target is linearly
   decodable, cite jiang2610 + our probe): the failure is in use, not in information.
4. **The network reads the target and still does not use it** (pi0 "read but not in control":
   the target token is read, .542, yet the servo-free policy fails more held-out pairings,
   -.256 dev and -.222/-.208/-.227 on three new sets).
5. **The effect is distributed** (activation patching: no single write or band carries it;
   largest .189; a read cliff at expert layer 14).
6. **Training alone does not separate the function under our recipe** (matched-data ladder;
   dose-by-servo grid: a new target pathway stays unread unless the data force it; pi0 four
   seeds: a separate head beats the in-network route +.191 [+.107, +.267]). Scope honestly once:
   CRAFT, which updates the VLM too, reaches the pairings in-network, so the claim is that a
   distributed policy separates the function only when its training demands it.
7. **Separating the function restores composition, and removing it returns the failure**
   (where-module removal ladder r1 +.678, r3 -.503; resolver and memory removal each restore
   only their own failure).
8. **The cue that wins is predictable** (scene-2 registered majority rule over nearer / salient
   / trained; partner counts as post-hoc pattern, E0's in-scene refutation reported).
9. **Across benchmarks** (XB, running; slot only until results land): MESA, BiMESA,
   RoboCasa365, RoboTwin 2.0, held-out cells audited against released training data.

## Section plan (pages)
1. Introduction (1.25): open with the household example; known diagnosis in two sentences
   (ReGuide, jiang2610); our question = how many distinct failures, what routes each, and why a
   distributed policy produces them; the thesis paragraph; Figure 1 teaser; Contributions as a
   paragraph (atlas; causal cues + reference planner; the why: read-not-in-control, distributed
   effect, training does not separate, separation + removal; cue law).
2. Related work (0.5): VLA generalization benchmarks (LIBERO-PRO/Plus/CF, MESA, Robust Skills
   Brittle Grounding); diagnoses (ReGuide, jiang2610, Schmalz & Gupta, shortcut audit);
   in-network and modular fixes (CRAFT, ACT-VLA, AC-VLA, Harness VLA, PEEK, w2VLA, LiLo-VLA);
   causal confusion and shortcut learning. No closing gap paragraph.
3. Setting and protocol (0.75): models, scenes, held-out pairings, E, cue test, reference
   planner, statistics and pre-registration in plain words.
4. The atlas (2.5): one short subsection per failure, claim-style titles; atlas table (failure,
   models with E, cue, cue-test result, planner); failure gallery figure (fig_gallery/fig_atlas).
5. Why the failures happen (2.25): subsections for evidence 3-8 in that order, each one
   paragraph + its figure (fig_probe, fig_arms, fig_removal2, fig_arch); compact evidence table
   replacing the repair matrix in the body (repair matrix moves to the appendix).
6. Across benchmarks (0.5): protocol + "results pending" slot, marked with \pending{} so the
   build can flag it.
7. Limitations (0.25) and Conclusion (one paragraph).
Cut from the body (keep in appendix): steerability predictor, moved plate (R2 retrain), W5 history,
RAA naming, dose-grid arm alphabet, removal-test design details, glossary-dependent shorthand.

## Writing rules (from the user's standing rules)
- Read /coc/flash10/ksingara3/diffusion-composition-how/docs/PAPER_STYLE.md and follow it.
- Active voice; "because" not causal "since"; no "X rather than Y", "X, not Y", "X but not Y";
  no clefts; no "what"-clauses as nouns; no hedging chains (limits stated once, in Limitations);
  one idea per paragraph; mean sentence length ~21-22 words, nothing over ~40; no summary closers,
  no self-answered questions; occasional emphasis words are fine.
- Sections open with "In this section, we ..."; claim-style subsection titles of 3-6 words.
- Descriptive arm names in the body (e.g. "servo-kept policy", "separate where-head",
  "in-network route"), no RAA-sL / A0 / H* alphabet; define each once.
- Every caption self-contained.
- Numbers only from the current paper/appendix or committed result notes; keep CIs.
