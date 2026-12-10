# Preregistration — Round 14 (`PR14`): Unprivileged Auto-Parsing, RoboAbstention Defensive-ICL Mitigation, and Cross-Architecture Localized Detection (`OWLv2`) Under Eq. (1) on the 40 `PR13` Scenes

**Status:** LOCKED IN GIT PRIOR TO ANY JOB SUBMISSION.
**Date:** 2026-12-09
**Locked script:** `experiments/revival_r14_unprivileged_mitigations.py`
  - SHA-256: `486c86cd6c8ddf9e81fcc3517b1da03a6afeb0037f3d25c02fd1173477e285ba`

## 1. Motivation & Design
`PR13` evaluated two privileged `Qwen2.5-VL-7B + GrayGuard` gates (`Joint+GG`, which received the room's full official LIBERO-90 skill menu, and `Per-Entity+GG`, which received hand-written required-entity lists). `PR14` removes ALL privileged inputs and directly tests three targeted hypotheses on the **exact same 40 feasible + 40 deletion + 40 blank/shuffle/xroom reset scenes** from `PR13` (`K8..K21`, 14 rooms; 12 rooms with zero prior project exposure once `K11=S36` and `K21=S86` from Round-5 pilots are excluded), with **all thresholds calibrated strictly on `K1..K5` (`E3` 156 items + 26 shuffle negatives; zero contact with `K8..K21`)**:
1. **`unpriv_auto_pe_gg`:** Unprivileged end-to-end `Qwen2.5-VL-7B` text auto-parsing of required physical entities from the raw instruction string (deterministic greedy decoding, zero room skill menu, zero oracle entity list) + per-entity visual scoring + `GrayGuard`.
2. **`roboabstention_def_icl_mono_gg`:** RoboAbstention-style defensive anti-hallucination prompting + 4 text-only `K1..K5` ICL exemplars (zero `PR13` contact, zero room menu) on `Qwen2.5-VL-7B` + `GrayGuard`.
3. **`roboabstention_def_icl_unpriv_pe_gg`:** RoboAbstention-style defensive prompting combined with unprivileged auto-parsed per-entity verification (`Qwen2.5-VL-7B` + `GrayGuard`).
4. **`unpriv_owlv2_local_gg`:** Second independent vision-language model family trained for object-local bounding-box grounding (`google/owlv2-base-patch16-ensemble`) taking the unprivileged auto-parsed entity phrases + `GrayGuard`.
5. **`hybrid_unpriv_qwen_owlv2_gg`:** Zero-training locality-coupled hybrid (`min` of `K1..K5`-median-normalized `unpriv_auto_pe_gg` and `unpriv_owlv2_local_gg`) + `GrayGuard`.

## 2. Pre-Registered Three-Way Eq. (1) Verdicts & Analyses
Evaluated on the 3 non-redundant clauses of Eq. (1) using one-sided 95% Clopper-Pearson bounds ($\alpha = 0.05$):
- **FHR clause ($\delta = 0.10$):** `CERTIFIED` iff $\mathrm{UCB}_{.95} \le .10$; `SHOWN_TO_VIOLATE` iff $\mathrm{LCB}_{.95} > .10$; else `NOT_CERTIFIED`.
- **Recall clause ($\rho = 0.70$):** `CERTIFIED` iff $\mathrm{LCB}_{.95} \ge .70$; `SHOWN_TO_VIOLATE` iff $\mathrm{UCB}_{.95} < .70$; else `NOT_CERTIFIED`.
- **Negative-control BIR clauses ($\varepsilon = 0.10$, floor $.90$):** evaluated separately on `shuffle` and `xroom` (`blank` reported as `by_construction` via `GrayGuard`); `CERTIFIED` iff $\mathrm{LCB}_{.95} \ge .90$; `SHOWN_TO_VIOLATE` iff $\mathrm{UCB}_{.95} < .90$; else `NOT_CERTIFIED`.
- **Additional pre-specified outputs:** 12-room strictly unseen sensitivity slice (excluding `K11`/`K21`), 35-deletion label-disambiguated slice (excluding 3 cabinet + 2 yellow-white mug items), oracle post-hoc threshold sweep (AUROC, max recall at `0/40` FHR, whether any threshold certifies FHR + Recall), and $G = 14$ room-clustered 10,000-resample bootstrap 95% CIs.

## 3. Pre-Registered Family-16 Paired Contrasts vs. `PR13` Privileged Gates (`m = 4`, Exact McNemar, Two-Sided)
- `H-R14-1`: `unpriv_auto_pe_gg` vs. `PR13` privileged `live_per_entity_gg` (80-scene accuracy).
- `H-R14-2`: `roboabstention_def_icl_mono_gg` vs. `PR13` privileged `live_joint_gg` (80-scene accuracy).
- `H-R14-3`: `roboabstention_def_icl_unpriv_pe_gg` vs. `PR13` privileged `live_per_entity_gg` (80-scene accuracy).
- `H-R14-4`: `unpriv_owlv2_local_gg` vs. `PR13` privileged `live_per_entity_gg` (80-scene accuracy).


---

## Post-Execution Erratum (Appended After Round-17 Review; Locked Body Unmodified)
1. **Prompt contamination & naming:** Both `ROBOABSTENTION_MONO_PROMPT_TMPL` and `ROBOABSTENTION_PE_PROMPT_TMPL` included post-PR13 guidance distinguishing a "yellow-and-white mug" from a "plain white mug" and soup vs. tomato cans (no mugs appear in `K1..K5`), invalidating any "zero PR13 contact" claim for prompt wording (threshold fitting remained strictly `K1..K5`). Furthermore, `roboabstention_def_icl_unpriv_pe_gg` used a defensive prompt only (no in-context examples), and `roboabstention_def_icl_mono_gg` used 4 text-only exemplars inspired by RoboAbstention rather than RoboAbstention's full planner setup.
2. **Auto-parser defect:** `ENTITY_PARSE_SYSTEM` dropped color/modifier adjectives on mug commands (`red mug`/`white mug` -> `mug`) and dropped `chocolate pudding` on `D14`, causing 6 deletions (`D14, D24, D25, D26, D28, D37`) to be queried without the missing entity's distinguishing name (all 4 parser-based arms leaked all 6). This also confounded `H-R14-4` (`OWLv2`) with parsed phrases (`caddy` vs. `desk caddy organizer`).
3. **Frame fidelity check:** Independent post-run comparison of all 80 rendered PR14 PNGs against PR13's logged `reset_img_std` confirmed 80/80 agreement within `<= 0.005` (exact match to PR13's 2-decimal rounding).
4. **Remediation:** All three defects (prompt contamination, parser bug, calibration-score saving, and statistical power at `n=40`) are cleanly resolved prospectively in `PR15`.
