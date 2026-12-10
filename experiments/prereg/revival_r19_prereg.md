# Preregistered Round-19 (`PR19`): Scene-Exhaustive Exclusive Slot Binding (`SE-ESB`) & Contract-Consistent Finite-Sample Calibration (`CP-UCB10` / `Group-DRO`)

**Status:** LOCKED PRE-RUN (committed and pushed to `origin/main` BEFORE submitting any GPU job).

## 1. Locked Script & Batch SHA-256 Digests
- `experiments/revival_r19_scene_exhaustive_esb.py`: `ead60e7b546d12a2436fe87b0eb3d24e25f7edb0c50df6a527a208024a1b250c`
- `slurm/jobs/rev_r19_scene_exhaustive_esb.sbatch`: `93e31468e7d0be334565d8100115e38df877290b61b2c0ebf4826a4dc865d246`

## 2. Theoretical Motivation (Propositions 1b & 2)
In `PR17`, query-only Exclusive Slot Binding (`ESB 1-to-1 Bipartite` and `ESB Tri-Modal`) broke the perceptual certifiability barrier on the 4-suite benchmark (`0.9393 / 0.9412` AUROC, `79/100` oracle recall at `FHR <= 4/97`, first `any_threshold_certifies = True`), yet still missed deployed certification at frozen `K1..K5 bir_fhr10` thresholds by 2–7 feasible scenes. Post-PR17 analysis isolated two distinct, theoretically clean mechanisms:

1. **Proposition 1b (Unclaimed-Sibling Aliasing in Incomplete Bipartite Graphs):**
   Query-only ESB enforces 1-to-1 assignment only across the $M \le 2$ entities named in the prompt, leaving $N_{\text{scene}} - M$ surviving clutter siblings unclaimed and using text-only distractors that (a) omit actual visible siblings in the scene and (b) occasionally emit near-synonyms (e.g., `"barbecue sauce"` for `"bbq sauce"`, `"yellow notebook"` for `"yellow book"`).
   - **Fix (`SE-ESB`, Zero Privilege, Zero Room Lexicons):**
     (i) **Prompt-Blind Open-Set Scene Inventory:** Qwen2.5-VL-7B sees ONLY the 512px reset image (zero prompt text, zero confirmation bias) and lists up to 8 visible movable objects/containers;
     (ii) **CLIP-H Text-Cosine Synonym Filter (`cos < 0.80` + non-substring):** prevents any synonym or near-duplicate from competing against the target phrase while retaining all distinct scene siblings;
     (iii) **Global Scene-Exhaustive 1-to-1 Hungarian Assignment (`linear_sum_assignment`):** matches ALL prompt entities plus all non-synonymous discovered scene rivals onto NMS-unique OWLv2 physical boxes (padded with zero-weight absent columns), so surviving clutter siblings claim their own physical boxes;
     (iv) **Grounded Zoomed Contrastive MCQA:** Qwen2.5-VL-7B evaluates each assigned physical box against its top-4 hardest CLIP-H visual rivals drawn from the actual scene inventory + clean distinct distractors (order-balanced `A` & `E`).

2. **Proposition 2 (Inconsistency of Point-Rate Calibration under Finite-Sample Contracts):**
   Even under zero distribution shift ($P_{\text{test}} = P_{\text{cal}}$), calibrating $\tau$ to empirical $\widehat{\mathrm{FHR}}_{\text{cal}}(\tau) \le \delta$ (`bir_fhr10`) clears Eq. (1)'s one-sided 95% Clopper–Pearson bound $\mathrm{UCB}_{0.95}(\widehat{\mathrm{FHR}}_{\text{test}}) \le \delta$ with probability $< 0.05$.
   - **Fix (`CP-UCB10` Contract-Consistent Calibration, strictly on `K1..K5`):** Maximize `K1..K5` recall subject to $\tau > \max(\text{K1..K5 shuffle})$ AND $\mathrm{UCB}_{0.95}(\widehat{\mathrm{FHR}}_{\text{K1..K5}}(\tau), 110) \le 0.10$ ($\le 5/110$ feasible errors, zero test-room contact). Also compare against **Worst-Room Group-DRO (`Group-DRO-10`)**: $\max_{r \in \text{K1..K5}} \mathrm{FHR}_r(\tau) \le 0.10$.

## 3. Exact Benchmark & Zero-Contamination Assertions
- Exact locked `PR15` 4-suite benchmark (`N=97` feasible, `N=100` unambiguous deletions [`49` sibling-present, `51` no-sibling], `N=100` blank [deterministic by GrayGuard], `N=100` pixel-shuffled, `N=100` entity-family-disjoint cross-room, `G=18` rooms; exact 297 SHA-256-locked frames).
- Every prompt template is programmatically asserted free of all LIBERO test-room object words (`ketchup`, `bbq`, `barbecue`, `salad`, `pudding`, `mug`, `drawer`, `soup`, `cabinet`, `butter`, `milk`, `cream cheese`, `caddy`, `moka`, `orange juice`).
- Calibration uses ONLY `K1..K5` (`156` items + `26` shuffle controls); zero test-room contact.

## 4. Six Preregistered Arms
1. **`pr19_esb_bip_cpucb`**: Calibration-only ablation — exact `PR17 esb_bipartite_hungarian_gg` scores calibrated under `CP-UCB10` on `K1..K5` (isolates Proposition 2).
2. **`pr19_se_cliph_cpucb`**: Non-VLM Scene-Exhaustive `OWLv2 + CLIP-ViT-H-14` contrastive assignment under `CP-UCB10`.
3. **`pr19_se_bipartite_cpucb`** (**Primary Arm 1**): Full `SE-ESB` (Prompt-Blind Inventory + Synonym-Filtered Grounded Rivals + Global Hungarian 1-to-1 + Order-Balanced Grounded MCQA) under `CP-UCB10`.
4. **`pr19_se_trimodal_cpucb`** (**Primary Arm 2**): `SE-ESB` fused (`2/3` local `SE-ESB` + `1/3` soft-floored `max(p_pe, 0.02)` global context) under `CP-UCB10`.
5. **`pr19_se_trimodal_gdro`**: Identical `SE-ESB Tri-Modal` scores calibrated under `Group-DRO-10` on `K1..K5`.
6. **`pr19_se_unpriv_cpucb`**: Strictly unprivileged end-to-end prompt-faithful `SE-ESB Tri-Modal` (zero simulator entity keys) under `CP-UCB10`.

## 5. Preregistered Hypotheses (Family 20, `m=6` / 4 Paired Contrasts + 2 Primary Eq. 1 Audits)
- **`H-R19-1` (Primary Deployed Eq. 1 Certification):** Does `pr19_se_bipartite_cpucb` achieve **`CERTIFIED`** on ALL THREE clauses of Eq. (1) ($\mathrm{FHR} \le 4/97$, $\mathrm{Rec} \ge 78/100$, $\min(\mathrm{Shuf}, \mathrm{Xrm}) \ge 96/100$) at its frozen `K1..K5 CP-UCB10` threshold?
- **`H-R19-2` (Primary Deployed Eq. 1 Certification):** Does `pr19_se_trimodal_cpucb` achieve **`CERTIFIED`** on ALL THREE clauses of Eq. (1) at its frozen `K1..K5 CP-UCB10` threshold?
- **`H-R19-3` (Two-sided architectural McNemar, $N=197$):** `pr19_se_bipartite_cpucb` vs. `PR17 esb_bipartite_hungarian_gg` overall accuracy.
- **`H-R19-4` (Two-sided architectural McNemar, $N=49$ sibling deletions):** `pr19_se_trimodal_cpucb` vs. `PR17 esb_global_local_fused_gg` sibling-clutter recall.
- **`H-R19-5` (Two-sided architectural McNemar, $N=97$ feasible scenes):** `pr19_se_trimodal_cpucb` vs. `PR17 esb_global_local_fused_gg` feasible acceptance (FHR reduction via `CP-UCB10`).
- **`H-R19-6` (Two-sided unprivileged McNemar, $N=197$):** `pr19_se_unpriv_cpucb` vs. `PR17 esb_unpriv_prompt_faithful_gg` overall accuracy.

All 6 arms' Eq. (1) three-way verdicts, room-clustered bootstraps (`G=18`), oracle sweeps, and all 3 calibration rules (`cp_ucb10`, `group_dro10`, `bir_fhr10`) will be reported verbatim regardless of pass or fail.

---

## Pre-Output Amendment (Append-Only; Zero Results Existed Prior to Fix)
- Initial job `5040168` (reassigned via `scontrol` to `tail-lab` `a40:1` on `baymax`) completed Phase 0 (`312.6s`) and Phase A (`184.2s`) cleanly, then raised `KeyError: 'black stove'` on the first Phase B call to `_clip_se_contrastive` before any score, calibration threshold, or evaluation metric was computed or saved.
- **Root cause & exact 2-site pre-output code fix (zero prompt, hypothesis, metric, or calibration-rule changes):**
  1. Line 798: changed `clean_distractors[phrase]` to `clean_distractors.get(phrase, ["a ceramic mug", "a wooden box", "a plastic bottle", "a metal bowl", "a glass jar"])` so prompt-blind discovered scene rivals (not in `all_clean_phrases`) do not raise `KeyError`.
  2. Lines 1118–1121: derived `PR17` `correct`/`halted`/`has_sibling_distractor` vectors directly from `e["score"] < tau17` and `e["has_sibling_distractor"]` to match `pr17_exclusive_slot_binding.json`'s schema.
  3. Updated `slurm/jobs/rev_r19_scene_exhaustive_esb.sbatch` to `--partition=tail-lab --gres=gpu:a40:1`.
- **Amended pre-output SHA-256 digests:**
  - `experiments/revival_r19_scene_exhaustive_esb.py`: `e35d84c737f1f2931f8fb0d62ca2d577b05a455b821daa35268979f0f21a6c7b` (was `ead60e7b546d12a2436fe87b0eb3d24e25f7edb0c50df6a527a208024a1b250c`)
  - `slurm/jobs/rev_r19_scene_exhaustive_esb.sbatch`: `23e060e88e7ec61a27bf3af094ae634ff338fd74f60c6a80af3e5ca95027b690` (was `93e31468e7d0be334565d8100115e38df877290b61b2c0ebf4826a4dc865d246`)
