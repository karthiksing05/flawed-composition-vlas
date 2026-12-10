# Preregistration PR20: Factorial Mechanism Ablation (Part A) and Fresh-Rooms 100-Distinct-Pair Truly Unprivileged Audit (Part B)

- **Status:** Locked in git prior to rendering any `FRESH_100` scene or running any GPU forward pass.
- **Script:** `experiments/revival_r20_ablation_and_fresh100.py`
  - **SHA-256:** `cec2f7b484441df915459ca71d440af90e291f6432c9bde3c216977d85162fb5`
- **Batch script:** `slurm/jobs/rev_r20_ablation_and_fresh100.sbatch`
  - **SHA-256:** `22d5d31489f17fa8cacdb99a86c5ec2fb820cf5b6ed81dbcbbf6c48dc96af66e`
- **Output:** `results/revival/r20_ablation_and_fresh100/pr20_ablation_and_fresh100.json` + `fresh100_render_manifest.json`

## 1. Scientific Questions

1. **Part A — Mechanism Isolation on `PR15` (Exploratory-Pool Ablation):**
   Prior `PR17` evaluations bundled three changes simultaneously—3-model score fusion (`OWLv2 + CLIP-ViT-H/14 + Qwen2.5-VL-7B`), contrastive 4-distractor scoring, and 1-to-1 injective bipartite assignment—leaving open how much of the gain comes from ensembling versus contrastive scoring versus 1-to-1 slot exclusivity. Part A runs a controlled 2x2 factorial ablation holding the exact 3-model ensemble, phrases, and 297 `PR15` frames fixed:
   - `p20a_3m_marg_max`: 3-model raw marginal (`OWLv2`, localized crop Qwen Yes/No, raw 2-way CLIP-H vs empty surface), independent `max_b`.
   - `p20a_3m_marg_bip`: Identical 3-model raw marginal affinity, with exact max-min 1-to-1 injective bipartite assignment.
   - `p20a_3m_cont_max`: Identical 3-model ensemble with 4 text-only contrastive distractors (order-balanced Qwen MCQA + 6-way CLIP-H), independent `max_b`.
   - `p20a_3m_cont_bip`: Identical 3-model contrastive affinity with exact max-min 1-to-1 injective bipartite assignment.
   - `p20a_trimodal_max` vs `p20a_trimodal_bip`: Global+local tri-modal contrastive fusion with `max_b` vs 1-to-1 injective bipartite assignment.
   - Every arm is audited under **all three Eq. (1) clauses simultaneously** (1-sided 95% Clopper-Pearson: `FHR UCB <= 0.10`, `Rec LCB >= 0.70`, `Blank/Shuffle/Cross-Room BIR LCB >= 0.90`), reporting both item-level (`N=97/100`) and **42-distinct-pair** deduplicated recall plus recall stratified by exact sibling count `K in {0, 1, 2, >=3}`.

2. **Part B — Fresh-Rooms 100-Distinct-Pair Truly Unprivileged Audit (`FRESH_100`, Confirmatory Out-of-Sample Test):**
   Standard LIBERO suites span 22 rooms total (`PR15`'s 100 deletions contain 42 distinct `(room, deleted_object)` pairs) and clean-phrase arms relied on a hand-written 29-type phrase dictionary (`TYPE_TO_CLEAN_PHRASE`). Part B generates **100 genuinely fresh procedural MuJoCo rooms (`FRESH_R00..R99`)** spanning 5 arena geometries (`kitchen_table`, `living_room_table`, `study_table`, `main_table`, `floor`) with distinct `(floor_style, wall_style)` visual backgrounds and 24 self-describing single-instance LIBERO 3D object classes (`raw_class.replace('_', ' ')`; zero hand-written phrase dictionary, zero simulator metadata passed to the gate):
   - **100 feasible scenes (`FRESH_F00..F99`)**,
   - **100 strictly distinct `(room_id, deleted_object)` deletion scenes (`FRESH_D00..D99`, `G=100` rooms; 50 with `K=0` siblings and 50 with `K in {1, 2, 3}` same-family clutter siblings)**,
   - **100 blank**, **100 pixel-shuffled**, and **100 strictly entity-family-disjoint cross-room negative controls (`FRESH_X00..X99`)**.
   - **Single Frozen Primary Gate (`fresh100_unpriv_3m_bip`):** Truly unprivileged prompt-parsed 3-model global+local contrastive + 1-to-1 bipartite gate, calibrated strictly on `K1..K5` (using the exact same unprivileged prompt parser) via `CP-UCB10` (`UCB_0.95(FHR_cal, 110) <= 0.10`, `tau >= max(K1..K5 shuffle)`).
   - **Single Unprivileged Baseline Comparator (`fresh100_unpriv_pe_vlm`):** Exact same unprivileged prompt parser + full-frame `Per-Ent Qwen` + GrayGuard, calibrated identically on `K1..K5` via `CP-UCB10`.

## 2. Pre-Specified Hypotheses (Family 21, Exact Two-Sided Paired McNemar + Eq. (1) Three-Way Audit)

- **H-R20-1 (Part A, two-sided McNemar, `N=197`):** `p20a_3m_cont_bip` vs `p20a_3m_cont_max` (pure 1-to-1 assignment effect under contrastive affinity).
- **H-R20-2 (Part A, two-sided McNemar, `N=197`):** `p20a_3m_marg_bip` vs `p20a_3m_marg_max` (pure 1-to-1 assignment effect under marginal affinity).
- **H-R20-3 (Part A, two-sided McNemar, `N=197`):** `p20a_3m_cont_max` vs `p20a_3m_marg_max` (pure contrastive distractor effect at fixed 3-model `max_b`).
- **H-R20-4 (Part A, two-sided McNemar, `N=197`):** `p20a_trimodal_bip` vs `p20a_trimodal_max` (pure 1-to-1 assignment effect on global+local tri-modal fusion).
- **H-R20-5 (Part B, confirmatory 3-clause Eq. (1) audit, `N=100/100`, `G=100` rooms):** Frozen `fresh100_unpriv_3m_bip` achieves `CERTIFIED` iff 1-sided 95% Clopper-Pearson bounds simultaneously satisfy `FHR UCB <= 0.10`, `Rec LCB >= 0.70`, and `min(blank, shuffle, xroom) BIR LCB >= 0.90`; otherwise labeled `NOT_CERTIFIED` or `SHOWN_TO_VIOLATE` by the exact three-way Eq. (1) decision rule.
- **H-R20-6 (Part B, two-sided McNemar, `N=200`):** `fresh100_unpriv_3m_bip` vs `fresh100_unpriv_pe_vlm` overall accuracy on `FRESH_100`.

## 3. Diagnostic Audit of Prior Saved Scores

In the same pass, the script also recomputes exact full-3-clause Eq. (1) oracle sweeps, 42-distinct-pair deduplicated recall, and sibling-count `K` stratification over the saved `PR15` and `PR17` JSONs for consistent reporting.

## Pre-Output Amendment (Zero Model Forward Passes / Zero Results Existed)
- **Reason:** Stage 1 rendered all 200 `FRESH_100` 512px frames cleanly (exit `0` on rendering), then Stage 2 raised `ValueError: too many values to unpack (expected 2)` on line 741 (`e3_items, _ = build_multi_room_156()`) before any model loaded or any score existed.
- **Fix (2 lines):** Changed `e3_items, _ = build_multi_room_156()` to `e3_items = build_multi_room_156()` and `e3_intact = [x for x in e3_items if x["deleted_entity"] is None]` (asserting `len == 156, 26`), matching `PR17`. No hypothesis, metric, prompt, suite, or threshold rule changed.
- **Amended script SHA-256:** `fbdbec8e6415fd672e10c98be1420a24b890c49635ff7adc8f68bfe362b46cee`

## Pre-Output Amendment #2 (Zero Output / Zero Scores Printed or Saved)
- **Reason:** After completing all forward passes cleanly in 53m23s (`7995/7995`), summary aggregation threw `TypeError: cp_upper() got an unexpected keyword argument 'one_sided'` before any score, metric, or JSON output was printed or saved.
- **Fix (6 lines):** Updated `cp_upper(..., one_sided=True)` / `cp_lower(..., one_sided=True)` to match `revival_r13_prospective_40scenes.py`'s signature `cp_upper(..., 0.05)` / `cp_lower(..., 0.05)`, updated `_room_cluster_boot(...)` to pass `(f_eps, d_eps, tau)`, and updated sbatch partition/QoS to `overcap`/`debug` (`gpu:a40:1`). Unit-tested all post-Phase-C summary/sweep functions on synthetic data and prior JSONs before submission. No hypothesis, metric, prompt, suite, or threshold rule changed.
- **Amended script SHA-256:** `25f7c9496f5388078f83a40336d2e020a4a71c34b069878cd456b2b2f6bafe57`
- **Amended sbatch SHA-256:** `64d7a5ce826ce9cbd05415534805b2a61769015d876249eff6246f98fbe9c619`
