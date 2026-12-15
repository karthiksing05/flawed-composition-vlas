# Preregistered Study PR37: Three-Seed Validated Causal Coupling-vs-Objective + Real Knowledge Insulation Factorial (`PR37-A`) and Moderate-Regularization O-LoRA + `t55` Sanity Control (`PR37-C`)

**Status:** Locked in git prior to any GPU execution.
**Statistical Family:** Family 37 (`prereg_r37_real_causal_coupling_and_mod_olora`, $m = 12$ confirmatory hypotheses `H-R37-1..12`).

---

## 1. Scientific Motivation & Experimental Design

### Part A (`PR37-A`): 3-Seed Same-Base `Qwen3.5-4B` Causal Dissection with Hard Visuomotor Fit Gate & Real Knowledge Insulation
To separate motor-gradient coupling from training objective, VQA co-training, head parameterization, and single-seed variance on one fixed base VLM (`Qwen/Qwen3.5-4B`), we train **five arms across 3 independent random seeds (`11, 22, 33`; 15 trained models)** on a strictly disjoint 10-task LIBERO-Goal demonstration pack (`demo_0..39` train = `10,000` frames [25 evenly spaced frames/demo]; `demo_40..49` strictly held-out validation = `2,500` frames; evaluated on 300 stratified validation frames, 30/task):

1. **Hard Visuomotor Fit Gate (beats constant, per-task, and frame-aware baselines):**
   Every motor arm receives `(agentview_rgb [224px], physical_proprio [ee_pos, ee_ori, gripper_states], canonical_instruction)` (zero time-index shortcut in text) and predicts normalized 7D actions `[-1, 1]` from the VLM's final hidden state (`1,000` AdamW steps, batch size `8`, cosine LR `3e-4 -> 3e-5`, rank-16 LoRA `alpha=32` on all LM linears). We pre-compute and log three held-out validation L1 baselines (`pr37_a_baselines.json`): (i) global training median, (ii) per-task training median, and (iii) frame-position-aware per-task median. Every motor arm is audited against all three baselines and must strictly beat all three to qualify as a learned motor policy.

2. **Five Matched Causal Arms ($\times 3$ seeds = 15 independent runs):**
   - **`l1_cont_0vqa`**: Coupled continuous 2-layer MLP action head (`h_last -> 7D`), `0%` VQA (`∇_BC` flows into VLM LoRA).
   - **`l1_acttok_0vqa`**: Coupled discrete 256-bin action-token CE (`act_tok_offset = vocab_size - 2048`), `0%` VQA (`∇_BC` flows into VLM LoRA + LM head).
   - **`l1_cont_50vqa`**: Coupled continuous action head + **50% real image-dependent VQA** (4 per-frame visual-state binary questions derived from ground-truth `ee_pos` & `gripper_states`, thresholded at each task's training median so text-only accuracy is strictly 50% chance). Both `0.5 * L_motor` and `0.5 * L_vqa` flow into VLM LoRA.
   - **`l2_ki_real` (True Driess et al., 2025 Knowledge Insulation)**: **Identical in every detail to `l1_cont_50vqa` except a single `.detach()` stopping action-head gradients from entering the VLM.** VLM LoRA actively trains on the exact same image-dependent VQA loss (`||Δθ_LoRA||_2 > 0` verified explicitly), while the action head trains on `h_last.detach()`.
   - **`l4_tool_grounded` (Detached Image-Dependent Grounded Tool SFT, `0%` VQA, no motor head)**: Receives **RGB image + instruction only** (zero proprioception in prompt) and trains rank-16 VLM LoRA to output a non-trivial image-dependent JSON tool call `{"tool": slug, "grip": open|closed, "quad": FL|FR|BL|BR, "height": high|low, "stage": early|mid|late}` derived from each frame's ground-truth state, audited on held-out `demo_40..49` (`||Δθ_LoRA||_2 > 0` verified explicitly).

3. **Non-Tautological `REL_680` Controls:**
   - **Blank-image LM control (`control_blank_lm.json`):** Evaluates `base_qwen35_4b`, `stage0_prismatic`, `stage2_openvla_oft_bidir`, and `fast_rua_4b` on `REL_680` with a gray-128 blank image (nested 5F-CV, zero-shot strict, log-odds AUROC, per-axis).
   - **Per-axis raw-pixel probe control (`control_per_axis_pixel.json`):** Fits the exact 5-fold room-grouped $L_2$-logistic probe on raw pixels separately for each of the 4 axes (`rel_swap_lr`, `rel_swap_depth`, `presence_and`, `negated_missing`).

4. **Multi-Seed Evaluation on `REL_680`:**
   Every trained seed-arm is evaluated on `REL_680` ($N=680$, 85 unseen rooms, matched `mean(all_tokens)` readout, strictly nested 5-fold room-grouped CV, Hewitt & Liang selectivity, zero-shot strict accuracy, and log-odds AUROC). We report both **seed-level statistics (`mean ± SD` across 3 seeds, paired seed-level diffs)** and **pooled / per-seed room-clustered & McNemar contrasts**, plus formal $\pm 5$-pt TOST equivalence tests.

### Part C (`PR37-C`): Moderate-Regularization `scale=1.0` `O-LoRA` + Valid `t55` Sanity Check
To verify whether `PR36-C`'s `lambda_orth = 1.0` (`orth/flow = 7.1–7.5`) over-regularized `O-LoRA` relative to `EWC` (`ewc/flow = 0.39–0.48`), we evaluate two 3-seed (`11, 22, 33`) arms inside the exact bit-identical `13,664,256`-parameter live-routed 8-skill shared-room benchmark (`PR32-A`):
- **`olora_s1_mod_0rep_taskid`** (`scale=1.0`, `lambda_orth=0.05`, 0% replay)
- **`olora_s1_mod_replay_taskid`** (`scale=1.0`, `lambda_orth=0.05`, 1× replay)
Plus an explicit **valid single-task `t55` sanity check (`sanity_t55_olora_s1.json`)** (10 episodes on `t55`, where `L4-Skills` achieves `9/15` = 60% and `PR32-A` `r64 rsLoRA` achieved `7/10` = 70%) verifying non-degenerate rank-8 `scale=1.0` single-task learning. Both `0-rep` arms scoring $\le 1/120$ are pre-specified to be flagged `registered_collapsed_policy` if all 7 prior tasks score `0/15`.

---

## 2. Preregistered Confirmatory Hypotheses (Family 37, $m = 12$)

| ID | Contrast | Primary Metric & Test | Expected Direction |
|---|---|---|---|
| **H-R37-1** | `l2_ki_real` vs. `l1_cont_50vqa` (pure one-line `.detach()` causal ablation!) | `REL_680` nested CV (3-seed pooled $N=2040$ McNemar + 85-room perm + seed-level) | `l2_ki_real` > `l1_cont_50vqa` |
| **H-R37-2** | `l2_ki_real` vs. `l1_cont_50vqa` (pure one-line `.detach()` causal ablation!) | `REL_680` zero-shot strict (3-seed pooled $N=2040$ McNemar + 85-room perm + seed-level) | `l2_ki_real` > `l1_cont_50vqa` |
| **H-R37-3** | `l4_tool_grounded` vs. `l1_cont_0vqa` | `REL_680` nested CV (3-seed pooled $N=2040$ + 85-room + seed-level) | `l4_tool_grounded` > `l1_cont_0vqa` |
| **H-R37-4** | `l4_tool_grounded` vs. `l1_cont_0vqa` | `REL_680` zero-shot strict (3-seed pooled $N=2040$ + 85-room + seed-level) | `l4_tool_grounded` > `l1_cont_0vqa` |
| **H-R37-5** | `l4_tool_grounded` vs. `l1_acttok_0vqa` | `REL_680` zero-shot strict (3-seed pooled $N=2040$ + 85-room + seed-level) | `l4_tool_grounded` > `l1_acttok_0vqa` |
| **H-R37-6** | `l4_tool_grounded` vs. `l1_acttok_0vqa` | `REL_680` nested CV (3-seed pooled $N=2040$ + 85-room + seed-level) | `l4_tool_grounded` > `l1_acttok_0vqa` |
| **H-R37-7** | `l4_tool_grounded` vs. `base_qwen35_4b` (two-sided + $\pm 5$-pt TOST) | `REL_680` nested CV ($N=2040$ + TOST) | Two-sided / equivalence within $\pm 5$ pts |
| **H-R37-8** | `l2_ki_real` vs. `base_qwen35_4b` (two-sided + $\pm 5$-pt TOST) | `REL_680` nested CV ($N=2040$ + TOST) | Two-sided / equivalence within $\pm 5$ pts |
| **H-R37-9** | `l1_cont_50vqa` vs. `base_qwen35_4b` (two-sided) | `REL_680` nested CV ($N=2040$ + 85-room) | `base` > `l1_cont_50vqa` (coupling erodes even w/ real VQA) |
| **H-R37-10** | `l2_ki_real` vs. `l1_cont_50vqa` (motor L1 parity, two-sided perm) | Held-out 300-frame action L1 (3-seed pooled $N=900$) | Motor parity while preserving cognition |
| **H-R37-11** | `L4-Skills` vs. `olora_s1_mod_0rep_taskid` (`scale=1.0`, $\lambda_{\text{orth}}=0.05$) | Live shared-room 8-skill SR ($N=120$ McNemar + 24-blk + 8-task) | `L4-Skills` > `O-LoRA mod 0-rep` |
| **H-R37-12** | `L4-Skills` vs. `olora_s1_mod_replay_taskid` (`scale=1.0`, $\lambda_{\text{orth}}=0.05$) | Live shared-room 8-skill SR ($N=120$ McNemar + 24-blk + 8-task) | `L4-Skills` > `O-LoRA mod +replay` |

---

## 3. Immutable Load-Time Hashing & Amendments Log
All scripts compute `SCRIPT_SHA256` at module load time (prior to any execution) so every saved artifact permanently records the exact code that produced it. Any pre-result engineering amendment is appended below with exact scope and output state.


---

## Amendment #11 (Pre-Run Lock for `PR37-A2` Clean Architectural KI Factorial & `Fast-RUA-4B` Snapshot Path Fix)

**Date:** 2026-12-14 (logged after inspecting `PR37-A` diagnostic results and before launching any `PR37-A2` GPU job).

1. **Snapshot Path Fix (`PR37-A blank_lm`):** Job `5091547` failed on `fast_rua_4b` due to local HF cache repo ID typo (`Roboterax/Fast-RUA-4B-SFT` -> `Haodong082399/Fast-RUA-4B-SFT`); `base_qwen35_4b` (`51.9%` CV in partial run, `52.2%` final CV in rerun `5091869`, `50.0%` ZS, `0.502` AUROC), `stage0_prismatic` (`51.0%` CV, `49.1%` ZS), and `stage2_openvla_oft_bidir` (`50.6%` CV, `0.0%` ZS) verified pure chance. Re-running `blank_lm --which qwen35` with corrected local path.
2. **Diagnostic Finding from `PR37-A` (Archived & Disclosed in Full):**
   - `PR37-A`'s own preregistered visuomotor fit gate (`heldout_action_l1 < frame_aware_median_l1 = 0.1431`) caught two concrete architectural confounds in `PR37-A`:
     1. Feeding proprioception only as ASCII floats in the text prompt into a single last-token MLP head (`h[-1, -1]`) prevented stop-grad `l2_ki_real` from learning motor control (`0.318 ± 0.002` L1 = constant median `0.3194`) while leaving all coupled arms (`0.190–0.221`) above `frame_aware_median_l1` (`0.1431`).
     2. Training VLM LoRA at high `lr = 3e-4` exclusively on 4 narrow binary Yes/No LIBERO-arm questions poisoned Yes/No verbalization even under zero motor gradients (`l2_ki_real` dropped to `CV = 70.4%, ZS = 51.7%, AUROC = 0.516`), whereas `l4_tool_grounded` (5-field grounded JSON SFT, `54.3%` exact all-5 accuracy vs `4.2%` chance) retained `ZS = 73.2%, AUROC = 0.827, CV = 76.3%` vs coupled `l1_cont_0vqa` (`CV = 67.4%, ZS = 49.4%, AUROC = 0.599`) and `l1_acttok_0vqa` (`ZS = 0.0%`).
3. **Registered `PR37-A2` Protocol (`experiments/revival_r37_a2_clean_ki_factorial.py`):**
   - Retains all `PR37-A` results in the full archive and Holm ledger while running a clean, unconfounded 3-seed (`11, 22, 33`) factorial on the exact same 10,000-frame LIBERO-Goal pack:
     - **VLA/KI-faithful action head:** `act_head` reads `[mean_pool(h_vlm_last), proj(proprio_8d)]` at `lr_head = 1e-3`, matching real VLAs and Driess et al. (2025) Knowledge Insulation, audited against BOTH a 3-seed proprio+task-ID-only MLP baseline AND blank-image visual-reliance ablation (`heldout_action_l1_blank_img`).
     - **Realistic VLM LoRA LR (`1e-4` -> `1e-5` cosine, 1,000 steps, bs=8)** and **non-binary grounded-state JSON co-training** shared identically across `l1_cont_50sem`, `l2_ki_real`, and `l4_tool_grounded`, eliminating the binary Yes/No calibration confound while keeping `l2_ki_real` vs `l1_cont_50sem` a pure 1-line `.detach()` causal intervention (`||Delta_theta_B||_2 > 0` verified).
   - Confirmatory tests `H-R37A2-1..10` (Family 38 in global Holm audit) mirror `H-R37-1..10` one-for-one.
