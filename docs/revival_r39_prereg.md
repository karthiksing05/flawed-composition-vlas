# Pre-Registered Protocol — Round 39 (`PR39-A`, `PR39-B`, `PR39-C`)

**Status:** LOCKED PRE-RUN PRIOR TO ANY GPU JOB SUBMISSION. Zero result JSONs exist at lock time.

---

## Motivation & Scope

Round 39 directly resolves every remaining experimental question on the architectural claim:
1. **`PR39-A` (Frozen-Merger Vision-Only Closed-Loop Coupling + Faithful Knowledge Insulation; 24 models, 630 live closed-loop MuJoCo episodes):** Separates visual-connector drift (`visual.merger` unfrozen in `PR38-A`) from pure motor-gradient coupling (`visual.merger` strictly frozen across all 4 arms) under vision-only dual-view closed-loop control (zero proprioception shortcut), AND tests a **faithful Driess et al. (2025) Knowledge Insulation (`L2-KI-Faithful`)** arm with 256-bin discrete-action backbone co-training + a 2-layer Transformer cross-attention continuous action expert reading the full unpooled multimodal hidden sequence with `detach()`.
2. **`PR39-B` (`PR38-B` Single-Task `r96` Sanity Check + 3-Seed 12-Skill Joint Multi-Task Upper Bound; 250 live `SmolVLA` episodes):** Completes the registered single-task `r96 rsLoRA` sanity check on `t55` (10 live eps) and adds the simultaneous 12-skill joint multi-task `r96 rsLoRA` upper bound (`20,496,384` trainable params, 3,000 steps matched to `12 × 250`, evaluated through the exact identical 16-skill `Qwen2.5-VL-7B` router across all 3 seeds = 240 live eps).
3. **`PR39-C` (True Unified End-to-End Hybrid L4; 4 architectures × 3 seeds × 80 eps = 960 live episodes):** Tests the **complete recommended Hybrid L4 architecture as ONE unified live system** — **zero `OpenVLA-OFT`** inside Hybrid L4 (uses `PR38-B`'s actual isolated `r8` `SmolVLA` adapters), **zero hand-written `KNOWN_SKILL_PAIRS` table** (VLM-native `Qwen2.5-VL-7B` dispatcher chooses `SKILL` vs `TOOL` vs `HALT`), **zero simulator depth, zero MuJoCo extrinsics, and zero per-object `NOMINAL_Z` table** (one-time physical proprioceptive tabletop height probe `z_table` + 25-point 2-height RGB finger-toggle DLT `P` with resets every 5 points, using single-plane bottom-center intersection and `±58 px` image-plane relational ray-plane intersection), AND **live occlusion-aware `L4-Edge` monitoring** inside the exact same execution loop across continual familiar skills (`120` eps), multi-object novel recombinations (`90` eps across **4 distinct object classes** and **6 tasks**), and mid-rollout `t=40` scene perturbations (`30` eps).

---

## `PR39-A`: Frozen-Merger Vision-Only Closed-Loop Coupling + Faithful `L2-KI`
- **Script:** `experiments/revival_r39_a_frozen_merger_and_faithful_ki.py`
- **Dataset:** Reuses locked `results/revival/r38_a_vision_closedloop_factorial/libero_goal5_dualview_chunk8.npz` (`agentview` 128×128 + `wrist` 128×128, 8-step chunks, zero proprioception shortcut) and `pr38_a_baselines.json`.
- **Trainable VLM Parameters:** `visual.merger` **STRICTLY FROZEN** (`requires_grad=False`, `merger_drift_l2 = 0.0`) in all 4 arms; LLM LoRA `r=16, alpha=32` across all 32 layers.
- **Grid:** `lr_vlm ∈ {1e-4, 3e-4}` × 4 arms × 3 seeds (`11, 22, 33`) = 24 runs (1,500 steps, `bs=8`, `lr_head=1e-3`):
  1. `l4_tool_frozen`: 100% 5-field grounded JSON SFT (exact matched 1,500-step frozen-merger twin).
  2. `l1_coupled_0sem_frozen`: 0% JSON + coupled `VisionOnlyChunkHead` + 35 live MuJoCo eps (25 real + 10 blank).
  3. `l1_coupled_50sem_frozen`: 50% JSON + coupled `VisionOnlyChunkHead` + 35 live MuJoCo eps.
  4. `l2_ki_faithful_frozen`: 50% 256-bin discrete action-chunk token SFT + 50% 5-field JSON SFT on LLM LoRA, paired with 2-layer Transformer cross-attention continuous action expert (`d_model=512, nhead=8`, 8 learned chunk queries) reading full unpooled `h_seq.detach()` + 35 live MuJoCo eps.
- **Registered Hypotheses (Family 42, `m=12`):**
  - `H-R39A-1..6`: Frozen-merger `L4-Tool > L1-0%` and `L1+50%` on `REL_680` CV and ZS at `1e-4` and `3e-4` (exact paired McNemar, plus 3-seed paired $t$-test & `±5 pt` TOST logged; any arm whose YN mass collapses `< 0.50` is automatically flagged `registered_output_format_overwrite` for ZS).
  - `H-R39A-7..9`: `L4-Tool > L2-KI-Faithful` (`1e-4`, `3e-4` CV) and `L2-KI-Faithful > L1+50%` (`3e-4` CV).
  - `H-R39A-10`: `L1-Frozen` live real RGB > blank RGB (`300` vs `120`, Fisher exact; design control).
  - `H-R39A-11`: `L2-KI-Faithful` vs `L1+50%-Frozen` closed-loop SR (two-sided paired McNemar, `n=150`).
  - `H-R39A-12`: `PR38-A` unfrozen-merger `L1` vs `PR39-A` frozen-merger `L1` closed-loop SR (two-sided paired McNemar, `n=300` — directly tests whether unfreezing `visual.merger` is necessary for vision-only closed-loop control!).

---

## `PR39-B`: `PR38-B` `t55` Sanity Check + 12-Skill Joint Multi-Task Upper Bound
- **Script:** `experiments/revival_r39_b_sanity_and_joint_upper.py`
- **Runs:**
  1. Single-task `r96 rsLoRA` sanity on `t55` (seed 11, 250 steps, 10 live rollouts, `max_steps=400`).
  2. `joint_12task_r96_rs_taskid`: bit-identical `20,496,384` params, simultaneous uniform sampling across all 12 `PR38-B` tasks + LIBERO-Goal anchor (`3,000` steps = `12 × 250`), 3 seeds (`11, 22, 33`), evaluated through the exact identical live 16-skill `Qwen2.5-VL-7B` router (`180` same-12 + `60` base = `240` live eps).
- **Registered Hypotheses (Family 43, `m=2`):**
  - `H-R39B-1`: Zero-replay `L4-Skills` (`90/180`) vs simultaneous `Joint-12` (`same-12`, two-sided paired McNemar).
  - `H-R39B-2`: Zero-replay `L4-Skills` (`55/60`) vs simultaneous `Joint-12` (`base-4`, two-sided paired McNemar).

---

## `PR39-C`: True Unified End-to-End Hybrid L4 (960 Live Episodes)
- **Script:** `experiments/revival_r39_c_unified_hybrid_l4.py`
- **Calibration:** One-time physical proprioceptive probe of `z_table` on `LIVING_ROOM_SCENE3` (`t55`) + 25-point 2-height RGB finger-toggle DLT (`z_table + 0.08`, `z_table + 0.22`, reset every 5 points). Zero depth, zero camera extrinsics, zero `NOMINAL_Z` table.
- **Arms (4 × 3 seeds × 80 eps = 960 live eps):**
  1. `l1_mono_seq` (`PR38-B` `mono_r96_rs_taskid.pt`, raw prompt)
  2. `l3a_detached_replay3x` (detached `Qwen2.5-VL-7B` + `PR38-B` `replay_3x_r96_rs_taskid.pt`)
  3. `l3b_detached_replay3x_edge` (`L3a` + live occlusion-aware `GroundingDINO` edge monitor)
  4. `l4_unified_hybrid` (detached `Qwen2.5-VL-7B` VLM-native dispatcher + `PR38-B` isolated `r8` `detached_iso_r8_routed.pt` + zero-depth/zero-`NOMINAL_Z` RGB-only `L4-Tools` + live occlusion-aware `L4-Edge` monitor)
- **Registered Hypotheses (Family 44, `m=7`):**
  - `H-R39C-1`: `L4-Unified > L3b` on continual familiar skills (`n=120`, 1-sided paired McNemar).
  - `H-R39C-2`: `L4-Unified > L3b` on multi-object novel recombinations (`n=90`, 1-sided paired McNemar + exact 6-task sign test across 4 distinct object classes).
  - `H-R39C-3`: `L4-Unified > L3a` on mid-rollout `t=40` perturbation halting (`n=30`, 1-sided paired McNemar).
  - `H-R39C-4..6`: `L4-Unified > L3b`, `L3a`, and `L1` on unified end-to-end score (`n=240`, 1-sided paired McNemar).
  - `H-R39C-7`: `L3b > L3a` on mid-rollout `t=40` perturbation halting (`n=30`, 1-sided paired McNemar; control verifying edge wrapper works on L3b too).

---

## Pre-Output Amendment #1 (Prior to ANY `PR39-C` Evaluation Run)
- **Trigger:** The initial physical calibration job (`5102524`, `z_lo = z_table + 0.08m`) collided with tall grocery objects on `LIVING_ROOM_SCENE3`, causing background pixel motion and an `11.45 cm` (`38.0 px`) DLT reprojection error while all 12 `PR39-C` evaluation jobs (`5102525..5102536`) were still `PENDING` (`0:00` elapsed, zero evaluation JSONs written).
- **Fix (strictly pre-output):** Cancelled `5102525..5102536`, deleted the corrupted calibration file, raised the collision-free finger-toggle sweep heights to `z_table + 0.16m` and `z_table + 0.28m`, added standard RANSAC-inlier DLT filtering (`< 12 px`) with an explicit `< 3.5 cm` calibration assertion, committed, and relaunched calibration + evals. Zero arms, tasks, or hypotheses changed. (Relaunched calibration `5102579` succeeded with `z_table=0.4462m`, `n=14/25` RANSAC inliers, `4.80 px` reprojection error, and `1.147 cm` mean XY error.)

## Pre-Output Amendment #2 (Pure Crash-Before-Output Runtime Fixes; Zero Result JSONs Existed)
- **Triggers:**
  1. `PR39-A` (`5102502`): `TypeError: _eval_qwen35_rel680() got an unexpected keyword argument 'device'` (crash prior to evaluating `REL_680` or closed-loop MuJoCo; zero output JSONs written). Fixed call signature to `_eval_qwen35_rel680(model, proc, items, blank_image=False)` and base JSON path (`ext__base_qwen35_4b.json`) in `run_summarize`.
  2. `PR39-B` sanity (`5102520`): `KeyError: 'rung'` in `load_banks` because `run_train_t55_sanity` omitted `"rung": "rung1_shared"` in checkpoint metadata (joint jobs `5102521..5102523` already included it and ran untouched).
  3. `PR39-C` (`5102583`): offline `liger-kernels` error when running `Qwen2.5-VL-7B` inside `qwen35/.venv`. Switched `serve_brain` in `rev_r39_c_eval.sbatch` to `smolvla/.venv` (which holds both `Qwen2.5-VL-7B` and `GroundingDINO` offline). Zero `PR39-C` eval JSONs existed; preserved the valid `1.147 cm` `living_room_hand_eye_cal.json`.
- **Scope:** Zero experimental design, arm, task, or hypothesis changes. Committed and pushed prior to relaunching `PR39-A`, `PR39-B` sanity, and `PR39-C` evals.

## Pre-Output Amendment #3 (`PR39-A` Motor Subprocess `PYTHONPATH` Fix; Zero Motor JSONs Existed)
- **Trigger:** While the 6 non-motor `l4_tool_frozen` runs (`5102648..5102653`) completed `0:0`, the 18 motor runs crashed inside the `libero_worker` subprocess with `ModuleNotFoundError: No module named 'libero'` because `slurm/jobs/rev_r39_a_run.sbatch` omitted `/third_party/libero` from `PYTHONPATH` (zero motor run JSONs were written).
- **Fix:** Added `:/coc/flash10/ksingara3/robot/openpi/third_party/libero` to `PYTHONPATH` in `slurm/jobs/rev_r39_a_run.sbatch` (zero changes to `revival_r39_a_frozen_merger_and_faithful_ki.py`, preserving identical `script_sha256` across all 24 runs), cancelled pending/stale retries, committed, and relaunched the 18 motor runs cleanly.

## Pre-Output Amendment #4 (`PR39-B` `SharedHooks.__call__` Crash Fix; Zero `PR39-B` Eval JSONs Existed)
- **Trigger:** All 3 joint checkpoints (`ckpts_s{11,22,33}/joint_12task_r96_rs_taskid.pt`) and `sanity_t55_r96_s11.pt` finished training cleanly, then `run_serve_ckpt` raised `TypeError: 'SharedHooks' object is not callable` during `warm(gp)` before any evaluation episode ran (zero `PR39-B` eval JSONs existed).
- **Fix:** Added the standard 2-line `def __call__(self, obs, pre, meta_in): return None, None` method matching `PR38BHooks` (plus skip-if-exists for the saved sanity checkpoint), committed, and relaunched the 4 `PR39-B` evaluation jobs. Zero training weights, tasks, or hypotheses changed.

## Pre-Output Amendment #3 (`PR39-A` Motor `PYTHONPATH` Fix; Zero Motor JSONs Existed)
- **Trigger:** The first `PR39-A` motor jobs (`5102654..5102658`) crashed on `ModuleNotFoundError: No module named 'libero'` inside the `libero_worker` subprocess because `slurm/jobs/rev_r39_a_run.sbatch` omitted `/third_party/libero` from `PYTHONPATH`. Zero motor output JSONs were written; the 6 non-motor `l4_tool_frozen` runs (`5102648..5102653`) do not invoke `libero_worker` and completed cleanly.
- **Fix:** Appended `/coc/flash10/ksingara3/robot/openpi/third_party/libero` to `PYTHONPATH` in `slurm/jobs/rev_r39_a_run.sbatch` (zero Python script edits — `script_sha256` unchanged), cancelled the remaining 13 in-flight motor jobs (`5102659..5102671`), committed, and relaunched the 18 motor jobs.
