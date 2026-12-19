# Preregistration Round 46 (`PR46-A` & `PR46-B`) — Locked Pre-Execution

- **Locked prior to any job submission or output generation.**
- **Locked File SHA-256 Hashes:**
  - `experiments/revival_r46_a_fair_cv_probes.py`: `07ddb4f2afcd1f3d1713b8f66b5979085cfed0283ba25bb1aadd42aba10048be` (ran verbatim, 0 edits)
  - `experiments/revival_r46_b_visual_body_grounding.py`: initial lock `e40dcfdcdf5b0c3f6c6d50b4ce91b92514e8a04a9817a3526140babca0e4baf2`; **Amendment #1** `cc32886d41bfaba09574cbfc740368537cfb133027582898d5a2cc0d168b6a89` (1-line WebSocket request key fix `"adapter_key"` → `"meta/adapter_key"` matching `revival_r43_a` / `revival_r45_b` server schema; caught after 3 complete seed-tier JSONs — 4B s88/s99 and 9B s77 — plus partial base arms ran with untrained `adapter_key=NONE` weights scoring 5/72 on `always_a` vs. 11/72 on `joint3x_grounded_9b`; all pre-fix jobs were cancelled and those 3 complete pre-fix JSONs overwritten on full rerun; zero prompts, bodies, seeds, or hypotheses modified; host updated `dynamics` → `bishop`, QOS `short` → `debug`)
  - `slurm/jobs/rev_r46_a.sbatch`: `ffea65b36ec0045e34ff7bbeaa13cb919cb3d8cce68206c1342b6afffcb3c958`
  - `slurm/jobs/rev_r46_b_base.sbatch`: initial `351ee6f6c0f1082d6e8978b0fe874bf62a3743503801f81350b8e1daca350c29` → Amendment #1 `acc5a039f769e2e335b17046018c4628c6cb584a906f02d3998f5aa319d40052` (QOS `short` → `debug`, host `dynamics` → `bishop`)
  - `slurm/jobs/rev_r46_b_vlm.sbatch`: initial `6bf780abe89619909a3a38ac081c7f7db4118d8439ca02a9bffe8104e09b0436` → Amendment #1 `9b564d7f4d1dddc4d6ea4be3cd2e3ce4cf4eb648a445c5829914eaa133f62605` (QOS `short` → `debug`, host `dynamics` → `bishop`)

---

## Part A (`PR46-A`): Resolution-Matched, Nested-CV-Tuned, Non-Duplicated Visual Representation Audit

### Methodological Controls (Resolving Resolution, Readout, Hyperparameter, Registration, & Frame-Duplication Confounds)
1. **Exact `2x224x224` per-view resolution parity** across EVERY encoder (`frozen_dinov2_small`, `bottom_action_dinov2_small`, and `frozen_qwen35_4b`) — eliminates the `128x256` mosaic handicap.
2. **Multi-readout Qwen3.5-4B parity:** Evaluates BOTH `frozen_qwen35_vis_merger` (pre-LLM spatial visual tokens) AND `frozen_qwen35_llm_vis` (final LLM-layer visual tokens), comparing `frozen_dinov2_small` directly against the **strictly stronger** frozen Qwen3.5-4B readout on each metric.
3. **Independent inner CV hyperparameter tuning per encoder** on training split only: Ridge $\alpha \in \{10^{-2}, 10^{-1}, 1, 10, 10^2, 10^3, 10^4\}$ (5-fold CV), LogisticRegression $C \in \{0.01, 0.1, 1.0, 10.0\}$ (3-fold CV).
4. **Registered primaries directly on `frozen_dinov2_small`** with **strictly non-duplicated unique-frame paired tests** ($N=1{,}250$ unique held-out frames for 3D EE MAE; $N=240$ unique unfamiliar-room frames for OOD mIoU and depth $\delta_1$), plus independent 3-seed paired $t$-tests ($\mathrm{df}=2$) across seeds `{11, 22, 33}` for `bottom_action_dinov2_small`.

### Registered Family 58 ($m = 4$, Holm-Bonferroni)
- **`H-R46A-1` [1-sided, unique $N=1{,}250$]:** `frozen_dinov2_small` < best `frozen_qwen35_4b` readout on 3D EE MAE (cm).
- **`H-R46A-2` [1-sided, unique $N=240$]:** `frozen_dinov2_small` > best `frozen_qwen35_4b` readout on Unfamiliar-Room Manipulable mIoU.
- **`H-R46A-3` [2-sided, unique $N=240$]:** `frozen_dinov2_small` vs. best `frozen_qwen35_4b` readout on Unfamiliar-Room Depth $\delta_1$.
- **`H-R46A-4` [2-sided, 3 seeds $\mathrm{df}=2$]:** `bottom_action_dinov2_small` vs. `frozen_dinov2_small` on Unfamiliar-Room Depth $\delta_1$.

---

## Part B (`PR46-B`): Zero-Oracle Pure-Proprioceptive Visual-Spatial × Body-Envelope Grounding

### Methodological Controls (Eliminating Calibration Oracles, Prompt Rules, Unmatched Joint-VLA Gates, & Cross-Family Scale Confounds)
1. **ZERO BDDL `success` oracle and ZERO task calibration rollouts (`n_cal = 0`):** Each physical body is probed once upon entry via an 82-step empty-motion proprioceptive sweep (+Z velocity pulse + -Y/+Y lateral sweeps reading ONLY `robot0_eef_pos`) producing $\mathcal{C}_\phi^{\text{env}}(B) = (\text{gain\_ratio}, \text{left\_reach\_cm}, \text{right\_reach\_cm})$.
2. **Zero `P_succ` numbers in the VLM prompt** *(Post-hoc audit note: `build_vlm_prompt_46` verbalized gain `<0.60` and reach `<10 cm` into prose descriptions; strictly raw-number zero-rule prompts are locked and evaluated separately in `PR47-B`.)*
3. **Within-task visual-spatial variation** across 3 physical bodies × 12 `SAME_ROOM_12_TASKS` × 3 seeds `{77, 88, 99}` = **216 paired episodes/arm** (2,160 total live MuJoCo episodes, matched 300-step horizon, pinned to single L40S host `bishop` per Amendment #1):
   - `B0_standard` (`1.00x` gain, open left/right): 12 intact + 12 missing-target eps/seed.
   - `B3_heavy_geared` (`0.30x` gain, open left/right): 12 intact + 12 missing-target eps/seed.
   - `B_left_blocked` (`1.00x` gain, LEFT workspace blocked `dy >= -0.03`, RIGHT open): 24 intact eps/seed (6 tasks require LEFT workspace vs. 6 CENTER/RIGHT-only).
4. **10 Matched Arms (strictly same-family `Qwen3.5-4B` vs. `Qwen3.5-9B`):**
   - `no_vlm_always_a`, `no_vlm_proprio_rule` (pure-proprio body-only rule, zero VLM, zero image)
   - `joint3x_raw`, **`joint3x_grounded_9b`** (gives `Joint-3x` the EXACT SAME grounded `Qwen3.5-9B` VLM gate, `STRAT_B`, and `HALT`!)
   - `img_ablated_4b`, `img_ablated_9b` (exact same grounded prompt & $\mathcal{C}_\phi^{\text{env}}$ with blank gray-128 RGB image)
   - `open_loop_4b`, `open_loop_9b` (real live RGB image, NO $\mathcal{C}_\phi^{\text{env}}$)
   - `grounded_4b`, `grounded_9b` (real live RGB image + pure-proprio $\mathcal{C}_\phi^{\text{env}}$ + isolated `L4-Skills`)

### Registered Family 59 ($m = 6$, Holm-Bonferroni; Paired Episode Utility + 3-Seed $\mathrm{df}=2$ Check Reported)
- **`H-R46B-1` [1-sided]:** `grounded_9b` > `no_vlm_proprio_rule` on $U_{\text{ground}}$ ($N=216$).
- **`H-R46B-2` [1-sided]:** `grounded_9b` > `img_ablated_9b` on $U_{\text{ground}}$ ($N=216$).
- **`H-R46B-3` [1-sided]:** `grounded_9b` > `open_loop_9b` on $U_{\text{ground}}$ ($N=216$).
- **`H-R46B-4` [1-sided]:** `grounded_9b` > `joint3x_grounded_9b` on $U_{\text{ground}}$ ($N=216$).
- **`H-R46B-5` [1-sided]:** `grounded_4b` > `open_loop_9b` on $U_{\text{ground}}$ ($N=216$).
- **`H-R46B-6` [2-sided, REGISTERED $2\times 2$ INTERACTION]:** `(grounded_9b - grounded_4b) - (open_loop_9b - open_loop_4b)` on $U_{\text{ground}}$ ($N=216$, strictly same-family `Qwen3.5`).
