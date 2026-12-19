# Preregistration Lock: PR47-A & PR47-B (Token-Parity Probes & Strictly Zero-Rule 2×2 Visual–Body Grounding)

- **Lock timestamp:** `2026-12-19` (prior to launching ANY PR47 compute job)
- **Status:** LOCKED before execution. Pre-execution QOS update (`short` $\rightarrow$ `debug`) applied while all 3 initial jobs were `PENDING` with zero runs started and zero output files created.

## Locked Artifacts & SHA-256 Hashes
| File | SHA-256 |
|---|---|
| `experiments/revival_r47_a_token_parity_probes.py` | initial `28fc9539e2c53c669d35bae53865d572bca47d2ddff3d4aba2742b697a5c686e` → Amendment #1 `d956cfac2906f8b8bb45b10bed75df0400f159f2cff736bb1ad47f3de07164e8` (`7x7 -> 8x8` exact grid match: Qwen3.5-4B processor pads 224px to native `8x8=64` merged tokens, firing assertion before any output JSON existed) |
| `experiments/revival_r47_b_zerorule_2x2_grounding.py` | `af091e9b887b17a8380d244ae32de0204a2e5ec1ab38bc742c46d38d3983a1b6` |
| `slurm/jobs/rev_r47_a.sbatch` | `a76fc0257855934ab4ab6b520c847d818ffe8bc2d8098d536a3a03edaa79f84a` (pre-exec QOS `short->debug`) |
| `slurm/jobs/rev_r47_b_base.sbatch` | `9c99e95f...` → `43b8fd49...` → `fa3f438c6c7e801d1009f627bc8cdf2ebc7a6452e5b5e92f0afc6f8a39fa5e2b` (host migrated `kitt->zhurong` L40S due to `kitt` queue saturation; script bit-identical) |
| `slurm/jobs/rev_r47_b_vlm.sbatch` | `98b9b845...` → `8019613e020a8d5f29fa03d5a976eab3262e6a0f47bce4a01c532c4c65e06e06` (host migrated `kitt->zhurong` L40S; 1 partial-cohort `kitt` 4B s77 JSON discarded prior to rerun so all 9/9 JSONs pin to single host `zhurong`; script bit-identical) |

---

## PR47-A: Exact Token-Parity & Pixel+Token-Parity Embodied Vision Probes (`Family 60`, $m=6$)

### Design Controls
1. **Exact `16×16` Native Token Parity (256 tokens, ZERO interpolation on either encoder):**
   - `frozen_dinov2_small_16x16` (22.1M): `224×224`, patch 14 $\rightarrow$ native `16×16 = 256` tokens.
   - `frozen_qwen35_512_vis_merger` & `frozen_qwen35_512_llm_vis` (4.54B): `512×512`, patch 16 $\times$ spatial merge 2 (stride 32) $\rightarrow$ native `16×16 = 256` tokens.
   - `bottom_action_dinov2_small_16x16` (3 independent training seeds `{11, 22, 33}`): native `16×16 = 256` tokens.
2. **Exact `8×8` Pixel+Token Parity (`224×224`, 64 tokens, ZERO upsampling before probe):**
   - `frozen_dinov2_small_8x8` (22.1M): `224×224` $\rightarrow$ `adaptive_avg_pool2d(8, 8) = 64` tokens.
   - `frozen_qwen35_224_vis_merger` & `frozen_qwen35_224_llm_vis` (4.54B): `224×224` $\rightarrow$ native `8×8 = 64` merged tokens.
3. **Independent Nested-CV Tuning:** Ridge $\alpha \in \{10^{-2}, 10^{-1}, 1, 10, 10^2, 10^3, 10^4\}$ and LogReg $C \in \{0.01, 0.1, 1.0, 10.0\}$ tuned on the training split ONLY per encoder.
4. **Cluster-Robust Inference (Zero Pseudo-Replication):** Primary unit is $N_{\text{scene}}=30$ independent unfamiliar-room scenes (`6 tasks × 5 distinct initial layouts`, 8 poses averaged per scene, $\text{df}=29$), with $N_{\text{task}}=6$ ($\text{df}=5$) and $N_{\text{room}}=5$ ($\text{df}=4$) sensitivity checks reported alongside. All three segmentation metrics (`seg_fg_iou_pooled`, `seg_miou_pooled`, `seg_miou_frame_mean`) are logged and reported.

### Registered Primary Hypotheses — Family 60 ($m=6$, all 2-sided, Holm-corrected)
- **H-R47A-1** [$N_{\text{scene}}=30$]: `frozen_dinov2_small_16x16` vs. stronger `frozen_qwen35_512` readout on OOD Depth $\delta_1$ (`16×16` token parity).
- **H-R47A-2** [$N_{\text{scene}}=30$]: `frozen_dinov2_small_16x16` vs. stronger `frozen_qwen35_512` readout on OOD Foreground (manipulable-object) IoU (`16×16` token parity).
- **H-R47A-3** [$N_{\text{scene}}=30$]: `frozen_dinov2_small_8x8` vs. stronger `frozen_qwen35_224` readout on OOD Depth $\delta_1$ (`8×8` pixel+token parity).
- **H-R47A-4** [$N_{\text{scene}}=30$]: `frozen_dinov2_small_8x8` vs. stronger `frozen_qwen35_224` readout on OOD Foreground IoU (`8×8` pixel+token parity).
- **H-R47A-5** [$N_{\text{scene}}=30$]: stronger `frozen_qwen35_512` (`16×16`) vs. stronger `frozen_qwen35_224` (`8×8`) on OOD Depth $\delta_1$ (grid-density effect).
- **H-R47A-6** [3 seeds, $\text{df}=2$]: `bottom_action_dinov2_small_16x16` vs. `frozen_dinov2_small_16x16` on OOD Depth $\delta_1$.

---

## PR47-B: Strictly Zero-Rule, Raw-Number 2×2 Visual–Body Grounding (`Family 61`, $m=8$)

### Design Controls
1. **Strictly Zero Prompt Rules, Zero Threshold Labels, Zero Strategy Hints:**
   - Grounded prompt supplies ONLY raw 82-step proprioceptive sweep numbers (`gain_ratio`, `left_reach_cm`, `right_reach_cm`) and neutral controller definitions (`1.0x nominal action scaling` vs. `3.0x amplified action scaling`, `HALT`). Zero `0.60` or `10 cm` thresholds, zero `"heavy geared"`, `"stalls"`, `"compensates"`, `"OPEN"`, or `"BLOCKED"` strings anywhere in the prompt.
2. **High-Mastery 6-Task Skill Bank (`HIGH_MASTERY_6_TASKS = (24, 25, 56, 57, 69, 70)`):**
   - Objective pre-lock selection rule: all tasks in `SAME_ROOM_12_TASKS` with $\ge 6/9$ intact `L4` success on BOTH `B0` and `B3` in `PR45-B` (mean intact SR: `85.2%` on `B0`, `81.5%` on `B3`, expected intact $U \approx +0.63\text{ to }+0.70 \gg 0$, so `always_halt` is strictly suboptimal).
3. **Zero Init-State Confounding:** Intact and missing-target episodes on `B0` and `B3` share the EXACT same `(task_id, init_idx)` initial layouts (3 inits/seed × 6 tasks = 54 paired episodes per body/condition; plus 36 `B_left_blocked` episodes = **252 paired episodes/arm** across 3 seeds `{77, 88, 99}`).
4. **Single-Host Pinning:** All 14 executed arms (3,528 live MuJoCo episodes) pinned strictly to single L40S host `zhurong` (migrated from saturated A40 host `kitt`, discarding 1 pre-move 4B s77 JSON).
5. **Complete Strong Non-VLM, Modular-Vision, and 2×2×2 Factorial Arms:**
   - `always_halt` ($U = 0.000$), `no_vlm_always_a`, `no_vlm_proprio_switch`, `no_vlm_proprio_halt_blocked` (halting proprio rule), `no_vlm_gdino_proprio` (frozen `GroundingDINO-Base` presence + side detector + proprioceptive gain switch), `joint3x_raw`, `joint3x_grounded_9b`, plus full 2×2 Image (real RGB vs. blank gray-128) × Envelope (raw numbers ON vs. OFF) for both `Qwen3.5-4B` and `Qwen3.5-9B`.

### Registered Primary Hypotheses — Family 61 ($m=8$, all 2-sided, Holm-corrected)
- **H-R47B-1** [$N=252$]: `grounded_9b` vs. `always_halt` ($U = 0$).
- **H-R47B-2** [$N=252$]: `grounded_9b` vs. `no_vlm_proprio_halt_blocked` on $U$.
- **H-R47B-3** [$N=252$]: `grounded_9b` vs. `no_vlm_gdino_proprio` on $U$.
- **H-R47B-4** [$N=252$]: `grounded_9b` vs. `open_loop_9b` on $U$ (raw-number proprioceptive envelope effect).
- **H-R47B-5** [$N=252$]: `grounded_9b` vs. `img_ablated_9b` on $U$ (live RGB effect).
- **H-R47B-6** [$N=252$]: `grounded_9b` vs. `joint3x_grounded_9b` on $U$ (detached `L4` vs. monolithic `Joint-3×` under identical zero-rule gate).
- **H-R47B-7** [$N=252$]: True 2×2 Image × Envelope interaction `(grounded_9b - open_loop_9b) - (img_ablated_9b - blind_9b)` on $U$.
- **H-R47B-8** [$N=54$ `B3_intact`, exact McNemar 2-sided]: `grounded_9b` vs. `open_loop_9b` on zero-rule `B3` strategy switching (`CONTROLLER_B`).
