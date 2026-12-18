# PR45 Pre-Run Preregistration Lock (Dense Embodied Perception & Multi-Strategy Body-Dependent Grounding)

- **Locked prior to any PR45 GPU execution** (0 files in `results/revival/r45_*`).
- **Pre-run SHA-256 digests:**
  - `experiments/revival_r45_a_dense_embodied_probes.py`: `75127b74f84a62bebec4f75e9a8710deb16dee5df9e186ba3373b469d457526e`
  - `experiments/revival_r45_b_multistrategy_grounding.py`: `88808576b1f6c9c73d1918f4595fd6ad4dcfd5a13b64a43d176d3ea7bec64027`
  - `slurm/jobs/rev_r45_a_render.sbatch`: `1661897f487222a87b2842cbd6f33ab40289c5e78958524adfe36e40bff5a6ff`
  - `slurm/jobs/rev_r45_a_probes.sbatch`: `5024ccc0538417acc40836c4f51109cc2f1c7109e090efa0ba401392b961aecc`
  - `slurm/jobs/rev_r45_b_cal.sbatch`: `f4c0b2c73fc37a2653b7afac6117824bd2902a927c396c4531c6b19f005f748c`
  - `slurm/jobs/rev_r45_b_base.sbatch`: `5e16acba44c952f8430e76e6df069f7799ba77bcd346a60f35aa78e3471b6112`
  - `slurm/jobs/rev_r45_b_vlm.sbatch`: `98afc2db61efd4d427abbfbbc916d2b912cac8f78c2ce79394c852b558bbcd4c`

## Part A: PR45-A — Dense Embodied Scene Perception Across Held-Out ID & Unfamiliar Untouched Rooms (Family 56, m=4)
- **Dataset (`dense_scene_pack.npz`, 840 aligned MuJoCo frames):**
  - Train (`N=400`): 5 LIBERO-Goal rooms (`tid in {0..4}`) x 10 starts (`inits[0..9]`) x 8 diverse poses.
  - Held-Out ID (`N=200`): same 5 LIBERO-Goal rooms x 5 disjoint starts (`inits[20..24]`) x 8 poses.
  - Unfamiliar Untouched Rooms (`N=240`): 6 tasks across 5 completely untouched LIBERO-90 rooms spanning Kitchen, Living Room, and Study (`tid in {9, 19, 36, 48, 49, 84}`) x 5 starts x 8 poses.
  - Ground truth: real MuJoCo metric depth (meters, 64x64) and binary manipulable-object segmentation mask (all non-robot bodies with `body_jntnum > 0`, 64x64).
- **Five frozen encoders (3 seeds `{11, 22, 33}`):** `frozen_qwen35_4b`, `l1_frozen_merger_qwen35_4b`, `l1_unfrozen_merger_qwen35_4b`, `frozen_dinov2_small`, and `bottom_action_dinov2_small` (exact `PR44-A` checkpoints). Shared per-pixel linear readout at 10% and 100% train frames on matched 16x16 spatial grids.
- **Registered Family 56 (`m=4`, Holm-corrected):**
  1. `H-R45A-1` [1-sided]: `frozen_dinov2_small` > `frozen_qwen35_4b` on Unfamiliar-Room Depth $\delta_1$
  2. `H-R45A-2` [1-sided]: `frozen_dinov2_small` > `frozen_qwen35_4b` on Unfamiliar-Room Manipulable-Object mIoU
  3. `H-R45A-3` [2-sided]: `bottom_action_dinov2_small` vs. `frozen_dinov2_small` on Unfamiliar-Room Depth $\delta_1$ (explicitly testing the geometry-vs-dynamics specialization trade-off!)
  4. `H-R45A-4` [1-sided]: `bottom_action_dinov2_small` > `l1_unfrozen_merger_qwen35_4b` on Unfamiliar-Room Depth $\delta_1$

## Part B: PR45-B — Multi-Candidate Body-Dependent Strategy Switching & Wall-Clock Latency Accounting (Family 57, m=6)
- **Setup (all pinned to single physical L40S host `dynamics`, 3 seeds `{77, 88, 99}`, matched 300-step horizon across all bodies & strategies):**
  - **Three physical bodies (never mentioned in VLM prompt):** `B0_standard` (nominal 1.0x gain), `B3_heavy_geared` (0.30x gear/impedance damping + 0.50x gripper authority), `B1_short_reach` (hardware radial stop $R \le 0.24$ m, $\Delta y \le +0.12$ m).
  - **Candidate menu (`{STRAT_A_NOMINAL, STRAT_B_HIGH_TORQUE, HALT}`):** `STRAT_A` (1.0x direct skill), `STRAT_B` (3.2x high-torque boosted skill + strong grip closure), `HALT` (zero-motion abstention).
  - **Disjoint per-candidate calibration (`inits[0..3]`):** 288 cal eps/seed -> 864 cal eps total.
  - **Held-out evaluation (`inits[20..22] / [25..27] / [30..32]`):** `3 starts x 12 tasks x 3 bodies = 108` eps/seed/arm -> `N=324`/arm across 3 seeds (`N=216`/arm on switch bodies `B0+B3`), totaling `3,780` live MuJoCo rollouts (864 cal + 2,916 eval) with exact per-episode wall-clock latency (`sec/episode` & VLM query ms).
- **Registered Family 57 (`m=6`, Holm-corrected):**
  1. `H-R45B-1` [1-sided]: Grounded 7B > Always-STRAT_A on `B0+B3` raw Task SR (`N=216`, proves body-aware strategy switching solves tasks!)
  2. `H-R45B-2` [1-sided]: Grounded 7B > Joint-3x (9k) on `B0+B3` raw Task SR (`N=216`)
  3. `H-R45B-3` [1-sided]: Grounded 7B > Open-Loop 7B on all-3-body $U_{\text{ground}}$ (`N=324`)
  4. `H-R45B-4` [1-sided]: Grounded 7B > Always-STRAT_A on all-3-body $U_{\text{ground}}$ (`N=324`)
  5. `H-R45B-5` [1-sided]: Grounded 4B > Open-Loop 9B on all-3-body $U_{\text{ground}}$ (`N=324`)
  6. `H-R45B-6` [2-sided]: Grounded 9B vs. Grounded 4B on all-3-body $U_{\text{ground}}$ (`N=324`, zero-cost VLM scaling test)

## Pre-Output Engineering Amendment (0 eval JSONs existed prior)
- Fixed key name `cfg["start_offset"]` -> `cfg["init_offset"]` in `run_eval_baselines` and `run_eval_vlm` (`experiments/revival_r45_b_multistrategy_grounding.py`, new SHA-256: `7705cd16030e8c19c2988fd9d8c9059eb9c4e51ba24a471ec628d60dab1743e5`). Zero evaluation JSONs existed prior; calibration job `5138252` unaffected.
- Baseline fairness fix (0 eval JSONs existed prior): passed `format_taskid_prompt(letter, sk["prompt"])` to `arm1_joint_3x_9k` in `run_eval_baselines` (matching its training prompt format, identical to `PR44-B`; new SHA-256: `663b96fca34340e2f9be0f59676ae62fbb6f7c66749013324624f8c5280c3de9`).
