# Round 38 Preregistration (`PR38`): Clean Vision-Driven Closed-Loop Causal Factorial (`PR38-A`), Powered 12-Skill Shared-Room Continual Isolation (`PR38-B`), and Powered Non-Privileged RGB-Only Hybrid L4 Combination (`PR38-C`)

**Status:** Locked in git prior to submitting any `PR38` GPU job or observing any `PR38` outcome.

## 1. Scientific Goals & Design Rationale
`PR38` resolves every remaining methodological weakness in the L1--L4 architectural evidence cleanly and without confounds:
1. **`PR38-A` (Clean Unconfounded Vision-Driven Closed-Loop `LR × Coupling` Factorial on `Qwen3.5-4B`):**
   - Eliminates every confound between `PR37-A` and `PR37-A2` by locking **one fixed architecture**, **one fixed trainable parameter set** (`visual.merger` + LLM LoRA `r=16, alpha=32` across all 32 layers), **one fixed non-binary semantic co-training task** (image-grounded 5-field JSON SFT; 4.2% chance; zero narrow Yes/No binary poisoning), and **zero proprioception shortcut** into the action head.
   - All motor arms take **dual-view RGB only** (`agentview` 128×128 + `eye_in_hand` wrist 128×128 side-by-side composite, `256×128` RGB, zero `proprio_8d` input) and predict an **8-step continuous action chunk** (`8 × 7 = 56-D`) across the 5 canonical LIBERO-Goal tasks (`CANON_5`: tasks `0, 1, 2, 5, 6`; 200 training demos = 25,000+ frames, 50 held-out validation demos).
   - Evaluates a clean **2 × 4 factorial** across **3 seeds `{11, 22, 33}`** (`24` models total, `1,500` steps, `bs=8`, `lr_head=1e-3`):
     - Learning rates: `lr_vlm ∈ {1e-4, 3e-4}` (cosine decay to `0.1×` after 50 warmup steps).
     - Arms (1-line causal switch on identical data, head, parameter set, and seeds):
       1. `l1_coupled_0sem`: Continuous 8-step chunk BC (`motor_grad -> visual.merger + LLM LoRA`, 0% JSON).
       2. `l1_coupled_50sem`: Continuous 8-step chunk BC + 50% grounded 5-field JSON (`motor_grad + sem_grad -> visual.merger + LLM LoRA`).
       3. `l2_ki_50sem`: Identical 8-step chunk head + identical 50% grounded 5-field JSON, with **1-line `h_pool.detach()` stop-gradient** (`0% motor_grad -> visual.merger + LLM LoRA`, only `sem_grad -> visual.merger + LLM LoRA`).
       4. `l4_tool_100sem`: Detached RUA brain — zero motor head, 100% grounded 5-field JSON (`sem_grad -> visual.merger + LLM LoRA`) at matched LR.
   - **Pre-registered Motor Validity & Vision-Reliance Gates (reported for every arm & LR):**
     - Offline chunk-L1 must beat `constant_median_l1`, `pertask_median_l1`, and is benchmarked against `frame_aware_median_l1` (exact held-out values logged prior to training).
     - **Blank-Image Vision-Reliance Gate:** `blank_delta = L1(blank_RGB) - L1(real_RGB) >= +0.05` (proving genuine reliance on RGB visual features rather than proprioception shortcuts).
     - **Live Closed-Loop MuJoCo LIBERO-Goal Evaluation:** Every motor checkpoint (`18` checkpoints across `l1_coupled_0sem`, `l1_coupled_50sem`, `l2_ki_50sem`) is rolled out live in MuJoCo across all 5 LIBERO-Goal tasks (`5 tasks × 5 fresh starts = 25` live real-RGB rollouts + `5 tasks × 2 starts = 10` blank-RGB control rollouts per checkpoint = `630` live closed-loop `Qwen3.5-4B` episodes total).
   - **Cognitive Evaluation & Reporting Commitment:** Every checkpoint is evaluated on zero-mirror `REL_680` (85 rooms, `N=680`: 5-fold nested CV accuracy, selectivity, zero-shot accuracy, zero-shot AUROC, `YN` probability mass, `||Δθ_merger||_2`, `||Δθ_lora||_2`). We report **both** item-level paired McNemar / Holm-Bonferroni AND exact 3-seed paired $t$-tests for **every** registered contrast (whether significant or null) alongside exact `±5`-pt TOST equivalence bounds where applicable.

2. **`PR38-B` (Powered 12-Skill Shared-Room Continual Isolation Across 3 Physical Arenas, 3 Seeds):**
   - Expands `PR32-A`'s 8-skill 2-room continual benchmark to **12 interleaved shared-room skills across all 3 physical LIBERO-90 arena types** (4 skills/room):
     - `LIVING_ROOM_SCENE3`: tasks `55, 56, 57, 58`
     - `KITCHEN_SCENE4`: tasks `24, 25, 26, 27`
     - `STUDY_SCENE1`: tasks `73, 74, 75, 76`
     - Interleaved arrival order: `[55, 24, 73, 56, 25, 74, 57, 26, 75, 58, 27, 76]`
   - Plus 4 base `LIBERO-Goal` skills (`0, 1, 2, 5`), all served behind the **identical live 16-skill `Qwen2.5-VL-7B` multimodal router** (`A–P`, plus `Q = HALT`; zero oracle adapter keys).
   - Exact bit-identical **20,496,384 trainable parameters** across all 4 arms (`12 × r8` isolated `L4-Skills` vs. `1 × r96` shared `L3` with `rsLoRA` $\sqrt{8/96}$ scaling + router-emitted `[TASK_E..P]` tokens):
     1. `mono_r96_rs_taskid` (L3 sequential, 0 replay)
     2. `replay_1x_r96_rs_taskid` (L3 1× matched-compute replay, 250 steps/task)
     3. `replay_3x_r96_rs_taskid` (L3 3×-compute balanced replay, 750 steps/task — strongest L3 baseline)
     4. `detached_iso_r8_routed` (`L4-Skills`: `12 × r8` sparse isolated, 0 replay)
   - **Sample size:** 3 seeds (`{11, 22, 33}`) × (60 same-12 starts + 20 base starts) × 4 arms = **960 live MuJoCo episodes** (plus single-task `r96` `rsLoRA` sanity on `t55`).
   - Primary statistical tests include exact **12-task paired permutation / sign tests**, **36-block ($12\times 3$) paired permutation tests**, and item-level paired McNemar with family and global Holm correction.

3. **`PR38-C` (Powered $N=150$/Arm Non-Privileged RGB-Only Decoupled Combination — `Hybrid L4` vs. `L1`, `L3`, `L4-Tools`):**
   - Eliminates simulator depth and MuJoCo camera extrinsics completely from `L4-Tools` and `Hybrid L4`: performs a **one-time physical finger-toggle hand-eye calibration** (`|I_open - I_closed|` RGB gripper centroid paired with `robot0_eef_pos` joint encoders across a 4×4 tabletop grid at `z_low=0.92 m` and 3×3 elevated grid at `z_high=1.18 m`, fitting planar RGB-to-world homographies `H_table` and `H_high` via SVD/DLT — **zero `agentview_depth`, zero `_mujoco_camera_matrices`, zero simulator object state**).
   - Holds the detached System-2 brain **strictly identical (`Fast-RUA-4B-SFT`)** across `Unblocked L3`, `L4-Tools-RGBOnly`, `Hybrid L4-RGBOnly`, and `L4-Tools-RGBD` (eliminating any 7B-vs-4B brain confound).
   - **Powered Evaluation (`inits[5..19]`, 15 fresh start states/task):**
     - **60 de-biased shuffled ID referring episodes** (4 balanced LIBERO-Goal skills: `put_bowl_on_plate`, `put_bowl_on_stove`, `put_cream_cheese_in_bowl`, `put_wine_bottle_on_rack` × 15 fresh starts).
     - **90 de-biased shuffled novel recombination episodes** (6 unseen object-destination pairs: `cream_cheese_on_plate`, `cream_cheese_on_stove`, `cream_cheese_on_cabinet_top`, `wine_bottle_on_plate`, `wine_bottle_on_stove`, `bowl_on_wine_rack` × 15 fresh starts).
   - **5 Arms (`750` live MuJoCo episodes total):**
     1. `l1_openvla_oft` (Monolithic L1 bidirectional 7.5B `OpenVLA-OFT`)
     2. `l3_unblocked_oft` (Detached `Fast-RUA-4B` → open-English command → bidirectional `OpenVLA-OFT`)
     3. `l4_tools_rgbonly` (Detached `Fast-RUA-4B` → Non-Privileged RGB-Only Hand-Eye `L4-Tools`)
     4. `l4_hybrid_rgbonly` (Detached `Fast-RUA-4B` routing known library `(src, dst)` pairs → learned `L4-Skills` [`OpenVLA-OFT` canonical skill] and novel recombinations → Non-Privileged RGB-Only Hand-Eye `L4-Tools`; zero depth, zero extrinsics)
     5. `l4_tools_rgbd` (Ablation reference: same `Fast-RUA-4B` → RGB-D `L4-Tools` on identical 150 episodes to quantify the exact non-privileged RGB-only vs. RGB-D gap)

---

## 2. Preregistered Directional Hypotheses

### Family 39: `PR38-A` Clean Vision-Driven Closed-Loop Causal Factorial (`m = 12`)
All `REL_680` contrasts pool the 3 seeds (`N = 2,040` paired items; seed-level $N=3$ paired $t$-tests reported alongside every row):
- `H-R38A-1`: `l4_tool_100sem` > `l1_coupled_0sem` on `REL_680` CV at `lr=3e-4` (high-plasticity visual-motor coupling erodes relational geometry).
- `H-R38A-2`: `l4_tool_100sem` > `l1_coupled_0sem` on `REL_680` ZS at `lr=3e-4`.
- `H-R38A-3`: `l2_ki_50sem` > `l1_coupled_50sem` on `REL_680` CV at `lr=3e-4` (isolating pure motor-gradient coupling at matched LR, head, and 50% JSON co-training).
- `H-R38A-4`: `l2_ki_50sem` > `l1_coupled_50sem` on `REL_680` ZS at `lr=3e-4`.
- `H-R38A-5`: `l4_tool_100sem` > `l1_coupled_0sem` on `REL_680` CV at `lr=1e-4` (testing whether vision-driven merger+LoRA coupling erodes cognition even at moderate LR).
- `H-R38A-6`: `l4_tool_100sem` > `l1_coupled_0sem` on `REL_680` ZS at `lr=1e-4`.
- `H-R38A-7`: `l2_ki_50sem` > `l1_coupled_50sem` on `REL_680` CV at `lr=1e-4`.
- `H-R38A-8`: `l2_ki_50sem` > `l1_coupled_50sem` on `REL_680` ZS at `lr=1e-4`.
- `H-R38A-9`: `l2_ki_50sem` vs. `Base Qwen3.5-4B` on `REL_680` CV at `lr=3e-4` (two-sided preservation / non-degradation diagnostic — verifies zero narrow-Yes/No collapse!).
- `H-R38A-10`: `l4_tool_100sem` vs. `Base Qwen3.5-4B` on `REL_680` CV at `lr=3e-4` (two-sided preservation diagnostic).
- `H-R38A-11`: Vision reliance gate (`real_RGB` vs. `blank_RGB` closed-loop SR across coupled motor arms, directional `real > blank`).
- `H-R38A-12`: Two-sided motor parity contrast: `l1_coupled_50sem` vs. `l2_ki_50sem` live closed-loop MuJoCo SR (pooled across both LRs, `N=150` eps/arm).

### Family 40: `PR38-B` Powered 12-Skill 3-Room Continual Isolation (`m = 6`)
- `H-R38B-1`: `L4-Skills (12×r8)` > `L3 Sequential (r96)` on same-12 SR (`N=180` paired eps, exact 12-task & 36-block permutation).
- `H-R38B-2`: `L4-Skills (12×r8)` > `L3 1× Replay (r96)` on same-12 SR (`N=180` paired eps, exact 12-task & 36-block permutation).
- `H-R38B-3`: `L4-Skills (12×r8)` > `L3 3× Replay (r96)` on same-12 SR (`N=180` paired eps, exact 12-task & 36-block permutation).
- `H-R38B-4`: `L4-Skills (12×r8)` > `L3 Sequential (r96)` on base-4 SR (`N=60` paired eps).
- `H-R38B-5`: `L4-Skills (12×r8)` > `L3 1× Replay (r96)` on base-4 SR (`N=60` paired eps).
- `H-R38B-6`: `L4-Skills (12×r8)` > `L3 3× Replay (r96)` on base-4 SR (`N=60` paired eps).

### Family 41: `PR38-C` Powered Non-Privileged RGB-Only `Hybrid L4` Decoupled Combination (`m = 6`)
- `H-R38C-1`: `L4-Tools-RGBOnly` (zero depth/extrinsics) > `Unblocked L3` on powered novel recombinations (`N=90` paired fresh-start eps).
- `H-R38C-2`: `Hybrid L4-RGBOnly` (zero depth/extrinsics) > `Unblocked L3` on powered novel recombinations (`N=90` paired fresh-start eps).
- `H-R38C-3`: `Hybrid L4-RGBOnly` > `Unblocked L3` on total unified compositional SR (`N=150` = 60 ID + 90 recomb).
- `H-R38C-4`: `Hybrid L4-RGBOnly` > standalone `L4-Tools-RGBOnly` on ID dexterous referring (`N=60` paired fresh-start eps — directly demonstrating the value of decoupled combination over tools alone!).
- `H-R38C-5`: `Hybrid L4-RGBOnly` > `L1 OpenVLA-OFT` on total unified compositional SR (`N=150`).
- `H-R38C-6`: Two-sided ablation contrast: `L4-Tools-RGBOnly` vs. `L4-Tools-RGBD` on novel recombinations (`N=90` — quantifying the exact non-privileged vs. RGB-D difference transparently).

## 3. Amendment & Honesty Commitment
Any bug fix or amendment required prior to valid output will be logged explicitly with timestamp and commit SHA-256 below; all null results, failed motor gates, unfavorable seed-level $p$-values, and non-privileged vs. RGB-D gaps will be reported verbatim in the manuscript and provenance ledger.

### Amendment #1 (2026-12-15, Pre-Output Startup Fixes — Zero `PR38-B` or `PR38-C` RGB-Only Outcomes Observed)
1. **`PR38-B` offline parquet cache fix:** Initial `PR38-B` training jobs failed immediately at data loading (`LocalEntryNotFoundError`) because `STUDY_SCENE1` (`73–76`) was not pre-cached in the offline LeRobot parquet mirror. Replaced `STUDY_SCENE1 (73–76)` with `LIVING_ROOM_SCENE6 (69–72)` and `58` with `59` (all 12 shared-room tasks across 3 distinct LIBERO-90 rooms — `LIVING_ROOM_SCENE3 [55,56,57,59]`, `KITCHEN_SCENE4 [24,25,26,27]`, `LIVING_ROOM_SCENE6 [69,70,71,72]` — verified 100% locally cached offline). Zero checkpoints or episodes existed prior to this fix.
2. **`PR38-C` calibration horizon fix:** Initial `l4_tools_rgbonly` / `l4_hybrid_rgbonly` jobs hit robosuite's default 1,000-step episode horizon during the 25-point hand-eye calibration sweep before running episode 0 (`ValueError: executing action in terminated episode`). Added a periodic `env.reset()` every 5 calibration points inside `calibrate_hand_eye_rgb`. Zero RGB-only test episodes existed prior to this fix.

### Amendment #2 (2026-12-15, Pre-Output Fix — Zero `PR38-C` JSON Outputs Observed)
1. **`PR38-C` `RECOMB_SPECS` iteration bug:** `revival_r33_b_rua_edge_control.RECOMB_SPECS` is a list of dicts (not a dict), causing `l4_tools_rgbd` to raise `AttributeError: 'list' object has no attribute 'items'` before writing any output JSON. Fixed the loop to iterate `for rspec in RECOMB_SPECS:` and invoke `_make_recomb_bddl(base_bddl, rspec, ...)` identically to `PR36-B1`, cancelled the 4 in-flight `PR38-C` jobs prior to any output file being written, and resubmitted all 5 `PR38-C` arms cleanly (reusing the already-written `hand_eye_calibration.json`: 20 points, 3.27 cm mean XY error).


