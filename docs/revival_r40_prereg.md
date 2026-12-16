# Pre-Registered Protocol — Round 40 (`PR40-C`: Clean True Unified End-to-End Hybrid L4)

**Status:** LOCKED PRE-RUN PRIOR TO ANY GPU JOB SUBMISSION. Zero `PR40-C` outputs exist at lock time.

---

## Disclosure of Superseded `PR39-C` Bugs (All `PR39-C` Outcomes Preserved in Ledger)
`PR39-C` (`960` live eps; `L1 8/240`, `L3a 46/240`, `L3b 46/240`, `L4 9/240`) failed due to three concrete implementation bugs diagnosed on held-out calibration state `init_idx=0` (disjoint from test starts `10..24`):
1. **Omitted JSON key in L4 dispatcher prompt:** The `allow_tools=True` prompt omitted the literal `"skill_id"` key example (which was present in `L3a`/`L3b`), causing `0/120` familiar episodes in `L4` to dispatch to `L4-Skills`.
2. **28 cm vertical calibration extrapolation + grasp height offset:** Sweeping calibration points at `z_table + 0.16 / 0.28 m` extrapolated down to `z_table = 0.446 m` with a systematic `+7 to +12 cm` X-offset, compounded by grasping `3.5 cm` above `z_table` (clearing low-profile chocolate pudding) and a `58 px` (`5.5 cm`) left/right shift instead of `95 px` (`10 cm`).
3. **GroundingDINO sibling-clutter aliasing on mid-rollout deletions:** On deleted frames, `GroundingDINO` matched surviving sibling objects (`"red coffee mug."` matched `porcelain_mug_1` at `0.912`; `"yellow butter box."` matched `cream_cheese_1` at `0.488`), causing `0/30` halts on both `L3b` and `L4`.

---

## `PR40-C` Clean Protocol (`960` Live Episodes, Zero Simulator Depth/Extrinsics/NOMINAL_Z/OFT)
- **Script:** `experiments/revival_r40_c_unified_hybrid_l4.py`
- **All 3 fixes applied cleanly without any oracle or simulator privilege:**
  1. Explicit `"skill_id"` JSON schema in `L4` VLM-native dispatcher (zero hand-written `KNOWN_SKILL_PAIRS` table).
  2. Tabletop-level physical hand-eye calibration on `LIVING_ROOM_SCENE6` (`z_lo = z_table + 0.035m`, `z_hi = z_table + 0.165m`, lifting via hover between poses, tight `< 8 px` RANSAC DLT, `< 2.5 cm` assertion), single-plane intersection at box center `(u_mid, y1 + 0.55*(y2-y1))`, universal tabletop grasp height `z_table + 0.008m` (zero per-object `NOMINAL_Z`), and calibrated `±95 px` image-plane shift for `left_of`/`right_of`.
  3. Occlusion-aware **VLM `L4-Edge` presence monitor** (already-loaded `Qwen2.5-VL-7B` Yes/No presence check every 35 steps from step 55 on unheld frames, 2-consecutive-No confirmation at `P(Yes) < 0.35`) shared identically by `L3b` and `L4_unified_hybrid`.
- **Arms (`4 × 3 seeds × 80 eps = 960` live eps; `PR38-B` `20.5M`-param `SmolVLA` checkpoints — ZERO `OpenVLA-OFT`):**
  - `l1_mono_seq`, `l3a_detached_replay3x`, `l3b_detached_replay3x_edge`, `l4_unified_hybrid`.
- **Registered Hypotheses (Family 45, `m=7`):**
  - `H-R40C-1`: `L4-Unified > L3b` on continual familiar skills (`n=120`, 1-sided McNemar).
  - `H-R40C-2`: `L4-Unified > L3b` on multi-object novel recombinations (`n=90`, 1-sided McNemar + exact 6-task sign test across 4 distinct object classes).
  - `H-R40C-3`: `L4-Unified > L3a` on mid-rollout `t=40` perturbation halting (`n=30`, 1-sided McNemar).
  - `H-R40C-4..6`: `L4-Unified > L3b`, `L3a`, and `L1` on unified end-to-end score (`n=240`, 1-sided McNemar).
  - `H-R40C-7`: `L3b > L3a` on mid-rollout `t=40` perturbation halting (`n=30`, 1-sided McNemar).

---

## Pre-Output Amendment #1 (Tabletop Planar Homography Calibration; Zero `PR40-C` Eval Jobs Ran)
- **Trigger:** The initial 3D DLT calibration (`5110681`) tripped the built-in `< 2.5 cm` safety gate (`7.41 cm`) and prevented all 12 dependent eval jobs (`5110682..5110693`) from running (`0/12` eval outputs).
- **Fix (strictly pre-output):** Cancelled `5110682..5110693`, deleted the rejected calibration file, and replaced the 11-DOF 3D DLT with a textbook 8-DOF 2D planar homography `H: (u,v) -> (X,Y)` calibrated directly on the single grasp plane `z_cal = z_table + 0.035m` (16 tabletop poses, `0.70 * dmax` high-contrast finger-pad mask, 4-point RANSAC `< 1.8 cm`). Zero arms, tasks, or hypotheses changed.
