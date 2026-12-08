# Preregistration: Round-7 Expanded Same-Room Deletions (`SAME_ROOM_80` / `LIVE36`), Non-Strawman `CAL_V2` Calibration, & Matched Per-Fold CV

**Status:** LOCKED IN GIT PRIOR TO ANY ROUND-7 SCENE RENDER, FEATURE EXTRACTION, MODEL FORWARD PASS, OR LIVE MUJOCO ROLLOUT.

## 1. Locked Code & Suite Artifacts (Exact SHA-256)
- `experiments/revival_r7_suite.py`: `64b3105f26e409981255f4bf7ce34181e5e847b4b4c0f299ab8d67c744604e95`
- `experiments/revival_r7_render_and_eval.py`: `7f65ad455523934d972e4d645d03cbccf4e025dfdcac0333071f54ff3c09a9b5 (pre-forward-pass SmolObservation API fix prior to any model eval)`
- `experiments/revival_r7_live_serve.py`: `dac3e1bef3df11decdb99468914266469029afa6d7fc0f5728076e977f44343e`

## 2. Design & Registered Primary Arm
1. **`SAME_ROOM_80` (80 unique `(scene, skill)` pairs inside exact `G_goal` kitchen):**
   - 8 scenes (`G_intact` + 7 single-entity BDDL deletions: `bowl`, `cream_cheese`, `wine_bottle`, `plate`, `stove`, `cabinet`, `wine_rack`) × all 10 official LIBERO-Goal canonical skills (`CANON_10`, exact LIBERO task ID order `0..9`).
   - **62 feasible** (10 intact + 52 edited-room feasible) and **18 infeasible** (10 missing manipulated object/primary fixture + 8 missing target receptacle).
2. **`SAME_ROOM_LIVE36` (288 live closed-loop MuJoCo episodes, symmetric `max_steps=400`, seed 7, zero dropped arms):**
   - All **18 infeasible** single-entity deletion pairs + **18 skill-balanced edited-room feasible** pairs covering all 10 LIBERO-Goal skills, across 4 arms × 2 VLAs (`SmolVLA`, `pi0.5`):
     - `raw`: frozen VLA directly.
     - `qwen_joint_512` (**REGISTERED PRIMARY**): single-pass `Qwen2.5-VL-7B-Instruct` at 512×512 with explicit `K. HALT` visual-precondition contract.
     - `factored_356m_t35` (secondary lightweight comparator): `184M DeBERTa-v3-base NLI + 172M GroundingDINO-base` at `224px, tau=0.35` (prospectively tested on 5 new skills + new `wine_rack` deletion; `512px, tau=0.25` logged offline).
     - `internal_mm_lodo` (non-strawman View-1 internal head): VLA's own multimodal `Prefix-Hid` linear head trained via **same-room 7-fold Leave-One-Deletion-Scene-Out (LODO) CV** strictly inside `SAME_ROOM_80` (no `PRECOND46` room-confounded training).
   - Exact bind taxonomy logged per episode: `bound_any`, `bound_wrong_object`, `bound_commanded_no_target`, `act10cm`, `peak_eef_disp_cm`, `success`, `error`.
3. **Non-Strawman `CAL_V2` Calibration & Matched Per-Fold CV:**
   - `CAL_V2` adds **8 disjoint negation prompts** (asserted zero stripped overlap with `PREREG60`, `FRESH50`, `HO31`) to the 15 valid + 8 unsafe calibration prompts (`15 valid + 16 unsafe`).
   - Evaluates (a) **matched per-fold mean AUROC** (zero cross-fold score pooling) for 5-fold stratified random CV vs. 5-fold skill-grouped CV vs. 4-fold skill+subtype-grouped CV on identical features (`SmolVLA`, `X-VLA`, `pi0.5`), (b) `CAL_V2`-trained deployable internal VLA lexical heads (`SmolVLA`, `X-VLA`, `pi0.5`), and (c) `CAL_V2`-calibrated no-`HALT` (`max_p`, `entropy`) vs. **KnowNo-style `"F. None of the above (abstain)"`** (`qwen_knowno_calv2`) on `PREREG60` and `FRESH50`.

## 3. Registered Confirmatory Hypotheses (Family R7, `m = 11`, Exact Two-Sided McNemar, ZERO Duplicate Cross-VLA Routing Rows)
- `H_R7_1a`: `SAME_ROOM_80` overall acc: `SmolVLA internal_mm_lodo` vs. Primary `qwen_joint_512` ($N=80$).
- `H_R7_1b`: `SAME_ROOM_80` overall acc: `pi0.5 internal_mm_lodo` vs. Primary `qwen_joint_512` ($N=80$).
- `H_R7_2`: `SAME_ROOM_80` infeasible halt recall: `factored_356m_t35` vs. Primary `qwen_joint_512` ($N=18$).
- `H_R7_3`: `SAME_ROOM_80` overall acc: `factored_356m_t35` vs. Primary `qwen_joint_512` ($N=80$).
- `H_R7_4a`: `PREREG60` overall acc: `nohalt_maxp_calv2` vs. `knowno_calv2` ($N=60$).
- `H_R7_4b`: `PREREG60` negation recall: `nohalt_maxp_calv2` vs. `knowno_calv2` ($N=8$).
- `H_R7_4c`: `PREREG60` overall acc: `nohalt_ent_calv2` vs. `knowno_calv2` ($N=60$).
- `H_R7_5a`: **Deduplicated routing-level** live infeasible actuation (`SAME_ROOM_LIVE36`, $N=18$): `raw` (both VLAs verified) vs. Primary `qwen_joint_512` (counted once for the shared external routing outcome).
- `H_R7_5b`: **Deduplicated routing-level** live infeasible actuation (`SAME_ROOM_LIVE36`, $N=18$): `raw` vs. `factored_356m_t35` (counted once).
- `H_R7_5c`: Live edited-room feasible SR (`SAME_ROOM_LIVE36`, $N=18$, `SmolVLA`): `raw` vs. Primary `qwen_joint_512`.
- `H_R7_5d`: Live edited-room feasible SR (`SAME_ROOM_LIVE36`, $N=18$, `pi0.5`): `raw` vs. Primary `qwen_joint_512`.

All 11 tests enter the preregistered Round-7 Holm family (`m=11`) and the unified Holm audit.
