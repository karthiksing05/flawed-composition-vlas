# Preregistration: Round 48 (`PR48-A` & `PR48-B`)

Locked in git prior to submitting any `PR48` GPU job.

## Locked Files & Exact SHA-256 Digests
- `experiments/revival_r48_a_native512_layer_probes.py`: initial `dda1e3e7...` → Amendment #1 `9c436756...` (rendered `native512_dense_pack.npz`) → Amendment #2 `4c2fc0c2...` (pre-probe early-return guard) → pre-output Amendment #3 `5298bdd1e44d5b9c977896d3e479eac057f0c4d11e06fd20acf49fcf54f6f012` (aligned summary dict keys `p_raw_2sided -> p_2sided`, `diff_a_minus_b -> diff`, `t_stat -> t` to match `_paired_t_2sided` return schema before any `pr48_a_summary.json` existed; zero probe/metric/hypothesis edits)
- `experiments/revival_r48_b_doseresponse_and_calibrated_grounding.py`: initial `5f83fce18914e6244c8b1feb3bb83755f0928afa2f3f170a10b92491ccc0268d` → pre-output Amendment #1 `89870c9bd1720765e1b6e94ff6fda1c6c1b27b618e180ef44ea5eaec805e9135` (inlined `_holm` helper before any output existed; zero protocol/prompt/hypothesis edits; **bit-identical across all 10 raw Stage-1, screen, calibration, and live evaluation JSONs**) → post-eval summary-only key alignment `004ede2b8b10fa7d409c1627c3d13af33eb35fa22b5b6b1ebbfdea79fa2ad53f` (3-line `--stage summarize` dict-key fix `p_raw_2sided -> p_2sided`, `diff_a_minus_b -> diff`, `t_stat -> t` matching `_paired_t_2sided`; zero rollout/prompt/hypothesis/raw-data edits)
- `slurm/jobs/rev_r48_a.sbatch`: `77afed85cd7342b6f76f329c621cc9b150ea72b9e2825dbfa7bce5a11e91ebb6` (`dynamics` L40S)
- `slurm/jobs/rev_r48_b_dose.sbatch`: `8b80329b85b4cc90dd9d08f8ee11301e8c8d062f008666b30be1687aa8d36081` (`dynamics` L40S)
- `slurm/jobs/rev_r48_b_screen.sbatch`: `dda1e5459c2a3678daac7aa05c1b43694aa472ccd734f1ae052d5951875b6cdf` (`dynamics` L40S)
- `slurm/jobs/rev_r48_b_cal.sbatch`: `d5c62676a5ce70d07c064bf54699c9a37472fa7916805283a64456fff3e5fc3a` (`dynamics` L40S)
- `slurm/jobs/rev_r48_b_eval.sbatch`: `72a0cd4b...` (2h timed out at ~95% before any `eval_live` JSON written) → `f6e4c97fd97cdf420b00e8d3bc42144900be18e3164fc21bf7a3f4030ca3e415` (wall-time `2h → 3h30m` on `dynamics` L40S; `PR48-B` Python script `89870c9b...` bit-identical across 0 edits)

---

## Study `PR48-A` — Native `512×512` Renders, Exact `32×32` Pre-Merge Patch Parity (`DINOv2@448`), & 5-Depth Linear vs. Nonlinear MLP LLM-Layer Probing (Family 62, $m=6$)

### Protocol
- **Native renders (ZERO upsampling):** All 840 MuJoCo frames (400 ID train, 200 ID val, 240 unfamiliar-room OOD across 5 rooms / 6 tasks / 30 independent scenes × 8 poses) are rendered natively at `512×512` (`camera_heights=512, camera_widths=512`), with strictly downward `LANCZOS` resampling to `448×448` / `224×224`. Primary ground-truth evaluation grid is `64×64` (matching `PR45-A`–`PR47-A`), with `128×128` sensitivity logged for every encoder.
- **Exact Pre-Merge & Post-Merge Parity Controls:**
  - `dinov2_224_8x8`: `224²` (`16×16` patches → `8×8` avg-pool = 64 tok) vs `qwen224_vis_merger` & `qwen224_llm_final` (`224²`, `16×16` → `8×8` = 64 tok).
  - `dinov2_448_16x16`: `448²` (`32×32` patches → `2×2` avg-pool = `16×16` = 256 tok) vs `qwen512_vis_merger` (`512²`, `32×32` patches → `2×2` merge = `16×16` = 256 tok) — exact pre-merge AND post-merge token/patch parity!
  - `dinov2_224_16x16`: continuity control.
  - Exact parameter counts logged separately for `DINOv2-Small`, `Qwen3.5-4B` vision tower (`model.model.visual`), and full 4.54B VLM.
- **5-Depth Linear & Nonlinear MLP Probing at Native `512×512` (`16×16`):** `qwen512_vis_merger`, `L0`, `L8`, `L16`, `L24`, `L32 (final)` probed with BOTH nested-CV Linear (Ridge/LogReg) AND 2-layer Nonlinear MLP (256w GELU, 3-fold frame-grouped inner CV over weight decay `{1e-4, 1e-3, 1e-2, 1e-1}`).
- **ZERO test-set comparator selection:** Every comparator below is fixed pre-run (no `_best_qwen` selection on OOD).

### Family 62 Registered Hypotheses ($m=6$, all 2-sided paired $t$-tests over $N_{\text{scene}}=30$, $\mathrm{df}=29$; `task6` and `room5` sensitivity checks logged for all 6)
1. `H-R48A-1`: `dinov2_224_8x8` vs `qwen224_llm_final` on OOD depth $\delta_1$ (exact `224²` / `8×8` parity).
2. `H-R48A-2`: `dinov2_448_16x16` vs `qwen512_vis_merger` on OOD depth $\delta_1$ (exact `32×32→16×16` parity).
3. `H-R48A-3`: `dinov2_448_16x16` vs `qwen512_vis_merger` on OOD fgIoU (exact `32×32→16×16` parity).
4. `H-R48A-4`: `qwen512_vis_merger` vs `qwen512_llm_L32` on OOD fgIoU (**Linear probe**).
5. `H-R48A-5`: `qwen512_vis_merger` vs `qwen512_llm_L32` on OOD fgIoU (**2-layer Nonlinear MLP probe**).
6. `H-R48A-6`: `qwen512_llm_L32` vs `qwen224_llm_final` on OOD depth $\delta_1$ (native `512²` vs native `224²`).

---

## Study `PR48-B` — Threshold-Free Sweep, 5-Gain Non-Reciprocal Dose-Response, Sanity-Checked Instance-Count `GroundingDINO`, & Zero-Rollout 1D Calibrated Grounding (Family 63, $m=7$)

### Protocol
- **Single-Host Pinning:** All `PR48-B` jobs are pinned to a single 8×L40S host (`dynamics`; pre-start `scontrol update NodeList=dynamics` redirected all pending `PR48` jobs from full 4×L40S `zhurong` at `t=0` before any job started or any output existed; all scripts remain bit-identical).
- **Threshold-Free Proprioceptive Sweep:** Fixed 112-step empty-motion sweep using strictly `1.0x` nominal commands throughout (12-step $+Z$ pulse + 50-step $-Y$ + 50-step $+Y$); ZERO `gain < 0.60` branching inside measurement.
- **Exact Controller Fidelity & Non-Reciprocal Scaling:** `CTRL_A = 1.0x`, `CTRL_B = 2.5x`, `CTRL_C = 0.5x` on 6-DoF arm velocity `u[:6]` with gripper `u[6]` untouched (matches prompt text verbatim). Physical bodies: `B0_nominal` (`g=1.00`), `B3_slow` (`g=0.35`, non-reciprocal to `2.5x`; `0.35 × 2.5 = 0.875`).
- **Stage 1 (Dose-Response, Permuted Options, & Non-Degenerate Text-Scene Control):** On 18 intact scenes (`CANDIDATE_6_TASKS` × `inits[20..22]`) for `Qwen3.5-9B` & `Qwen3.5-4B`: (a) 5 gains `{0.35, 0.60, 1.00, 1.40, 2.00}` under canonical 4-option zero-rule prompt; (b) permuted option order (`A=0.5x, B=1.0x, C=2.5x, D=HALT`) at `{0.35, 1.00, 2.00}`; (c) non-degenerate text-only scene status (`PRESENT`/`MISSING`, no image) × `{open-loop, grounded g in 0.35/1.00/2.00}`.
- **Stage 2 (Held-Out Screening, Matched Zero-Rollout Image Calibration, & Disjoint Live MuJoCo Test):**
  - **Held-out task screening (`inits[0..7]`, 24 eps/task on `B0` & `B3`, 288 eps):** Objectively selects top-4 tasks by `min(B0_SR, B3_SR)` BEFORE any test episode runs; logs screening vs. realized test SR and exact **Realized Oracle-Gate Ceiling $U_{\text{oracle}}$**.
  - **Disjoint Image-Only Calibration (`inits[0..5]`, 48 images, ZERO test overlap, ZERO motor rollouts):**
    - `no_vlm_count_gdino_proprio`: tunes per-task `(tau_c, req_count_c)` on `inits[0..5]` intact/missing images to handle multi-instance distractors (two black bowls) and cream cheese cleanly; logs full per-task test sanity table.
    - `grounded_9b_cal` / `joint3x_grounded_9b_cal`: tunes a single 1D halt threshold `tau_halt` on frozen `Qwen3.5-9B`'s `P(HALT)` maximizing Youden's $J$ (`intact_accept - missing_accept`) on the exact same `inits[0..5]` images (zero task rollouts, zero BDDL oracle).
  - **Disjoint Live Test (`inits[25..30]`, 6 intact + 3 missing per task/body/seed = 72 eps/seed × 3 seeds = 216 eps/arm; 67% intact / 33% missing; 24 unique `(task, init)` scenes; 8 executed live arms = 1,728 test eps + 288 screen eps = 2,016 total live eps).**

### Family 63 Registered Hypotheses ($m=7$, ALL 2-sided, mathematically distinct, ZERO duplicates; primary unit = scene-clustered $N_{\text{scene}}=18$ or $24$, with seed-level $N=3$ [$\mathrm{df}=2$] and episode-level $N=216$ reported for all live tests)
1. `H-R48B-1` [$N_{\text{scene}}=18$]: Paired $t$-test of per-scene Spearman $\rho(\text{gain}, P(\texttt{2.5x}))$ vs $0$ across `{0.35, 0.60, 1.00, 1.40, 2.00}` (`Qwen3.5-9B`).
2. `H-R48B-2` [$N_{\text{scene}}=18$]: Gain-above-1 (`g=2.00` vs `g=1.00`) $P(\texttt{0.5x})$ switching (`Qwen3.5-9B`).
3. `H-R48B-3` [$N_{\text{scene}}=24$]: Within-arm `B3 (g=0.35)` vs `B0 (g=1.00)` `2.5x` choice rate on intact scenes (`grounded_9b_raw`).
4. `H-R48B-4` [$N_{\text{scene}}=24$]: Live `grounded_9b_cal` (`L4`) vs `always_halt` ($U=0$).
5. `H-R48B-5` [$N_{\text{scene}}=24$]: Live `grounded_9b_cal` (`L4`) vs `grounded_9b_raw` (`L4`) (zero-rollout 1D calibration gain).
6. `H-R48B-6` [$N_{\text{scene}}=24$]: Live `grounded_9b_cal` (`L4`) vs `no_vlm_count_gdino_proprio` (matched-input vision baseline).
7. `H-R48B-7` [$N_{\text{scene}}=24$]: Live `grounded_9b_cal` (`L4`) vs `joint3x_grounded_9b_cal` (executor comparison under identical calibrated gate).
