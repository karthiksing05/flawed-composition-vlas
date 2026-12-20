# Preregistration: Round 49 (`PR49-A` & `PR49-B`)

Locked in git prior to submitting any `PR49` GPU job.

## Locked Files & Exact SHA-256 Digests
- `experiments/revival_r49_a_native512_residual_probes.py`: initial `4d57c1b6...` → Pre-Output Amendment #1 `eda62aa9...` (`ROOM_BY_TID`) → Pre-Probe Amendment #2 `f431f2ec60fb8feabf47970fec55668ad8d38b6de7f8c514ea78eebd103174c3` (used `_resolve_dinov2_small()` from `revival_r44_a_embodied_vision_probes` after job `5158031` printed only the image-free baseline line before failing on DINOv2-Small cache lookup; zero encoder probe metrics or JSONs existed)
- `experiments/revival_r49_b_crn_latinsquare_typed_grounding.py`: initial `c4de0205...` → Pre-Output Amendment #1 `07cd4fd7...` (`measure_threshold_free_envelope_48`) → Pre-Output Amendment #2 `a074a8280a5dd154f4221e01ce7b061dead8869b8199ae415404acaa6e3129cc` (`LETTER_BY_TASK[("libero_90", tid)]` tuple key after `t=5s` `KeyError: 24`; zero `PR49-B` outputs existed)
- `slurm/jobs/rev_r49_a.sbatch`: `749fcf093b39116a98b73fa4008e950ca923516d093e35a45ab831b2d9636d43` (`grom` L40S)
- `slurm/jobs/rev_r49_b_dose.sbatch`: `7c2344e405dc3a3fd576f1d088a4bb2f9d234f200ec840fcebc0d79b12c620cb` (`zhurong` L40S)
- `slurm/jobs/rev_r49_b_screen.sbatch`: `77b6731aac0cc24f174244afffbc69623be778f7ddcd8521c4b45be894ac7eaa` (`zhurong` L40S)
- `slurm/jobs/rev_r49_b_cal.sbatch`: `bae23fdd3594b37b493511ad3a280b484b9c9d25c7751f4443090c75252ec0c4` (`zhurong` L40S)
- `slurm/jobs/rev_r49_b_eval.sbatch`: `3483c9abe404b32e1673fedde171d8f86fa00f8b25f46ebf945e6d8129890d13` (`zhurong` L40S)

---

## Study `PR49-A` — Native `512×512` Strictly-Downward Multi-Layer Spatial Geometry Probes with Vision-Tower Parameter Parity (`DINOv2-Large`), Warm-Started Residual MLP, Image-Free Spatial Priors, & Registered Depth Peak / TOST (Family 64, $m=6$)

### Protocol
- **Zero upsampling anywhere:** Reuses the native `512×512` MuJoCo pack (`results/revival/r48_a_native512_layer_probes/native512_dense_pack.npz`, 840 frames: 400 ID train = 50 scenes × 8 poses, 200 ID val = 25 scenes × 8 poses, 240 OOD = 30 scenes × 8 poses across 5 rooms / 6 tasks). `Qwen` low-res arm receives strictly downward `512 → 256²` (exact `16×16` patches → `8×8` merged tokens, zero processor upsampling), cleanly labeled `qwen256_*`; `DINOv2-Small` (22.1M) and `DINOv2-Large` (304.4M, exact vision-tower parameter parity vs `Qwen`'s 333.5M vision tower) receive downward `512 → 224²` / `448²`.
- **Four distinct LLM depths + upstream merger:** `qwen512_vis_merger` plus `L8`, `L16`, `L24`, `L32` (duplicate `L0` omitted).
- **Unleaked scene-grouped inner CV & warm-started Residual 2-Layer MLP:** All 8 poses of each training scene (`scene_id = frame_idx // 8`) stay in the same fold across 3-fold inner CV for both Linear (Ridge/L-BFGS LogReg) and Residual 2-Layer MLP (`y = Linear_skip(x) + MLP_256w_GELU(x)`, with `Linear_skip` initialized from the fold's linear solution and MLP output layer zero-initialized so the nonlinear probe cannot underfit its linear subspace).
- **Image-free spatial prior baselines:** Per-pixel training-set mean log-depth and per-pixel training-set foreground mask probability (threshold tuned on ID val) evaluated on OOD.
- **Consistent estimators & Holm-corrected sensitivity:** Both pooled-pixel and scene-mean metrics reported explicitly; `task6` ($N=6$) and `room5` ($N=5$) aggregate scene-pooled metrics consistently and are Holm-corrected ($m=6$). Exact `max |64² - 128²|` discrepancy logged across all arms.

### Family 64 Registered Hypotheses ($m=6$, all 2-sided, $N_{\text{scene}}=30$, plus Holm-corrected `task6` and `room5`)
1. `H-R49A-1`: `qwen512_vis_merger` vs `qwen512_llm_L32` OOD fgIoU (**Linear**).
2. `H-R49A-2`: `qwen512_vis_merger` vs `qwen512_llm_L32` OOD fgIoU (**Residual 2-Layer MLP**).
3. `H-R49A-3`: `qwen512_llm_L8` vs `qwen512_vis_merger` OOD depth $\delta_1$ (**Linear**, ascending leg of mid-layer depth peak).
4. `H-R49A-4`: `qwen512_llm_L8` vs `qwen512_llm_L32` OOD depth $\delta_1$ (**Linear**, descending leg of mid-layer depth peak).
5. `H-R49A-5`: `dinov2_small_448_16x16` vs `qwen512_vis_merger` OOD fgIoU (**Linear**, 2-sided + registered $\pm 5$-pt TOST equivalence).
6. `H-R49A-6`: `dinov2_large_448_16x16` (304M) vs `qwen512_vis_merger` (333.5M) OOD fgIoU (**Residual 2-Layer MLP**, vision-tower parameter parity).

---

## Study `PR49-B` — Full 3-Order Cyclic Latin-Square Dissection & Deterministic Common-Random-Numbers (CRN) Typed Physical Interface Grounding Across Two VLM Families (Family 65, $m=8$)

### Protocol
- **Single-Host Pinning:** All `PR49-B` stages run strictly on a single 4×L40S host (`zhurong`).
- **Stage 1 (Full 3-Order Cyclic Latin-Square × 3 Interface Regimes × 2 Modalities × 2 VLM Families + 4B):**
  - Evaluates ALL **12 independent LIBERO-90 tasks** (`SAME_ROOM_12_TASKS`, 1 unique scene/command at `init_idx=10` per task → $N_{\text{task}}=12$ independent units, zero duplicate text prompts) across 5 gains `{0.35, 0.60, 1.00, 1.40, 2.00}` with physically on-manifold reach (`50.1 × min(1, g)` cm) and ALL 3 cyclic option orders (`O0: 1.0/2.5/0.5`, `O1: 0.5/1.0/2.5`, `O2: 2.5/0.5/1.0`, `D: HALT`) in BOTH Image and Text-Only modes across `Qwen3.5-9B`, `Qwen2.5-VL-7B`, and `Qwen3.5-4B`.
  - Three zero-rollout, zero-threshold interface regimes: (1) `raw_zero_rule` (raw gain + scalings), (2) `rule_stated` (raw gain + 1-sentence physics composition law `g_eff = gain * scale`), (3) `typed_contract` ($\mathcal{C}_\phi^{\text{kin}}$: body layer computes predicted effective speed `g_eff = gain * scale` per candidate).
- **Stage 2 (Zero-Leakage, Deterministic CRN Live MuJoCo Evaluation):**
  - **Brand-new seeds `{101, 112, 123}`** (never used in `PR44-B`–`PR48-B`); **all 12 tasks** screened objectively on `inits[0..7]` (`576` rollouts → top-4 by `min(B0_SR, B3_SR)`).
  - **Strictly equal 1-scalar global calibration** on `inits[0..5]` images (48 images; all per-image scores and `P(HALT)` saved raw for exact re-derivation): both `no_vlm_gdino_global_proprio` and all calibrated VLM arms tune 1 global scalar maximizing Youden's $J$ (asymmetric per-task GDINO also logged separately as reference).
  - **Strictly virgin test starts `inits[10..15]`** (never touched in `PR43-A`–`PR48-B`): 4 tasks × 2 bodies × (6 intact + 3 missing) × 3 seeds = 216 evaluated episodes/arm across 10 executed live arms (`no_vlm_always_a`, `no_vlm_proprio_switch`, `no_vlm_gdino_global_proprio`, `joint3x_raw`, `open_loop_9b`, `img_ablated_typed_9b`, `raw_9b_global_cal`, `typed_9b_global_cal`, `typed_9b_global_cal_joint3x`, `typed_qwen25_7b_global_cal`) + analytical `always_halt` and `no_vlm_random_halt_matched`.
  - **Deterministic CRN + Hook Reset:** Every episode passes `meta/episode_start=True`, deterministic `meta/seed_base`, and `meta/branch_at=999999` to `serve.py`, resetting hooks and eliminating cross-arm noise flips (explicitly auditing `Always-A` vs `Proprio-Switch` agreement on `B0_intact`!).
  - **Transparent accounting:** Total evaluated episodes and actual executed motor rollouts (excluding HALTs) reported separately, alongside $U(c) = \mathrm{SR} - c \cdot \mathrm{FailActRate}$ for $c \in \{0.5, 1.0, 2.0\}$ and exact unique CRN $U_{\text{oracle}}$.

### Family 65 Registered Hypotheses ($m=8$, ALL 2-sided, exact paired $t$ & sign-flip permutation)
1. `H-R49B-1` [$N_{\text{task}}=12$, Stage 1 Image, `Qwen3.5-9B`]: Latin-square-debiased inverse-control accuracy (`typed_contract` vs `raw_zero_rule`).
2. `H-R49B-2` [$N_{\text{task}}=12$, Stage 1 Image, `Qwen3.5-9B`]: Latin-square-debiased inverse-control accuracy (`rule_stated` vs `raw_zero_rule`).
3. `H-R49B-3` [$N_{\text{task}}=12$, Stage 1 Image, `Qwen2.5-VL-7B`]: Cross-family replication of `typed_contract` vs `raw_zero_rule`.
4. `H-R49B-4` [$N_{\text{task}}=12$, Stage 1 Image, `Qwen3.5-9B`]: Off-nominal `letter B` selection rate under `raw_zero_rule` across all 3 orders vs $1/3$ uniform chance.
5. `H-R49B-5` [$N_{\text{scene}}=24$, Stage 2 Live CRN]: `typed_9b_global_cal` (`L4`) vs `raw_9b_global_cal` (`L4`) live utility $U$.
6. `H-R49B-6` [$N_{\text{scene}}=24$, Stage 2 Live CRN]: `typed_9b_global_cal` (`L4`) vs `open_loop_9b` (`L4`) live utility $U$.
7. `H-R49B-7` [$N_{\text{scene}}=24$, Stage 2 Live CRN]: `typed_9b_global_cal` (`L4`) vs `no_vlm_gdino_global_proprio` (equal 1-scalar calibration budget).
8. `H-R49B-8` [$N_{\text{scene}}=24$, Stage 2 Live CRN]: `typed_9b_global_cal` (`L4`) vs `typed_9b_global_cal_joint3x` (`Joint-3×`).
