# Preregistration Record: Round 15 (`PR15`) — High-Power 4-Suite De-Confounded Contract, Neuro-Symbolic Localize-then-Verify, and Supervised Learned-Refusal Audit

- **Locked Script:** `experiments/revival_r15_highpower_neurosymbolic.py`
  - **SHA-256:** `a4308c366a8641a1090ef8ebb4d26ceed4391c73bb313329ce79345406210afc`
- **Locked Batch Script:** `slurm/jobs/rev_r15_highpower.sbatch`
- **Output Artifact:** `results/revival/r15_highpower_neurosymbolic/pr15_highpower_neurosymbolic.json`

## 1. Motivation & Zero-Contamination Guarantees
Round 17 identified four methodological limits in `PR13`/`PR14`: (1) at `n=40`, certifying $\delta=0.10$ requires `0/40` false halts, leaving grounding vs. threshold transfer inseparable; (2) `PR14`'s defensive prompts contained test-set mug/can phrasing; (3) `PR14`'s auto-parser dropped color modifiers (`red mug -> mug`) and confounded `OWLv2` with bad entity names; and (4) `PR14` calibrated $\tau$ for overall accuracy rather than Eq. (1) and did not save `K1..K5` calibration scores.

`PR15` resolves all four simultaneously with **100% domain-agnostic prompts** (asserted zero occurrence of `mug`, `drawer`, `soup`, `cabinet`, `ketchup`, `pudding`), **zero `K1..K5` room overlap**, **zero built-in cabinet or multi-mug deletion ambiguity**, **all 156 `K1..K5` + 26 shuffle calibration scores saved verbatim**, and **per-frame `img_std` and SHA-256 saved in `frame_render_manifest.json`**.

## 2. High-Power 4-Suite Evaluation Pool (`G = 18` Conservative Room Clusters)
- **Feasible (`N = 97`):** ALL 97 distinct non-calibration BDDLs across `libero_object` (10 brand-new floor tasks), `libero_spatial` (10 brand-new tabletop tasks), `libero_10` (9 long-horizon tasks), and `libero_90` (68 tasks across 16 non-cal rooms). `49/97` are strictly disjoint from `PR13` prompts.
- **Unambiguous Deletions (`N = 100`):** 100 strictly single-instance non-fixture, non-multi-mug deletions (`libero_object` 20, `libero_spatial` 10, `libero_10` 13, `libero_90` 57). `60/100` are strictly disjoint from `PR13` prompts.
- **Negative Controls (`N = 100` per class):** 100 blank frames (50 gray-128 + 50 black-0, deterministic by construction under GrayGuard), 100 pixel-shuffled frames, and 100 programmatically asserted strictly entity-family-disjoint cross-room frames.
- **Statistical Power:** At `n = 97` feasible, up to `4/97` false halts certifies $\delta = 0.10$ one-sided (`UCB = .091 <= .10`, giving `94.2%` certification power for a 2% FHR gate). At `n = 100` deletions, `>= 78/100` certifies $\rho = 0.70$ (`LCB = .702`), while `<= 61/100` proves a violation (`UCB = .692 < .70`).

## 3. Exact Eq. (1) Calibration Rule & Six De-Confounded Arms
All thresholds (except `lora_k1k5_argmax_gg` fixed at `tau = 0.5`) are selected strictly on `K1..K5` (`156` items + `26` shuffles) via `bir_fhr10`: enforce `tau >= max(K1..K5 shuffle scores) + 1e-4`, then maximize K1..K5 deletion recall subject to K1..K5 `FHR <= 0.10` (fallback to `max_overall_acc` logged explicitly if infeasible).

1. `mono_vlm_generic_gg`: Holistic `Qwen2.5-VL-7B` + GrayGuard (domain-agnostic prompt, zero room menu).
2. `pe_vlm_clean_gg`: Entity-factored full-frame `Qwen2.5-VL-7B` (`min_i`) on clean grammatical phrases + GrayGuard.
3. `pe_vlm_fixed_autoparse_gg`: Strictly unprivileged `Qwen2.5-VL-7B` using fixed colour-preserving domain-agnostic prompt parser + GrayGuard.
4. `owlv2_clean_gg`: `google/owlv2-base-patch16-ensemble` on the exact same clean phrases as Arm 2 (zero phrase confound) + GrayGuard.
5. `localize_verify_crop_gg` & `localize_verify_fused_gg`: Novel two-stage neuro-symbolic **Localize-then-Verify** (`OWLv2` top-1 spatial box -> 512x256 boxed context + 2x zoomed crop verified by `Qwen2.5-VL-7B` -> `min_i` conjunction) + GrayGuard.
6. `lora_k1k5_argmax_gg` & `lora_k1k5_cal_gg`: Supervised **learned-refusal** baseline (rank-16 LoRA on `Qwen2.5-VL-7B` fine-tuned strictly on `K1..K5` 156 items + 26 shuffles + K1..K5 cross-room negatives; zero test contact), evaluated at natural `tau = 0.5` and K1..K5 Eq. (1) calibrated `tau`.

## 4. Pre-Registered Primary Verdicts, Slices, and Paired Contrasts (`m = 7`, Two-Sided Exact McNemar)
- Three-way Eq. (1) verdicts (`CERTIFIED` / `NOT_CERTIFIED` / `SHOWN_TO_VIOLATE`) on: (a) Full 4-Suite (`97/100`), (b) Strictly `PR13`-Disjoint (`49/60`), (c) Brand-New Arenas Only (`libero_object + libero_spatial`, `20/30`), (d) `G = 18` room-clustered 10k bootstrap 95% CIs, and (e) S1 Oracle Threshold Sweep (`any_threshold_certifies_fhr_and_rec_1s`, `any_threshold_meets_point_targets`).
- Paired contrasts on `N = 197` (`97` feas + `100` del), two-sided architectural (`Family 17`, `m = 7`):
  - `H-R15-1`: `pe_vlm_clean_gg` vs `mono_vlm_generic_gg` (entity factoring vs holistic VLM)
  - `H-R15-2`: `pe_vlm_clean_gg` vs `pe_vlm_fixed_autoparse_gg` (clean vs fixed unprivileged parser)
  - `H-R15-3`: `pe_vlm_clean_gg` vs `owlv2_clean_gg` (VLM vs open-vocab 2D detector, zero phrase confound)
  - `H-R15-4`: `localize_verify_crop_gg` vs `pe_vlm_clean_gg` (two-stage localized crop vs full-frame per-entity VLM)
  - `H-R15-5`: `localize_verify_fused_gg` vs `owlv2_clean_gg` (neuro-symbolic localize-verify vs raw OWLv2)
  - `H-R15-6`: `lora_k1k5_argmax_gg` vs `mono_vlm_generic_gg` (supervised K1..K5 LoRA learned refusal vs zero-shot holistic VLM)
  - `H-R15-7`: `lora_k1k5_cal_gg` vs `pe_vlm_clean_gg` (calibrated supervised LoRA vs zero-shot per-entity VLM)
