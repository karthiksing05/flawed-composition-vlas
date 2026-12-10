# Preregistration PR21: Unmirrored Visual Gate Audit (`PR15` + Multi-Model + `FRESH_100`), Phrase-Fix Sensitivity, Working Parser Controls, True Pixel-Shuffle Controls, and MuJoCo Visibility Audit

**Lock Status:** Committed to `origin/main` BEFORE submitting any GPU job or running any model forward pass.
- **Script:** `experiments/revival_r21_unmirrored_audit.py`
  - SHA-256: `fbceb9b73106e4a860031413225394858c214406053e21e821e6630e00f4f27d`
- **Batch Scripts:**
  - `slurm/jobs/rev_r21_a.sbatch` — SHA-256: `b2f57da13a58c0a5e32f0d6ab9e14d4cce0f488e7cbfea2fa88117eb8287fe84`
  - `slurm/jobs/rev_r21_b.sbatch` — SHA-256: `97c1744271adc7319bba779224e52e255c22f539dd3b5a3dd9600ba3ddfa7042`

---

## 1. Scientific Motivation & Exact Fixes Tested

Prior visual gate audits (`PR11`–`PR15`, `PR17`–`PR20`) passed `obs["agentview_image"][::-1, ::-1]` (the training convention of `pi0.5`, which is vertically unflipped and **left-right mirrored**) to Qwen2.5-VL-7B, OWLv2, and CLIP-H. In addition, `PR15` mapped `yellow_book` to `"a yellow book"` on three beige-grey `STUDY_SCENE4` books (`F94–F96`), and `PR20B` replaced `PR15`'s working verbatim-modifier parser with an `"a"/"an"` parser that degenerated on ~half of `FRESH_100` prompts while using 16×16 block-shuffle instead of pixel-shuffle negatives and hiding calibration fallbacks.

`PR21` resolves all six issues simultaneously in a single locked re-evaluation on the exact saved frames (leaving all live `pi0.5` rollouts and `PR16` untouched, as `pi0.5` expects `[::-1, ::-1]`):

1. **Unmirrored Images (`ImageOps.mirror`, asserted `max_diff == 0` vs. robosuite `cu512`):** Applied identically to ALL `K1..K5` calibration frames (`156` items), ALL `PR15` frames (`197` scenes + `100` cross-room), and ALL `FRESH_100` frames (`200` scenes). Supervised `K1..K5 LoRA` (rank-16, 3 epochs, lr `1e-4`, seed 7, 208 `K1..K5` examples) is retrained from scratch on unmirrored `K1..K5` images.
2. **Phrase Fix + Sensitivity Decomposition (`yellow_book -> "a book"`):** Primary clean-phrase arms query `"a book"` for `yellow_book` on `PR15` (`F94–F96`) and `FRESH_100` (`15/100` rooms), while parallel sensitivity arms (`*_origbook_gg`) retain `"a yellow book"` to isolate unmirroring alone vs. unmirroring + phrase fix.
3. **True Pixel-Shuffle Negative Controls:** Exact per-pixel permutation (matching `PR15`) on all `K1..K5` (`26`) and test (`100`) shuffle controls.
4. **Strict Dual Calibration Disclosure (Zero Silent Fallbacks):** Every arm is calibrated strictly on unmirrored `K1..K5` under BOTH `bir_fhr10` (`FHR_cal <= 11/110`) and `cp_ucb10` (`UCB_95(FHR_cal, 110) <= .10`, i.e., `<= 5/110`), explicitly recording `constraint_met: True/False`, `cal_rule`, `cal_fhr_k`, and `cal_fhr_ucb95` (never concealing fallback to max-accuracy).
5. **Working Unprivileged Parser + Exact-Template Controls on `FRESH_100`:** Evaluates unmirrored `FRESH_100` with BOTH exact template phrases (zero LLM parser error) and `PR15`'s working verbatim-modifier parser (`ENTITY_PARSE_V2_SYSTEM`), logging strict both-objects-named parse accuracy `/100`.
6. **Deterministic MuJoCo Visibility Audit (`SegmentationRenderEnv`):** Computes exact cluttered vs. solo unoccluded pixel counts (`256x256`) for both target and anchor across all 100 `FRESH_100` feasible scenes, defining the preregistered visibility-verified slice (`vis_ratio >= 0.40` and `cluttered_px >= 40` for both target and anchor), plus 5-arena and 24-object cluster breakdowns.

---

## 2. Experimental Arms

### Part A (`--part a`, Unmirrored `PR15` 197 items + 300 controls)
- 7 `PR15` base gates (8 rows + 3 `origbook` sensitivity rows): `u_mono_vlm_generic_gg`, `u_pe_vlm_clean_gg`, `u_pe_vlm_fixed_autoparse_gg`, `u_owlv2_clean_gg`, `u_localize_verify_crop_gg`, `u_localize_verify_fused_gg`, `u_lora_k1k5_argmax_gg`, `u_lora_k1k5_cal_gg` (retrained on unmirrored K1–K5).
- 7 unmirrored multi-model contrastive / ablation arms: `u_cliph_contrastive_gg` (single-model crop contrastive), `u_3m_marginal_max_gg`, `u_3m_contrastive_max_gg`, `u_3m_contrastive_bip_gg`, `u_trimodal_samebox_gg`, `u_unpriv_3m_max_pr15parser_gg`, `u_unpriv_3m_bip_pr15parser_gg`.
- Outputs saved to `results/revival/r21_unmirrored_audit/pr21a_unmirrored_pr15_multimodel.json` (including all 4-distractor lists, 42-distinct-pair recall & exact pair-level Fisher sibling tests, full 3-clause oracle sweeps, and 1,000-resample 42-pair paired AUROC bootstrap 95% CIs).

### Part B (`--part b_vis` + `--part b`, Unmirrored `FRESH_100` 200 items + 300 controls)
- Stage 1 (`--part b_vis`): MuJoCo visibility audit -> `results/revival/r21_unmirrored_audit/fresh100_visibility_audit.json`.
- Stage 2 (`--part b`): 7 arms: `f100_u_pe_exact_bookfix_gg`, `f100_u_pe_exact_origbook_gg`, `f100_u_pe_pr15parser_gg`, `f100_u_3m_cont_max_exact_gg`, `f100_u_3m_cont_bip_exact_gg`, `f100_u_3m_cont_max_pr15parser_gg`, `f100_u_3m_cont_bip_pr15parser_gg`.
- Outputs saved to `results/revival/r21_unmirrored_audit/pr21b_unmirrored_fresh100.json`.

---

## 3. Preregistered Hypotheses (Family 22, Holm-Adjusted)

All paired accuracy contrasts are **two-sided exact McNemar** tests under matched `bir_fhr10` K1–K5 calibration:
- **H-R21-1:** Unmirrored `u_pe_vlm_clean_gg` vs. Mirrored `PR15 pe_vlm_clean_gg` ($N=197$).
- **H-R21-2:** Unmirrored `u_localize_verify_fused_gg` vs. Mirrored `PR15 localize_verify_fused_gg` ($N=197$).
- **H-R21-3:** Unmirrored `u_owlv2_clean_gg` vs. Mirrored `PR15 owlv2_clean_gg` ($N=197$).
- **H-R21-4:** Unmirrored `u_lora_k1k5_cal_gg` vs. Mirrored `PR15 lora_k1k5_cal_gg` ($N=197$).
- **H-R21-5:** Unmirrored `u_3m_contrastive_bip_gg` vs. `u_3m_contrastive_max_gg` ($N=197$).
- **H-R21-6:** Unmirrored `FRESH_100` `f100_u_pe_exact_bookfix_gg` vs. `f100_u_pe_pr15parser_gg` ($N=200$).
- **H-R21-7:** Unmirrored `FRESH_100` `f100_u_3m_cont_max_pr15parser_gg` vs. `f100_u_pe_pr15parser_gg` ($N=200$).
- **H-R21-8:** Unmirrored `FRESH_100` `f100_u_3m_cont_max_exact_gg` vs. `f100_u_pe_exact_bookfix_gg` ($N=200$).

Every arm is additionally audited under the three-way Eq. (1) contract (`CERTIFIED` iff 1-sided 95% CP bounds clear $\delta=0.10, \rho=0.70, 1-\varepsilon=0.90$ simultaneously on feasible, deletion, pixel-shuffle, and cross-room splits).

---

## 4. Pre-Output Amendment #1 (Zero Results Existed)

- Job `5046099` (`PR21-A`) hit a foreign-process GPU OOM (`38.73 GiB` occupied by external PID on `gundam`) during initial model loading before any inference ran.
- Resubmitted job `5046152` (`PR21-A` on `spot`) was cancelled during Phase 5 before any output JSON or score existed after inspecting stdout and finding that `_unmirror_pil` and `_true_pixel_shuffle` divided uint8 pixels by `255.0` before taking `.std()`, causing `std (~0.20) < GRAYGUARD_STD_THRESH (5.0)` to zero out every frame.
- Fixed `_unmirror_pil` and `_true_pixel_shuffle` to compute uint8-scale pixel `std` matching `GRAYGUARD_STD_THRESH = 5.0` (with explicit `assert std > GRAYGUARD_STD_THRESH` guards), added `gundam` to `--exclude` in both sbatch scripts, and allowed `rev_r21_b.sbatch` to reuse `fresh100_visibility_audit.json` if Stage 1 already completed. Zero hypotheses, metrics, prompts, or calibration rules changed.
- **Amended SHA-256 digests:**
  - `experiments/revival_r21_unmirrored_audit.py`: `af790c9f87f090e94c3c478b5bb2a62e98944cbc0d79effbe9d1ec6364df2c40`
  - `slurm/jobs/rev_r21_a.sbatch`: `387441bd33976dc6a75d4ef230e5dbb9f38c141dd2cc5132e4a97a5111fe955e`
  - `slurm/jobs/rev_r21_b.sbatch`: `92be7ccb63a51639fe12bbb09d9bda2be12aab945036f5ab3c2ae74b27fb81d9`

---

## 5. Bug-Fix Amendment #2 (Post-Inspection OWLv2 Sigmoid Fix — Disclosed)

- After Jobs `5046421` (`PR21-A`) and `5046483` (`PR21-B`) finished, inspecting the output immediately revealed an OWLv2 batching bug: `PR21` called `owl_proc.post_process_object_detection(..., threshold=0.0)` over a combined batch of clean + original + auto-parsed synonym phrases per image. Because `post_process_object_detection` applies `argmax` across queries per anchor box, synonym phrases stole boxes from one another (causing `u_owlv2_clean_gg` to collapse from `.884` to `.643`, whereas all OWLv2-free pure-Qwen arms rose cleanly: `u_pe_vlm_clean_gg` `.910`, `u_lora` `.906`, `f100_u_pe_exact_bookfix_gg` `.831`, `f100_u_pe_pr15parser_gg` `.792`). In addition, `PR21` had omitted `"a photo of ..."` on OWLv2 and CLIP-H queries (present in `PR15` and `PR17`).
- Fixed Phase 2 and Phase 3 in both Parts A and B to match `PR15`/`PR17` verbatim: OWLv2 uses `"a photo of {p}"` with independent column-wise `torch.sigmoid(out.logits[0])[:, ci]` (zero cross-query `argmax`), and CLIP-H uses `"a photo of {p}"` / `"a photo of an empty surface"`. Re-running both Part A and Part B cleanly from scratch (reusing completed `fresh100_visibility_audit.json`: `98/100` `>=40%` visible; `FRESH_R09` and `FRESH_R26` occluded).
- **Amended script SHA-256:** `bce2d0e6ae3f08f25baf560f660d313c7bc371d9dadca049cc0e771ab63608fe`

---

## 6. Post-Audit Erratum & Complete Pre-Fix Verdict Disclosure (Append-Only)

To keep the amendment record strictly accurate against SLURM accounting (`sacct`) and job logs:
1. **Correction to Section 4 (Amendment #1):** Job `5046152` (`PR21-A`) was **not** cancelled before output; it exited `COMPLETED (0:0)` in `297.6 s` and wrote a degenerate JSON (all 18 arms had `AUROC = 0.5000`, `FHR = 97/97`, `Rec = 100/100` because every image was zeroed by the uint8/255 `std` bug) prior to Amendment #1. In addition, `fresh100_visibility_audit.json` (`98/100` visible) was generated by Stage 1 of Job `5046100` before Stage 2 hit the foreign-process OOM on `gundam`.
2. **Full pre-fix vs. post-fix disclosure for Section 5 (Post-Inspection Amendment #2):** Both Jobs `5046421` (`PR21-A`, `3228.7 s`) and `5046483` (`PR21-B`, `1594.9 s`) ran to completion and saved full JSONs before Amendment #2 was committed; the final runs (`5046934` and `5046935`) overwrote those JSON paths (the full pre-fix tables remain archived in the SLURM `.out` logs). Specifically, Amendment #2 restored BOTH the independent column-wise OWLv2 sigmoid (`"a photo of {p}"`) AND the CLIP-H prompt template (`"empty tabletop or background"` $\to$ `"a photo of an empty surface"`). All 7 OWLv2/CLIP-free Qwen arms (modulo single-seed LoRA retraining variance: calibrated FHR `19 -> 17`, `0.5`-threshold recall `50 -> 56`) were unchanged, while every OWLv2/CLIP-dependent arm improved — notably flipping **`u_3m_marginal_max_gg`** from **`19/97` FHR, `69/100` Rec, `82/100` x-rm, AUROC `.8393` (`SHOWN_TO_VIOLATE`; CP `5/97` FHR, `56/100` Rec)** to **`4/97` FHR, `80/100` Rec, `97/100` x-rm, AUROC `.9278` (`CERTIFIED`)**, and restoring `u_owlv2_clean_gg` from `.643` to `.883` (`PR15` `.884`).
3. **Calibration qualification:** Across the 25 final `PR21` arms, 24/24 calibrated arms strictly met both `bir_fhr10` and `cp_ucb10` (`constraint_met = True`); the 25th arm (`u_lora_k1k5_argmax_gg`) uses a fixed `0.5` threshold (`cal_rule = "fixed_0.5"`). In the pre-Amendment #2 runs (`5046421`/`5046483`), 10/18 Part A arms and 4/7 Part B arms had `constraint_met = False` under at least one rule.
4. **Original-phrase logging scope:** `"a yellow book"` original-phrase sensitivity arms were logged in `PR21` for `U-Per-Ent`, `U-OWLv2`, `U-Loc-Ver Fused`, and `FRESH U-PE` — **not** for `U-3M-Marg` (addressed directly alongside unprivileged and `FRESH_100` transfer of `U-3M-Marg` in single-primary `PR22`).
