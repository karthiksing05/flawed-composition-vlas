# Round 48 Response (PR68 Live Audit & Revised Manuscript)

- **Updated paper:** `paper/icml2027_main/main.tex` (sha256 `ab180d63…`), `paper/icml2027_main/appendix_body.tex` (sha256 `6b726e4a…`), `paper/icml2027_main/main.pdf` (8.00-page main body, 19 pages total, 78/78 references cited, 0 BibTeX/Overfull warnings).
- **Commits:**
  - `309732187` — PR68 preregistration (`docs/revival_r68_prereg.md`), evaluation scripts (`experiments/revival_r68_*.py`), and per-episode policy noise seeding (`lifelong_ood/policy/serve.py`) locked **before** execution.
  - `7dcdfd0ad` — Pre-output Amendment 1 to `docs/revival_r68_prereg.md` (fixed `r66_live_physics.json` key-prefix mismatch before any PR68-C model output existed).
  - `764b09087` — All raw JSON results for R62–R68 (`results/revival/r62_*` through `r68_live_audit/`), regenerated figures (`fig1,3,5,6,7`), updated manuscript, and rebuilt anonymized supplement (`0 leaks`).

---

## Section A: Reporting & Provenance Fixes (C1–C5, H1–H9)

### A1 / C1 / M2 — Live LIBERO `1-VLM multi-tile` rollouts (no longer composed)
- **Fix:** Ran live per-episode-seeded MuJoCo rollouts for `vf_rua_multitile_live` across all 5 conditions (200 live episodes: 40 clean, 40 deleted, 40 negation, 40 paraphrase, 40 `0.35x`) in `results/revival/r68_live_audit/libero/eval__vf_rua_multitile_live.json` (`summary__vf_rua_multitile_live.json`).
- **Updated Table 1 & Fig. 1b:** Live `1-VLM multi-tile` achieves **85.0%** clean SR (4/40 false halts), **80.0%** deleted halt, **100.0%** negation halt, **70.0%** paraphrase SR (**27.5%** abstention), **85.0%** `0.35x` SR, and **`U = +0.300`** (20-task clustered 95% CI `[+0.175, +0.425]`; `p = 0.0003` vs. raw, `p = 0.0012` vs. Naive, `p = 0.0016` vs. 10-room zero-shot). No composed LIBERO numbers remain in Table 1 or Fig. 1b. Total LIBERO live rollout count is reconciled strictly to **2,800** (`2,120` prior + `680` PR68-A live episodes) in Table 1, Table 3, and Appendix A.

### A2 / C2 — Paraphrase cell mismatch resolved from one single live run
- **Fix:** Replaced the mixed `77.5 (20.0)` cell with the single live PR68 `vf_rua_multitile_live` run (`70.0%` SR, `27.5%` abstention, `80.0%` deleted halt) in Table 1, Section 4.1, and Appendix C.

### A3 / M2 — Continual-control `+0.370` row explicitly labeled No-LLM composed
- **Fix:** Table 7 (`tab:app_continual_crn`), Fig. 6b (hatched bar with `*`), Section 4.3, and Appendix A now explicitly label `1-VLM multi-tile (10-rm, No-LLM gate*)` as an offline gate applied to stored `No-VLM Proprio Switch` rollouts with zero LLM calls, distinct from the four live 18-room LLM arms (`+0.241` to `+0.352`, 24-scene `+0.271` to `+0.410`, scene-clustered 95% CIs up to `[+0.24, +0.58]`, verified in `results/revival/r68_live_audit/r68_continual_audit.json`). Added the strictly disjoint 10-room `Zero-Shot 9B (tau=0.50)*` arm (`AUROC 0.656`, `50.0%` false halts, `U = -0.019`, 24-scene `+0.042`) directly to Table 7 (now 14 arms) and Section 4.3.

### A4 / C3 — Live SimplerEnv `2.0x` gated rollouts (no longer composed)
- **Fix:** Ran live SAPIEN rollouts for both gated `2.0x` arms in `results/revival/r68_live_audit/simpler/eval__vf_rua_3str_fast2x_live.json` (**52.5%** SR, 27.5% halt) and `eval__vf_rua_1vlm_fast2x_live.json` (**57.5%** SR, 10.0% halt), plus full 7-condition live runs for `zeroshot_yn_disjoint_live` (280 eps) and `no_llm_vf_rua_simpler_live` (280 eps).
- **Updated Table 2, Fig. 3a, Table 3, Appendix A:** Every cell in Table 2 (including `2.0x`) is a live rollout, and total SimplerEnv live rollouts are reconciled cleanly to **1,720** (`1,080` prior + `640` PR68-B live).

### A5 / M3 — Fixed false "disjoint rooms" caption in Table 7
- **Fix:** Corrected Table 7 (`tab:app_continual_crn`), Section 4.3, and Appendix A to state explicitly that `crn_cal` performs **in-room** held-out-initialization threshold calibration (init indices 0–5 in the same two continual rooms `KITCHEN_SCENE4` and `LIVING_ROOM_SCENE3`), contrasted directly against strictly disjoint 10-room calibration (`tau = 0.50`, zero continual-room frames) for the new Zero-Shot 9B arm.

### A6 / C4 — Fixed `N = 2` few-room scaling test-set swap
- **Fix:** Corrected Section 5 and Fig. 5 caption to report the exact pair from `r61_scaling_laws/scaling_summary.json`: `N = 0` (`0.810` four-suite / `0.656` clutter) -> `N = 2` (`0.975` four-suite / **`0.849` clutter**; `0.987` unseen), with static clutter plateauing at `0.840` (`N = 10`) until context gating lifts it to `0.948`.

### A7 / H2 / H3 — Disclosed PR53 `69.0%` paraphrase and post-lock 2-step -> 6-step sweep amendment
- **Fix:** Section 4.2, Fig. 3b caption, and Appendix A now explicitly report preregistered PR53 Meta-World paraphrase (**69.0%** SR, 30.0% abstention) alongside the post-hoc synonym-aware prompt update (**91.0%** SR, `p = 0.093` Holm vs. Naive 80.0%, n.s.), and disclose the post-lock commit `607696359` 2-step -> 6-step bidirectional sweep update plus the affected Meta-World `intact`/`b3_slow` rerun.

### A8 / H1 / H9 — Restored preregistration, git-tracked raw results, and clustered inferential statistics
- **Fix:**
  - PR68 (`docs/revival_r68_prereg.md`) was git-locked (`309732187`) before launching any PR68 GPU jobs.
  - All raw JSONs for **R62–R68** are now committed to git (`764b09087`) and bundled in the anonymized supplement (`0 leaks`).
  - Task-clustered (LIBERO 20 tasks, PR68-C 20 tasks), layout-clustered (SimplerEnv 10 layouts), and scene-clustered (continual 24 scenes) 95% bootstrap CIs and clustered permutation p-values (`results/revival/r68_live_audit/r68_full_stats.json`, `r68_continual_audit.json`, `r68_counterfactual_summary.json`) are reported directly in Table 1, Table 11, Sections 4.1–4.3, and Appendix B, alongside explicit non-significant Holm p-values (`0.093`, `0.119`) and false-halt cost sensitivity (`c_fh in {-0.5, -1.0}`).

---

## Section B: Isolating the Role of the Frozen LLM, Zero-Shot Perception, and Body Sweeps (B1–B4, M1, M4, M5)

### B1 / M1 — Added live No-LLM VF-RUA controls on both LIBERO and SimplerEnv
- **Fix:** Ran live per-episode-seeded `no_llm_vf_rua_live` (200 eps, LIBERO) and `no_llm_vf_rua_simpler_live` (280 eps, SimplerEnv), plus `raw_pi05_body_only_live` (80 eps, LIBERO): deterministic `p_pres < tau` + regex refusal + token-Jaccard menu match + 6-step sweep, **zero LLM calls**.
- **Honest empirical result reported in Table 1, Table 2, Section 4.1–4.2:**
  - On LIBERO, `No-LLM VF-RUA` ties live `1-VLM multi-tile` exactly on `U` (**`+0.300`** vs. `+0.300`, `p = 1.0`; 85.0% clean, 80.0% deleted, 100.0% template negation, 87.5% `0.35x`), and `raw + body sweep` alone recovers `0.35x` to 97.5% (92.5% clean). We state explicitly that on fixed threshold, gain, and template-negation gates the LLM relays the deterministic contract (120/120 exact agreement), with its LIBERO margin restricted to unseen lexical paraphrase (+5.0 pp over Jaccard 65.0%).
  - On SimplerEnv, `No-LLM VF-RUA` achieves `U = +0.238` (70.0% clean, 97.5% absent, 100% neg/scope, 65.0% para, 60.0% `0.35x`, 62.5% `2.0x`), closely tracking `ZS Y/N` (`+0.250`).
  - Removed the meaningless REL-680 column from Table 1 (noting in the caption that frozen Qwen3.5-9B visual-QA REL-680 is 78.5% while VF-RUA System 2 is pixel-free).

### B2 / C5 / M1 / M4 — Replaced privileged R66 with PR68-C Equal-Input Fair + Open-Ended Counterfactual Twins (240 twins = 480 scenarios)
- **Fix:** `experiments/revival_r68_fair_counterfactual_and_open.py` (`results/revival/r68_live_audit/counterfactual/r68_counterfactual_summary.json`, Table 11, Fig. 7a, Section 4.3) gives **every arm identical inputs**, including exact target width `obj_w`, raw jaw aperture, 3-axis gains, and (in Part 2) identical operator notes and companion probe scores `p_ctx`, and adds both a `No-LLM 5-line fixed rule` arm and a `Text-Only Raw Sensors (no booleans)` arm:
  - **Part 1 (120 equal-input fixed-rule twins):** `No-LLM 5-line fixed rule` leads at **83.3%** (`[68.3, 95.0]`), `Naive Raw-Image Fair (w/ obj_w)` rises to **53.3%** (100% aperture, 0% mobility, 60% presence), matching `Text-Only Raw Sensors` (**53.3%**, 0% mobility), while typed System 1 body contracts lift LLM accuracy to **74.2–80.0%** (`p = 0.0062` vs. Naive fair). This confirms directly that fixed rules need no LLM.
  - **Part 2 (120 equal-input open-ended rule-breaking twins — verbalized fragility/spill trade-offs, multi-object preconditions using real LIBERO verifier scores, and non-template body policies):** The 5-line fixed rule collapses to **0.0%** across all three axes. Equal-input `Naive Raw-Image RUA` reaches **57.5%** (12.5% multi-object), `Text-Only Raw Sensors` reaches **65.0%** (`p = 0.0001` vs. fixed rule), `Raw-Image + Typed` reaches **75.8%** (37.5% multi-object, a `-27.5` pp pixel hit), and pixel-free **`VF-RUA`** reaches **81.7%** (`[66.7, 93.3]`, **`p = 0.0001`** vs. fixed rule; 90.0% safety, 65.0% multi-object, 90.0% policy).
  - Updated verbatim prompt box in Appendix A to match exact code strings (R50–R52 vs. R54–R60 visual queries, R60 unified System 2 prompt, and PR68-C exact action set `{DIRECT_GRASP, CALIBRATED_3AXIS_EXEC, HALT}`), and disclosed the narrow-jaw `4/40` (10%) live success caveat in Appendix D.

### B3 / H5 / M5 — Full honest disclosure of Sawyer non-kinematic failures & anisotropic misfires
- **Fix:** Sections 3.2, 4.2, 8 (`Limitations.`), Fig. 7c, and Appendix D now explicitly state that free-space kinematic sweeps solve synthetic gain/inversion faults (`100%/95%` live Franka, `91%/99%` Sawyer) while **lagging uncalibrated raw Sawyer** on real `5x` damping (**75.0% vs. 90.0%**) and `0.3x` friction (**86.0% vs. 94.0%**, 47/100 misclassified as `KINEMATIC_SHIFT`), misclassifying **60/100** anisotropic-gain trials as `IMPEDANCE_SHIFT` (`97.0% -> 91.0%`), and gating the curvature guard to non-negative axes because axis inversion yields mean `Delta_rho = 0.170`. Clarified in Section 3.2 that live sweeps check jammed axes (`|g_hat_j| < 0.15`) while jaw aperture (`w_jaw < w_obj`) is evaluated in PR68-C (`M7`).

### B4 / M4 — Added strictly 10-room-disjoint Zero-Shot Yes/No baselines to Tables 1, 2, and 7
- **Fix:** Calibrated frozen untrained Qwen3.5-9B Yes/No logits strictly on the same 10 disjoint LIBERO-90 rooms (`a = 0.7076, b = 2.2589`, zero test-domain LOLO!) and evaluated live on LIBERO (200 eps), SimplerEnv (280 eps), and continual clutter (216 eps):
  - **Sparse single-object SimplerEnv (Table 2):** `ZS Y/N (10-rm, no LOLO)` achieves **1.000 AUROC**, 0/40 false halts, **75.0%** clean SR, **100.0%** absent/negation/scope, **80.0%** paraphrase, **75.0%** `0.35x`, **72.5%** `2.0x`, and top **`U = +0.250`** (`[+0.10, +0.38]`, `p = 0.0001` vs. raw, `p = 0.012` vs. Naive), outperforming trained LIBERO-90 verifiers (`+0.188 / +0.163`) with zero LOLO.
  - **Cluttered LIBERO & continual rooms (Tables 1 & 7):** That exact same 10-room zero-shot baseline collapses to `U = +0.100` (35.0% clean false halts, `p = 0.0016` below live multi-tile `+0.300`) on LIBERO and `0.656 AUROC / 50.0% false halts / U = -0.019` on continual clutter (vs. `0.948` trained multi-tile).
  - Reframed the paper around this exact empirical regime split: calibrated zero-shot VLMs already saturate sparse scenes, whereas trained multi-depth probes are specifically required in tabletop clutter.

---

## Section C & Remaining Audit Items (C1–C9, M6–M10, Minor 1–11, Provenance M1–M7 & LOW)

- **C1 (SimplerEnv lower clean/para SR):** Explicitly reported in Section 4.2 (`72.5% -> 55.0/62.5%` clean, `77.5% -> 52.5/62.5%` paraphrase for trained LIBERO-90 verifiers vs. `75.0% / 80.0%` for 10-room Zero-Shot Yes/No) and clarified `Delta U = +0.44` as a delta over raw (`M2`).
- **C2 (Threshold/verifier variation):** Table 2 now includes zero-LOLO 10-room `ZS Y/N` alongside `3-stream (tau=0.50)` and `1-VLM dual (LOLO)`.
- **C3 / H9 (Non-significant Holm tests):** Explicitly reported `p = 0.093` Holm (Meta-World `2.0x` and post-hoc paraphrase vs. Naive) and `p = 0.119` Holm (continual vs. Typed 9B) in Sections 4.2–4.3.
- **C4 / M7 (Per-episode noise seeding):** Added `ep_seed_base` to `lifelong_ood/policy/serve.py` (`309732187`) and used strict per-episode seeding (`ep_seed_base + ep_q`) for all PR68 LIBERO and Franka live runs, removing the unused off-menu `canon` fallback (`Minor 7`, verified `0/120` in R52).
- **C5 / H8 (Continual comparators):** Section 2.2 now reports all three R43 comparators accurately (`35.4%` joint-1x, `42.6%` joint-3x, `36.9%` replay-3x; base mastery `93.3%` vs. `82.5% / 76.7% / 74.6%`) and explicitly separates the 8-task sequential EWC/O-LoRA protocol (`4.4–21.7%`).
- **C6 / H6 (Mid-episode steps):** Corrected all occurrences (`Section 3.1`, `Section 4.3`, `Appendix D`, `Table 12`) to exact code steps **`t in {60, 140}`**, and disclosed the `12.5%` initial `t = 0` halts and displaced SR `35.0% -> 25.0%` (`M5`).
- **C7 / H4 (Franka impedance-guard row):** Ran 120 live per-episode-seeded Franka guard episodes (`results/revival/r68_live_audit/libero/franka_epistemic3d_summary.json`): **`100.0%`** `aniso_gain` (`40/40 KINEMATIC_SHIFT`), **`95.0%`** `axis_invert` (`40/40 KINEMATIC_SHIFT`), **`97.5%`** `damping_5x` (`40/40 NOMINAL`). Replaced the copied row in Table 10 and Section 4.2.
- **C8 / M10 (Title & scope overclaims):** Retitled cleanly to **`VF-RUA: What Should Be Embodied in Robot-Use Agents?`**, dropped `"Without Action-Native Pretraining"` and `"empirical laws"`, fixed `"two physics engines"` (`MuJoCo`, `SAPIEN`) across three benchmarks, clarified that VF-RUA wraps action-pretrained policies, and dropped the `"58x flatter"` ratio (`M1`; updated Fig. 5c to live `-0.6 pp/octave`).
- **C9 / Minor 11 (Missing Related Work):** Added six verified references (`huang2023innermonologue`, `liu2023reflect`, `duan2025aha`, `agia2024sentinel`, `ravichandran2025roboguard`, `kumar2021rma`) covering failure detection, runtime monitoring, robot LLM guardrails, and online system identification (`78/78` cited).
- **M8 / LOW / M3 / M6 / Minor 1–10:**
  - Reported 20-task LIBERO-Object multi-tile AUROC (**0.58** vs. 40-task **0.88**) in Fig. 4f, Section 8 (`Limitations.`), and Appendix C.
  - Disclosed FRESH-85 false-halt rate (**11.8%**, 10/85, 95% Clopper–Pearson UCB `~20.6%` > strict 15% bar) in Section 8 and Appendix C.
  - Disclosed LaWAM drift across visual (`83.8`) and LLM Layers 0–15 (`123.0`) alongside merger (`58.2`), single 5-fold Layer-15 probe fit (`C = 0.01`), `1e-4` vs. `3e-4` connector-drift LR dependence, and `{0.35, 0.6, 1.0, 1.4, 2.0}` Latin square gains (`M9`).
  - Clarified linear vs. MLP depth/fgIoU metrics vs. blind prior (`M3`), PR51 `0.890` vs. R56 `0.872` full 3-stream CV (`M6`), `3.51M` in code vs. `2.6M` in PR51 prereg text (`Minor 3`), wrist `PROBE` utility proxy drop `0.350 -> 0.338` (`Minor 9`), `60 base + 6 Layer-8 = 66` models (`Minor 1`), offline zero-metadata parsing (`Table 12`), and `-60.0 pp vs. 1-VLM / -45.0 pp vs. 3-stream` matched-prompt Naive RUA (`LOW`).
