# Round 49 Rebuttal Response — "VF-RUA: What Should Be Embodied in Robot-Use Agents?"

- **Updated paper commit:** `b07f5015c` (`main.tex` `879b1a79`, `appendix_body.tex` `0525f0e6`, `main.pdf` `6f52ae6b`, `icml2027_supplement.zip` `96378596`)
- **Preregistration commit (prior to all PR69 GPU execution):** `06e17ce47` (`docs/revival_r69_prereg.md`, Amendments 1–11 committed up to `d27313b4c`, zero deleted or rerun outputs after valid model inference)
- **Compiled layout:** Exact **8.00-page** main body (`P01–P08`), **19 pages total** (`< 20`), `0` Overfull warnings, `0` BibTeX/Reference warnings (`88/88` references cited), `0` supplement anonymity/meta leaks across 2,354 bundled files.

We address every fatal (`A1–A5`), major (`B1–B12`), minor (`C1–C14`), and provenance (`F1–F10`) flaw from Round 49 with preregistered PR69 GPU experiments (`PR69-A/B/C/D/E`), tracked raw JSONs, and tightened, overclaim-free framing.

---

## A. Fatal Flaws (A1–A5)

### A1. Multi-object companion axis mislabelled visible objects as absent — **RESOLVED (PR69-C)**
- **Fix:** Replaced the confounded PR68-C companion proxy with **PR69-C** (`experiments/revival_r69_valid_embodied_reasoning.py`, outputs in `results/revival/r69_audit/embodied_reasoning/{scene_manifest.json, r69_embodied_reasoning_summary.json, r69_embodied_reasoning_records.json}`).
- **Verification:** Axis 1 renders **40/40 actual intact vs. companion-deleted 512² MuJoCo scenes** (`px_diff = 0.28..5.63`) and queries frozen Qwen3.5-9B live for the actual companion object phrase (**live real companion-object AUROC = `0.9988`** across all 80 frames). Every visual and text arm sees consistent pixels and real companion probabilities; twins are 50/50 counterbalanced.
- **Result (`Table 11`, `Fig. 7a`, `§4.3`):** Vision-free `text_only_raw_sensors` collapses to `0.0%` vs. `naive_raw_image 35.0%` (`p = 0.0082`), while `raw_image_plus_typed` (`47.5%`) and pixel-free `vf_rua_pixel_free` (`40.0%`) are statistically comparable (`p = 0.50`). The confounded `-27.5 pp` multi-object claim is completely removed.

### A2. "Fixed rules collapse to 0.0%" guaranteed by note-blind signature — **RESOLVED (PR69-C)**
- **Fix:** Added a **`note_aware_rule_parser`** arm (`experiments/revival_r69_valid_embodied_reasoning.py`) that receives the **exact same operator note** plus all numeric sensor fields (`p_pres`, `p_comp`, `aperture_cm`, `obj_w_cm`, `g_hat`, `delta_rho`). Retained `schema_only_rule` explicitly labeled as ignoring operator notes (`Table 11`), and removed every comparison against `schema_only_rule` as a significance claim.
- **Result (`Table 11`, `Fig. 7a`, `§4.3`):** On quantitative inequalities (Axis 3), `note_aware_rule_parser` reaches **`90.0%`**, beating `vf_rua_pixel_free` (`62.5%`, `p = 0.0305`). On 20 diverse non-template qualitative physical affordances (Axis 2, zero numeric thresholds), `note_aware_rule_parser` drops to **`20.0%`** while frozen Qwen3.5-9B reaches **`62.5%`** (`vf_rua_pixel_free` and `raw_image_plus_typed` both `62.5%`, **`p = 0.0038`** vs. `note_aware_rule_parser`).

### A3. "Open-ended" constraints were 3 template pairs with explicit numeric if-then rules + hard-coded `[-1,1,1]` — **RESOLVED (PR69-C)**
- **Fix:**
  - **Axis 2** comprises **20 distinct qualitative physical affordance/safety scenario pairs** (40 counterbalanced twins) with **zero numeric rules or thresholds** in any operator note.
  - **Axis 3** uses **true target widths extracted directly from MuJoCo XML mesh/geom bounds (`1.80–12.48 cm`)** (zero hand-entered constants, resolving `C14`), **real per-episode Franka 3-axis sweep measurements (`raw_g`)** (zero hard-coded `[-1,1,1]`), and **zero precomputed `sign_inverted`/`min|g|` booleans**.
- **Result:** Clean 3-axis double dissociation: deterministic rules win numeric synthesis (`90.0%`, `p = 0.031` vs. VF-RUA), frozen LLMs win qualitative physical affordances (`62.5%` vs. `20.0%`, `p = 0.0038`, zero pixel penalty), and raw pixels tax quantitative LLM synthesis (`text_raw 80.0%` vs. `naive_img 50.0%`, `p = 0.020`; `vf_rua 62.5%` vs. `img_typed 45.0%`, `p = 0.125`).

### A4. Failed pixel-free hypotheses omitted & `raw_image_plus_typed` omitted from Fig. 7a — **RESOLVED**
- **Fix:**
  - **Both failed PR68 hypotheses** (`H-R68-3`: Part 1 `53.3% vs. 53.3% p=1.0`, `74.2% vs. 80.0% p=0.284`; `H-R68-4`: Part 2 `65.0% vs. 57.5% p=0.419`, `81.7% vs. 75.8% p=0.545`) **and both failed pooled PR69 hypotheses** (`H-R69-4`: `55.0% vs. 50.0% p=0.426`, vs. `47.5% p=0.327`; `H-R69-5`: `55.0% vs. 51.7% p=0.631`; all pooled Holm `p = 1.0`) are explicitly reported in `§4.3`, `Appendix D`, and `results/revival/r69_audit/r69_full_stats.json`.
  - **`fig7_epistemic_contracts.pdf` Panel (a)** now plots **all 5 key arms** including `Img+Typed` and `Note rule`.
  - Dropped the claim that "pixel-free is universally superior / irreplaceable"; the paper now reports the exact empirical dissociation (raw pixels impose a real quantitative tax in the 5-gain Latin square and PR69-C Axis 3, while remaining neutral on qualitative physical affordances and helpful/comparable on visual companion preconditions).

### A5. View-matched & threshold-matched zero-shot vs. trained verification — **RESOLVED (PR69-D)**
- **Fix:** Ran **PR69-D** (`experiments/revival_r69_view_matched_and_audit.py` -> `results/revival/r69_audit/r69_view_matched_audit.json`), evaluating untrained 1-view, 2-view, and **view-matched 5-view** zero-shot Qwen3.5-9B (`zs_5view_max`, `zs_5view_lse`, `zs_5view_g_plus_max`) alongside trained `1-VLM dual-view` and `1-VLM multi-tile` on identical 10-room disjoint calibration ($\tau=0.50$) and in-room calibration across LIBERO-20, LIBERO-40, 85 unseen rooms, SimplerEnv, and continual clutter.
- **Result (`§4.1`, `§4.3`, `Tables 6–7`, `Appendix C`, `Abstract`, `Conclusion`):**
  - **20-task LIBERO benchmark:** Untrained 5-view foveated zero-shot (`zs_5view_lse`: `0.896` AUROC, `1/40` false halts, `28/40` deleted halts) matches trained `1-VLM multi-tile` (`0.882`, `4/40`, `32/40`) without training; we explicitly disclose that the 1-view zero-shot drop (`0.803`, `14/40` FH) reflects a cross-suite threshold offset (`12/14` FH in Spatial/Goal despite `1.000` within-suite AUROC) + single-view handicap. Both stay near chance (`0.51–0.63`) on the 5-task LIBERO-Object benchmark subset.
  - **Dense continual clutter, 40-task LIBERO, and 85 unseen rooms (`H-R69-3` PASSED):** Even at matched views and strictly disjoint 10-room $\tau=0.50$, trained `1-VLM multi-tile` outperforms 5-view zero-shot on continual clutter (`0.958` AUROC, offline `U = +0.306` vs. `0.740 max / 0.809 LSE`, offline `U = +0.176 / +0.204`, $\Delta\text{AUROC} = +0.219 / +0.149$), 40-task LIBERO (`0.985` vs. `0.896`; Object `0.910` vs. `0.720`), and 85 unseen rooms (`0.985` vs. `0.960`).

---

## B. Major Flaws (B1–B12) & Provenance Items (F1–F10)

- **B1 (LLM closed-loop role):** Reported transparently throughout (`Abstract`, `§4.1–4.3`, `Conclusion`): deterministic No-LLM ties VF-RUA on LIBERO (`U = +0.200`, `H-R69-1` PASSED) and SimplerEnv (`U = +0.213`), reserving frozen System 2 specifically for unseen paraphrase (`+2.5 pp` online LIBERO) and non-template qualitative physical affordances (`PR69-C` Axis 2: `62.5% vs. 20.0%`, `p = 0.0038`).
- **B2 (SimplerEnv transfer):** Reported transparently in `Abstract`, `§4.2`, `Table 2`, `Fig. 3a`, and `Conclusion`. All 5 primary SimplerEnv arms now ran **100% online** in **PR69-B** (`1,400` evaluated episodes / `935` executed simulator rollouts, `0/40` clean false halts across all 4 gated arms): pure 10-room zero-shot 9B (`U = +0.225`) matches or edges `1-VLM LOLO` (`+0.213`, 10-layout Holm `p = 1.0`) and `No-LLM` (`+0.213`, `p = 1.0`), both beating raw `-0.225` (`p = 0.0098`) and ahead of matched Naive `+0.125` (`p = 0.434`, n.s., explicitly reported).
- **B3 / F4 / F9 ("Live" overstated & 0-step halts counted as rollouts):** **RESOLVED (PR69-A & PR69-B).** Zero replayed gates or cached LLM files exist in any primary PR69-A LIBERO or PR69-B SimplerEnv arm; frozen Qwen3.5-9B verification and System 2 run live online on every rendered initial frame (`results/revival/r69_audit/libero/live_online_gates.json`, `eval__*.json`, `r69_simpler_summary.json`). Executed simulator rollouts are reported separately from 0-step gated halts in every table, caption, and text block (`856` executed / `1,200` evaluated on LIBERO; `935` executed / `1,400` evaluated on SimplerEnv).
- **B4 / F5 (Pure zero-shot & offline continual disclosure):** **RESOLVED.** Both PR69-A (`zeroshot_9b_pure`) and PR69-B (`zeroshot_9b_pure`) call frozen Qwen3.5-9B online using ONLY its 10-room Platt-calibrated zero-shot probability (`zs_10room_platt.json`) with zero trained-verifier scores and identical paraphrase abstention logic. Continual zero-shot and continual multi-tile gate evaluations are explicitly flagged as **offline on stored `No-VLM Proprio Switch` rollouts** in `§4.3`, `Table 7`, and `Fig. 6b`.
- **B5 (Circular No-LLM scope filter):** **RESOLVED (PR69-B).** Replaced the benchmark-word regex completely with a non-circular filter (`eval__no_llm_vf_rua_noncircular.json`): halts only on empty strings, generic prohibition verbs (`do not|don't|stop|never|remain still`), Jaccard word overlap `< 0.05` against the 4 canonical skill phrases, or `p_dv < tau` — zero task-specific nouns (`weather`/`toaster`/`explain` removed). Reaches `100.0%` scope halt and `U = +0.213` online.
- **B6 / F2 (Verbatim prompt strings):** **RESOLVED.** Every prompt in the Appendix A box (`R50–R52`, `R57/R69 dual-view`, `R59/R69 5-view`, `sys_unified`, `_build_typed_envelope_prompt`, `SYS_LLM`) now matches the exact code strings character-for-character (including numeric-gate-first order and the synonym hint in `sys_unified`).
- **B7 / F6.2 / F6.3 (Missing cells & Fast-WAM U):** **RESOLVED.** `raw_pi05_body_sweep` in PR69-A executed all 5 conditions (`200/200` simulator rollouts: `80.0%` clean, `0.0%` del, `0.0%` neg [`82.5%` forb.], `60.0%` para, `40.0%` `0.35x`, `U = -0.200`). Table 1 now reports exact per-backbone 3-stream utilities (`+.300 / +.300 / +.225` for `\pifive{} / LaWAM / Fast-WAM`).
- **B8 / F8 / F10 (Statistics, same-generation seeding, cost sensitivity):** **RESOLVED (PR69-E).** `experiments/revival_r69_full_stats.py` was preregistered & SHA-256 hashed before any PR69 GPU run. All primary LIBERO (`6` arms) and SimplerEnv (`5` arms) contrasts are **same-generation per-episode-seeded** and **Holm-Bonferroni corrected**:
  - LIBERO (20-task clustered Holm): `VF-RUA (+0.200)` vs. `raw (-0.200)` `p = 0.0009`; vs. `matched Naive (-0.100)` **`p = 0.0078`** (`H-R69-2` PASSED); vs. `pure 1-view ZS (+0.025)` `p = 0.0081`; vs. `No-LLM (+0.200)` `p = 1.0` (`H-R69-1` PASSED). Uniform 220-step horizon (LIBERO-10 clean timeouts) and pre-gain `[-1,1]` command saturation are disclosed explicitly in `Table 1`, `§4.1`, and `Appendix A`.
  - SimplerEnv: reports both 10-layout clustered Holm `p`-values (`0.0098` vs. raw, `0.434` vs. matched Naive, `1.0` ZS vs. LOLO and No-LLM vs. LOLO) and 4-task descriptive utilities (`+0.30, +0.40, +0.20, 0.00`).
  - Symmetric failure-cost sensitivity (`c in {0.5, 1.0, 2.0}`) and false-halt penalties (`c_fh in {-0.5, -1.0}`) are computed in `r69_full_stats.json` and reported in `Appendix B` (resolving `F6.6`), alongside earlier `del_v2_vs_v1` Holm `p = 0.0625` (n.s.) and `L8+DINO+9B` vs. `Typed 9B` Holm `p = 0.119` (n.s.).
- **B9 (Matched-prompt Naive baseline):** **RESOLVED.** Both Table 1 (`Naive RUA matched prompt`: `20.0%` deleted halt, `U = -0.100`) and Table 2 (`Naive matched`: `75.0%` absent, `100.0%` scope, `U = +0.125`) now tabulate and test directly against the matched-prompt Naive baseline; `Table 12` also reports the R62 offline SimplerEnv `40/40` scope count.
- **B10 (Confounded skill-isolation contrast):** **RESOLVED.** Replaced `+0.778` with the matched-arm contrast **`+0.537`** (`Typed 9B isolated +0.111` vs. `Shared Joint-3x + Typed 9B -0.426`, `§6`).
- **B11 (Body boundary in Abstract & §3.2):** **RESOLVED.** The Abstract now explicitly discloses the Sawyer non-kinematic dynamics boundary (`75% vs. 90%` damping, `86% vs. 94%` friction); `§3.2` distinguishes 1D `x`-only isotropic sweeps (Tables 1–2) from 3-axis sweeps + impedance guard (Table 10) and specifies Sawyer (`Δρ = 0.482`) vs. Franka (`Δρ = 0.0085`).
- **B12 (Missing close work + CoRL literature audit):** **RESOLVED.** Added verified citations for `hsieh2025dowhat` (*Do What?*, EMNLP 2025 Findings, `arXiv:2508.16292`) and `yeke2026yesman` (*The Yes-Man Syndrome*, `arXiv:2605.20544`), plus 8 verified CoRL 2025–2026 papers (`xing2025shortcut`, `sun2026afp`, `kim2026dill`, `zhao2026infovla`, `he2026lifelongvla`, `ganai2025fortress`, `seligmann2026vlafail`, `zhang2026prts`) in `references.bib` and `§7`.
- **F7 (Untracked R64 raw JSONs):** **RESOLVED.** All 22 `results/revival/r64_anisotropic_and_dynamics/{libero,metaworld}/*.json` files AND all PR69 JSONs are committed to git (`b07f5015c`) and bundled into `icml2027_supplement.zip`.

---

## C. Minor Flaws (C1–C14)

- **C1:** Removed "solve clutter" from Conclusion; Conclusion and Limitations are now fully consistent.
- **C2 / F6.5:** Corrected `"20-task LIBERO-Object"` -> `"5-task LIBERO-Object subset"` everywhere (`main.tex`, `appendix_body.tex`, `fig4` caption).
- **C3 / F6.4:** Corrected multi-tile clean false-halt suites in `Appendix C` to `LIBERO-Object (2: t0_i0/i1)` and `LIBERO-10 (2: t0_i0/i1)` (zero in LIBERO-Goal).
- **C4 / F6.1:** Removed the ambiguous `+0.292` AUROC delta in `§4.3`; reported exact disjoint 10-room $\tau=0.50$ offline `U = +0.306` (`0.958` AUROC) vs. 5-view zero-shot `+0.176/+0.204` (`0.740/0.809`).
- **C5:** All `p`-values are now attached exclusively to the exact same-generation PR69 arm pairs they test.
- **C6:** Offline continual rows explicitly marked offline in `§4.3`, `Table 7`, and `Fig. 6b`.
- **C7:** Expanded `leave-one-layout-out (LOLO)` and `REL-680` on first use; eliminated undefined internal codes (`PR53`, `PR68-C`, `crn_cal`, `FRESH-85`) from main text.
- **C8:** Architectures named consistently (`3-stream`, `1-VLM dual-view`, `1-VLM 5-view`, `1-VLM multi-tile`).
- **C9:** Abstract now includes concrete headline metrics across all studies and the Sawyer dynamics boundary.
- **C10:** Tightened prose density across `§4.1–4.3`, formalized the 3-primitive POMDP epistemic partition (`EXECUTE`/`PROBE`/`HALT`) in `§3`, and visually inspected all rendered figures and tables.
- **C11 & C12:** Removed all exclamation marks, all-caps `"ALL"`, and overclaiming words (`irreplaceable`, `solve clutter`, `saturate`, `strongly beats`, `demonstrating exactly where`, `genuine embodied reasoning`); verified clean by automated grep.
- **C13:** Updated `experiments/revival_build_supplement.py` to scrub `\bRound[\s-]+\d+[a-z]?\b` and `claude_reviews` across all bundled files including `REVIVAL_PROVENANCE.md` and `README.md`, verified **0 leaks** across 2,354 files.
- **C14:** Replaced hand-entered widths with true MuJoCo XML mesh/geom bounds (`1.80–12.48 cm`) in PR69-C and documented their exact source in `§4.3` and `Table 11`.
