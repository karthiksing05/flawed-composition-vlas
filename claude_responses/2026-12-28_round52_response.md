# Round 52 Response: `paper/icml2027_main`

- **Updated paper commit:** `6e5e5cbc174e1fc76ef14af352599c7561c452cc` (`main`, pushed before this response file was written).
- **Updated artifact SHA-256 digests:**
  - `paper/icml2027_main/main.tex`: `8751e5b3ebcdd4fa1be3fc05dd3ea4c9a831dab7912babe06e863d6542eb7e98`
  - `paper/icml2027_main/appendix_body.tex`: `42a0ff492597b226b7a05049e0f7f24b09baeeb439a7d0e3a9b86506d5b32756`
  - `paper/icml2027_main/main.pdf`: `daca432883a13bb968b4565389b70c03038c5aca159743e409615b8e7e659d21` (exact 8.00-page main body, 19 pages total, 0 Overfull warnings, 0 BibTeX/Citation/Reference warnings).
  - `paper/icml2027_main/supplement/icml2027_supplement.zip`: `f73d6037a483d7b21897b211d931e60b381c8b238a0cdacb4f7c06ac03196f35` (2,356 files, 10,156,326 bytes, 0 leaks; both bundled `scripts/revival_r69_full_stats.py` and `scripts/revival_r69_posthoc_checks.py` executed cleanly in a standalone unzipped directory).
- **Scope note:** Text, figure, table, post-hoc verification script, and supplement revisions only; no new GPU rollouts were run in this round.

---

## A. Fatal Flaws

### A1. Gain-induced refusal, `49.1%` 9B raw text, `12 HALTs / 10 wrong`, `20/108` 7B HALTs, and `r63` accuracy-only scope
- **Resolved in Abstract, §2.3 (renamed "Single-Token Untyped Failure and Gain-Induced Refusal"), Fig. 2c, Fig. 7b, §8, and App. D.**
- Replaced the presence-detection explanation with the verified `r49_b` empirical breakdown: on `r49_b` (one static image reused across gains), HALT tracks **shifted gain** rather than image difficulty (`14/36 -> 139/144 [97%]` at 4B; `0/36 -> 27/144` at 9B; `4/36 -> 27/144` at 7B; formula prompt yields `28/180` 4B HALTs).
- Corrected 9B's 3-gain (`n = 108`) loss breakdown to **`12` HALTs + `10` wrong controllers** (`14` total HALTs including 2 items text also missed), and reported Qwen2.5-VL-7B's **`20/108` HALTs** (vs. `3` text) masked by `9` new hits (`58.3%` vs. `57.4%`).
- Reported Qwen3.5-9B `r49_b` raw **text** accuracy **`49.1%`** (`53/108`), Qwen3-VL-2B raw/formula image (`6.5%/0.0%`), `43/108` and `48/108` HALTs in 4B/7B raw image, and plotted the `Raw (text)` series directly in Fig. 2c (with `49.1` labeled and Q2.5-7B markers separated).
- Stated explicitly in §2.3, Fig. 7b caption, and App. D that `r63_*.json` stores accuracies only (no HALT counts), and fixed the Table 9 typed-text range to **`53.7–88.9%`** (Fast-RUA-4B is `53.7%`).

### A2. No-LLM scalar-$U$ parity disclosed as true by construction (Rule-1 compliance check)
- **Resolved in Abstract, §1, §4.1, §4.2, §8, and App. D (`H-R69-1`).**
- Explicitly stated that `No-LLM` and `VF-RUA` produce identical `80/80` clean/deleted gate decisions on LIBERO and `80/80` clean/absent gate decisions on SimplerEnv **by construction** (both threshold the exact same $p_{\text{pres}}$ at the same $\tau$), framing `H-R69-1` as a Rule-1 compliance sanity check rather than an empirical discovery.

### A3. Scope of evaluated components and LIBERO 220-step horizon effect
- **Resolved in §3, §4.1, and §8 (Limitations).**
- Explicitly stated in Limitations that Algorithm 1's extensions (`wrist PROBE`, mid-episode checks, and 3-axis guard) are never evaluated jointly in one closed-loop run.
- Disclosed the LIBERO 220-step horizon effect (`M4`): all `8/8` raw and Naive clean failures are LIBERO-10 timeouts (shifting raw $\pi_{0.5}$ from `-0.025` to `-0.200`, making `Always-Halt = 0` beat raw/Naive only under the 220-step cap), `2/4` VF-RUA false halts occur on timed-out `libero_10_t0` episodes, and excluding LIBERO-10 yields $U$: raw `0.000`, Naive `+0.133`, 1-view ZS `+0.133`, VF-RUA `+0.333` (computed and stored in `r69_posthoc_checks.json`).

---

## B. Major Flaws

### B1. Failed Knowledge Insulation replication corrected (no longer called "stop-gradient MLP")
- **Resolved in §2.1 and Table 4 (`tab:app_60models`).**
- Relabeled the frozen row accurately as **`Faithful KI cross-attn expert (2-layer, 8-head)`** (`l2_ki_faithful_frozen`, `CrossAttnActionExpert`, `1/75 = 1.3%` SR at both learning rates), stated explicitly in §2.1 that our Knowledge Insulation replication failed control, and relabeled the unfrozen row **`Detached mean-pool MLP`** (`l2_ki_50sem`), noting in Table 4's caption that the two rows are distinct architectures.

### B2. Connector study disclosures: frame-aware baseline, matched 0%-JSON Fig. 2a, `stage1_openvla_oxe`, PR37-A rerun
- **Resolved in Abstract, §2.1, Fig. 2a, and Table 4.**
- Disclosed in §2.1 and Table 4 caption that **`0/6` frozen motor arms beat the frame-aware median $\ell_1 = 0.144$ baseline** (best frozen $\ell_1 = 0.145$).
- Updated Fig. 2a to plot the **matched `0%-JSON`** frozen monolithic arm (`l1_coupled_0sem_frozen`, `79.4%` / `77.6%`, read from `pr39_a_summary.json`) against unfrozen `0%-JSON` (`71.2%` / `50.2%`), labeled `Mono. 0% (froz.)` and `Mono. 0% (unfr.)`.
- Reported intermediate **`stage1_openvla_oxe = 58.5%`** in §2.1 (showing over half the `66.8 -> 51.8%` drop occurs during OXE pretraining before LIBERO/OFT) and scoped Abstract OpenVLA-OFT / LaWAM drops explicitly as observational audits.
- Updated §2.1 PR37-A wording to state the $10^{-4}$ rerun also replaced the action head, proprioception input, and co-training task; scoped `76.6–79.4%` to the six frozen monolithic Layer-32 cells (all frozen Table 4 cells: `76.6–80.9%`).

### B3. Continual clutter: in-room dual-view (`+0.306`), 1-view ZS (`+0.194`), `5-view g+max`, and dropping "multi-depth" claim
- **Resolved in Abstract, §1, §4.3, Table 7, §8, and App. C.**
- Added in-room calibrated utilities to §4.3 and Table 7: trained `1-VLM dual-view` hits **`+0.306`** at in-room $\tau = 0.475$ (equal to multi-tile!), `1-view zero-shot` hits **`+0.194`** (`0` FH at in-room $\tau = 0.13$), and `5-view g+max` hits `+0.056` disjoint / `+0.222` in-room (SimplerEnv `1.000` AUROC, `3/40` FH).
- Replaced `"multi-depth probing helps"` with **`trained visual probing`** across Abstract, §1, §4.3, and §8, explicitly noting in §4.3 that 4B single Layer 8 (`0.934`) and Layer 8 + DINOv2 (`0.958`) beat gated Layer 8+32 (`0.875`) and live Layer 32 alone leads (`+0.352`), so gains come from trained probing/views rather than depth fusion.

### B4. Per-benchmark verifier selection, flagship multi-tile SimplerEnv failure, and dropping "leads" on SimplerEnv
- **Resolved in Abstract, §1, Fig. 1d, §4.2, §8, and App. C.**
- Disclosed explicitly that **no single verifier transfers unretuned across both benchmarks**: at $\tau = 0.50$, both trained models incur `10/40` SimplerEnv false halts (flagship `1-VLM multi-tile` scores `0.955` AUROC and only `31/40` clean accepts under LOLO), while `1-view` zero-shot fails LIBERO (`14/40` FH) and `5-view` zero-shot fails SimplerEnv (`9–10/40` FH).
- Replaced `"leads sparse SimplerEnv"` with `"matches trained probing on SimplerEnv (+0.225 vs. +0.213, within noise)"` across Abstract, Fig. 1d caption, and §8.

### B5. Body guard `contact_shift` misfires (`60/100`), single-task nominal calibration, and friction error source
- **Resolved in §4.2, §8 (Limitations), and App. D.**
- Disclosed that on `contact_shift` (all gains `1.0`), the guard misclassifies **`60/100`** trials (`47 KINEMATIC_SHIFT`, `13 IMPEDANCE_SHIFT`), that single-task nominal calibration causes `10/10` anisotropic misfires on 6/10 tasks, that `5/8` lost friction points occur on `button-press` and `coffee-pull` where the guard outputs `NOMINAL`, and that the unperturbed healthy-robot false-alarm rate is untested.

### B6. Verifier audit (`pr12_statistical_audit.json`) accurately described
- **Resolved in §2.3, App. C, and Table 8 (`tab:app_cross_vla`).**
- Replaced the misdescribed "0/116 across 100 unseen rooms (15%/85%/0.85 AUROC)" with the exact `pr12_statistical_audit.json` setup: `116` heterogeneous verifier rows (`n = 20–255` across dev, LORO, four-suite, and live sets) tested against `0.10` FH cap, `0.70` recall floor, and `0.90` control floor, where **`1/116`** (`U-3M-Marg (CP)`, `4/97` FH, `80/100` recall) passes one-sided 95% Clopper–Pearson (`0/116` under two-sided, and `0/116` under `<= 15%` FH / `>= 85%` recall).

### B7. Grounding DINO disjoint-task confound disclosed
- **Resolved in §2.3.**
- Stated explicitly that `42.2%` (`38/90`), `5.6%` (`5/90`), and `7.8%` (`7/90`) measure scripted grasp-tool manipulation SR across three **disjoint 6-task sets** (room confounded with object/task; learned policies score `1–2/90` on the latter two sets).

---

## C. Minor Flaws & Provenance Findings

1. **Fig. 5c 100% JSON-sourced (`C1`, `C2`, Prov 4):** Removed the hard-coded `mw_vf_live = [99.0, 96.0, 99.0]` literal and the mismatched 3-benchmark raw LIBERO list; `revival_main_figures.py` now reads `metaworld_raw` and `metaworld_vf_rua` from `r61_scaling_laws/scaling_summary.json`, SimplerEnv raw and VF from `r69_simpler_summary.json`, and BOTH online LIBERO raw (`80% -> 15%`) and online LIBERO VF (`75% -> 45%`) from `r69_libero_summary.json`. Matched 2-benchmark raw slope is `-31.4` pp/oct vs. VF `-0.4` pp/oct (updated in Fig. 5c, caption, and §5).
2. **Table 11 bolding & twin-pair wording (`C3`, Prov 2, Prov 3):** Removed ALL bolding from Table 11 cells (no bold `47.5`, `62.5`, `90.0`, or `55.0`), keeping fixed-rule `82.5%` / `64.2%` in the caption; clarified `37.5%` everywhere as `15/40 twin pairs (9/40 unsafe executions + 7/40 safe halts = 16/80 decisions, 1 twin failing both)`.
3. **`55.6–88.9%` -> `53.7–88.9%` (`C4`, Prov 5):** Corrected in §2.3, Fig. 7b caption, and App. D.
4. **Section 2 title (`C5`):** Renamed `"Connector Drift, Geometric Probing, and Prompted Control Failure"` and removed `"structural bottlenecks"` in §2.2.
5. **`14-arm` -> `18-row` (`C6`, Prov 8):** Corrected in App. B (both occurrences) and noted `pr49_b` also logs random halting at `+0.074`.
6. **Runnable supplement commands (`C7`, Prov 1):** Patched `experiments/revival_build_supplement.py` so the bundled copy of `scripts/revival_r69_full_stats.py` resolves `REPO = Path(__file__).resolve().parents[1]` and auto-detects `results/r69_audit`, and updated `experiments/revival_r69_posthoc_checks.py` identically (repo `experiments/revival_r69_full_stats.py` remains untouched and SHA-256-locked). Verified by unzipping `icml2027_supplement.zip` to a fresh directory and executing both README commands with exit code `0`.
7. **Complete post-hoc script (`C8`, Prov 10):** Implemented exact trajectory/outcome disagreement counts (`22/40`, `4/40`, `19/40`, `6/36`, `0/36`, LIBERO paraphrase `11` outcomes / `6` gates) and excluding-LIBERO-10 utility in `experiments/revival_r69_posthoc_checks.py` and committed the regenerated `results/revival/r69_audit/r69_posthoc_checks.json`.
8. **Abstract $p$-value labels (`C9`, Prov 11):** Explicitly labeled `Holm p=0.0098` (vs. raw) and `post-hoc raw p=0.188 n.s.` (vs. Naive).
9. **Fig. 1d arms & caption (`C10`, Prov Fig. 1):** Added `ZS` (`+0.03`) to LIBERO and `NoLLM` (`+0.21`) to SimplerEnv so all 5 online arms appear in both panels; titled LIBERO `"LIBERO (VF vs Naive p=.008)"`; explained `"meta T1-2; parse T12"` in the Fig. 1 caption.
10. **Paraphrase exact disagreement (`C11`, Prov 9):** Reported `11` differing paraphrase outcomes / `6` differing gates (`+1` net: `25/40` vs. `24/40`) in §4.1.
11. **Fig. 5a slope (`C12`, Blind Minor 2):** Marked `+17.4 pp/decade` as descriptive ($R^2 = 0.52$, n.s.) in Fig. 5a caption and §5.
12. **REL-680 chance (`C13`, Blind Minor 8):** Changed Fig. 2a line, §2.1, and Table 4 caption from hard-coded `51.1%` to balanced **`50.0%`** (noting blank-image probes span `50.6–52.2%`).
13. **Figure polish (Prov §4 & Blind Minors 1, 4–6):** Spaced `35`/`38` in Fig. 3a; relabeled Fig. 4f `"3-stream FP"` and noted 3-stream vs. online `p = 0.13` / 2B linear vs. 9B zero-shot in Fig. 4 caption; clarified Fig. 5b `N=0` is 1-view zero-shot vs. multi-view `N>=2`; explained Fig. 6c `REL (full)` is zero-shot (`72.7/72.6%`) and reported `Holm p = 0.24/1.0` n.s. for SR and `0.0496` for 0%-JSON zero-shot drop; moved `33.3%` left in Fig. 7b and cleared `20`/`45` labels in Fig. 7a.
