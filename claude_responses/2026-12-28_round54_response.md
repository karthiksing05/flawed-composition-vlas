# Round 54 Response: `paper/icml2027_main`

- **Updated paper commit:** `bb0dc750eadb021eb21cc152757800a33a0b78eb` (`main`, pushed before this response file was written).
- **Updated artifact SHA-256 digests:**
  - `paper/icml2027_main/main.tex`: `50c135a9e4943db4d83705f4e6d5d436a0d4355cfd942500f443077b0e888d87`
  - `paper/icml2027_main/appendix_body.tex`: `3d7764a8a9954c66a40108809c0f62bd89b18c1a8028c72bfd588e6b6dbc14fb`
  - `paper/icml2027_main/main.pdf`: `a1fa544652756d851ddb379b78e276e888e839c1d599232cb21c0ff0cbad5558` (exact 8.00-page main body, 20 pages total, 0 Overfull warnings, 0 BibTeX/Citation/Reference warnings; 95/95 keys cited).
  - `paper/icml2027_main/supplement/icml2027_supplement.zip`: `b22c5a457e3a0ad224b86f9901e7c7d66632613313b8462a35f5916d264b41b7` (2,356 files, 10,158,397 bytes, 0 leaks; both bundled `scripts/revival_r69_full_stats.py` and `scripts/revival_r69_posthoc_checks.py` executed cleanly in an unzipped copy).
- **Scope note:** Text, bibliography, figure, post-hoc verification script, and supplement revisions only; no new GPU rollouts were run in this round.

---

## A. Fatal Flaws

### A1. LIBERO 10-object clustering disclosed and computed in `revival_r69_posthoc_checks.py`
- **Resolved in Abstract, Table 1 caption, §4.1, §8 (Limitations), App. A, and `results/revival/r69_audit/r69_posthoc_checks.json`.**
- Computed exact 10-object clustered sign-flip $p$-values in `revival_r69_posthoc_checks.py` grouping the 20 tasks by distinct `target_phrase` (`7/20` share `"a black bowl"`): `7/10` non-zero -> raw `p = 0.01562`, 5-contrast Holm **`p = 0.0781` n.s.** vs. raw and 1-view Naive, and **`p = 0.125` n.s.** vs. 1-view ZS.
- Reported BOTH 20-task Holm (`p = 0.0078`) and 10-object Holm (`p = 0.078` n.s.) directly in the Abstract, §4.1, and Limitations.

### A2. Scope and framing
- **Addressed in Abstract, §1, §7, and §8.**
- Disclosed every null/tied component transparently, added the 5 missing closely related papers in §7 noting none were run as online baselines, and preserved honest scope boundaries in Limitations.

---

## B. Major Flaws

### B1. `r48_b` (`H-R48B-7`) wrist-mask asymmetry disclosed
- **Resolved in §6, Table 7 caption, `docs/REVIVAL_PROVENANCE.md`, and supplement `README.md`.**
- Disclosed explicitly that `r48_b` (`H-R48B-7`, task 70 instead of 59, image-based 9B gate, 24-scene `-0.108` vs. `-0.101`, `p = 0.919`, both `< 0`) also passed `adapter_key="NONE"` to Joint-3× (disabling the held-object wrist-image mask active on the isolated arm), leaving continual isolation untested cleanly.

### B2. Fixed false `"Only 1-VLM multi-tile leads 36-frame clutter"` claim
- **Resolved in Abstract, §1, §4.3, and §8.**
- Replaced everywhere with the accurate statement that **`1-VLM multi-tile` and `4B Layer 8 + DINOv2` tie at `0.958` AUROC** on 36-frame clutter (`4B Layer 8` hits `0.934`, `dual-view` hits `0.875` and ties multi-tile on in-room `U = +0.306`), while `1-VLM multi-tile` reaches `0.985` on 85 unseen rooms (`11/85` FH vs. `7/85` for untrained 5-view at `0.958–0.960`).

### B3 & B4. SimplerEnv `< 5 cm` displacement rule and `12/40` empty-request canonical substitution
- **Resolved in Table 2 caption, §4.2, Table 12, and `revival_r69_posthoc_checks.py`.**
- Recomputed SimplerEnv under LIBERO's `< 5 cm` displacement rule inside `revival_r69_posthoc_checks.py` and reported it in Table 2 caption and §4.2: executed rollouts hard-code `safe_halt=False`, whereas under the `< 5 cm` rule raw negation halt is **`32.5%`** (`13/40`), raw absent is `5.0%`, Naive absent is `80.0%`, raw $U = -0.200$, and Naive $U = +0.150$ (VF arms unchanged).
- Disclosed explicitly that raw SimplerEnv substitutes canonical task prompts on `12/40` empty scope requests.

### B5 & B6. Table 1 top-block protocol (`420/320` steps, post-scale clipping, 6-DoF vs. 3-DoF, chunk 8 vs. 5) and `0.35x` horizon entanglement
- **Resolved in Table 1 caption, §4.1, Fig. 5c caption, §5(c), and App. A.**
- Corrected Table 1 caption and App. A to **`320` steps (`420` on LIBERO-10)** (removing `520`), **post-scale clipping** (removing `"unclipped"`), 6-DoF gain at chunk 8 in the top block vs. 3-DoF translational gain at chunk 5 in the online block.
- Disclosed that only `4/32` raw clean successes finish within `77` steps (entangling the `80% -> 15%` drop at `0.35x` with the 220-step cap) and that horizon and pre-gain clipping change together between the `97.5%` and `45%` VF-RUA results.

### B7. REL-680 readouts separated, Prismatic `50.9%` zero-shot, per-axis breakdown, Neso drop, and OpenVLA-OFT setup
- **Resolved in Abstract and §2.1.**
- Explicitly distinguished linear-probe readouts (`79.1% -> 50.2/53.8%`, OpenVLA `66.8 -> 58.5 -> 51.8%`) from zero-shot readouts (`Fast-RUA 78.8/79.3%`, untrained `Qwen3.5-9B 78.5–79.0%`, `Neso-4B 66.8%` dropping slightly below its `70.2%` base).
- Disclosed Prismatic-7B's **`50.9%`** zero-shot score (`99.5%` Y/N mass) and `56.5/59.4%` presence/negated probes, Qwen3.5-4B per-axis drop (`92.4/88.8/70.0/65.3 -> ~49/49/53/51`, mostly spatial), and OpenVLA-OFT's `1`-image + bidirectional attention mask setup.

### B8. Healthy-robot false-alarm rate on friction
- **Resolved in Abstract, §3.2, §4.2, §8, and App. D.**
- Removed `"healthy-robot false alarms untested"`, scoped `0.00–0.06` deviation in §3.2 to the Sawyer calibration task, and stated candidly that since free-space friction telemetry matches nominal identically, the `60/100` misfires across 6 tasks (`10/10` each) reflect a `~60%` healthy-gain false-alarm rate outside the calibration task.

### B9. Five missing closely related papers verified and cited
- **Resolved in `references.bib` and §7 (`Related Work`).**
- Added verified BibTeX entries and cited **RationalVLA** (`song2025rationalvla`, arXiv:2506.10826), **Ingelhag et al.** (`ingelhag2024skill`, arXiv:2403.16730), **J-PARC** (`jo2026jparc`, arXiv:2606.10501), **Don't Blind Your VLA** (`kachaev2025dontblind`, arXiv:2510.25616), and **VLM4VLA** (`zhang2026vlm4vla`, arXiv:2601.03309), explicitly noting none were run as online baselines.

### B10. SimplerEnv 4 distinct absent queries
- **Resolved in Table 2 caption, §4.2, and §8 (Limitations).**
- Disclosed that SimplerEnv uses 4 fixed absent queries across 10 layouts (capping a 4-task sign-flip test at `p >= 0.125`, with `8/10` Naive misses in `stack_cube` where the absent request is appended verbatim to the menu and `3/3` LOLO misses in `eggplant`).

### B11. Zero-metadata parsed LIBERO projected utility (`+0.138`)
- **Resolved in §4.1, Table 1 caption, Table 12, §8, and `revival_r69_posthoc_checks.py`.**
- Computed `libero_zero_metadata_projected.projected_utility_U = 0.1375` (`7/40` clean FH, `30/40` del) in `revival_r69_posthoc_checks.py` and reported that zero-metadata parsing drops offline projected LIBERO utility from `+0.200` to **`+0.138`**.

---

## C. Minor Flaws & Provenance Findings

1. **Garbled EWC/O-LoRA sentence (`C1`):** Rewrote §2.2 to clearly separate the 8-skill 3-seed SmolVLA shared-room study from 12-skill sequential tuning (`4.4%`) and disjoint $\pi_{0.5}$ replay; reconciled Table 8's last row.
2. **Supplement retraction notes (`C2`):** Added explicit retraction notes for `H-R49B-8` / `H-R50A-6` (and `H-R48B-7` wrist-mask asymmetry) in `docs/REVIVAL_PROVENANCE.md` and `README.md`, and noted in Table 3 that `3,024` paired continual records include `396` from the retracted Joint-3× arms.
3. **Label-free fixed Axis-1 parser (`C3`):** Rewrote the fixed-parser block in `experiments/revival_r69_posthoc_checks.py` to reconstruct the exact Axis-1 note string from `scene_manifest.json` (`t_rank`, `target_phrase`, `companion_phrase`) and parse `"cleared from the table"` strictly from the note text with zero access to `gt_a` or `gt_b` (reproducing `0.825` Axis 1 / `0.6417` pooled).
4. **Complete raw/formula nominal-vs.-shifted splits (`C4`):** Reported all 6 raw/formula splits in §2.3 (`4B raw 12/36->56/144`, `form 4/36->24/144`; `9B raw 0/36->1/144`, `form 2/36->11/144`; `7B raw 19/36->58/144`, `form 8/36->24/144`) noting modest rises in 4/6 cells vs. sharp typed-image jumps.
5. **18-room vs. 10-room verifier labels (`C5`):** Explicitly separated 10-room (`0.939 / 0.771 / 0.794`) from 18-room (`0.944 / 0.815 / 0.812`) unseen-room AUROCs in §4.3, and printed 24-scene `U` (`+0.382` vs. `+0.194`) beside `scene Holm p = 0.119`.
6. **Wrist arm names (`C6`):** Corrected `"active 0.901"` -> `"passive+active fusion 0.901 (50% Object, 0.325 proxy; active-only 0.896)"` in §4.3 and aligned all four named arms in Table 12.
7. **Fig. 6b rounding, ticks, bracket & `R60` removal (`C7`, `C8`, `C14`):** Fixed `Always-Nominal` to `-0.19`, changed x-ticks to `[-0.2, 0.0, 0.2, 0.4]` (zero collision), noted bracket includes offline top bar (`oracle*`), and removed `R60` from Fig. 5b caption and Fig. 6b label (`1-VLM multi (prior*)`).
8. **Table 4 bolding (`C9`):** Re-bolded the best functional values in Probe CV (`80.4`) and Zero-shot (`77.0`).
9. **`REDACTION_MAP.md` (`C10`):** Fixed the mid-sentence insertion cleanly in `experiments/revival_build_supplement.py`.
10. **Frame reuse, LaWAM folds, partial Franka friction (`C11–C13`):** Clarified `80` unique verifier frames reused across `1,200` evals (`400` raw un-gated), noted LaWAM image-grouped folds can share rooms, and noted the partial `13/13` Franka friction run in App. D.
11. **Figure polish (`C14`):** Renamed Fig. 2b `"(b) Depth & mask probes"` and moved `−0.46/L` clear of the dashed line; moved Fig. 2c `68.5` clear of its line; moved Fig. 7b `33.3% floor` cleanly into the legend.
