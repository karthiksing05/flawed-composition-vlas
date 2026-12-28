# Round 51 Response: `paper/icml2027_main`

- **Updated paper commit:** `fb75e818453ec3d22a9f67e6c0282faf3042cf67` (`main`, pushed before this response file was written).
- **Updated artifact SHA-256 digests:**
  - `paper/icml2027_main/main.tex`: `4d8029120e82539377c9265f905abea5e443ae504ea30a8a0fa98c80fcf44af3`
  - `paper/icml2027_main/appendix_body.tex`: `0ef51dcff559c97aec92fd09b86a7d832ce4a7a721bfc9cf573f6fb035a5f126`
  - `paper/icml2027_main/main.pdf`: `c5cdbc0f971a7426066dec4f6111051f808078552173392e58d04db683ac8210` (exact 8.00-page main body, 19 pages total, 0 Overfull warnings, 0 BibTeX/Citation/Reference warnings; 90/90 keys cited).
  - `paper/icml2027_main/supplement/icml2027_supplement.zip`: `861c06a3dd97d78b8b532223ed5be84a70461c416e88b5c241159658a1a20b41` (2,356 files, 10,155,047 bytes, 0 leaks).
- **New reproducible post-hoc script & JSON (preserving locked SHA-256 of `revival_r69_full_stats.py`):**
  - `experiments/revival_r69_posthoc_checks.py`
  - `results/revival/r69_audit/r69_posthoc_checks.json`
- **Scope note:** Text, figure, table, post-hoc verification script, and supplement revisions only; no new GPU rollouts were run in this round.

---

## A. Fatal Flaws

### A1. Asymmetric presence prompt and HALT over-abstention ("pixel-coupling tax" retracted)
- **Resolved in Abstract, §1, §2.3, Fig. 2c, Fig. 7b, Table 9, §8, and App. D.**
- Dropped the confounded "pixel-coupling quantitative tax" framing everywhere.
- Disclosed explicitly that the image arm must simultaneously verify object presence while the text-only arm states that the target is present, and `D) HALT` is scored wrong.
- Reported the exact `r49_b` breakdown in §2.3, Fig. 2c caption, and App. D: Qwen3.5-4B's $-47.2$~pp drop consists of `84/108` HALTs and only `1` wrong controller (vs. `34` wrong controllers in text-only); Qwen3.5-9B's `22` lost answers include `14` HALTs; and Qwen2.5-VL-7B shows zero drop (`58.3%` image vs. `57.4%` text).
- Rebuilt `fig2_mechanistic_foundations.pdf` Panel (c) ("Presence-prompt drop") to plot the Qwen2.5-VL-7B text point (`57.4%`), annotate `−47.2 (84 HALT)`, and remove the old "Pixel tax" title; rebuilt `fig7_epistemic_contracts.pdf` Panel (b) ("Presence-prompt drop") with a `33.3%` reference line and updated caption.

### A2. Untyped prompting fails near the 33.3% floor with or without pixels; decoding and precomputed speeds disclosed
- **Resolved in Abstract, §2.3, Fig. 2c, Fig. 7b, Table 9, and App. D.**
- Added both `Raw txt` and `Rule txt` columns to Table 9 (`tab:app_r63_scale`) showing `30.6–38.0%` raw text and `33.3–34.3%` rule text vs. `6.5–37.0%` raw image and `0.0–33.3%` rule image.
- Explicitly stated the `33.3%` always-$1.0\times$ floor, single-token decoding (`enable_thinking=False`, first-token `A/B/C/D` argmax), and that the typed prompt precomputes each option's effective speed so no inverse-gain arithmetic remains.

### A3. Credit separation between visual gates and kinematic sweeps; Always-Halt = 0.000; Algorithm 1 scope
- **Resolved in Abstract, §1, Fig. 1d, §3, §4.1, and §8.**
- Separated the visual presence gate from kinematic scaling everywhere: explicitly stated that $U$ depends only on clean and deleted outcomes (raw $\pi_{0.5}$ and raw + body sweep both score $U = -0.200$, so kinematic scaling contributes `0` to $U$).
- Added `Always-Halt = 0.000` in the Abstract, §4.1, and Fig. 1d (`Always-Halt=0` reference line beating raw `-0.200` and Naive `-0.100`).
- Stated explicitly in §3 that Tables 1–2 evaluate the core initial-frame verifier, 1D sweep, and `EXECUTE/HALT` loop (with target phrases supplied to verifier arms), while zero-metadata parsing (Table 12), wrist `PROBE`, mid-episode re-checks, and 3-axis+guard are isolated separately in §4.2–§4.3 and App. D.

---

## B. Major Flaws

### B1. Conflicting PR37-A and null VCS-340 disclosed
- **Resolved in §2.1 and App. A.**
- Disclosed the earlier PR37-A frozen-connector run (`67.4%` motor CV at `3e-4` with text proprioception and a weak action head, vanishing at `1e-4`) in §2.1 and App. A.
- Reported registered primary `VCS-340` for OpenVLA-OFT vs. Prismatic-7B (`92.9%` vs. `95.3%`, $p = 0.229$ n.s.) alongside REL-680 (`51.8%` vs. `66.8%`) in §2.1, and replaced "show the same collapse" with "show sharp REL-680 drops without connector-only controls".

### B2. REL-680 composition disclosed accurately
- **Resolved in §2.1.**
- Specified all four 170-item axes of REL-680 (`170` each of left/right swap, depth swap, presence conjunction, and negated absence across 85 unseen rooms; chance `51.1%`) rather than calling it purely abstract geometry.

### B3. Connector-drift learning rate, training details, LaWAM joint updates, and equivalence bounds
- **Resolved in Abstract, §2.1, Fig. 2a, and App. A.**
- Scoped collapse to chance explicitly to `3e-4` and reported the `1e-4` range (`68.4–73.8%`) in Abstract, §2.1, and Fig. 2a caption.
- Disclosed rank-16 LLM LoRA, bf16 merger AdamW, 5 LIBERO-Goal tasks, and 1,500 steps in §2.1.
- Replaced the blanket $\pm 5$~pp equivalence claim with exact range `76.6–79.4%` and disclosed that `2/6` frozen Layer-32 cells have 90% CI lower bounds of `-5.6`/`-5.9`~pp.
- Attributed LaWAM's Layer-15 drop (`85.4% -> 59.7%`, 4-wd sweep) explicitly to joint updates across vision (`83.8`), LLM L0–15 (`123.0`), and merger (`58.2`).

### B4. Dropped "matching identically" below scalar $U$
- **Resolved in Abstract, §1, §4.1, §4.2, and §8.**
- Replaced "matching full LLM stacks identically" with "matching full LLM stacks on scalar $U$".
- Reported exact non-$U$ differences in §4.1 (LIBERO: `+2` eps at `0.35x` [`45%` vs. `40%`] and `+1` ep on paraphrase [`25/40` vs. `24/40`, `25%` vs. `10%` abstention]) and §4.2 (SimplerEnv per-task $U$: No-LLM `+0.30, +0.15, +0.40, 0.00` vs. LOLO `+0.20, +0.35, +0.30, 0.00`; Table 2 shows `0.35x` `72.5` vs. `75.0` and `2.0x` `77.5` vs. `72.5`).

### B5. Simulator rollout nondeterminism disclosed
- **Resolved in §4.1 and §4.2.**
- Disclosed that identically gated clean episodes differ in `22/40` trajectories and `4/40` successes on SimplerEnv (placing `+0.225` vs. `+0.213` inside simulator noise) and `6/36` trajectories (`0` success differences) on LIBERO.

### B6. Abstract comparator symmetry, SimplerEnv vs. Naive $p = 0.188$, target phrases, and trained dual-view `0.906`
- **Resolved in Abstract and §4.2.**
- Added SimplerEnv VF-RUA vs. matched Naive (`+0.213` vs. `+0.125`, $p = 0.188$ n.s.) directly into the Abstract alongside vs. raw (`-0.225`, $p = 0.0098$).
- Included target-phrase disclosure directly in the Abstract ("passing target phrases to verifier arms") and reported trained dual-view `0.906` right alongside `5-view zero-shot` vs. `multi-tile` (`0.896` vs. `0.882`; trained dual-view `0.906`).

### B7. Fixed rule wins pooled counterfactual audit (`64.2%`); safe-note halts (`7/40`) and `18/20` action agreement disclosed
- **Resolved in §1, §4.3, Table 11, Fig. 7a, §8, and App. D.**
- Reported the fixed rule parser's `82.5%` Axis 1 and **`64.2%` pooled** score (exceeding VF-RUA's `55.0%`) in §4.3, Table 11 caption/row, Fig. 7a (open diamonds `83*`/`64*` above `Rule* (bug)`), and App. D.
- Unbolded `55.0` in Table 11 (only `90.0` in Axis 3 remains bolded), and placed the exact synthetic jaw/jam formulas ($\max(8, w+2.5)$, $\max(1.5, w-1.8)$, constant $[1,1,1]$ on Axis 1, $z=0.02$ jam) directly inside the Table 11 caption (fixing the Round 50 provenance discrepancy).
- Reported both `9/40` (`22.5%`) unsafe executions AND `7/40` (`17.5%`) safe-note halts (`37.5%` affordance error), plus both `19/20` flip agreement and `18/20` action agreement across initializations.

### B8. Multiplicative gain cancellation vs. non-multiplier boundaries
- **Resolved in §4.2, Fig. 5c, and App. D.**
- Explicitly disclosed that Meta-World and the 3-axis Sawyer/Franka study clip after `act * scale * g` and SimplerEnv scales without pre-gain clipping, canceling multiplicative gains by construction (whereas pre-gain `[-1, 1]` clipping on online LIBERO drops `0.35x` to `45%`), and highlighted that sweeps trail raw Sawyer on `5x` damping (`75%` vs. `90%`) and `0.3x` friction (`86%` vs. `94%`).

### B9. Room/task-level depth tests and skill-interference $p$-values
- **Resolved in §2.2, Fig. 2b, and App. A.**
- Reported room-level Holm $p = 0.008$ for merger $\to$ Layer 8 alongside non-significant Layer 8 $\to$ Layer 32 task-level Holm $p = 0.070$ and room-level Holm $p = 0.201$, room-level fgIoU Holm $p = 0.682$, MLP peak at Layer 16 (`73.4%`), and that no Qwen layer beats the blind-camera $\delta_1$ prior (`73.7%`).
- Reported registered `H-R43A-3` `p = 0.100` n.s. (6 seeds) alongside 12-seed `p = 0.015`, untouched base weights (`93.3%` vs. `82.5/76.7/74.6%`), `5` demos/task, and clean replay vs. no-replay separation for EWC (`0/120`) and O-LoRA (`0–1/120` no-replay; `21.7%` with replay).

### B10. Meta-World single-string halting and evaluation wording
- **Resolved in §4.2, Fig. 3b, and App. A.**
- Disclosed that empty, no-op (matching Rule 2), and OOS each reuse one fixed string across 10 tasks (`1` decision copied over `100` trials, where Naive also hits `100%`), paraphrase uses `1` phrasing/task (`n = 10` decisions), and replaced "2,000 rollouts" with "2,000 evaluated episodes incl. 0-step halts" / "(2,000 evals)" in §4.2 and Fig. 3b.

---

## C. Minor Flaws & Provenance Findings

1. **Double rounding `+0.232` -> `+0.231` (`50/216 = 0.23148`):** Fixed in §4.3, Table 7, and App. C (and zero-shot range `0.740–0.809` aligned across Abstract, §4.3, and App. C).
2. **Table 6 bolding:** Bolded `0.930` (Zero-shot 2-view) and unbolded `0.908` in the Pretrain CV column.
3. **§3 gain-gate wording:** Corrected to separate calibrated presence gates (`No-LLM` in code; `VF-RUA` via prompt Rule 1) from 1D/3-axis gain scaling governing actuation.
4. **Introduction wording:** Updated "damaged by shared motor weights or raw pixels" to "damaged by shared multimodal fine-tuning or raw-pixel prompting".
5. **R60 vs. 10-rm export labels:** Explicitly labeled `(R60*)` in Fig. 6b, `(R60 export)` in Fig. 6a/b caption, Fig. 5b caption, Table 9 caption, Table 7 caption/rows, and App. A; updated Table 7 caption to state that all 10-rm export rows (zero-shot, dual-view, multi-tile) use strictly disjoint $\tau = 0.50$.
6. **Fig. 5c hard-coded LIBERO values removed:** Removed hard-coded `97.5/92.5/97.5` completely from `revival_main_figures.py` `make_fig6_scaling()`. Panel (c) now plots ONLY live JSON curves: live 3-benchmark raw mean (`-31.3` pp/oct), live 2-benchmark post-scale unclipped mean (SimplerEnv + Meta-World: `-0.4` pp/oct), and live online saturated LIBERO (`75.0% -> 45.0%` from `r69_libero_summary.json`). Updated Fig. 5c caption and §5 accordingly.
7. **PR69 hypothesis reporting:** Reported all five registered PR69 hypotheses explicitly in App. D (`H-R69-1`, `H-R69-2`, and `H-R69-3` passed; `H-R69-4` failed; exploratory `H-R69-5` null).
8. **Table 7 trained dual-view export:** Added `1-VLM dual-view (10-rm export, \tau=0.50, No-LLM*)` (`50.9` SR, `4.2` FH, `75.0` del, `0.875` AUROC, `+0.296` / `+0.368` $U$) to Table 7 and cited `+0.296` in §4.3 and App. C.
9. **36-frame continual clutter sample size:** Noted explicitly in §4.3 ("36 distinct test frames: 24 intact, 12 deleted across 2 rooms, 216 eps/arm; no CI/significance test").
10. **Committed post-hoc script and supplement README:** Added `experiments/revival_r69_posthoc_checks.py` and `results/revival/r69_audit/r69_posthoc_checks.json` reproducing SimplerEnv `p = 0.1875` and `11/85` Clopper–Pearson 95% UCB (`0.2198` two-sided / `0.2051` one-sided) without altering locked `revival_r69_full_stats.py`; updated `experiments/revival_build_supplement.py` to bundle the post-hoc script/JSON and document the `r69` reproduction suite in `README.md`. Rebuilt `icml2027_supplement.zip` (`2,356` files, `0` leaks).
11. **Abstract & Figure 1 polish:** Split the dense parenthetical abstract sentence into clean standalone clauses and rebuilt `fig1_vf_rua_overview.pdf` as a 4-quadrant visual overview `(a)` motivation, `(b)` counterfactual regimes, `(c)` VF-RUA architecture, `(d)` online LIBERO & SimplerEnv $U$ with `Always-Halt=0` reference line.
