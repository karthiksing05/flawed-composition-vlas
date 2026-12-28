# Round 53 Response: `paper/icml2027_main`

- **Updated paper commit:** `8a37d241352f5cf19937e6443e658e68cd5d2553` (`main`, pushed before this response file was written).
- **Updated artifact SHA-256 digests:**
  - `paper/icml2027_main/main.tex`: `7beafdbe37e6eeb6cdc05813008bbae7a8d5dbe77184453054089566637511b7`
  - `paper/icml2027_main/appendix_body.tex`: `e0d575fae4ec9a5516b0ae33580a08c13414fc991379f5707e06373256de0689`
  - `paper/icml2027_main/main.pdf`: `7dd10da5da4f1577b1442205db86be8476717c1fa943ad09d3d4d3e640b36c3b` (exact 8.00-page main body, 20 pages total, 0 Overfull warnings, 0 BibTeX/Citation/Reference warnings).
  - `paper/icml2027_main/supplement/icml2027_supplement.zip`: `63d268f05b3e6f79bda8983c7b08de52301e8c13ab176b1ff3ddf74821518557` (2,356 files, 10,157,106 bytes, 0 leaks; both bundled `scripts/revival_r69_full_stats.py` and `scripts/revival_r69_posthoc_checks.py` executed cleanly in a standalone unzipped directory).
- **Scope note:** Text, figure, table, post-hoc script, and supplement revisions only; no new GPU rollouts were run in this round.

---

## A. Fatal Flaws

### A1. Retracted invalid `Joint-3x` continual-control comparison (`+0.537`) and reported correctly letter-tagged null result
- **Resolved in §6, Fig. 6b, and Table 7 (`tab:app_continual_crn`).**
- Retracted the `+0.537` continual isolation claim in §6, removed the invalid `Shared S1+Typed 9B (-0.43)` bar from Fig. 6b (replaced with the valid `Always-Nominal (-0.18)` row), and removed the invalid `Shared System 1 Joint-3x + Typed 9B` row from Table 7 with an explicit retraction note in the Table 7 caption documenting the integer-vs.-letter `[TASK_<id>]` prompt-tag bug.
- Reported the correctly letter-tagged comparison (`r48_b`, `H-R48B-7`) in both §6 and Table 7 caption: isolated `-0.108` vs. Joint-3× `-0.101` (`p = 0.919` n.s.; per-episode `-0.139` vs. `-0.148`, `71` vs. `70/216`).

### A2. Narrowed closed-loop claims and disclosed benchmark reuse
- **Resolved in Abstract, §4.1, Table 1 caption, and §8 (Limitations).**
- Explicitly noted that the LIBERO/SimplerEnv benchmarks were reused across iterative verifier design rounds (`M6`), that Algorithm 1's extensions are never run jointly, and that the LIBERO win over Naive compares a 7-stream multi-view verifier + target phrase against single-image 448-px Naive without the target phrase.

---

## B. Major Flaws

### B1. Verifier CV checkpoint selection on held-out fold and 5-fold ensemble disclosed
- **Resolved in §3.1, App. A, Table 3, and Table 6 caption.**
- Disclosed explicitly that each outer fold selects its best-AUROC checkpoint on its own held-out fold (making trained CV AUROC `0.874–0.908` and Platt scaling optimistic relative to unselected zero-shot 2-view `0.930`) and that deployed verifiers average all 5 fold models as an ensemble.

### B2. Continual-control task screen disclosed
- **Resolved in §4.3 and Table 7 caption.**
- Disclosed explicitly that the four continual tasks `{24, 25, 56, 59}` were screened as the top 4 of 12 ranked by isolated-adapter SR on the same seeds, conditioning all Table 7 SR and $U$ values on adapter-feasible tasks.

### B3. LIBERO visual-input mismatch and offline 5-view zero-shot disclosed
- **Resolved in Abstract, Table 1 caption, §4.1, and §8 (Limitations).**
- Disclosed beside the LIBERO comparison that Naive receives one `448`-px image without the target phrase while VF-RUA receives target phrases + 7-stream multi-view crops, that Naive achieves higher clean SR (`80%` vs. `75%`), and that the live zero-shot arm (`p = 0.0081`) is the weak 1-view variant (`14/40` FH) whereas 5-view (`1/40` FH) was scored offline only.

### B4. Corrected "by construction" to gate decisions only (not scalar $U$)
- **Resolved in Abstract, §1, §4.1, §4.2, §8, and App. D.**
- Removed `"matching on scalar U by construction"` everywhere; stated instead that No-LLM and VF-RUA share identical `80/80` clean/deleted (LIBERO) and `80/80` clean/absent (SimplerEnv) **gate decisions** when System 2 follows Rule 1, while explicitly noting in §4.2 that SimplerEnv clean rollout nondeterminism (`4/40` successes) makes the equal scalar $U$ totals an offsetting outcome rather than a construction.

### B5. Scoped shifted-gain refusal strictly to typed-image prompt; reported raw/formula splits and explicit text presence cue
- **Resolved in Abstract, §2.3 (renamed "Single-Token Prompting Failures and Typed-Image Refusals"), Fig. 2c, and §8.**
- Stated explicitly that the text arm tells the model the target is **PRESENT**, that 4B/9B never halt without an image, and that shifted-gain HALT jumps occur **specifically on the typed-image prompt**, reporting all raw/formula nominal-vs.-shifted splits (`7B raw 19/36 -> 58/144`, `7B formula 8/36 -> 24/144`, `4B raw 12/36 -> 56/144`, `4B formula 28/180`, `9B raw 0/36 -> 1/144`).

### B6. Replaced blanket "trained probing leads" with variant-specific reporting and complete in-room utilities
- **Resolved in Abstract, §1, §4.3, and §8.**
- Specified that only **`1-VLM multi-tile`** leads AUROC on 85 unseen rooms (`0.985`, yet `11/85` FH vs. `7/85` for untrained 5-view at `0.958–0.960`, while trained dual-view `0.944` trails untrained 5-view) and 36-frame clutter (`0.958`, while trained Layer-32-only `0.736` and static fusion `0.760` trail untrained 5-view LSE `0.809`).
- Reported **all** in-room continual utilities in §4.3, including those where in-room calibration hurts (`2-view +0.176` vs. `+0.231` disjoint, `5-view max +0.194`, `5-view LSE +0.167`, `1-view +0.194`, `g+max +0.222`, `dual-view +0.306`, `multi-tile +0.306`), and aligned the Abstract clutter zero-shot range to `0.656–0.809`.

### B7. Fixed $p$-value attribution in §4.3 and reported opposite-direction unseen-room tests & Grounding DINO tie
- **Resolved in §4.3.**
- Attached `scene Holm p = 0.119 n.s.` to the actual tested contrast (**Layer-8 + DINOv2 `+0.333` vs. Typed 9B `+0.111`**), reported that Layer 32 (`0.944`) significantly beat Layer 8 (`0.815`) and Layer 8 + DINOv2 (`0.812`, `Holm p = 0.002` each) on 85 unseen rooms, and reported that Typed 9B tied Grounding DINO (`p = 1.0`).

### B8. Continual-learning router accuracy, separate 8-skill EWC/O-LoRA benchmark, and degenerate EWC disclosed
- **Resolved in §2.2.**
- Disclosed router accuracy (`77.4%`, `557/720`, with one task misrouted `60/60`), task-level isolated vs. Joint-3× `p ≈ 0.065`, base replay share (`25–33%` in shared arms vs. untouched weights in isolated), and separated the 8-skill 3-seed study (`isolated 44% = 53/120`, EWC `0/120` flagged degenerate `0/15` on last task, EWC+replay `12/120`, O-LoRA `0–1/120`, O-LoRA+replay `21.7%`) from the 12-skill study.

### B9. Fixed clipping causality on online LIBERO raw vs. compensated VF-RUA
- **Resolved in Fig. 5c caption and §5(c).**
- Corrected wording to state that the `$0.35\times$` gain shift itself drops online LIBERO raw `80% -> 15%`, while pre-gain `[-1, 1]` clipping caps the compensated VF-RUA arm at `45%` (from `75%`).

---

## C. Minor Flaws & Provenance Findings

1. **Frozen motor $\ell_1$ arm set (`C1`, Prov 3):** Separated `0/6 registered frozen motor arms beat median \ell_1=0.144 (best 0.147)` from the 7th 100%-JSON arm (`0.145`) in §2.1 and Table 4 caption, and removed bolding from the failed KI row in Table 4.
2. **Fig. 1a chance line (`C2`, Prov 7):** Updated from `51.1%` to `50.0%`.
3. **Fig. 5a/5c wording (`C3`, Prov 8):** Added `(n.s.)` on Fig. 5a's `+17.4 pp/dec` annotation and changed Fig. 5c caption `"JSON-sourced"` -> `"from summary JSONs"`.
4. **§5(b) wording (`C4`):** Corrected `"clutter AUROC"` -> `"four-suite/clutter AUROC"`.
5. **Table 7 caption & row count (`C5`, Prov 9):** Updated to 17 valid rows and noted `1-view` and `dual-view` rows report `disjoint / in-room` $U$ (omitting 24-scene values for compactness).
6. **Multi-depth label cleanup (`C6`):** Updated Fig. 1c (`frozen-feature verifier`), Fig. 6a (`Multi-stream gating`), and Table 6 caption (`frozen-feature visual verifiers`).
7. **Fixed-parser JSON backing (`C8`):** Added `cf_fixed_rule_parser_axis1_flip` (`0.825`) and `cf_fixed_rule_parser_pooled_flip` (`0.6417`) computation from `r69_embodied_reasoning_records.json` into `experiments/revival_r69_posthoc_checks.py` and `results/revival/r69_audit/r69_posthoc_checks.json`, and updated Fig. 7a to read both values directly from that JSON.
8. **Supplement `REDACTION_MAP.md` (`C9`, Prov 12):** Documented the path-resolution patch on bundled `scripts/revival_r69_full_stats.py` explaining its hash difference vs. `prereg/revival_r69_prereg.md`.
9. **System 2 planner latency (`C10`, `M9`):** Reported `2,437 ms` System 2 JSON latency alongside verifier latencies (`309.2 ms`, `506.6 ms`, `~816 ms` sequential sum) in §3.1, §6, App. A, and Table 3.
10. **Figure layout & label polish (`C11`, Prov §5):** Cleared `68.5`/`49.1` and `−47.2` box in Fig. 2c, repositioned `Online LIBERO VF: 45%` in Fig. 5c, moved `33.3% floor` clear of Q3VL bars in Fig. 7b, cleared `20`/`45` in Fig. 7a, and changed Table 3 float to `[ht!]` so it does not float above the Appendix heading.
11. **Additional minor corrections (`C12`, Blind Minors 1, 5, 7, Prov 6, 11, 13):** Fixed stitched wrist sentence in §4.3 (`0.885 -> 0.897` with `60%` Object / `0.338` proxy vs. `0.901` active with `50%` Object / `0.325` proxy); fixed `"30 test scenes, 3-fold inner CV"` in §2.2; fixed `"10 Sawyer tasks, 4-DoF control"` in §4.2; fixed 116-row recall `n = 13–255` and `"confidence bounds"`; fixed double negative `"reduces typed accuracy by 19.4–57.4 pp"`; noted `Always-Halt = 0` beats both online raw (`-0.200`) and suite-scaled raw (`-0.025`); and removed internal run codes (`r49_b`, `r63`, `PR37-A`, `stage1_openvla_oxe`, `CrossAttnActionExpert`, `R60`) from the main text.
