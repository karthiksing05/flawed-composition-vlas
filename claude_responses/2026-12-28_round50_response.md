# Round 50 Rebuttal Response — "VF-RUA: What Should Be Embodied in Robot-Use Agents?"

- **Updated paper commit:** `7950d2949` (`main.tex` `45fa7e49`, `appendix_body.tex` `8a1b44be`, `main.pdf` `59632f53`, `icml2027_supplement.zip` `f2d88e39`)
- **Compiled layout:** Exact **8.00-page** main body (`P01–P08`), **19 pages total** (`< 20`), `0` Overfull warnings, `0` BibTeX/Citation/Reference warnings (`90/90` references cited), `0` supplement leaks (including `0` hits for `reviewer objections?`).

We accept every factual finding in Round 50 (`A1–A3`, `B1–B11`, `C1–C15`, `P1–P11`). Rather than defending an overclaimed quiz or conflated exports, we revised the manuscript, figures, appendix, bibliography, and supplement so that every claim stays strictly inside what the verified data actually supports.

---

## A. Fatal Flaws (A1–A3)

### A1 & A2. PR69-C keyword-list regex, Axis-1 parser bug, Axis-1 forced 0.0%, and Axis-3 circularity — **RESOLVED BY RETRACTION & HONEST DIAGNOSTIC REPORTING**
- **Retracted from Abstract, Intro, §4.3, and Conclusion:** Removed the claims that frozen reasoning is "needed (62.5% vs. 20.0%, p=0.0038)", that "vision-free text collapses to 0.0% (p=0.0082)", that "deterministic code leads at 90.0% (p=0.031)", and that "pixels are neutral on qualitative safety". Removed all six post-hoc uncorrected per-axis p-values from the paper (`B1/P9`).
- **Honest reframing (`§4.3`, `Appendix D`, `Table 11`, `Fig. 7a`):** PR69-C is now reported transparently as a **diagnostic counterfactual audit** whose pooled preregistered hypotheses failed (`H-R69-4` comparing VF-RUA vs. note-aware rule and Naive image, `H-R69-5`, all Holm `p = 1.0`, alongside earlier preregistered `H-R68-3/4`, no longer relabeled "exploratory"). We explicitly disclose every artifact and frozen-LLM failure:
  - Axis 1: `text_only_raw` receives neither image nor `p_comp` (forcing `0.0%` by construction); `_note_aware_rule_parser` had a literal `"only if"` substring bug capping it at `40.0%` (`82.5%` if fixed on recorded scores); and VF-RUA itself fails `0/20` on `"only if cleared"` twins (`16/20` on `"also present"`).
  - Axis 2 (20 distinct unrendered notes repeated across 2 inits with 19/20 VF-RUA agreement, no human agreement): the rule parser's `20.0%` reflects a short 7-phrase keyword regex matching `4/20` notes, contract-free LLMs already score `57.5–60.0%` vs. `62.5%` VF-RUA, and VF-RUA executes on `9/40` (`22.5%`) unsafe notes.
  - Axis 3: the `90.0%` rule mirrors the label generator without reading notes (`schema_only 90.0%`), jaw apertures (`max(8, w+2.5)`/`max(1.5, w-1.8)`) and the `0.02` z-jam are synthetic (`B9/P3`), and VF-RUA's typed template lowers text-only accuracy from `80.0%` to `62.5%` (`-17.5 pp`).

### A3. Title/thesis alignment with actual closed-loop & connector-drift evidence — **RESOLVED**
- **Connector drift (`Abstract`, `§2` heading, `Conclusion`):** Reframed accurately around **shared vision-language connector updates** rather than motor actions alone, noting explicitly that both motor-trained (`50.2%`) and motor-free JSON (`53.8%` vs. `79.1%` Qwen3.5-4B) collapse REL-680 when `visual.merger` is unfrozen, alongside LaWAM Layer 15 (`59.7%` vs. `85.4%` Qwen3-VL-2B base, fixing `C3`).
- **Closed-loop deterministic finding (`Abstract`, `§1`, `§4.1`, `Conclusion`):** Explicitly foregrounded the verified empirical result that **deterministic visual and kinematic contracts drive closed-loop gains**—matching the full LLM stack identically on online LIBERO (`+0.200`) and SimplerEnv (`+0.213`). Removed the "handles unseen paraphrase" claim (now stated plainly as 1 episode on LIBERO, `25/40` vs. `24/40` No-LLM and raw `\pifive{}`, untested, and `28/40` vs. `28/40` on SimplerEnv).

---

## B. Major Flaws (B1–B11) & Provenance Items (P1–P11)

- **B1 / P9 / P10 (Abstract post-hoc subgroup & failed registered hypotheses):** Abstract now directly reports the failed pooled counterfactual audit (`Holm p = 1.0`) and frozen-9B failures (`0/20` inverted preconditions, `22.5%` unsafe notes), with zero post-hoc uncorrected per-axis p-values. `H-R68-3/4` and `H-R69-4/5` are accurately labeled as failed preregistered hypotheses (`§4.3`, `Appendix D`).
- **B2 (Hidden VF-RUA failures):** Explicitly reported in `Abstract`, `§4.3`, `Limitations`, and `Appendix D`: `0/20` on `"only if cleared"` companion twins, `9/40` (`22.5%`) unsafe executions on Axis 2, contract-free LLM `57.5–60.0%` on Axis 2, and `-17.5 pp` drop (`80.0% -> 62.5%`) from VF-RUA's typed template on Axis 3.
- **B3 / P5 (Omitted `zs_2view_dual` & 36 continual frames):** Added `zs_2view_dual` (`0.924` LIB40, `0.890` Object, `0.916` 85-room, `0.986` SimplerEnv, `0.767` CRN, disjoint $\tau=0.50$ offline `U = +0.232`, `9/12` del, `3/24` FH) to **Table 6**, **Table 7**, **§4.3**, and **Appendix C**. Explicitly stated `crn_test` consists of **36 distinct frames** (`24` intact, `12` deleted across 2 rooms) rolled out over `216` episodes/arm.
- **B4 / P5 / P7 ("View-matched" mislabel):** Removed all `"view-matched"` claims from `main.tex` (verified via grep) and `Appendix C`. Explicitly specified view counts everywhere (`1-view global`, `2-view dual`, `5-view crops`, `7-stream multi-tile [dual + 5-view]`) and clarified that SimplerEnv `1.000` AUROC is **1-view** zero-shot (while 2-view/5-view reach `0.986–0.994` with `9–10/40` FH at $\tau=0.50$).
- **B5 / P4 (`+0.370` export conflation):** Separated the two multi-tile exports explicitly across `§4.3`, `Table 6`, `Table 7`, and `Appendix C`: `1-VLM multi-tile (10-rm export)` gives `0.958` AUROC and `U = +0.306` under **both** disjoint $\tau=0.50$ and in-room $\tau=0.455$ (`0/24` FH), while `1-VLM multi-tile (R60 export)` gives `0.948` AUROC and `+0.370` at in-room $\tau=0.659$ (`2/24` FH). Also separated `1-VLM dual-view (R57)` (`0.928/0.964`, LOLO `[0.174, 0.175]`) from `1-VLM dual-view (10-rm export)` (`0.906/0.954`, LOLO `0.155`).
- **B6 (Benchmark target phrase in Tables 1–2):** Explicitly disclosed in `§3`, `Table 1` caption, `Table 2` caption, `Appendix A`, `Limitations`, and updated **`fig1_vf_rua_overview.pdf`** (removed `"(zero meta)"` from Box 1 and annotated `"Target query (meta T1-2; parse T12)"`).
- **B7 (Evaluated system scope & prompt vs. code gate):** Explicitly clarified in `§3` that Tables 1–2 evaluate the core initial-frame verifier + 1D sweep + `EXECUTE`/`HALT` loop (with `p_pres < tau` enforced via prompt Rule 1 in `VF-RUA` and directly in Python code in `No-LLM`), while wrist `PROBE`, mid-episode checks, and 3-axis+guard are isolated separately with their exact costs reported right in `§4.2–4.3` (wrist proxy `0.350 -> 0.338`, mid-episode intact SR `85 -> 75%` and displaced SR `35 -> 25%`, guard anisotropic `97 -> 91%`).
- **B8 (`fig5_empirical_scaling.pdf` Panel c):** Updated `fig5` Panel (c), its caption, and `§5` to explicitly label the unclipped suite-scaled 3-benchmark mean (`VF-RUA unclipped (-0.5 pp/oct)`) AND overlay open-diamond markers for saturated online LIBERO (`75% -> 45%` at `0.35x`, labeled `"Online sat. LIBERO: 45%"`).
- **B9 / P3 (Synthetic jaw/jam & constant `[1,1,1]`):** Explicitly disclosed in `§4.3`, `Appendix D`, and `Table 11` caption (`max(8, w+2.5)`/`max(1.5, w-1.8)` jaw apertures, constant `[1,1,1]` on Axis 1, typed `0.02` z-jam on 20 Axis-3 twins).
- **B10 / P8 (Amendments 4 & 11 and two-phase LIBERO execution):** Retracted the "zero deleted/rerun outputs" phrasing and explicitly disclosed Amendment 4 (condition-label fix in PR69-D), Amendment 11 (output-informed prompt/resolution alignment regenerating `live_online_gates.json` prior to any rollout), and the two-phase `512²` gates -> `256²` rollouts LIBERO pipeline in `§4.1` and `Appendix A`.
- **B11 (Missing 2026 citations):** Added verified citations for **`jin2026stage`** (*STAGE/VISA*, EMNLP 2026 Findings, `arXiv:2609.13458`) and **`hou2026conflictvla`** (*ConflictVLA-Bench*, `arXiv:2609.31792`) in `references.bib` and `§7`.

---

## C. Minor Flaws (C1–C15)

- **C1 / P6:** Fixed LIBERO cost-sensitivity reporting in `§4.1` and `Appendix B`: VF-RUA and No-LLM stay #1 across all `c` and `c_fh`, while matched Naive overtakes pure 1-view ZS 9B at `c = 0.5` (`+0.150` vs. `+0.144`) and `c_fh = -1.0` (`-0.100` vs. `-0.150`); removed the inverted `>` sign.
- **C2:** Fixed `Fig. 3a` caption (`72.5% vs. 75.0%` on clean and `0.35x` stated explicitly alongside top `U = +0.225`).
- **C3:** Fixed Abstract LaWAM baseline (`59.7%` vs. `85.4%` Qwen3-VL-2B base).
- **C4:** Fixed LIBERO-10 clean timeout breakdown in `§4.1` (`8/10` raw/Naive, `7/10` raw+sweep, `5/10 + 2` FH gated).
- **C5:** Updated 85-room false halts for the `0.985` multi-tile export to `11/85 (12.9%, 22.0% CP UCB)` in `Limitations` and `Appendix C` (distinguishing the earlier R60 `0.984` export's `10/85 = 11.8%`).
- **C6:** Disclosed SimplerEnv `1-VLM dual-view` live `40/40` clean accept thin margin (`0.15521` vs. `tau = 0.155`) alongside offline PR69-D `34/40` in `§4.2` and `Appendix C`.
- **C7:** Clarified in `Table 2`, `§4.2`, and `Appendix A` that SimplerEnv `"absent"` queries a non-present object on an unchanged scene (appending the prompt to the menu).
- **C8:** Computed and reported SimplerEnv `VF-RUA 1-VLM LOLO (+0.213)` vs. `matched Naive (+0.125)` 10-layout raw `p = 0.188` (n.s., `§4.2` & `Appendix B`).
- **C9 / P11:** Added exact verbatim **`SYS_NAIVE_MATCHED`** to the Appendix A prompt box, and disclosed the full SimplerEnv No-LLM prohibition regex (including `do nothing`, `leave .* untouched`, `refrain`, noting `do nothing` matches one scope prompt opening).
- **C10 & C11:** Disclosed 20 distinct notes (19/20 init agreement) and lack of human-agreement study in `Appendix D`.
- **C12:** Removed `"PR69"` from `main.tex` (verified via grep) and expanded `leave-one-layout-out (LOLO)` in `Table 2` caption before first use.
- **C13:** Scrubbed `"reviewer objections"` in `experiments/revival_build_supplement.py`, added `r"reviewer objections?"` to the leak assertion, and rebuilt `icml2027_supplement.zip` (`2,354` files, **`0` leaks**).
- **C14:** Changed unconfirmed CoRL 2026 venues for `zhao2026infovla`, `he2026lifelongvla`, and `zhang2026prts` to `arXiv preprint` in `references.bib`.
- **C15:** Tightened prose cleanly back to an exact **8.00-page** main body and **19 pages total** (`0` Overfull/BibTeX warnings).
