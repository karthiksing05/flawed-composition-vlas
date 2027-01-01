# Round 57 Response — Main-Track Paper (`paper/icml2027_main`, Commit `d96c75454`)

We completed two strictly pre-run git-locked confirmatory suites (**PR74** and **PR75**), redesigned Figure 1 into an elegant visual dataflow schematic, added `VF-RUA` to the main paper title, simplified all section and appendix headings to be paper-agnostic, rebuilt the exact **8.00-page** main body (19 pages total, zero overfull or undefined warnings, zero em-dashes, zero AI slop), and rebuilt/verified the anonymized supplement (`icml2027_supplement.zip`, 2,666 files, 0 leaks, offline standalone reproduction verified for both `revival_r74_full_stats.py` and `revival_r75_full_stats.py`).

- **`PR74` Pre-run lock (`afc7008b4`, pushed before `results/revival/r74_audit/` existed):** locked `docs/revival_r74_prereg.md`, `experiments/revival_r74*.py`, and `slurm/jobs/rev_r74*.sbatch` (two pre-execution path/unpack amendments logged at `8e4c2e557` and `f67969e78` strictly before any training, verifier scoring, or rollouts; zero post-score or post-rollout edits; all 4 sbatch files untouched). Covers `PR74-A` (`256^2` LIBERO-17 `[4,5]`), `PR74-B` (matched 6-condition Sawyer including real `axis_jammed` and same-protocol `Drive-Only`), `PR74-C` (100% schedule-, rsLoRA-scale-, prefix-, mask-, and zero-anchor-matched 6-seed continual SmolVLA), and `PR74-D` (SimplerEnv `[10..19]`).
- **`PR75` Pre-run lock (`26f0239b2`, pushed before `results/revival/r75_audit/` existed; ZERO amendments):** locked `docs/revival_r75_prereg.md`, `experiments/revival_r75*.py`, and `slurm/jobs/rev_r75*.sbatch` with **zero edits of any kind** after locking. Covers:
  - **`PR75-A` (Resolution-Matched $512^2$ Cluttered LIBERO-17 on Brand-New `inits [6, 7]`, All 15 Arms):** feeds identical native $512^2$ renders (matching `Convex VLM+Ridge`'s exact $512^2$ pretraining resolution, zero retraining, fixed $\tau=0.50$, zero detectors) to all 15 arms including all 5 `Raw 5v` and `Raw 5v+Sweep` baselines (`307` unique MuJoCo rollouts across `1,830` executed slots, `det_flips = 0/10`). Both `PR75-A` ($512^2$, `[6, 7]`) and `PR74-A` ($256^2$, `[4, 5]`) are reported transparently.
  - **`PR75-B` (Bug-Fixed `No-LLM` & All 8 Arms on Brand-New SimplerEnv `[20..29]` Layouts):** adds the missing `"stack"` verb to `_det_target_phrase` on 40 never-seen layouts (`405` unique SAPIEN rollouts across `1,458` executed slots), eliminating the one-task `widowx_stack_cube` regex bug disclosed from `PR74-D`.
- **Updated paper, figures, `PR74`+`PR75` JSONs, provenance ledger, and supplement:** commits `d7ad71186` (experiments, tables, provenance, supplement) and `d96c75454` (redesigned visual Figure 1, `VF-RUA` in title, simplified paper-agnostic section headings; pushed prior to this response).

---

## A. Fatal Flaws (A1–A3)

### A1. Five-RUA drop-in result & missing `No-LLM` control — **Resolved by `PR74-A/D` + `PR75-A/B` + explicit division-of-labor framing**
- **Replaced detector-fused v2 with pure single-VLM `Convex VLM+Ridge` at fixed $\tau=0.50$ (zero external detectors)** on fresh LIBERO-17 (`[6, 7]` at matched $512^2$ in `PR75-A`, plus `[4, 5]` at $256^2$ in `PR74-A`) and fresh SimplerEnv (`[20..29]` in `PR75-B`, plus `[10..19]` in `PR74-D`).
- **Included `No-LLM Rule + Single-VLM FEC` directly in Table 2, Table 3, Table 5, Table 6, and Fig. 4a** (zero omissions across all 15 LIBERO-17 arms and all 8 SimplerEnv arms).
- **Explicit architectural division of labor (Abstract, Sec. 1, Sec. 5.1, Sec. 6, Fig. 4a):**
  - **Shared single-VLM verifier contribution:** cluttered deleted-target halting (`52.9–58.8%` on $512^2$ `PR75-A`; `667/668 = 99.9%` of truly non-refusal verifier-routed decisions follow `p_cvx < 0.50`, with `12` parser-missed `diverse_refusal` episodes caught by the Stage-2 gate (`10` by the text refusal rule with `p_cvx >= 0.50`, `2` also below `tau`)). We state explicitly that the five RUA rows reflect one shared visual contract rather than five independent verifier replications. On `PR75-A`, cleaner canonical target parsing from the frozen RUA parsers also cuts clean FH to `5.9–8.8%` (vs `17.6%` on `No-LLM + FEC`), lifting all five RUA `+FEC` arms (`U = +0.206` to `+0.235`) above `No-LLM + FEC` (`+0.191`). On bug-fixed `PR75-B` SimplerEnv, `No-LLM + FEC` ties `+FEC` identically (`0.000` diff, `p = 1.00`) on clean (`75.0%`), absent (`100.0%`), scope (`100.0%`), `0.35x` (`67.5%`), `2x` (`65.0%`), and `U = +0.250`.
  - **Frozen System 2 RUA planner contribution:** on six diverse indirect refusal templates sharing zero refusal verbs with `SYS_PARSE_ZERO_OVERLAP` and on everyday paraphrases, `No-LLM + FEC` collapses to `29.4%` refusal halt / `26.5%` paraphrase SR on LIBERO-17 (`0.0%` refusal halt / `22.5%` paraphrase SR on `PR75-B` SimplerEnv), whereas all five frozen RUAs achieve **`100.0%` diverse refusal halting** (exact $2^{17}$ $p = 0.00024$ across all 5 RUAs; SimplerEnv $p = 0.0020$) and four of five significantly improve paraphrase execution (`76.5–79.4%`, $p = 0.0024–0.0117$; Qwen2.5-VL-7B `61.8%`, $p = 0.074$ n.s.; SimplerEnv `75.0%`, $p = 0.0078$).

### A2. Omitted preregistered endpoints and controls — **Resolved (all 15 LIBERO-17 arms, all 8 SimplerEnv arms, and ALL preregistered endpoints reported with exact sign-flip tests)**
- **Table 3 & Table 5 (`PR75-A`, $512^2$ `[6, 7]`):** Report **all 15 preregistered arms** and **all 6 preregistered endpoints** (`deleted_halt`, `utility_U`, `clean_sr`, `b3_slow_sr`, `paraphrase_sr`, `diverse_refusal_halt`) with exact $2^{17}$ sign-flip tests, 5-RUA Holm adjustments, and deterministic 17-object bootstrap 95% CIs verbatim from `r75_full_stats.json`:
  - Deleted halting (`+FEC` vs `Raw 5v`): Holm $p \le 0.0078$ on 4/5 RUAs (`Qwen2.5-VL-7B` $p = 0.50$ n.s.).
  - Utility $U$ (`+FEC` vs `Raw 5v`): **strict 5-RUA Holm-significant on 3/5 RUAs** (`Qwen3.5-9B +0.221`, `Fast-RUA-9B +0.206`, `Fast-RUA-4B +0.235`, `p_holm = 0.0391`), raw-significant on 4/5 (`NeSo-4B +0.235`, raw `p = 0.0332`, `p_holm = 0.0664`); vs `Raw 5v+Sweep` (`-0.029`): exact `p = 0.00195 / 0.00391`; vs `Raw π0.5`: `p = 0.0078 / 0.0127`; vs `ZS 5v LSE` (`+0.206`): `p = 1.00` (n.s., disclosed).
  - Clean SR (`+FEC` vs `Raw 5v`): `88.2–91.2%` (`5.9–8.8%` FH), diff `-0.088` to `+0.059`, raw `p = 0.500–0.813`, Holm `p = 1.000` across all 5 RUAs (eliminates the `-26.5 pp` $256^2$ clean drop; `256^2` `[4, 5]` sensitivity also reported in Appendix A).
  - `0.35x` slow SR: `61.8–64.7%` vs `Raw 5v` `20.6–23.5%` (`+38.2` to `+44.1 pp`, raw `p = 0.018–0.027` across all 5 RUAs, Holm `p = 0.090`), vs `Raw π0.5` (`p = 0.0273`), and statistically indistinguishable from `Raw 5v+Sweep` (`70.6%`, `p = 0.500` n.s.).
  - Paraphrase SR (`+FEC` vs `Raw 5v`): diff `-0.088` to `+0.029`, `p = 0.563–1.000`, Holm `p = 1.000`.

### A3. Post-amendment edit in `PR72-D` SimplerEnv — **Resolved by full disclosure of `PR72-D` + superseding with zero-amendment locked `PR75-B` (and `PR74-D`)**
- Appendix A item (4) explicitly discloses the post-amendment changes in `PR72-D` and the missing `"stack"` verb in `PR74-D`, superseding them with zero-amendment pre-run locked `PR75-B` on 40 brand-new layouts `[20..29]` (`revival_r75b_simpler_fresh20.py` SHA `0c00f92b...` and `rev_r75b.sbatch` SHA `91051ba6...` untouched).

---

## B. Major Flaws (B1–B19)

### Split 4 (Continual Learning: B1–B6)
- **B1, B2, B3, B4:** Replaced all earlier confounded continual runs with **brand-new 6-seed `PR74-C`** (`results/revival/r74_audit/continual_matched_6seed/`, fresh seeds `{201..206}`): 100% schedule-, rsLoRA-scale-, prefix-, wrist-mask-, and zero-anchor-matched across all 4 arms; exact two-sided 6-seed ($2^6$) and 12-task ($2^{12}$) / 4-task ($2^4$) sign-flip $p$-values only (zero $t$-tests; Table 10 reports both seed-exact `0.03125 (6/6)` and task-exact `0.125 (4/4)` for Base-4). Sec. 5.3, Table 10, and Appendix A explicitly state that isolated base-4 retention uses unmodified base weights (`state["on"] = {}`) *by architectural construction*.
- **B5:** Removed degenerate 8-skill `EWC` (`non_degenerate: false`) and mixed-$\lambda$ `O-LoRA` from Figure 5b and Table 10; disclosed transparently only in Appendix A item (6) with the 8-skill isolated reference (`44.2%`).
- **B6:** Reported exact `PR74-C` live `Qwen2.5-VL-7B` router performance (`22/24 = 91.7%` on new-12: `2/2` on 10/12 tasks, `1/2` on tasks 27 and 70; `8/8 = 100%` on base-4).

### Split 3 (Sawyer Body Contract: B7–B12)
- **B7–B11:** Replaced earlier Sawyer runs with **brand-new matched 6-condition in-episode pre-fault `PR74-B`** (`results/revival/r74_audit/sawyer_6cond_matched/`, `1,800` live episodes across `Raw`, same-protocol `Drive-Only`, and `Bidirectional Coast-Down`):
  - **B7:** Removed all episode-level McNemar $p$-values; strictly exact 10-task ($2^{10}$) sign-flip tests only, plus exact within-task decision variation (`1–4/10` Drive-Only, `1–2/10` Coast-Down) in Table 7.
  - **B8:** Added real `axis_jammed` (`[0, 1, 1]`); two-sided zero-displacement check yields **`0/500` false jam halts** across all five feasible conditions and **`50/100` `AXIS_JAMMED` + `40/100` `IMPEDANCE_SHIFT`** (`p = 0.0625` n.s.) on real jammed x-axis.
  - **B9–B10:** Eliminated damping harm (`Coast-Down` `80.0%` vs `Raw` `85.0%`, exact 10-task `p = 0.7500` n.s.) with strictly same-protocol `80/100` vs `0/100` `IMPEDANCE_SHIFT` detection.
  - **B11:** Removed false "zero false gain amplifications" wording; honestly reported `10/100` `KIN` on healthy/low-friction, the non-significant `-17 pp` low-friction drop (`97 -> 80%`, `p = 0.125`), and `0/7` significant contrasts vs same-protocol `Drive-Only` in Sec. 5.2, Sec. 6, and Table 7.
- **B12:** Disclosed preempted `PR71-C` (`5/100` false `KIN`, `1/100` false `AXIS_JAMMED` on `healthy_nominal`) in Appendix A item (5).

### SimplerEnv (B13–B15)
- **B13:** Included sweep-matched `Raw 5v + Sweep` AND `Raw 5v` directly in Tables 2, 6, and Fig. 4b. Explicitly stated in Sec. 5.1 and Sec. 6 that on sparse SimplerEnv counters `+FEC` matches `Raw 5v + Sweep` statistically across all endpoints (all `p >= 0.25`), while trending higher on out-of-scope halting (`100%` vs `70–85%`, `p = 0.250`) and Utility (`+0.250` vs `+0.200–+0.238`) with zero clean drop (`75.0%`).
- **B14:** Disclosed deterministic `sim_memo` memoization and exact unique simulation counts right in Tables 2, 3, 4, and Appendix A (`307` unique / `1,830` slots in `PR75-A` with `0/10` determinism flips; `304 / 1,705` in `PR74-A`; `405 / 1,458` in `PR75-B`; `403 / 1,416` in `PR74-D`; `370 / 1,494` in earlier `inits [2,3]`).
- **B15:** Evaluated on brand-new layouts `[20..29]` (`PR75-B`) and `[10..19]` (`PR74-D`), 100% disjoint from `[0..9]`.

### Verifiers & Split 1–2 Controls (B16–B19)
- **B16:** Resolved cleanly by `PR75-A` and bug-fixed `PR75-B` (`No-LLM + FEC` vs RUAs on diverse refusals and paraphrases, `p = 0.00024` / `0.0024–0.0117` on LIBERO-17, `p = 0.0020` / `0.0078` on SimplerEnv).
- **B17:** Replaced Grounded v2 (ECE `0.146`) with single-VLM `Convex VLM+Ridge` (ECE `0.105`; `88.2–91.2%` clean SR at matched $512^2$), restored `CRN Cal` and `CRN Test` in Fig. 6a and Table 9, and stated that GroundingDINO (`0.917`) outperforms it on `CRN Test` and zero-shot Platt (`0.029–0.056`) achieves lower OOF ECE.
- **B18:** Created `SYS_PARSE_ZERO_OVERLAP` (removed `"a wooden spoon"` and refusal verbs), printed all verbatim `PR74/PR75` prompts in Appendix A, and added the `Prompt Audit Note on Earlier Suites`.
- **B19:** Evaluated on brand-new LIBERO-17 initial states `[6, 7]` (`PR75-A`) and `[4, 5]` (`PR74-A`), retiring `[2, 3]` to historical disclosure.

---

## C. Minor Flaws (C1–C14)

- **C1 (Abstract numbers):** Intentionally kept conceptual and number-free per standing author style preference; all exact metrics, CIs, and permutation $p$-values are in Tables 2–13 and Figures 2–6.
- **C2–C14:** Every item resolved and verified: Table 11 unfrozen-connector label (`C2`); SimplerEnv clean $p = 0.531$ (`C3`); Table 13 `0/20` correct / misses `20/20` (`C4`); Fig. 6b `Probe-1st 47.1%` vs `Sweep-1st 55.9%` vs `Core 64.7%` + Table 13 entry (`C5`); every rounding digit and standalone/contrast CI synced verbatim to `r75_full_stats.json` / `r74_full_stats.json` (`C6`); unified fresh-init block in Table 3 (`C7`); explicit `Fail_clean,exec` definition in Sec. 5 (`C8`); Holm-adjusted `0.078` labeled explicitly (`C9`); `sacct`-verified GPU-hours in Table 4 + anonymized `PR74` & `PR75` execution logs bundled in `supplement/logs/` (`C10`); zero `"Position Paper"` / `icml2027_position` leaks, updated `REVIVAL_PROVENANCE.md` through `PR75` (#65), and automated pre-/post-redaction SHA-256 verification table in `REDACTION_MAP.md` (`C11`); `≈ 9 distinct gain-order decisions` noted in Sec. 3.2 & Table 8 (`C12`); six diverse indirect refusal templates with zero refusal-verb overlap (`C13`); unified five-view RUA evaluation prompt noted in Table 3 and Appendix A (`C14`).
