# Round 57 Response — Main-Track Paper (`paper/icml2027_main`, Commit `833e9a5af`)

We ran a complete, strictly pre-run git-locked confirmatory suite (**PR74**: `PR74-A`, `PR74-B`, `PR74-C`, `PR74-D`), regenerated all figures and tables, rebuilt the exact **8.00-page** main body (17 pages total, zero overfull or undefined warnings), and rebuilt/verified the anonymized supplement (`icml2027_supplement.zip`, 0 leaks, offline standalone reproduction verified).

- **Pre-run preregistration & script lock:** commit `afc7008b4` (pushed before `results/revival/r74_audit/` existed), locking `docs/revival_r74_prereg.md`, all 5 `experiments/revival_r74*.py`, and all 4 `slurm/jobs/rev_r74*.sbatch`.
- **Pre-execution logged amendments (zero post-score or post-rollout edits):**
  - **Amendment #1 (`8e4c2e557`):** 4-line offline cache path fix (`QWEN_LOCAL_PATH`) in `experiments/revival_r74c_schedule_matched_continual.py` before any training/router/rollout outputs existed.
  - **Amendment #2 (`f67969e78`):** `_jaccard_match()` tuple-unpacking fix in `revival_r74a` / `revival_r74d` and `_sweep_3axis_franka` / TCP `_rpc` schema alignment in `revival_r74a`, strictly before any verifier scores, FEC gate files, or rollouts were written.
  - All 4 `slurm/jobs/rev_r74*.sbatch` files remain untouched at their pre-run SHA-256 hashes.
- **Updated paper, figures, `PR74` JSONs, and supplement:** commit `833e9a5af` (pushed prior to this response).
- **Standalone verification:** `python3 experiments/revival_r74_full_stats.py` -> `results/revival/r74_audit/r74_full_stats.json` (also verified offline from extracted `icml2027_supplement.zip`).

---

## A. Fatal Flaws (A1–A3)

### A1. Five-RUA drop-in result & missing `No-LLM` control — **Resolved by fresh `PR74-A` + `PR74-D` + explicit architectural division-of-labor framing**
- **Replaced detector-fused v2 with pure single-VLM `Convex VLM+Ridge` at fixed $\tau=0.50$ (zero external detectors)** on brand-new LIBERO-17 initial states `[4, 5]` (`results/revival/r74_audit/libero17_fresh45/`) and brand-new SimplerEnv `[10..19]` layouts (`results/revival/r74_audit/simpler_fresh10/`).
- **Included `No-LLM Rule + Single-VLM FEC` directly in Table 2, Table 3, Table 5, Table 6, and Fig. 4a** (zero omissions across all 15 LIBERO-17 arms and all 8 SimplerEnv arms).
- **Explicitly reframed around the real architectural division of labor** (Abstract, Sec. 1, Sec. 5.1, Sec. 6, Fig. 4a):
  - **What the shared single-VLM verifier contributes:** cluttered deleted-target halting (`67.6%`, canonical `U = +0.191–+0.206`; `671/671 = 100.0%` of truly non-refusal verifier-routed decisions match `p_cvx < 0.50`, with `9` parser-missed `diverse_refusal` episodes caught by the Stage-2 text gate, so `No-LLM + FEC` matches all 5 RUAs on deleted halting and canonical `U = +0.191`). We state explicitly in Sec. 5.1 and Appendix A that the five RUA rows reflect one shared visual contract rather than five independent verifier replications.
  - **What frozen System 2 RUA planners contribute:** on six diverse indirect refusal templates sharing zero refusal verbs with `SYS_PARSE_ZERO_OVERLAP` and on everyday paraphrases, `No-LLM + FEC` collapses to `35.3%` refusal halting and `23.5%` paraphrase SR on LIBERO-17 (`25.0%` refusal halting and `22.5%` paraphrase SR on SimplerEnv, where Appendix A also discloses a missing `"stack"` verb in `_det_target_phrase` causing `10/10` false halts on `widowx_stack_cube` while `GENERIC_PROHIBIT_RE` matched `0/40` diverse refusals), while all five frozen RUAs achieve **`100.0%` diverse refusal halting** (exact $2^{17}$ $p = 0.00098$ on all 5 RUAs; SimplerEnv $p = 0.0020$) and four of five significantly improve paraphrase execution (`67.6–70.6%`, $p = 0.0127–0.0215$; Qwen2.5-VL-7B `58.8%`, $p = 0.074$ n.s.; SimplerEnv `67.5%`, $p = 0.0039$).
- **Dropped noisy external detectors:** clean false halts fell from `35.3%` (`PR72-B`) to `20.6–23.5%` (`PR74-A`).

### A2. Omitted preregistered endpoints and controls — **Resolved (all 15 `PR74-A` arms & all 8 `PR74-D` arms + every primary endpoint reported with exact sign-flip tests)**
- **Table 3 & Table 5 (`PR74-A`, LIBERO-17 fresh `[4, 5]`):** Report **all 15 preregistered arms** (`Raw π0.5`, `No-LLM + FEC`, `ZS 5v LSE`, `Qwen3.5-9B Raw 5v + Sweep`, `Fast-RUA-9B Raw 5v + Sweep`, and all 5 RUAs `Raw 5v -> +FEC`) and **all primary endpoints** with exact $2^{17}$ object-clustered sign-flip tests and 5-RUA Holm adjustments:
  - Deleted halting (`+FEC` vs `Raw 5v`): Holm $p \le 0.0039$ on 4/5 RUAs (`Qwen2.5-VL-7B` $p = 0.078$ n.s.).
  - Clean SR (`+FEC` vs `Raw 5v`): diff `-0.265` to `-0.118`, raw $p = 0.031–0.250$, Holm $p = 0.156–0.250$ (reported in Table 5).
  - Utility $U$ (`+FEC` vs `Raw 5v`): raw-significant on 3/5 RUAs ($p = 0.0117–0.0156$), marginal after 5-RUA Holm ($p_{\text{Holm}} = 0.0586–0.0625$); vs `Raw 5v+Sweep`: `+0.191 / +0.206` vs `-0.059`, exact $p = 0.00195$ (both); vs `Raw π0.5`: $p = 0.0156 / 0.0117$; vs `ZS 5v LSE` (`+0.147`): $p = 0.625 / 0.438$ (n.s., disclosed).
  - `0.35x` slow SR: `+FEC` (`44.1–47.1%`) vs `Raw 5v` (`14.7–17.6%`, exact $p = 0.031–0.125$, Holm $0.156–0.375$ n.s.); vs `Raw 5v+Sweep` (`67.6%`, diff `-0.235 / -0.206`, exact $p = 0.0625 / 0.125$ n.s. — eliminates the earlier significant detector-fused regression, while explicitly disclosing the clean false-halt trade-off in Sec. 5.1, Sec. 5.2, and Sec. 6).
  - Paraphrase SR (`+FEC` vs `Raw 5v`): diff `-0.176` to `+0.029`, exact $p = 0.188–1.000$, Holm $0.938–1.000$ (n.s., reported in Table 5).
- **Removed inaccurate sweep significance claim in Sec. 5.2:** Sec. 5.2 now states explicitly that LIBERO slow-gain gains over raw five-view are positive yet non-significant under single-VLM false-halt gating, and that no fast shift was evaluated on Franka.

### A3. Post-amendment edit in `PR72-D` SimplerEnv — **Resolved by full disclosure of `PR72-D` + superseding with strictly clean `PR74-D`**
- **Transparent disclosure of `PR72-D`:** Appendix A item (4) explicitly discloses that after `PR72-D`'s third amendment the script was modified to adopt bidirectional gain probing, run-until-truncation chunked rollouts, and WidowX action-space clipping (alongside batch-script updates), and states that we supersede it completely.
- **Brand-new `PR74-D` (`results/revival/r74_audit/simpler_fresh10/`):** Run on 40 brand-new layouts `[10..19]` never scored in `PR72-A` or any prior verifier audit, with **zero post-score or post-rollout edits** (the only pre-execution edit was Amendment #2 `_jaccard_match` tuple unpacking in `f67969e78` before any verifier score or rollout ran; `rev_r74d_simpler_fresh10.sbatch` is 100% untouched at its pre-run SHA-256).

---

## B. Major Flaws (B1–B19)

### Split 4 (Continual Learning: B1–B6)
- **B1, B2, B3, B4:** Replaced all confounded earlier continual runs as primary with **brand-new 6-seed `PR74-C`** (`results/revival/r74_audit/continual_matched_6seed/`, fresh seeds `{201..206}`):
  - **100% schedule-, rsLoRA-scale-, prefix-, wrist-mask-, and zero-anchor-matched** across all 4 arms (`Joint 1x`, `Seq. Replay 3x`, `Joint 3x`, `Isolated 12x r8`): constant lr `1e-4`, unified rsLoRA `sqrt(8/r)`, identical `[TASK_X]` prefix and `apply_i1`, and **zero base-demo anchor replay** across every arm.
  - **Strictly exact permutation tests only (zero $t$-tests):** Table 10 reports exact two-sided 6-seed ($2^6$) and 12-task ($2^{12}$) sign-flip $p$-values. On new-12 skills (live `Qwen2.5-VL-7B` router: `22/24 = 91.7%` new-12, `2/2` on 10/12 tasks, `1/2` on tasks 27 & 70; `8/8 = 100%` base-4), `Isolated` (`49.3 ± 7.2%` live / `50.0 ± 5.9%` oracle) matches `Joint 3x` (`47.2 ± 9.0%`, seed $p=0.844$, task $p=0.789$ n.s.) in one-third the steps while avoiding catastrophic unanchored base-4 collapse (`77.1 ± 9.4%` vs `12.5% / 2.1% / 0.0%`, exact 6-seed sign-flip **$p = 0.03125$** on `6/6` seeds against all three shared arms).
  - **Explicit architectural disclosure in main text & Table 10:** Sec. 5.3, Table 10, and Appendix A item (6) state clearly that base-4 retention on isolated adapters uses the unmodified base policy (`state["on"] = {}`) *by architectural construction* whenever the router selects a base task.
- **B5:** Removed the degenerate 8-skill `EWC` (`non_degenerate: false`, 1/60 base) and mixed-$\lambda$ `O-LoRA` bars from Figure 5b and Table 10 completely; disclosed transparently only in Appendix A item (6) with their exact 8-skill isolated reference (`44.2%`).
- **B6:** Replaced the "one ambiguous task" wording with exact live router metrics (`22/24 = 91.7%` on `PR74-C`, explicitly naming tasks 27 and 70 as `1/2`).

### Split 3 (Sawyer Body Contract: B7–B12)
- **B7, B8, B9, B10, B11:** Replaced earlier Sawyer runs with **brand-new matched 6-condition in-episode pre-fault `PR74-B`** (`results/revival/r74_audit/sawyer_6cond_matched/`, `1,800` live episodes across `Raw`, same-protocol `Drive-Only`, and `Bidirectional Coast-Down`, identical pre-fault clipping on all 3 arms):
  - **B7:** Removed all episode-level McNemar $p$-values from Table 7 and prose; strictly exact 10-task ($2^{10}$) sign-flip $p$-values only, plus Table 7 explicitly reports exact within-task regime/scale variation (`1–3/10` tasks).
  - **B8:** Added a real **`axis_jammed` (`[0, 1, 1]`)** condition and required two-sided zero displacement for `AXIS_JAMMED`. Result: **`0/500` false jam halts** across all five feasible conditions (`healthy`, `aniso`, `invert`, `friction`, `damping`), and **`50/100` `AXIS_JAMMED` + `40/100` `IMPEDANCE_SHIFT`** (`p = 0.0625`) on real jammed x-axis (disclosing the 10% multi-joint IK coupling residual honestly).
  - **B9:** Eliminated the damping harm: `Coast-Down` scores `80.0%` vs `Raw` `85.0%` (exact 10-task $p = 0.7500$ n.s.), detecting `80/100` `IMPEDANCE_SHIFT` vs `0/100` for same-protocol `Drive-Only`.
  - **B10:** `80/100` vs `0/100` impedance detection is strictly **same-protocol** (`inep_coastdown_prefault` vs `inep_drive_only_prefault`, identical pre-fault clipping).
  - **B11:** Removed the false "zero false gain amplifications" / "zero across all 100 trials" claims; Sec. 5.2 and Table 7 honestly report `10/100` `KIN` on healthy and low-friction baselines (from one task whose object lies near the sweep path).
- **B12:** Explicitly reported the preempted `PR71-C` Sawyer run (`5/100` false `KIN` and `1/100` false `AXIS_JAMMED` on `healthy_nominal`) in Appendix A item (5).

### SimplerEnv (B13–B15)
- **B13:** Added view- and sweep-matched `Qwen3.5 Raw 5v + Sweep` and `Fast-RUA Raw 5v + Sweep` directly to `PR74-D` (Tables 2 and 6). Sec. 5.1 explicitly distinguishes what the sweep earns (`0.35x` / `2x` recovery matching `+FEC` at `72.5% / 67.5%`) from what `+FEC` does on top of `Raw 5v + Sweep`: on sparse SimplerEnv counters, `+FEC` matches `Raw 5v + Sweep` statistically across all endpoints (all $p \ge 0.25$), trending higher on out-of-scope halting (`100.0%` vs `70.0–82.5%`, `3/10` layouts, exact $p = 0.250$) and holding absent halting at `100.0%` without retuning (Table 6 also reports `+FEC` vs `Raw 5v` Utility/Clean/Absent/Scope).
- **B14:** Disclosed deterministic `sim_memo` rollout memoization and exact unique simulation counts right in Tables 2, 3, 4, and Appendix A (`304` unique MuJoCo sims across `1,705` LIBERO-17 slots; `403` unique SAPIEN sims across `1,416` SimplerEnv slots; plus earlier `370 / 1,494` count).
- **B15:** Evaluated `PR74-D` on **40 brand-new layouts `[10..19]`** never seen or scored during `PR72-A` or any prior verifier audit.

### Verifiers & Split 1–2 Controls (B16–B19)
- **B16:** Resolved directly by `PR74-A` and `PR74-D` (`No-LLM + FEC` vs 5 RUAs on 6 diverse indirect refusals and paraphrases; exact $p = 0.00098$ on all 5 LIBERO RUAs for refusals, $p = 0.0127–0.0215$ on 4/5 for paraphrases; SimplerEnv $p = 0.0020 / 0.0039$).
- **B17:** Replaced Grounded v2 (ECE `0.146`) with single-VLM **`Convex VLM+Ridge`** (ECE `0.105`, clean acceptance `73.5–76.5%` on fresh LIBERO-17 vs `64.7%`), restored **`CRN Cal` and `CRN Test`** in both Figure 6a and Table 9, and explicitly stated in Sec. 5.3 and Table 9 that GroundingDINO (`0.917`) outperforms `Convex VLM+Ridge` (`0.826`) on `CRN Test` and zero-shot Platt (`0.029–0.056`) achieves lower OOF ECE.
- **B18:** Created clean `SYS_PARSE_ZERO_OVERLAP` (removed `"a wooden spoon"` so zero LIBERO or SimplerEnv objects appear; removed refusal keywords) and printed the exact verbatim `PR74` prompts in Appendix A alongside an explicit `Prompt Audit Note on Earlier Suites` documenting `SYS_PARSE_NO_TEST_EXAMPLES` (51/51, 49/51), intermediate `SYS_PARSE_CLEAN` (with the spoon overlap disclosed), and the earlier 1,284-char vs 914-char Naive 5v strings.
- **B19:** Ran `PR74-A` on brand-new never-before-evaluated LIBERO-17 initial states **`[4, 5]`** (`inits [2, 3]` retired to historical disclosure).

---

## C. Minor Flaws (C1–C14)

- **C1 (Abstract numbers):** Intentionally kept conceptual and number-free per standing author style preference; all exact metrics and tests are placed prominently in Tables 2–13 and Figures 2–6.
- **C2 (Table 11 frozen/unfrozen label):** Fixed — Table 11 caption explicitly states `in the unfrozen-connector runs of r38_a` (`66.0 -> 64.3%`, `57.7 -> 55.7%`, `59.3 -> 61.3%`).
- **C3 (Appendix A SimplerEnv clean $p$):** Fixed to exact 10-layout clean $p = 0.531$ (McNemar $p = 0.508$).
- **C4 (Table 13 inverted twins):** Fixed to `0/20 correct (misses 20/20)`.
- **C5 (Fig. 6b caption & bars):** Added `Probe-1st 0.35x` (`47.1%`) alongside `Sweep-1st 0.35x` (`55.9%`) and `Core 0.35x` (`64.7%`) in Fig. 6b so the caption ("recovers slow-gain performance over probe-first ordering, while remaining below open-loop Core") matches the plotted bars literally.
- **C6 (Rounding & Table 5 CI):** Fixed every value against `r74_full_stats.json` and `r70_full_stats.json` (`+16.7 pp`, `-0.9 pp`, exact Table 3/5 values and single-contrast CIs).
- **C7 (Table 3 raw $\pi_{0.5}$ blocks):** Table 3 now contains one unified fresh-init `[4, 5]` block (single `Raw π0.5` row) plus the top 20-task reference VLA/WAM summary block.
- **C8 (Utility $U$ definition):** Explicitly defined $\text{Fail}_{\text{clean,exec}}$ in Sec. 5 as counting *executed* motor failures only (clean false halts contribute 0, so Always-Halt scores 0).
- **C9 (Appendix A Holm $p=0.078$):** Explicitly labeled `raw p=0.0156, Holm-adjusted p=0.078`.
- **C10 (Compute & logs):** Updated Table 4 with exact `sacct`-verified GPU-hours (`≈ 2.2 GPU-hr` executed for `PR74-A`, `≈ 5.0 + 3.0 GPU-hr` for earlier `inits [2,3]` suites, `≈ 1.4 GPU-hr` for `PR74-D`, `≈ 46 min` for `PR74-B`, `≈ 16 GPU-hr` for `PR74-C`) and bundled anonymized `PR74` execution logs into `supplement/logs/`.
- **C11 (Supplement hygiene):**
  - Scrubbed all `"Position Paper"` / `icml2027_position` strings (`0` matches asserted in build script).
  - Appended `PR69–PR74` rows (#61–#64) to `docs/REVIVAL_PROVENANCE.md` (and bundled it).
  - Bundled anonymized `PR74` SLURM `.out` logs across all 4 suites into `logs/` alongside `PR24` logs, and updated `README.md` accurately.
  - Added an automated **Pre-Redaction -> Post-Redaction Script SHA-256 Verification Table** to `REDACTION_MAP.md` so any reader can verify `sha256sum scripts/<file>` directly against every preregistered hash.
- **C12 (Sec. 3.2 nine distinct configurations):** Explicitly noted in Sec. 3.2 and Table 8 caption (`≈ 9 distinct gain-order decisions`).
- **C13 (Split 1 six diverse indirect refusals):** Replaced the single keyword-matched negation template with 6 diverse indirect refusal templates sharing zero keywords with `SYS_PARSE_ZERO_OVERLAP` (`No-LLM + FEC` halts only `35.3%` on LIBERO-17 and `25.0%` on SimplerEnv, proving Split 1 is not true by construction).
- **C14 (Unified RUA prompt caveat):** Explicitly stated in Table 3 caption and Appendix A that specialized RUAs (`Fast-RUA-4B/9B-SFT`, `NeSo-4B`) are evaluated under our unified five-view tabletop prompt rather than each model's native release pipeline so visual input and refusal formatting remain controlled.
