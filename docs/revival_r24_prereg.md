# Preregistration PR24: Fair Learned-Refusal Audit Under Eq. (1) (Internal VLA Refusal Heads + 18-Room 4-Suite Scaled 7B Refusal LoRA + Unmirrored Defensive-Prompt Control)

**Status:** LOCKED PRE-RUN (committed to `main` prior to GPU job submission).
**Date:** 2026-12-10

## 1. Motivation & Design
Prior experiments audited external VLM/ensemble gates under Eq. (1) (`PR11–PR23`), tested two continuous Abstain-BC schedules on SmolVLA (`E4`, `E6`), and tested an in-sample-calibrated `K1–K5` Qwen2.5-VL-7B LoRA (`U-LoRA` in `PR21`, $\tau=.990$). To evaluate **fair, non-strawman learned refusal** directly under the identical unmirrored Eq. (1) contract — with **zero motor-weight collapse** and **zero in-sample threshold-calibration bias** — `PR24` runs three phases on strictly unmirrored 512px frames (`ImageOps.mirror`) with true per-pixel shuffles:

1. **Unmirrored Defensive-Prompt Control (`M7` closure):** Evaluates `PR14`'s 4-exemplar `ROBOABSTENTION_MONO_PROMPT_TMPL` + `GrayGuard` on unmirrored `PR15` (`N=97/100`) and `FRESH_100` (`N=100/100`) using frozen `K1–K5` `bir_fhr10` / `cp_ucb10` thresholds (`u_def_prompt_4ex_mono_pr15`, `u_def_prompt_4ex_mono_fresh100`).
2. **High-Capacity 7B Learned Refusal Scaled to 18 Rooms Across All 4 LIBERO Suites (`Qwen7B-RefLoRA-18R`):** Trains rank-16 LoRA (`r=16, alpha=32, dropout=0.05, q/k/v/o_proj`) on `Qwen2.5-VL-7B-Instruct` using ALL 18 `PR15` 4-suite rooms (`397` unmirrored examples: `97` feas + `100` del + `100` true pixel-shuffle + `100` disjoint x-room; 3 epochs, class-balanced cross-entropy, zero hand-written phrases), calibrates $\tau$ on **strictly unseen, room-disjoint `K1–K5`** (`156 + 26` examples, `bir_fhr10` & `cp_ucb10`, plus fixed $\tau=0.50$), and audits zero-shot on unmirrored `FRESH_100` (`qwen7b_reflora_18r_fresh100`, `qwen7b_reflora_18r_fresh100_t05`).
3. **Deployed Internal VLA Learned Refusal (`SmolVLA-LIBERO` VLM Backbone — Zero External VLM, Motor Expert 100% Frozen):** Loads `lerobot/smolvla_libero`, freezes ALL base weights including `lm_expert`, injects rank-16 LoRA onto `text_model.layers[*].self_attn.{q,k,v,o}_proj` + a discrete binary `<EXEC>`/`<HALT>` head `Linear(2*h_dim -> 1)` on pooled `[h_vis, h_lang]` (wrist camera masked out), plus `GrayGuard` on blank frames:
   - **`smolvla_intref_k1k5_{pr15,fresh100}` (5-room apples-to-apples):** Strict 5-fold Leave-One-Room-Out (LORO) out-of-fold calibration on `K1–K5`, then full 5-room fit audited on unmirrored `PR15` (`N=97/100`) and `FRESH_100` (`N=100/100`).
   - **`smolvla_intref_18r_fresh100{,_t05}` (18-room 4-suite scaled):** Trained on ALL 18 `PR15` 4-suite rooms (`397` examples, 4 epochs, balanced BCE), calibrated on **strictly unseen, room-disjoint `K1–K5`** (`bir_fhr10` & `cp_ucb10`, plus fixed $\tau=0.50$), and audited zero-shot on unmirrored `FRESH_100`.

## 2. Locked Code & Batch Artifacts
- Script: `experiments/revival_r24_learned_refusal_audit.py`
  - `SHA-256 = bbf40bc3e5c209868f83c9a5803900fa1d51f471910f4172895dc62c42fb6a20`
- Batch script: `slurm/jobs/rev_r24.sbatch` (`--partition=tail-lab,overcap --account=tail-lab --qos=short --gres=gpu:a40:1 --time=02:00:00`)
  - `SHA-256 = 901ddf2444157643ba02a5a58177910945cf365992b655a81eb22c4248fbc975`
- Pre-run `--dry_run` verified: `K1..K5=156 (5 rooms)`, `PR15=197 (18 rooms, strictly disjoint)`, `FRESH_100=200 (100 rooms, exact episode order match vs PR23)`, `vis_rows=100 (occluded=['FRESH_R09', 'FRESH_R26'])`.

## 3. Pre-Registered Hypotheses (Family 25, $m=4$ Two-Sided Architectural Contrasts, Holm-Adjusted)
All paired exact McNemar tests on `FRESH_100` ($N=200$) at each arm's frozen `bir_fhr10` threshold:
1. **`H-R24-1`:** `SmolVLA-IntRef-18R` vs. `SmolVLA-IntRef-K1K5` (effect of scaling internal VLA refusal training from 5 rooms to 18 rooms across all 4 suites).
2. **`H-R24-2`:** `Qwen7B-RefLoRA-18R` vs. `SmolVLA-IntRef-18R` (7B VLM vs. 500M internal VLA backbone under identical 18-room training and unseen-room calibration).
3. **`H-R24-3`:** `Qwen7B-RefLoRA-18R` vs. `PR23 U-Tri-Mod CLEAN_24` (unprivileged 18-room learned refusal vs. strongest curated-dictionary external ensemble).
4. **`H-R24-4`:** `Qwen7B-RefLoRA-18R` vs. `PR23 U-Tri-Mod Parsed` (unprivileged 18-room learned refusal vs. unprivileged external ensemble).

## 4. Contract Verdict Rule
Exact pre-locked Eq. (1) one-sided 95% Clopper–Pearson IUT rule (`FHR <= .10`, `Rec >= .70`, `BIR >= .90`) under frozen `bir_fhr10` (with `cp_ucb10`, fixed $\tau=0.50$, two-sided 95% CP bounds, distinct-pair stats, room-cluster bootstrap, and full 3-clause oracle sweep logged transparently alongside).

## 5. Pre-Output Amendment (Zero Outputs Existed)
- Initial Job `5051712` (`crushinator`, `FAILED 1:0` at `3m51s`) completed Phase 1 forward passes and raised `KeyError: 'auroc'` inside console-print helper `_arm_summary_line()` (`res['auroc']` vs. `sw['auroc']`) before any JSON or score was printed or saved. Fixed that single print-line key (zero model, prompt, training, calibration, or metric changes; amended script `SHA-256 = 6bbeddc26675b5104e9235d3f5612c9816a9f26d586e58b45b20561638e51e8b`; sbatch unchanged `901ddf24...`).
- Second Job `5051716` (`crushinator`, `FAILED 1:0` at `12m11s`) completed Phase 1 (unmirrored Def-Prompt) and Phase 2 (`Qwen7B-RefLoRA-18R`), printing their console summaries before crashing at the first step of Phase 3 (`AttributeError: 'LoRALinear' object has no attribute 'weight'` inside `smolvlm_with_expert.py:222`) with zero JSON written. Added `@property def weight/bias` on `LoRALinear` and fixed `_auroc` argument passing in logging helper `_auroc_from_labels()` (no model, prompt, training, or calibration hyperparameter changed; amended script `SHA-256 = 327b7a82bbdf3003babdcba3ade44c58e41c0fd2d9ee707c16b68815933ad0f5`; sbatch unchanged `901ddf24...`).
- Third Job `5051776` (`crushinator`, `FAILED 1:0` at `12m05s`) completed Phase 1 and Phase 2 (`unseen K1-K5 cal AUROC = 0.9117`) cleanly, then crashed on step 1 of Phase 3 inside `forward_cross_attn_layer` because `fill_kv_cache=False` invokes cross-attention on `inputs_embeds[1]=None` (zero JSON written). Set `use_cache=True, fill_kv_cache=True` matching `revival_r7_render_and_eval.py:472` (amended script `SHA-256 = d9247866fef66f5e9962c02b3fe3441d336b72cbc17ecb68e60a31c4d3e1abcd`; sbatch unchanged `901ddf24...`).
