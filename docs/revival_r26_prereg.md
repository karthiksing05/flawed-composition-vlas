# Preregistration PR26 — De-Confounding & Generalization Controls for Interconnectedness Ablations

**Locked before GPU execution.** Covers three surgical de-confounding controls to ensure the architectural position (*monolithic, densely interconnected VLAs are the wrong architecture for sample-efficient, compositional, verifiable generalist robotics*) does not overreach on any confounded comparison:

## PR26-A: Factorized Interconnectedness De-Confounding (`experiments/revival_r26_a_factorized_ablation.py`)
- **Motivation:** In `PR25-A`, `Detached-Structured` combined parameter isolation (`KeyedLoRA`, $\Delta\theta_{\text{base}}=0$) with `bg_jitter` training augmentation, post-grasp wrist masking (`I1`), a 96-frame base-velocity distillation anchor, and autonomous canonical prompt addressing, whereas `Monolithic-Joint` and `Shared+Replay` had none of those. `PR26-A` completes the $2 \times 2$ factorial at $k=5$ across identical seeds `{11, 22, 33}` (4 `LIBERO-Goal` base tasks + 4 `LIBERO-90` unseen tasks `[36, 41, 57, 86]` + compound `bg_jitter+paraphrase`, 5 trials/task = 60 eps/cell, **540 new live closed-loop SmolVLA episodes**):
  1. `detached_isolated_raw`: Pure `KeyedLoRA` (`rung2_isolated`: **zero** base frames/anchor, **zero** `bg_jitter` aug, **zero** `I1` wrist mask, **zero** canonical prompt addressing) + autonomous VLM router (adapter key only). Isolates pure parameter locality ($\Delta\theta_{\text{base}}=0$, zero replay).
  2. `shared_replay_structured`: `Shared+Replay` ($O(T)$ buffer) GIVEN IDENTICAL `bg_jitter` aug + `I1` post-grasp wrist mask + autonomous VLM canonical prompt addressing.
  3. `monolithic_joint_structured`: `Monolithic-Joint` (shared VLM+Act LoRA) GIVEN IDENTICAL `bg_jitter` aug + `I1` post-grasp wrist mask + autonomous VLM canonical prompt addressing.
- **Registered Contrasts (Family 27):**
  - `H-R26-1` (one-sided McNemar, $n=60$): `detached_isolated_raw > monolithic_joint_structured` on `base_goal` retention (pure parameter locality with zero base frames).
  - `H-R26-2` (two-sided McNemar, $n=60$): `detached_structured` (PR25-A $k=5$) vs. `detached_isolated_raw` on `compound` (quantifies exact gain of canonical addressing + jitter + `I1` given identical isolated weights).
  - `H-R26-3` (two-sided McNemar, $n=60$): `detached_structured` vs. `shared_replay_structured` on `compound` (tests whether detached weights still lead or tie replay once canonical addressing + jitter + `I1` are equalized).
  - `H-R26-4` (two-sided McNemar, $n=60$): `detached_structured` vs. `monolithic_joint_structured` on `compound`.
  - `H-R26-5` (two-sided McNemar, $n=60$): `detached_structured` vs. `shared_replay_structured` on `base_goal` retention.

## PR26-B: Matched-Epoch Control + Second-VLA `603/604` Florence-2/X-VLA Causal BC Swap (`experiments/revival_r26_b_matched_epoch_and_xvla.py`)
- **Motivation:** Closes two objections to `PR25-B`: (i) epoch asymmetry (`postbc_smolvla` ran `max_epochs=10` vs. `prebc_smolvlm2` `max_epochs=18`), and (ii) single-VLA generality (tests whether BC semantic erosion generalizes to a second, larger 880M encoder-decoder VLA, `lerobot/xvla-libero` vs. `microsoft/Florence-2-large`, exact `603/604` tensor swap).
- **Protocol:** Identical 3 seeds `{7, 17, 27}`, 18-room `PR15` train (`397` ex) $\to$ strictly unseen room-disjoint `K1–K5` calibration (`bir_fhr10`) $\to$ clean book-free `FRESH_85` (`N=510` pooled), `float32` LoRA + `LayerNorm` MLP head + `accum=8` class weights + hard `train_auroc >= 0.95` fit gate, all arms at matched `max_epochs=18`.
- **Registered Contrasts (two-sided architectural, $n=510$):**
  - `H-R26-6`: `prebc_smolvlm2_detached` (18ep) vs. `postbc_smolvla_native_e18` (18ep) on `FRESH_85` accuracy (+ AUROC & cross-room BIR).
  - `H-R26-7`: `prebc_florence2_detached` (603/604 swap, 18ep) vs. `postbc_xvla_upright` (18ep) on `FRESH_85` accuracy (+ AUROC & cross-room BIR).
  - `H-R26-8`: `qwen7b_reflora_18r_wt` (PR25-B) vs. `postbc_xvla_upright` (18ep) on `FRESH_85` accuracy.

## PR26-C: Unprivileged Parsed Live Closed-Loop `pi0.5` Control (`experiments/revival_r26_c_live_parsed_control.py`)
- **Motivation:** `PR25-C` evaluated `U-3M-Marg` live using clean object phrases. `PR26-C` runs `live_u_3m_marg_parsed` (verbatim `PR15` Qwen2.5-VL-7B prompt parser `ENTITY_PARSE_V2_SYSTEM`, zero object dictionary, pre-locked `K1–K5` `tau = 0.075294` from `PR22`) on the exact same 40 unmirrored `LIBERO-Object+Spatial` scenes + 60 live unmirrored negative controls to directly test whether offline phrasing fragility (`PR22` Eq. 1 violation) translates to live closed-loop degradation.
- **Registered Contrasts:**
  - `H-R26-9` (one-sided McNemar, $n=20$): `live_u_3m_marg_parsed > live_raw_pi05` on live deletion no-actuation.
  - `H-R26-10` (two-sided McNemar, $n=40$): `live_u_3m_marg_clean` (PR25-C) vs. `live_u_3m_marg_parsed` on live 40-scene accuracy.

## Locked Pre-Run SHA-256 Digests
- `experiments/revival_r26_a_factorized_ablation.py`: `4ef8a14680fa77d0efa740682155626a7cb1d844c0393a965347a0a75b1f7b9f`
- `experiments/revival_r26_b_matched_epoch_and_xvla.py`: `de7a243f1ceaeb845759206e060772e9fb028e111c75e32edd8975f40a672ead`
- `experiments/revival_r26_c_live_parsed_control.py`: `0a39d04db7aaf1aa9ef2f4d8692dfb38b979ed0bf9dfb9f47d23fc6eaf87b50b`
- `slurm/jobs/rev_r26_a.sbatch`: `b218aaacbdf63d7289b4bae120c82baaf5a8609fef9d2d40a01e304b226b273d`
- `slurm/jobs/rev_r26_b.sbatch`: `01370ac14170b80b37df5b6ea6befb143f53329ed8d9df3cbd894cb8bcbed234`
- `slurm/jobs/rev_r26_c.sbatch`: `ae80f505164a6b999a7293327d28de4717222184b9f9153ba8b1d626eaac6f6c`

## Pre-Result Engineering Fix Disclosure
- `PR26-A` (`5058577–5058579`) failed at `t=6s` before any training or evaluation ran (`ModuleNotFoundError: No module named 'lifelong_ood.policy.lora'`). Fixed 2 import lines (`lifelong_ood.policy.lora` -> `lifelong_ood.experts.lora`) with zero algorithmic or metric changes.
- `PR26-A` (`5058763`/`5058765`) and `PR26-C` (`5058766`) pre-result fixes before any JSON was written: (i) fixed `AutonomousVLMRouter` import in `revival_r26_a_factorized_ablation.py` (added `chappie` to `--exclude` after `No CUDA GPUs`), and (ii) fixed `LOCAL_CROP_YESNO_TMPL` / `build_pr25c_suite` imports in `revival_r26_c_live_parsed_control.py` and verified all imports via `--stage dry_run`.
- `PR26-A` (`5058884`/`5058888`) pre-eval fix before any eval JSON was written: aligned `run_serve` imports and hook methods (`ProprioHeld` from `lifelong_ood.policy.parts_flow`, `GuidedPolicy`/`warm`/`serve`) verbatim with `PR25-A`.
- `PR26-C` (`5058886`) completed all 40 live episodes + 60 live negs cleanly in 12m32s (`19/20` SR, `1/20` deletions halted), then raised `KeyError: 'arms'` when reading `pi05_pr25_c_live_unmirrored.json` for the McNemar contrast (key is `episodes_by_arm`); fixed the 3 key lookups and re-ran cleanly so the complete JSON saves with exit `0:0`.
