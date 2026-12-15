# Preregistration Record — Round 36 (`PR36`): Causal Same-Base Coupling-vs-Objective Factorial, De-Biased Referring & Clean L3b Edge Audit, and Scale=1.0 O-LoRA + EWC

- **Locked prior to any GPU execution or output generation.**
- **Target thesis:** *Interconnectedness Constrains Cognitive Capacity — Why Hybrid Robot-Use Agents Beat VLAs from the Intelligence Perspective* (ICML 2027 Position Track).
- **Direct response to Round 36 adversarial critiques (`A1–A5`):**
  1. **`PR36-A` (Closes `A1` + `A2`):** Separates **coupling** from **VQA/tool training objective** on a single fixed base model (`Qwen/Qwen3.5-4B`) trained on identical 10-task LIBERO-Goal demonstrations (40 train demos/task, 10 strictly held-out val demos/task `demo_40..demo_49`), directly including **Knowledge Insulation (`L2-KI`, stop-gradient)** and **0%-VQA L4 Tool-Call SFT** vs. **0%-VQA Coupled L1** and **50:50-VQA Coupled L1**. Replaces `VCS_340` mirror-flip with zero-mirror, zero-text-shortcut **`REL_680`** (85 unseen `FRESH_85` rooms $\times$ 4 axes = 680 items: `rel_swap_lr`, `rel_swap_depth`, `presence_and`, `negated_missing`), using exact matched `mean(all_tokens)` readouts across all model families, strictly nested 5-fold room-grouped CV depth selection (no test-fold peaking), Hewitt & Liang (2019) random-label selectivity controls, raw pixel+BoW baseline, artifact-free zero-shot reporting (`YN < 0.01 -> 0` + threshold-free log-odds AUROC), and formal $\pm 5$-pt paired TOST equivalence tests.
  2. **`PR36-B` (Closes `A3` + `A4`):** Eliminates positional `cream_cheese` bias via per-episode shuffled candidate order, replaces the strawman regex with `fair_negation_rule_baseline` (~50% text-only ceiling excluding the negated anchor), removes L3's 6-skill menu restriction (`l3_qwen7b_unblocked_oft` passes the resolved clean English command directly to official bidirectional `OpenVLA-OFT-7B`), logs per-source-object parse & SR accuracy, and re-runs the wrapper-level edge audit (`l3a_reset_only_oft`, `l3b_oft_plus_gdino_edge`, `l3b_oft_plus_4b_vlm_edge` — honestly labeled `L3b`) on identical 512px renders with prompt-parsed target nouns, strict post-$t{=}40$ detection separated from pre-$t{=}40$ misses, and every raw VLM response saved.
  3. **`PR36-C` (Closes `A5`):** Replaces under-scaled (`0.354`) `PR35-C` `O-LoRA` with exact `scale=1.0` per rank-8 adapter + active Frobenius-sum orthogonality (`lambda_orth=1.0`, logging `orth/flow` ratios), adds diagonal-Fisher **EWC** (`lambda_ewc=500.0`, logging `ewc/flow` ratios) at bit-identical `13,664,256` params behind the identical live `Qwen2.5-VL-7B` 12-skill router (3 seeds `11, 22, 33`), and writes explicit `sanity_t27_verification.json`.

## Preregistered Hypotheses (Family 36: `prereg_r36_causal_coupling_referring_and_ewc`)

### Pillar A (`PR36-A`: Same-Base `Qwen3.5-4B` Causal Factorial & Unconfounded `REL_680`)
- **`H-R36-1` (Directional, Same-Base 0%-VQA ZS):** `q35_4b_l4_tool_0vqa` > `q35_4b_l1_acttok_0vqa` on `REL_680` strict zero-shot accuracy (paired McNemar + 85-room cluster perm).
- **`H-R36-2` (Directional, Same-Base 0%-VQA Nested CV):** `q35_4b_l4_tool_0vqa` > `q35_4b_l1_cont_0vqa` on `REL_680` nested-CV probe accuracy.
- **`H-R36-3` (Directional, Same-Base 0%-VQA ZS):** `q35_4b_l4_tool_0vqa` > `q35_4b_l1_cont_0vqa` on `REL_680` strict zero-shot accuracy.
- **`H-R36-4` (Two-sided Architectural, 50:50 VQA Coupled L1):** `base_qwen35_4b` vs. `q35_4b_l1_cont_50vqa` on `REL_680` nested-CV accuracy (tests whether 50:50 VQA co-training prevents coupled motor-BC erosion, alongside held-out motor L1 Pareto comparison vs. `L2-KI` stop-grad).
- **`H-R36-5` (Equivalence / Two-sided, Same-Base 0%-VQA L4 Preservation):** `q35_4b_l4_tool_0vqa` vs. `base_qwen35_4b` on `REL_680` nested CV (formal $\pm 5$-pt TOST equivalence over 85 rooms).
- **`H-R36-6` (Directional, External 7.5B VLA Ladder):** `stage0_prismatic` > `stage2_openvla_oft_bidir` on `REL_680` nested-CV accuracy (matched `mean(all_tokens)` readout, zero mirror-flip shortcut).
- **`H-R36-7` (Equivalence / Two-sided, External 4B RUA Preservation):** `fast_rua_4b` vs. `base_qwen35_4b` on `REL_680` nested CV (formal $\pm 5$-pt TOST equivalence over 85 rooms).
- **`H-R36-8` (Directional, External Matched-Readout Contrast):** `fast_rua_4b` > `stage2_openvla_oft_bidir` on `REL_680` nested-CV accuracy.

### Pillar B (`PR36-B`: De-Biased Referring, Unblocked L3 & Clean Wrapper-Level L3b Edge)
- **`H-R36-9` (Directional, Unblocked L3 vs. L1 In-Dist Referring):** `l3_qwen7b_unblocked_oft` > `l1_openvla_oft_bidir` on `in_dist_referring` ($N=30$, fresh `inits[5..9]`).
- **`H-R36-10` (Directional, Visual Grounding vs. Fair Negation Rule — 7B):** `l4_qwen25_7b_rua` > `fair_negation_rule_baseline` on shuffled `parse_correct` ($N=60$).
- **`H-R36-11` (Directional, Visual Grounding vs. Fair Negation Rule — 4B):** `l4_fast_rua_4b` > `fair_negation_rule_baseline` on shuffled `parse_correct` ($N=60$).
- **`H-R36-12` (Directional, L4-Tools vs. Unblocked L3 Novel Recomb — 7B):** `l4_qwen25_7b_rua` > `l3_qwen7b_unblocked_oft` on `novel_recomb_referring` live BDDL SR ($N=30$).
- **`H-R36-13` (Directional, L4-Tools vs. Unblocked L3 Novel Recomb — 4B):** `l4_fast_rua_4b` > `l3_qwen7b_unblocked_oft` on `novel_recomb_referring` live BDDL SR ($N=30$).
- **`H-R36-14` (Wrapper Control, L3b+GDINO vs. L3a Strict Post-t=40):** `l3b_oft_plus_gdino_edge` > `l3a_reset_only_oft` on strict `true_post40_halt` ($N=30$, identical 512px renders, prompt-parsed target; flagged `registered_by_construction` since `L3a` has no mid-episode check).
- **`H-R36-15` (Wrapper Control, L3b+4B-VLM vs. L3a Strict Post-t=40):** `l3b_oft_plus_4b_vlm_edge` > `l3a_reset_only_oft` on strict `true_post40_halt` ($N=30$, identical 512px renders, prompt-parsed target; flagged `registered_by_construction`).

### Pillar C (`PR36-C`: Non-Collapsed `scale=1.0` Active O-LoRA + Diagonal-Fisher EWC)
- **`H-R36-16` (Directional):** Sparse `L4-Skills` (`detached_iso_r8_routed`, 53/120) > `olora_s1_0rep_taskid` on `same_room_8` ($N=120$; episode McNemar, 24-block perm, exact 8-task perm; will be flagged `registered_collapsed_policy` if `olora_s1_0rep` fails non-degeneracy).
- **`H-R36-17` (Directional):** Sparse `L4-Skills` > `olora_s1_replay_taskid` on `same_room_8` ($N=120$).
- **`H-R36-18` (Directional):** Sparse `L4-Skills` > `ewc_r64_rs_0rep_taskid` on `same_room_8` ($N=120$).
- **`H-R36-19` (Directional):** Sparse `L4-Skills` > `ewc_r64_rs_replay_taskid` on `same_room_8` ($N=120$).

## Pre-Run SHA-256 Hashes (Locked Before Job Submission)
```
9b030c91e980d59b11763dcff9b3653af92b69134ca1fdc38f22935fae7f71ae  experiments/revival_r36_a_causal_coupling.py
965ae53e8b91fcdd990654dc630bbf89d48f18a6b00e670901b0ce54df885096  experiments/revival_r36_b_debiased_referring_and_l3b_edge.py
6d795cef4b2b0ed73cba68c059c6c1a54455008d73e8cf863bce5bdf0978f4d0  experiments/revival_r36_c_olora_s1_and_ewc.py
1a696688baec08dfdf5b244db9f1e1e533417a39059e72575335ae4b0072f5d6  slurm/jobs/rev_r36_a_causal.sbatch
565c1e0d4a53b02cf9111088a9b7de4cf68e088c256545a342453a439d775974  slurm/jobs/rev_r36_a_ext.sbatch
3ee4a94b12c59b72c2628a427990bf666c1bf6a55c8f4860602c561cddf34b15  slurm/jobs/rev_r36_a_prep.sbatch
8b0c9b9c2f69ca0b306c4ed05220173f52cc72904a8ffc22ba92fdc24e1ef76a  slurm/jobs/rev_r36_b1.sbatch
2a3055af97732827a5335921d3b27d7151228144d5cbfb35431512edca27d553  slurm/jobs/rev_r36_b2.sbatch
eda095f641019df360e457bb7a54bf6ec5e7881d79815649db15bd869e41d2cf  slurm/jobs/rev_r36_c_eval.sbatch
1656ebfa430c8f2c12d0a52c0d6c9a0d9e7a218ed6fe9177ff7ad10cced170d3  slurm/jobs/rev_r36_c_train.sbatch
```

## Pre-Result Engineering Amendments (#1--#8 Pre-Result; #9 Disclosed Post-Inspection Diagnostic Fix)
- **Amendment #1 (PR36-A prep, `t=8s`, zero model runs or results):** Fixed 1-character string split `r.split("R")[1]` -> `r.split("_R")[1]` for `"FRESH_R01"` room ID sorting in `experiments/revival_r36_a_causal_coupling.py` (amended SHA-256 `626494c2717e401f0aa647e232c7d40aa6a64257d99902bcf88f8bc5e7742178`).
- **Amendment #2 (PR36-B Study 2 only, `t=64s`, zero Study 2 episodes executed):** Aligned `run_client_study2`'s OFT chunk-query imports (`_center_crop_resize_224`, `_extract_proprio`) and `_remove_obj` helper with `PR35-B` (amended SHA-256 `b9e3904e3e89b8acc95da4ebd7a8cbf2a8c41ae03c89c1621f5023a1aeb023cd`; Study 1 code untouched, resubmitted as `5089320`).
- **Amendment #3 (PR36-B Study 1 only, zero Study 1 JSONs saved):** Fixed BDDL template task index `suite.get_task(8)` -> `suite.get_task(6)` (`put_the_cream_cheese_in_the_bowl`) required by `_make_recomb_bddl` (amended SHA-256 `a608df79730b4960f52407a024e700b988b93e0e5f9844508ea57debb0a1624c`).
- **Amendment #4 (PR36-C EWC arms only, zero EWC checkpoints or eval outputs):** Raised `LAMBDA_EWC` from `500.0` (which produced inert `ewc_pen = 0.00001`, ratio `0.000` at task 2–3 due to small LoRA Fisher magnitude) to `2_000_000.0` so EWC penalty is actively calibrated (`ratio ~0.5–1.5`, matching active O-LoRA); all 6 `O-LoRA scale=1.0` jobs untouched (amended SHA-256 `23b3206fd76486dad4ec69ea8fc9a782863129efabfe264b89f44bf331ce3a33`).
- **Amendment #5 (PR36-A `q35_4b_l1_acttok_0vqa` only, zero outputs for this arm):** Moved `act_tok_offset` from `vocab_size - 512` (`247808`, where bin `248` collided with `Qwen3.5-4B`'s `image_token_id = 248056`) to `vocab_size - 2048` (`246272..246527`, zero overlap with special/vision tokens); all 6 already-completed `PR36-A` JSONs untouched.
- **Amendment #6 (PR36-B Study 1 only, zero Study 1 JSONs saved):** Passed full file path `rec_bddl_dir / f"{rname}.bddl"` instead of directory `rec_bddl_dir` to `_make_recomb_bddl`.
- **Amendment #7 (PR36-C `save_banks` call order only, zero checkpoints saved):** Fixed swapped `(ckpt_p, keys_saved)` -> `(keys_saved, str(ckpt_p))` argument order in `save_banks` (both O-LoRA and EWC had already converged cleanly across tasks 1–8 with active penalty ratios `0.8–9.4` and `0.45–0.80` before raising `TypeError` at checkpoint save).
- **Amendment #8 (PR36-C `run_serve_vla` checkpoint loader only, zero eval outputs):** Replaced `load_banks(banks, ckpt_p)` (which expects `load_banks(bk, model_name, path)` plus `meta["rung"]`/`meta["rank"]`) with direct `import torch; torch.load(str(ckpt_p))` + `inject_rung_lora` + `add_node` weight copy inside `run_serve_vla`; all 12 trained checkpoints remain completely untouched and zero PR36-C eval episodes had run prior to this fix.
- **Amendment #9 (PR36-C `run_serve_vla` hooks/server API alignment with PR32-A/PR35-C, zero eval outputs):** Aligned `run_serve_vla` with `PR32-A` and `PR35-C`'s exact `lifelong_ood.policy.serve.GuidedPolicy` + `parts_flow.ProprioHeld` + `I1` wrist-attention masking + `warm`/`serve` interface (replacing a typo `AD.ProprioHeld()` that threw `AttributeError` before the server bound its port); all 12 trained checkpoints remain untouched and zero PR36-C eval episodes had run prior to this fix.
