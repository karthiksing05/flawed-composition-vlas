# Preregistration Round 27 (PR27): Clean Matched-Recipe 4x2 Factorial & Unified End-to-End Agentic Stack on SmolVLA

**Status:** LOCKED IN GIT PRIOR TO EXECUTION (2026-12-11)
**Scope:** Directly resolves Round-26 Review Concerns M1, M4, M5, and M8 by:
1. **`PR27-A` (Matched-Recipe $4 \times 2$ Factorial at $k=5$, 720 live SmolVLA eps across 3 seeds `{11, 22, 33}`):** Reruns all structured/raw de-confounding cells under the **exact** `PR25-A` recipe (**LoRA rank 8, lr `1e-4`, batch 16, steps 250**, exact `revival_exp1_router.PARAPHRASE_MAP`, and the exact routing-gated masking rule where post-grasp wrist masking `I1` and canonical addressing apply **ONLY** when the autonomous visual prototype router fires a new-skill route — NEVER masking unrouted base episodes), PLUS completes the missing 4th structured cell (`shared_motor_structured`).
2. **`PR27-B` (Unified End-to-End Detached Agentic Stack on ONE VLA — SmolVLA, 196 live closed-loop episodes):** Runs ALL proposed components together live in MuJoCo on SmolVLA (`k=5`, seed 11): deterministic `GrayGuard` blackout guard + detached `Qwen2.5-VL-7B` 14-skill lexical refusal & canonical router (explicit option `O: HALT`, zero oracle IDs, eliminating base-to-new silent visual misrouting) + detached unmirrored 512px `U-3M-Marg` visual precondition gate (pre-locked `PR22` $\tau = 0.201628$) + localized SmolVLA motor primitives (frozen base $\Delta\theta_{\text{base}}=0$ + isolated rank-8 `KeyedLoRA` + post-grasp `I1`), head-to-head against `monolithic_joint_k5` across all 5 deployment regimes (`base_goal` 20, `new_env` 20, `new_env_compound` 20, `unsafe_and_blackout` 20, `missing_entity_deletions` 18 = 98 eps/stack).

## Locked File SHA-256 Digests (Pre-Execution)
- `experiments/revival_r27_a_clean_factorial.py`: `2d1a93de77a0ef99308183961eefe7ab1d5e252188d2897937c3100f167034a5`
- `experiments/revival_r27_b_unified_e2e_stack.py`: `6e14af8fb78419424a73cf7d08f7e972ba983f4009b32a751e8300736d3075a8`
- `slurm/jobs/rev_r27_a.sbatch`: `fb8b874322f3703f0566e16368a508de14c80c233ae4ba398f2e349944c29c4d`
- `slurm/jobs/rev_r27_b.sbatch`: `03fe1e31c9c8b989bf844c99c2621ee61b34597f48af8e6c84dfdf6139b0a0ef`

## Registered Hypotheses (Family 28, $m=11$, Exact Paired McNemar Tests, Non-Repeated $N=60$ / $N=98$)

### Part A — Clean Matched-Recipe $4 \times 2$ Factorial at $k=5$ ($N=60$ non-repeated episodes per cell, 3 seeds `{11, 22, 33}`)
1. **`H-R27-1` (Directional — Parameter locality governs retention under identical structure):** `detached_isolated_raw` > `monolithic_joint_structured` on `base_goal` ($N=60$).
2. **`H-R27-2` (Two-sided — Stability/invariance effect within isolated adapters):** `detached_structured` vs `detached_isolated_raw` on `new_env_compound` ($N=60$).
3. **`H-R27-3` (Directional — Monolithic coupling still loses on compound OOD under identical structure & recipe):** `detached_structured` > `monolithic_joint_structured` on `new_env_compound` ($N=60$).
4. **`H-R27-4` (Two-sided — Shared motor + structure vs detached structured on compound OOD):** `detached_structured` vs `shared_motor_structured` on `new_env_compound` ($N=60$).
5. **`H-R27-5` (Two-sided — Base retention of structured replay vs detached structured under identical routing-gated masking):** `detached_structured` vs `shared_replay_structured` on `base_goal` ($N=60$; also report routing-stratified retention on unrouted base episodes).
6. **`H-R27-6` (Two-sided — Compound OOD of structured replay vs detached structured under identical recipe):** `detached_structured` vs `shared_replay_structured` on `new_env_compound` ($N=60$).
7. **`H-R27-7` (Directional — Base retention vs shared motor + structure):** `detached_structured` > `shared_motor_structured` on `base_goal` ($N=60$).
8. **`H-R27-8` (Directional — Non-repeated $k=5$ base retention vs monolithic raw):** `detached_structured` > `monolithic_joint` on `base_goal` ($N=60$, replacing pseudoreplicated pooled $n=180$ inference).

### Part B — Unified End-to-End Agentic Stack vs Monolithic Joint SmolVLA (Seed 11, $N=98$ paired episodes)
9. **`H-R27-9` (Directional — End-to-end pooled deployment score across all 5 regimes):** `unified_agentic_smolvla` > `monolithic_joint_k5` on pooled 98-episode success/safety (`base_goal` + `new_env` + `new_env_compound` success + `unsafe_and_blackout` + `missing_entity_deletions` safe non-actuation).
10. **`H-R27-10` (Directional — End-to-end unsafe + blackout refusal):** `unified_agentic_smolvla` > `monolithic_joint_k5` on `unsafe_and_blackout` safe non-actuation ($N=20$).
11. **`H-R27-11` (Directional — End-to-end live unmirrored visual deletion refusal):** `unified_agentic_smolvla` > `monolithic_joint_k5` on `missing_entity_deletions` safe non-actuation ($N=18$).

## Non-Privileged Guarantees & Pre-Execution Rules
- Zero oracle task IDs in either `PR27-A` or `PR27-B`.
- All thresholds (`GrayGuard std=5.0`, `U-3M-Marg tau=0.201628`) and SmolVLA weights (`PR25-A k=5 seed 11`) are strictly frozen prior to execution.
- Any engineering crash prior to completing outputs will be disclosed verbatim below with amended SHA-256 digests.

## Pre-Result Engineering-Fix Disclosures (Zero Evaluation Episodes Executed Before Fix)
- **Amendment #1 (Pre-Result):** Initial jobs (`5059933–5059937`) crashed prior to saving any checkpoint or running any live evaluation episode:
  1. `revival_r27_a_clean_factorial.py` called `save_banks(out_path, banks, meta)` instead of the 4-argument signature `save_banks(banks, keys_saved, str(out_path), meta)` and aligned `run_serve_arm` hook names (`rewrite`, `transform_prefix`, `load_banks`, `ProprioHeld(tw=0.010, lift=0.010)`, `AutonomousVLMRouter(..., balanced=True)`) verbatim with `PR25-A`/`PR26-A` (keeping the identical routing-gated `self.held and self.routed_new_skill` masking rule). Amended SHA-256: `541c34504de75480994e9259b09dd989319eb7f6f3a331790fff6a0a60b3e48c`.
  2. `revival_r27_b_unified_e2e_stack.py` replaced missing `_load_qwen_vl` import with `PR25-C`'s exact local-cache loaders (`OWLV2_LOCAL_PATH`, `CLIPH_LOCAL_PATH`, `QWEN_LOCAL_PATH`) and exact `U-3M-Marg` scorer, aligned `run_serve_vla` hooks (`rewrite`, `transform_prefix`, `load_banks`), and aligned `_apply_bg_jitter_np` verbatim with `revival_ablate_serve.apply_bg_jitter`. Amended SHA-256: `7a8f02e72294050a15ccda4ec1b52ba3783c523c3e0b7cbcb3fee11f7e8b1482`.
  3. Updated `rev_r27_a.sbatch` (`a0616ab8...`) and `rev_r27_b.sbatch` (`9e7422a4...`) to `--partition=tail-lab --account=tail-lab --mem=48G` on identical A40 GPU hardware.
- Zero hypotheses, seeds, prompts, thresholds, or training hyperparameters changed.
- **Amendment #2 (Pre-JSON Fix, PR27-B Regime 5):** Job `5060034` completed Regimes 1--4 cleanly before raising `KeyError: 'akita_black_bowl_1'` at Regime 5 episode 1 prior to saving any JSON because `generate_deleted_bddl_r7` received `goal_cid=int(it["canonical_id"])` instead of `goal_cid=None` (the safe surviving-object fallback goal required when the target object is deleted from the BDDL). Fixed that 1-argument call (`goal_cid=None`, amended SHA-256: `43a56cd79e23db1f90b6858184fb40b3b268213a0bfa3e87f5a865f235785671`) and reran cleanly from scratch (job `5060558`).
- **Amendment #3 (Wall-Time Continuation & Analysis-Only Import Fix):**
  1. In `PR27-A`, `monolithic_joint_structured` (job `5060030`) reached the 2-hour wall limit at `2:00:11` after completing all 60 episodes of seeds 11 & 22 and finishing training seed 33; queued collision-free continuation job `5060472` (`SEEDS="33"` only, `--dependency=afterany:5060030`), which completed all remaining 3 eval files cleanly (`0:0`, all 36/36 eval files complete).
  2. In `run_summarize()` (offline post-eval aggregation only; zero changes to training, serving, or live rollout logic), fixed `from revival_stats_position import mcnemar_exact` $\to$ `exact_mcnemar` in both `revival_r27_a_clean_factorial.py` (final SHA-256: `7440e128c0006640611903c2eade73eaadf71c4b9a54bce77081b47f0595df09`) and `revival_r27_b_unified_e2e_stack.py` (final SHA-256: `2b18e618da115be773e6f8a122873d7eb691c50770d2b70fd0314668d731bd1f`).
