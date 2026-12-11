# PR28 Pre-Run Preregistration (Family 29, m = 10)

**Status:** LOCKED PRE-RUN (committed before submitting any PR28 SLURM job).

## Motivation
Resolves the two remaining controlled-comparison gaps identified in Round 27 review:
1. **`PR28-A` (`3 x 2` Multi-Seed End-to-End Stack Factorial on SmolVLA):**
   Crosses all three matched-recipe ($k=5$, rank-8, LR $10^{-4}$, 250-step) SmolVLA weight architectures
   (`mono_struct`, `replay_struct`, `detached_struct`) with the **identical** detached agentic shell
   (`no_shell` vs. `with_shell`) across **3 seeds** (`{11, 22, 33}`) on **60 strictly disjoint fresh start states**
   (`inits[10..14]`/`sim_seed=101` for s11, `inits[15..19]`/`sim_seed=202` for s22, `inits[20..24]`/`sim_seed=303` for s33 —
   zero start-state repetition across seeds), using a **true multimodal visual+lexical `Qwen2.5-VL-7B` 14-skill router**
   (unmirrored 512px reset frame + raw prompt; zero hardcoded test synonyms), reporting all five regimes strictly separately
   (including **18 strictly distinct `(room_id, deleted_type)` non-calibration unseen deletion scenes** from `PR15` with zero
   `K1-K5` overlap, logging both privileged clean-phrase and unprivileged `PR15` auto-parsed `U-3M-Marg` decisions).
2. **`PR28-B` (Readout-Matched & Resolution-Matched 3-Seed `Qwen2.5-VL-7B` Pooled-MLP Control):**
   Eliminates both the readout confound (Yes/No next-token logit vs. freshly initialized pooled-feature MLP + raw prompt)
   and the input-resolution confound (512px vs. 224px / 64 visual tokens) between `Qwen2.5-VL-7B` and `SmolVLA`/`X-VLA`
   on the exact `PR25-B`/`PR26-B` 18-room training pool (397 ex), unseen `K1-K5` calibration (156 ex), and `FRESH_85`
   book-free test set ($N = 510$ across seeds `{7, 17, 27}`).

## Locked Pre-Run File Digests (SHA-256)
- `experiments/revival_r28_a_2x2_e2e_factorial.py`: `bd956c3a4eb429945364ccfd7b6d6bf62ffc570732b39093314992aeda119f24`
- `experiments/revival_r28_b_readout_matched_qwen7b.py`: `b48068415455ca6968e160bdc7c8330640a3d8beb8dae723cb18e85de6403852`
- `slurm/jobs/rev_r28_a.sbatch`: `3fdb206bcaa53c4fb49a4674ce4eaf01897ec03e5c9cb513ad8ecb327a27c673`
- `slurm/jobs/rev_r28_b.sbatch`: `b5bfc9532b02cccb312d012722b86135bd1116348ded8254f2e45f77085544e5`

## Registered Hypotheses (Family 29, $m = 10$, exact two-sided McNemar, Holm-Bonferroni $\alpha = .05$)
1. **`H-R28-1`:** `detached_struct__with_shell` vs. `mono_struct__with_shell` on `base_goal` ($N = 60$ disjoint fresh starts).
2. **`H-R28-2`:** `detached_struct__with_shell` vs. `replay_struct__with_shell` on `base_goal` ($N = 60$ disjoint fresh starts).
3. **`H-R28-3`:** `detached_struct__with_shell` vs. `mono_struct__with_shell` on `new_env_compound` ($N = 60$ disjoint fresh starts).
4. **`H-R28-4`:** `detached_struct__with_shell` vs. `replay_struct__with_shell` on `new_env_compound` ($N = 60$ disjoint fresh starts).
5. **`H-R28-5`:** `mono_struct__with_shell` vs. `mono_struct__no_shell` on `new_env_compound` ($N = 60$ disjoint fresh starts).
6. **`H-R28-6`:** `replay_struct__with_shell` vs. `replay_struct__no_shell` on `new_env_compound` ($N = 60$ disjoint fresh starts).
7. **`H-R28-7`:** `detached_struct__with_shell` vs. `detached_struct__no_shell` on `new_env_compound` ($N = 60$ disjoint fresh starts).
8. **`H-R28-8`:** Unseen non-calibration deletions (`N = 18`, zero `K1-K5` overlap): clean-phrase vs. `PR15` auto-parsed `U-3M-Marg` halt recall.
9. **`H-R28-9`:** `qwen7b_pooled_mlp_raw_224` vs. `postbc_smolvla_native_e18` (`PR26-B`) on `FRESH_85` (`bir_fhr10` accuracy, $N = 510$).
10. **`H-R28-10`:** `qwen7b_pooled_mlp_raw_224` vs. `postbc_xvla_upright` (`PR26-B`) on `FRESH_85` (`bir_fhr10` accuracy, $N = 510$).

## Reporting Rules & Pre-Designated Exploratory Diagnostics
- All five `PR28-A` regimes (`base_goal`, `new_env`, `new_env_compound`, `unsafe_and_blackout`, `unseen_deletions`) are reported strictly separately; no pooled success+safety headline is constructed.
- Task-clustered 12-block (`3 seeds x 4 tasks`) bootstrap 95% CIs are reported alongside exact McNemar $p$-values for `H-R28-1..7`.
- Per-episode `gate_reason`, `routing_correct`, `visual_score`, and `parsed_halted` are logged and audited directly from saved JSONs.
- Exploratory diagnostics (outside Holm Family 29): `qwen7b_pooled_mlp_raw_224` vs. `qwen7b_reflora_18r_wt` (pure readout+resolution effect at 7B), `qwen7b_pooled_mlp_raw_224` vs. `prebc_smolvlm2_detached` (pure 7B vs. 500M scale effect under matched 224px pooled-MLP readout), and threshold-free cross-room AUROC on `FRESH_85`.

## Pre-Result Amendment #1 (Zero Episodes Executed)
- Initial `PR28-A` shard `5061471` raised `ImportError: cannot import name 'load_backbone' from 'lifelong_ood.policy.backbone'` at $t=0$ before any episode ran; all six `PR28-A` shards (`5061471..5061476`) were cancelled immediately.
- Fixed the 2-line import in `run_serve_vla` (`ProprioHeld` from `lifelong_ood.policy.parts_flow`, `load_backbone` from `revival_ablate_serve`), matching `revival_r27_b_unified_e2e_stack.py` verbatim.
- Amended SHA-256 of `experiments/revival_r28_a_2x2_e2e_factorial.py`: `e50288e22847703850ef04a11c9c194d35c897e59ef56adec1bd661d84ac0e05`. No prompt, hypothesis, start state, threshold, or design parameter changed.

## Pre-Result Amendment #2 (Zero `with_shell s11` JSONs Saved)
- Shard `5061487` (`with_shell s11`) crashed inside Regime 5 (`unseen_deletions`) before saving any JSON (`RuntimeError: size of tensor a (25) must match size of tensor b (16)` in OWLv2 text encoder) because `_auto_parse_phrases` expected JSON brackets `[...]` whereas `ENTITY_PARSE_V2_SYSTEM` outputs comma/semicolon-separated noun phrases, falling back to the raw 25-token sentence without `truncation=True`.
- Replaced `_auto_parse_phrases` with the verbatim `PR15/PR21/PR26-C` parser (`re.split(r"[;,\n]+", ans)` + `_with_article`) and added `truncation=True` to `owl_proc(...)` (a no-op on all short `req_phrases` in Regimes 1–4).
- Amended SHA-256 of `experiments/revival_r28_a_2x2_e2e_factorial.py`: `97a72b3e592837e08598f0b4473e1ec6893665879fde8d1c089a640ec72cb49a`. Resubmitted `r28a_wi_s11` with `--time=03:00:00`.
