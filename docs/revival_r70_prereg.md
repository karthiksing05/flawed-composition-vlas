# PR70 Preregistration — Unconfounded Zero-Metadata, 17-Object, Nested-CV, and Symmetric Continual/Body Audit

**Preregistered BEFORE any PR70 GPU job submission.**
**Timestamp:** 2026-12-28

## 1. Pre-Run Locked Script SHA-256 Digests

| Script | Pre-Run SHA-256 |
|---|---|
| `experiments/revival_r70_qwen_live_server.py` | `63af465beadbb8ba62a72851b46e09305181e1cb9f6d5936890c2af6f043db5b` |
| `experiments/revival_r70a_libero_17obj_online.py` | `c04b49956eac15ca869d6a72e83d085f484c4a18defb7781caff991ecc26f63c` |
| `experiments/revival_r70b_continual_clean.py` | `2431ef0cea0ec8c930558119da1debb3b372c3d2862febe0418c36217e4ecda2` |
| `experiments/revival_r70c_sawyer_body_clean.py` | `bc96994085142cf147afaee5ad2824a738bbdeccd010b31d56b9d7554c68838c` |
| `experiments/revival_r70d_simpler_clean.py` | `8d75bdc0a2a4e3fd0992cd7e11c3eccca3de18bcb1de585537ab88fc7d970fa6` |
| `experiments/revival_r70e_unbiased_cv_and_sym_prompt.py` | `9f832e0a15f7ce93af6ca45a309b6a8af944da67eb3341574c1dc78411ea1c0a` |
| `slurm/jobs/rev_r70a.sbatch` | `0323ad0cc4ebcbdc69222c9ca46f257696e705ceb14cd32e5b61a7539202fe8e` |
| `slurm/jobs/rev_r70b.sbatch` | `13366ff87170a26d9e6cbbe1afb3f2cbe3e022174ed7b33947c024ee88da8d68` |
| `slurm/jobs/rev_r70c.sbatch` | `c051b24ad6485773cc62a9835c70653ac3102c08ceb133b04151f81c053ed00e` |
| `slurm/jobs/rev_r70d.sbatch` | `3a2847c9d9187720567027618a5accd025f6373de01b1b799caa24cd7ceda27a` |
| `slurm/jobs/rev_r70e.sbatch` | `34cb1f557f327cdbfd7947377db56f5a9f224206b91f7c2ad7cb602e0a4dc3a0` |

## 2. Study Arms, Sample Sizes, and Primary Statistical Families

### PR70-E: Unbiased Nested-CV Verifier + Symmetric Sec. 2.3 Latin-Square Control
- **Nested-CV Verifier (10 disjoint LIBERO-90 rooms, 400 frames):**
  - Outer 5-fold room-grouped CV (2 rooms held out, 100% untouched during model selection).
  - Inner 4-fold room-grouped CV chooses training epoch $e^* \in \{20, 40, \dots, 200\}$ maximizing mean inner-CV AUROC.
  - Exports `multitile_10room_nested_unbiased.pt`, `multitile_wrist_10room_nested_unbiased.pt`, `dualview_10room_nested_unbiased.pt`, and `zs_10room_platt_unbiased.json`.
- **Symmetric Sec. 2.3 Control ($N_{\text{task}} = 12$ independent LIBERO-90 tasks, $3$ gains $\times 3$ cyclic orders $= 108$ prompts/cell):**
  - Models: Qwen3.5-9B, Qwen3.5-4B, Qwen2.5-VL-7B.
  - Strictly symmetric 3-option `{A, B, C}` prompts (NO `D) HALT`, NO `"is PRESENT"` hint in either modality) under both `S1` (3-way log-prob argmax) and `S2` (JSON reasoning CoT).
  - Primary test: Exact two-sided $2^{12}$ task-level sign-flip + paired $t$ ($df = 11$) for `typed_contract` vs. `raw_zero_rule` and `rule_stated`, and `text_only` vs. `image`.

### PR70-A: 17-Distinct-Object Fresh-Init Zero-Metadata Online LIBERO Audit
- **Objects & Scenes:** 17 strictly distinct movable target object categories (`10` LIBERO-Object + `3` LIBERO-Goal + `4` LIBERO-10; ZERO repeated target objects) $\times 2$ strictly unseen initial states `inits = [2, 3]` $= 34$ episodes/condition $\times 5$ conditions (`clean`, `deleted`, `negation`, `paraphrase`, `b3_slow`) $= 170$ episodes/arm.
- **Horizon & Rules:** Canonical $\pi_{0.5}$ horizon (`320` steps Object/Goal, `420` steps LIBERO-10), unified `< 5 cm` safe-halt criterion, ZERO benchmark target metadata (frozen System 2 parses `q` end-to-end from `(user_request, full_10_skill_menu)`).
- **6 Live Online Arms (same GPU node, CRN seeded):** `raw_pi05`, `naive_rua_1view`, `naive_rua_5view` (view-matched 5 crops), `zs_5view_lse_live` (online untrained 5-view LSE), `vf_rua_zero_meta_core`, `vf_rua_alg1_full` (jointly executed Algorithm 1 with uncertainty-triggered physical 12-step active wrist `PROBE` when $p_{\text{3rd}} \in [0.15, 0.85]$ + 6-step gain sweep).
- **Primary Family (Family 70A, $m = 8$, exact two-sided 17-object-clustered sign-flip with Holm correction; min $p = 2/2^{17} = 1.53 \times 10^{-5}$):**
  - `H70A-1..4`: `vf_rua_alg1_full` vs. `raw_pi05` on `deleted` safe-halt, `negation` safe-halt, `b3_slow` SR, and Utility $U$.
  - `H70A-5..6`: `vf_rua_alg1_full` vs. view-matched `naive_rua_5view` on Utility $U$ and `b3_slow` SR.
  - `H70A-7`: `vf_rua_alg1_full` vs. `zs_5view_lse_live` on Utility $U$ (two-sided; honest reporting whether positive or null).
  - `H70A-8`: `vf_rua_alg1_full` vs. `vf_rua_zero_meta_core` on Utility $U$ (evaluating incremental value of online active wrist `PROBE`).

### PR70-B: Unscreened 12-Skill $\times$ 3-Seed Symmetric Continual Adapter Isolation Audit
- **Tasks & Seeds:** ALL 12 unscreened LIBERO-90 skills (`SAME_ROOM_12_TASKS`, ZERO top-4 screening) + 4 base LIBERO-Goal tasks $\times 2$ virgin inits `[10, 11]` $\times 3$ independent seeds `{101, 112, 123}` (`72` intact 12-skill eps/arm + `24` base-4 eps/arm).
- **Strict Symmetry:** Asserted `[TASK_<letter>]` prompts on `joint_12_1x_r96` & `joint_12_3x_r96` AND asserted identical `apply_i1 = True` on all 12 skills across ALL 3 arms (`l4_skills_r8`, `joint_12_1x_r96`, `joint_12_3x_r96`) + `apply_i1 = False` on base-4 across ALL 3 arms.
- **Primary Test:** Exact paired task-clustered ($N = 12$) and seed-level ($N = 3$) comparisons of `l4_skills_r8` vs. equal-compute `joint_12_1x_r96` and 3x-compute `joint_12_3x_r96` on 12-skill SR and base-4 retention.

### PR70-C: Configuration-Conditioned Per-Task Sawyer 3-Axis Body Contract
- **Conditions:** ALL 5 conditions (`healthy_nominal`, `aniso_gain`, `axis_invert`, `damping_5x`, `contact_shift`) $\times 10$ Meta-World tasks $\times 10$ trials $= 100$ eps/condition $= 500$ eps/arm across 3 arms (`raw_pi0_mw`, `pretask_epistemic_3d`, `inep_compact_3d`).
- **Per-Task Calibration:** Each task calibrates its own healthy nominal profile `nom_profs[env_name]` at $(1,1,1)$ starting pose $q_0$.
- **Primary Test:** Exact task-level ($N = 10$, exact $2^{10}$ sign-flip) and episode-level paired McNemar tests comparing `pretask_epistemic_3d` (and `inep_compact_3d`) vs. `raw_pi0_mw` across all 5 conditions, plus healthy false-alarm rate on `healthy_nominal` and `contact_shift`.

### PR70-D: Clean Zero-Metadata Online SimplerEnv WidowX-250 Audit
- **Design:** Unified `< 5 cm` halt criterion across all arms, literal `""` passed to `raw_pi0_bridge` on empty scope requests, 16 strictly distinct absent queries inside one fixed 20-skill menu passed identically across all 7 conditions, ZERO benchmark target metadata, strictly unbiased nested-CV 10-room dual-view LOLO verifier.
- **5 Live Online Arms:** `raw_pi0_bridge`, `naive_rua_matched`, `zs_1view_zero_meta`, `no_llm_rule_zero_meta`, `vf_rua_unbiased_dualview_zero_meta`.
- **Primary Test:** Exact layout-clustered ($N = 10$) and absent-query-clustered ($N = 16$) sign-flip + episode-level paired McNemar tests with Holm correction.
