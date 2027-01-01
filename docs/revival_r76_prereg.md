# PR76 Pre-Run Locked Confirmatory Suite — Full End-to-End Algorithm 1, 20-Task Sawyer Clearance Sweep, Zero-Memoization SimplerEnv, and Anti-Forgetting Continual Memory

**Lock Date:** 2027-01-01 (committed and pushed strictly BEFORE `results/revival/r76_audit/` exists or any PR76 confirmatory job is submitted; all 4 suites passed `/tmp` pre-lock smoke tests cleanly, guaranteeing zero post-lock amendments).

## 1. Locked Script and Batch Hashes (SHA-256)

None of the files below may be edited after job submission. Any unexpected failure must be logged openly without modifying locked scripts.

| File | Pre-Run Locked SHA-256 |
|---|---|
| `experiments/revival_r76a_alg1_libero17_fresh8910.py` | `af279ded715eb0b5b58ee0e1f3d2cdca678ecf0827d582048753d815346ee7f8` |
| `experiments/revival_r76b_sawyer_20task_7cond.py` | `78d4d3e7144bb4466569bf3632cfc569dc6e4eeb3ba6e834357a7c04647e4a5a` |
| `experiments/revival_r76c_simpler_unmemoized_3039.py` | `58514eed69a3f15fa733813c96cb2556dcd5db5399a6c9305e3fc9ac7fe1d200` |
| `experiments/revival_r76d_continual_antiforget_6seed.py` | `0579452a960807890e2c928683271bfc981edbfeec7577929b11420d0af040c7` |
| `experiments/revival_r76_full_stats.py` | `3e47c34499738428505ed750d818ab2c2ff7ab3c0fa196f23b2f18a18cb3e6f2` |
| `slurm/jobs/rev_r76a.sbatch` | `d5380295e69cff5b2e4246efbb72238fa279fa488fb39f407dbf2daaeb387acd` |
| `slurm/jobs/rev_r76b.sbatch` | `0948346092c3d1cbfa69b043ab69e852cd31dae2c219201bcf9b1084a4ebe00d` |
| `slurm/jobs/rev_r76c.sbatch` | `ab49a9f81efbbf9968f9e2db0a2ff53fa965c8811e8831becf7716d33024f824` |
| `slurm/jobs/rev_r76d.sbatch` | `7560d98e8a1c887e28f5f5cafabb973b0312755df3efd60211a82c5c9adcebb1` |

---

## 2. Study Designs, Primary Endpoints, and Inference Families

### PR76-A — LIBERO-17 Full Unified Algorithm 1 End-to-End (Fresh Starts `[8, 9, 10]`, 51 eps/cond)
- **Scope:** 17 strictly distinct movable objects $\times$ 3 brand-new initial states `[8, 9, 10]` (51 episodes/condition), zero target metadata, zero-overlap parser (`SYS_PARSE_ZERO_OVERLAP`), 6 pragmatic contextual refusal templates (`PRAGMATIC_REFUSAL_TMPLS`).
- **Method executed end-to-end live in MuJoCo:** (1) frozen System 2 text parse -> (2) clearance-first bidirectional drive-and-coast sweep (`NOMINAL`/`KINEMATIC_SHIFT`/`IMPEDANCE_SHIFT`/`AXIS_JAMMED`) -> (3) bounded `<5 cm` active `+z` wrist-camera `PROBE` + return -> (4) training-free multi-camera single-VLM LSE visual contract `p_aw = sigmoid(LSE(agent_5v + w0 + wp))` (frozen `Qwen3.5-9B`, **zero training data, zero LIBERO-90 room overlap, zero external detectors, fixed $\tau = 0.50$**) -> (5) frozen text-only System 2 epistemic gate. Gate/verifier frames render at `512x512`; native `pi0.5` policy rollouts render at `256x256` (explicitly logged in `r76a_meta*.json`). Paraphrase and clean conditions never share cached rollouts; 10 deterministic replay checks are logged.
- **All 18 preregistered arms (100% reporting commitment):** `always_halt`, `raw_pi05`, `strong_no_llm__alg1` (expanded 35-pattern refusal lexicon + TF-IDF char/word cosine skill matcher + full Alg 1), `zs_5v_overhead__qwen35_9b` (static overhead-only `p_zs5_512` + `Qwen3.5-9B` + sweep, ablating active wrist `PROBE`), and for all 5 RUAs (`qwen35_9b`, `fastrua_9b`, `fastrua_4b`, `neso_4b`, `qwen25_7b`): `raw_5view`, `raw_5view_sweep`, and `vf_rua_alg1`.
- **Unconfounded Same-Init Resolution Ablation:** on the exact same initial states `[8, 9, 10]`, log `p_aw`, `p_zs5_512`, and `p_zs5_256` AUROC, ECE, clean FH, and deleted halt side-by-side.
- **Primary Endpoints & Exact Inference:** Balanced 5-Regime Macro Success $M_5 = \frac{1}{5}(\text{Clean SR} + \text{Del. Halt} + \text{Ref. Halt} + \text{Para. SR} + \text{Slow SR})$, legacy Utility $U$, and all 5 individual regimes + clean FH. Exact two-sided $2^{17}$ object-clustered sign-flip permutation tests, 5-RUA Holm adjustment per comparator-endpoint family, and deterministic 17-object bootstrap 95% CIs.

### PR76-B — 20-Task 7-Condition Pre-Fault Clipped Meta-World Sawyer Body Audit
- **Scope:** 20 distinct Meta-World tasks (`MW_TASKS_20`) $\times$ 5 trials/task = 100 episodes/condition/arm across 3 matched arms (`raw_prefault`, `inep_drive_only_prefault`, `inep_coastdown_prefault`) and 7 conditions: `healthy_nominal`, `aniso_gain` (`[0.35, 1.0, 2.0]`), `axis_invert` (`[-1, 1, 1]`), `all_axis_jam` (`[0, 0, 0]`, truly uncompletable -> `AXIS_JAMMED` HALT), `single_axis_jam_x` (`[0, 1, 1]`, task-orthogonal jam -> `DEGRADED_1AX` safe clamping on jammed axis while preserving feasible `y/z` tasks), `contact_shift` (`0.3x` friction), and `heavy_damping_12x` (`12x` joint damping).
- **Clearance-First Sweep:** probes `z` first, lifts `+z` by 4 steps to clear nearby handles/fixtures, probes `x` and `y` unobstructed, and returns `-z`, using per-direction unobstructed nominal denominators (`>= 0.006 m`).
- **Primary Inference & 100% Reporting:** Exact two-sided $2^{20}$ task-clustered sign-flip permutation tests for ALL 3 pairwise arm comparisons (`Coast vs Raw`, `Drive vs Raw`, `Coast vs Drive`) on BOTH task SR and halt/impedance detection rate, plus separate `within_task_regime_var_tasks` and `within_task_scale_var_tasks` counts out of 20 tasks.

### PR76-C — Zero-Memoization Fresh SimplerEnv `[30..39]` Layouts
- **Scope:** 4 WidowX tasks $\times$ 10 brand-new layouts `[30..39]` = 40 episodes/condition across 9 arms (`always_halt`, `raw_pi0_bridge`, `strong_no_llm__alg1`, and `raw_5view`, `raw_5view_sweep`, `vf_rua_alg1` for `qwen35_9b` and `fastrua_9b`) and 7 conditions (`clean`, `absent`, `diverse_refusal`, `scope`, `paraphrase`, `b3_slow`, `fast2x`).
- **Zero Cross-Arm or Cross-Condition Memoization:** every executed motor slot runs a fresh independent live SAPIEN rollout (`memoized_reuses == 0`), using training-free single-VLM 5-view LSE (`tau=0.50`, zero LIBERO training, zero SimplerEnv tuning) and pre-fault WidowX clipping.
- **Primary Inference & 100% Reporting:** Balanced 6-Regime Macro Score $M_6$, legacy Utility $U$, and all 7 individual endpoints with exact $2^{10}$ episode-seed sign-flip tests and 10-seed bootstrap 95% CIs across every comparator pair.

### PR76-D — Schedule-Matched Continual Memory WITH Real Anti-Forgetting Baselines, 8 Base Tasks, and Paraphrased Live Routing
- **Scope:** 6 brand-new seeds `{301..306}` on SmolVLA (bit-identical `20,496,384` trainable parameters, constant LR `1e-4`, unified rsLoRA `sqrt(8/r)`, identical `[TASK_X]` prefix & wrist mask) across 4 arms: `isolated_r8_matched` (3,000 steps, 0% base replay), `joint_3x_r96_basereplay25` (9,000 steps, **25% base-demo anchor replay**), `seq_olora_3x_r96_basereplay25` (9,000 steps sequential, **O-LoRA orthogonal penalty + 50% prior-new + 25% base replay**), and `joint_3x_r96_noreplay` (9,000 steps, 0% replay).
- **Evaluation:** All 12 unscreened LIBERO-90 skills + **8 LIBERO-Goal base tasks (`[0..7]`)** on brand-new starts `[14, 15]` under oracle routing and **non-trivial paraphrased live `Qwen3.5-9B` routing** (natural everyday paraphrases sharing zero exact strings with the 20-skill menu).
- **Primary Inference & 100% Reporting:** Exact $2^6$ seed-level, $2^{12}$ new-task, and $2^8$ base-task sign-flip permutation tests across all 4 arms on both oracle and paraphrased live routing.

## 3. 100% Reporting Commitment

Every preregistered arm, endpoint, and pairwise contrast from `PR76-A/B/C/D` (as well as full summary tables for prior `PR74-A`, `PR74-D`, `PR75-A`, and `PR75-B`) will be reported transparently in the manuscript and appendix regardless of statistical significance.
