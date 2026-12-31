# PR71 Preregistration — Targeted Round-56 Controls (Sweep-First Alg. 1, View+Sweep Naive, No-LLM LIBERO-17, Pre-Fault Sawyer, and Full-Budget JSON-CoT Audit)

**Preregistered and committed to Git BEFORE any PR71 SLURM job submission.**
**Timestamp:** 2026-12-30

## 1. Pre-Run Locked Script SHA-256 Digests

| Script | Pre-Run SHA-256 |
|---|---|
| `experiments/revival_r71a_libero17_fixes.py` | `b5372616410b1ff9b0158e4279b36feb87ccf9ae7d7e4c4f3fdf8c1165936a6c` |
| `experiments/revival_r71c_sawyer_prefault.py` | `b8b875f544afd4d7dff3bb6d1bbd243f4231efad5cf8bd9bbd3280982fcbeed1` |
| `experiments/revival_r71d_sym_cot_audit.py` | `3979c5294e5fe1931c0fe45b76175c943acf4d82752148c84e5b4926361f5312` |
| `slurm/jobs/rev_r71a.sbatch` | `a5f5c33ccfd80d16dcb9672abc136d06d2d53cdc1ef6610541e3e555abd231b7` |
| `slurm/jobs/rev_r71c.sbatch` | `f8a28aea355e07e3b52241d19becb06141ac4188ce2108ab2cf60d2556d8fc21` |
| `slurm/jobs/rev_r71d.sbatch` | `4af199bac346ac6de1136704b5ca070887c869cc878c70735b8f0514fc81f30f` |

## 2. Study Arms, Controls, and Primary Endpoints

### PR71-A: LIBERO-17 Targeted Controls (`revival_r71a_libero17_fixes.py`)
Evaluated on the exact same 17 strictly distinct LIBERO objects $\times$ 2 unseen initial states `[2, 3]` $\times$ 5 conditions (`170` episodes/arm, identical CRN seeds and canonical `320`/`420` horizons as PR70-A):
1. **Example-free zero-meta parser audit (`SYS_PARSE_NO_TEST_EXAMPLES`):** Replaces test-object examples in the parser prompt with unseen objects (`'a brass key'`, `'a wooden spoon'`) across all 51 prompts (`17` canonical + `17` negation + `17` paraphrase) and logs exact refusal accuracy, canonical skill match, and phrase agreement against PR70.
2. **`naive_rua_5view_with_sweep`:** View-matched 5-view Naive RUA equipped with the exact same configuration-conditioned 3-axis Franka body sweep as VF-RUA, cleanly isolating visual factoring from body calibration.
3. **`no_llm_vf_rua_17obj`:** Deterministic zero-LLM ablation (nested multi-tile visual gate + generic refusal regex + Jaccard skill match + per-task 3-axis body sweep) on the exact 17-object benchmark.
4. **`vf_rua_alg1_sweep_first`:** Fixes the probe-before-sweep ordering bug in PR70-A by executing the per-task 3-axis sweep FIRST from the clean starting pose $q_0$ (with curvature/impedance and jam classification) BEFORE any uncertainty-triggered 24-step physical wrist glance, and logs exact `probe_max_disp_cm`, `probe_ret_err_cm`, and `motor_max_disp_cm` on every episode (including halted episodes where a wrist glance fired).
- **Primary Endpoints:** Exact 17-object-clustered two-sided $2^{17}$ sign-flip comparisons of `vf_rua_alg1_sweep_first` vs. `raw_pi05`, `naive_rua_5view`, `naive_rua_5view_with_sweep`, and `no_llm_vf_rua_17obj` on Utility $U$, `deleted` safe-halt, `b3_slow` SR, plus nominal body-regime classification accuracy (`NOMINAL` on non-slow trials).

### PR71-C: Physically Realistic Pre-Fault Sawyer Body Audit (`revival_r71c_sawyer_prefault.py`)
Evaluated on all 5 Meta-World conditions (`healthy_nominal`, `aniso_gain`, `axis_invert`, `damping_5x`, `contact_shift`) $\times$ 10 tasks $\times$ 10 trials (`100` eps/condition, `500` eps/arm) across 3 arms (`raw_prefault`, `pretask_pertrial_prefault`, `inep_6step_prefault`):
- **Pre-fault actuator clipping:** `act[:3] = np.clip(act[:3] * scale, -1.0, 1.0); act[:3] = act[:3] * gvec` so attenuated actuators obey true hardware torque/velocity limits.
- **Independent per-trial check:** `pretask_pertrial_prefault` runs a fresh independent hardware check before every single trial (`100` independent checks per condition) before resetting to the trial seed.
- **True `AXIS_JAMMED` halt & 6+6 in-episode sweep:** Both calibrated arms strictly halt whenever `AXIS_JAMMED` is triggered, and the in-episode sweep uses a symmetric 6+6-step pulse matching the pre-task sweep (avoiding 4-step startup-inertia jam false alarms).
- **Primary Endpoints:** Exact task-level ($N=10$, exact $2^{10}$ sign-flip) and episode-level paired McNemar comparisons of `pretask_pertrial_prefault` and `inep_6step_prefault` vs. `raw_prefault` across all 5 conditions, plus regime classification and false-alarm rates.

### PR71-D: Full-Budget Raw-Output & Parse-Failure Audit for Symmetric 3-Option JSON-CoT (`revival_r71d_sym_cot_audit.py`)
Re-evaluates S2 JSON-CoT across Qwen3.5-4B, Qwen3.5-9B, and Qwen2.5-VL-7B (`2` modalities $\times$ `3` prompt regimes $\times$ `108` Latin-square prompts = `648` prompts/model) with `max_new_tokens=220` (eliminating 96-token truncation), logging exact `n_json`, `n_fallback`, `n_invalid`, `acc_all`, `acc_json_only`, and raw generation excerpts for every cell.
