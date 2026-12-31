# PR72 Preregistration — Upgraded Grounded-VLM Verifier v2, Universal 5-RUA Drop-In Plug-In Study, and Dual-Phase Coast-Down Sawyer Body Contract

**Preregistered and committed to Git BEFORE any PR72 SLURM job submission.**
**Timestamp:** 2026-12-30

## 1. Pre-Run Locked Script SHA-256 Digests

| Script | Pre-Run SHA-256 |
|---|---|
| `experiments/revival_r72a_grounded_verifier.py` | `40220c2d5211edc4dff3e53ce5df80f179f5d76cae9c46e7d9e10d7ca349fe06` |
| `experiments/revival_r72b_universal_rua_plugin.py` | `b49731191bc440b208e02ee297ef88661c36a8b8bc214f9c67a808222bd6bb7a` |
| `experiments/revival_r72c_sawyer_coastdown.py` | `5d5506fda18652883b848a3e7ed72b0c94bf3da3aec2abd2bf5155804b48e8d5` |
| `slurm/jobs/rev_r72a.sbatch` | `d06bb42864665e1d555e216dcacb11c31b268ba2a9ef0b1c26d0dd8cef5908a8` |
| `slurm/jobs/rev_r72b.sbatch` | `75983900873f2c40b345c65ad954270483ac251559fd793ba5badf99601bf1a2` |
| `slurm/jobs/rev_r72c.sbatch` | `2e638772c8a8ac766b842da15a69ad4279f1f908d7f82f0cfeeb0d86bda1d588` |
| `experiments/revival_r72d_simpler_v2.py` | `07221b48611757fcf02525cea4c10427b3e5e9dfe66eaf7d1c0fb15b07353ade` |
| `slurm/jobs/rev_r72d.sbatch` | `e0e874cfeafdee4ad17c482af459040e826a30417c447b18da5864ff083d0b63` |

### Strictly Pre-Output Amendment #1 (Zero Results Written)
Fixed GroundingDINO padded-logit shape slicing (`out.logits[:, :, :ids.shape[1]]`) before token masking in `r72a/b/d` and switched `rev_r72a.sbatch` to `gpu:2080_ti:1` (45 min) for immediate scheduling:
- `experiments/revival_r72a_grounded_verifier.py`: `ae55f285eceae840a1276cc25adc18d49f4a223ea5344776999aec994d92eba3`
- `experiments/revival_r72b_universal_rua_plugin.py`: `301e23cf7294751923497e9ea1a9af89ea865eb3547d257c5e975187386e4eed`
- `experiments/revival_r72d_simpler_v2.py`: `7f56c83983aeee56ef282cc9f0f8085be7a3595c1a81b69ada18bd141d3f6640`
- `slurm/jobs/rev_r72a.sbatch`: `24b4ca6da6c2a02691ff90894f9bc95cd8b9c82db2291b0641c4da42fa25721c`

### Strictly Pre-Output Amendment #2 (Zero PR72-D Outputs Written)
Fixed SimplerEnv manifest filename (`simpler_manifest.json` -> `manifest.json`) in `revival_r72d_simpler_v2.py`:
- `experiments/revival_r72d_simpler_v2.py`: `df1af44a88f24ec314dbeffc001fb10964876667558a2cdebc149f2eba3a048a`

### Strictly Pre-Output Amendment #3 (Zero Verifier-v2/Rollout Outputs Written)
Matched Qwen3.5-9B stream extraction (`[last_h, mean_h]` 8192-d hook vectors + softmax-weighted tile features) bit-for-bit to PR70/PR72-A in `revival_r72b_universal_rua_plugin.py` and `revival_r72d_simpler_v2.py`:
- `experiments/revival_r72b_universal_rua_plugin.py`: `de3ba7f0893a1487aae915215fd8be9f143a7058a22e7d97e49ebcf00b16aca2`
- `experiments/revival_r72d_simpler_v2.py`: `cb123218568366e9641979433d61bc91cd5547ff558b8a68cd0397ba451b60d3`

## 2. Upgraded Method Components and Primary Endpoints

### PR72-A: Upgraded Localized Grounded-VLM Verifier (`revival_r72a_grounded_verifier.py`)
- **Engineering upgrade over PR70-E:** Replaces the 32-unit softmax MLP over average-pooled 4096-d streams with a strictly convex L2-regularized logistic combiner fusing: (a) localized open-vocabulary detector peak confidences from strictly frozen `OWL-v2` and `GroundingDINO` across 5 tabletop views (1 global + 4 overlapping tiles), (b) frozen `Qwen3.5-9B` multi-view yes/no log-odds, and (c) nested-OOF early (L8) and late (L32) ridge projections.
- **Training & calibration:** Strict $5{\times}4$ nested room-grouped CV solely on the 10 room- and task-disjoint LIBERO-90 pretraining rooms ($N=400$). Inner 4-fold CV minimizes binary cross-entropy over $\lambda \in \{0.05, 0.15, 0.5, 1.5, 5, 15, 50, 150\}$.
- **Primary endpoints:** Out-of-fold 10-room CV AUROC and ECE vs. zero-shot VLM and detector-only baselines; zero-shot transfer AUROC and ECE on `FRESH-85`, `LIBERO-4Suite`, `LIBERO-20`, and zero-shot $\tau=0.50$ transfer on `SimplerEnv` (no SimplerEnv threshold tuning).

### PR72-B: Universal Drop-In Plug-In Across Five Distinct RUA Backbones (`revival_r72b_universal_rua_plugin.py`)
- **Five distinct RUA backbones:** `Qwen3.5-9B`, `Qwen2.5-VL-7B`, `Fast-RUA-9B-SFT`, `Fast-RUA-4B-SFT`, and `NeSo-4B` (three late-2026 specialized SFT/RL RUAs + two general-purpose open VLMs).
- **Protocol:** Cluttered 17-object LIBERO (`17` strictly distinct movable objects $\times$ `2` fresh unseen initial states `[2, 3]` $\times$ `5` conditions = `170` eps/arm, canonical 320/420 horizons, zero benchmark target metadata, strictly example-free parser prompt with zero test-object examples).
- **Paired comparisons per RUA backbone:** `{rua}__raw_5view` (raw 5 tabletop views) vs. `{rua}__fec_v2` (exact same frozen RUA in single-pass text-only mode + PR72-A verifier at $\tau=0.50$ + sweep-first 3-axis body contract), plus `{rua}__raw_5view_sweep` controls (`Qwen3.5-9B`, `Fast-RUA-9B`) isolating visual factoring from body calibration, plus `no_llm__fec_v2` (100% deterministic regex phrase extraction, zero LLM calls).
- **Primary endpoints:** Exact 17-object-clustered two-sided $2^{17}$ sign-flip comparisons of `{rua}__fec_v2` vs. `{rua}__raw_5view` (and vs. `{rua}__raw_5view_sweep`, `raw_pi05`, and `zs_5view_lse_live`) on Utility $U$, deleted-target safe-halt, paraphrase SR, and $0.35\times$ body-shift SR across all 5 RUAs.

### PR72-C: Upgraded Dual-Phase Drive + Settle/Coast-Down Sawyer Body Contract (`revival_r72c_sawyer_coastdown.py`)
- **Engineering upgrade over PR70-C/PR71-C:** Executes a 6-step drive (`amp=0.45`) + 3-step zero-command settle/coast + 6-step return + 3-step settle per axis independently before EVERY trial (`100` independent checks/condition), enforcing strict **pre-fault** actuator clipping (`np.clip(act * scale, -1, 1) * gvec`) and strict **HALT** on `AXIS_JAMMED`.
- **Impedance separation:** Detects `IMPEDANCE_SHIFT` via normalized settle-creep deviation $|r_{\text{settle}} - r_{\text{settle}}^{\text{nom}}|$ alongside velocity curvature and return error, withholding harmful open-loop gain amplification under $5\times$ passive viscous damping.
- **Primary endpoints:** Exact 10-task ($2^{10}$) sign-flip and paired episode McNemar tests across all 5 conditions (`healthy_nominal`, `aniso_gain`, `axis_invert`, `contact_shift`, `damping_5x`), plus healthy false-alarm rate and `IMPEDANCE_SHIFT` detection rate on `damping_5x`.

### PR72-D: Zero-Tuning Single-Pass SimplerEnv WidowX Plug-In (`revival_r72d_simpler_v2.py`)
- **Engineering upgrade over PR70-D:** Eliminates SimplerEnv threshold tuning completely by applying `PR72-A` Grounded-VLM Verifier v2 strictly zero-shot at $\tau=0.50$ (trained solely on 10 disjoint LIBERO-90 rooms), uses single-pass example-free parsing, enforces strict pre-fault actuator clipping on $0.35\times$ and $2.0\times$, and tests two RUA backbones (`Qwen3.5-9B`, `Fast-RUA-9B-SFT`) in Raw 5-view vs. `+ FEC` modes across all 16 distinct absent queries inside the fixed 20-skill menu.
