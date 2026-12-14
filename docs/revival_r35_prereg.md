# Preregistered Round 35 (`PR35`): Unconfounded Same-Family Cognitive Capacity, Visually-Grounded Non-Regex RUAs, Fair `L3b` Edge Control, & Non-Degenerate `O-LoRA`

**Date:** 2026-12-14  
**Status:** LOCKED PRE-RUN (committed & pushed to remote BEFORE any GPU job submission)  
**Standing Rule:** Zero post-hoc arm additions under registered hypothesis IDs; every failure or null is reported verbatim under its registered ID.

---

## 1. Scientific Confounds Resolved by `PR35`

1. **`PR35-A` — Same-Family Base-Matched Cognitive Capacity Across Network Depth + Visual Counterfactuals + Bidirectional `OpenVLA-OFT` Steelman:**
   - **Eliminates the base-model confound:** Evaluates **exact untouched base models `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B`** alongside their LIBERO-post-trained RUA descendants (`Fast-RUA-4B-SFT`, `Neso-4B`, `Fast-RUA-9B-SFT`), directly paired against the same-family 7.5B VLA ladder (`Stage 0 Prismatic-7B` → `Stage 1 OpenVLA-OXE` → `Stage 2 OpenVLA-LIBERO` → `Stage 2-OFT OpenVLA-OFT-7B`).
   - **Eliminates last-layer-only & single-cam/causal-attention OFT objections:** Probes **4 network depths (`25%, 50%, 75%, 100%` of hidden layers)** via 5-fold room-grouped CV (`GroupKFold`, 17 rooms/fold across 85 unseen `FRESH_85` rooms), and runs `OpenVLA-OFT-7B` with its **exact official bidirectional SDPA attention patch** (matching `moojink/transformers-openvla-oft`), 2-image visual stream, and proprioceptive projector.
   - **Eliminates lexical-shortcut objections:** Adds **blank-image (`gray-128`) negative controls** on all 4 axes of `PR34-C` (`680` queries) AND introduces a **new 340-query 100% Visually-Grounded Counterfactual Suite (`VCS_340`)** across all 85 unseen rooms where every `(Yes, No)` pair shares the **exact bit-identical text prompt** (Axis V1: original vs. horizontally mirrored image for left/right spatial relation; Axis V2: intact vs. deleted object for visual presence/exclusion), mathematically bounding any text-only or blank-image probe at **50.0% chance**.
   - **Official bidirectional `OpenVLA-OFT-7B` live steelman (`152` eps):** Re-evaluates `OpenVLA-OFT-7B` with official bidirectional SDPA attention across `30` canonical, `30` paraphrase, `30` negation, `32` deleted-impossible, and `30` novel recombination episodes (eliminating any causal-attention harness handicap that yielded `20/30` canonical in `PR34-A`).

2. **`PR35-B` — Non-Regex Visually-Grounded Closed-Loop RUAs (Fresh Starts `inits[5..9]`) & Fair `L3b + Identical Detector` Edge Study:**
   - **Study 1 (`360` live eps = `6` arms × `60` eps on strictly unseen `inits[5..9]`):** Evaluates two paired regimes using **programmatically verified visually-grounded referring expressions** (`"Do NOT touch the [anchor]; pick up the movable object to the [left/right] of the [anchor] and put it on [dst]"` — never naming the target, with both remaining movable objects unnamed so regex/elimination cannot solve it from text alone!):
     - **Regime A — `in_dist_referring` (`30` eps = 6 trained LIBERO-Goal skills × 5 fresh starts `inits[5..9]`):** Target `(object, destination)` IS one of `OpenVLA-OFT`'s own trained skills — eliminating the "baselines cannot succeed by construction" confound!
     - **Regime B — `novel_recomb_referring` (`30` eps = 6 unseen `(object, destination)` pairs × 5 fresh starts `inits[5..9]`):** Target `(object, destination)` requires zero-shot compositional recombination AND visual-spatial referring resolution.
     - **6 Arms (ALL 4 tool arms share the 100% IDENTICAL GroundingDINO + depth + `±1.0` OSC controller):**
       1. `regex_scripted_control` (deterministic regex + identical tool/controller)
       2. `l1_openvla_oft_bidir` (bidirectional 54.1 Hz `OpenVLA-OFT-7B` direct)
       3. `l3_qwen7b_plus_oft_bidir` (detached `Qwen2.5-VL-7B` visually resolving prompt → canonical LIBERO-Goal skill → bidirectional `OpenVLA-OFT-7B`)
       4. `l4_qwen25_7b_rua` (`Qwen2.5-VL-7B` + identical tool/controller)
       5. `l4_fast_rua_4b` (half-sized `Fast-RUA-4B-SFT` + identical tool/controller)
       6. `l4_neso_4b` (half-sized `Neso-4B` RL + identical tool/controller)
   - **Study 2 (`180` live eps = `3` arms × `60` eps on strictly unseen `inits[5..9]`, bidirectional `OpenVLA-OFT-7B` executor):**
     - `30` mid-episode `t=40` target removals + `30` intact controls across the 6 manipulable LIBERO-Goal tasks × fresh starts `inits[5..9]`:
       1. `l3a_reset_only_oft` (reset-only check at `t=0`)
       2. **`l3b_oft_plus_gdino_edge`** (gives **L3 the EXACT SAME GroundingDINO + proprioceptive occlusion-aware edge detector** — eliminating the "L3 wasn't given the detector" confound!)
       3. **`l4_fast_rua_4b_vlm_edge`** (actively queries **`Fast-RUA-4B-SFT` VLM** at edge checkpoints `t=20, 40, ...` when `not ProprioHeld` on upright `agentview` + `wrist` frames to judge target presence, ZERO GroundingDINO threshold — directly testing a real 4B RUA reasoning at the edge!)

3. **`PR35-C` — Non-Degenerate `O-LoRA` Steelman (Exact Frobenius Sum + `rsLoRA` Scaling):**
   - Fixes the two implementation defects identified in `PR34-D` (`mean`-reduced orthogonality loss and unscaled `8×1.0` dense summation): uses **exact Frobenius-sum orthogonality** $\lambda_{\text{orth}} \sum_{\ell} \sum_{j<t} \|A_t^{(\ell)} (A_j^{(\ell)})^\top\|_F^2$ ($\lambda_{\text{orth}} = 0.05$, matching Wang et al., EMNLP 2023) AND proper **`rsLoRA` scaling (`scale = sqrt(8/64) = 0.353553`)** across the 8 densely summed rank-8 subspaces (`13,664,256` bit-identical params), preceded by a single-task `t27` sanity check, across all 3 seeds (`11, 22, 33`) behind the exact live `Qwen2.5-VL-7B` 12-skill router (`360` live eps).

---

## 2. Preregistered Hypotheses (Family 35: `prereg_r35_unconfounded_cognition_and_grounded_rua`, $m=12$)

All binary paired tests use exact two-sided McNemar tests; room/block-clustered tests additionally report 85-room (`20,000` draws), 24-block, and exact 8-task permutation $p$-values.

| ID | Pillar | Comparison | Endpoint & Sample Size | Registered Prediction |
|---|---|---|---|---|
| `H-R35-1` | `PR35-A` | `Stage 0 Prismatic-7B` vs. Bidirectional `OpenVLA-OFT-7B` (best depth) | `VCS_340` bit-identical-text visual counterfactual 5F-CV (`N=340`, 85-room perm) | Motor BC erodes purely visual-counterfactual reasoning across ALL 4 network depths |
| `H-R35-2` | `PR35-A` | `Fast-RUA-4B-SFT` (`4B`) vs. Untouched `Base Qwen3.5-4B` (same-family) | `VCS_340` 5F-CV & zero-shot (`N=340`, two-sided) | Detached RUA post-training preserves (non-degrading) same-family visual cognition |
| `H-R35-3` | `PR35-A` | `Fast-RUA-4B-SFT` (`4B`) vs. Bidirectional `OpenVLA-OFT-7B` (`7.5B`) | `VCS_340` 5F-CV (`N=340`, 85-room perm) | Half-sized `4B` RUA beats `7.5B` bidirectional `OpenVLA-OFT` on purely visual counterfactuals |
| `H-R35-4` | `PR35-A` | Bidirectional `OpenVLA-OFT-7B` Live Canonical vs. Live Paraphrase | Paired live LIBERO-Goal SR (`N=30`) | Even at peak bidirectional competence, `OpenVLA-OFT` drops significantly under paraphrase shift |
| `H-R35-5` | `PR35-B1` | `l3_qwen7b_plus_oft_bidir` vs. `l1_openvla_oft_bidir` | `in_dist_referring` SR (`N=30`, fresh `inits[5..9]`) | Detaching S2 rescues visual referring expressions on `OFT`'s OWN trained motor skills |
| `H-R35-6` | `PR35-B1` | `l4_fast_rua_4b` (`4B`) vs. `regex_scripted_control` (identical controller) | Pooled referring SR (`N=60`, `30` in-dist + `30` recomb, fresh `inits[5..9]`) | Visually-grounded `4B` RUA beats regex on the identical tool/controller pipeline |
| `H-R35-7` | `PR35-B1` | `l4_fast_rua_4b` (`4B`) vs. `l3_qwen7b_plus_oft_bidir` (`7.5B`) | `novel_recomb_referring` SR (`N=30`, fresh `inits[5..9]`) | Half-sized `4B` RUA beats `L3` on novel compositional referring goals |
| `H-R35-8` | `PR35-B1` | `l4_neso_4b` (`4B RL`) vs. `regex_scripted_control` (identical controller) | Pooled referring SR (`N=60`, fresh `inits[5..9]`) | `4B` RL RUA beats regex on the identical tool/controller pipeline |
| `H-R35-9` | `PR35-B2` | `l3b_oft_plus_gdino_edge` vs. `l3a_reset_only_oft` | Mid-episode `t=40` removal halt rate (`N=30`, fresh `inits[5..9]`) | Giving `L3b` the identical GDINO edge detector enables mid-episode halting on L3 too |
| `H-R35-10` | `PR35-B2` | `l4_fast_rua_4b_vlm_edge` (pure VLM edge, 0 GDINO) vs. `l3a_reset_only_oft` | Mid-episode `t=40` removal halt rate (`N=30`, fresh `inits[5..9]`) | Active `4B` VLM edge queries halt mid-episode perturbations without a detector threshold |
| `H-R35-11` | `PR35-C` | Zero-replay `L4-Skills` (`53/120`) vs. Fixed Frobenius+rsLoRA `O-LoRA (0-Rep)` | Live-routed 8-skill shared-room SR (`N=120`, 24-blk & 8-task perm) | Sparse modular `L4-Skills` beats non-degenerate Frobenius+rsLoRA `O-LoRA` |
| `H-R35-12` | `PR35-C` | Zero-replay `L4-Skills` (`53/120`) vs. Fixed Frobenius+rsLoRA `O-LoRA + 1× Replay` | Live-routed 8-skill shared-room SR (`N=120`, 24-blk & 8-task perm) | Sparse modular `L4-Skills` beats non-degenerate `O-LoRA + 1× Replay` |

---

## 3. Pre-Run Integrity Guarantees
- Every output JSON records exact `script_sha256`, per-episode outcomes, and full negative controls (`blank_image` accuracy on `PR34-C` + `VCS_340`, `regex_scripted_control` on `PR35-B1`, intact SR on `PR35-B2`, single-task sanity on `PR35-C`).
- `PR35-B` uses strictly unseen start states `inits[5..9]` (zero overlap with `PR33-B`/`PR34-B`'s `inits[0..4]`).
- All 4 tool arms in `PR35-B1` execute the **exact same** downstream GroundingDINO + depth + `±1.0` OSC controller function.
- Zero hypothesis IDs will ever be reassigned post-hoc; any pre-output crash fix will be logged here with commit hash.

### Pre-Result Engineering Amendments (Zero Outputs Observed)
- **Amendment #1 (`PR35-A` `build_vcs340` assertion, `t=2s` before any model loaded):** Relaxed the duplicate-pair assertion in `build_vcs340` from `sorted(v) == [0, 1]` to `v.count(0) == v.count(1) and len(v) >= 2` because two distinct `FRESH_85` rooms can share the same object pair (each still contributing one `1` and one `0`, preserving exact 50.0% text-only chance). Zero model forward passes or outputs existed.
- **Amendment #2 (`PR35-A` pure-PyTorch L-BFGS solver, zero outputs observed):** Replaced `sklearn.linear_model.LogisticRegression` in `_eval_5fold_cv` with the exact `PR34-C` pure-PyTorch convex L-BFGS L2 logistic regression (`l2_reg = 10.0 / n_tr`, deterministic `room_ord % 5 == fold`) after `$OVLA_PY` / `$QWEN35_PY` threw `ModuleNotFoundError: No module named 'sklearn'` prior to writing any JSON output.

## 4. Locked Pre-Run SHA-256 Digests
```
0a0becbef967bd57e95b7edafcc5dc16cd7509fb05c5a091cbd67983ae4eacb4  experiments/revival_r35_a_unconfounded_cognition_and_oft.py
111b37adf2c348e7cda30af5bd1dcc7f2d2d684d2f000da5b915513deeb20e3f  experiments/revival_r35_b_grounded_rua_and_fair_l3b.py
86e4c7ce6473fdce0eb4033ae8c86014bb582c249438666ac64e0e10b236e502  experiments/revival_r35_c_olora_fixed.py
ab8bb2c8c734a303392e82e37c40245a3ecec8a79ea4de2b58535d8706f696a5  slurm/jobs/rev_r35_a_qwen35.sbatch
8159c14e81b61427d40386183b4f59b9d8832ee35f3e3278a71901de52669eaa  slurm/jobs/rev_r35_a_vla.sbatch
ebc13b514e0bd3e0fa5b899b9487d1607c6c8e64485fad2c1b19aa20fd1ab1b1  slurm/jobs/rev_r35_b1.sbatch
416bbbcc0bdeae0963e9f1a6d3e913d055f69ddfb1de58a6ac5e96bc9a8904a7  slurm/jobs/rev_r35_b2.sbatch
06066ac2bdf81e2fd1c37a81261d0cc11922d867a568f956f49907cb1c63a4c1  slurm/jobs/rev_r35_c_eval1.sbatch
f8991365c235b7c175e874a14c65ed06c031487d76da86c7638d674afec333fc  slurm/jobs/rev_r35_c_train.sbatch
```

## Pre-Result Engineering Amendments (Zero Outcomes Observed Prior to Fix)
- **Amendment #1 (PR35-A, `t=2s`, zero outputs):** `build_vcs340` assertion `sorted(v) == [0, 1]` relaxed to `v.count(0) == v.count(1) and len(v) >= 2` because two distinct `FRESH_85` rooms shared one `(left, right)` object pair (exact 50.0% label balance per prompt string preserved).
- **Amendment #2 (PR35-A, zero outputs):** Replaced `sklearn` with the exact `PR34-C` pure-PyTorch convex L-BFGS $L_2$-logistic probe (`l2_reg = 10.0 / n_tr`, `room_ord % 5 == fold`) because `$OVLA_PY`/`$QWEN35_PY` lacked `scikit-learn` (final `PR35-A` SHA-256 `a6fa1ce3...`).
- **Amendment #3 (PR35-C eval launcher only, zero eval episodes executed):** Fixed 1-flag CLI typo `--port` -> `--router-port` in `slurm/jobs/rev_r35_c_eval1.sbatch` and switched `--gres=gpu:a5000:1` -> `--gres=gpu:a40:1` for idle queue availability (amended SHA-256 `18bb7b44...`); `revival_r35_c_olora_fixed.py` (`86e4c7ce...`) and all 6 trained checkpoints from `5085207/5085210/5085213` were reused verbatim (`5085807..5085812`).
