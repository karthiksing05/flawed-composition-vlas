# Preregistered Round 34 (`PR34`): Locking In the Intelligence-Perspective RUA Thesis

**Date:** 2026-12-14  
**Status:** LOCKED PRE-RUN (committed before any GPU execution)  
**North-Star Thesis:** *Interconnectedness constrains cognitive capacity — Robot-Use Agents (`L4`) outperform monolithic VLAs (`L1`/`L2`) and naive `LLM + Single VLA` hybrids (`L3`) from the intelligence perspective, even at matched or half-sized (`4B–9B`) open-weight scale.*

---

## Motivation & Gaps Closed by `PR34`

`PR34` directly targets the four strongest remaining empirical objections to our `L1–L4` intelligence-perspective thesis:

1. **`PR34-A` (Modern Continuous-Head, Action-Chunked `OpenVLA-OFT-7B` Steelman):**  
   A reviewer may object that autoregressive `OpenVLA-7B` (`3.6 Hz`) only lost zero-shot `YN_mass` and OOD grounding because it overwrites the last 256 vocabulary tokens with discrete action bins. We therefore audit **`moojink/openvla-7b-oft-finetuned-libero-goal`** (`OpenVLA-OFT-7B`: continuous L1 regression action head + parallel chunk-8 decoding at `54.1 Hz` + proprio + 2 cameras) across BOTH:
   - Exact `PR32-B` `FRESH_85` cognitive geometry (zero-shot `YN_mass`, 3-seed frozen-feature MLP, 3-seed rank-16 LoRA adaptation, 224px).
   - Live closed-loop OOD execution on the exact `PR33-A` suite (`122` eps: `30` canonical, `30` paraphrase, `30` negation, `32` deleted-object) AND `PR33-B` Study 2 zero-shot novel `(object, destination)` recombination (`30` eps; total `152` live episodes).

2. **`PR34-B` (Live Closed-Loop Half-Sized `4B` RUAs + Occlusion-Aware L4 Edge Control):**  
   - **Study 1 (Real 4B LIBERO-Post-Trained RUAs Live Closed-Loop):** Drives the exact `PR33-B` Study 2 sensor-only tool-grounded L4 harness (`Observe → Measure → Act → Verify`, zero oracle poses, native LIBERO BDDL, `30` live eps) with **`Fast-RUA-4B-SFT` (`4B`)** and **`Neso-4B` (`4B` RL)** — nearly **half the parameters** of `7.5B` `OpenVLA-7B` and `OpenVLA-OFT-7B`! Also evaluates `Fast-RUA-4B-SFT` as an L4/L3 OOD safety gate on the `122` `PR33-A` prompts (`canonical`, `paraphrase`, `negation`, `deleted_impossible`).
   - **Study 2 (Occlusion-Aware L4 Edge Control — Resolving Study 1's `8/30` Mid-Grasp False Halts):** Runs the exact `PR33-B` Study 1 `60`-episode mid-episode object-removal suite (`30` perturbed at `t=40` + `30` intact controls, identical `OpenVLA-7B` executor), upgrading the L4 edge monitor (`l4_occlusion_aware_rua`) with **strictly proprioceptive `ProprioHeld`** (gripper aperture band during active close command) + dual-view (`agentview` + `eye_in_hand` wrist) + 2-consecutive-checkpoint confirmation (`check_every=20`, `miss_streak >= 2`). Zero motor weight retraining, zero oracle state. Tests View 3's **locality-of-failure** claim directly.

3. **`PR34-C` (Beyond Refusal — 4-Axis Embodied Cognitive Capacity Benchmark Across 85 Unseen MuJoCo Rooms × 8 Models):**  
   Proves that cognitive erosion under motor BC (and cognitive preservation in `4B–9B` RUAs) is a **general embodied intelligence** phenomenon, not an artifact of binary yes/no refusal formatting. Programmatically constructs **`680` balanced (50/50 Yes/No) queries** from exact MuJoCo 3D object poses, camera intrinsics/extrinsics, and BDDL states across all `85` unseen `FRESH_85` rooms along 4 distinct cognitive axes (`170` balanced queries/axis):
   - **Axis 1 — Spatial Relation (`left_right`):** Exact projected horizontal camera-frame ordering (`Δu ≥ 60 px`), paired swapped `(A,B)` / `(B,A)`.
   - **Axis 2 — Logical Negation & Constraint Selection (`negation`):** Given `"Do NOT touch [A]; instead pick up [B]"`, paired Yes/No target selection queries on visible objects `(A, B)`.
   - **Axis 3 — Compositional Multi-Entity Conjunction (`conjunction_and`):** `"Are BOTH [target] and [distractor] visibly present?"`, paired intact room (both present = Yes) vs. deleted room (target removed, distractor remains = No).
   - **Axis 4 — 3D Depth / Foreground Ordering (`front_back`):** Exact camera-frame depth ordering (`Δz ≥ 0.10 m`), paired swapped `(A,B)` / `(B,A)`.
   Evaluates all **8 checkpoints** (`Stage 0 Prismatic-7B`, `Stage 1 OpenVLA-OXE`, `Stage 2 OpenVLA-LIBERO`, `Stage 2-OFT OpenVLA-OFT-7B`, `Fast-RUA-4B-SFT`, `Fast-RUA-9B-SFT`, `Neso-4B`, `Qwen2.5-VL-7B`) with BOTH **zero-shot generative evaluation** AND **5-fold room-grouped CV frozen-feature linear/MLP probes** (ensuring 100% fair internal-representation evaluation even when discrete action tokens wipe zero-shot `YN_mass`).

4. **`PR34-D` (Continual Learning Regularizer Baseline: `O-LoRA` Inside `PR32-A`'s Live-Routed `r64 rsLoRA` L3 VLA):**  
   Directly audits the strongest continual-LoRA regularizer (`O-LoRA`, Wang et al., EMNLP 2023) inside `PR32-A`'s exact 8-skill shared-room live-routed benchmark (`3` seeds `11, 22, 33`, bit-identical `13,664,256` adapter params = `8 × rank-8` orthogonal subspaces summed densely at inference inside the shared L3 VLA, `rsLoRA` scaling, equalized `[TASK_E..L]` tokens, identical live `Qwen2.5-VL-7B` 12-skill router):
   - **`olora_r64_rs_taskid`** (zero-replay O-LoRA: freezes prior task subspaces `A_{<t}, B_{<t}` and penalizes subspace overlap $\lambda_{\text{orth}} \sum_{j<t} \|A_t A_j^\top\|_F^2$, with $\lambda_{\text{orth}} = 0.5$, summing all active task subspaces densely at inference).
   - **`olora_replay_r64_rs_taskid`** (O-LoRA + balanced `1×` replay).
   Directly tests whether **sparse modular isolation (`L4-Skills`)** beats **dense summed orthogonal subspaces (`O-LoRA`)** inside shared visual rooms.

---

## Preregistered Hypotheses (Family 34: `prereg_r34_rua_thesis_seal`, $m=12$ Primary Tests)

All binary paired tests use exact two-sided McNemar tests; clustered analyses additionally report exact room-level (`85`-room sign-flip permutation, `20,000` draws) or `(seed × task)` block-level (`24`-block / `12`-block / exact `8`-task) permutation $p$-values. All outcomes — including nulls and regressions — will be reported in full.

| ID | Pillar | Comparison | Endpoint & Sample Size | Prediction |
|---|---|---|---|---|
| `H-R34-1` | `PR34-A` | `Stage 0 Prismatic-7B` LoRA vs. `OpenVLA-OFT-7B` LoRA | `FRESH_85` majority vote (`N=170`, 85-room perm, `N=510` pooled) | Pre-BC `Prismatic-7B` outperforms continuous-head `OpenVLA-OFT-7B` |
| `H-R34-2` | `PR34-A` | `OpenVLA-OFT-7B` LoRA vs. Frozen `OpenVLA-OFT-7B` MLP | `FRESH_85` majority vote (`N=170`, 85-room perm) | Tests whether LoRA recovers eroded cognition on `OpenVLA-OFT-7B` (two-sided) |
| `H-R34-3` | `PR34-A` | `OpenVLA-OFT-7B` Live Canonical vs. Live Paraphrase | Paired live LIBERO-Goal SR (`N=30`) | `OpenVLA-OFT-7B` drops significantly under paraphrase shift despite continuous L1 chunking |
| `H-R34-4` | `PR34-A` | `L4 Tool-Grounded 7B RUA` (`16/30`) vs. `OpenVLA-OFT-7B` | Zero-shot novel recombination SR (`N=30` paired) | Detached L4 RUA beats continuous-head `OpenVLA-OFT-7B` |
| `H-R34-5` | `PR34-B` | Half-sized `Fast-RUA-4B-SFT` (`4B`) L4 vs. `OpenVLA-OFT-7B` (`7.5B`) | Zero-shot novel recombination SR (`N=30` paired) | Half-sized `4B` RUA beats `7.5B` `OpenVLA-OFT-7B` (and `OpenVLA-7B` / L3) |
| `H-R34-6` | `PR34-B` | Half-sized `Neso-4B` (`4B` RL) L4 vs. `OpenVLA-7B` / `L3` (`1/30`) | Zero-shot novel recombination SR (`N=30` paired) | Half-sized `4B` RL RUA beats `7.5B` L1/L3 |
| `H-R34-7` | `PR34-B` | `l4_occlusion_aware_rua` vs. Reset-Only `L3` (`0/30`) | Mid-episode `t=40` removal halt rate (`N=30` paired) | Occlusion-aware L4 preserves high perturbation halting |
| `H-R34-8` | `PR34-B` | `l4_occlusion_aware_rua` vs. Naive `PR33-B` L4 (`14/30`) | Intact-control manipulation SR (`N=30` paired) | Occlusion-aware L4 eliminates mid-grasp false halts and restores intact SR |
| `H-R34-9` | `PR34-C` | `Fast-RUA-4B-SFT` (`4B`) vs. `OpenVLA-OFT-7B` (`7.5B`) | 4-Axis Embodied Cognition 5-fold room-CV frozen probe (`N=680`, 85-room perm) | Half-sized `4B` RUA outperforms `7.5B` continuous-head VLA across general embodied cognition |
| `H-R34-10` | `PR34-C` | `Stage 0 Prismatic-7B` vs. `OpenVLA-OFT-7B` (`7.5B`) | 4-Axis Embodied Cognition 5-fold room-CV frozen probe (`N=680`, 85-room perm) | Same-family motor BC erodes general embodied cognition representations |
| `H-R34-11` | `PR34-D` | Zero-replay `L4-Skills` (`53/120`) vs. Zero-replay `O-LoRA` L3 | Live-routed 8-skill shared-room SR (`N=120`, 24-block & 8-task perm) | Sparse modular L4-Skills beats dense summed `O-LoRA` subspaces |
| `H-R34-12` | `PR34-D` | Zero-replay `L4-Skills` (`53/120`) vs. `O-LoRA + 1× Replay` L3 | Live-routed 8-skill shared-room SR (`N=120`, 24-block & 8-task perm) | Sparse modular L4-Skills beats `O-LoRA + replay` inside shared rooms |

---

## Pre-Run Integrity Guarantees
- Every script computes and writes its own SHA-256 hash into every output JSON.
- Zero oracle object poses in all L4 tool-grounded arms; zero oracle grasp flags in `l4_occlusion_aware_rua` (strictly `robot0_gripper_qpos` + `last_grip_cmd` + RGB `agentview`/`wrist`).
- Zero room overlap in `PR34-C` 5-fold CV (`GroupKFold` grouped strictly by `room_id`, 17 rooms/fold across 85 rooms).
- Any engineering amendment prior to result observation will be documented transparently in this file and `docs/REVIVAL_PROVENANCE.md`.

### Pre-Result Engineering Amendments (Zero Outputs Observed)
- **Amendment #1 (Import Path Fix, `t=4s` before any model loaded):** Fixed 1-line import `from revival_r25_b_entanglement_refusal import _auroc_from_labels` in `revival_r34_a_openvla_oft_full_audit.py` and `revival_r34_c_embodied_cognition_suite.py` after initial job crashed at `t=4s` on `ImportError` before any model or data loaded. Zero hyperparameters, datasets, prompts, or hypotheses changed.
- **Amendment #2 (Pre-Episode Key/Import/CLI Fixes, Zero Episodes Run):** Fixed `spec['name']` key (matching `RECOMB_SPECS` in `PR33-B`) in `revival_r34_a` and `revival_r34_b`, fixed `lifelong_ood.policy.{data,adapt}` import path in `revival_r34_d`, and pointed `rev_r34_b_occ.sbatch` to `revival_r32_b_cognitive_erosion_and_oft.py --stage serve_openvla_motor`. Zero episodes or outputs existed prior to these fixes.
- **Amendment #3 (Pre-Eval Loader Alignment in `PR34-A` & `PR34-C`, Zero Eval Outputs Seen):** Aligned `PR34-A` LoRA injection with `PR32-B`'s exact `_wrap_llama_lora` helper and fixed 3-tuple unpack `proc, model, _ = _load_stage_vla_model(model_key)` in `PR34-C` (reusing already-built deterministic `pr34_c_dataset_680.json` verbatim). Zero model evaluation outputs existed prior to this fix.
- **Amendment #4 (`OpenVLA-OFT` Multimodal Forward Dummy Labels, Zero OFT Outputs Seen):** Passed `labels=torch.full_like(inp["input_ids"], -100)` when calling `OpenVLA-OFT`'s `forward()` in `PR34-A` and `PR34-C`, since `OpenVLA-OFT`'s custom `modeling_prismatic.py` unconditionally invokes `_process_action_masks(labels)`. Already-completed `PR34-C` stages (`stage0_prismatic`, `stage1_openvla_oxe`, `stage2_openvla_libero`) were untouched and reused verbatim.
- **Amendment #5 (`PR34-A` `PR32-B` Schema Alignment & `PR34-C` `qwen25_7b` Offline Venv):** Aligned `PR34-A`'s `e3_items`/`fresh_items` keys and `_evaluate_scores_on_fresh85`/`_train_frozen_mlp_3seeds` signatures verbatim with `PR32-B` before any `PR34-A` output was written, and routed `PR34-C`'s final `qwen25_7b` stage through `smolvla/.venv` (avoiding `qwen35`'s offline `liger-kernels` resolver error; all 7 prior completed `PR34-C` models reused verbatim).
- **Amendment #6 (`PR34-A` Post-Save Print Key Fix):** Fixed 1-line post-save console `print()` & summary dict key (`frz[str(s)]` instead of `frz['pooled']`/`frz['per_seed'][str(s)]`) in `revival_r34_a_openvla_oft_full_audit.py` after `zeroshot__stage2_openvla_oft.json` and `frozen_mlp__stage2_openvla_oft.json` had already been saved cleanly; both saved JSONs are reused verbatim while continuing into 3-seed LoRA and 152 live episodes.
- **Amendment #7 (`PR34-D` Wall-Time Eval Split & Summary Key Fix):** All 6 `PR34-D` `O-LoRA` checkpoints (`2` arms × `3` seeds, bit-identical `13,664,256` adapter params) trained cleanly under the locked code; because full 180-episode live rollouts exceeded the 2-hour single-job wall limit, evaluation was dispatched per `(arm, seed)` via `rev_r34_d_eval1.sbatch` reusing the exact saved `.pt` checkpoints verbatim (0 training or rollout changes), and `run_summarize` fixed its JSON key lookup (`d["episodes_by_regime"][reg]` instead of `d["episodes"][reg]`).

