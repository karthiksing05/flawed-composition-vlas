# Preregistration — Round 32 (`PR32`): Live-Routed `rsLoRA` Continual Learning (L3 vs. L4-Skills), 3-Stage Causal Cognitive Erosion vs. Matched-Scale RUA Cognitive Preservation, Live Motor Interference, & Descriptive `OpenVLA-OFT` Timing

**Status:** Locked prior to any `PR32` training or evaluation run.
**Code SHA-256 Digests:**
- `experiments/revival_r32_a_routed_scaled_continual.py`: `6bde1c5cafdce18f171ce44e1bc9dbebb6a9711c0eb90fe8b741ba6c6b853622`
- `experiments/revival_r32_b_cognitive_erosion_and_oft.py`: `aae09a6f01957c34a68eb43433daaaa15528c0944adf984d0367454a97718cdc` *(Amendment 1 prior to Stage-0 output: standard `timm.layers.resample_abs_pos_embed` 518→224px DINOv2 `pos_embed` interpolation, SHA `2bc0cb4b...`; Amendment 2 prior to any live motor-drop run: wrap `srv.accept()` in a persistent loop so SLURM 0-byte readiness probes do not exit the TCP server before client connect; original SHA `ca1dcae5...`.)*

---

## 1. Scientific Objectives

`PR32` directly resolves every methodological critique from Round 32 (`A1–A6`) while executing the first two core pillars of the **4-Level Architectural Spine (`L1–L4`)**:

1. **`PR32-A` (L3 `LLM + Single Interconnected System 1 VLA` vs. L4-Skills `LLM + Isolated System 1 Skill Primitives`):**
   - **Zero oracle adapter keys (`A1`):** All four continual-learning arms run behind the **identical live multimodal System 2 router (`Qwen2.5-VL-7B`)** predicting `{A..L, M=HALT}` from raw 512px upright image + prompt on every episode, logging `gate_letter`, `expected_letter`, `routing_correct`, `exec_prompt`, and `adapter_key`.
   - **Proper `rsLoRA` scaling & sanity control (`A2`):** Uses Kalajdzievski (2023) scaling $\alpha / \sqrt{r}$ (`scale = sqrt(8/rank)`: `0.3536` for `rank=64`, `1.0` for `rank=8`), preceded by a **single-task `t55` rank-64 sanity control** comparing unscaled (`1.0`) vs. `rsLoRA` (`0.3536`) on 10 disjoint starts each to verify scaled `r64` is non-degenerate.
   - **Equalized task-ID conditioning & matched current-task effective steps (`A1/A2`):** All shared `r64` arms receive explicit router-emitted task tokens (`[TASK_E]..[TASK_L]`) prepended to canonical prompts during both training and live eval. `replay_tuned_r64_rs_taskid` runs **750 steps/task** under 1:1:1 balanced current/prior/base replay (yielding **250 full current-task-equivalent updates**, matching `detached_iso_r8_routed`!), with bit-identical `13,664,256` trainable parameters across all four arms × 3 seeds (`11, 22, 33`) × 60 disjoint starts (`20` base + `40` same-room-8 = `720` live episodes + `20` sanity episodes).

2. **`PR32-B` (L1 3-Stage Causal Cognitive Erosion vs. Matched/Sub-7B RUA Cognitive Preservation, Live Motor Interference, & Descriptive `OpenVLA-OFT` Timing):**
   - **Exact 3-Stage Same-Family 7.5B VLA Ladder (100% of 982 tensors aligned):**
     - **Stage 0 (Pre-BC Parent VLM):** `Prismatic-7B` (`prism-dinosiglip-224px+7b`, 343 frozen `timm` DINOv2 + 342 frozen `timm` SigLIP + 6 Prismatic projector + 291 Prismatic Llama-2-7B LM tensors swapped cleanly into `OpenVLAForActionPrediction`).
     - **Stage 1 (Generalist Robot-BC VLA):** `OpenVLA-7B` (`openvla/openvla-7b`, 970k OXE robot BC).
     - **Stage 2 (Suite-BC VLA):** `OpenVLA-7B-LIBERO-Goal` (`openvla/openvla-7b-finetuned-libero-goal`).
   - **Three Progressive Cognitive Probes on `FRESH_85` (calibrated on unseen `K1–K5`):**
     - **Probe A (Zero-Shot Native VLM Cognitive Capacity):** Native Yes/No next-token log-odds, `P(Yes)+P(No)` probability mass collapse, and greedy 10-token sample generations (0 fine-tuning).
     - **Probe B (Frozen-Backbone Pooled-MLP Readout, 0.0% Action Drift):** Identical `LayerNorm(2h)->256->GELU->Dropout(0.1)->1` head across 3 seeds (`7, 17, 27`) on cached frozen features across Stages 0 $\to$ 1 $\to$ 2.
     - **Probe C (Adapted LoRA Refusal + Live LIBERO-Goal Motor Drop):** Rank-16 `float32` LoRA refusal on Stage 0 `Prismatic-7B` (3 seeds) vs. locked `PR31-B` Stage 2 `OpenVLA-7B-LIBERO-Goal`, PLUS **live LIBERO-Goal rollouts** (`10` tasks × `3` starts = `30` intact episodes) of `OpenVLA-7B-LIBERO-Goal` **before vs. after** mounting its trained seed-7 refusal LoRA.
   - **Matched/Sub-7B Post-Trained RUA Cognitive Preservation Counterpart:** Evaluates open-weight LIBERO-post-trained RUAs **`Fast-RUA-4B-SFT`** (`4B`), **`Fast-RUA-9B-SFT`** (`9B`), and **`Neso-4B`** (`4B`), plus untouched **`Qwen2.5-VL-7B-Instruct`** (`7.6B`), on the **exact same Probe A (zero-shot) + Probe B (frozen-feature 3-seed MLP, 0% drift)** audit.
   - **Descriptive `OpenVLA-OFT` (`chunk=8`) Timing (`A4`):** Synchronized A40 CUDA per-call & per-step timing of `OpenVLA-OFT` (`2` cameras + proprio + L1 action head, `n=50` after 5 warmup), reported **descriptively only** (pseudo-replicated `H-R31-7` is removed from the inferential Holm family).

---

## 2. Preregistered Hypotheses (`Family 32`: `H-R32-1` .. `H-R32-10`)

All paired live continual-learning hypotheses (`H-R32-1`–`H-R32-5`) report **all three inference levels** transparently: episode-level exact paired McNemar, 24-block `(seed × task)` paired sign-flip permutation, exact 8-task permutation (`2^8 = 256`, minimum two-sided $p = 1/128 = 0.0078125$), and global Holm-adjusted $p_{\mathrm{all}}$. All `FRESH_85` contrasts (`H-R32-6`–`H-R32-9`) report 170-item majority-vote McNemar, 85-room sign-flip permutation, and 510-decision pooled McNemar.

| ID | Contrast | Primary Test & Direction | Registered Status Policy |
|---|---|---|---|
| `H-R32-1` | `PR32-A` live-routed `detached_iso_r8_routed` vs. `mono_r64_rs_taskid` (same-room-8, $N=120$) | Two-sided paired McNemar + 24-block & 8-task perm | `independent_supportive` if `detached > mono` and $p_{\mathrm{all}} < .05$ |
| `H-R32-2` | `PR32-A` live-routed `detached_iso_r8_routed` vs. `replay_r64_rs_taskid` (same-room-8, $N=120$) | Two-sided paired McNemar + 24-block & 8-task perm | `independent_supportive` if `detached > replay` and $p_{\mathrm{all}} < .05$ |
| `H-R32-3` | `PR32-A` live-routed `detached_iso_r8_routed` vs. `replay_tuned_r64_rs_taskid` (750-step matched effective steps, same-room-8, $N=120$) | Two-sided paired McNemar + 24-block & 8-task perm | `independent_supportive` if `detached > replay_tuned` and $p_{\mathrm{all}} < .05$ |
| `H-R32-4` | `PR32-A` live-routed base-suite retention (`detached_iso_r8_routed` vs. `mono_r64_rs_taskid`, $N=60$) | Two-sided paired McNemar | `registered_two_sided_architectural` |
| `H-R32-5` | `PR32-A` live-routed base-suite retention (`detached_iso_r8_routed` vs. `replay_tuned_r64_rs_taskid`, $N=60$) | Two-sided paired McNemar | `registered_two_sided_architectural` |
| `H-R32-6` | `PR32-B` adapted LoRA refusal: Stage 0 Pre-BC `Prismatic-7B` vs. Stage 2 Post-BC `OpenVLA-7B-LIBERO` (`FRESH_85` maj $N=170$ / 85-room perm) | Two-sided (causal Pre-BC vs. Post-BC test) | `registered_two_sided_architectural` |
| `H-R32-7` | `PR32-B` `0.0%`-drift Frozen `OpenVLA-7B` MLP vs. LoRA `OpenVLA-7B` (`FRESH_85` maj $N=170$ / 85-room perm) | Two-sided (zero-drift readout vs. coupled LoRA) | `registered_two_sided_architectural` |
| `H-R32-8` | `PR32-B` zero-shot native VLM cognitive capacity: Stage 0 Pre-BC `Prismatic-7B` vs. Stage 2 Post-BC `OpenVLA-7B-LIBERO` (`FRESH_85` $N=170$ / 85-room perm) | Two-sided | `registered_two_sided_architectural` |
| `H-R32-9` | `PR32-B` frozen-feature readout (`0.0%` drift): Stage 0 Pre-BC `Prismatic-7B` vs. Stage 2 Post-BC `OpenVLA-7B-LIBERO` (`FRESH_85` maj $N=170$ / 85-room perm) | Two-sided | `registered_two_sided_architectural` |
| `H-R32-10` | `PR32-B` live LIBERO-Goal motor-drop check: base `OpenVLA-7B-LIBERO-Goal` vs. refusal-LoRA `OpenVLA-7B-LIBERO-Goal` (10 tasks × 3 starts = 30 intact eps) | Two-sided paired McNemar | `registered_two_sided_architectural` |

**Holm-Family Housekeeping Commitments (`A4/A6`):**
- Remove pseudo-replicated `H-R31-7` (50 repeated single-GPU latency samples) from the inferential Holm family; report all latency measurements (including `OpenVLA-OFT`) descriptively.
- Re-flag `H-R31-3` (`0/120` unscaled `r64` collapse) as `registered_collapsed_policy` (not `independent_supportive`), and `H-R31-6` (two-sided in `PR31` prereg) as `registered_two_sided_architectural`.
- Post-trained RUA cognitive preservation comparisons (`Fast-RUA-4B-SFT`, `Fast-RUA-9B-SFT`, `Neso-4B` vs. `OpenVLA-7B-LIBERO` on `FRESH_85` zero-shot & frozen-MLP) are reported alongside the primary 3-stage ladder with full paired McNemar and 85-room permutation $p$-values.
