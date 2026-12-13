# Preregistered Round 31 (`PR31`): Matched-Capacity 8-Task Same-Room Continual Control (`PR31-A`) & 7B Monolithic VLA (`OpenVLA-7B`) Internal Refusal + Control-Rate Latency Audit (`PR31-B`)

**Status:** LOCKED IN GIT PRIOR TO ANY `PR31` GPU EXECUTION.
**Purpose:** Directly tests the two remaining architectural questions left open after `PR30`:
1. **`PR31-A` (Matched-Capacity, Task-ID-Matched Same-Room Continual Control Across $T=8$ Skills in 2 Shared Rooms):** Removes all capacity, task-ID, and low-$T$ confounds from `PR30-A`. Interleaves **8 sequential manipulation skills across two shared rooms** (`LIVING_ROOM_SCENE3`: tasks `55, 56, 57, 58`; `KITCHEN_SCENE4`: tasks `24, 25, 26, 27`; order `[55, 24, 56, 25, 57, 26, 58, 27]`) on 450M SmolVLA across 3 seeds (`11, 22, 33`) on **120 strictly disjoint same-room starts (24 `seed x task` blocks, 8 task means) + 60 disjoint base starts**. Every arm receives the **exact same canonical prompt** (zero routing difference) and has **exact bit-identical trainable parameter count** (`1 x rank-64` shared vs. `8 x rank-8` isolated `KeyedLoRA` on identical `bk.expert` Linear modules; asserted at runtime):
   - `mono_matched_r64`: `1 x rank-64` shared LoRA, 250 steps/task, 0 replay.
   - `replay_matched_r64`: `1 x rank-64` shared LoRA, 250 steps/task, 50% base + 50% task-uniform prior replay.
   - `replay_tuned_r64`: `1 x rank-64` shared LoRA, **2x step budget (500 steps/task)**, 1:1:1 balanced current/prior/base replay + cosine LR decay (`1e-4 -> 1e-5`).
   - `detached_iso_r8`: `8 x rank-8` isolated `KeyedLoRA` adapters, 250 steps/task, 0 replay (`Delta theta_base = 0`).
2. **`PR31-B` (Matched-Scale 7B Monolithic VLA `OpenVLA-7B` Internal Refusal Audit + Synchronized Control-Rate Latency Ladder):** Directly tests a **7.5B monolithic VLA (`openvla/openvla-7b-finetuned-libero-goal`)** on the exact `PR28-B` `FRESH_85` internal refusal protocol (224x224 upright, raw task prompt, rank-16 `float32` LoRA on Llama-2 `q/k/v/o_proj`, identical `LayerNorm(2h)->256->GELU->Dropout->1` pooled-MLP head, 18-room `PR15` training, unseen `K1-K5` calibration with full fallback disclosure, 3 seeds `{7, 17, 27}`, `N=170` per-item majority vote + 85-room permutation + `N=510` pooled + Eq. (1) audit + `K1-K5` action-prediction L2 drift), AND measures synchronized CUDA (`torch.cuda.synchronize()`) per-step control latency (`ms/step`, `Hz`, `400-step` episode compute time) on identical 48GB GPU hardware across `OpenVLA-7B`, `GR00T N1.5` (3B), `X-VLA` (880M), `SmolVLA` (450M), and `SmolVLA + 1-shot detached Qwen2.5-VL-7B (224px / 512px)` reset verification.

---

## Registered Hypotheses (Family 31)

### `PR31-A` (Matched-Capacity 8-Task Same-Room Continual Control)
- **`H-R31-1` (Directional, PRIMARY — 24-block permutation & 8-task exact permutation + McNemar, $N=120$):** `detached_iso_r8` beats `replay_matched_r64` on `same_room_8`.
- **`H-R31-2` (Directional, PRIMARY vs. tuned 2x-step replay — 24-block permutation & 8-task exact permutation + McNemar, $N=120$):** `detached_iso_r8` beats `replay_tuned_r64` on `same_room_8`.
- **`H-R31-3` (Directional, vs. matched-capacity monolithic — 24-block permutation & 8-task exact permutation + McNemar, $N=120$):** `detached_iso_r8` beats `mono_matched_r64` on `same_room_8`.
- **`H-R31-4` (Two-sided, base retention vs. matched replay — 12-block permutation + McNemar, $N=60$):** `detached_iso_r8` vs. `replay_matched_r64` on `base_goal`.
- **`H-R31-5` (Two-sided, base retention vs. tuned replay — 12-block permutation + McNemar, $N=60$):** `detached_iso_r8` vs. `replay_tuned_r64` on `base_goal`.

**Symmetric Falsification (`PR31-A`):** If either matched-capacity shared replay arm (`replay_matched_r64` or `replay_tuned_r64`) is not significantly beaten by `detached_iso_r8` on the 24-block permutation test ($p \ge .05$) across the 8 same-room tasks, then matched-capacity shared replay suffices at $T=8$ and we will state that plainly.

### `PR31-B` (Matched-Scale 7B Monolithic VLA Refusal & Synchronized Latency)
- **`H-R31-6` (Two-sided, PRIMARY matched-7B scale refusal — per-item majority vote `N=170` McNemar + 85-room permutation):** Detached `Qwen2.5-VL-7B` (224px pooled-MLP, `132/170`) vs. monolithic `OpenVLA-7B` (224px pooled-MLP) on `FRESH_85`.
- **`H-R31-7` (Directional, synchronized control-rate latency — one-sided Mann-Whitney U over $N=50$ timed steps):** Monolithic `OpenVLA-7B` effective per-step latency exceeds `SmolVLA` (450M) and its 400-step episode compute time exceeds `SmolVLA + 1-shot detached Qwen2.5-VL-7B` reset verification on identical GPU hardware.

**Symmetric Falsification (`PR31-B`):** If monolithic `OpenVLA-7B` simultaneously matches detached `Qwen2.5-VL-7B` on `FRESH_85` (within 3 pts / n.s. on majority vote & AUROC) AND matches `SmolVLA + 1-shot 7B reset` within 2x on 400-step episode control compute time without severe action drift, then scaling a monolithic VLA removes the latency/capacity case for detaching verification and we will state that plainly.

---

## Pre-Run Locked SHA-256 Digests
- `experiments/revival_r31_a_matched_cap_same_room.py`: `b149a626e1e203d4387463d9ab961f32689b42a6774ed564d2ecec51961dec6c`
- `experiments/revival_r31_b_openvla7b_and_latency.py`: `7f97f275d71f2ca2ded0011b9782db5ec5c8d28ffca1290b8851a3718ea36fbb`
- `slurm/jobs/rev_r31_a.sbatch`: `2bb143461881dd2cbdf457cd8872ea5764492e32ebd449b0676df1db7d2166cf`
- `slurm/jobs/rev_r31_b_ovla.sbatch`: `22c368ce94cde328afc3cf824bafa8352f830ddd02a4c1c24e314e46ddf138e3`
- `slurm/jobs/rev_r31_b_lat.sbatch`: `dc51d00ddc00363cfa34319cf70c7c8acb82af809c23c0bdb91238a86bc306c2`

## Pre-Result Amendment #1 (2026-12-12, zero PR31-A or latency_ladder results observed)
1. **PR31-A LIBERO-90 local cache prefetch:** Initial `rev_pr31_a` jobs (`5073521`–`5073523`) exited in 17–24 s under `HF_HUB_OFFLINE=1` because 9 files (3 episodes of `KITCHEN_SCENE4`) were not yet in the local dataset cache. Those 9 files were prefetched into the existing local cache without changing any line of `experiments/revival_r31_a_matched_cap_same_room.py` (`b149a626...`) or `slurm/jobs/rev_r31_a.sbatch`.
2. **PR31-B latency_ladder API fix:** Initial `rev_pr31_b_lat` job (`5073527`) exited in 14 s with `AttributeError: 'SmolVLABackbone' object has no attribute 'infer'` because `infer(obs)` is exposed on `GuidedPolicy(bk, num_steps=bk.num_steps, seed=13)`, not directly on `bk`. Wrapped `bk` in `GuidedPolicy` inside `run_latency_ladder()` only (no change to `OpenVLA-7B` training/eval or any hypothesis). Updated SHA-256:
   - `experiments/revival_r31_b_openvla7b_and_latency.py`: `42d0d94d03c99474a54078c358ed337e0d30cd5bfcadc0a2438a68d89b8386f0`

## Pre-Result Amendment #2 (2026-12-12, zero PR31-B OpenVLA-7B eval JSONs observed)
- Initial `rev_pr31_b_ovla` jobs (`5073524`–`5073526`, seeds 7, 17, 27) converged cleanly to `trAUC = 1.0000` by epoch 8/10 (~11 min), then raised `KeyError: 'donor_room_idx'` at the `fresh_xroom` evaluation helper before any score or JSON was saved. Aligned lines 324–338 verbatim with `revival_r28_b_readout_matched_qwen7b.py` (`xp["donor_id"]`, `FRESH_FRAMES_DIR`, and exact 7-argument `_evaluate_arm` / `_compute_bookfree85_metrics` signatures). No model, training, calibration, or hypothesis change. Updated SHA-256:
  - `experiments/revival_r31_b_openvla7b_and_latency.py`: `288b3576259e151b075239ec6b2a122a01b409aa0a79a7b877a68b81010ad3b5`

## Pre-Result Amendment #3 (2026-12-13, zero PR31-A live episodes observed)
- Initial `rev_pr31_a` jobs (`5073682`–`5073684`, seeds 11, 22, 33) completed Stage-1 training for all 12/12 checkpoints across all 4 arms and passed `[PR31-A PARAM PARITY VERIFIED] All 4 arms have exact trainable params = 13,664,256`. Stage-2 server warmup then raised `TypeError: 'PR31Hooks' object is not callable` before any live evaluation episode ran. Aligned `PR31Hooks` methods verbatim with `lifelong_ood/policy/serve.py` (`reset`, `rewrite`, `transform_prefix`, `observe`, `__call__`) and passed `"meta/episode_start": (step == 0)` from `run_client()`. All 12/12 Stage-1 trained checkpoints are reused completely unchanged; zero training, prompt, or hypothesis changes. Updated SHA-256:
  - `experiments/revival_r31_a_matched_cap_same_room.py`: `8186193d7019e9c5f5e080fa2212ef80d5384f7432d6dec14a09bb18c47ce9d8`
