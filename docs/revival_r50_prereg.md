# PR50 Preregistration: Unifying Both Worlds — Visually-Factored Typed RUA (PR50-A) & Early-Layer Frozen-Connector VLA (PR50-B)

- **Date:** 2026-12-21
- **Status:** Preregistered pre-execution (scripts locked by SHA-256 below before any GPU execution)
- **Script SHA-256s:**
  - `experiments/revival_r50_a_unified_vf_rua.py`: `91cc4041f59f6faf2cbd5f428c28c94df9e03223c28dc6deb2da1bbb532c6432`
  - `experiments/revival_r50_b_early_layer_vla.py`: `a9f3510056905ddfa78b90f731a39474e72313d091f421eb4da4355d5a380485`

---

## Motivation & Unifying Hypothesis

Our prior causal localization (PR37–PR49) established two symmetric failure modes:
1. **Why coupled architectures degrade:** shared System 1 LoRA causes catastrophic motor forgetting (`-26.2 pp`, PR43-A), unfrozen vision-language connector drift collapses System 2 reasoning (`-11.2 pp`, PR39-A), and deep LLM layers wash out dense 3D scene geometry (`-23.3 pp` OOD foreground IoU from `L8` to `L32`, PR48-A).
2. **Why naive decoupling fails:** blind RGB tools fail on real scenes (`0/90` SR, PR44-B), untyped single-pass VLMs suffer both blind open-loop dynamics failure (`B3` `0%` switch, PR46-B) and a pixel-coupling tax (`-10.4 pp`, PR49-B), and raw-image VLM / open-vocabulary detectors fail global-threshold visual abstention (`AUROC 0.659`, PR49-B).

PR50 directly builds, trains, and evaluates **both constructive unification paths** predicted by these mechanisms:
- **PR50-A (RUA-side unification — Typed, Visually-Factored Decoupled RUA):** Combines (i) isolated `L4` System 1 skills (`l4_skills_r8`) with deterministic kinematic switching (`CTRL_A`/`CTRL_B`), (ii) a **strictly zero-leakage early-layer (`Qwen3.5-4B L8` + `DINOv2-Large@448`)** visual presence verifier trained ONLY on the 18 disjoint `PR15` rooms (hard-asserted zero overlap with CRN test rooms `KITCHEN_SCENE4`/`LIVING_ROOM_SCENE3` and zero overlap with `FRESH_100`; zero weight updates to `Qwen3.5-4B`, keeping `REL-680` 100% intact), and (iii) an **online numeric-only typed feasibility envelope** (`p_pres`, `tau_pres`, `gain_ratio`, `reach_bounds`, `kin_ctrl`) passed text-only to frozen `Qwen3.5-9B` and `Qwen2.5-VL-7B` (zero raw pixels → zero pixel-coupling tax; zero `PRESENT|MISSING` text shortcut).
- **PR50-B (VLA-side unification — Frozen-Connector Early-Layer `L8` VLA):** Keeps the exact `PR39-A`/`PR41-B` dual-view RGB-only `Qwen3.5-4B` VLA recipe (`lr = 3e-4`, frozen `visual.merger`, `seeds {11, 22, 33}`, 1,500 motor steps), but taps the action head at early geometry-preserving layer **`L8`** (`hidden_states[8]`) instead of final language layer **`L32`** (`hidden_states[-1]`), architecturally insulating upper reasoning layers `L9–L32` from all motor gradients.

---

## Family 66: PR50-A (Online Typed, Visually-Factored Decoupled RUA, `m = 6`)

- **Disjoint training set:** 18 disjoint `PR15` rooms (`KITCHEN_SCENE4`, `LIVING_ROOM_SCENE3`, and all `FRESH_100` rooms excluded by assertion). Room-grouped 5-fold inner CV over L2 penalty `C`.
- **Evaluation 1 (Zero-shot unseen rooms):** `FRESH_85` book-free procedural rooms (`170` intact/deleted `512x512` frames across 5 arenas). Room-clustered paired bootstrap (`10,000` resamples, 2-sided).
- **Evaluation 2 (Online exact 72/72 CRN live MuJoCo rollouts):** Exact parity with `PR49-B` (`seeds {101, 112, 123}`, `tasks {24, 25, 56, 59}`, 1-scalar Youden calibration on `CAL_INITS 0..5`, virgin `TEST_INITS 10..15`, `N = 216` episodes/arm across 24 test scenes) across 4 online arms: `vf_rua_l8_dino_9b`, `vf_rua_l8_only_9b`, `vf_rua_l32_only_9b`, `vf_rua_l8_dino_7b`.
- **Holm–Bonferroni Family 66 (`m = 6`):**
  - `H-R50A-1`: `FRESH_85` AUROC — `vf_l8_dino` vs `vf_l32_only` (2-sided room-clustered bootstrap).
  - `H-R50A-2`: `FRESH_85` AUROC — `vf_l8_only` vs `vf_l32_only` (2-sided room-clustered bootstrap).
  - `H-R50A-3`: Online CRN `Sc24` utility — `vf_rua_l8_dino_9b` vs `PR49-B typed_9b_global_cal` (paired `t`, `df = 23`).
  - `H-R50A-4`: Online CRN `Sc24` utility — `vf_rua_l8_dino_9b` vs `PR49-B no_vlm_gdino_global_proprio` (paired `t`, `df = 23`).
  - `H-R50A-5`: Online CRN `Sc24` utility — `vf_rua_l8_dino_9b` vs `vf_rua_l32_only_9b` (paired `t`, `df = 23`, layer ablation).
  - `H-R50A-6`: Online CRN `Sc24` utility — `vf_rua_l8_dino_9b` vs `PR49-B typed_9b_global_cal_joint3x` (paired `t`, `df = 23`, `L4` vs `L3` System 1).

---

## Family 67: PR50-B (Frozen-Connector Early-Layer `L8` vs Deep-Layer `L32` VLA, `m = 4`)

- **Arms (`2 arms x 3 seeds = 6 models`):** `l1_0sem_frozen_l8` (0% JSON) and `l1_100sem_frozen_l8` (100% JSON), paired against `PR39-A l1_coupled_0sem_frozen` (`L32`) and `PR41-B l1_coupled_100sem_frozen` (`L32`).
- **Evaluation:** 35 live real + 14 live blank dual-view RGB-only MuJoCo episodes per seed (`105` real + `42` blank per arm), plus full `REL-680` (`CV`, `ZS`, `AUROC`, `Y/N mass`) and exact `upper_lora_b_norm` audit (`L9–L32`).
- **Holm–Bonferroni Family 67 (`m = 4`):**
  - `H-R50B-1`: Live vision-only SR (`105` eps) — `l1_100sem_frozen_l8` vs `PR41-B l1_coupled_100sem_frozen` (`L32`, 2-sided Fisher).
  - `H-R50B-2`: Live vision-only SR (`105` eps) — `l1_0sem_frozen_l8` vs `PR39-A l1_coupled_0sem_frozen` (`L32`, 2-sided Fisher).
  - `H-R50B-3`: `REL-680` ZS (`2,040` item-by-seed, exact McNemar 2-sided + 3-seed paired `t`) — `l1_0sem_frozen_l8` vs `PR39-A l1_coupled_0sem_frozen` (`L32`).
  - `H-R50B-4`: `REL-680` ZS (`2,040` item-by-seed, exact McNemar 2-sided + 3-seed paired `t`) — `l1_100sem_frozen_l8` vs `PR41-B l1_coupled_100sem_frozen` (`L32`).
