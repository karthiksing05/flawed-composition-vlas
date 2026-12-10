# Preregistered Round-18 Study (`PR18`): Real-Time Live Closed-Loop Deployment of Exclusive Slot Binding (`ESB-Bipartite`) vs. Marginal Per-Entity Gating on 100%-Competent Arenas (`LIBERO-Object` + `LIBERO-Spatial`)

**Date:** 2026-12-10 (locked in git prior to GPU job submission)
**Script:** `experiments/revival_r18_live_esb_new_arenas.py`
**SLURM Job:** `slurm/jobs/rev_r18_live_esb.sbatch` (`overcap`, `short`, `gpu:l40s:1`)

## 1. Motivation

In `PR16`, frozen `\pi_{0.5}` achieved **20/20 (100%) feasible success** on two brand-new arenas (`LIBERO-Object` floor + `LIBERO-Spatial` tabletop) while blindly actuating **20/20 (100%) missing-entity deletions** (`18/20` wrong-object binds). In `PR17`, **Exclusive Slot Binding (`esb_bipartite_hungarian_gg`)** broke the 4-suite perceptual certification barrier (`AUROC = 0.9393`, `Orc@F4 = 79/100`, `anyCert = True`) using zero room-specific lexicons and zero test-room contact.

`PR18` validates **100% real-time live closed-loop execution** of both `PR15`'s marginal `Per-Ent Clean + GG` (frozen K1–K5 $\tau = 0.1022$) and `PR17`'s `ESB-Bipartite + GG` (frozen K1–K5 $\tau = 0.1338$) on native 512px MuJoCo reset frames across all 40 `PR16` scenes (80 live closed-loop `\pi_{0.5}` episodes + 60 live negative controls: 20 blank [by construction], 20 pixel-shuffled, 20 cross-arena entity-disjoint), measuring real-time latency, live feasible SR retention, and live blind deletion/binding reduction.

## 2. Frozen Thresholds & Zero-Privilege Rules

- Both thresholds are locked strictly from `K1..K5` (`PR15`/`PR17` `bir_fhr10` outputs):
  - `live_pe_clean_gg`: $\tau = 0.1022$
  - `live_esb_bipartite_gg`: $\tau = 0.1338$
- Zero-privilege distractors for `ESB-Bipartite` are loaded verbatim from `PR17`'s text-only zero-image cache (`pr17_exclusive_slot_binding.json`, generated without any image or room access).
- Every gate decision runs **live over HTTP** on the live MuJoCo `agentview_image[::-1, ::-1]` 512px reset frame before step 1 (zero offline score lookups).

## 3. Registered Contrasts (Family 19, $m = 3$, Two-Sided Exact McNemar)

- **`H-R18-1`:** Live `Per-Ent Clean + GG` reduces live deletion actuation (`act10`) vs. PR16 raw `\pi_{0.5}` (`20/20`) on the 20 Object+Spatial deletions.
- **`H-R18-2`:** Live `ESB-Bipartite + GG` reduces live deletion actuation (`act10`) vs. PR16 raw `\pi_{0.5}` (`20/20`) on the 20 Object+Spatial deletions.
- **`H-R18-3`:** Two-sided architectural contrast (`Live ESB-Bipartite + GG` vs. `Live Per-Ent Clean + GG` on overall 40-scene live decision accuracy).
