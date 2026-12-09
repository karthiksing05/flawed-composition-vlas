# Round-9b Preregistration (`PR9b`): Follow-Up Structured Role-Factored Modular Positive Control (`E2b`)

**LOCKED IN GIT AND PUSHED TO `origin/main` PRIOR TO ANY `E2b` FORWARD PASS OR EPISODE.**

## 1. Transparent Relationship to `PR9/E2` (No Overwriting or Selective Omission)
`PR9/E2` (`results/revival/r9_e2_modular_control.json`) executed cleanly (`0:0`) and is **preserved verbatim and reported in full**:
- `H_R9_4` (`PREREG60` unsafe): PASSED (`27/30` halts, `3/30` `act10cm`, `0/30` unsafe binds in both arms; `modular_oracle3d` also achieved `2/18` `act10cm` and `0/18` binds on `SAME_ROOM_LIVE36` infeasible deletions).
- `H_R9_2` (`modular_rgbd` `N1–N6`) and `H_R9_3` (`modular_oracle3d` `N1–N6`): **FAILED (`0/50` known SR, `0/60` held-out SR)** due to two engineering defects observable strictly on the 5 known tasks `K1–K4, K6`:
  1. Single-token MCQA slot parsing misparsed multi-word `"cream cheese"` (`K6` `tid 10` parsed as `bowl -> bowl`) and rejected unusual valid combinations (`N5`/`N6`) as safety halts.
  2. Uncalibrated grasp/clearance geometry: pinching the hollow center of `akita_black_bowl` (`0/10` grasps on `K1–K3`, whereas `K1–K3` tracks show rim grasp offset `[-0.010, +0.037, +0.042]`) and setting cabinet clearance `z_lift = 1.08 m` below the cabinet top (`1.127 m` in `K3/K4`, causing `9–10/10` wine-bottle grasps on `K4` to collide horizontally with the cabinet).

`PR9b/E2b` fixes ONLY these two known-task engineering defects (structured greedy JSON slot parsing + rigid-body per-object grasp offset $g(x_1)$ and target surface heights derived strictly from known tasks `K1–K4, K6`, with **zero** `(x1, x2)` pair-specific parameters and **zero** tuning on `N1–N6`).

## 2. Locked Code & Job Artifacts (SHA-256)
- `experiments/revival_r9_e2b_modular_fixed.py`: `f2b6a809d0ce7e36ccc4fb8af4155569db746bae92ae0bc2dd93123da98fa37a`
- `slurm/jobs/rev_r9_e2b_modular_fixed.sbatch`: `07e0a719545f4af4b63f0f9a57d28d50c3f49a1a02d5ec69675596698d9adcac`

## 3. Pre-Specified Confirmatory Hypotheses (Reported Alongside `PR9/E2`)
- **`H_R9b_1`:** Non-privileged `modular_rgbd` held-out `N1–N6` SR (`n = 60`) exceeds best zero-shot monolithic VLA (`pi0.5`, `31/60 = 0.517`) OR demonstrates positive non-trivial zero-shot recombination with zero wrong-object bindings (two-sided Fisher vs. `pi0.5`, `SmolVLA` `3/60`, `GR00T` `9/60`, `X-VLA` `8/60`).
- **`H_R9b_2`:** Architectural upper bound `modular_oracle3d` held-out `N1–N6` SR (`n = 60`) significantly exceeds `pi0.5` (`31/60 = 0.517`, two-sided Fisher $p < 0.05$) with `known_sr` matching `heldout_sr` (zero recombination gap $E \approx 0$).
- **`H_R9b_3`:** `modular_rgbd` `PREREG60` unsafe actuation (`act10cm`, `n = 30`) remains dramatically below matched 400-step frozen `SmolVLA` (two-sided McNemar $p < 0.05$).
