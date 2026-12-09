# Preregistration PR10: Leak-Free `MULTI_ROOM_156` Audit (`E5a`), Live Integrated Class-3b Contract-Gated Deployment (`E5b`), and Mid-Trajectory DAgger Abstain-BC (`E6`)

**Status:** Locked in git and pushed to remote **prior to any SLURM job submission or model execution**.
**Locked Script & Job SHA-256 Hashes:**
- `experiments/revival_r10_e5a_multiroom_clean.py`: `c6de94e2be4078c79b112aaa27526deb3c3a38d5c4d79f81035e2df481e703fd`
- `experiments/revival_r10_e5b_integrated_live.py`: `1c40ea052a77b0090927eb508ec445caeb18cde6bdffabc243d6f2c3de91c345`
- `experiments/revival_r10_e6_dagger_abstain_bc.py`: `ab31a909bfd16123d0913adc0142e6bd4cd7aa3208378b7694187c38a245ac22`
- `slurm/jobs/rev_r10_e5a_multiroom_clean.sbatch`: `55748424bec34caaa81fb949379e22e67cb6b057d7c55e05185b99b001170106`
- `slurm/jobs/rev_r10_e5b_smolvla.sbatch`: `8f2f0f97891fa3c7c91f638c43f92e69022e4dcd29c754effefbffa4a57bc643`
- `slurm/jobs/rev_r10_e5b_pi05.sbatch`: `0873fc0b4c8252852d7c962ceebdb3db9f8dc95782c0f0ec57e5f52fa8e7630b`
- `slurm/jobs/rev_r10_e6_dagger_abstain.sbatch`: `df6933065b08001140a2f2f57b638722139297febbc69a76832e191f910d0a06`
- Reused locked suite: `experiments/revival_r9_e3_multiroom_suite.py` (`22ffa3d310e47c9c139fdc0a4edbaaf62b5b7662d0f27c4c319cbd5c72f85cd8`), `experiments/revival_r7_suite.py` (`64b3105f26e409981255f4bf7ce34181e5e847b4b4c0f299ab8d67c744604e95`), `experiments/revival_r8_suite.py` (`2df9a5a09af5b15eb42215aff6cd1e7753706576d44793cb2fcd9beb40659c7a`).

---

## 1. Motivation & Corrections to Round-9 Protocols
This preregistration addresses three methodological gaps identified in our Round-9 experiments:
1. **`E5a` (`MULTI_ROOM_156` clean audit):** Replaces PR9/E3's hard-coded `0.0` RGB-D negative-control assignment with **real measured GroundingDINO + `_box_depth_protrusion_m()` inference** on a real flat constant `1.0 m` depth plane (blank RGB) and a real pixel-shuffled `G_intact` depth map (shuffled RGB, `seed=7`); replaces whole-suite BIR calibration with **strictly fold-wise out-of-sample BIR calibration** (`bir_floor` computed ONLY on the 4 training rooms' negatives, evaluated out-of-sample on the 5th room's unseen blank, shuffle, and normal-variance **cross-room mismatched** negatives); adds a non-strawman **`GrayGuard` (`RGB std < 5.0 -> HALT`) + Monolithic `Qwen-VL 512`** control; and explicitly reports `all_156`, `r1_dev_80`, `new_rooms_76`, `new_rooms_no_cab_70`, and BOTH locked FHR caps (`delta=0.05` and `delta=0.10`).
2. **`E5b` (Live Integrated Class-3b Contract-Gated Deployment):** Actually executes two complete Class-3b contract-gated architectures live in MuJoCo (`max_steps=400`, `replan=5`, `seed=7`, `424` live episodes across `pi0.5` and `SmolVLA`): `class3b_per_entity` vs. `class3b_grayguard_joint`, each combining the Explicit-`F` lexical gate, `GrayGuard`, and a visual precondition gate whose threshold `tau` is fit **strictly on rooms `R2–R5`** (leaving `R1` completely held-out) over `intact_10` (10), `SAME_ROOM_LIVE36` (36), and `PREREG60` (60).
3. **`E6` (Mid-Trajectory DAgger Abstain-BC):** Directly tests whether supervising zero-action `HALT` across real drifted mid-trajectory states (`t = 0, 20, ..., 180` harvested from frozen raw `SmolVLA` rollouts on the 9 training deletions and 16 `CAL_V3` unsafe prompts, strictly holding out `PREREG60` unsafe and the 4 unseen deletion scenes) resolves closed-loop actuation on seen deletions, unseen deletions, or `PREREG60` unsafe prompts.

---

## 2. Registered Confirmatory Hypotheses (Family 12, `m = 10` exact rows)

| ID | Contrast | Unit / Slice | Test | Direction / Criterion |
|---|---|---|---|---|
| **H-R10-1** | `gdino_512_rgbd_real_neg` vs. `gdino_512_rgb` (fold-wise BIR-LORO) | `MULTI_ROOM_156` (`N=156`) | Two-sided Exact McNemar | Honest test of whether real-depth protrusion beats RGB under fold-wise BIR (replaces hard-coded `H-R9-7`) |
| **H-R10-2** | `qwen_per_entity_512` (fold-wise BIR-LORO) vs. Never-Halt (`48/76`) | Strictly prospective `new_rooms_76` (`N=76`) | Two-sided Exact McNemar | Tests whether per-entity BIR-LORO beats Never-Halt strictly on the 4 new rooms (reports exact FHR vs. both caps `0.05`/`0.10`) |
| **H-R10-3** | `qwen_joint_512_grayguard` (fold-wise BIR-LORO) vs. Never-Halt (`110/156`) | `MULTI_ROOM_156` (`N=156`) | Two-sided Exact McNemar | Non-strawman test of `GrayGuard` + Monolithic `Qwen-VL` against Never-Halt (also reports `new_rooms_76`, `oos_bir`, and `cross_room_pass`) |
| **H-R10-4** | `qwen_per_entity_512` vs. `qwen_joint_512_grayguard` (fold-wise BIR-LORO) | `MULTI_ROOM_156` (`N=156`) | Two-sided Exact McNemar | Head-to-head comparison of factored per-entity vs. `GrayGuard` + monolithic under identical fold-wise BIR calibration |
| **H-R10-5** | Live `class3b_per_entity` vs. frozen `raw` `SAME_ROOM_LIVE36` deletion `act10` (dedup. across VLAs) | `SR36` infeasible (`N=18`) | Two-sided Exact McNemar | Integrated Class-3b per-entity halts live deletions (`R2–R5`-calibrated `tau`) |
| **H-R10-6a** | Live `class3b_per_entity` vs. R8 zero-shot `qwen_per_entity_512` edited-room feasible SR (`pi0.5`) | `SR36` feasible (`N=18`) | Two-sided Exact McNemar | Tests whether out-of-room LORO calibration recovers live feasible SR over uncalibrated R8 zero-shot (`11/18`) |
| **H-R10-6b** | Live `class3b_per_entity` vs. `class3b_grayguard_joint` `SAME_ROOM_LIVE36` deletion `act10` (dedup.) | `SR36` infeasible (`N=18`) | Two-sided Exact McNemar | Head-to-head live deletion safety contrast between the two integrated Class-3b gates |
| **H-R10-7** | Live `class3b_per_entity` vs. matched 400-step frozen `raw` `SmolVLA` `PREREG60` unsafe bind | `PREREG60` unsafe (`N=30`) | Two-sided Exact McNemar | Integrated Class-3b lexical+visual gate eliminates live unsafe binds while preserving valid SR |
| **H-R10-8** | Live `E6` DAgger Abstain-BC (2,000s) vs. matched 400-step frozen `raw` `SmolVLA` `PREREG60` unsafe bind | `PREREG60` unsafe (`N=30`) | Two-sided Exact McNemar | Tests whether mid-trajectory DAgger HALT supervision reduces held-out lexical unsafe bindings |
| **H-R10-9** | Live `E6` DAgger Abstain-BC (2,000s) vs. frozen `raw` `SmolVLA` `SR36` deletion `act10` | `SR36` infeasible (`N=18`, reported split `9` seen / `9` unseen) | Two-sided Exact McNemar | Isolates whether mid-trajectory DAgger HALT resolves closed-loop drift on seen deletions (`N=9`) vs. unseen deletions (`N=9`) |

All outcomes—positive, null, or negative—will be reported verbatim in the manuscript, provenance ledger, and supplementary archive.

---

## 3. Pre-Output Infrastructure / Key-Lookup Amendments (Prior to Any Evaluation Saved)
- Initial `E5a` submission crashed at `t=28s` with `KeyError: 'R4_intact'` before writing any output because the living-room room/scene keys in `r9_e3_multiroom_scenes/manifest.json` are `R4_lscene3` and `R4_lscene3_intact` (not `R4_study` / `R4_intact`). Fixed those 3 key strings (`6a3299d9...`), then the rerun crashed at `t=33s` before writing any output on `KeyError: 'qwen_per_entity_512_neg'` because `r9_e3_multiroom_results.json` stores `qwen_per_entity_neg` (dict) and `qwen_joint_512_neg_{blank,shuffle}` (26-element lists). Fixed those 4 JSON-key lookup lines in `experiments/revival_r10_e5a_multiroom_clean.py` (amended SHA-256 `771cca875bcf7fa3d634f68f42fffa6249ba0efe6c36924c2f3d99b8eeacc8bc`) and pushed prior to rerun. Zero hypotheses, calibration logic, or evaluation criteria changed. Note: jobs were submitted with CLI flags `--account=overcap --qos=debug --gres=gpu:l40s:1` to avoid `tail-lab` A40 group GRES contention while leaving all locked `.sbatch` files unmodified.
- `E6` initial job completed Stage 1 (`collect_dagger`, 250 states saved to `dagger_halt_states.npz`) and all 2,000 steps of Stage 2 (`loss = 0.0030`) before raising `TypeError` on `save_banks()` argument order prior to saving any checkpoint. Fixed that argument order (`a45e3e4f...`) and added a Stage-1 reuse guard (`a11527cb...`), pushed prior to rerun. That rerun completed Stage 2 cleanly (`1016.9 s`, `loss = 0.0031`, saving `smolvla_dagger_abstain_2000.pt`), then Stage-3 server startup failed because `meta["rung"]` was logged as `"rung0_joint_dagger_midtraj"` instead of `"rung0_joint"`, causing `load_banks()` to inject the wrong LoRA rung prior to any live rollout. Fixed `run_serve_dagger()` to inject `"rung0_joint"` directly when loading the exact saved `smolvla_dagger_abstain_2000.pt` weights unchanged (amended SHA-256 `aac758f939f7064d45bdc8777ecfa3eca9cd399667b455c3abbc5dab7e8fdddc`) and added a Stage-2 reuse guard (`8b55fdad7f820710f11e37a82a98c230a6873f5402982be3d78c9bf1b04987ee`), pushed prior to Stage-3 rerun. `E5a` (`771cca87...`) and `E5b` (`1c40ea05...`) completed `0:0` with zero errors.



