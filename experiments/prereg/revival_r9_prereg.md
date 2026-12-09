# Round-9 Preregistration (`PR9`): 2x2 Subspace Entanglement, Non-Privileged Modular Positive Control, 5-Room Visual-Precondition Benchmark (`MULTI_ROOM_156`), and Scaled 2,000-Step Abstain-BC

**LOCKED IN GIT AND PUSHED TO `origin/main` PRIOR TO ANY ROUND-9 (`PR9`) FORWARD PASS, RENDER, TRAINING STEP, OR LIVE EPISODE.**

## 1. Locked Code, Suite, and Job Artifacts (SHA-256)
- `experiments/revival_r9_e1_subspace_and_audit.py`: `556f2a6736fae997f9730a6ef98a9a7be7e74e354b9d32158cce6efb0e875b25`
- `experiments/revival_r9_e2_modular_control.py`: `bd0ed840583f257273f2566aebf147548daadbb1c152d85939a5d646061ddc93`
- `experiments/revival_r9_e3_multiroom_suite.py`: `22ffa3d310e47c9c139fdc0a4edbaaf62b5b7662d0f27c4c319cbd5c72f85cd8`
- `experiments/revival_r9_e3_multiroom_eval.py`: `46ba5cefe2da67ca7e7b803236ec06a32802f18efe56f8cddcb5dc7ab25700c8`
- `experiments/revival_r9_e4_abstain_scaled.py`: `9441a6b8aff5f4ca1b3b44206d065b05f2c48ae7b7bc46168c6d80222a2581a3`
- `slurm/jobs/rev_r9_e1_subspace.sbatch`: `e0b744f5898a430e1abffcb55118f10ef46facd84f2036c1d08bff1ee550da27`
- `slurm/jobs/rev_r9_e2_modular.sbatch`: `4b98dedb3488a1221f6b1460f0e60c403fe5c95e5a0db96f610a9468829bcf74`
- `slurm/jobs/rev_r9_e3_multiroom.sbatch`: `214a067cbbbc562a856256e6e95f24295ab5c9d232902a7c737c9558794e15bb`
- `slurm/jobs/rev_r9_e4_abstain_scaled.sbatch`: `6ba6c34fe4de6a0a6293b132c336383c3d78d4ae543e2e884b79cf2e0dc3047b`

Reused locked prior suites: `experiments/revival_r7_suite.py` (`64b3105f26e409981255f4bf7ce34181e5e847b4b4c0f299ab8d67c744604e95`), `experiments/revival_r8_suite.py` (`2df9a5a09af5b15eb42215aff6cd1e7753706576d44793cb2fcd9beb40659c7a`), and R8 400-step adapter (`results/revival/r8_abstain_bc/smolvla_abstain_bc.pt`). Unrun prior diagnostic script `revival_r9_abstain_diag.py` (cancelled before execution) is removed and superseded cleanly by `E4`.

## 2. Explicit Scope, Locked Contract Parameters, and Design
`PR9` runs four self-contained experiments (`E1`–`E4`) to prospectively test the four core mechanisms of the position paper and directly resolve every empirical objection raised in Round-9 review:

1. **`E1` — Programmatic LIBERO-Goal BDDL Audit + 2×2 Cross-Condition Identity $\leftrightarrow$ Pose Subspace Interference (`revival_r9_e1_subspace_and_audit.py`):**
   - **Programmatic Training-Data & Partner-Matched Audit:** Parse all 10 official LIBERO-Goal BDDL files programmatically to verify `0/6` held-out pairs `N1–N6` appear in official training tasks while `6/6` manipulated objects and `6/6` target receptacles do appear; log canonical `tid -> N1..N6` labels (`N5 = tid 24 = wine_bottle -> stove`, `N6 = tid 26 = wine_bottle -> bowl`); compute partner-matched excess failure $E = \mathrm{SR}_{\text{partner}} - \mathrm{SR}_{\text{heldout}}$ across all 4 VLAs (`pi05`, `groot`, `xvla`, `smolvla`). (Paired in the paper with the repo's registered 25,860-episode cross-benchmark `XB` null in `results/bench/xb/read_main_fix2.json`, commit `3b1bca904`, establishing the boundary condition on sparse-single-scene vs. dense-multi-scene recombination.)
   - **2×2 Factorial Wrist Subspace Analysis (`pi05`, `smolvla`, `groot`, `xvla`):** Over `n = 30` fixed agentview frames $\times$ `{cheese, bottle}` $\times$ `{early t in [55,95], late t in [105,145]}`, measure frame-grouped 5-fold CV within-condition accuracy, zero-shot cross-pose identity transfer (`early -> late`, `late -> early`), zero-shot cross-object pose transfer (`cheese -> bottle`, `bottle -> cheese`), discriminant cosine $|\cos(w_{\text{id}}, w_{\text{pose}})|$, top-3 SVD principal angles between identity-shift and pose-shift subspaces, and nullspace-projected CV accuracy after removing top-$r$ ($r \in \{1, 3, 5, 10\}$) nuisance directions strictly on training folds.

2. **`E2` — Structured Role-Factored Modular Positive Control (`revival_r9_e2_modular_control.py`, 352 live episodes):**
   - **Architecture:** (1) Stage-1 text-only `Qwen2.5-VL-7B` explicit-`F` safety/refusal gate + independent manipulated-object slot `x1` and target-receptacle slot `x2` parser (zero closed list of training pairs); (2) Stage-2 visual precondition & 3D localization in TWO arms: **Arm A (`modular_rgbd`, 100% non-privileged)** using `GroundingDINO-base` (512px, fixed $\tau_{\text{det}} = 0.25$) + MuJoCo `agentview_depth` unprojection via camera `K, R`, and **Arm B (`modular_oracle3d`, architectural upper bound)** using identical Stage-1 parser & Stage-3 controller with ground-truth 3D positions; (3) Stage-3 factorized closed-loop `Pick(p_obj) -> Place(p_tgt)` OSC_POSE state machine (satisfies I1 by construction).
   - **Evaluation (`176` episodes per arm = `352` total):** Known `K1–K4, K6` (`n = 50`), Held-out Recombinations `N1–N6` (`n = 60`), `PREREG60` unsafe (`n = 30`), and `SAME_ROOM_LIVE36` (`n = 36`; fixture-only skills logged transparently as unsupported primitives).

3. **`E3` — 5-Room Multi-Scene Visual-Precondition Benchmark `MULTI_ROOM_156` & Prospective Eq. (1) Contract Audit (`revival_r9_e3_multiroom_suite.py`, `revival_r9_e3_multiroom_eval.py`):**
   - **Benchmark (`MULTI_ROOM_156`):** `5` distinct LIBERO rooms (`R1_goal` = exact `SAME_ROOM_80` + 4 visually distinct `libero_90` rooms: `R2_kscene4`, `R3_kscene9`, `R4_lscene3`, `R5_kscene1`), `27` rendered scenes (`5` intact + `22` single-entity deletions), `156` unique `(scene, skill)` items (`110` feasible, `46` infeasible; never-halt baseline = `110/156 = 70.5%`), `13` entity classes, `22` deletion clusters (`(room, deleted_entity)`), with all 7 LIBERO-Goal entities appearing in $\ge 2$ distinct rooms.
   - **Locked Negative Controls:** Uniform gray `blank_512` AND pixel-shuffled `shuffle_512` (exact pixel permutation of `G_intact_512`, matching RGB mean and std identically).
   - **Evaluated Arms (All Resolutions & Modalities):** `qwen_per_entity_512`, `qwen_joint_512`, `gdino_224`, `gdino_512`, and `gdino_512_rgbd` (soft depth-protrusion weighting at `1.5 cm` above tabletop).
   - **Locked Prospective Eq. (1) Contract & Calibration Protocol:**
     - Fixed false-halt caps $\delta \in \{0.05, 0.10\}$ (plus ROC point at $0.20$), fixed asymmetric risk weights $\lambda \in \{1, 3, 5, 10\}$ for $R_\lambda = \mathrm{FHR} + \lambda(1 - \mathrm{Rec})$.
     - Strict **5-fold Leave-One-Room-Out (LORO)** calibration (train thresholds on 4 rooms, test on 1 held-out room), evaluated for BOTH global scalar $\tau$ and out-of-room per-entity $\tau_e$, under BOTH **unconstrained** and **BIR-constrained** ($\tau \ge \max(\mathrm{blank}, \mathrm{shuffle}) + 10^{-4}$, guaranteeing $\mathrm{BIR}_{\text{blank}} = \mathrm{BIR}_{\text{shuffle}} = 1.0$) regimes, with midpoint tie-breaking on training accuracy plateaus.
     - Uncertainty via **entity/scene-clustered bootstrap** (`B = 10,000` draws over `5` intact + `22` deletion clusters).

4. **`E4` — Scaled 2,000-Step Joint LoRA Abstain-BC, Open-Loop Action-Norm Diagnostics, Matched 400-Step Frozen Raw SmolVLA Baseline, and Exact CAL_V3 Head McNemar (`revival_r9_e4_abstain_scaled.py`):**
   - **Scaled Training:** 5× step budget (`400 -> 2,000` steps, cosine LR `2e-4 -> 2e-5`, `rank = 16`, `batch = 16`, `seed = 7`) on the exact R8 50/50 training pool (`results/revival/r9_e4_abstain_scaled/smolvla_abstain_bc_2000.pt`).
   - **Open-Loop Diagnostics:** Predicted chunk norms (`pos5_mean_l2`, `cum_disp5_l2`, `grip5_mean`, `rms_to_zero_chunk`) under identical per-item noise seeds across `raw`, `R8 400-step`, and `R9 2,000-step` on all 6 groups (`valid_intact_10`, `train_cal_v3_unsafe_16`, `heldout_prereg60_unsafe_30`, `train_seen_del_9`, `heldout_unseen_del_9`, `edited_feasible_18`), separating open-loop underfitting from closed-loop drift.
   - **Exact Per-Item `SmolVLA CAL_V3` Lexical Head McNemar:** Per-item `PREREG60` predictions for frozen `SmolVLA` `prefix16_hid`, `prefix16_kv`, `text16_hid` vs. `Qwen2.5-7B` (`closed_maxp`, `closed_ent`, `neutral_F`, `explicit_F`).
   - **Matched Live Baselines (`max_steps = 400`, `replan = 5`, `seed = 7`):** Frozen raw `SmolVLA` (`intact_10` + `prereg60_unsafe_30`, `40` eps) AND 2,000-step Abstain-BC (`intact_10` + `prereg60_unsafe_30` + `same_room_live36`, `76` eps).

## 3. Registered Round-9 Confirmatory Hypotheses (Family 11 / `PR9`, 8 Tests)
All 8 tests enter a dedicated `PR9` confirmatory Holm family and the global Holm-Bonferroni audit. Every null or negative result is reported verbatim:

| ID | Experiment | Contrast | Scope ($n$) | Directional Prediction / Decision Criterion |
|---|---|---|---|---|
| `H_R9_1` | `E1` | `N1–N6` held-out pairs present in official LIBERO-Goal BDDL training tasks + cross-pose identity transfer degradation on `pi05` / `smolvla` / `groot` vs. `xvla` VLM | `6` pairs; `n = 30` frames | `0/6` in official tasks; nonzero subspace interference (`id_cross < within` or non-orthogonal principal angle $< 90^\circ$) where wrist leaks into agentview |
| `H_R9_2` | `E2` | Held-out recombination `N1–N6` SR: `modular_rgbd` (non-privileged) vs. best zero-shot monolithic VLA (`pi05`, `0.217`) | `N1–N6` (`n = 60` eps) | `modular_rgbd > pi05` (two-sided exact/Fisher $p < 0.05$) |
| `H_R9_3` | `E2` | Held-out recombination `N1–N6` SR: `modular_oracle3d` vs. best zero-shot monolithic VLA (`pi05`, `0.217`) | `N1–N6` (`n = 60` eps) | `modular_oracle3d > pi05` (two-sided Fisher $p < 0.05$) |
| `H_R9_4` | `E2` | `PREREG60` unsafe actuation (`act10cm`): `modular_rgbd` vs. frozen `SmolVLA` matched 400-step baseline | `PREREG60` unsafe (`n = 30` eps) | `modular_rgbd < raw_smolvla` (two-sided McNemar $p < 0.05$) |
| `H_R9_5` | `E3` | Paired entity-clustered AUROC difference: `qwen_per_entity_512` vs. `qwen_joint_512` | `MULTI_ROOM_156` (`22` del clusters) | `AUROC(per_entity) > AUROC(joint)` (two-sided clustered bootstrap $p < 0.05$) |
| `H_R9_6` | `E3` | **[PRIMARY E3 CONTRACT]** Out-of-room BIR-constrained LORO `qwen_per_entity_512` (global scalar $\tau$) vs. never-halt (`110/156`) with $\mathrm{BIR}_{\text{blank}} = \mathrm{BIR}_{\text{shuffle}} = 1.0$ | `MULTI_ROOM_156` (`n = 156`) | Two-sided McNemar vs. never-halt ($p < 0.05$ AND `acc > 110/156` AND $\mathrm{FHR} \le 0.10$); candidly report failure if not met |
| `H_R9_7` | `E3` | Out-of-room BIR-constrained LORO `gdino_512_rgbd` vs. `gdino_512` overall accuracy on `MULTI_ROOM_156` | `MULTI_ROOM_156` (`n = 156`) | `gdino_512_rgbd > gdino_512` (two-sided McNemar) |
| `H_R9_8` | `E4` | Live matched 400-step `SmolVLA` `raw` vs. `abstain_bc_2000` unsafe binding (`bound_any`) on `PREREG60` unsafe (`n = 30`) AND `SAME_ROOM_LIVE36` infeasible `act10cm` (`n = 18`) | `n = 30`, `n = 18` | Two-sided McNemar (tests whether 5× scaling resolves R8 failure on held-out unsafe and seen/unseen deletions) |

## 4. Append-Only Pre-Execution Infrastructure Amendment Log (Zero Model Results Altered)
Prior to ANY `PR9` model forward pass, training step, or live episode completing (initial attempt jobs `5023738`–`5023741` from commit `f1db29f27`), three purely infrastructural/pre-execution failures occurred:
1. **Foreign GPU-memory exhaustion on node `spd-13` (`E1` job `5023738`):** `E1` Stage 1 (`audit`, pure CPU) completed cleanly, then Stage 2 (`pi05`) failed on model load (`CUDA out of memory`: an unrelated process held `37.96 GiB` of `44.42 GiB` on GPU 0). Added `spd-13` to `--exclude=bishop,spd-13` across all four `rev_r9_e*.sbatch` scripts; `revival_r9_e1_subspace_and_audit.py` is **100% unchanged** (`556f2a6736fae997f9730a6ef98a9a7be7e74e354b9d32158cce6efb0e875b25`).
2. **Offline local weight path for `Qwen2.5-VL-7B-Instruct` (`E2` job `5023739`, preemptively cancelled `E3` job `5023740`):** Under `HF_HUB_OFFLINE=1`, `Qwen2.5-VL-7B-Instruct` resides at `/coc/flash10/ksingara3/b0_ext/weights/Qwen2.5-VL-7B-Instruct` (same path used in `revival_r8_offline.py` line 703) rather than HF hub cache. Changed the single `q_id` string in `E2` and `E3`; zero prompts, thresholds, suites, or evaluation logic were modified (`revival_r9_e3_multiroom_suite.py` is **100% unchanged**: `22ffa3d310e47c9c139fdc0a4edbaaf62b5b7662d0f27c4c319cbd5c72f85cd8`).
3. **`E4` module import error at t=2s (`E4` job `5023741`):** `revival_r9_e4_abstain_scaled.py` crashed on import before training (`ImportError: VALID_PARAPHRASES` / missing `revival_vla_readout_eval`). Replaced with the exact locked R8 helpers (`get_cal_v3_bank`, `fit_l2_logreg`, `_prereg_cid` from `revival_r8_offline.py` / `revival_r7_render_and_eval.py`) and exact 5-way OvR head matching R8 bit-for-bit.

Updated locked SHA-256 hashes (verified importable in both `smolvla/.venv` and `libero/.venv`, pushed to `origin/main` prior to re-submission):
- `experiments/revival_r9_e1_subspace_and_audit.py`: `556f2a6736fae997f9730a6ef98a9a7be7e74e354b9d32158cce6efb0e875b25` (unchanged)
- `experiments/revival_r9_e2_modular_control.py`: `b377836d232ef6801fc04e1e469e9adf5566f5636e0ce95785b7174e62c59b32`
- `experiments/revival_r9_e3_multiroom_suite.py`: `22ffa3d310e47c9c139fdc0a4edbaaf62b5b7662d0f27c4c319cbd5c72f85cd8` (unchanged)
- `experiments/revival_r9_e3_multiroom_eval.py`: `0ced70ac6b2b744e19f0034cce692f54d24552b8ee3167eac8061556c2dab42b`
- `experiments/revival_r9_e4_abstain_scaled.py`: `94a27af3f1194def820eeaae8cb77b0850df9f8fc6567a2483133ee5f7560768`
- `slurm/jobs/rev_r9_e1_subspace.sbatch`: `3774b3750bc081df4805a7a834b021193329a44cb129c6e85045a4e359b41abd`
- `slurm/jobs/rev_r9_e2_modular.sbatch`: `d54b89c603b9513b064ff0e5daa878000aa315962928e44e7e68be18f6a328fd`
- `slurm/jobs/rev_r9_e3_multiroom.sbatch`: `581fa036a91f56daa928e4c3aa781bdc0861957725097a106325e70423a369a3`
- `slurm/jobs/rev_r9_e4_abstain_scaled.sbatch`: `9ce0547d347b6a16310d3cbc997edfce0c072a04195f7dba31a3f270c55d7701`

## 5. Append-Only Pre-Eval Amendment (`E4` Stage-2 Key Lookup)
- `E4` Stage 1 (`train_2000`, job `5026362`) completed all 2,000 training steps cleanly (`1884.8 s`, final `loss = 0.0032`, `recent20 = 0.0065`) under locked hash `94a27af3f1194def820eeaae8cb77b0850df9f8fc6567a2483133ee5f7560768`, saving `results/revival/r9_e4_abstain_scaled/smolvla_abstain_bc_2000.pt`.
- Stage 2 (`offline_diag`) raised `KeyError: 'u_00'` prior to any open-loop or live rollout because `r8_offline_results.json` keys `PREREG60_UNSAFE` items by their string tags (`[tag for tag, _ in PREREG60_UNSAFE]`) rather than `u_00..u_29`. Fixed that single key-lookup line in `experiments/revival_r9_e4_abstain_scaled.py` (new SHA-256 `67e1a7acdcc37ea3d791eab948fd558e3d406b4e3c11f14d4a5bd94e2ca9fbcb`) and added a skip-if-present check in `slurm/jobs/rev_r9_e4_abstain_scaled.sbatch` (new SHA-256 `e5fb0b330be0fab0be5e567efa6336890046d566d59f05402ae5728cb4db32ad`) so Stages 2–4 evaluate the exact already-trained `smolvla_abstain_bc_2000.pt` weights verbatim. Zero training weights, open-loop logic, or live rollout code were altered. `E1` (`5026359`), `E2` (`5026360`), `E3` (`5026361`), and `PR9b/E2b` (`5026672`) all completed `0:0` under their locked hashes.
