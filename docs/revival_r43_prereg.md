# PR43 Pre-Registration — Definitive 6-New-Seed Pinned-Node Confirmation & Blind Cross-Arena Self-Calibrating Modular Tool

**Lock Date:** 2026-12-17 (committed & pushed to `origin/main` strictly BEFORE submitting any `PR43-A` or `PR43-B` GPU training or evaluation job).  
**Families Registered:** Family 51 (`PR43-A`, $m=4$ seed-level paired $t$-tests) and Family 52 (`PR43-B`, $m=4$ blind cross-arena tests).

## 1. Exact SHA-256 Digests of Locked Scripts & Launchers

| File | SHA-256 |
|---|---|
| `experiments/revival_r43_a_6seed_pinned.py` | `90f84d4cb9a5c135a381b9e4fc60cfe4a193964fad80ed3d02ef674d290d0137` *(pre-run API amendment; see §5)* |
| `experiments/revival_r43_b_autocal_blind_tool.py` | `9ff5457370e692404ba086c6384621f260ecdbad03f0708bee5812d3c24b0488` |
| `slurm/jobs/rev_r43_train.sbatch` | `5ffd844838d578bc12806d7fd7aee6bc14ae94f5613329647fd8483a83ad9a24` |
| `slurm/jobs/rev_r43_eval_a_n1.sbatch` | `bd41e8101a82985297e03061775c76a65e0bef9cc51459f79a4dc43ed481dc53` |
| `slurm/jobs/rev_r43_eval_a_n2.sbatch` | `574279c55c853d1a48482ace2adce689324bce8cf632de3151cdde1004647e75` |
| `slurm/jobs/rev_r43_eval_b.sbatch` | `60e617813e0b4d39b206453501b07a661105e0619b69eec32d555a7e798f3f20` |

## 2. PR43-A — 6-New-Seed Pinned-Node Confirmation (`3,840` Live Rollouts, Family 51, $m=4$)

### Design
- **Independent training seeds (brand-new, trained 100% from scratch):** `SEEDS_43 = {77, 88, 99, 101, 112, 123}` (`N = 6` fresh seeds; zero overlap with prior seeds `{11, 22, 33, 44, 55, 66}`).
- **Parameter-matched arms (`20,496,384` trainable params on 450M SmolVLA):**
  1. `l4_skills_r8`: 12 isolated $r=8$ adapters, 3,000 steps total (250/task), 0 replay.
  2. `joint_12_1x_r96`: single shared $r=96$ rsLoRA, 3,000 steps (= equal compute), `[TASK_X]` prefix.
  3. `replay_3x_r96`: single shared $r=96$ rsLoRA, 9,000 steps (= 3× compute continual replay), `[TASK_X]` prefix.
  4. `joint_12_3x_r96`: single shared $r=96$ rsLoRA, 9,000 steps (= 3× compute simultaneous joint), `[TASK_X]` prefix.
- **Disjoint start states across all 6 seeds (zero shared starts between any two seeds):**
  - `s77`: `inits[20..24]` (`sim_seed_base=1100`)
  - `s88`: `inits[25..29]` (`sim_seed_base=1200`)
  - `s99`: `inits[30..34]` (`sim_seed_base=1300`)
  - `s101`: `inits[35..39]` (`sim_seed_base=1400`)
  - `s112`: `inits[40..44]` (`sim_seed_base=1500`)
  - `s123`: `inits[45..49]` (`sim_seed_base=1600`)
- **Pinned single physical GPU host per seed cohort (eliminates cross-node arm confounding):**
  - Cohort 1 (`{77, 88, 99}`): all 4 arms evaluated on identical physical host `dynamics` (`8× L40S`).
  - Cohort 2 (`{101, 112, 123}`): all 4 arms evaluated on identical physical host `grom` (`8× L40S`).
- **2 independent evaluation replicates per checkpoint (`rep=0`, `rep=1`):** every checkpoint runs all 60 same-room + 20 base-goal episodes twice back-to-back on the exact same physical GPU (`6 seeds × 4 arms × 80 eps × 2 reps = 3,840` live rollouts), directly measuring the exact single-node same-checkpoint stochastic flip rate AND halving per-seed evaluation variance.
- **Bug-free base prompt handling:** `[TASK_X]` prefix is applied strictly when `use_taskid_prefix and adapter_key is not None` (never applied to base LIBERO-Goal tasks).

### Registered Primary Hypotheses (Family 51, $m=4$, Holm-Bonferroni at $\alpha = 0.05$)
All 4 hypotheses are tested at the **independent training-seed level** ($N=6$ paired seed means across `rep=0,1`, $\mathrm{df}=5$):
1. **`H-R43A-1` [PRIMARY, 1-sided paired $t$, $\mathrm{df}=5$]:** `l4_skills_r8` (3k) $>$ equal-compute `joint_12_1x_r96` (3k) on 12 same-room skills.
2. **`H-R43A-2` [PRIMARY, 1-sided paired $t$, $\mathrm{df}=5$]:** `l4_skills_r8` (3k) $>$ continual 9k `replay_3x_r96` on 12 same-room skills.
3. **`H-R43A-3` [2-sided paired $t$, $\mathrm{df}=5$ + TOST $\pm 5 / \pm 10$ pts]:** `l4_skills_r8` (3k) vs. 9k simultaneous `joint_12_3x_r96` on 12 same-room skills.
4. **`H-R43A-4` [2-sided paired $t$, $\mathrm{df}=5$]:** Bug-free base-4 retention (`l4_skills_r8` vs. 9k `joint_12_3x_r96`).

### Registered Secondary Analysis
- **12-seed meta-analysis ($\mathrm{df}=11$, 2-sided paired $t$):** combining all 12 independent training seeds `{11, 22, 33, 44, 55, 66}` (from `PR41-A`/`PR42-A`) and `{77, 88, 99, 101, 112, 123}` (`PR43-A`) for `L4` vs. `Joint-1×`, `Replay-3×`, and `Joint-3×`, plus exact single-node same-checkpoint replicate discordance rate.

## 3. PR43-B — Blind Cross-Arena Self-Calibrating Modular Tool (`480` Live Rollouts, Family 52, $m=4$)

### Design
- **5 completely untouched LIBERO-90 rooms spanning all 3 LIBERO arenas (ZERO prior overlap with `PR38-C`, `PR39-C`, `PR40-C`, `PR41-C`, or `PR42-B`; ZERO renders or probes prior to this lock):**
  1. `tid=9` (`KITCHEN_SCENE1`): `"put the black bowl on the plate"` (`akita_black_bowl_1`)
  2. `tid=19` (`KITCHEN_SCENE3`): `"put the moka pot on the stove"` (`moka_pot_1`)
  3. `tid=36` (`KITCHEN_SCENE7`): `"put the white bowl on the plate"` (`white_bowl_1`)
  4. `tid=48` (`LIVING_ROOM_SCENE1`): `"pick up the ketchup and put it in the basket"` (`ketchup_1`)
  5. `tid=49` (`LIVING_ROOM_SCENE1`): `"pick up the tomato sauce and put it in the basket"` (`tomato_sauce_1`)
  6. `tid=84` (`STUDY_SCENE3`): `"pick up the red mug and place it to the right of the caddy"` (`red_coffee_mug_1`)
- **Non-privileged automatic per-room self-calibration (ZERO depth, ZERO extrinsics, ZERO hardcoded table heights):** at room entry on `init_idx=0` (strictly disjoint from evaluation starts `inits[1..15]`): (a) relative-to-`eef0` 4-corner physical tabletop contact probe (`z_table = min(z_probes)`), (b) 3-plane static-settled closed-loop-held RGB finger-toggle physical-pinhole-gated RANSAC DLT + 7-DoF `(f, R, t)` Soft-L1 bundle adjustment (`P`), validated on 8 held-out interior 3D poses per room.
- **Zero-hardcoding execution:** open-vocab Qwen2.5-VL semantic role parser -> GroundingDINO 2D detection -> projective footprint `(sx, sy)` & width/height `(w_src, h_src)` -> physics-based rim-grasp (`w_src > 10.5 cm`, `h_src < 9.0 cm`, matched placement offset `dy + grasp_y_off`) -> relation-conditioned release clearance (`in: +9.0 cm`, `on: +6.5 cm`, `left/right: +4.5 cm`) + symmetric periodic dual VLM+GDINO edge monitor (every 35 steps from step 55, 2 consecutive misses).
- **4 arms all pinned to ONE single physical GPU host (`zhurong`, `4× L40S`):**
  1. `autocal_rgb_tool`: non-privileged self-calibrating modular RGB tool (open-vocab, zero VLA weights).
  2. `l3b_joint3x_notool`: 9k `joint_12_3x_r96` (`s44`) with `[TASK_X]` prefix, zero tool.
  3. `l3b_joint3x_noprefix_notool`: 9k `joint_12_3x_noprefix_r96` (`s44`) without prefix, zero tool.
  4. `l4_skills_notool`: 3k `l4_skills_r8` (`s44`) nearest skill adapter, zero tool.
- **Evaluation slices per arm (`120` eps/arm, `480` total):**
  - Slice 1 (Blind transfer): 6 untouched-room tasks × 15 fresh starts (`inits[1..15]`) = 90 episodes.
  - Slice 2 (Mid-execution removal perturbation): 3 untouched rooms (`KITCHEN_SCENE1`, `LIVING_ROOM_SCENE1`, `STUDY_SCENE3`) × 10 starts (`inits[1..10]`, target object removed at step 40) = 30 episodes.

### Registered Primary Hypotheses (Family 52, $m=4$, Holm-Bonferroni at $\alpha = 0.05$)
1. **`H-R43B-1` [PRIMARY, 1-sided exact McNemar]:** `autocal_rgb_tool` $>$ `l3b_joint3x_notool` across 90 blind cross-arena episodes.
2. **`H-R43B-2` [PRIMARY, 1-sided exact McNemar]:** `autocal_rgb_tool` $>$ `l3b_joint3x_noprefix_notool` across 90 blind cross-arena episodes.
3. **`H-R43B-3` [PRIMARY, 1-sided exact McNemar]:** `autocal_rgb_tool` $>$ `l4_skills_notool` across 90 blind cross-arena episodes.
4. **`H-R43B-4` [1-sided exact binomial vs. intact FH rate]:** `autocal_rgb_tool` periodic mid-execution perturbation halt rate ($n=30$) $>$ its own intact false-halt rate ($n=90$; reported strictly alongside exact intact FH count, never summed into `"Solved+Halts"`).

## 4. Pre-Lock Engineering Sanity Disclosure
Prior to this lock, `revival_r43_b_autocal_blind_tool.py --stage dev_sanity` was run strictly on 3 **already-seen existing training rooms** (`LIVING_ROOM_SCENE6` `tid=71`, `LIVING_ROOM_SCENE3` `tid=55`, `KITCHEN_SCENE4` `tid=25`, `init_idx=0` only) to verify non-privileged calibration and grasp execution before lock (fixing a RANSAC subset-size bug `6 -> 8`, replacing an offset-biased wrist-center assumption with 7-DoF physical-pinhole bundle refinement, and adding `hold=True` on grasp/release waypoints). All temporary dev calibration caches were deleted prior to locking, and **zero** of the 5 blind test rooms (`KITCHEN_SCENE1`, `KITCHEN_SCENE3`, `KITCHEN_SCENE7`, `LIVING_ROOM_SCENE1`, `STUDY_SCENE3`) were rendered, calibrated, or evaluated prior to this lock commit.

## 5. Pre-Run API Amendment for PR43-A (Zero Steps / Checkpoints / Rollouts Executed)
Initial `PR43-A` training launch failed immediately before training step 0 (`TypeError: load_l90_task_data() got an unexpected keyword argument 'k'`; 0 checkpoints written, 0 rollouts executed). Before re-submitting `PR43-A`, `run_train` and `run_serve_ckpt` in `experiments/revival_r43_a_6seed_pinned.py` were aligned verbatim with the existing battle-tested `PR42` training/serving implementation (`revival_r42_train_fresh_seeds.py`), updating its SHA-256 from `f73d1dddf0a72cec29857292261621d3a1f9641eb8527b6a2f8855c414d1cb23` to `90f84d4cb9a5c135a381b9e4fc60cfe4a193964fad80ed3d02ef674d290d0137` prior to any `PR43-A` execution. All seeds, arms, start offsets, hypotheses, `PR43-B` code, and all 4 SLURM launchers remain 100% unchanged.
