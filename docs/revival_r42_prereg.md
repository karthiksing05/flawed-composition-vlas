# Preregistration PR42: Brand-New Training Seeds Continual & Equal-Compute Study (`PR42-A`) and Exact 2x2 Unified Factorial on 6 Brand-New Unused-Room Pairs with Symmetric Periodic Edge Monitoring (`PR42-B`)

**Locked pre-run in git prior to submitting any `PR42` GPU job.**

## 1. Pre-Run Script & Launcher SHA-256 Digests
- `experiments/revival_r42_train_fresh_seeds.py`: `b1f46a81cf189e65e6089bfc6cd84efa19e1896a4d0e861a5a6ad52c26fd80f3`
- `experiments/revival_r42_a_fresh_seeds_continual.py`: `c7c036fe4c5e9a6bc57d7c919fb676e0e208a9f2107f4e78c3e72d8ae430390f`
- `experiments/revival_r42_b_2x2_unified_newpairs.py`: `970b64cf49a07825e6d03086914eb09489c838db140e87aea10b0327d922ecba`
- `slurm/jobs/rev_r42_train.sbatch`: `85554556457d603f4b7dedd0787bdaecc51c408016576a119acec8cba7c10ba9`
- `slurm/jobs/rev_r42_eval_a.sbatch`: `74bb50041cef3243ac8428d7e39e622ee44660eeb3d250e311fbbe04d3d8ac4a`
- `slurm/jobs/rev_r42_eval_b.sbatch`: `8239d1ed2e7415dfafff5ad3a3862988955666f33b48688912a93f891afa2179`

## 2. Experimental Design, Frozen Tool Invariance & Controls
1. **3 Brand-New Training Seeds (`{44, 55, 66}`):** Trains all 5 architectures completely from scratch at bit-identical `20,496,384` trainable parameters (asserted in code) on 450M `SmolVLA`:
   - `l4_skills_r8`: `12 x r8` isolated adapters, `250` steps/task = `3,000` total steps, zero replay.
   - `joint_12_1x_r96`: `1 x r96 rsLoRA`, `3,000` total steps (exact equal compute), `[TASK_E..P]` prefix.
   - `joint_12_3x_r96`: `1 x r96 rsLoRA`, `9,000` total steps (3x compute), `[TASK_E..P]` prefix.
   - `replay_3x_r96`: `1 x r96 rsLoRA`, sequential `750` steps/task = `9,000` steps, balanced replay, `[TASK_E..P]` prefix.
   - `joint_12_3x_noprefix_r96`: `1 x r96 rsLoRA`, `9,000` total steps WITHOUT `[TASK_X]` prefixes (raw prompts only; directly tests whether prefix mismatch causes shared-VLA recombination failure).
2. **100% Frozen Monocular RGB Tool on 6 Brand-New Unused-Room Object-Destination Pairs:**
   - Reuses `results/revival/r41_c_unified_all12_fresh/living_room_3plane_hand_eye_cal.json` (calibrated on `LIVING_ROOM_SCENE6` `init_idx=0`) with ZERO recalibration and ZERO changes to ANY `PR41-C` geometry constant (`GDINO_THR=0.18`, bottom-contact `0.10*h`/`0.25*h`, `h_est` clip `[0.02, 0.20]`, `grasp_z = z_table + clip(0.32*h_est, 0.010, 0.075)`, left/right offset `0.14 m`, `hover_z = z_table + 0.24`, `place_z = z_table + 0.060/0.040`, close `22` steps, budgets `65/65/22/65/70/65/18/45/15`, workspace `x[-0.45, 0.35], y[-0.40, 0.40]`).
   - Tested completely blind (zero diagnostic runs on `init_idx=0` of these rooms!) on 6 official LIBERO-90 tasks across **3 completely unused rooms** (`LIVING_ROOM_SCENE2`, `LIVING_ROOM_SCENE4`, `LIVING_ROOM_SCENE5`; 6 never-used-for-tools object classes: `alphabet_soup`, `butter`, `milk`, `orange_juice`, `salad_dressing`, `yellow_and_white_mug`; 3 destination types: `basket`, `wooden_tray`, `right_plate`), using an open-vocabulary detached `Qwen2.5-VL-7B` role parser and plain prompt-derived detector queries (`f"{role.replace('_', ' ')}."`; `"plate."` with rightmost box for `right_plate`).
3. **Truly Symmetric Periodic Edge Monitoring on BOTH Skills AND Tools:**
   - Exact same periodic function (`step >= 55 and (step - 55) % 35 == 0`, `p_yes >= 0.35`, 2-consecutive-miss halt, identical `held_now` occlusion guard) executes on BOTH skill and tool trajectories.
   - Mid-rollout `t=40` target deletions are tested on BOTH 36 skill episodes (6 skills x 2 starts x 3 seeds) AND 18 tool-path episodes (3 brand-new pairs x 2 starts x 3 seeds), reporting exact intact false-halt base rates on the exact same tasks alongside perturbation recall.

## 3. Registered Families & Hypotheses

### Family 49 — `PR42-A`: Brand-New Training Seeds Bug-Free Continual & Equal-Compute Evaluation (`1,200` Live Eps)
Evaluates all 5 fresh-seed arms behind the identical live 16-skill `Qwen2.5-VL-7B` router on `inits[25..39]` (`sim_seeds 701/802/903`), with bug-free unprefixed base prompts (`adapter_key is not None` guard matching `PR38-B`):
- **`H-R42A-1` (Primary directional, 1-sided McNemar + 12-task perm):** Equal-compute `L4-Skills (3k, 0-replay)` > `Joint-12 1x (3k)` on `same-12` (`N=180`).
- **`H-R42A-2` (Primary directional, 1-sided McNemar + 12-task perm):** Continual `L4-Skills (3k, 0-replay)` > `Replay-3x (9k)` on `same-12` (`N=180`).
- **`H-R42A-3` (Two-sided architectural contrast + paired TOST ±10/±5 pts):** `L4-Skills (3k)` vs. `Joint-12 3x (9k)` on `same-12` (`N=180`).
- **`H-R42A-4` (Directional, 1-sided McNemar):** `Joint-12 3x (9k)` > `Joint-12 1x (3k)` compute-scaling lift on `same-12` (`N=180`).
- **`H-R42A-5a/5b` (Two-sided, bug-free base-4):** `L4-Skills` vs. `Replay-3x` and vs. `Joint-12 3x` on base retention (`N=60`).
- **`H-R42A-6` (Two-sided architectural contrast):** `Joint-12 3x (no-prefix)` vs. `Joint-12 3x (prefixed)` on `same-12` (`N=180`).
- *Pooled 6-seed secondary summary:* Combines `PR41-A` (`s11,22,33`) + `PR42-A` (`s44,55,66`) (`N=360` same-12 episodes, 6 independent training seeds) with exact 12-task permutation and paired TOST.

### Family 50 — `PR42-B`: Exact 2x2 Unified Factorial on 6 Brand-New Unused-Room Pairs + Symmetric Tool Perturbations (`2,592` Live Eps)
Evaluates 8 arms independently (`324` eps/arm = `180` familiar + `90` brand-new unused-room pairs + `36` skill perturbations + `18` tool perturbations): `{l4_skills, l3b_joint1x, l3b_joint3x} x {notool, tool}` + `l3b_joint3x_noprefix_notool` + `l3b_replay3x_tool`:
- **`H-R42B-1` (Primary directional, 1-sided McNemar + 6-task sign):** Frozen tool main effect on isolated skills: `L4-Skills + Tool` > `L4-Skills No Tool` on 6 brand-new unused-room pairs (`N=90`).
- **`H-R42B-2` (Primary directional, 1-sided McNemar + 6-task sign):** Frozen tool main effect on shared 9k Joint: `L3b-Joint-3x + Tool` > `L3b-Joint-3x No Tool` on 6 brand-new unused-room pairs (`N=90`).
- **`H-R42B-3` (Primary directional, prefix-free control):** `L4-Skills + Tool` > `L3b-Joint-3x-NoPrefix (No Tool)` on 6 brand-new unused-room pairs (`N=90`).
- **`H-R42B-4a/4b` (Primary equal-compute unified, 1-sided McNemar):** `L4-Skills (3k) + Tool` > `L3b-Joint-1x (3k) + Tool` on unified total (`N=324`) and familiar (`N=180`).
- **`H-R42B-5a/5b` (Continual unified, 1-sided McNemar):** `L4-Skills (3k) + Tool` > `L3b-Replay-3x (9k) + Tool` on unified total (`N=324`) and familiar (`N=180`).
- **`H-R42B-6a/6b` (Two-sided 2x2 attribution + paired TOST ±10/±5 pts):** `L4-Skills (3k) + Tool` vs. `L3b-Joint-3x (9k) + Tool` on unified total (`N=324`) and familiar (`N=180`) — directly testing whether 3x retraining + full data matches zero-replay isolated skills when both receive the identical frozen tool.
- **`H-R42B-7` (By-construction / symmetric periodic tool safety, 1-sided McNemar):** Periodic VLM edge monitor halts mid-rollout `t=40` target deletions during **tool** execution (`N=18` vs. 0% unmonitored), reported alongside the exact intact tool false-halt base rate on the same 3 tasks.

## 4. Strictly Pre-Output Launcher Amendment
- **Pre-Output Launcher Amendment #1 (`rev_r42_eval_a.sbatch` 1-flag CLI typo, zero `PR42-A` episodes ran, zero Python scripts modified):** Initial `PR42-A` array `5114578` passed `--router-port "$RPORT"` to `revival_r38_b_12skill_continual.py --stage serve_router`, which accepts `--port` (causing `serve_router` to bind default `8780` and `wait_port` to time out before any MuJoCo episode executed; zero `PR42-A` eval JSONs existed). Cancelled `5114578`, changed `--router-port` -> `--port` in `slurm/jobs/rev_r42_eval_a.sbatch` (amended SHA-256 `f17b5361af48f03c6047830f07468e046435b6781a3f71dca91920a2fb3bac6f`; all three `PR42` Python scripts remain 100% unchanged), committed, and relaunched `PR42-A`.
- **Analysis-Only Key Fallback (`PR42-A` `run_summarize()`, zero training/eval JSONs touched):** In `experiments/revival_r42_a_fresh_seeds_continual.py` line 306, `run_summarize()` read `d41.get("same12_episodes", d41.get("same12_eps", []))` for the secondary 6-seed pooled summary because `PR41-A` eval JSONs stored episodes under `"same12_eps"` (amended SHA-256 `91c40c4b46904c26d2bd150116a81e7cafa5336815725a6ff627cd73a789cce2`; zero training, evaluation, or episode JSONs changed).
