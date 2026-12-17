# Preregistration PR41: 3x-Compute Joint-12 Fresh-Start Continual (`PR41-A`), Exact JSON-Dose-Matched Frozen-Connector Control (`PR41-B`), & All-12-Skill Fresh-Start Unified Hybrid L4 (`PR41-C`)

**Locked pre-run in git prior to submitting any `PR41` GPU job.**

## 1. Pre-Run Script & Launcher SHA-256 Digests
- `experiments/revival_r41_a_joint3x_fresh.py`: `d8fde7365fea2186e8be85845af6a85c62fc05cbe750ee2a4df4ac1dbcf5b3f6`
- `experiments/revival_r41_b_jsondose_matched.py`: `3c9b16348c9bdba3bb6961a6c73bdcf2dca60630e7a22fbc316db186b37b0de8`
- `experiments/revival_r41_c_unified_all12_fresh.py`: `44517447ba116c832dfd197861763968e3292ae0aa57cd6dd0e3fad6241e0e28`
- `slurm/jobs/rev_r41_a_train.sbatch`: `41d9e35984a71d84c195a960edf2ef89cf5ff5db069ccc97ae67e9b12a5c6236`
- `slurm/jobs/rev_r41_a_eval.sbatch`: `ec17761392adff7945a43f15621ba220b115d44fba909d7d06e6032b0dfa2d4b`
- `slurm/jobs/rev_r41_b_run.sbatch`: `71a49699a1e2d62c96d3c95de094670c5b7313715f856dfe10195bd106c02c92`
- `slurm/jobs/rev_r41_c_cal.sbatch`: `5fe6a42a06c130076fbfa28ccf67b9c4b6f1f1d94d3d9f06980d2aa3bcc9ff48`
- `slurm/jobs/rev_r41_c_eval.sbatch`: `57410baa49741560be118842644eb8f65f617fb53523b56df46773bd3d90c2aa`

## 2. Scientific Motivation & Fresh-Start Protocol
All live robotic rollouts in `PR41-A` and `PR41-C` evaluate strictly on **100% unseen fresh start indices** (`inits[25..29]` seed 11 / `sim_seed=401`, `inits[30..34]` seed 22 / `sim_seed=502`, `inits[35..39]` seed 33 / `sim_seed=603`) — zero overlap with `PR38-B`, `PR39-B`, `PR39-C`, or `PR40-C` (`inits[10..24]`). All calibration and diagnostic verification used `init_idx=0` only.

## 3. Registered Families & Hypotheses

### Family 46 — `PR41-A`: Converged 3x-Compute Joint-12 (`9,000` Steps) & Fresh-Start All-12 Continual (`960` Live Eps)
Trains `joint_12task_3x_r96_rs_taskid` (`20.5M` params, `9,000` steps = `750` steps/task matching `Replay 3x`, cosine LR `1e-4 -> 1e-5`, 6 LIBERO-Goal anchor frames/step, 3 seeds `{11, 22, 33}`) and evaluates 4 arms across ALL 12 continual skills (`180` eps/arm) + 4 Base tasks (`60` eps/arm) on `inits[25..39]` behind the exact same live 16-skill `Qwen2.5-VL-7B` router:
- **`H-R41A-1` (Primary directional, 1-sided McNemar + 12-task perm):** Zero-replay `L4-Skills` (`250` steps/task) > `Replay 3x` (`750` steps/task) on fresh-start same-12 SR (`N=180`).
- **`H-R41A-2` (Two-sided architectural contrast, McNemar + 12-task perm):** Zero-replay `L4-Skills` vs. simultaneous `Joint-12 3x` (`9,000` steps) on fresh-start same-12 SR (`N=180`).
- **`H-R41A-3` (Two-sided architectural contrast, McNemar):** `L4-Skills` vs. `Joint-12 3x` on fresh-start base retention (`N=60`).
- **`H-R41A-4` (Two-sided architectural contrast, McNemar):** `Joint-12 3x` (`9,000` steps) vs. `Joint-12 1x` (`3,000` steps) on fresh-start same-12 SR (`N=180`).
- **`H-R41A-5` (Directional, 1-sided McNemar):** `L4-Skills` > `Replay 3x` on fresh-start base retention (`N=60`).

### Family 47 — `PR41-B`: Exact JSON-Dose-Matched Frozen-Connector Coupling Control (`12` Models, `210` Live Eps)
Eliminates the JSON-dose confound in `PR39-A` across frozen-`visual.merger` `Qwen3.5-4B` (`lr in {1e-4, 3e-4}`, 3 seeds `{11, 22, 33}`):
- `l4_tool_750_frozen`: `750` JSON steps, `0` motor steps (exact JSON-dose twin of `PR39-A`'s `l1_coupled_50sem_frozen` [750 JSON + 1,500 motor]).
- `l1_coupled_100sem_frozen`: `1,500` motor steps + `1,500` JSON steps (exact JSON-dose twin of `PR39-A`'s `l4_tool_frozen` [1,500 JSON + 0 motor]).
Reports item-level McNemar (`N=2,040`), BOTH **two-sided AND one-sided 3-seed paired $t$-tests**, and $\pm 5$-pt TOST for:
- **`H-R41B-1/2` (Two-sided):** `L4-Tool 750` vs. `L1+50%` (matched `750` JSON) on `REL_680` CV and ZS at `1e-4`.
- **`H-R41B-3/4` (Two-sided):** `L4-Tool 1500` vs. `L1+100%` (matched `1,500` JSON) on `REL_680` CV and ZS at `1e-4`.
- **`H-R41B-5/6` (Two-sided):** `L4-Tool 750` vs. `L1+50%` (matched `750` JSON) on `REL_680` CV and ZS at `3e-4`.
- **`H-R41B-7/8` (Two-sided):** `L4-Tool 1500` vs. `L1+100%` (matched `1,500` JSON) on `REL_680` CV and ZS at `3e-4`.
- **`H-R41B-9/10` (Two-sided, closing PR39-A omission):** `L4-Tool 1500` vs. `L1+50%` on `REL_680` CV and ZS at `3e-4`.

### Family 48 — `PR41-C`: All-12-Skill Fresh-Start Unified Hybrid L4 vs. `L3b-Joint-3x` & `L3b-Replay-3x` (`918` Live Eps)
Evaluates 3 high-bar arms on `inits[25..39]` across **ALL 12 familiar skills** (`180` eps/arm, incl. Kitchen4), **6 multi-object novel recombinations** (`90` eps/arm across 4 object classes), and **6 mid-rollout $t=40$ perturbations** across all 3 rooms (`36` eps/arm; `306` eps/arm total) under the **identical detached `Qwen2.5-VL-7B` role parser + exact symbolic 12-skill manifest** and **symmetric live occlusion-aware VLM edge monitor** (running on both `SKILL` and `TOOL` episodes). Calibration logs true held-out XY/px error on 8 unseen 3D validation poses (`LIVING_ROOM_SCENE6`, `init_idx=0`), and `L4-Tools` estimates per-object grasp height purely via monocular projective geometry (zero depth, zero camera extrinsics, zero `NOMINAL_Z` table):
- **`H-R41C-1` (Primary directional, 1-sided McNemar + 6-task sign):** `Unified Hybrid L4` > `L3b-Joint-3x` on fresh-start novel recombination (`N=90`), explicitly reporting TOOL-dispatched SR (`tool_k/tool_n`) separately from mis-dispatched skills.
- **`H-R41C-2` (Directional, 1-sided McNemar):** `Unified Hybrid L4` > `L3b-Replay-3x` on fresh-start novel recombination (`N=90`).
- **`H-R41C-3` (Directional, 1-sided McNemar):** `Unified Hybrid L4` > `L3b-Replay-3x` on fresh-start all-12 familiar SR (`N=180`).
- **`H-R41C-4` (Two-sided architectural contrast, McNemar):** `Unified Hybrid L4` vs. `L3b-Joint-3x` on fresh-start all-12 familiar SR (`N=180`).
- **`H-R41C-5` (Primary directional, 1-sided McNemar):** `Unified Hybrid L4` > `L3b-Joint-3x` on unified total (`N=306`, reporting familiar, recombination, perturbation halts, and familiar/recomb false halts separately).
- **`H-R41C-6` (Directional, 1-sided McNemar):** `Unified Hybrid L4` > `L3b-Replay-3x` on unified total (`N=306`).

## 4. Pre-Output Amendments
- **Pre-Output Amendment #1 (`PR41-A` router payload key, zero eval JSONs existed):** During early 3-minute monitoring of `PR41-A` evaluation jobs `5112101`–`5112109`, live logs showed `route=0/5` because `revival_r41_a_joint3x_fresh.py` line 235 sent JSON key `"prompt"` while `revival_r38_b_12skill_continual.run_serve_router` reads `"user_prompt"`. Cancelled `5112101`–`5112112` before any evaluation JSON was written (`results/revival/r41_a_joint3x_fresh/` contained zero eval JSONs), fixed the 1-word key `"prompt"` -> `"user_prompt"` (amended `experiments/revival_r41_a_joint3x_fresh.py` SHA-256 `8c49072eb9d2bdddad0a9a3d48970af92b3039fe1714ba7f542617c12354fabd`), committed, and relaunched the 12 `PR41-A` evaluation jobs cleanly. Zero training jobs (`5112098`–`5112100`), arms, tasks, start states, or hypotheses changed.
- **Pre-Output Amendment #2 (`PR41-B` closed-loop subprocess CLI flags & `PR41-C` MuJoCo joint prefix, zero affected JSONs existed):** (a) `PR41-B` motor runs `5112119`–`5112124` exited at closed-loop worker launch before saving any `l1_coupled_100sem_frozen` JSON because the subprocess called `revival_r38_a` with `--stage libero_worker` instead of `revival_r39_a_frozen_merger_and_faithful_ki.py --stage libero_worker --out-json ... --n-real 5 --n-blank 2 --max-steps 240`; fixed those 2 lines (amended `experiments/revival_r41_b_jsondose_matched.py` SHA-256 `2257054ef87bb910014b4360687288cdf2791384eb6e19c27f2fb5d20d8f7b14`, leaving the 6 completed `l4_tool_750_frozen` JSONs untouched since they do not invoke the closed-loop worker); (b) `PR41-C` eval runs `5112126`–`5112128` crashed on the first perturbation episode (`pert_l90_24`) before saving any `PR41-C` eval JSON because `_remove_obj` appends `_joint0` to `body` while `SKILL_MANIFEST_12` had a trailing `_main` suffix (`akita_black_bowl_1_main_joint0` invalid); cancelled `5112129`–`5112134` with zero `PR41-C` eval JSONs written, stripped `_main` from `body` in `SKILL_MANIFEST_12` (amended `experiments/revival_r41_c_unified_all12_fresh.py` SHA-256 `97c009ff420025e51b57f3b28380c13629497e40704652b2abe7025379157e05`, leaving calibration `5112125` untouched), committed, and relaunched the 6 `PR41-B` motor jobs and 9 `PR41-C` eval jobs. Zero arms, tasks, tools, prompts, thresholds, or hypotheses changed.


## 5. Post-Run Erratum & Complete Outcome-Visibility Disclosures
- **`PR41-A` Base-Slice Prompt-Prefix Bug (Discovered Post-Run):** In `experiments/revival_r41_a_joint3x_fresh.py` line 242, `format_taskid_prompt` was applied whenever `use_taskid_prefix` was true — accidentally prefixing `[TASK_A..D]` onto base LIBERO-Goal prompts for the three shared arms (`replay_3x_r96` `3/60`, `joint_12_1x_r96` `10/60`, `joint_12_3x_r96` `5/60` vs. `l4_skills_r8` `59/60`). In contrast, `PR38-B` line 493 applied prefixes only when `adapter_key is not None`. Both `H-R41A-3` and `H-R41A-5` are tagged `excluded_prompt_prefix_bug` and excluded from all base-retention claims (and from Holm global-survivor stars/counts). The `same-12` slice (`E..P`) and `PR41-C` (which has no base slice) are 100% unaffected. Resolved cleanly on brand-new seeds in `PR42-A`.
- **Pre-Amendment Stdout Visibility on Crashed `PR41-C` Jobs (`5112126`–`5112131`):** While zero `PR41-C` eval JSONs existed prior to Amendment #2(b), crashed jobs `5112126`–`5112128` (`l4_unified_hybrid`) had printed familiar and recombination per-task SR to stdout before crashing on the first perturbation episode, and `5112129`–`5112131` (`l3b_replay3x_edge`) had printed familiar plus partial recombination stdout lines. Because Amendment #2(b) modified only the perturbation body-name string (`_main` strip), final JSONs reproduced those deterministic familiar/recombination counts verbatim.
- **Pre-Lock Diagnostic Mtime on `PR40-C` Ketchup BDDL:** `results/revival/r40_c_unified_hybrid_l4/recomb_bddls/recomb_ketchup_in_tray.bddl` carried mtime `2026-12-16 15:05:03` (13 minutes prior to the `15:18:28` `PR41` lock) because an `init_idx=0` scratch diagnostic imported `PR40-C`'s helper while testing monocular projective grasping before locking `PR41`; no `PR40-C` eval JSON (completed `13:31`) was modified.
