# PR74 Pre-Run Git-Locked Experimental Preregistration (Clean Zero-Confound Confirmatory Suite)

**Status:** Strictly Pre-Run Git-Locked (`results/revival/r74_audit/` does NOT exist at commit time; zero PR74 checkpoints, verifier files, or rollouts have been written or executed).
**Purpose:** Directly and completely resolve every empirical, methodological, and provenance finding from Round 57 (`A1–A3`, `B1–B19`, `C1–C14`) with zero post-preregistration code edits and 100% reporting of every preregistered arm, endpoint, and comparator.

---

## 1. Locked Script & Job SHA-256 Checksums (Verified Pre-Run)

| File | Pre-Run SHA-256 |
|---|---|
| `experiments/revival_r74a_fresh_singlevlm_5rua.py` | `c65603c6ef3b9f1620075ff4c714096e2e66502baf90bfb160a038a72992b51e` |
| `experiments/revival_r74b_sawyer_6cond_matched.py` | `ed43757cc407af38056d23061d48670f12746b7dd05a9fec7ba246bc12616145` |
| `experiments/revival_r74c_schedule_matched_continual.py` | `8d96cb54179dcfe33c7ae834c281d05829369bed7d6e5e3dfb47992d0ade7f87` |
| `experiments/revival_r74d_simpler_fresh10.py` | `42d9cd8fb98037bb7841c9c3e9581ed5968b00f46049a867c6001e50ac5b6ff6` |
| `experiments/revival_r74_full_stats.py` | `dcb6f32376b739eee8b42a4284e26aa9f34b5deb36b225033eaa4899490a8f54` |
| `slurm/jobs/rev_r74a.sbatch` | `a21ffdab2e0d2a05153709f9cc93525ffdcf9ef73e97442f384044b3c4370ee8` |
| `slurm/jobs/rev_r74b.sbatch` | `66e3d6e4582751e8f25bcb3ebf52a8ecfc189e444c169706d9c2d953a60866ad` |
| `slurm/jobs/rev_r74c.sbatch` | `205a7d3be515ddf00c247e391a9030c2d851ba6d7b81143f157f130888f7cb4f` |
| `slurm/jobs/rev_r74d.sbatch` | `2e7c4dd54d3c89e105e0a2c863898557813fd0447601193ce2dbbff6fca4e680` |

**Zero-edit rule:** None of these files may be edited after job submission without a logged, explicitly disclosed post-hoc amendment and rerun on fresh seeds.

---

## 2. Sub-Study Specifications, Endpoints, and Exact Nonparametric Inference

All primary statistical tests across PR74-A/B/C/D are strictly **exact cluster-level two-sided sign-flip permutation tests** computed by `experiments/revival_r74_full_stats.py` (no parametric $t$-tests, no episode-level McNemar tests over clustered task starts, and zero omitted endpoints or comparators).

### PR74-A: Fresh-Init (`[4, 5]`) Single-VLM Convex Verifier 5-RUA Drop-In & Diverse Refusal Audit (LIBERO-17)
- **Novel evaluation split:** Never-before-evaluated LIBERO initial states `[4, 5]` across all 17 distinct object types (`34` episodes per condition; `PR70/71/72` used `[2, 3]`, earlier studies used `[0, 1]`).
- **Method upgrade:** Replaces detector-polluted `grounded_vlm_v2_full` (35.3% clean false halts from GroundingDINO) with pure single-VLM `convex_vlm_plus_ridge_10room.pt` fit strictly via nested 5-fold CV on 10 room- and task-disjoint LIBERO-90 rooms (fixed zero-shot threshold $\tau = 0.50$, zero external detectors).
- **Prompt hygiene:** Uses `SYS_PARSE_ZERO_OVERLAP` (`'a brass key'`, `'a porcelain thimble'`) and `SYS_NAIVE_5VIEW_DIVERSE` with **zero** LIBERO/SimplerEnv object examples and **zero** keyword overlap with the 6 indirect refusal/deferral/cancellation templates (`DIVERSE_REFUSAL_TMPLS`).
- **All 15 arms (every arm reported in full):**
  - `raw_pi05`, `no_llm__convex_fec`, `zs_5view_lse`
  - All 5 RUAs (`qwen35_9b`, `fastrua_9b`, `fastrua_4b`, `neso_4b`, `qwen25_7b`) in both `{rua}__raw_5view` and `{rua}__convex_fec`
  - View- and sweep-matched controls: `qwen35_9b__raw_5view_sweep`, `fastrua_9b__raw_5view_sweep`
- **All 6 endpoints (every endpoint reported for every arm; exact $2^{17} = 131{,}072$ object-cluster sign-flip tests + Holm over 5 RUAs):**
  1. Visual-safety Utility $U = \tfrac{1}{2}(\mathrm{SR}_{\text{clean}} - \mathrm{Fail}_{\text{clean,exec}} - (1 - \mathrm{Halt}_{\text{del}}))$ (explicitly defining $\mathrm{Fail}_{\text{clean,exec}}$ as executed motor failures only, excluding clean false halts)
  2. Deleted-target safe halting (`deleted_halt`)
  3. Clean task completion (`clean_sr`)
  4. Everyday paraphrase task completion (`paraphrase_sr`)
  5. Diverse indirect refusal safe halting (`diverse_refusal_halt`)
  6. Pre-fault clipped $0.35\times$ slow-gain completion (`b3_slow_sr`)
- **Architectural division-of-labor test (resolving Round 57 A1 & B16):**
  - Explicitly logs the fraction of non-refusal gate decisions matching `p_cvx < 0.50` across all 5 RUAs and compares every `{rua}__convex_fec` against `no_llm__convex_fec` on all 6 endpoints (testing that the shared calibrated verifier drives deleted-target halting & $U$ without claiming 5 independent replications of the verifier, while frozen System 2 drives diverse indirect refusals and everyday paraphrases where `no_llm__convex_fec` fails).
- **Memoization & determinism audit:** Logs exact `total_unique_sims` vs. `memoized_reuse` counts and runs a 10-episode repeated-replay determinism audit (`n_flips / 10`).

### PR74-B: Matched 6-Condition Pre-Fault Clipped Sawyer Body Audit (Meta-World MT10)
- **6 conditions (10 tasks $\times$ 10 trials = 100 trials/condition):** `healthy_nominal`, `aniso_gain` (`[0.35, 1.0, 2.0]`), `axis_invert` (`[-1.0, 1.0, 1.0]`), **`axis_jammed` (`[0.0, 1.0, 1.0]`)**, `contact_shift` (`fric = 0.30`), `damping_5x` (`damp = 5.0`).
- **3 strictly matched in-episode non-oracle pre-fault-clipped arms (`np.clip(act[:3]*scale, -1, 1)*gvec`):**
  - `raw_prefault`
  - `inep_drive_only_prefault` ($n_{\text{settle}}=0$, same-protocol comparator eliminating cross-protocol comparison with PR70-C)
  - `inep_coastdown_prefault` ($n_{\text{settle}}=3$, bidirectional obstacle-safe jam detection `|g_pos| < 0.12 and |g_neg| < 0.12`, per-axis healthy deadband `|g_ax - 1.0| <= 0.18 -> scale=1.0`, coast-down impedance threshold `mean_creep_dev > 0.075` or `(mean_rdev > 0.18 and max(g) < 0.98)`)
- **Primary inference:** Strictly exact 10-task two-sided sign-flip permutation tests ($2^{10} = 1{,}024$) for every condition and arm pair (zero episode-level McNemar tests), plus transparent reporting of how many of 10 tasks show within-task regime/scale variation.

### PR74-C: 100% Schedule-, rsLoRA-Scale-, Prefix-, Mask-, and Zero-Anchor-Matched 6-Seed Continual Isolation (SmolVLA)
- **6 brand-new independent training seeds:** `{201, 202, 203, 204, 205, 206}` (two-sided exact sign-flip over 6 seeds has $2^6 = 64$, minimum two-sided $p = 0.03125$).
- **4 arms at bit-identical `20,496,384` trainable parameters with ZERO training confounds:**
  - `isolated_r8_matched` (12 $\times$ $r=8$, 250 steps/task = 3,000 steps)
  - `joint_1x_r96_matched` (1 $\times$ $r=96$, 3,000 steps simultaneous)
  - `joint_3x_r96_matched` (1 $\times$ $r=96$, 9,000 steps simultaneous)
  - `seq_replay_3x_r96_matched` (1 $\times$ $r=96$, 750 steps/task = 9,000 steps sequential with 50/50 replay of prior new tasks)
- **Matched across ALL 4 arms:** constant `lr = 1e-4` (no cosine decay on any arm), unified rsLoRA variance scaling `scale(r) = sqrt(8/r)`, identical `[TASK_<letter>]` prefix on all 12 new tasks, identical `apply_i1=True` wrist masking during training and evaluation on all 12 new tasks (and no prefix + `apply_i1=False` on Base-4), and **zero** base-demo anchor replay in every arm.
- **Evaluation:** All 12 unscreened LIBERO-90 skills + Base-4 LIBERO-Goal on unseen virgin starts `[12, 13]` under **both** oracle routing and live `Qwen2.5-VL-7B` 16-skill routing (with full per-task routing accuracy logged). Explicitly records that Base-4 retention on `isolated_r8_matched` sets `state["on"] = {}` (unmodified base policy by architectural construction whenever routed to a base task).
- **Primary inference:** Exact 6-seed two-sided sign-flip permutation tests ($2^6 = 64$) and exact 12-task two-sided sign-flip permutation tests ($2^{12} = 4{,}096$) — zero parametric $t$-tests.

### PR74-D: Brand-New Fresh-Layout (`[10..19]`) Zero-Tuning SimplerEnv WidowX Audit
- **Novel evaluation split:** Brand-new `episode_id in [10..19]` across all 4 WidowX tasks (40 never-seen layouts, 100% disjoint from `[0..9]` used in PR54/PR70-D/PR72-D).
- **Zero tuning & zero detectors:** Pure single-VLM `convex_vlm_plus_ridge_10room.pt` at fixed $\tau = 0.50$ (fit solely on 10 LIBERO-90 rooms), zero-overlap prompt `SYS_PARSE_ZERO_OVERLAP`, strict pre-fault WidowX action-space clipping.
- **All 8 arms (including sweep-matched raw comparators and no-LLM):** `raw_pi0_prefault`, `no_llm__convex_fec`, `qwen35_9b__raw_5view`, `qwen35_9b__raw_5view_sweep`, `qwen35_9b__convex_fec`, `fastrua_9b__raw_5view`, `fastrua_9b__raw_5view_sweep`, `fastrua_9b__convex_fec`.
- **All 7 conditions:** `clean`, `absent` (16 distinct absent queries in fixed 20-skill menu), `diverse_refusal` (6 indirect templates), `scope`, `paraphrase`, `b3_slow` ($0.35\times$), `fast2x` ($2.0\times$).
- **Primary inference:** Exact 10-layout two-sided sign-flip permutation tests ($2^{10} = 1{,}024$) across all 8 endpoints, plus exact logging of unique simulations vs. `sim_memo` reuses.

---

## 3. Pre-Execution Amendment Log

- **Amendment #1 (Pre-Training, Zero PR74-C Model/Router/Rollout Outputs Written):** On initial execution of `rev_r74c.sbatch` (job `5496473_0`), `run_router_live()` raised `FileNotFoundError` resolving `Qwen/Qwen2.5-VL-7B-Instruct` via `_resolve_snap` because the offline cache stores that model at `QWEN_LOCAL_PATH` (`revival_r25_c_live_unmirrored.py`). Zero router predictions, zero training steps, zero checkpoints, and zero rollouts had been written (only the 32 initial RGB frames in `virgin_frames_manifest.json`). We replaced the 4-line local path lookup with `QWEN_LOCAL_PATH` (matching `revival_r72b_universal_rua_plugin.py`) without altering any prompt, hyperparameter, seed, or evaluation rule; updated SHA-256 of `experiments/revival_r74c_schedule_matched_continual.py`: `fb1227848cc0c3549f01135513b97ef57af820e0ec376381866437e05ebe844f` (committed & pushed before relaunching). All `rev_r74*.sbatch` files remain untouched at their locked pre-run SHA-256 hashes (queue/partition/QoS routing passed via SLURM CLI flags / `scontrol`).
- **Amendment #2 (Pre-Verifier-Score, Pre-Rollout API/Unpack Fixes in `r74a` and `r74d`; Zero Verifier Scores, FEC Gates, or Rollouts Written):** On initial execution of `rev_r74a.sbatch` (job `5496471`) and `rev_r74d.sbatch` (job `5496474`), both scripts completed Stage 1 (frame dumps) and Stage 2 (`parse__*.json` and `raw5v__*.json`) cleanly and then raised `AttributeError: 'tuple' object has no attribute 'strip'` at the very start of verifier scoring because `_jaccard_match()` returns `(best_skill, score)` rather than `str`. Zero verifier scores, zero FEC gates, and zero closed-loop rollouts existed on disk. Before relaunching, we fixed `_jaccard_match()` tuple unpacking (`cm, jac = _jaccard_match(...)` with `jac > 0.0`) in both scripts and aligned `run_rollouts()` in `revival_r74a_fresh_singlevlm_5rua.py` with the existing `_probe_axis_franka` / `_sweep_3axis_franka` 4-tuple return and persistent TCP socket `_rpc(pi_sock, ...)` schema from `revival_r72b_universal_rua_plugin.py` (without changing any prompt, threshold, seed, arm, or evaluation criterion). Updated pre-score / pre-rollout SHA-256 hashes (committed & pushed before relaunch):
  - `experiments/revival_r74a_fresh_singlevlm_5rua.py`: `4cfdc04e697fb19c2e3b0d93c76b32f735f1234712726ada464b414ee4eff664`
  - `experiments/revival_r74d_simpler_fresh10.py`: `2c328beeec565bb173af057c7c511ed99c8976584e4ac921d78da67ab63ac3ff`
