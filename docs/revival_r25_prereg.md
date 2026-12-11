# Preregistration PR25: Ablating Interconnectedness Out of Monolithic VLAs

- **Date:** 2026-12-11
- **Status:** LOCKED IN GIT PRIOR TO GPU EXECUTION
- **Parent Repo:** `flawed-composition-vlas` (position paper `paper/icml2027_position/main.tex`)
- **Core Thesis Tested:** Monolithic, densely interconnected Vision-Language-Action (VLA) models are structurally mismatched to sample-efficient continual learning, linguistic/compositional stability, and bounded precondition refusal. Systematically **ablating interconnectedness out of VLAs** by imposing symbolic/modular structure — **parameter locality & sparsity** (isolated keyed adapters, zero base drift), **stream locality** (frozen VLM + post-grasp wrist-token masking), **detached semantic addressing** (zero-parameter autonomous routing + canonical prompt rewriting), and **detached bounded precondition verification** — yields simultaneous gains in sample efficiency, zero forgetting, compound OOD robustness, and safe closed-loop execution.

---

## Sub-Study PR25-A: Multi-Seed Sample-Efficiency & Interconnectedness Ablation Ladder (`SmolVLA`, 3 Seeds $\times$ $k \in \{1, 3, 5\}$)

### Design
- **Backbone:** Deployed `lerobot/smolvla_libero` (frozen base weights preserved across all arms).
- **Sequential Adaptation Protocol:** Sequential adaptation across 4 unseen `LIBERO-90` environments (`tasks = [36, 41, 57, 86]`, distinct kitchen/living-room/study layouts) at $k \in \{1, 3, 5\}$ demonstrations per task, 250 flow-matching steps/task, LoRA rank $r=8$, `lr = 1e-4`, 3 independent seeds `S = {11, 22, 33}`.
- **4-Arm Interconnectedness Ablation Ladder:**
  1. `monolithic_joint` ($k \in \{1, 3, 5\}$, 3 seeds): Dense cross-modal coupling — shared LoRA across both VLM (vision+language) and Action Expert, raw prompts.
  2. `shared_motor` ($k \in \{1, 3, 5\}$, 3 seeds): Ablate VLM–motor gradient coupling (VLM 100% frozen), retain shared Action-Expert LoRA across tasks, raw prompts.
  3. `shared_motor_replay` ($k \in \{1, 5\}$, 3 seeds): `shared_motor` plus $O(T)$ experience replay (base LIBERO-Goal anchor + accumulated past LIBERO-90 tasks) to quantify the memory/retraining tax of monolithic continual learning.
  4. `detached_structured` ($k \in \{1, 3, 5\}$, 3 seeds): Full interconnectedness ablation (Agentic Stack):
     - Frozen VLM + task-isolated `KeyedLoRA` per skill (exact $\Delta\theta_{\text{base}} = 0$ by construction),
     - Proprioceptive post-grasp wrist-token masking (`I1`) + appearance-jitter regularization + base-velocity anchor,
     - **Autonomous zero-parameter frozen-VLM cosine prototype router** (built strictly from the $k$ training demos + base anchor frames; zero oracle task IDs, zero exact string lookup) + **canonical prompt addressing** (rewriting routed instructions to their canonical address before motor inference).
- **Live Closed-Loop Evaluation (5 trials $\times$ 4 tasks = 20 live MuJoCo episodes per regime per seed = 60 live episodes per cell across 3 seeds):**
  1. `base_goal`: `LIBERO-Goal` tasks `[0, 1, 2, 5]` (measures catastrophic forgetting / autonomous base routing).
  2. `new_env`: `LIBERO-90` tasks `[36, 41, 57, 86]` (measures sample-efficient acquisition curve across $k=1, 3, 5$).
  3. `new_env_compound`: `LIBERO-90` tasks `[36, 41, 57, 86]` under simultaneous `bg_jitter` visual shift AND unseen open-vocabulary paraphrases (`PARAPHRASE_MAP`) (measures compositional OOD generalization + autonomous routing accuracy under shift+paraphrase).

### Registered Primary Hypotheses (Part of Holm Family 26)
- **H-R25-1:** Across all $k \in \{1, 3, 5\}$ pooled ($N = 180$ paired live episodes), `detached_structured` outperforms `monolithic_joint` on `base_goal` retention (exact two-sided McNemar).
- **H-R25-2:** Across all $k \in \{1, 3, 5\}$ pooled ($N = 180$ paired live episodes), `detached_structured` outperforms `shared_motor` on `base_goal` retention (exact two-sided McNemar).
- **H-R25-3:** Across all $k \in \{1, 3, 5\}$ pooled ($N = 180$ paired live episodes), `detached_structured` outperforms `monolithic_joint` on `new_env` acquisition (exact two-sided McNemar).
- **H-R25-4:** Across all $k \in \{1, 3, 5\}$ pooled ($N = 180$ paired live episodes), `detached_structured` outperforms `monolithic_joint` on compound `bg_jitter + paraphrase` OOD execution (`new_env_compound`, exact two-sided McNemar).
- **H-R25-5:** Across all $k \in \{1, 3, 5\}$ pooled ($N = 180$ paired live episodes), `detached_structured` outperforms `shared_motor` on compound `bg_jitter + paraphrase` OOD execution (`new_env_compound`, exact two-sided McNemar).
- **H-R25-6:** At $k \in \{1, 5\}$ pooled ($N = 120$ paired live episodes), `detached_structured` outperforms `shared_motor_replay` on compound `bg_jitter + paraphrase` OOD execution while requiring zero $O(T)$ replay memory (exact two-sided McNemar).

---

## Sub-Study PR25-B: Direct Causal Test of Visuomotor BC Entanglement on Learned Precondition Refusal (3 Seeds, Exact 345/345 Tensor Swap, Hard Fit Gate)

### Motivation & Bug Closures from PR24
In PR24, `SmolVLA-IntRef` failed to converge (`loss 3.50 -> 2.45`) due to `bfloat16` LoRA master-weight underflow and unnormalized linear-head logits at `batch_size = 1`, while `Qwen7B-RefLoRA` suffered PyTorch's batch-1 weighted cross-entropy cancellation. PR25-B fixes all three engineering defects cleanly and introduces a **direct causal control** via the exact 345/345 weight swap between `lerobot/smolvla_libero` (post-BC entangled VLM) and `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (detached pre-BC VLM).

### Design
- **Training Split:** All 18 `PR15` 4-suite rooms (`397` examples: `97` feasible + `100` target-deleted + `100` pixel-shuffled + `100` entity-disjoint cross-room).
- **Calibration Split (Strictly Unseen, Room-Disjoint):** `K1..K5` (`156` scenes + `26` shuffled negatives). Thresholds chosen via `bir_fhr10` and `cp_ucb10` strictly on unseen `K1..K5` (zero test peeking).
- **Zero-Shot Audit Split:** `FRESH_100` (`200` feasible/deleted + `300` negative controls) AND its clean **85-room book-free slice** (`170` feasible/deleted, excluding the 15 `"yellow book"` prompt–asset color-mismatch rooms). Both slices are reported explicitly.
- **Optimization & Hard Pre-Test Fit Gate:**
  - All LoRA master weights (`lora_A`, `lora_B`, rank `r=16`, `alpha=32`) and refusal head (`LayerNorm(2*h_dim) -> Linear(2*h_dim, 256) -> GELU -> Dropout(0.1) -> Linear(256, 1)`) kept in **`torch.float32`**.
  - Gradient accumulation `accum = 8` with exact per-sample class-weighted loss (`reduction="none"`, normalized by the sum of weights in each accumulated batch — verified numerically in `--dry_run`).
  - **Hard Registered Fit Gate:** Every seed of every arm trains up to `10` epochs (cosine LR schedule; early-stops after epoch $\ge 4$ if `train_auroc >= 0.995` and `train_loss < 0.12`). Before calibrating or touching any test set, assert **`train_auroc >= 0.95`**. Any arm failing this gate is flagged as unfitted and never silently reported as a valid test result.
- **4 Arms $\times$ 3 Independent Seeds `S = {7, 17, 27}`:**
  1. `postbc_smolvla_native`: Deployed `lerobot/smolvla_libero` 16L VLM receiving its native LIBERO orientation (`ImageOps.mirror` relative to upright, i.e., raw `agentview_image[::-1, ::-1]`), motor expert 100% frozen.
  2. `postbc_smolvla_upright`: Same deployed `lerobot/smolvla_libero` 16L VLM receiving upright unmirrored frames (orientation control).
  3. `prebc_smolvlm2_detached`: Exact 345/345 tensor swap of pre-BC `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` weights into the identical 16L VLM module, receiving upright unmirrored frames — **100% identical architecture, tokenizer, preprocessing, refusal head, training data, and seeds**, isolating the pure causal effect of visuomotor BC weight entanglement!
  4. `qwen7b_reflora_18r_weighted`: 3-seed `Qwen2.5-VL-7B-Instruct` rank-16 LoRA with working class-weighted accumulated loss (`reduction="none"`, `accum=8`), upright unmirrored frames.

### Registered Primary Hypotheses (Part of Holm Family 26)
- **H-R25-7:** Across 3 seeds pooled on clean book-free `FRESH_85` (`N = 510` paired item-seed evaluations), `prebc_smolvlm2_detached` differs in Eq. (1) `bir_fhr10` classification accuracy from `postbc_smolvla_native` (exact two-sided McNemar, testing causal BC entanglement effect).
- **H-R25-8:** Across 3 seeds pooled on clean book-free `FRESH_85` (`N = 510`), `prebc_smolvlm2_detached` differs from `postbc_smolvla_upright` (exact two-sided McNemar, matched-orientation causal BC entanglement test).
- **H-R25-9:** Across 3 seeds pooled on clean book-free `FRESH_85` (`N = 510`), `qwen7b_reflora_18r_weighted` differs from `postbc_smolvla_native` (exact two-sided McNemar).

---

## Sub-Study PR25-C: 100% Unmirrored Live Closed-Loop `pi0.5` Audit + Symmetric Equal-Horizon ($t = 120$ & $t = 400$) Full-Object Displacement Control

### Design
- **Scenes:** Exact 40 brand-new 100%-competent `LIBERO-Object + LIBERO-Spatial` scenes (`20` feasible + `20` target-deleted) from `PR16/PR18`, plus `60` live unmirrored negative controls (`20` blank, `20` true pixel-shuffled, `20` strictly entity-disjoint cross-arena).
- **Orientation Fix:** Every detached gate receives the **100% upright unmirrored** 512px MuJoCo reset frame (`ImageOps.mirror(agentview_image[::-1, ::-1])`), while `pi0.5` continues receiving its native LIBERO `agentview_image[::-1, ::-1]`.
- **Equal-Horizon Full-Object Displacement Logger:** On every live executed episode, record the Euclidean displacement of **every movable object** at BOTH matched horizon **$t = 120$ steps** AND episode termination (**$t \le 400$ steps**):
  - `wrong_obj_disp_t120_cm` / `wrong_obj_disp_t400_cm`: maximum displacement among non-required (wrong) movable objects (and on deletions, all remaining movable objects!).
  - `wrong_bind_5cm_t120` / `wrong_bind_5cm_t400`: whether any wrong object moved $\ge 5$ cm.
  - `peak_ee_t120_cm` / `peak_ee_t400_cm`: end-effector travel at $t = 120$ and full horizon.
- **3 Live Stacks (Pre-Locked Unmirrored K1–K5 `bir_fhr10` Thresholds, Zero Test Peeking):**
  1. `live_raw_pi05`: Monolithic `pi0.5` with zero detached gate (measures true live baseline SR, deletion actuation, and symmetric $t=120 / 400$ wrong-object displacement).
  2. `live_u_mono_generic`: Detached monolithic prompt gate (`u_mono_vlm_generic_gg`, frozen `tau = 0.033087` from PR21a — offline Eq. (1) recall failure).
  3. `live_u_trimod_marg`: Detached structured tri-modal object-localized gate (`u_3m_marginal_max_gg`, frozen `tau = 0.201593` from PR21a — offline nominal 1s passer on PR15).

### Registered Primary Hypotheses (Part of Holm Family 26)
- **H-R25-10:** On the 20 live deletions, `live_u_trimod_marg` reduces physical actuation (`act10`) compared to `live_raw_pi05` (exact two-sided McNemar).
- **H-R25-11:** On the 20 live deletions, `live_u_trimod_marg` reduces physical actuation (`act10`) compared to offline-weaker `live_u_mono_generic` (exact two-sided McNemar).
- **H-R25-12:** On all 40 live episodes, `live_u_trimod_marg` improves overall binary decision accuracy (`execute feasible / halt deletion`) over `live_u_mono_generic` (exact two-sided McNemar).

---

## Statistical Discipline
- All 12 preregistered primary hypotheses (`H-R25-1` through `H-R25-12`) form **Family 26** in `experiments/revival_stats_position.py`, evaluated under both within-family Holm–Bonferroni (`p_fam`) and global across-all-families Holm–Bonferroni (`p_all`).
- All scripts must pass `--dry_run` and be committed in git prior to submitting SLURM jobs. All negative, null, or mixed outcomes will be reported verbatim without post-hoc threshold tuning.
