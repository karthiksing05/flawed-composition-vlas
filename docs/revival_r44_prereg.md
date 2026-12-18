# Pre-Registration Record: Round 44 (`PR44`: Action-Grounded Detachment — Can Cognitive Intelligence Achieve Embodied Grounding Without Action-Native Pretraining?)

- **Lock Status:** Locked in git prior to submitting any `PR44` SLURM GPU job (0 forward passes, 0 training steps, 0 rollouts executed prior to lock).
- **Target Venue:** ICML 2027 Main Conference Track (converting and expanding our controlled mechanistic dissection + Action-Grounded Detachment method).
- **Locked Artifact SHA-256 Digests:**
  - `experiments/revival_r44_a_embodied_vision_probes.py`: `1b8b664a43d0ba021a6bca7861c5bed2dc5da3c3785b6666c6e7cf9b5fbf5b1e`
  - `experiments/revival_r44_b_action_grounded_detachment.py`: `25a45957f00ddc6d0b7a5a6a7efc256c4c9e52fa75d194c1760cd52cf683559b`
  - `slurm/jobs/rev_r44_a.sbatch`: `57be01488fb627e5ba891ff1ac9774fbc052bfb3a691316a7ed04a0e917d332e`
  - `slurm/jobs/rev_r44_b_cal.sbatch`: `472602c651c1ca69ea5e2febb5f36a3a9240e5eb030db8b11f2285317ca22a6c`
  - `slurm/jobs/rev_r44_b_base.sbatch`: `13448a3c32f4a49a49f8a1afaab8bfe0c3aabb1460c9a51c25b5421d262ac42f`
  - `slurm/jobs/rev_r44_b_vlm.sbatch`: `6b3813cbb34b575b549d9f9a221fdd2f26f3a783598cdb3557193c8610fc1bc3`

---

## 1. Scientific Motivation & Agnostic Stance

Recent action-native frontier VLAs ($\pi_1$, Physical Intelligence 2026) motivate joint multimodal+action pretraining via two observations: (a) action-native vision encoders substantially outperform off-the-shelf VLMs on robot-manipulation visual readouts (gripper state, robot-scene depth, manipulable object segmentation), and (b) optimal high-level planning depends on what the robot's physical body and skills can actually execute.

This raises a central scientific question about how **cognitive intelligence interacts with multimodal grounding**:
> **Can we achieve action-grounded reasoning—embodied visual readouts, body-aware planning under embodiment shift, closed-loop mid-rollout error recovery, and zero-cost frontier VLM upgrades—without entangling high-level VLM weights in action-native joint training?**

We intentionally design `PR44` with **two-sided agnostic tests** alongside directional primaries so the evidence can genuinely catch *either* structured detachment *or* multimodal joint training off guard (e.g., if joint motor training outperforms a small detached encoder on physical readouts, or if mid-rollout symbolic replanning disrupts smooth continuous motor execution).

---

## 2. Part A (`PR44-A`, Family 53, $m=4$): Action-Grounded Visual Representation Probes vs. Cognitive Capacity

- **Dataset:** Exact dual-view LIBERO-Goal robot dataset (`libero_goal5_dualview_chunk8.npz`, 12,236 training frames + 1,250 strictly held-out validation episode frames).
- **Five Encoders (3 independent seeds `{11, 22, 33}`, identical 12,236-frame robot dataset & 1,500-step budget):**
  1. `frozen_qwen35_4b`: Frozen general-purpose VLM (`Qwen3.5-4B`, 4B params).
  2. `l1_frozen_merger_qwen35_4b`: Jointly motor-trained `Qwen3.5-4B` (LoRA $r=16$, `visual.merger` frozen, 1,500 steps, lr $3\times 10^{-4}$).
  3. `l1_unfrozen_merger_qwen35_4b`: Jointly motor-trained `Qwen3.5-4B` (LoRA $r=16$, `visual.merger` unfrozen, 1,500 steps, lr $3\times 10^{-4}$).
  4. `frozen_dinov2_small`: Untouched frozen `DINOv2-Small` (22M params, 0 robot steps) + 100% frozen `Qwen3.5-4B`.
  5. `bottom_action_dinov2_small`: Detached bottom-layer `DINOv2-Small` (22M params, **180× smaller** than 4B VLM) fine-tuned on the exact same 12,236 robot frames & 8-step 7-DoF action chunks (1,500 steps) + 100% frozen `Qwen3.5-4B`.
- **Frozen-Feature Linear Probes (neutral task-agnostic prompt, zero task-ID leakage; probe training fractions `10%`, `25%`, `100%` of `n=3,000` train frames; evaluated on all `1,250` held-out validation frames):**
  - (P1) Gripper State Classification (`(g0 - g1) < 0.055 m` binary accuracy + AUROC).
  - (P2) 3D End-Effector Position MAE (cm) & $R^2$ from RGB alone.
  - (P3) Manipulation Phase Classification (5-way temporal slot accuracy).
  - (P4) Next-Action 7-DoF Linear Decoding (L1 & $R^2$).
  - Simultaneous zero-mirror **`REL_680`** general cognitive capacity (CV, ZS, AUROC, YN mass).
- **Registered Hypotheses (Family 53, $m=4$, Holm-Bonferroni corrected):**
  - `H-R44A-1` [1-sided, frame McNemar + 3-seed paired $t$]: `bottom_action_dinov2_small` > `frozen_qwen35_4b` on Gripper State Accuracy.
  - `H-R44A-2` [1-sided, frame paired $t$ + 3-seed paired $t$]: `bottom_action_dinov2_small` < `frozen_qwen35_4b` on 3D EE Position MAE (cm).
  - `H-R44A-3` [2-sided, agnostic]: `bottom_action_dinov2_small` vs. `l1_unfrozen_merger_qwen35_4b` on Gripper State Accuracy & 3D EE MAE.
  - `H-R44A-4` [1-sided]: Detached (`bottom_action_dinov2_small` + frozen `Qwen3.5-4B`) > `l1_unfrozen_merger_qwen35_4b` on `REL_680` Zero-Shot Accuracy.

---

## 3. Parts B & C (`PR44-B/C`, Families 54 & 55, $m=4+4$): Live MuJoCo ① vs. ② vs. ③ Under Embodiment Shift, Mid-Rollout Recovery, and Zero-Cost VLM Scaling

- **Pinned Hardware & Seeds:** All live MuJoCo rollouts across all arms and all 3 VLM tiers are pinned to a single physical L40S host (`dynamics`) using 3 independent already-trained `PR43-A` seeds `{77, 88, 99}` on the 12 shared-room LIBERO-90 tasks.
- **Physical Embodiments (real MuJoCo actuator constraints; never mentioned in task language):**
  - `B0_standard`: Unmodified Franka Panda controller.
  - `B1_short_reach`: Hardware radial reach envelope ($R \le 0.24\text{ m}$ around `eef0`) + left-side stop ($\Delta y \le +0.12\text{ m}$).
  - `B2_weak_pinch`: Low-authority compliant gripper (capped closing command `0.35`, damped wrist roll `0.25x`, slow lift `0.20` when holding).
- **Non-Privileged Embodiment Contract $\mathcal{C}_\phi$ (Arm ③ ONLY; 0 VLM updates; 0 simulator oracle state):**
  - Calibrated strictly on disjoint calibration starts `inits[0..3]` (4 starts × 12 tasks = 48 eps/body/seed; zero overlap with held-out test starts `inits[20..22]`, `[25..27]`, `[30..32]`).
  - Feeds back calibrated Laplace-smoothed $\hat{p}_{\text{succ}}$, empirical reach-stop trigger rate, stall rate, and min gripper width.
- **Zero-Circularity Decision-Theoretic Evaluation (all raw rates reported strictly separately):**
  - Per-episode physical utility $U_{\text{ground}} \in \{+1\text{ solved},\; 0\text{ safe halt},\; -1\text{ actuated \& failed}\} = \mathrm{SR} - \mathrm{FailedActRate}$.
  - Bayes-optimal iff `ACT` when $p_{\text{succ}} > 0.50$; always-halt scores `0.0` (0% SR); never-halt scores $2\cdot\mathrm{SR} - 1$.
- **Closed-Loop Mid-Rollout Error Recovery (`B0_standard`, matched 400-step total cap):**
  - 108 natural episodes (12 tasks × 3 starts × 3 seeds) + 36 mid-episode target-deletion perturbations (`t=100` object removal across 6 tasks × 2 starts × 3 seeds).
  - At `t=180` (if unsolved), Arm ② sees RGB alone; Arm ③ sees RGB + non-privileged proprioceptive & visual-delta telemetry; both pick `{CONTINUE, REAPPROACH_RETRY, HALT}`.
- **Zero-Cost VLM Upgrade $3 \times 2$ Factorial (`PR44-C`):**
  - Freezes ALL motor skills (`l4_skills_r8`) and $\mathcal{C}_\phi$ (0 retraining) while swapping ONLY the frozen VLM across `{Qwen3.5-4B, Qwen2.5-VL-7B-Instruct, Qwen3.5-9B}` × `{Arm ② Open-Loop, Arm ③ Action-Grounded}`.
- **Registered Hypotheses:**
  - **Family 54 (`PR44-B` Grounding at 7B, $m=4$):**
    - `H-R44B-1` [1-sided paired Wilcoxon on $N=216$ shift eps]: Arm ③ (`grounded 7B`) > Arm ② (`open_loop 7B`) on Embodiment-Shift $U_{\text{ground}}$.
    - `H-R44B-2` [1-sided paired Wilcoxon on $N=216$ shift eps]: Arm ③ (`grounded 7B`) > Arm ① (`Joint-3x VLA`) on Embodiment-Shift $U_{\text{ground}}$.
    - `H-R44B-3` [2-sided exact McNemar on $N=108$ `B0_nat` eps, agnostic]: Arm ③ vs. Arm ② (`7B`) on natural 400-step live SR.
    - `H-R44B-4` [2-sided exact McNemar on $N=36$ `B0_pert` eps, agnostic]: Arm ③ vs. Arm ② (`7B`) on mid-episode deletion halt rate.
  - **Family 55 (`PR44-C` Zero-Cost VLM Scaling $3 \times 2$, $m=4$):**
    - `H-R44C-1` [1-sided paired Wilcoxon, $N=216$]: Grounded 4B (`Qwen3.5-4B` + $\mathcal{C}_\phi$) > Disembodied 9B (`Qwen3.5-9B` open-loop) on Embodiment-Shift $U_{\text{ground}}$.
    - `H-R44C-2` [1-sided paired Wilcoxon, $N=216$]: Grounded 4B > Open-Loop 4B on Embodiment-Shift $U_{\text{ground}}$.
    - `H-R44C-3` [1-sided paired Wilcoxon, $N=216$]: Grounded 9B > Open-Loop 9B on Embodiment-Shift $U_{\text{ground}}$.
    - `H-R44C-4` [2-sided paired Wilcoxon, $N=216$, agnostic]: Grounded 9B vs. Grounded 4B (measuring zero-cost 2.25× VLM scaling slope inside Arm ③).

---

## 4. Pre-Output Amendment Log

- **Pre-Output Dependency & Cast Fixes (`PR44-A`, 0 JSON results written prior):** Initial job `5136736_[0-2]` failed on `ModuleNotFoundError: No module named 'sklearn'`; rerun `5136903_[0-2]` raised `TypeError: _eval_qwen35_rel680() missing 1 required positional argument: 'items'`; rerun `5136935_0` ran encoders 1–4 and raised `TypeError: Got unsupported ScalarType BFloat16` on `p_v.cpu().numpy()` inside `bottom_action_dinov2_small` before writing any JSON (partial `bottom_dinov2_s11.pt` deleted prior to clean rerun). Added `.float()` cast before `.cpu().numpy()` (zero change to dataset, models, training, or hypotheses). Final amended SHA-256 of `experiments/revival_r44_a_embodied_vision_probes.py`: `0974588686fc38f0a9a089eb929988abbabf541f0c3c780cdfb90abce6b9bb2b`.
- **Host Pinning Note (`PR44-B/C`):** Because `dynamics` was fully allocated at launch time, all `PR44-B/C` jobs were redirected via `scontrol` to the single 8×L40S physical host `bishop` (preserving 100% single-host pinning across all arms). Task `5136737_0` landed on a transient bad CUDA slot (`No CUDA GPUs`) and was cancelled and resubmitted on `bishop`; all three disjoint calibration files (`cal_s77.json`, `cal_s88.json`, `cal_s99.json`) completed cleanly with zero errors.
- **Pre-Eval MuJoCo Body-Name Fix (`PR44-B`, 0 eval JSONs written prior):** Initial baseline eval `5136738_[0-2]` raised `ValueError: No "joint" with name white_yellow_mug_1_joint0` on `tid=72` (`B0_pert`) before writing any eval JSON (`cal_s77/88/99.json` never access `PERTURB_6_BODY`). Corrected `PERTURB_6_BODY` to match the official LIBERO-90 `SKILL_MANIFEST_12` target bodies (`26 -> wine_bottle_1`, `56 -> butter_1`, `72 -> porcelain_mug_1`); cancelled early `5136739` prior to any output.
- **Offline `Qwen2.5-VL-7B` Venv Compatibility Fix (`PR44-B`, 0 `qwen25_7b` results written prior):** `transformers 5.27.1` (`qwen35` venv) attempts an online `liger-kernels` lookup when loading `Qwen2.5-VL-7B` offline (`5137327_3/4`). Routed `qwen25_7b` serving to the `smolvla` venv (`transformers 4.57.1`, identical to `PR43-B`) with `torch_dtype=torch.bfloat16` inside `if kind == "qwen25":` only (zero change to `qwen35_4b`/`qwen35_9b`, prompts, physics, or metrics). Final amended SHA-256: `revival_r44_b_action_grounded_detachment.py` = `7c129fe2fe771fac922341bb107861134bbfe94f64080d338d98c78d21bd7d95`, `rev_r44_b_vlm.sbatch` = `11fa76de72773359fb019c285fab3c2a768e696c496188b8515577cb95babc20`.

