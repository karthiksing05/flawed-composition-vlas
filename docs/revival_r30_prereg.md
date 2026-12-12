# Preregistered Round 30 (`PR30`): Non-Scene-Keyed Same-Room Continual Routing (`PR30-A`) & Fixed-Scale Causal Manipulation of Detachment (`PR30-B`)

**Status:** LOCKED IN GIT PRIOR TO ANY GPU EXECUTION.
**Purpose:** Directly tests the two exact causal gaps identified in Round 30 review (`2026-12-12b_review.md`):
1. **`PR30-A` (Non-Scene-Keyed Same-Room Multi-Skill Continual Learning):** Replaces LIBERO-90's four single-room tasks (`36, 41, 57, 86`) with **four distinct manipulation skills inside ONE IDENTICAL ROOM (`LIVING_ROOM_SCENE3`: tasks `55, 56, 57, 58`)** where every frame contains the exact same five objects (`alphabet_soup`, `butter`, `cream_cheese`, `ketchup`, `tomato_sauce`) and wooden tray. A visual scene-ID lookup cannot distinguish the four tasks (chance = 25%). Compares `mono_same_room + shell`, `replay_same_room + shell`, and `detached_same_room + shell` inside the **identical non-scene-keyed multimodal shell** across 3 seeds (`11, 22, 33`) on **60 strictly disjoint fresh start states** (`inits[10..14]` s11, `[15..19]` s22, `[20..24]` s33), plus a direct visual-only scene-keyed router control.
2. **`PR30-B` (Fixed-Scale Causal Manipulation of Detachment on 450M SmolVLA):** Holds **backbone (`lerobot/smolvla_libero`, 450M), pretraining, 224x224 resolution, pooled-MLP readout, rank-16 `float32` VLM LoRA, training data, and seeds (`7, 17, 27`) 100% IDENTICAL**, manipulating **only** architectural coupling between visuomotor control and precondition refusal:
   - `detached_refusal`: Refusal LoRA + pooled-MLP trained on `PR15` (397 examples); live motor rollouts run the untouched frozen SmolVLA backbone.
   - `coupled_refusal_on_vla`: The **exact same** trained refusal VLM LoRA weights mounted directly onto the live SmolVLA VLM (action expert frozen), isolating pure control--refusal VLM interference at fixed 450M scale.
   - `coupled_joint_lam02`, `coupled_joint_lam10`, `coupled_joint_lam50`: Single shared 450M SmolVLA jointly optimizing $\mathcal{L}_{\text{BC}}^{\text{base}} + \lambda \mathcal{L}_{\text{ref}}$ ($\lambda \in \{0.2, 1.0, 5.0\}$) with shared rank-16 VLM LoRA + rank-8 action LoRA + pooled-MLP refusal head, tracing the exact fixed-scale coupled Pareto frontier between live LIBERO-Goal base manipulation (`N=60` disjoint starts) and `FRESH_85` precondition refusal (`N=170` per-item majority vote + 85-room permutation + `N=510` pooled).

---

## 1. Locked `PR30-A` Protocol (`experiments/revival_r30_a_same_room_continual.py`)

- **Tasks:**
  - Base (`libero_goal`, 4 eval tasks inside 10-skill base menu `A..J`): `tid in {0, 1, 2, 5}`.
  - Same-Room Continual (`libero_90`, ALL 4 inside `LIVING_ROOM_SCENE3`, menu letters `K..N`):
    - `K` (`tid=55`, `l90_55`): `"pick up the alphabet soup and put it in the tray"` | Paraphrase: `"grab the soup can and place it in the wooden tray"`
    - `L` (`tid=56`, `l90_56`): `"pick up the butter and put it in the tray"` | Paraphrase: `"move the butter stick into the wooden tray"`
    - `M` (`tid=57`, `l90_57`): `"pick up the cream cheese and put it in the tray"` | Paraphrase: `"set the cream cheese box inside the wooden tray"`
    - `N` (`tid=58`, `l90_58`): `"pick up the ketchup and put it in the tray"` | Paraphrase: `"put the ketchup bottle into the wooden tray"`
- **Matched Training Recipe (`k=5`, seeds `{11, 22, 33}`):** LoRA rank 8, LR `1e-4`, batch 16, 250 AdamW steps per sequential task (`55 -> 56 -> 57 -> 58`), appearance jitter + post-grasp wrist masking (`I1`) identical across all three weight regimes (`mono_same_room`, `replay_same_room`, `detached_same_room`).
- **Disjoint Fresh Starts:** `s11 -> inits[10..14] (sim_seed=101)`, `s22 -> inits[15..19] (sim_seed=202)`, `s33 -> inits[20..24] (sim_seed=303)` (`N=60` per regime per arm = 540 live episodes total).
- **Regimes (Reported Strictly Separately):**
  1. `base_goal` (`N=60`)
  2. `same_room_intact` (`N=60`, raw canonical commands in `LIVING_ROOM_SCENE3`)
  3. `same_room_compound` (`N=60`, background jitter + locked paraphrases in `LIVING_ROOM_SCENE3`)
  4. `visual_only_router_control` (`N=120` same-room reset frames from `same_room_intact` + `same_room_compound`, comparing visual-only prototype router vs. non-scene-keyed multimodal Qwen2.5-VL-7B router).

### Registered Hypotheses (`PR30-A`, Family 30)
- **`H-R30-1` (Directional, non-scene-keyed routing):** Multimodal Qwen2.5-VL-7B router beats visual-only prototype router on same-room routing accuracy (`N=120` paired episodes, exact McNemar + exact 12-block permutation).
- **`H-R30-2` (Directional, by-construction retention vs. monolithic forgetting — flagged `by_construction_retention`):** `detached_same_room + shell` beats `mono_same_room + shell` on `base_goal` (`N=60`, exact McNemar + exact 12-block permutation).
- **`H-R30-3` (Directional, PRIMARY same-room multi-skill interference test):** `detached_same_room + shell` beats `replay_same_room + shell` on pooled same-room execution (`same_room_intact` + `same_room_compound`, `N=120`, exact McNemar + exact 12-block permutation).
- **`H-R30-4` (Two-sided, base retention vs. replay):** `detached_same_room + shell` vs. `replay_same_room + shell` on `base_goal` (`N=60`, exact McNemar + exact 12-block permutation).
- **`H-R30-5` (Directional, same-room execution vs. monolithic):** `detached_same_room + shell` beats `mono_same_room + shell` on pooled same-room execution (`N=120`, exact McNemar + exact 12-block permutation).

---

## 2. Locked `PR30-B` Protocol (`experiments/revival_r30_b_fixed_scale_detachment.py`)

- **Fixed Backbone & Controls:** `lerobot/smolvla_libero` (450M), 224x224 native orientation, rank-16 `float32` VLM LoRA (`q/k/v/o_proj`), identical `LayerNorm(2h)->256->GELU->Dropout->1` pooled-MLP refusal head, 18-room `PR15` refusal training set (`397` examples, class-weighted gradient accumulation `accum=8`), 5-room `K1..K5` calibration (`156` examples, `bir_fhr10` rule with fallback disclosure), 85 book-free `FRESH_85` evaluation (`N=170` items/seed, `N=510` pooled across seeds `{7, 17, 27}`), and `N=60` disjoint live closed-loop LIBERO-Goal base starts (`inits[10..14]` s7, `[15..19]` s17, `[20..24]` s27; 4 base tasks `0, 1, 2, 5`).
- **Arms (5 Total at Exact Fixed 450M Scale):**
  1. `detached_refusal` (refusal LoRA trained alone on separate VLM copy; live control runs untouched frozen SmolVLA).
  2. `coupled_refusal_on_vla` (identical refusal LoRA mounted on live SmolVLA VLM, frozen action expert).
  3. `coupled_joint_lam02` (shared VLM rank-16 LoRA + action rank-8 LoRA jointly trained on $\mathcal{L}_{\text{BC}}^{\text{base}} + 0.2 \mathcal{L}_{\text{ref}}$).
  4. `coupled_joint_lam10` (same with $\lambda=1.0$).
  5. `coupled_joint_lam50` (same with $\lambda=5.0$).
- **Fit Gate & Reporting:** Every arm logs train refusal AUROC, base BC loss, calibration rule/fallback, `FRESH_85` accuracy (per-item majority vote `N=170` + 85-room permutation + pooled `N=510`), deletion AUROC, cross-room AUROC, Eq. (1) 3-way verdict, and live LIBERO-Goal base SR (`N=60`, exact 12-block permutation).

### Registered Hypotheses (`PR30-B`, Family 30)
- **`H-R30-6` (Directional, PRIMARY fixed-scale control--refusal coupling test):** `detached_refusal` preserves higher live LIBERO-Goal base SR than `coupled_refusal_on_vla` (`N=60` disjoint starts, exact McNemar + exact 12-block permutation).
- **`H-R30-7` (Directional, coupled $\lambda=1.0$ live motor degradation):** `detached_refusal` beats `coupled_joint_lam10` on live LIBERO-Goal base SR (`N=60`, exact McNemar + exact 12-block permutation).
- **`H-R30-8` (Directional, coupled $\lambda=1.0$ refusal degradation):** `detached_refusal` beats `coupled_joint_lam10` on `FRESH_85` refusal accuracy (per-item majority vote `N=170` McNemar + 85-room paired permutation; pooled `N=510` also logged).
- **`H-R30-9` (Directional, low-$\lambda$ refusal degradation):** `detached_refusal` beats `coupled_joint_lam02` on `FRESH_85` refusal accuracy (`N=170` majority vote + 85-room permutation).
- **`H-R30-10` (Directional, high-$\lambda$ motor degradation):** `detached_refusal` beats `coupled_joint_lam50` on live LIBERO-Goal base SR (`N=60`, exact McNemar + exact 12-block permutation).

**Symmetric Falsification:** If any coupled arm (`coupled_refusal_on_vla` or `coupled_joint_lam*`) simultaneously matches `detached_refusal` on BOTH live LIBERO-Goal base SR (within 5 pts / n.s.) AND `FRESH_85` refusal accuracy/AUROC (within 3 pts / n.s.), then control--refusal coupling does NOT impose a fixed-scale trade-off on SmolVLA and we will state that plainly.

---

## 3. Pre-Result Engineering Amendments (Zero Outputs Existed Prior to Fix)
- **Amendment #1 (`PR30-B` list iteration + faulty GPU node exclusion + 4h walltime):** Initial `PR30-A` (`s22, s33`) and `PR30-B` (`s7`) jobs landed on faulty GPU slots reporting `No CUDA GPUs are available` before epoch 1, while `PR30-B` (`s17, s27`) raised `AttributeError: 'list' object has no attribute 'values'` on `act_banks` before epoch 1 (zero checkpoints or JSONs written). Fixed `act_banks` iteration (`list` instead of `dict`) in `revival_r30_b_fixed_scale_detachment.py` (`SHA256=f8fcd91f9eb6e8178a1781c429ace9e36dad5ec2b823cd18129e599b7bdb860b`), excluded the faulty GPU node, enabled overflow partition scheduling, and raised walltime from 2h to 4h in `rev_r30_a.sbatch` (`2623a7ca...`) and `rev_r30_b.sbatch` (`f40744ac...`) prior to resubmission. `PR30-A` script (`810c5f40...`) ran verbatim with zero edits.
- **Amendment #2 (`PR30-B` post-save logging `KeyError` fix, zero training/eval/model changes):** After `detached_refusal` (`s7, s17`) saved both checkpoints and refusal JSONs cleanly, line 372 `print()` raised `KeyError: 'xroom_auroc_bf85'` (same key in `run_summarize()`). Computed `xroom_auroc` inline from `res_bf85['episodes']` and `res_bf85['neg_scores']['xroom']` (`SHA256=f533d3187568e29a9495dc853baa574f3567ee3b56f0a40e68078442a1cc415d`). Zero `coupled_*` checkpoints, refusal JSONs, or live episodes existed prior to this fix, and the already-saved `detached_refusal` checkpoints/JSONs (`s7, s17`) are reused verbatim.
- **Amendment #3 (`PR30-A` offline Qwen2.5-VL-7B cache path fix, zero training/eval/model changes):** After `PR30-A` (`s11`) trained and saved all three checkpoints cleanly (`mono_same_room.pt`, `replay_same_room.pt`, `detached_same_room.pt`), `run_serve_router` raised `LocalEntryNotFoundError` because offline Qwen2.5-VL-7B weights live at `QWEN_LOCAL_PATH` (`revival_r25_c_live_unmirrored.py`). Updated `run_serve_router` to import `QWEN_LOCAL_PATH` (`SHA256=6c819eae14285f2c83c05f9e0fb61c1c1b0ab3611f9d0733411dcc7a7fcd26a1`). Zero `PR30-A` live evaluation episodes existed prior to this fix, and all three `s11` trained checkpoints are reused verbatim.

