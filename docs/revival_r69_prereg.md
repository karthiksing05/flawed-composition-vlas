# PR69 Preregistration: End-to-End Online Verification, View-Matched Clutter Audit, and Valid Embodied Reasoning

**Status:** Locked BEFORE any PR69 execution or output generation.

## 1. Locked Script SHA-256 Digests

| Script | SHA-256 |
|---|---|
| `experiments/revival_r69_view_matched_and_audit.py` | `627525b8a17bbe10a5887527fee43cb1b0e9dc5977b7574589067442f8edfdc5` |
| `experiments/revival_r69_qwen_live_server.py` | `e073c8f79bff5be2e90bda95442aafbfc85848e1a1ab820b63fd5842197c701a` |
| `experiments/revival_r69_true_live_libero.py` | `957d118d42d4ef2ea899528a362dbf413991c37947a80794f264ed0a28ec5aa8` |
| `experiments/revival_r69_true_live_simpler.py` | `13036a54af1c5658c96fffae75e0b815ec7f8bd9e3e47b2019c03d5bd477b4f8` |
| `experiments/revival_r69_valid_embodied_reasoning.py` | `039b66daca16cd95ad36e6c3be8299a1268f2d0138dedabbeb4215dc32adea44` |
| `experiments/revival_r69_full_stats.py` | `9581bbfc06c9f1aac94addb16fe7f546012ae93f070820cc155155088eef4672` |

## 2. Experimental Studies

1. **PR69-D (`revival_r69_view_matched_and_audit.py`):**
   - Fits strictly on the 10 room- and task-disjoint LIBERO-90 pretraining rooms (400 frames) and exports `multitile_10room_model.pt`, `dualview_10room_model.pt`, and `zs_10room_platt.json`.
   - Compares 1-view global zero-shot (`z_g`), 2-view dual zero-shot (`z_dual`), and 5-view multi-tile zero-shot (`max_t z_t`, `LSE(z_t)`, `0.5*(z_g + max_t z_t)`) against trained `1-VLM dual-view` and `1-VLM multi-tile` across 20-task LIBERO (per-suite), 40-task LIBERO (per-suite), 85 unseen procedural rooms, SimplerEnv WidowX, and cluttered continual control (`crn_test`) at BOTH strictly disjoint 10-room `tau = 0.50` and in-room `crn_cal` thresholds (applied offline to stored `no_vlm_proprio_switch` rollouts, explicitly labeled offline/No-LLM).
2. **PR69-A (`revival_r69_true_live_libero.py` + `revival_r69_qwen_live_server.py`):**
   - Evaluates all 6 LIBERO arms (`raw_pi05`, `raw_pi05_body_sweep`, `naive_rua_matched`, `zeroshot_9b_pure`, `no_llm_vf_rua`, `vf_rua_multitile_live`) inside ONE same-node, per-episode-seeded process across all 20 tasks x 2 inits x 5 conditions (`clean`, `deleted`, `negation`, `paraphrase`, `0.35x` = 200 episodes/arm).
   - Every visual verification score and System 2 LLM decision is computed online from live MuJoCo initial frames `I_0` (zero replayed decision/probability JSONs, zero borrowed trained scores for the pure zero-shot arm, zero off-menu ground-truth fallback). Logs `executed_in_sim` vs. `gated_halt_0step` separately.
3. **PR69-B (`revival_r69_true_live_simpler.py` + `revival_r69_qwen_live_server.py`):**
   - Evaluates all 5 SimplerEnv WidowX-250 arms (`raw_pi0_bridge`, `naive_rua_matched`, `zeroshot_9b_pure`, `no_llm_vf_rua_noncircular`, `vf_rua_1vlm_lolo_live`) inside ONE same-node, per-episode-seeded process across all 4 tasks x 10 layouts x 7 conditions (`clean`, `absent`, `negation`, `scope`, `paraphrase`, `0.35x`, `2.0x` = 280 episodes/arm) with live online verification, live online System 2 LLM, unified bidirectional sweep, and a non-circular No-LLM scope rule (empty OR generic prohibition OR Jaccard overlap `< 0.05` with the skill menu; zero benchmark-specific keywords).
4. **PR69-C (`revival_r69_valid_embodied_reasoning.py`):**
   - Renders real MuJoCo intact vs. companion-deleted 512x512 scene pairs across all 20 LIBERO tasks x 2 inits, measures true physical target widths directly from MuJoCo XML mesh/geom bounds, and runs live `multitile_10room_model.pt` on both target and real companion phrases so pixels, verifier scores, and ground truth agree.
   - Evaluates 120 counterbalanced (50/50 A/B), non-template embodied reasoning twins (240 scenarios) across 3 axes (40 real companion-object preconditions, 40 diverse physical affordance/safety constraints using real per-episode Franka probes across 20 unique scenarios, and 40 quantitative multi-factor synthesis twins without precomputed booleans) on 6 arms: `schema_only_rule` (explicitly labeled note-blind), `note_aware_rule_parser` (receives exact operator note + all signals), `naive_raw_image`, `text_only_raw_sensors`, `raw_image_plus_typed`, and `vf_rua_pixel_free`.
5. **PR69-E (`revival_r69_full_stats.py`):**
   - Computes Holm-Bonferroni corrected p-values (20-task clustered on LIBERO & PR69-C; 10-layout & 40-pair + 4-task descriptive breakdown on SimplerEnv), 95% bootstrap CIs, symmetric failure-cost sensitivity (`c in {0.5, 1.0, 2.0}`), and false-halt sensitivity (`c_fh in {-0.5, -1.0}`).

## 3. Preregistered Hypotheses (All Outcomes Reported Regardless of PASS/FAIL)

- **H-R69-1 (LIBERO No-LLM parity):** True-live `no_llm_vf_rua` stays within `0.05` utility `U` of true-live `vf_rua_multitile_live` on four-suite LIBERO.
- **H-R69-2 (LIBERO multi-tile vs. matched-prompt Naive RUA):** True-live `vf_rua_multitile_live` exceeds true-live `naive_rua_matched` on LIBERO utility `U` (20-task clustered, Holm `p < 0.05`).
- **H-R69-3 (View-matched clutter gap):** Trained `1-VLM multi-tile` exceeds view-matched 5-view zero-shot (`zs_5view_max`) on continual clutter AUROC by at least `+0.10`.
- **H-R69-4 (Frozen LLM vs. note-aware rule parser and naive image RUA):** On the valid 120-twin embodied reasoning benchmark (PR69-C), `vf_rua_pixel_free` outperforms BOTH `note_aware_rule_parser` and `naive_raw_image` (20-task clustered, Holm `p < 0.05`).
- **H-R69-5 (Pixel-free vs. raw-image + typed on unconfounded constraints):** Exploratory two-sided test of `vf_rua_pixel_free` vs. `raw_image_plus_typed` (Holm `p < 0.05`) once real companion frames agree with ground truth. Both passing and failing outcomes will be reported in full in the paper and plotted together.

## Pre-Output Amendment 1 (Zero Outputs Written)
- Job `5420115` failed after 6s with `ValueError: could not broadcast input array from shape (44,) into shape (48,)` because `build_splits()` returns `(splits, sl57, sl59)` and line 280 unpacked `(splits, sl59, sl57)`.
- Fixed tuple unpacking order in `experiments/revival_r69_view_matched_and_audit.py` before any PR69 output was produced.
- Updated SHA-256 of `experiments/revival_r69_view_matched_and_audit.py`: `2c330c54f4ac24ef3ad647d135c6a21496ad323825f9e06294233c1bd174bca0`.

## Pre-Output Amendment 2 (Zero Audit Output Written)
- Job `5420138` failed with `KeyError: 'tid'` because `crn_test` and `r49b` use `task_id` and `condition`.
- Fixed keys in `_eval_crn_offline()` before `r69_view_matched_audit.json` was produced.
- Updated SHA-256 of `experiments/revival_r69_view_matched_and_audit.py`: `31510b5846dae0f7d685e65248a3a6458ceeeb13b14d58befa0609285515b75f`.

## Pre-Output Amendment 3 (Zero Audit Output Written)
- Job `5420145` failed with `FileNotFoundError: eval_live_s202.json` because the 3 seeds are `(101, 112, 123)`.
- Updated seed tuple in `_eval_crn_offline()` before `r69_view_matched_audit.json` was produced.
- Updated SHA-256 of `experiments/revival_r69_view_matched_and_audit.py`: `e4e3a1d5c9c6b11ddf8e58ab22da4132b23642ac27d6c3b245759a6de8b4b699`.

## Amendment 4 (Condition-Name Bug Fix in PR69-D Offline Continual Evaluator)
- In job `5420152`, `_eval_crn_offline()` checked `cond == 'deleted'` whereas `r49b` and `crn_test` store `'missing_target'`, causing `deleted_halt_rate = 0.0` across all arms.
- Fixed string match to `'missing_target'` (zero change to model training, Platt calibration, or AUROC computation).
- Updated SHA-256 of `experiments/revival_r69_view_matched_and_audit.py`: `7f0260387a859e776d8286b1bdd3b879e990b94358730da952ea2d47415f5bce`.

## Pre-Output Amendment 5 (Zero LIBERO Outputs Written — 2-Phase VRAM Isolation)
- Job `5420457` OOMed when co-loading Qwen3.5-9B and pi0.5 simultaneously on one 44 GiB GPU and lacked `PYTHONPATH` for `libero`.
- Split `revival_r69_true_live_libero.py` cleanly into `--stage gates` (Phase 1: live online Qwen3.5-9B verifier + System 2 gates on live MuJoCo I_0 frames, then shutdown) and `--stage rollouts` (Phase 2: live per-episode-seeded pi0.5 rollouts on the exact same node), preserving 100% identical logic with zero replayed external files.
- Updated SHA-256 of `experiments/revival_r69_true_live_libero.py`: `70b565474bcaebbcbee6cb75cb519d6392e43558b5b6d53cbd64321dd731367c`.

## Pre-Output Amendment 6 (Zero Eval Outputs Written — Add frypan & fixture companion support for libero_10_t2/t8)
- Job `5420716` rendered 16/20 tasks cleanly before hitting `AssertionError: No movable companion found for libero_10_t2_i0` (whose secondary movable object is `chefmate_8_frypan_1`; `libero_10_t8` has two moka pots plus fixture `flat_stove_1`).
- Added `chefmate_8_frypan` to `BODY_TO_PHRASE` and visible fixture fallback (`flat_stove`/`microwave`/`wooden_cabinet` via `body_pos[:,2]=-5.0`) before any `eval_arms` run.
- Updated SHA-256 of `experiments/revival_r69_valid_embodied_reasoning.py`: `d6bf3a5eab17dac36de053a525a436a75c3a19f1395574d33dd8ad7fa013c53b`.

## Pre-Output Amendment 7 (Zero LIBERO Outputs Written — _hide_all_instances_of_type arg)
- Job `5420717` failed with `AttributeError: 'MjSim' object has no attribute 'env'` because `_hide_all_instances_of_type` takes `env` rather than `env.env.sim`.
- Fixed both calls in `revival_r69_true_live_libero.py` before any PR69-A outputs existed.
- Updated SHA-256 of `experiments/revival_r69_true_live_libero.py`: `29cf4ef14953c945ec37da5a98ace4b4b4c1eabaa1b86ccf6e54f2f984450276`.

## Pre-Output Amendment 8 (Zero Eval Outputs Written — Lazy Fixture Fallback)
- Job `5420744` hit `StopIteration` because Python evaluated the second argument to `next()` eagerly.
- Replaced with lazy `if c_prefix is None:` check before any `eval_arms` outputs existed.
- Updated SHA-256 of `experiments/revival_r69_valid_embodied_reasoning.py`: `e9b4ce58724d88593a5ed3fbc9b422e8693d16379cffc7c6f56120b84bb0b01e`.

## Pre-Output Amendment 9 (Zero LIBERO Rollout Outputs Written — RPC Key Match)
- Job `5420749` completed all 1,200/1,200 live online gates cleanly (`live_online_gates.json`) and hit `KeyError: 'image'` on the very first Phase-2 policy RPC because `serve_vla_seeded` expects `seed_base`, `image`, and PNG-encoded `wrist`.
- Fixed the 2 RPC keys in `revival_r69_true_live_libero.py` before any PR69-A rollout episode was produced.
- Updated SHA-256 of `experiments/revival_r69_true_live_libero.py`: `74e989a10a93bb322b131fd31fa4802cb13894743be6faaa4816fac9296a44ec`.

## Pre-Output Amendment 10 (Zero Arm Eval Outputs Written — raw_g key)
- Job `5420777` rendered all 40/40 real companion scenes cleanly and achieved live real companion-object AUROC `0.9988` across 80 frames before hitting `KeyError: 'g_hat'` because `franka_epistemic3d__*.json` stores the measured 3-axis vector under `raw_g`.
- Fixed key name to `raw_g` before any arm evaluation ran.
- Updated SHA-256 of `experiments/revival_r69_valid_embodied_reasoning.py`: `cc7879c170e5af40696affe80c6bccda144d55ae158dcd5e84aea5808488459f`.

## Pre-Output Amendment 11 (Exact R57/R59 Training Prompt & 384px Alignment Before PR69-A/C Execution)
- Inspection of Phase-1 `live_online_gates.json` before any LIBERO rollout ran revealed a +0.35 probability shift caused by paraphrasing `DUAL_PROMPT`/`VIEW_PROMPT` and resizing dual-view to 448px instead of the exact R57/R59 training strings and 384px resolution (live AUROC remained 0.9038).
- Restored exact R57 `FOVEATED_PROMPT`, R59 `VIEW_PROMPT`, and 384px dual-view resize in `revival_r69_qwen_live_server.py` and `revival_r69_valid_embodied_reasoning.py`, and removed the mismatched pre-rollout `live_online_gates.json`.
- Updated SHA-256 of `experiments/revival_r69_qwen_live_server.py`: `a6aa438fccd7f4000b18bb310d9f00982168e37086470266e5fffb75378ec201`.
- Updated SHA-256 of `experiments/revival_r69_valid_embodied_reasoning.py`: `b3aee87b2a65878e39f1a6d58ab9bc288888c3d842a8f45d69819c970c89b37e`.
