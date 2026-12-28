# PR68 Pre-Execution Registration — Live Rollouts, No-LLM / Zero-Shot Controls, Fair Equal-Input & Open-Ended Counterfactuals

- **Date (EST):** 2026-12-28 (locked before launching any PR68 GPU job)
- **Motivation:** Directly resolve every reporting, provenance, and scientific gap flagged in Round 48 (`claude_reviews/2026-12-27_review.md`):
  1. Replace offline-composed headline rows (`1-VLM multi-tile` LIBERO, SimplerEnv `2.0×` gated, Franka impedance guard) with truly **live** rollouts under **per-episode diffusion noise seeding** (`GuidedPolicy.ep_seed_base`).
  2. Add decisive **No-LLM VF-RUA** and **10-room-calibrated Zero-Shot Yes/No** controls to LIBERO and SimplerEnv.
  3. Fix R66's missing `obj_w` asymmetry (`Part 1: Fair Equal-Input Twins`, 120 twins) AND evaluate **open-ended embodied constraints where a fixed 5-line deterministic rule fails** (`Part 2: Open-Ended Embodied Reasoning`, 120 twins across 3 axes, identical information for all arms).
  4. Audit strictly disjoint 10-room $\tau=0.50$ calibration vs. in-room `crn_cal` on continual control, and separate live R50-A LLM arms from offline gate-masked stored-rollout compositions.

## Locked Script SHA-256 Hashes
- `experiments/revival_r68_live_libero.py`: `099e7cbe8953cabd393869ebaf23b08e4f28abbee9c863648fed44e7ce4da8ca`
- `experiments/revival_r68_live_simpler.py`: `45979debec74fe5c0173dd0bc37addbd2af2d1c4b026925893ca607d13e788a1`
- `experiments/revival_r68_fair_counterfactual_and_open.py`: `e10fe3d84536a38c3578784fb83a26883647d965586bc51bb7b111f76845f16c`
- `experiments/revival_r68_continual_audit.py`: `0179b977f88b9b57eeff9cc0c0f15def8997c6e53c4b83951ad8d9c6e70aa0fc`
- `lifelong_ood/policy/serve.py`: `b27f3d3462e8fdb3d5689a574684dd97af8d002f48b89afefbde7a29746955af`

## Primary Hypotheses (Evaluated with Task-Clustered 95% CIs & Paired Task-Level Permutation Tests)
- **H-R68-1 (No-LLM Parity on Fixed Threshold/Gain Gates):** On LIBERO clean/deleted/$0.35\times$ and SimplerEnv clean/absent/gain, `no_llm_vf_rua_live` matches `vf_rua_multitile_live` / `1-VLM` on utility $U$ (confirming deterministic visual+body contracts drive visual gating and kinematic rescaling without needing an LLM).
- **H-R68-2 (Live Multi-Tile vs. 10-Room Disjoint Zero-Shot Yes/No):** Measure honestly whether trained `1-VLM multi-tile` beats `zeroshot_yn_tau_live` (calibrated strictly on 10 disjoint LIBERO-90 rooms, zero test LOLO) on LIBERO (`U`, deleted halt) and SimplerEnv (`U`, clean/absent). Both outcomes (including zero-shot matching/beating on sparse SimplerEnv) will be reported verbatim.
- **H-R68-3 (Equal-Input Pixel Tax on Fixed Counterfactuals — Part 1):** With identical `obj_w` and raw sensor measurements, `text_only_raw_sensors` (zero precomputed booleans, zero pixels) outperforms `naive_raw_image_fair` on 120 paired twins; `vf_rua_typed` outperforms `raw_image_plus_typed` (isolating pixel interference even with typed booleans). `no_llm_fixed_rule` is reported openly as the deterministic ceiling on fixed-rule twins.
- **H-R68-4 (Open-Ended Embodied Reasoning Where Fixed Rules Fail — Part 2):** Across 120 open-ended twins (verbalized fragility/spill trade-offs, multi-object conditional preconditions, and non-template body-regime policies), `no_llm_fixed_rule` collapses (`0.0%` flip), while pixel-free `text_only_raw_sensors` and `vf_rua_typed` outperform BOTH `no_llm_fixed_rule` and equal-input `naive_raw_image_fair` ($p < 0.01$, task-clustered paired permutation over 20 tasks).
- **H-R68-5 (Live Franka Guard & SimplerEnv 2.0× Gated):** Report exact live SRs and regime classification counts across all 120 Franka episodes and 80 SimplerEnv gated `2.0×` episodes with zero copied or composed rows.

## Pre-Output Amendment 1 (KeyError fix before any R68-C outputs)
- Fixed JSON lookup key prefixes (`narrow_jaw_raw__`, `z_jam_raw__`, `aniso_raw__`) in `experiments/revival_r68_fair_counterfactual_and_open.py` (zero R68-C outputs existed prior to fix).
- Updated SHA-256: `12905597d542622a5366c4b5ebcb644a8c9e7692cce385d381d58d524268d214`
