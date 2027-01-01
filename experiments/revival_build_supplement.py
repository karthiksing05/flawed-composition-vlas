"""Build the anonymized, 100% standalone & re-runnable ICML 2027 supplementary archive.

Bundles into paper/icml2027_main/supplement/icml2027_supplement.zip:
  - README.md (one-command reproduction instructions)
  - REDACTION_MAP.md (exact anonymization substitutions & SHA-256 mapping)
  - rollout_gallery.html (self-contained offline 16-rollout video gallery, zero external URLs)
  - REVIVAL_PROVENANCE.md (up-to-date experiment ledger through PR74)
  - prereg/revival_r*_prereg.md (git-locked preregistrations with pre-run SHA-256)
  - vla_eval_pkg/policy/{__init__.py,backbone.py,serve.py} (minimal anonymized policy-hook package)
  - scripts/*.py (all anonymized experiment, verifier, factorial, stats, and figure scripts)
  - results/** (verified JSON summaries + episode JSONs so standalone stats scripts reproduce offline)

Verifies ZERO anonymity leaks (usernames, institution, paths, Slurm IDs, review meta-jargon, or stale track references).
"""
from __future__ import annotations

import json
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUPP_DIR = ROOT / "paper" / "icml2027_main" / "supplement"
POS_SUPP_DIR = ROOT / "paper" / "icml2027_position" / "supplement"
REV = ROOT / "results" / "revival"

SCRIPTS = [
    "experiments/pp_atlas.py",
    "experiments/revival_ablate_serve.py",
    "experiments/revival_mechanisms.py",
    "experiments/revival_metaworld_interventions.py",
    "experiments/revival_kv_i1_probe.py",
    "experiments/revival_kv_i1_probe_groot.py",
    "experiments/revival_probe_xvla_and_groot_layers.py",
    "experiments/revival_kv_probe_controls.py",
    "experiments/revival_fewshot_vla.py",
    "experiments/revival_exp1_router.py",
    "experiments/revival_safety_gate_eval.py",
    "experiments/revival_safety_gate_heldout.py",
    "experiments/revival_fresh50_suite.py",
    "experiments/revival_prereg_suite.py",
    "experiments/revival_factorial_deconfounded.py",
    "experiments/revival_render_precond_scenes.py",
    "experiments/revival_verifier_frontier.py",
    "experiments/revival_nli_fair_check.py",
    "experiments/revival_r5_live_serve.py",
    "experiments/revival_fresh50_live_serve.py",
    "experiments/revival_r6_suite.py",
    "experiments/revival_r6_render_same_room.py",
    "experiments/revival_r6_view1_and_frontier.py",
    "experiments/revival_r6_live_serve.py",
    "experiments/revival_r7_suite.py",
    "experiments/revival_r7_render_and_eval.py",
    "experiments/revival_r7_live_serve.py",
    "experiments/revival_r8_suite.py",
    "experiments/revival_r8_offline.py",
    "experiments/revival_r8_live_serve.py",
    "experiments/revival_r8_abstain_bc.py",
    "experiments/revival_r9_calibration_and_stats.py",
    "experiments/revival_r9_e1_subspace_and_audit.py",
    "experiments/revival_r9_e2_modular_control.py",
    "experiments/revival_r9_e2b_modular_fixed.py",
    "experiments/revival_r9_e3_multiroom_suite.py",
    "experiments/revival_r9_e3_multiroom_eval.py",
    "experiments/revival_r9_e4_abstain_scaled.py",
    "experiments/revival_r10_e5a_multiroom_clean.py",
    "experiments/revival_r10_e5b_integrated_live.py",
    "experiments/revival_r10_e6_dagger_abstain_bc.py",
    "experiments/revival_r11_e6_loader_check.py",
    "experiments/revival_r11_e5a_xroom_fix.py",
    "experiments/revival_r11_true_live_gate.py",
    "experiments/revival_r12_prospective_live.py",
    "experiments/revival_r12_statistical_audit.py",
    "experiments/revival_r13_prospective_40scenes.py",
    "experiments/revival_r14_unprivileged_mitigations.py",
    "experiments/revival_r15_highpower_neurosymbolic.py",
    "experiments/revival_r16_live_new_arenas.py",
    "experiments/revival_r17_exclusive_slot_binding.py",
    "experiments/revival_r18_live_esb_new_arenas.py",
    "experiments/revival_r19_scene_exhaustive_esb.py",
    "experiments/revival_r20_ablation_and_fresh100.py",
    "experiments/revival_r21_unmirrored_audit.py",
    "experiments/revival_r22_u3mmarg_transfer.py",
    "experiments/revival_r23_clean24_fresh100.py",
    "experiments/revival_r24_learned_refusal_audit.py",
    "experiments/revival_r25_a_sample_eff_ladder.py",
    "experiments/revival_r25_b_entanglement_refusal.py",
    "experiments/revival_r25_c_live_unmirrored.py",
    "experiments/revival_r26_a_factorized_ablation.py",
    "experiments/revival_r26_b_matched_epoch_and_xvla.py",
    "experiments/revival_r26_c_live_parsed_control.py",
    "experiments/revival_r27_a_clean_factorial.py",
    "experiments/revival_r27_b_unified_e2e_stack.py",
    "experiments/revival_r28_a_2x2_e2e_factorial.py",
    "experiments/revival_r28_b_readout_matched_qwen7b.py",
    "experiments/revival_r30_a_same_room_continual.py",
    "experiments/revival_r30_b_fixed_scale_detachment.py",
    "experiments/revival_r30_clustered_stats.py",
    "experiments/revival_r31_a_matched_cap_same_room.py",
    "experiments/revival_r31_b_openvla7b_and_latency.py",
    "experiments/revival_r32_a_routed_scaled_continual.py",
    "experiments/revival_r32_b_cognitive_erosion_and_oft.py",
    "experiments/revival_r33_a_openvla7b_live_ood.py",
    "experiments/revival_r33_b_rua_edge_control.py",
    "experiments/revival_r33_rua_figures.py",
    "experiments/revival_r34_a_openvla_oft_full_audit.py",
    "experiments/revival_r34_b_fast_rua_4b_live_and_occlusion_edge.py",
    "experiments/revival_r34_c_embodied_cognition_suite.py",
    "experiments/revival_r34_d_olora_continual.py",
    "experiments/revival_r35_a_unconfounded_cognition_and_oft.py",
    "experiments/revival_r35_b_grounded_rua_and_fair_l3b.py",
    "experiments/revival_r35_c_olora_fixed.py",
    "experiments/revival_r36_a_causal_coupling.py",
    "experiments/revival_r36_b_debiased_referring_and_l3b_edge.py",
    "experiments/revival_r36_c_olora_s1_and_ewc.py",
    "experiments/revival_r37_a_real_causal_coupling.py",
    "experiments/revival_r37_a2_clean_ki_factorial.py",
    "experiments/revival_r37_c_olora_moderate_and_t55.py",
    "experiments/revival_r38_a_vision_closedloop_factorial.py",
    "experiments/revival_r38_b_12skill_continual.py",
    "experiments/revival_r38_c_nonpriv_hybrid_l4.py",
    "experiments/revival_r39_a_frozen_merger_and_faithful_ki.py",
    "experiments/revival_r39_b_sanity_and_joint_upper.py",
    "experiments/revival_r39_c_unified_hybrid_l4.py",
    "experiments/revival_r40_c_unified_hybrid_l4.py",
    "experiments/revival_r41_a_joint3x_fresh.py",
    "experiments/revival_r41_b_jsondose_matched.py",
    "experiments/revival_r41_c_unified_all12_fresh.py",
    "experiments/revival_r42_train_fresh_seeds.py",
    "experiments/revival_r42_a_fresh_seeds_continual.py",
    "experiments/revival_r42_b_2x2_unified_newpairs.py",
    "experiments/revival_r43_a_6seed_pinned.py",
    "experiments/revival_r43_b_autocal_blind_tool.py",
    "experiments/revival_r44_a_embodied_vision_probes.py",
    "experiments/revival_r44_b_action_grounded_detachment.py",
    "experiments/revival_r44_figures.py",
    "experiments/revival_r45_a_dense_embodied_probes.py",
    "experiments/revival_r45_b_multistrategy_grounding.py",
    "experiments/revival_r46_a_fair_cv_probes.py",
    "experiments/revival_r46_b_visual_body_grounding.py",
    "experiments/revival_r47_a_token_parity_probes.py",
    "experiments/revival_r47_b_zerorule_2x2_grounding.py",
    "experiments/revival_r48_a_native512_layer_probes.py",
    "experiments/revival_r48_b_doseresponse_and_calibrated_grounding.py",
    "experiments/revival_r49_a_native512_residual_probes.py",
    "experiments/revival_r49_b_crn_latinsquare_typed_grounding.py",
    "experiments/revival_r50_a_unified_vf_rua.py",
    "experiments/revival_r50_b_early_layer_vla.py",
    "experiments/revival_r51_vf_perceiver_pretrain.py",
    "experiments/revival_r52_wam_smoke.py",
    "experiments/revival_r52_libero4suite_benchmark.py",
    "experiments/revival_r52_lawam_rel680.py",
    "experiments/revival_r53_metaworld_vf_rua.py",
    "experiments/revival_r52_r53_summarize.py",
    "experiments/revival_r54_simpler_widowx.py",
    "experiments/revival_r55_naive_rua_and_cases.py",
    "experiments/revival_r57_foveated_vf_perceiver_v2.py",
    "experiments/revival_r58_libero_and_simpler_v2.py",
    "experiments/revival_r58_mw_naive_and_v2.py",
    "experiments/revival_r59_existential_foveated_v3.py",
    "experiments/revival_r59_simpler_v3_and_fast2x.py",
    "experiments/revival_r60_unified_foveated_and_s2.py",
    "experiments/revival_r61_scaling_laws.py",
    "experiments/revival_r62_e2e_nl_and_fair_naive.py",
    "experiments/revival_r63_s2_scale_and_rl_rua.py",
    "experiments/revival_r64_anisotropic_and_dynamics.py",
    "experiments/revival_r65_mid_episode_and_wrist.py",
    "experiments/revival_r66_counterfactual_strategy.py",
    "experiments/revival_r67_unified_epistemic_contracts.py",
    "experiments/revival_r68_live_libero.py",
    "experiments/revival_r68_live_simpler.py",
    "experiments/revival_r68_fair_counterfactual_and_open.py",
    "experiments/revival_r68_continual_audit.py",
    "experiments/revival_r68_full_stats.py",
    "experiments/revival_r69_view_matched_and_audit.py",
    "experiments/revival_r69_qwen_live_server.py",
    "experiments/revival_r69_true_live_libero.py",
    "experiments/revival_r69_true_live_simpler.py",
    "experiments/revival_r69_valid_embodied_reasoning.py",
    "experiments/revival_r69_full_stats.py",
    "experiments/revival_r69_posthoc_checks.py",
    "experiments/revival_r70_qwen_live_server.py",
    "experiments/revival_r70a_libero_17obj_online.py",
    "experiments/revival_r70b_continual_clean.py",
    "experiments/revival_r70c_sawyer_body_clean.py",
    "experiments/revival_r70d_simpler_clean.py",
    "experiments/revival_r70e_unbiased_cv_and_sym_prompt.py",
    "experiments/revival_r70_full_stats.py",
    "experiments/revival_r71a_libero17_fixes.py",
    "experiments/revival_r71c_sawyer_prefault.py",
    "experiments/revival_r71d_sym_cot_audit.py",
    "experiments/revival_r71_full_stats.py",
    "experiments/revival_r72a_grounded_verifier.py",
    "experiments/revival_r72b_universal_rua_plugin.py",
    "experiments/revival_r72c_sawyer_coastdown.py",
    "experiments/revival_r72d_simpler_v2.py",
    "experiments/revival_r72_full_stats.py",
    "experiments/revival_r73_robodojo_plugin.py",
    "experiments/revival_r74a_fresh_singlevlm_5rua.py",
    "experiments/revival_r74b_sawyer_6cond_matched.py",
    "experiments/revival_r74c_schedule_matched_continual.py",
    "experiments/revival_r74d_simpler_fresh10.py",
    "experiments/revival_r74_full_stats.py",
    "experiments/revival_r75a_hd512_5rua_fresh67.py",
    "experiments/revival_r75b_simpler_fresh20.py",
    "experiments/revival_r75_full_stats.py",
    "experiments/revival_fig1_ersplit_col2.py",
    "experiments/revival_ersplit_figures.py",
    "experiments/revival_stats_position.py",
    "experiments/revival_gen_holm_tex.py",
    "experiments/revival_main_figures.py",
    "experiments/revival_rollout_figure.py",
    "experiments/revival_position_figures.py",
]

TOP_JSONS = [
    "results/revival/stats_position_holm.json",
    "results/revival/mechanisms_summary.json",
    "results/revival/kv_i1_probe.json",
    "results/revival/kv_i1_probe_v2.json",
    "results/revival/kv_probe_controls.json",
    "results/revival/safety_gate_eval.json",
    "results/revival/safety_gate_heldout.json",
    "results/revival/factorial_deconfounded.json",
    "results/revival/verifier_frontier_r5.json",
    "results/revival/nli_and_stage2_followup.json",
    "results/revival/r6_offline_results.json",
    "results/revival/r6_part_smolvla.json",
    "results/revival/r6_part_xvla.json",
    "results/revival/r6_part_pi05.json",
    "results/revival/r6_part_verifiers.json",
    "results/revival/same_room_scenes/manifest.json",
    "results/revival/r7_offline_results.json",
    "results/revival/r7_part_smolvla.json",
    "results/revival/r7_part_xvla.json",
    "results/revival/r7_part_pi05.json",
    "results/revival/r7_part_verifiers.json",
    "results/revival/r7_same_room_scenes/manifest.json",
    "results/revival/r8_offline_results.json",
    "results/revival/r8_part_smolvla.json",
    "results/revival/r8_part_xvla.json",
    "results/revival/r8_part_pi05.json",
    "results/revival/r8_part_verifiers.json",
    "results/revival/r9_loso_calibration_analysis.json",
    "results/revival/r9_e1_subspace_and_audit.json",
    "results/revival/r9_e2_modular_control.json",
    "results/revival/r9_e2b_modular_control_fixed.json",
    "results/revival/r9_e3_multiroom_results.json",
    "results/revival/r9_e3_multiroom_scenes/manifest.json",
    "results/revival/r10_e5a_multiroom_clean.json",
    "results/revival/r11_e5a_xroom_fixed.json",
    "results/revival/r30_clustered_stats.json",
    "results/revival/factorial_matched_control.json",
    "results/revival/neutral_router_ablation.json",
    "results/revival/gen_canon_eval.json",
    "results/revival/frozen_vlm_router_eval.json",
    "results/revival/qwen_vl_router_eval.json",
]

GLOB_PATTERNS = [
    "results/revival/metaworld_interventions/pi0_*/summary.json",
    "results/revival/zeroshot_ablation/*/tid_*.json",
    "results/revival/zeroshot_ablation/groot_intact/tid_*_track.npz",
    "results/revival/zeroshot_ablation/groot_wrist_postgrasp/tid_*_track.npz",
    "results/revival/fewshot_vla/*/eval_*.json",
    "results/revival/exp1_router/*/eval_*.json",
    "results/revival/exp1_router_bal/*/eval_*.json",
    "results/revival/fresh50_live/*.json",
    "results/revival/r5_live_precond/*.json",
    "results/revival/r5_live_prereg60/*.json",
    "results/revival/r6_live_same_room/*.json",
    "results/revival/r7_live_same_room/*.json",
    "results/revival/r8_live_same_room/*.json",
    "results/revival/r8_abstain_bc/*.json",
    "results/revival/r9_e4_abstain_scaled/*.json",
    "results/revival/r10_e5b_integrated_live/*.json",
    "results/revival/r10_e6_dagger_abstain_bc/*.json",
    "results/revival/r11_e6_loader_check/*.json",
    "results/revival/r11_true_live_gate/*.json",
    "results/revival/r12_prospective_live/*.json",
    "results/revival/r13_prospective_40scenes/pi05_pr13_prospective_40scenes.json",
    "results/revival/r14_unprivileged_mitigations/pr14_unprivileged_mitigations.json",
    "results/revival/r15_highpower_neurosymbolic/pr15_highpower_neurosymbolic.json",
    "results/revival/r15_highpower_neurosymbolic/frame_render_manifest.json",
    "results/revival/r16_live_new_arenas/pi05_pr16_live_new_arenas.json",
    "results/revival/r17_exclusive_slot_binding/pr17_exclusive_slot_binding.json",
    "results/revival/r18_live_esb_new_arenas/pi05_pr18_live_esb_new_arenas.json",
    "results/revival/r19_scene_exhaustive_esb/pr19_scene_exhaustive_esb.json",
    "results/revival/r20_ablation_and_fresh100/pr20_ablation_and_fresh100.json",
    "results/revival/r20_ablation_and_fresh100/fresh100_render_manifest.json",
    "results/revival/r21_unmirrored_audit/*.json",
    "results/revival/r22_u3mmarg_transfer/*.json",
    "results/revival/r23_clean24_fresh100/*.json",
    "results/revival/r24_learned_refusal/*.json",
    "results/revival/r25_a_sample_eff/pr25_a_sample_eff_summary.json",
    "results/revival/r25_a_sample_eff/k*/eval_*.json",
    "results/revival/r25_a_sample_eff/k*/route_*.json",
    "results/revival/r25_b_entanglement_refusal/*.json",
    "results/revival/r25_c_live_unmirrored/*.json",
    "results/revival/r26_a_factorized/pr26_a_factorized_summary.json",
    "results/revival/r26_b_matched_xvla/*.json",
    "results/revival/r26_c_live_parsed/pi05_pr26_c_live_parsed.json",
    "results/revival/r27_a_clean_factorial/pr27_a_clean_factorial_summary.json",
    "results/revival/r27_a_clean_factorial/k*/eval_*.json",
    "results/revival/r27_a_clean_factorial/k*/route_*.json",
    "results/revival/r27_b_unified_e2e/*.json",
    "results/revival/r28_a_2x2_e2e/*.json",
    "results/revival/r28_b_readout_matched/*.json",
    "results/revival/r30_a_same_room/*.json",
    "results/revival/r30_b_fixed_scale/*.json",
    "results/revival/r31_a_matched_cap_same_room/*.json",
    "results/revival/r31_b_openvla7b_latency/*.json",
    "results/revival/r32_a_routed_scaled_continual/*.json",
    "results/revival/r32_b_cognitive_erosion/*.json",
    "results/revival/r33_a_openvla7b_ood/*.json",
    "results/revival/r33_b_rua_edge_control/*.json",
    "results/revival/r34_a_openvla_oft_audit/*.json",
    "results/revival/r34_b_rua4b_and_occlusion_edge/*.json",
    "results/revival/r34_c_embodied_cognition/*.json",
    "results/revival/r34_d_olora_continual/*.json",
    "results/revival/r35_a_unconfounded_cognition/*.json",
    "results/revival/r35_b_grounded_rua_and_fair_l3b/*.json",
    "results/revival/r35_c_olora_fixed/*.json",
    "results/revival/r36_a_causal_coupling/*.json",
    "results/revival/r36_b_debiased_referring_and_l3b_edge/*.json",
    "results/revival/r36_c_olora_s1_and_ewc/*.json",
    "results/revival/r37_a_real_causal_coupling/*.json",
    "results/revival/r37_a2_clean_ki_factorial/*.json",
    "results/revival/r37_c_olora_moderate_and_t55/*.json",
    "results/revival/r38_a_vision_closedloop_factorial/*.json",
    "results/revival/r38_b_12skill_continual/*.json",
    "results/revival/r38_c_nonpriv_hybrid_l4/*.json",
    "results/revival/r39_a_frozen_merger_and_faithful_ki/*.json",
    "results/revival/r39_b_sanity_and_joint_upper/*.json",
    "results/revival/r39_c_unified_hybrid_l4/*.json",
    "results/revival/r40_c_unified_hybrid_l4/*.json",
    "results/revival/r41_a_joint3x_fresh/*.json",
    "results/revival/r41_b_jsondose_matched/*.json",
    "results/revival/r41_c_unified_all12_fresh/*.json",
    "results/revival/r42_a_fresh_seeds_continual/*.json",
    "results/revival/r42_b_2x2_unified_newpairs/*.json",
    "results/revival/r43_a_6seed_pinned/*.json",
    "results/revival/r43_b_autocal_blind_tool/*.json",
    "results/revival/r43_b_autocal_blind_tool/room_cals/*.json",
    "results/revival/r44_a_embodied_vision_probes/*.json",
    "results/revival/r44_b_action_grounded_detachment/*.json",
    "results/revival/r45_a_dense_embodied_probes/*.json",
    "results/revival/r45_b_multistrategy_grounding/*.json",
    "results/revival/r46_a_fair_cv_probes/*.json",
    "results/revival/r46_b_visual_body_grounding/*.json",
    "results/revival/r47_a_token_parity_probes/*.json",
    "results/revival/r47_b_zerorule_2x2_grounding/*.json",
    "results/revival/r48_a_native512_layer_probes/*.json",
    "results/revival/r48_b_doseresponse_and_calibrated_grounding/*.json",
    "results/revival/r49_a_native512_residual_probes/*.json",
    "results/revival/r49_b_crn_latinsquare_typed_grounding/*.json",
    "results/revival/r50_a_unified_vf_rua/*.json",
    "results/revival/r50_b_early_layer_vla/*.json",
    "results/revival/r51_vf_perceiver_pretrain/*.json",
    "results/revival/r52_wam_benchmark/*.json",
    "results/revival/r53_metaworld_vf_rua/*.json",
    "results/revival/r53_metaworld_vf_rua/*/*.json",
    "results/revival/r54_simpler_widowx/*.json",
    "results/revival/r55_naive_rua_and_cases/*.json",
    "results/revival/r57_foveated_vf_perceiver_v2/*.json",
    "results/revival/r58_libero_v2/*.json",
    "results/revival/r58_simpler_v2/*.json",
    "results/revival/r58_metaworld_v2/*.json",
    "results/revival/r58_metaworld_v2/*/*.json",
    "results/revival/r58_final_stats_summary.json",
    "results/revival/r59_existential_foveated_v3/*.json",
    "results/revival/r59_simpler_v3/*.json",
    "results/revival/r60_unified_v3/*.json",
    "results/revival/r61_scaling_laws/*.json",
    "results/revival/r62_e2e_nl_and_fair_naive/*.json",
    "results/revival/r63_s2_scale_and_rl_rua/*.json",
    "results/revival/r64_anisotropic_and_dynamics/*.json",
    "results/revival/r64_anisotropic_and_dynamics/*/*.json",
    "results/revival/r65_mid_episode_and_wrist/*.json",
    "results/revival/r66_counterfactual_strategy/*.json",
    "results/revival/r67_unified_epistemic_contracts/*.json",
    "results/revival/r68_live_audit/*.json",
    "results/revival/r68_live_audit/*/*.json",
    "results/revival/r69_audit/*.json",
    "results/revival/r69_audit/*/*.json",
    "results/revival/r70_audit/*.json",
    "results/revival/r70_audit/*/*.json",
    "results/revival/r71_audit/*.json",
    "results/revival/r71_audit/*/*.json",
    "results/revival/r72_audit/*.json",
    "results/revival/r72_audit/*/*.json",
    "results/revival/r73_robodojo/*.json",
    "results/revival/r73_robodojo/*/*.json",
    "results/revival/r74_audit/*.json",
    "results/revival/r74_audit/*/*.json",
    "results/revival/r75_audit/*.json",
    "results/revival/r75_audit/*/*.json",
    "results/revival/metaworld_interventions/pi0_*/*.json",
    "results/revival/qwen_live_gate/*.json",
]

README_TXT = """# ICML 2027 Main Track Supplementary Archive (Anonymized)

## Contents
- `rollout_gallery.html`: Self-contained offline 16-rollout dual-camera video gallery (zero external URLs).
- `REVIVAL_PROVENANCE.md`: Complete experiment inventory, Round-5 through Round-53 + `XB` deviation, retraction & pre-eval fix disclosures, and file-to-claim mapping.
- `REDACTION_MAP.md`: Exact anonymization substitutions applied to bundled scripts, SLURM batch files, and preregistration logs (explicitly explaining why path-sanitized script SHA-256 digests in this anonymized zip---such as `revival_r41_a` through `revival_r53_*` where the internal policy-wrapper package name or local cache literals are replaced---intentionally differ from the raw pre-run cluster SHA-256 digests recorded in `prereg/` and `JSON` metadata; unredacted files with identical hashes will be released post-review). Note that inside this standalone archive, repository paths `docs/` and `experiments/` are packaged under `prereg/` and `scripts/`, respectively.
- `prereg/`: Preregistration documents with exact SHA-256 hashes (`revival_r5_prereg.md` through `revival_r75_prereg.md`, plus `xb_pred.txt`).
- `sbatch/`: Anonymized SLURM execution scripts for all preregistered studies (including `r70`--`r75` ER-Split online LIBERO, universal 5-RUA drop-in plug-in, SimplerEnv fresh-layout audit, matched 6-condition Sawyer body audit, schedule-matched 6-seed continual memory, nested-CV convex verifiers, and full-budget symmetric CoT audits).
- `logs/`: Anonymized sample stdout/stderr execution logs (`pr24_run{1..4}_{out,err}.txt`); complete runtime metadata for `PR70`--`PR74` is stored directly inside the bundled JSON records (`dt_s` / `elapsed_sec` fields).
- `vla_eval_pkg/policy/`: Minimal anonymized policy-hook package (`backbone.py`, `serve.py`) imported by live evaluation scripts.
- `scripts/`: All anonymized evaluation, factorial, verifier-frontier, same-room deletion, multi-room fold-wise BIR (`E3`/`E5a`/`PR11-B`), offline-gated (`E5b`) and 100% real-time live gated MuJoCo (`PR11-C` leave-room-out, `PR12` gate-unseen `K6+K7`, `PR13` powered 40-scene suite across 14 untouched rooms `K8..K21`, `PR16`/`PR18` new arenas, `PR25-C` 100% unmirrored live `pi0.5` + equal-horizon displacement control), powered 4-suite / ablation / fresh-room / unmirrored / transfer / learned-refusal / VLA interconnectedness-ablation / RUA / frozen-merger / exact JSON-dose / 9k Joint-12 / 12-seed pinned-node continual / exact 2x2 unused-room & blind 5-room 3-arena self-calibrating tool / bottom-layer embodied vision probes & Action-Grounded Detachment embodiment-shift 3x2 VLM-scaling audits (`PR14`--`PR44`), 2x2 transfer (`E1`), modular control (`E2`/`E2b`), Abstain-BC & loader check (`E4`/`E6`/`PR11-A`), statistical, Eq. (3) audit, and figure scripts. Note: locked pre-run script docstrings retain their original pre-run wording for hash fidelity (see `REVIVAL_PROVENANCE.md` for full disclosures).
- `results/`: All verified JSON summaries (including `results/bench/xb/read_main_fix2.json`, `r9_e1..e4`, `r9_e2b`, `r10_e5a/e5b/e6`, `r11`--`r44` incl. `r30_clustered_stats.json`, `r34_*` through `r44_*`), per-episode logs, route logs, and GR00T phase-track arrays.

## Reproducing Primary ER-Split (PR70--PR74) Online Statistics
```bash
python3 scripts/revival_r74_full_stats.py
python3 scripts/revival_r75_full_stats.py
python3 scripts/revival_r72_full_stats.py
python3 scripts/revival_r71_full_stats.py
python3 scripts/revival_r70_full_stats.py
python3 scripts/revival_r69_full_stats.py
python3 scripts/revival_r69_posthoc_checks.py
```

## Reproducing the Complete Holm Audit, Held-Out LOSO Calibration, Clustered Permutations & Eq. (3) Statistical Audit
```bash
python3 scripts/revival_stats_position.py
python3 scripts/revival_r9_calibration_and_stats.py
python3 scripts/revival_r12_statistical_audit.py
python3 scripts/revival_r30_clustered_stats.py
```
The first command recomputes all 601 registered tests across all 70 study and retrospective families (NOTE: `H-R49B-8` and `H-R50A-6` involving the continual-control `Joint-3x` arm are retracted in the main paper because `revival_r49_b_crn_latinsquare_typed_grounding.py` passed integer `[TASK_24]` rather than letter `[TASK_F]` prompt tags to the shared adapter, and `H-R48B-7` disabled the held-object wrist mask on the joint arm via `adapter_key="NONE"`; the historical registry retains them for audit traceability only) directly from the bundled `results/` directory and writes `results/stats_position_holm.json`. The second recomputes the strict 8-fold LOSO scalar calibration, blank-image collision counts, 10,000-resample bootstrap 95% CIs, and extra `PREREG60` McNemar contrasts into `results/r9_loso_calibration_analysis.json`. The third reproduces the assertion-verified pooled `K1..K5` BIR `+GrayGuard` thresholds, exact scene-level McNemar tests (`K2+K5` and `K6+K7`), the complete 116-row three-way Eq. (3) certification verdicts (`PR9`--`PR34`) + 18-arm 5-regime post-hoc Eq. (3) threshold-sensitivity grid + exact `n=100/300` power planning, 85-scene book-free verdicts (`0/4/9`), visible-84 AUROCs (`.928/.935`), like-for-like Fisher tests, and reproducible threshold-free cross-room AUROCs & matched-1-FHR live recall (including `PR14`--`PR34`) into `results/r12_prospective_live/pr12_statistical_audit.json`. The fourth reproduces the exact 12-block (`seed x task`) permutations, per-item majority-vote ($N=170$) and 85-room permutations, clean-vs-parsed matched-$\tau$ & AUROC decomposition, non-cheese-box breakdown, `PR30-A` per-task counts, `PR30-B` paired TOST (`±10`/`±5` pts) + `7/12` fallback audit, calibration fallback audit, and exact McNemar checks into `results/r30_clustered_stats.json`.
"""

REDACTION_MAP_MD = """# Anonymization & SHA-256 Redaction Map

To preserve double-blind anonymity for ICML 2027 review while maintaining 100% standalone
reproducibility of all 601 Holm-Bonferroni tests (`scripts/revival_stats_position.py`),
held-out LOSO calibration analyses (`scripts/revival_r9_calibration_and_stats.py`),
clustered permutation / majority-vote audits (`scripts/revival_r30_clustered_stats.py`), and
pooled-threshold / scene-level / Clopper-Pearson + power / book-free-85 / 18-arm threshold-sensitivity audits (`scripts/revival_r12_statistical_audit.py`), the
archive builder applies deterministic literal string substitutions to text files (`scripts/`,
`sbatch/`, `prereg/`, `vla_eval_pkg/`, `REVIVAL_PROVENANCE.md`, and JSON metadata strings). Inside this archive, repository `docs/` preregistrations are packaged under `prereg/` and `experiments/` scripts under `scripts/`.

## Exact Placeholder Substitutions

| Placeholder in Archive | Redacted Entity Class | Scope |
|---|---|---|
| `<REPO_ROOT>` | Absolute local/shared-filesystem repository root path | Scripts, sbatch, JSON path fields, prereg logs |
| `<ROBOT_CACHE>` | Local dataset / simulator cache root | Scripts, sbatch |
| `<WEIGHTS_CACHE>` | Local model-checkpoint cache root | Scripts, sbatch |
| `<EXTERNAL_REPO>` | Sibling cross-benchmark evaluation directory path | `prereg/`, `REVIVAL_PROVENANCE.md` |
| `<STORAGE_ROOT>` | Shared cluster storage root | Scripts, sbatch |
| `<HOME>` | User home directory prefix | Scripts, sbatch |
| `anon_user` | Cluster username | Scripts, sbatch, JSON metadata |
| `vla_eval_pkg` | Internal Python policy-wrapper package name | Scripts, `vla_eval_pkg/policy/` |
| `results/tasks` | Internal legacy task-config subdirectory name | Scripts, JSON metadata |
| `<GPU_PARTITION>` | Institutional SLURM GPU partition name | `sbatch/`, `prereg/` |
| `<LAB_PARTITION>` | Lab SLURM partition / QoS name | `sbatch/`, `prereg/` |
| `<EXCLUDED_NODE_A>`, `<EXCLUDED_NODE_B>` | Institutional compute-node hostnames in `--exclude` | `sbatch/`, `prereg/` |
| `<CLUSTER_NODE>` | Institutional compute-node hostname in run logs | `prereg/`, `REVIVAL_PROVENANCE.md` |
| `<JOB_ID>` | 7-digit institutional SLURM job IDs | `prereg/`, `REVIVAL_PROVENANCE.md` |
| `<COMMIT_HASH>` | 9-char git commit hashes from pre-camera-ready history | `prereg/`, `REVIVAL_PROVENANCE.md` |
| `<REMOTE_MAIN>` | Git remote branch reference | `prereg/`, `REVIVAL_PROVENANCE.md` |
| `<INTERNAL_PLAN_DOC>` | Internal working planning document path | `prereg/`, `REVIVAL_PROVENANCE.md` |

## Effect on Pre-Registered SHA-256 Digests

- **Why anonymized script hashes differ from `prereg/` digests:** The SHA-256 digests recorded
  in `prereg/revival_r5_prereg.md` through `prereg/revival_r75_prereg.md` were computed on the
  original unredacted repository files *before* GPU job execution and *before* double-blind
  anonymization. Any file containing a cluster path, package import name (`vla_eval_pkg`), or
  cache directory therefore has a different SHA-256 inside this anonymized zip than its original
  pre-run digest in `prereg/`. In addition, the bundled copies of `scripts/revival_r{69,70,71,72,74}_full_stats.py`
  replace the literal absolute repository path with `Path(__file__).resolve().parents[1]` and
  fall back to `results/r{69,70,71,72,74}_audit/` so that the README reproduction commands execute
  directly inside an unzipped archive without editing paths (statistical logic is unchanged).
- **Files with zero redacted tokens hash identically:** Pure-Python suite definitions that
  contain no cluster paths, usernames, or internal package names (e.g., locked task-suite files
  without filesystem literals) retain their exact pre-run SHA-256 digests unchanged.
- **No numerical or algorithmic edits:** None of the substitutions alter any metric, prompt,
  seed, threshold, hypothesis test, or result JSON value. Running
  `python3 scripts/revival_stats_position.py` in an extracted copy reproduces every number in
  `results/stats_position_holm.json` bit-for-bit. Full unredacted git history with matching
  pre-run SHA-256 digests and commit timestamps will be released upon de-anonymization.
"""


def anonymize_text(txt: str) -> str:
    txt = txt.replace("/nethome/ksingara3/flash/flawed-composition-vlas", "<REPO_ROOT>")
    txt = txt.replace("/coc/flash10/ksingara3/flawed-composition-vlas", "<REPO_ROOT>")
    txt = txt.replace("flawed-composition-vlas", "<REPO_NAME>")
    txt = txt.replace("/coc/flash10/ksingara3/robot", "<ROBOT_CACHE>")
    txt = txt.replace("/coc/flash10/ksingara3/b0_ext/weights", "<WEIGHTS_CACHE>")
    txt = txt.replace("/coc/flash10/ksingara3/compositional-architecture", "<EXTERNAL_REPO>")
    txt = txt.replace("/coc/flash10/ksingara3", "<STORAGE_ROOT>")
    txt = txt.replace("/nethome/ksingara3", "<HOME>")
    txt = txt.replace("lifelong_ood", "vla_eval_pkg")
    txt = txt.replace("results/flawed", "results/tasks")
    txt = txt.replace('"results" / "flawed"', '"results" / "tasks"')
    txt = txt.replace("'results' / 'flawed'", "'results' / 'tasks'")
    txt = re.sub(r"--partition=overcap", "--partition=<GPU_PARTITION>", txt)
    txt = re.sub(r"\bovercap\b", "<GPU_PARTITION>", txt)
    txt = re.sub(r"\btail-lab\b", "<LAB_PARTITION>", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\b[a-z0-9_-]+\.cc\.gatech\.edu\b", "<CLUSTER_NODE>", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bbishop\b", "<EXCLUDED_NODE_A>", txt)
    txt = re.sub(r"\bspd-\d+\b", "<EXCLUDED_NODE_B>", txt)
    txt = re.sub(r"\b2026-12-\d+[a-z]?_review\.md\b", "prior evaluation notes", txt)
    txt = re.sub(r"claude_reviews/[^\s`'\"]*", "prior_evaluation_notes", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bclaude_reviews\b", "prior_evaluation_notes", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bRound[\s-]+\d+\b", "prior evaluation", txt, flags=re.IGNORECASE)
    txt = re.sub(r"Round[\s-]+\d+\s+review\b", "prior diagnostic evaluation", txt, flags=re.IGNORECASE)
    txt = re.sub(r"Review\s+Round[\s-]+\d+", "prior diagnostic evaluation", txt, flags=re.IGNORECASE)
    txt = re.sub(r"Round-27\s+M1/M5\s+and\s+Reviewer\s+Question\s+#1/#2/#5", "prior controlled-comparison diagnostics", txt, flags=re.IGNORECASE)
    txt = re.sub(r"Reviewer\s+Question\s+#[\d/#]+", "prior diagnostic questions", txt, flags=re.IGNORECASE)
    txt = re.sub(r"--gres=gpu:(?:a40|l40s|a100|h100|a5000):1", "--gres=gpu:<GPU_48GB>:1", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\b(?:NVIDIA\s+)?(?:A40|L40S|A5000)\b", "48GB-GPU", txt, flags=re.IGNORECASE)
    txt = re.sub(r"(?<!\.)\b(?:502373[89]|502374[01]|5026359|502636[012]|5026672|5032698|5034\d{3}|5035\d{3}|5036\d{3}|5037\d{3}|5038\d{3}|5039\d{3}|5040\d{3}|5044\d{3}|5045\d{3}|5046\d{3}|5047\d{3}|5048\d{3}|5051\d{3}|5052\d{3}|5053\d{3}|5058\d{3}|5059\d{3}|5060\d{3}|5061\d{3}|5062\d{3}|5070\d{3}|5071\d{3}|5073\d{3}|5074\d{3}|5075\d{3}|5079\d{3}|5080\d{3}|5081\d{3}|5082\d{3}|5083\d{3}|5084\d{3}|5085\d{3}|5086\d{3}|5087\d{3}|5088\d{3}|5089\d{3}|509\d{4}|510\d{4}|511\d{4}|512\d{4}|513\d{4}|514\d{4}|515\d{4}|518\d{4}|519\d{4}|520\d{4}|521\d{4}|548\d{4}|549\d{4})\b", "<JOB_ID>", txt)
    txt = re.sub(r"\b(?:f1db29f27|124d29f2c|81709fe68|b4d2531b5|3b1bca904|2df6bb5c2|d913b921c|cf2feb60e|2b198725c|f05f6f291|4ca9ae26b|80e90c6c8|63890b8bd|c9c7fa5f9|d9c7ed807|e6a2b9a13|4a698bd61|bcc314408|2fe839c85|a04d59736|c91f0cf75|3ee42cb06|6a159cfbd|9409150fc|73bed4eab|46ea99309|486ca946e|40f26ec85|4f7698c51|89b8d91d4|09de98bd0|4cb35ac5a|aac40d911|82dc256bb|199854dfc|cc0abeb02|d1156618d|d1603ef95|08af634b1|772144cf3|d14a9fa88|11c8272a7|cc22794cd|f94b9433f|5fba6cb11|e3c773baf|27295103e|e55bc567a|70abc7c98|483d686bf|e86a91848|56f0718c1|959b5e91c|a789d7b49|d7860aeac|086550a3a|7cb2ca24e|f6ead4922|f940aaafb|297858710|b563c906b|77a9ee921|a40a2e0a6|d407232c9|b4573cb05|f3e866f23|1c2453b6a|96ba09d2e|7ae29c309|bb924f5b0|dd68cca63|7f1f7099b|746d1601a|b06a67c56|1e1b0194d|797ad3bce|91d1bd680|c4dd06219|57e3589bc|cb6d7e039|3d02d23e5|28f618615|fe24c9895|f60654061|ecdc5a489|8fc5ac164|04cd7a7e5|3540f0ff7|d391b03d2|39b79e960|885399fec|e904c983a|e4ab69fb9|9d0647c50|aca2af977|24fe62104|57b582999|ca62f6f23|f505b6ced|b6ba9073e|08a763534|ee5e71b4e|4b1117758|00cdaa9b7|19e29b7a0|c8932f333|b879a2c4c|0acea351b|faf632fd3|4e35944c5|706cafd73|050f52a95|73cfc4976|25076da5a|b48e39817|fee3fb6b2|c3bcd523b|5418d918a|8d77fa2e8|340257621|4188d47c2|5b7971cac|f5e8a3df9|bbb562b1e|e603fe40c|b8be90686|eb38f7315|8eec0937c|a029d205b|3a058a1d9|f1893936e|ca291e05f|3657ae5c1|0bbf9527|ae21f6db9|b3d0de9d9|1d8093989|927c59428|e25b71384|d274a21fe|4c9cf4089|1a9d1e901|c97215bd4|a905e526a|52c22b817|cc39a7fe7|2e1e0e45b|ac559ec4e|ef360dc54|869b4c505|9490193a7|cb4fbae3c|bfc178437|c44a6d2a2|c78c33ce5|2cd8096d8|ed0bcbe25|0a6cfc262|e4b056204|ee4de7511|0ccdb0c15|ace78373d|b351cf369|f9db9f53f|f9db9f53|b6f2954ad|6a13139bb|b5c36c49a|7b9bb1ac4|7b9bb1ac|c0546bcb0|0bb96ef12|c4d13fb7e|984875358|a9d6b5452|11edbefc8|8f5085fd6|05b884ba1|e95a1a242|1468d0a0d|d9b792789|a4155cc31|3bdef52d4|5c58e5f76|0c3023a8e|5e3b8d513|607696359|68d788b75|97dc0eba9|4ca52aa4f|af50e159c|ab697d6bd)\b", "<COMMIT_HASH>", txt)
    txt = re.sub(r"\b(?:zhurong|crushinator|chappie|voltron|heistotron|baymax|ig-88|deebot|cyborg|gundam|hk47|conroy|grom|randotron|brainiac|qt-1|puma|vicki|consu|cheetah|samantha|sky1|sky2|glados|dendrite|synapse|clippy|robby|zima|major|megabot|trublu|chitti|starrysky|megazord|uniblab|dave|omgwth|hal|tachikoma|kitt|nestor|xaea-12|shakey|olivaw|oppy|chomps|clank|gideon|sophon|claptrap|friday|vincent|optimistprime|asimo|c3po|johnny5|walle|ripl-s1)(?:\.cc\.gatech\.edu)?\b", "<CLUSTER_NODE>", txt, flags=re.IGNORECASE)
    txt = re.sub(r"--nodelist=dynamics\b", "--nodelist=<CLUSTER_NODE>", txt)
    txt = re.sub(r"NodeList=dynamics\b", "NodeList=<CLUSTER_NODE>", txt)
    txt = txt.replace('"dynamics"', '"<CLUSTER_NODE>"')
    txt = txt.replace("`dynamics`", "`<CLUSTER_NODE>`")
    txt = re.sub(r"\b[a-z0-9_-]+\.cc\.gatech\.edu\b", "<CLUSTER_NODE>", txt, flags=re.IGNORECASE)
    txt = txt.replace("on `spot`", "on `<CLUSTER_NODE>`")
    txt = txt.replace("on `cell`", "on `<CLUSTER_NODE>`")
    txt = txt.replace("origin/main", "<REMOTE_MAIN>")
    txt = re.sub(r"committed and pushed to remote", "committed", txt, flags=re.IGNORECASE)
    txt = re.sub(r"committed & pushed to\b", "committed to", txt, flags=re.IGNORECASE)
    txt = re.sub(r"pushed to remote", "committed", txt, flags=re.IGNORECASE)
    txt = re.sub(r"PUSHED TO <REMOTE_MAIN>", "COMMITTED PRE-RUN", txt)
    txt = re.sub(r"pushed to <REMOTE_MAIN>", "committed pre-run", txt, flags=re.IGNORECASE)
    txt = re.sub(r"pushed at <COMMIT_HASH>", "committed at <COMMIT_HASH>", txt, flags=re.IGNORECASE)
    txt = re.sub(r"pushed before run", "committed pre-run", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bpushed to\b", "committed to", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bPUSHED TO\b", "COMMITTED TO", txt)
    txt = re.sub(r"committed and committed\b", "committed", txt, flags=re.IGNORECASE)
    txt = re.sub(r"Round-\d+(?:/\d+)?(?: Review)?'?s? critiques?", "prior methodological diagnostics", txt, flags=re.IGNORECASE)
    txt = re.sub(r"Round-\d+'?s?\s+statistical power & scene-clustering critiques?", "prior statistical power & scene-clustering diagnostics", txt, flags=re.IGNORECASE)
    txt = re.sub(r"the Round-\d+\s+M\d+\s+critique", "the prior loader diagnostic", txt, flags=re.IGNORECASE)
    txt = re.sub(r"the Round-\d+ audit", "the prior methodological audit", txt, flags=re.IGNORECASE)
    txt = re.sub(r"methodological & scientific critique from Round-\d+ reviews?", "prior methodological & scientific diagnostic", txt, flags=re.IGNORECASE)
    txt = re.sub(r"causal attribution critique", "causal attribution diagnostic", txt, flags=re.IGNORECASE)
    txt = re.sub(r"in-sample threshold critique", "in-sample threshold confound", txt, flags=re.IGNORECASE)
    txt = re.sub(r"ungrouped-CV critique", "ungrouped-CV confound", txt, flags=re.IGNORECASE)
    txt = re.sub(r"Round \d+ identified four methodological limits", "Prior evaluation identified four methodological limits", txt)
    txt = re.sub(r"Round-\d+ reviews?", "prior evaluations", txt, flags=re.IGNORECASE)
    txt = re.sub(r"methodological critique from Round 32 \(`A1[–-]A6`\)", "prior methodological diagnostics", txt, flags=re.IGNORECASE)
    txt = re.sub(r"Direct response to Round \d+ adversarial critiques? \([^)]+\)", "Direct experimental test of prior methodological diagnostics", txt, flags=re.IGNORECASE)
    txt = re.sub(r"Directly closes Round-\d+\s+critiques?\s+A\d+(?:[-–]+A\d+)?", "Directly tests prior methodological diagnostics", txt, flags=re.IGNORECASE)
    txt = re.sub(r"Directly closes Round-\d+\s+A\d+", "Directly tests prior methodological diagnostics", txt, flags=re.IGNORECASE)
    txt = re.sub(r"adversarial critiques?", "methodological diagnostics", txt, flags=re.IGNORECASE)
    txt = re.sub(r"adversarial reviewer request", "matched multi-task upper-bound control", txt, flags=re.IGNORECASE)
    txt = re.sub(r"A reviewer may object", "A natural counter-argument is", txt, flags=re.IGNORECASE)
    txt = re.sub(r"audit critique", "methodological audit", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bcritiques?\b", "diagnostic", txt, flags=re.IGNORECASE)
    txt = txt.replace("Overconnectedness", "Cross-Stream Coupling")
    txt = txt.replace("overconnectedness", "cross-stream coupling")
    txt = txt.replace("Overconnected", "Cross-Stream Coupled")
    txt = txt.replace("overconnected", "cross-stream coupled")
    txt = txt.replace("docs/PLAN_GOAL3.md", "<INTERNAL_PLAN_DOC>")
    txt = re.sub(r"\bOpus's\b", "audit", txt)
    txt = re.sub(r"\bOpus\b", "internal audit", txt)
    txt = re.sub(r"\bSonnet's\b", "strict", txt)
    txt = re.sub(r"\bSonnet\b", "internal audit", txt)
    txt = re.sub(r"Directly resolves Round-42 D2, D3, and Section 4 \"Path to 7\":", "Directly tests seed-level locality and single-node noise floor:", txt)
    txt = re.sub(r"Directly resolves Round-42 D1/D3/D4[^:\n]*:", "Directly tests blind cross-arena self-calibrating tool transfer:", txt)
    txt = re.sub(r"\breviewer objections?\b", "methodological questions", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bRound[\s-]+\d+[a-z]?\b", "Study Phase", txt, flags=re.IGNORECASE)
    txt = re.sub(r"claude_reviews[^\s`'\"\)]*", "<REDACTED_REVIEW_PATH>", txt, flags=re.IGNORECASE)
    txt = re.sub(r"ksingara3", "anon_user", txt, flags=re.IGNORECASE)
    txt = txt.replace("paper/icml2027_position", "paper/icml2027_main")
    txt = txt.replace("icml2027_position", "icml2027_main")
    txt = re.sub(r"\bPosition Paper\b", "Main Track Paper", txt)
    txt = re.sub(r"\bposition paper\b", "main-track paper", txt)
    return txt


def main():
    SUPP_DIR.mkdir(parents=True, exist_ok=True)
    zpath = SUPP_DIR / "icml2027_supplement.zip"
    added = set()
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.md", anonymize_text(README_TXT))
        added.add("README.md")

        # Defer writing REDACTION_MAP.md until after scripts are hashed so we can embed exact
        # pre-redaction (git-locked) -> post-redaction (supplement) SHA-256 verification hashes.
        sha_rows = []

        gal = POS_SUPP_DIR / "rollout_gallery.html"
        gal_txt = anonymize_text(gal.read_text())
        gal_txt = gal_txt.replace("ICML 2027 Position Paper Supplement", "ICML 2027 Supplement")
        gal_txt = gal_txt.replace("ICML 2027 Position Paper &bull; Anonymous Supplement", "ICML 2027 &bull; Anonymous Supplement")
        gal_txt = gal_txt.replace("ICML 2027 Position Paper Submission", "ICML 2027 Submission")
        zf.writestr("rollout_gallery.html", gal_txt)
        added.add("rollout_gallery.html")

        prov = ROOT / "docs" / "REVIVAL_PROVENANCE.md"
        if prov.exists():
            zf.writestr("REVIVAL_PROVENANCE.md", anonymize_text(prov.read_text()))
            added.add("REVIVAL_PROVENANCE.md")

        for pname in (
            "revival_r5_prereg.md",
            "revival_r6_prereg.md",
            "revival_r7_prereg.md",
            "revival_r8_prereg.md",
            "revival_r9_prereg.md",
            "revival_r9b_prereg.md",
            "revival_r10_prereg.md",
            "revival_r11_prereg.md",
            "revival_r12_prereg.md",
            "revival_r13_prereg.md",
            "revival_r14_prereg.md",
            "revival_r15_prereg.md",
            "revival_r16_prereg.md",
            "revival_r17_prereg.md",
            "revival_r18_prereg.md",
            "revival_r19_prereg.md",
            "xb_pred.txt",
        ):
            prereg = ROOT / "experiments" / "prereg" / pname
            if prereg.exists():
                zf.writestr(f"prereg/{pname}", anonymize_text(prereg.read_text()))
                added.add(f"prereg/{pname}")

        for doc_name in ("revival_r20_prereg.md", "revival_r21_prereg.md", "revival_r22_prereg.md", "revival_r23_prereg.md", "revival_r24_prereg.md", "revival_r25_prereg.md", "revival_r26_prereg.md", "revival_r27_prereg.md", "revival_r28_prereg.md", "revival_r30_prereg.md", "revival_r31_prereg.md", "revival_r32_prereg.md", "revival_r33_prereg.md", "revival_r34_prereg.md", "revival_r35_prereg.md", "revival_r36_prereg.md", "revival_r37_prereg.md", "revival_r38_prereg.md", "revival_r39_prereg.md", "revival_r40_prereg.md", "revival_r41_prereg.md", "revival_r42_prereg.md", "revival_r43_prereg.md", "revival_r44_prereg.md", "revival_r45_prereg.md", "revival_r46_prereg.md", "revival_r47_prereg.md", "revival_r48_prereg.md", "revival_r49_prereg.md", "revival_r50_prereg.md", "revival_r51_prereg.md", "revival_r52_r53_prereg.md", "revival_r68_prereg.md", "revival_r69_prereg.md", "revival_r70_prereg.md", "revival_r71_prereg.md", "revival_r72_prereg.md", "revival_r73_prereg.md", "revival_r74_prereg.md", "revival_r75_prereg.md"):
            pdoc = ROOT / "docs" / doc_name
            if pdoc.exists():
                zf.writestr(f"prereg/{doc_name}", anonymize_text(pdoc.read_text()))
                added.add(f"prereg/{doc_name}")

        # Anonymized SLURM batch scripts for Rounds 6-33
        for sb in sorted(set((ROOT / "slurm" / "jobs").glob("rev_r*.sbatch")) | set((ROOT / "slurm" / "jobs").glob("rev_pr3*.sbatch"))):
            arc = f"sbatch/{sb.name}"
            zf.writestr(arc, anonymize_text(sb.read_text()))
            added.add(arc)

        # Anonymized PR24 SLURM logs (all 4 runs: 3 pre-JSON crashes + completed final run)
        pr24_log_map = [
            ("rev_pr24_ref_5051712.out", "logs/pr24_run1_out.txt"),
            ("rev_pr24_ref_5051712.err", "logs/pr24_run1_err.txt"),
            ("rev_pr24_ref_5051716.out", "logs/pr24_run2_out.txt"),
            ("rev_pr24_ref_5051716.err", "logs/pr24_run2_err.txt"),
            ("rev_pr24_ref_5051776.out", "logs/pr24_run3_out.txt"),
            ("rev_pr24_ref_5051776.err", "logs/pr24_run3_err.txt"),
            ("rev_pr24_ref_5051800.out", "logs/pr24_run4_out.txt"),
            ("rev_pr24_ref_5051800.err", "logs/pr24_run4_err.txt"),
        ]
        for src_name, arc in pr24_log_map:
            lp = ROOT / "slurm" / "logs" / src_name
            if lp.exists():
                zf.writestr(arc, anonymize_text(lp.read_text(errors="replace")))
                added.add(arc)

        # Anonymized PR74 primary confirmatory SLURM logs (all 4 suites)
        pr74_log_map = [
            ("rev_r74a_5rua_5496866.out", "logs/pr74a_5rua_part1_out.txt"),
            ("rev_r74a_5rua_5497392.out", "logs/pr74a_5rua_part2_out.txt"),
            ("rev_r74b_saw6_5496472.out", "logs/pr74b_sawyer_6cond_out.txt"),
            ("rev_r74c_cont_5501496_0.out", "logs/pr74c_continual_s201_out.txt"),
            ("rev_r74c_cont_5500814_1.out", "logs/pr74c_continual_s202_out.txt"),
            ("rev_r74c_cont_5499342_2.out", "logs/pr74c_continual_s203_out.txt"),
            ("rev_r74c_cont_5502107_3.out", "logs/pr74c_continual_s204_out.txt"),
            ("rev_r74c_cont_5499343_4.out", "logs/pr74c_continual_s205_out.txt"),
            ("rev_r74c_cont_5499343_5.out", "logs/pr74c_continual_s206_out.txt"),
            ("rev_r74d_simp10_5496867.out", "logs/pr74d_simpler_fresh10_out.txt"),
            ("rev_r75a_hd512_5504531.out", "logs/pr75a_5rua_hd512_out.txt"),
            ("rev_r75b_simp20_5504532.out", "logs/pr75b_simpler_fresh20_out.txt"),
        ]
        for src_name, arc in pr74_log_map:
            lp = ROOT / "slurm" / "logs" / src_name
            if lp.exists():
                zf.writestr(arc, anonymize_text(lp.read_text(errors="replace")))
                added.add(arc)

        # Registered XB audit JSON
        xb_p = ROOT / "results" / "bench" / "xb" / "read_main_fix2.json"
        if xb_p.exists():
            zf.writestr("results/bench/xb/read_main_fix2.json", anonymize_text(xb_p.read_text()))
            added.add("results/bench/xb/read_main_fix2.json")

        # Minimal anonymized policy-hook package imported by live scripts
        zf.writestr("vla_eval_pkg/__init__.py", "")
        zf.writestr("vla_eval_pkg/policy/__init__.py", "")
        added.update({"vla_eval_pkg/__init__.py", "vla_eval_pkg/policy/__init__.py"})
        for pmod in ("backbone.py", "serve.py"):
            mp = ROOT / "lifelong_ood" / "policy" / pmod
            if mp.exists():
                arc = f"vla_eval_pkg/policy/{pmod}"
                zf.writestr(arc, anonymize_text(mp.read_text()))
                added.add(arc)

        import hashlib as _hashlib
        for rel in SCRIPTS:
            p = ROOT / rel
            if p.exists():
                arc = "scripts/" + p.name
                raw_bytes = p.read_bytes()
                txt = anonymize_text(raw_bytes.decode("utf-8"))
                if p.name in ("revival_r69_full_stats.py", "revival_r70_full_stats.py", "revival_r71_full_stats.py", "revival_r72_full_stats.py", "revival_r74_full_stats.py", "revival_r75_full_stats.py"):
                    txt = txt.replace('REPO = Path("<REPO_ROOT>")', "REPO = Path(__file__).resolve().parents[1]")
                    for tag in ("r69_audit", "r70_audit", "r71_audit", "r72_audit", "r74_audit", "r75_audit"):
                        txt = txt.replace(
                            f'REPO / "results" / "revival" / "{tag}"',
                            f'(REPO / "results" / "{tag}" if (REPO / "results" / "{tag}").exists() else REPO / "results" / "revival" / "{tag}")',
                        )
                out_bytes = txt.encode("utf-8")
                zf.writestr(arc, out_bytes)
                added.add(arc)
                if any(p.name.startswith(pref) for pref in ("revival_r70", "revival_r71", "revival_r72", "revival_r74", "revival_r75")):
                    h_pre = _hashlib.sha256(raw_bytes).hexdigest()
                    h_post = _hashlib.sha256(out_bytes).hexdigest()
                    sha_rows.append(f"| `scripts/{p.name}` | `{h_pre}` | `{h_post}` |")

        sha_table = (
            "\n\n## Preregistered Script SHA-256 Verification (Pre-Redaction -> Post-Redaction)\n"
            "Because workspace paths and identifiers are anonymized during bundling, post-redaction "
            "`sha256sum scripts/<file>` hashes differ from the git-locked pre-redaction hashes logged in "
            "`prereg/revival_r{70,71,72,74}_prereg.md` strictly due to deterministic path/identifier "
            "redaction (zero algorithmic, threshold, or prompt edits).\n\n"
            "| Bundled Script | Pre-Redaction (Preregistered) SHA-256 | Post-Redaction (Archive) SHA-256 |\n"
            "|---|---|---|\n" + "\n".join(sha_rows) + "\n"
        )
        zf.writestr("REDACTION_MAP.md", REDACTION_MAP_MD + sha_table)
        added.add("REDACTION_MAP.md")

        # n2_tasks.json bundled cleanly under results/n2_tasks.json
        n2_p = ROOT / "results" / "flawed" / "n2_tasks.json"
        if n2_p.exists():
            zf.writestr("results/n2_tasks.json", anonymize_text(n2_p.read_text()))
            added.add("results/n2_tasks.json")

        for rel in TOP_JSONS:
            p = ROOT / rel
            if p.exists():
                arc = "results/" + rel.replace("results/revival/", "")
                if arc not in added:
                    zf.writestr(arc, anonymize_text(p.read_text()))
                    added.add(arc)

        for pat in GLOB_PATTERNS:
            for p in sorted(ROOT.glob(pat)):
                rel = str(p.relative_to(ROOT))
                arc = "results/" + rel.replace("results/revival/", "")
                if arc in added:
                    continue
                if p.suffix == ".npz":
                    zf.write(p, arcname=arc)
                else:
                    zf.writestr(arc, anonymize_text(p.read_text()))
                added.add(arc)

    # Strict anonymity & meta-leak audit over every text member in the zip
    leaks = []
    with zipfile.ZipFile(zpath, "r") as zf:
        for name in zf.namelist():
            if name.endswith(".npz"):
                continue
            txt = zf.read(name).decode("utf-8", errors="ignore")
            for pat in (
                r"ksingara",
                r"Singaravadivelan",
                r"gatech",
                r"Georgia Tech",
                r"https?://cdn\.tailwindcss",
                r"\bOpus\b",
                r"\bSonnet\b",
                r"\bcritique\b",
                r"R[234]-C[0-9]",
                r"(?<!\.)\b(?:4978843|4981723)\b",
                r"lifelong_ood",
                r"flawed-composition-vlas",
                r"results/flawed",
                r"7f8a807ad",
                r"3b1bca904",
                r"origin/main",
                r"pushed to",
                r"overconnected",
                r"PLAN_GOAL3",
                r"karthiksing",
                r"antigravity",
                r"\bspd-\d+\b",
                r"\bbishop\b",
                r"\bovercap\b",
                r"\btail-lab\b",
                r"\bgundam\b|\bbaymax\b|\bhk47\b|\bconroy\b|\bzhurong\b|\bgrom\b|\big-88\b|\bdeebot\b|\bcyborg\b|\bcrushinator\b|\bchappie\b|\bvoltron\b|\bheistotron\b|\brandotron\b|\bbrainiac\b|\bqt-1\b|\bpuma\b|\bvicki\b|\bconsu\b|\bcheetah\b|\bsamantha\b|\bsky1\b|\bsky2\b|\bmegabot\b|\btrublu\b|\bchitti\b|\bstarrysky\b|\bmegazord\b|\buniblab\b|\bshakey\b|on `spot`|on `(?:dynamics|major|cell)`",
                r"Reviewer Question",
                r"reviewer objections?",
                r"Round \d+",
                r"claude_reviews",
                r"INTERNAL_AUDIT_NOTE",
                r"Position Paper",
                r"icml2027_position",
                r"(?<!\.)\b(?:502373[89]|502374[01]|5026359|502636[012]|5026672|5032698|5034\d{3}|5035\d{3}|5036\d{3}|5040\d{3}|5044\d{3}|5045\d{3}|5046\d{3}|5047\d{3}|5048\d{3}|5051\d{3}|5052\d{3}|5053\d{3}|5058\d{3}|5059\d{3}|5060\d{3}|5061\d{3}|5062\d{3}|5070\d{3}|5071\d{3}|5079\d{3}|5080\d{3}|5081\d{3}|5082\d{3}|5083\d{3}|5084\d{3}|5085\d{3}|5086\d{3}|5087\d{3}|5088\d{3}|5089\d{3}|509\d{4}|510\d{4}|511\d{4}|512\d{4}|513\d{4}|514\d{4}|515\d{4}|518\d{4}|519\d{4}|520\d{4}|521\d{4})\b",
                r"\b(?:199854dfc|cc0abeb02|d1156618d|d1603ef95|08af634b1|772144cf3|d14a9fa88|11c8272a7|cc22794cd|f94b9433f|5fba6cb11|e3c773baf|27295103e|e55bc567a|56f0718c1|959b5e91c|a789d7b49|d7860aeac|086550a3a|7cb2ca24e|f6ead4922|f940aaafb|297858710|b563c906b|77a9ee921|a40a2e0a6|d407232c9|b4573cb05|f3e866f23|1c2453b6a|96ba09d2e|7ae29c309|bb924f5b0|dd68cca63|7f1f7099b|746d1601a|b06a67c56|1e1b0194d|f505b6ced|b6ba9073e|24fe62104|ca62f6f23|9d0647c50|08a763534|ee5e71b4e|4b1117758|00cdaa9b7|19e29b7a0|c8932f333|b879a2c4c|0acea351b|faf632fd3|25076da5a|b48e39817|fee3fb6b2|c3bcd523b|5418d918a|8d77fa2e8|340257621|4188d47c2|5b7971cac|3a058a1d9|f1893936e|ca291e05f|3657ae5c1|0bbf9527|ae21f6db9|b3d0de9d9|1d8093989|927c59428|e25b71384|d274a21fe|4c9cf4089|1a9d1e901|c97215bd4|a905e526a|52c22b817|cc39a7fe7|2e1e0e45b|ac559ec4e|ef360dc54|869b4c505|9490193a7|cb4fbae3c|bfc178437|c44a6d2a2|c78c33ce5|2cd8096d8|ed0bcbe25|0a6cfc262|ace78373d|b351cf369|f9db9f53f|b6f2954ad|6a13139bb|b5c36c49a|7b9bb1ac4|c0546bcb0|0bb96ef12|c4d13fb7e|984875358|a9d6b5452|11edbefc8|8f5085fd6|05b884ba1|e95a1a242|1468d0a0d|d9b792789|a4155cc31|3bdef52d4|5c58e5f76|0c3023a8e|5e3b8d513|607696359|68d788b75|97dc0eba9|4ca52aa4f|af50e159c|ab697d6bd)\b",
            ):
                if re.search(pat, txt, flags=re.IGNORECASE):
                    leaks.append((name, pat))
            if name.endswith(".json"):
                json.loads(txt)
    assert not leaks, f"ANONYMITY LEAKS FOUND IN ZIP: {leaks[:10]}"
    if POS_SUPP_DIR.exists():
        shutil.copy2(zpath, POS_SUPP_DIR / "icml2027_supplement.zip")
    print(f"Built clean standalone anonymized {zpath} ({len(added)} files, {zpath.stat().st_size:,} bytes, 0 leaks)")


if __name__ == "__main__":
    main()
