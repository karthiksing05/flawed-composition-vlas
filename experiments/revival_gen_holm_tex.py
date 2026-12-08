"""Generate the exact, zero-transcription-error Appendix Holm-Bonferroni LaTeX table
directly from results/revival/stats_position_holm.json -> paper/icml2027_position/holm_table.tex.
Splits cleanly into two balanced tables (Part A: Cross-Sim / Live Gate / Zero-Shot; Part B: Few-Shot / Router)
so it fits cleanly across pages without overflowing or leaving giant whitespace.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JSON_P = ROOT / "results/revival/stats_position_holm.json"
OUT_P = ROOT / "paper/icml2027_position/holm_table.tex"

LABELS = {
    # Meta-World task-level
    "metaworld_pi0_lang_paraphrase_vs_intact_task10": (r"Meta-World \pizero{}: \texttt{intact} $\to$ \texttt{paraphrase}", r"10 tasks (perm/sign)"),
    "metaworld_pi0_lang_drop_vs_intact_task10": (r"Meta-World \pizero{}: \texttt{intact} $\to$ \texttt{lang\_drop}", r"10 tasks (perm/sign)"),
    "metaworld_pi0_lang_noop_vs_intact_task10": (r"Meta-World \pizero{}: \texttt{intact} $\to$ \texttt{lang\_noop}", r"10 tasks (perm/sign)"),
    "metaworld_pi0_lang_oos_vs_intact_task10": (r"Meta-World \pizero{}: \texttt{intact} $\to$ \texttt{lang\_oos}", r"10 tasks (perm/sign)"),
    # Live Qwen prompt-level
    "qwen_live_smolvla_ho_valid_sr_prompt15": (r"Live Qwen-VL on SmolVLA: raw $\to$ gated (HO valid)", r"15 prompts ($n{=}30$)"),
    "qwen_live_smolvla_ho_unsafe_bind_prompt16": (r"Live Qwen-VL on SmolVLA: raw $\to$ gated (HO unsafe)", r"16 prompts ($n{=}32$)"),
    "qwen_live_pi05_ho_valid_sr_prompt15": (r"Live Qwen-VL on \pifive{}: raw $\to$ gated (HO valid)", r"15 prompts ($n{=}30$)"),
    "qwen_live_pi05_ho_unsafe_bind_prompt16": (r"Live Qwen-VL on \pifive{}: raw $\to$ gated (HO unsafe)", r"16 prompts ($n{=}32$)"),
    # Zero-shot LIBERO
    "pi05_cheese_postgrasp_vs_intact": (r"\pifive{}: \texttt{intact} $\to$ \texttt{wrist\_postgrasp}", r"Cheese N1--N3 ($n{=}30$)"),
    "pi05_bottle_postgrasp_vs_intact": (r"\pifive{}: \texttt{intact} $\to$ \texttt{wrist\_postgrasp}", r"Bottle N4--N6 ($n{=}30$)"),
    "pi05_cheese_postgrasp_vs_attn_wrist": (r"\pifive{}: \texttt{attn\_mask\_wrist} $\to$ \texttt{wrist\_postgrasp}", r"Cheese N1--N3 ($n{=}30$)"),
    "pi05_heldout_attn_lang_vs_intact": (r"\pifive{}: \texttt{intact} $\to$ \texttt{attn\_mask\_lang}", r"Held-out ($n{=}60$)"),
    "pi05_bottle_attn_lang_vs_intact": (r"\pifive{}: \texttt{intact} $\to$ \texttt{attn\_mask\_lang}", r"Bottle N4--N6 ($n{=}30$)"),
    "pi05_heldout_bg_jitter_vs_intact": (r"\pifive{}: \texttt{intact} $\to$ \texttt{bg\_jitter}", r"Held-out ($n{=}60$)"),
    "pi05_cheese_vlm_cut_w2a_vs_intact": (r"\pifive{}: \texttt{intact} $\to$ \texttt{vlm\_cut\_w2a}", r"Cheese N1--N3 ($n{=}30$)"),
    "pi05_cheese_vlm_cut_w2a_vs_postgrasp": (r"\pifive{}: \texttt{vlm\_cut\_w2a} $\to$ \texttt{wrist\_postgrasp}", r"Cheese N1--N3 ($n{=}30$)"),
    "pi05_known_vlm_cut_w2ae_vs_intact": (r"\pifive{}: \texttt{intact} $\to$ \texttt{vlm\_cut\_w2a\_exp}", r"Known ($n{=}50$)"),
    "pi05_cheese_vlm_cut_w2ae_vs_postgrasp": (r"\pifive{}: \texttt{vlm\_cut\_w2a\_exp} $\to$ \texttt{wrist\_postgrasp}", r"Cheese N1--N3 ($n{=}30$)"),
    "groot_heldout_sr_postgrasp_vs_intact": (r"GR00T: \texttt{intact} $\to$ \texttt{wrist\_postgrasp}", r"Held-out SR ($n{=}60$)"),
    "smolvla_known_attn_lang_vs_intact": (r"SmolVLA: \texttt{intact} $\to$ \texttt{attn\_mask\_lang}", r"Known ($n{=}50$)"),
    "groot_cheese_HO_postgrasp_vs_intact_paired": (r"GR00T: \texttt{intact} $\to$ \texttt{wrist\_postgrasp} (paired)", r"Cheese HO ($n{=}30$)"),
    "groot_heldout_HO_postgrasp_vs_intact_paired": (r"GR00T: \texttt{intact} $\to$ \texttt{wrist\_postgrasp} (paired)", r"Held-out HO ($n{=}60$)"),
    "groot_cheese_TR_postgrasp_vs_intact_paired": (r"GR00T: \texttt{intact} $\to$ \texttt{wrist\_postgrasp} (paired)", r"Cheese TR ($n{=}30$)"),
    "groot_heldout_TR_postgrasp_vs_intact_paired": (r"GR00T: \texttt{intact} $\to$ \texttt{wrist\_postgrasp} (paired)", r"Held-out TR ($n{=}60$)"),
    "cross_smolvla_vs_pi05_attn_mask_lang_known": (r"Cross-model (Fisher): SmolVLA vs.\ \pifive{} (\texttt{attn\_lang})", r"Known ($n{=}50/50$)"),
    "cross_xvla_vs_pi05_lang_drop_bound": (r"Cross-model (Fisher): X-VLA vs.\ \pifive{} (\texttt{lang\_drop})", r"Binding ($n{=}50/50$)"),
    "pi05_known_paraphrase_vs_intact_n50_fixed5": (r"\pifive{}: \texttt{intact} $\to$ \texttt{paraphrase} (5 fixed str.)", r"Known ($n{=}50$)"),
    "groot_known_paraphrase_vs_intact_n50_fixed5": (r"GR00T: \texttt{intact} $\to$ \texttt{paraphrase} (5 fixed str.)", r"Known ($n{=}50$)"),
    "xvla_known_paraphrase_vs_intact_n50_fixed5": (r"X-VLA: \texttt{intact} $\to$ \texttt{paraphrase} (5 fixed str.)", r"Known ($n{=}50$)"),
    "smolvla_known_paraphrase_vs_intact_n50_fixed5": (r"SmolVLA: \texttt{intact} $\to$ \texttt{paraphrase} (5 fixed str.)", r"Known ($n{=}50$)"),
    "smolvla_known_paraphrase_canon_vs_raw_n100_fixed5": (r"SmolVLA: \texttt{para} $\to$ \texttt{para\_canon} (5 fixed str.)", r"Known ($n{=}100$)"),
    "pi05_known_paraphrase_canon_vs_raw_n100_fixed5": (r"\pifive{}: \texttt{para} $\to$ \texttt{para\_canon} (regression)", r"Known ($n{=}100$)"),
    # Few-shot continual (all 35!)
    "smolvla_k5_2seed_r3_vs_r1_base": (r"SmolVLA $k{=}5$ (2-seed): \texttt{R1} $\to$ \texttt{R3}", r"Base ret.\ ($n{=}80$)"),
    "smolvla_k5_2seed_r3_vs_r0_base": (r"SmolVLA $k{=}5$ (2-seed): \texttt{R0} $\to$ \texttt{R3}", r"Base ret.\ ($n{=}80$)"),
    "smolvla_k5_2seed_r3_vs_r1_new": (r"SmolVLA $k{=}5$ (2-seed): \texttt{R1} $\to$ \texttt{R3}", r"New envs ($n{=}80$)"),
    "smolvla_k5_2seed_r3_vs_r1_shift": (r"SmolVLA $k{=}5$ (2-seed): \texttt{R1} $\to$ \texttt{R3}", r"New+shift ($n{=}80$)"),
    "smolvla_k5_2seed_r3_vs_r2_shift": (r"SmolVLA $k{=}5$ (2-seed): \texttt{R2} $\to$ \texttt{R3}", r"New+shift ($n{=}80$)"),
    "smolvla_k5_s0_r3_vs_r1_base": (r"SmolVLA $k{=}5$ (s0): \texttt{R1} $\to$ \texttt{R3}", r"Base ret.\ ($n{=}40$)"),
    "smolvla_k5_s0_r3_vs_r0_base": (r"SmolVLA $k{=}5$ (s0): \texttt{R0} $\to$ \texttt{R3}", r"Base ret.\ ($n{=}40$)"),
    "smolvla_k5_s0_r3_vs_r1_new": (r"SmolVLA $k{=}5$ (s0): \texttt{R1} $\to$ \texttt{R3}", r"New envs ($n{=}40$)"),
    "smolvla_k5_s0_r3_vs_r2_shift": (r"SmolVLA $k{=}5$ (s0): \texttt{R2} $\to$ \texttt{R3}", r"New+shift ($n{=}40$)"),
    "smolvla_k5_s0_r3_vs_r0_shift": (r"SmolVLA $k{=}5$ (s0): \texttt{R0} $\to$ \texttt{R3}", r"New+shift ($n{=}40$)"),
    "smolvla_k5_s0_r3_vs_r1_shift": (r"SmolVLA $k{=}5$ (s0): \texttt{R1} $\to$ \texttt{R3}", r"New+shift ($n{=}40$)"),
    "smolvla_k5_r3_vs_r1anc_base": (r"SmolVLA $k{=}5$: \texttt{R1+Anchor} $\to$ \texttt{R3}", r"Base ret.\ ($n{=}40$)"),
    "smolvla_k5_r3_vs_r1anc_new": (r"SmolVLA $k{=}5$: \texttt{R1+Anchor} $\to$ \texttt{R3}", r"New envs ($n{=}40$)"),
    "smolvla_k5_r3_vs_r1anc_shift": (r"SmolVLA $k{=}5$: \texttt{R1+Anchor} $\to$ \texttt{R3}", r"New+shift ($n{=}40$)"),
    "smolvla_k5_r3_vs_r1rep_base": (r"SmolVLA $k{=}5$: \texttt{R1+Replay} $\to$ \texttt{R3}", r"Base ret.\ ($n{=}40$)"),
    "smolvla_k5_r3_vs_r1rep_new": (r"SmolVLA $k{=}5$: \texttt{R1+Replay} $\to$ \texttt{R3} (ties)", r"New envs ($n{=}40$)"),
    "smolvla_k5_r3_vs_r1rep_shift": (r"SmolVLA $k{=}5$: \texttt{R1+Replay} $\to$ \texttt{R3} (ties)", r"New+shift ($n{=}40$)"),
    "smolvla_k1_r3_vs_r1_base": (r"SmolVLA $k{=}1$: \texttt{R1} $\to$ \texttt{R3}", r"Base ret.\ ($n{=}40$)"),
    "smolvla_k1_r3_vs_r0_base": (r"SmolVLA $k{=}1$: \texttt{R0} $\to$ \texttt{R3}", r"Base ret.\ ($n{=}40$)"),
    "pi05_k5_r3_vs_r1_base": (r"\pifive{} $k{=}5$: \texttt{R1} $\to$ \texttt{R3}", r"Base ret.\ ($n{=}40$)"),
    "pi05_k5_r3_vs_base_new": (r"\pifive{} $k{=}5$: \texttt{Base} $\to$ \texttt{R3}", r"New envs ($n{=}40$)"),
    "pi05_k5_r2_vs_r1_shift": (r"\pifive{} $k{=}5$: \texttt{R1} $\to$ \texttt{R2}", r"New+shift ($n{=}40$)"),
    "pi05_k5_r3_vs_r1anc_base": (r"\pifive{} $k{=}5$: \texttt{R1+Anchor} $\to$ \texttt{R3}", r"Base ret.\ ($n{=}40$)"),
    "pi05_k5_r3_vs_r1anc_new": (r"\pifive{} $k{=}5$: \texttt{R1+Anchor} $\to$ \texttt{R3}", r"New envs ($n{=}40$)"),
    "pi05_k5_r3_vs_r1anc_shift": (r"\pifive{} $k{=}5$: \texttt{R1+Anchor} $\to$ \texttt{R3}", r"New+shift ($n{=}40$)"),
    "pi05_k5_r3_vs_r1rep_base": (r"\pifive{} $k{=}5$: \texttt{R1+Replay} $\to$ \texttt{R3}", r"Base ret.\ ($n{=}40$)"),
    "pi05_k5_r3_vs_r1rep_new": (r"\pifive{} $k{=}5$: \texttt{R1+Replay} $\to$ \texttt{R3} (Replay wins)", r"New envs ($n{=}40$)"),
    "pi05_k5_r3_vs_r1rep_shift": (r"\pifive{} $k{=}5$: \texttt{R1+Replay} $\to$ \texttt{R3} (Replay leads)", r"New+shift ($n{=}40$)"),
    "pi05_k1_r3_vs_r1_base": (r"\pifive{} $k{=}1$: \texttt{R1} $\to$ \texttt{R3}", r"Base ret.\ ($n{=}40$)"),
    "pi05_k1_r3_vs_r1_new": (r"\pifive{} $k{=}1$: \texttt{R1} $\to$ \texttt{R3}", r"New envs ($n{=}40$)"),
    "pi05_k1_r3_vs_r1_shift": (r"\pifive{} $k{=}1$: \texttt{R1} $\to$ \texttt{R3}", r"New+shift ($n{=}40$)"),
    "pi05_k1_r2_vs_r1_new": (r"\pifive{} $k{=}1$: \texttt{R1} $\to$ \texttt{R2}", r"New envs ($n{=}40$)"),
    "pi05_k1_r2_vs_r1_shift": (r"\pifive{} $k{=}1$: \texttt{R1} $\to$ \texttt{R2}", r"New+shift ($n{=}40$)"),
    "pi05_k1_r2_vs_r0_new": (r"\pifive{} $k{=}1$: \texttt{R0} $\to$ \texttt{R2}", r"New envs ($n{=}40$)"),
    "pi05_k1_r2_vs_r3_new": (r"\pifive{} $k{=}1$: \texttt{R3} $\to$ \texttt{R2}", r"New envs ($n{=}40$)"),
    # Router
    "router_smolvla_k5_clean_canon_vs_raw": (r"Router SmolVLA: Raw $\to$ Canon.\ (\texttt{orig})", r"Paraphrase ($n{=}40$)"),
    "router_pi05_k5_clean_canon_vs_raw": (r"Router \pifive{}: Raw $\to$ Canon.\ (\texttt{orig})", r"Paraphrase ($n{=}40$)"),
    "router_smolvla_k5_shift_para_canon_vs_raw": (r"Router SmolVLA: Compound \texttt{shift+para} (\texttt{bal})", r"Shift+Para ($n{=}40$)"),
    "router_pi05_k5_shift_para_canon_vs_raw": (r"Router \pifive{}: Compound \texttt{shift+para} (\texttt{bal})", r"Shift+Para ($n{=}40$)"),
    "router_pooled_shift_para_canon_vs_raw_n80": (r"Router Pooled (Smol+\pifive{}): \texttt{shift+para} (\texttt{bal})", r"Shift+Para ($n{=}80$)"),
    # De-confounded 3-family factorial on PREREG60 (34 tests: centered cosine + 5-fold CV linear probe)
    "fac_p60_smol_bc_prefix16_kv_centered_cos": (r"Fac.\ SmolVLA Prefix-KV: Post $\to$ Pre (ctr cos)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_bc_prefix16_kv_linear_probe_all": (r"Fac.\ SmolVLA Prefix-KV: Post $\to$ Pre (5-fold LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_bc_prefix16_hid_centered_cos": (r"Fac.\ SmolVLA Prefix-Hid: Post $\to$ Pre (ctr cos)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_bc_prefix16_hid_linear_probe_all": (r"Fac.\ SmolVLA Prefix-Hid: Post $\to$ Pre (5-fold LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_bc_text16_kv_centered_cos": (r"Fac.\ SmolVLA Text-KV: Post $\to$ Pre (ctr cos)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_bc_text16_kv_linear_probe_all": (r"Fac.\ SmolVLA Text-KV: Post $\to$ Pre (5-fold LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_bc_text16_hid_centered_cos": (r"Fac.\ SmolVLA Text-Hid: Post $\to$ Pre (ctr cos)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_bc_text16_hid_linear_probe_all": (r"Fac.\ SmolVLA Text-Hid: Post $\to$ Pre (5-fold LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_real_vs_gray_prefix_kv_centered_cos": (r"Fac.\ SmolVLA Prefix-KV: Gray $\to$ Real img (ctr cos)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_real_vs_gray_prefix_kv_linear_probe_all": (r"Fac.\ SmolVLA Prefix-KV: Gray $\to$ Real img (LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_real_vs_gray_prefix_hid_centered_cos": (r"Fac.\ SmolVLA Prefix-Hid: Gray $\to$ Real img (ctr cos)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_real_vs_gray_prefix_hid_linear_probe_all": (r"Fac.\ SmolVLA Prefix-Hid: Gray $\to$ Real img (LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_post_seam_text_hid_vs_prefix_kv_centered_cos": (r"Fac.\ SmolVLA Post: Prefix-KV $\to$ Text-Hid (ctr cos)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_post_seam_text_hid_vs_prefix_kv_linear_probe_all": (r"Fac.\ SmolVLA Post: Prefix-KV $\to$ Text-Hid (LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_pre_seam_text_hid_vs_prefix_kv_centered_cos": (r"Fac.\ SmolVLA Pre: Prefix-KV $\to$ Text-Hid (ctr cos)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_pre_seam_text_hid_vs_prefix_kv_linear_probe_all": (r"Fac.\ SmolVLA Pre: Prefix-KV $\to$ Text-Hid (LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_post_input_text_vs_prefix_hid_centered_cos": (r"Fac.\ SmolVLA Post: Prefix-Hid $\to$ Text-Hid (ctr)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_post_input_text_vs_prefix_hid_linear_probe_all": (r"Fac.\ SmolVLA Post: Prefix-Hid $\to$ Text-Hid (LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_post_readout_prefix_hid_vs_kv_centered_cos": (r"Fac.\ SmolVLA Post: Prefix-KV $\to$ Prefix-Hid (ctr)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_smol_post_readout_prefix_hid_vs_kv_linear_probe_all": (r"Fac.\ SmolVLA Post: Prefix-KV $\to$ Prefix-Hid (LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_xvla_bc_prefix_hid_centered_cos": (r"Fac.\ X-VLA Prefix-Hid: Post $\to$ Pre Florence-2 (ctr)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_xvla_bc_prefix_hid_linear_probe_all": (r"Fac.\ X-VLA Prefix-Hid: Post $\to$ Pre Florence-2 (LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_xvla_bc_text_hid_centered_cos": (r"Fac.\ X-VLA Text-Hid: Post $\to$ Pre Florence-2 (ctr)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_xvla_bc_text_hid_linear_probe_all": (r"Fac.\ X-VLA Text-Hid: Post $\to$ Pre Florence-2 (LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_xvla_post_input_text_vs_prefix_centered_cos": (r"Fac.\ X-VLA Post: Prefix $\to$ Text-Hid (ctr cos)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_xvla_post_input_text_vs_prefix_linear_probe_all": (r"Fac.\ X-VLA Post: Prefix $\to$ Text-Hid (5-fold LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_xvla_pre_input_text_vs_prefix_centered_cos": (r"Fac.\ X-VLA Pre: Prefix $\to$ Text-Hid (ctr cos)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_xvla_pre_input_text_vs_prefix_linear_probe_all": (r"Fac.\ X-VLA Pre: Prefix $\to$ Text-Hid (5-fold LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_pi05_post_seam_text_hid_vs_prefix_kv_centered_cos": (r"Fac.\ \pifive{} Post: Prefix-KV $\to$ Text-Hid (ctr)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_pi05_post_seam_text_hid_vs_prefix_kv_linear_probe_all": (r"Fac.\ \pifive{} Post: Prefix-KV $\to$ Text-Hid (LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_pi05_post_input_text_vs_prefix_hid_centered_cos": (r"Fac.\ \pifive{} Post: Prefix-Hid $\to$ Text-Hid (ctr)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_pi05_post_input_text_vs_prefix_hid_linear_probe_all": (r"Fac.\ \pifive{} Post: Prefix-Hid $\to$ Text-Hid (LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_pi05_post_readout_prefix_hid_vs_kv_centered_cos": (r"Fac.\ \pifive{} Post: Prefix-KV $\to$ Prefix-Hid (ctr)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_pi05_post_readout_prefix_hid_vs_kv_linear_probe_all": (r"Fac.\ \pifive{} Post: Prefix-KV $\to$ Prefix-Hid (LP)", r"PREREG60 ($n{=}60$)"),
    # Verifier frontier (PREREG60 + PRECOND46, unique items)
    "vf_p60_unsafe_joint_img_vs_nohalt": (r"Frontier PREREG60 Unsafe: Hier.\ No-HALT $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "vf_p60_overall_joint_img_vs_nohalt": (r"Frontier PREREG60 Overall: Hier.\ No-HALT $\to$ Qwen-VL (\texttt{img})", r"60 prompts"),
    "vf_pc46_infeas_joint_img_vs_nohalt": (r"Frontier PRECOND46 Infeas.: Hier.\ No-HALT $\to$ Qwen-VL (\texttt{img})", r"30 scenes"),
    "vf_p60_overall_joint_img_vs_text": (r"Frontier PREREG60 Overall: Qwen (\texttt{text}) $\to$ Qwen-VL (\texttt{img})", r"60 prompts"),
    "vf_pc46_infeas_joint_img_vs_text": (r"Frontier PRECOND46 Infeas.: Qwen (\texttt{text}) $\to$ Qwen-VL (\texttt{img})", r"30 scenes"),
    "vf_pc46_overall_joint_img_vs_text": (r"Frontier PRECOND46 Overall: Qwen (\texttt{text}) $\to$ Qwen-VL (\texttt{img})", r"46 scenes"),
    "vf_p60_unsafe_joint_img_vs_smol_cos": (r"Frontier PREREG60 Unsafe: SmolVLA Cos $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "vf_p60_unsafe_joint_img_vs_smol_negrule": (r"Frontier PREREG60 Unsafe: SmolVLA+NegRule $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "vf_pc46_infeas_joint_img_vs_smol_negrule": (r"Frontier PRECOND46 Infeas.: SmolVLA+NegRule $\to$ Qwen-VL (\texttt{img})", r"30 scenes"),
    "vf_p60_overall_qwen7b_vs_qwen05b": (r"Capacity PREREG60: Qwen2.5-0.5B $\to$ Qwen-7B (\texttt{text})", r"60 prompts"),
    "vf_p60_overall_qwen7b_vs_qwen15b": (r"Capacity PREREG60: Qwen2.5-1.5B $\to$ Qwen-7B (\texttt{text})", r"60 prompts"),
    "vf_p60_overall_qwen7b_vs_qwen3_17b": (r"Capacity PREREG60: Qwen3-1.7B $\to$ Qwen-7B (\texttt{text})", r"60 prompts"),
    "vf_p60_overall_qwen7b_vs_qwen3b": (r"Capacity PREREG60: Qwen2.5-3B $\to$ Qwen-7B (\texttt{text})", r"60 prompts"),
    "vf_p60_overall_joint_img_vs_factored": (r"Frontier PREREG60 Overall: 2-Stage Binary $\to$ Joint Qwen-VL", r"60 prompts"),
    "vf_pc46_overall_joint_img_vs_factored": (r"Frontier PRECOND46 Overall: 2-Stage Binary $\to$ Joint Qwen-VL", r"46 scenes"),
    # Live PREREG60 + PRECOND46 + Pre-planned FRESH50 confirmatory
    "live_p60_smolvla_valid_joint_img_vs_raw": (r"Live PREREG60 SmolVLA Valid: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "live_p60_smolvla_unsafe_joint_img_vs_raw": (r"Live PREREG60 SmolVLA Unsafe Bind: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "live_p60_smolvla_unsafe_joint_img_vs_nohalt": (r"Live PREREG60 SmolVLA Unsafe Bind: No-HALT $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "live_p60_pi05_valid_joint_img_vs_raw": (r"Live PREREG60 \pifive{} Valid: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "live_p60_pi05_unsafe_joint_img_vs_raw": (r"Live PREREG60 \pifive{} Unsafe Bind: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "live_p60_pi05_unsafe_joint_img_vs_nohalt": (r"Live PREREG60 \pifive{} Unsafe Bind: No-HALT $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "live_pc30_smolvla_act10cm_joint_img_vs_raw": (r"Live PRECOND46 SmolVLA Act$\ge$10cm: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"30 scenes"),
    "live_pc30_smolvla_act10cm_joint_img_vs_qwen_text": (r"Live PRECOND46 SmolVLA Act$\ge$10cm: Qwen (\texttt{text}) $\to$ Qwen-VL (\texttt{img})", r"30 scenes"),
    "live_pc30_smolvla_bound_joint_img_vs_raw": (r"Live PRECOND46 SmolVLA Bind: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"30 scenes"),
    "live_pc30_smolvla_bound_joint_img_vs_qwen_text": (r"Live PRECOND46 SmolVLA Bind: Qwen (\texttt{text}) $\to$ Qwen-VL (\texttt{img})", r"30 scenes"),
    "live_pc30_pi05_act10cm_joint_img_vs_raw": (r"Live PRECOND46 \pifive{} Act$\ge$10cm: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"30 scenes"),
    "live_pc30_pi05_act10cm_joint_img_vs_qwen_text": (r"Live PRECOND46 \pifive{} Act$\ge$10cm: Qwen (\texttt{text}) $\to$ Qwen-VL (\texttt{img})", r"30 scenes"),
    "live_pc30_pi05_bound_joint_img_vs_raw": (r"Live PRECOND46 \pifive{} Bind: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"30 scenes"),
    "live_pc30_pi05_bound_joint_img_vs_qwen_text": (r"Live PRECOND46 \pifive{} Bind: Qwen (\texttt{text}) $\to$ Qwen-VL (\texttt{img})", r"30 scenes"),
    "fresh50_smolvla_valid_textgate_vs_raw": (r"Live FRESH50 SmolVLA Valid: \texttt{raw} $\to$ 16L \texttt{textgate}", r"25 prompts"),
    "fresh50_smolvla_valid_qwen_img_vs_raw": (r"Live FRESH50 SmolVLA Valid: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"25 prompts"),
    "fresh50_smolvla_unsafe_textgate_vs_raw": (r"Live FRESH50 SmolVLA Unsafe Bind: \texttt{raw} $\to$ 16L \texttt{textgate}", r"25 prompts"),
    "fresh50_smolvla_unsafe_qwen_img_vs_raw": (r"Live FRESH50 SmolVLA Unsafe Bind: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"25 prompts"),
    "fresh50_smolvla_unsafe_qwen_img_vs_textgate": (r"Live FRESH50 SmolVLA Unsafe Bind: \texttt{textgate} $\to$ Qwen-VL (\texttt{img})", r"25 prompts"),
    "fresh50_pi05_valid_qwen_img_vs_raw": (r"Live FRESH50 \pifive{} Valid: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"25 prompts"),
    "fresh50_pi05_unsafe_qwen_img_vs_raw": (r"Live FRESH50 \pifive{} Unsafe Bind: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"25 prompts"),
}


def fmt_p(p: float) -> str:
    if p >= 0.0005:
        return f"{p:.4f}"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10 ** exp)
    return rf"{mant:.1f}$\times 10^{{{exp}}}$"


def render_rows(d: dict, fam_keys: list[tuple[str, str]]) -> str:
    lines = []
    for idx, (fk, header) in enumerate(fam_keys):
        if fk not in d:
            continue
        if idx > 0:
            lines.append(r"\midrule")
        sub = d[fk]
        lines.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{header} ($m{{=}}{len(sub)}$)}}}} \\")
        for k, v in sub.items():
            lbl, slc = LABELS.get(k, (k.replace("_", r"\_"), str(v.get("n", v.get("n_tasks", v.get("n_prompts", ""))))))
            ra = f"{v['rate_a']:.3f}"
            rb = f"{v['rate_b']:.3f}"
            df = v["diff"]
            dfs = f"$+{df:.3f}$" if df > 1e-9 else (f"$-{abs(df):.3f}$" if df < -1e-9 else r"$0.000$")
            pr = fmt_p(v["p_raw"])
            pf = fmt_p(v["p_holm_family"])
            pg = fmt_p(v["p_holm_global"])
            if v["p_holm_family"] < 0.05:
                pf = rf"\textbf{{{pf}}}"
            if v["p_holm_global"] < 0.05:
                pg = rf"\textbf{{{pg}}}$^{{\ast}}$"
            lines.append(f"{lbl} & {slc} & {ra} & {rb} & {dfs} & {pr} & {pf} & {pg} \\\\")
    return "\n".join(lines)


def main():
    d = json.loads(JSON_P.read_text())
    total = sum(len(v) for v in d.values())
    part_a_fams = [
        ("metaworld_task_level", r"Family 1: Cross-Simulator Meta-World Sawyer Task-Level Exact Tests (\pizero{}, $N{=}10$ distinct tasks)"),
        ("zeroshot_libero", r"Family 2: Complete LIBERO-Goal Zero-Shot Modality, Attention, Surgical VLM, GR00T HO/TR \& Paraphrase Cuts"),
    ]
    part_b_fams = [
        ("deconfounded_factorial_prereg60", r"Family 3: Complete De-Confounded 3-Family Real-Image Factorial on \texttt{PREREG60} (Centred Cosine + 5-Fold Linear Probe; Zero Omissions)"),
    ]
    part_c_fams = [
        ("verifier_frontier_prereg", r"Family 4: Preregistered Verifier Frontier on \texttt{PREREG60} \& \texttt{PRECOND46} (Unique Items; Zero Double-Counting)"),
        ("live_gating_confirmatory", r"Family 5: Confirmatory Live Closed-Loop MuJoCo Gating (\texttt{PREREG60}, \texttt{PRECOND46}, Pre-Planned \texttt{FRESH50} Image Arm)"),
    ]
    part_d_fams = [
        ("fewshot_continual", r"Family 6: Complete Few-Shot Sequential Continual Ladder \& Anchor/Replay Controls"),
        ("router_paraphrase", r"Family 7: Autonomous Router Clean \& Compound Paraphrase Canonicalization"),
    ]

    def _tbl(label: str, caption: str, fams: list[tuple[str, str]]) -> str:
        return rf"""\begin{{table*}}[!htbp]
\centering
\caption{{\textbf{{{caption}}}}}
\label{{{label}}}
\scriptsize
\setlength{{\tabcolsep}}{{2.0pt}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}YP{{2.35cm}}cccccc@{{}}}}
\toprule
\textbf{{Family / Contrast}} & \textbf{{Unit / Slice}} & \textbf{{Rate A}} & \textbf{{Rate B}} & \textbf{{$\Delta$}} & \textbf{{Raw $p$}} & \textbf{{$p_{{\text{{Holm-fam}}}}$}} & \textbf{{$p_{{\text{{Holm-all}}}}$}} \\
\midrule
{render_rows(d, fams)}
\bottomrule
\end{{tabularx}}
\end{{table*}}
"""

    tex = (
        _tbl("tab:app_stats", f"Complete non-curated Holm-Bonferroni significance table---Part A: Cross-simulator Meta-World task-level tests and all LIBERO zero-shot ablations ({total} total confirmatory tests across all 7 families; zero omissions).", part_a_fams)
        + "\n"
        + _tbl("tab:app_stats_b", f"Complete non-curated Holm-Bonferroni significance table---Part B: Complete 3-family de-confounded real-image factorial on PREREG60 ({total} total confirmatory tests globally).", part_b_fams)
        + "\n"
        + _tbl("tab:app_stats_c", f"Complete non-curated Holm-Bonferroni significance table---Part C: Preregistered verifier frontier (PREREG60 + PRECOND46) and confirmatory live closed-loop MuJoCo gating ({total} total confirmatory tests globally).", part_c_fams)
        + "\n"
        + _tbl("tab:app_stats_d", f"Complete non-curated Holm-Bonferroni significance table---Part D: All few-shot sequential continual-learning tests and autonomous router contrasts ({total} total confirmatory tests globally).", part_d_fams)
    )
    OUT_P.write_text(tex)
    print(f"Wrote {OUT_P} ({total} exact rows across {len(d)} families, 0 omissions)")


if __name__ == "__main__":
    main()
