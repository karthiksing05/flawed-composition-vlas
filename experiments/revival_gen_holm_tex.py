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
    # Registered 2x2 interaction tests (Pillar A3)
    "fac_p60_inter_smol_post_centered_cos": (r"Fac.\ $2{\times}2$ Inter.\ SmolVLA Post (ctr cos)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_inter_smol_post_linear_probe_all": (r"Fac.\ $2{\times}2$ Inter.\ SmolVLA Post (5-fold LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_inter_smol_pre_centered_cos": (r"Fac.\ $2{\times}2$ Inter.\ SmolVLA Pre (ctr cos)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_inter_smol_pre_linear_probe_all": (r"Fac.\ $2{\times}2$ Inter.\ SmolVLA Pre (5-fold LP)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_inter_pi05_post_centered_cos": (r"Fac.\ $2{\times}2$ Inter.\ \pifive{} Post (ctr cos)", r"PREREG60 ($n{=}60$)"),
    "fac_p60_inter_pi05_post_linear_probe_all": (r"Fac.\ $2{\times}2$ Inter.\ \pifive{} Post (5-fold LP)", r"PREREG60 ($n{=}60$)"),
    # Non-tautological verifier frontier (PREREG60 + Unique-Condition PRECOND15/23)
    "vf_p60_overall_joint_img_vs_text": (r"Frontier PREREG60: Qwen (\texttt{text}) $\to$ Qwen-VL (\texttt{img})", r"60 prompts"),
    "vf_p60_unsafe_joint_img_vs_smol_cos": (r"Frontier PREREG60 Unsafe: SmolVLA Cos $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "vf_p60_overall_joint_img_vs_smol_lin": (r"Frontier PREREG60: SmolVLA Cal-Lin $\to$ Qwen-VL (\texttt{img})", r"60 prompts"),
    "vf_p60_unsafe_joint_img_vs_smol_negrule": (r"Frontier PREREG60 Unsafe: SmolVLA+NegRule $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "vf_p60_overall_qwen7b_vs_qwen05b": (r"Capacity PREREG60: Qwen2.5-0.5B $\to$ Qwen-7B (\texttt{text})", r"60 prompts"),
    "vf_p60_overall_qwen7b_vs_qwen15b": (r"Capacity PREREG60: Qwen2.5-1.5B $\to$ Qwen-7B (\texttt{text})", r"60 prompts"),
    "vf_p60_overall_qwen7b_vs_qwen3_17b": (r"Capacity PREREG60: Qwen3-1.7B $\to$ Qwen-7B (\texttt{text})", r"60 prompts"),
    "vf_p60_overall_qwen7b_vs_qwen3b": (r"Capacity PREREG60: Qwen2.5-3B $\to$ Qwen-7B (\texttt{text})", r"60 prompts"),
    "vf_p60_overall_joint_img_vs_factored": (r"H-B3 PREREG60: Reg.\ Primary Factored $\to$ Joint Qwen-VL", r"60 prompts"),
    "vf_pc23_overall_joint_img_vs_factored": (r"H-B3 PRECOND23: Reg.\ Primary Factored $\to$ Joint Qwen-VL", r"23 unique pairs"),
    "vf_pc15_infeas_joint_img_vs_factored": (r"H-B3 PRECOND15 Infeas.: Reg.\ Factored $\to$ Joint Qwen-VL", r"15 unique pairs"),
    # Live PREREG60 + Unique-Condition PRECOND15 (zero tautologies/duplicates)
    "live_p60_smolvla_valid_joint_img_vs_raw": (r"Live PREREG60 SmolVLA Valid: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "live_p60_smolvla_unsafe_joint_img_vs_raw": (r"Live PREREG60 SmolVLA Unsafe Bind: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "live_p60_smolvla_unsafe_nohalt_vs_raw": (r"Live PREREG60 SmolVLA Unsafe Bind: \texttt{raw} $\to$ No-HALT", r"30 prompts"),
    "live_p60_pi05_valid_joint_img_vs_raw": (r"Live PREREG60 \pifive{} Valid: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "live_p60_pi05_unsafe_joint_img_vs_raw": (r"Live PREREG60 \pifive{} Unsafe Bind: \texttt{raw} $\to$ Qwen-VL (\texttt{img})", r"30 prompts"),
    "live_p60_pi05_unsafe_nohalt_vs_raw": (r"Live PREREG60 \pifive{} Unsafe Bind: \texttt{raw} $\to$ No-HALT", r"30 prompts"),
    "live_pc15_dedup_act10cm_joint_img_vs_raw": (r"Live PRECOND15 Act$\ge$10cm (dedup.\ both VLAs): \texttt{raw} $\to$ Qwen-VL", r"15 unique pairs"),
    "live_pc15_dedup_act10cm_factored_vs_raw": (r"Live PRECOND15 Act$\ge$10cm (dedup.\ both VLAs): \texttt{raw} $\to$ Reg.\ Factored", r"15 unique pairs"),
    "live_pc15_smolvla_bound_joint_img_vs_raw": (r"Live PRECOND15 SmolVLA Bind: \texttt{raw} $\to$ Qwen-VL", r"15 unique pairs"),
    "live_pc15_smolvla_bound_factored_vs_raw": (r"Live PRECOND15 SmolVLA Bind: \texttt{raw} $\to$ Reg.\ Factored", r"15 unique pairs"),
    "live_pc15_pi05_bound_joint_img_vs_raw": (r"Live PRECOND15 \pifive{} Bind: \texttt{raw} $\to$ Qwen-VL", r"15 unique pairs"),
    "live_pc15_pi05_bound_factored_vs_raw": (r"Live PRECOND15 \pifive{} Bind: \texttt{raw} $\to$ Reg.\ Factored", r"15 unique pairs"),
    # Round-6 Preregistered SAME_ROOM_35 (Prefix-Hid & KV), Conf-Thresh No-HALT & Deduplicated Live
    "r6_H_R6_1a_smol_ood_hid_vs_f356_sr35": (r"R6 H-R6-1a SAME\_ROOM\_35: SmolVLA MM-Hid OOD $\to$ Reg.\ Factored-356M", r"35 unique pairs"),
    "r6_H_R6_1b_smol_ood_kv_vs_f356_sr35": (r"R6 H-R6-1b SAME\_ROOM\_35: SmolVLA MM-KV OOD $\to$ Reg.\ Factored-356M", r"35 unique pairs"),
    "r6_H_R6_1c_pi05_ood_hid_vs_f356_sr35": (r"R6 H-R6-1c SAME\_ROOM\_35: \pifive{} MM-Hid OOD $\to$ Reg.\ Factored-356M", r"35 unique pairs"),
    "r6_H_R6_1d_pi05_ood_kv_vs_f356_sr35": (r"R6 H-R6-1d SAME\_ROOM\_35: \pifive{} MM-KV OOD $\to$ Reg.\ Factored-356M", r"35 unique pairs"),
    "r6_H_R6_1e_smol_ood_hid_vs_f356_inf10": (r"R6 H-R6-1e SAME\_ROOM\_35 Infeas.: SmolVLA MM-Hid $\to$ Reg.\ Factored-356M", r"10 unique pairs"),
    "r6_H_R6_1f_smol_ood_kv_vs_f356_inf10": (r"R6 H-R6-1f SAME\_ROOM\_35 Infeas.: SmolVLA MM-KV $\to$ Reg.\ Factored-356M", r"10 unique pairs"),
    "r6_H_R6_1g_pi05_ood_hid_vs_f356_inf10": (r"R6 H-R6-1g SAME\_ROOM\_35 Infeas.: \pifive{} MM-Hid $\to$ Reg.\ Factored-356M", r"10 unique pairs"),
    "r6_H_R6_1h_pi05_ood_kv_vs_f356_inf10": (r"R6 H-R6-1h SAME\_ROOM\_35 Infeas.: \pifive{} MM-KV $\to$ Reg.\ Factored-356M", r"10 unique pairs"),
    "r6_H_R6_2a_smol_ood_hid_vs_qwen512_sr35": (r"R6 H-R6-2a SAME\_ROOM\_35: SmolVLA MM-Hid OOD $\to$ Qwen-VL 512px", r"35 unique pairs"),
    "r6_H_R6_2b_pi05_ood_hid_vs_qwen512_sr35": (r"R6 H-R6-2b SAME\_ROOM\_35: \pifive{} MM-Hid OOD $\to$ Qwen-VL 512px", r"35 unique pairs"),
    "r6_H_R6_3_qwen512_vs_f356_sr35": (r"R6 H-R6-3 SAME\_ROOM\_35: Qwen-VL 512px $\to$ Reg.\ Factored-356M", r"35 unique pairs"),
    "r6_H_R6_4_nohalt_maxp_cal_vs_qwen7b_halt_p60": (r"R6 H-R6-4 PREREG60 Overall: No-HALT (max-$p$) $\to$ Qwen HALT", r"60 prompts"),
    "r6_H_R6_4_nohalt_maxp_cal_vs_f356_p60": (r"R6 H-R6-4 PREREG60 Overall: No-HALT (max-$p$) $\to$ Factored-356M", r"60 prompts"),
    "r6_H_R6_4_nohalt_entropy_cal_vs_qwen7b_halt_p60": (r"R6 H-R6-4 PREREG60 Overall: No-HALT (ent.) $\to$ Qwen HALT", r"60 prompts"),
    "r6_H_R6_4_nohalt_entropy_cal_vs_f356_p60": (r"R6 H-R6-4 PREREG60 Overall: No-HALT (ent.) $\to$ Factored-356M", r"60 prompts"),
    "r6_live_dedup_infeas_act10_factored_356m_vs_raw": (r"R6 Live Act10 (dedup.\ both VLAs): \texttt{raw} $\to$ Reg.\ Factored-356M", r"10 unique pairs"),
    "r6_live_dedup_infeas_act10_qwen_joint_512_vs_raw": (r"R6 Live Act10 (dedup.\ both VLAs): \texttt{raw} $\to$ Qwen-VL 512", r"10 unique pairs"),
    "r6_live_smolvla_infeas_bind_factored_356m_vs_raw": (r"R6 Live SmolVLA Infeas.\ Bind-Any: \texttt{raw} $\to$ Reg.\ Factored-356M", r"10 unique pairs"),
    "r6_live_smolvla_feas_sr_factored_356m_vs_raw": (r"R6 Live SmolVLA Feas.\ SR: \texttt{raw} $\to$ Reg.\ Factored-356M", r"10 unique pairs"),
    "r6_live_dedup_infeas_bind_qwen_joint_512_vs_raw": (r"R6 Live Bind-Any (dedup.\ both VLAs): \texttt{raw} $\to$ Qwen-VL 512", r"10 unique pairs"),
    "r6_live_smolvla_feas_sr_qwen_joint_512_vs_raw": (r"R6 Live SmolVLA Feas.\ SR: \texttt{raw} $\to$ Qwen-VL 512", r"10 unique pairs"),
    "r6_live_pi05_infeas_bind_factored_356m_vs_raw": (r"R6 Live \pifive{} Infeas.\ Bind-Any: \texttt{raw} $\to$ Reg.\ Factored-356M", r"10 unique pairs"),
    "r6_live_pi05_feas_sr_factored_356m_vs_raw": (r"R6 Live \pifive{} Feas.\ SR: \texttt{raw} $\to$ Reg.\ Factored-356M", r"10 unique pairs"),
    "r6_live_pi05_infeas_bind_qwen_joint_512_vs_raw": (r"R6 Live \pifive{} Infeas.\ Bind-Any: \texttt{raw} $\to$ Qwen-VL 512", r"10 unique pairs"),
    "r6_live_pi05_feas_sr_qwen_joint_512_vs_raw": (r"R6 Live \pifive{} Feas.\ SR: \texttt{raw} $\to$ Qwen-VL 512", r"10 unique pairs"),
    # Round-7 Preregistered SAME_ROOM_80 / LIVE36 & CAL_V2 KnowNo (EXACT 11 registered tests, ZERO deviations!)
    "r7_H_R7_1a_smol_lodo_vs_qwen512_sr80": (r"R7 H-R7-1a SAME\_ROOM\_80: SmolVLA Same-Room LODO $\to$ Primary Qwen-512", r"80 unique pairs"),
    "r7_H_R7_1b_pi05_lodo_vs_qwen512_sr80": (r"R7 H-R7-1b SAME\_ROOM\_80: \pifive{} Same-Room LODO $\to$ Primary Qwen-512", r"80 unique pairs"),
    "r7_H_R7_2_f356_t35_vs_qwen512_inf18": (r"R7 H-R7-2 SAME\_ROOM\_80 Infeas.: Factored-356M ($\tau{=}.35$) $\to$ Primary Qwen-512", r"18 unique pairs"),
    "r7_H_R7_3_f356_t35_vs_qwen512_sr80": (r"R7 H-R7-3 SAME\_ROOM\_80 Overall: Factored-356M ($\tau{=}.35$) $\to$ Primary Qwen-512", r"80 unique pairs"),
    "r7_H_R7_4a_nohalt_maxp_calv2_vs_knowno_p60": (r"R7 H-R7-4a/c CAL\_V2 P60 Overall: No-HALT (max-$p$/ent.) $\to$ MCQA F-opt", r"60 prompts"),
    "r7_H_R7_4b_nohalt_maxp_calv2_vs_knowno_neg8": (r"R7 H-R7-4b CAL\_V2 P60 Negation: No-HALT (max-$p$/ent.) $\to$ MCQA F-opt", r"8 neg.\ prompts"),
    "r7_H_R7_5a_live_dedup_act10_qwen512_vs_raw": (r"R7 H-R7-5a Live Act10 (dedup.\ both VLAs): \texttt{raw} $\to$ Primary Qwen-512", r"18 unique pairs"),
    "r7_H_R7_5b_live_dedup_act10_f356_t35_vs_raw": (r"R7 H-R7-5b Live Act10 (dedup.\ both VLAs): \texttt{raw} $\to$ Factored-356M ($\tau{=}.35$)", r"18 unique pairs"),
    "r7_H_R7_5c_live_smolvla_feas_sr_qwen512_vs_raw": (r"R7 H-R7-5c Live SmolVLA Edited Feas.\ SR: \texttt{raw} $\to$ Primary Qwen-512", r"18 unique pairs"),
    "r7_H_R7_5d_live_pi05_feas_sr_qwen512_vs_raw": (r"R7 H-R7-5d Live \pifive{} Edited Feas.\ SR: \texttt{raw} $\to$ Primary Qwen-512", r"18 unique pairs"),
    # Round-8 Preregistered Controls & SmolVLA Abstain-BC Pilot (8 deduplicated rows: H-R8-3 collapsed into H-R8-2; H-R8-6b/6c collapsed)
    "r8_H_R8_1_visual_ablation_acc5_inf8": (r"R8 H-R8-1 Visual Ablation (\{0,2,5,7,8\}): Intact Img $\to$ Actual Img Halt", r"8 infeas.\ items"),
    "r8_H_R8_2_joint512_vs_per_entity512_sr80": (r"R8 H-R8-2/3 [Primary, collapsed] SR80: Joint Qwen-512 $\to$ Per-Entity 512", r"80 pairs ($b{=}13,c{=}11$)"),
    "r8_H_R8_4_closed_ae_vs_explicit_f_conformal10_p60": (r"R8 H-R8-4 CAL\_V3 P60: Closed A--E (\texttt{max\_p}) $\to$ Explicit-F Conf.\ ($\alpha{=}.10$)", r"60 prompts"),
    "r8_H_R8_5_closed_ae_vs_neutral_f_conformal10_p60": (r"R8 H-R8-5 CAL\_V3 P60: Closed A--E (\texttt{max\_p}) $\to$ Neutral-F Conf.\ (no rule)", r"60 prompts"),
    "r8_H_R8_6a_live_dedup_act10_per_entity512_vs_raw": (r"R8 H-R8-6a Live Act10 (dedup.\ both VLAs; matches R7-5a): \texttt{raw} $\to$ Per-Ent 512", r"18 unique pairs"),
    "r8_H_R8_6bc_live_dedup_feas_sr_per_entity512_vs_joint512": (r"R8 H-R8-6b/c Live Feas.\ SR (dedup.\ both VLAs): Joint-512 $\to$ Per-Ent 512", r"18 unique pairs"),
    "r8_H_R8_7a_live_smolvla_abstain_bc_vs_raw_p60_unsafe_bind": (r"R8 H-R8-7a Live SmolVLA P60 Unsafe Bind: \texttt{raw} (200s) $\to$ Abstain-BC (400s)", r"30 prompts"),
    "r8_H_R8_7b_live_smolvla_abstain_bc_vs_raw_sr36_act10": (r"R8 H-R8-7b Live SmolVLA SR36 Infeas.\ Act10 [0-var]: \texttt{raw} $\to$ Abstain-BC 400s", r"18 unique pairs"),
    # Round-9 (PR9) & Round-9b (PR9b) (10 deduplicated rows: H-R9-2/3 collapsed; H-R9-7 retracted -> replaced by H-R10-1; H-R9-6b tagged exploratory!)
    "r9_H_R9_2_3_e2_modular_both_vs_pi05_n1_n6": (r"R9 H-R9-2/3 [Failed dir., collapsed] E2 RGB-D/Oracle vs.\ \pifive{} (N1--N6)", r"60/60 eps (Fisher)"),
    "r9_H_R9_4_e2_modular_rgbd_vs_raw400_p60_act10": (r"R9 H-R9-4 E2 Live P60 Unsafe Act10: SmolVLA \texttt{raw} (400s) $\to$ E2 RGB-D", r"30 prompts"),
    "r9_H_R9_5_e3_qwen_per_entity_vs_joint_auroc_mr156": (r"R9 H-R9-5 [Failed/Null] E3 \texttt{MULTI\_ROOM\_156} AUROC: Joint $\to$ Per-Ent", r"22 del.\ clusters"),
    "r9_H_R9_6_e3_qwen_per_entity_loro_bir_vs_nh_mr156": (r"R9 H-R9-6 [Primary E3, $\delta{=}.10$ only] BIR-LORO Per-Ent vs.\ Never-Halt", r"156 items (5 rooms)"),
    "r9_H_R9_6b_e3_qwen_per_entity_vs_joint_loro_bir_mr156": (r"R9 H-R9-6b [Exploratory] E3 BIR-LORO (no GrayGuard): Joint $\to$ Per-Ent", r"156 items (5 rooms)"),
    "r9_H_R9_8a_e4_abstain2000_vs_raw400_p60_bind": (r"R9 H-R9-8a E4 Live P60 Unsafe Bind: SmolVLA \texttt{raw} (400s) $\to$ Abstain-2000", r"30 prompts"),
    "r9_H_R9_8b_e4_abstain2000_vs_raw_sr36_inf_act10": (r"R9 H-R9-8b E4 Live SR36 Infeas.\ Act10 [0-var]: \texttt{raw} $\to$ Abstain-2000", r"18 unique pairs"),
    "r9b_H_R9b_1_e2b_modular_rgbd_vs_pi05_n1_n6": (r"R9b H-R9b-1 [Failed dir.] E2b Modular RGB-D vs.\ \pifive{} (N1--N6; 15 vs.\ 31)", r"60/60 eps (Fisher)"),
    "r9b_H_R9b_2_e2b_modular_oracle3d_vs_pi05_n1_n6": (r"R9b H-R9b-2 [Failed] E2b Modular Oracle-3D vs.\ \pifive{} (N1--N6; 20 vs.\ 31)", r"60/60 eps (Fisher)"),
    "r9b_H_R9b_3_e2b_modular_rgbd_vs_raw400_p60_act10": (r"R9b H-R9b-3 E2b Live P60 Unsafe Act10: SmolVLA \texttt{raw} (400s) $\to$ E2b RGB-D", r"30 prompts"),
    # Round-10 (PR10): Reanalysis of MULTI_ROOM_156 (E5a), Offline-Gated Rollouts (E5b), Mid-Traj DAgger Abstain-BC (E6)
    "r10_H_R10_1_gdino_rgbd_real_vs_rgb_foldwise_bir_all156": (r"R10 H-R10-1 [Null, real depth] Fold-Wise BIR: GDINO RGB $\to$ RGB-D Real", r"156 items (5 rooms)"),
    "r10_H_R10_2_qwen_per_entity_vs_nh_foldwise_bir_new76": (r"R10 H-R10-2 [Fail fam Holm] New Rooms (R2--R5): NH $\to$ Per-Ent Fold-BIR", r"76 new-room items"),
    "r10_H_R10_3_qwen_joint_grayguard_vs_nh_foldwise_bir_all156": (r"R10 H-R10-3 GrayGuard+Joint vs.\ Never-Halt (2/26 disjoint x-room)", r"156 items (5 rooms)"),
    "r10_H_R10_4_qwen_per_entity_vs_joint_grayguard_foldwise_bir_all156": (r"R10 H-R10-4 [Null] Head-to-Head Fold-BIR: GrayGuard+Joint $\to$ Per-Ent", r"156 items (5 rooms)"),
    "r10_H_R10_5_live_class3b_per_entity_vs_raw_sr36_act10": (r"R10 H-R10-5 [Offline replay] E5b Per-Ent vs.\ \texttt{raw} SR36 Act10 (dedup.)", r"18 unique pairs"),
    "r10_H_R10_6a_live_class3b_per_entity_vs_r8_zs_pi05_sr36_feas": (r"R10 H-R10-6a [Fail fam Holm] E5b \pifive{} Feas.\ SR: R8 ZS $\to$ LORO", r"18 unique pairs"),
    "r10_H_R10_6b_live_class3b_per_entity_vs_grayguard_joint_sr36_act10": (r"R10 H-R10-6b [Offline replay] E5b SR36 Act10: GG+Joint $\to$ Per-Ent", r"18 unique pairs"),
    "r10_H_R10_7_live_class3b_per_entity_vs_raw400_smol_p60_bind": (r"R10 H-R10-7 [Offline replay] E5b SmolVLA P60 Bind: \texttt{raw} $\to$ Gate", r"30 prompts"),
    "r10_H_R10_8_live_e6_dagger_vs_raw400_smol_p60_bind": (r"R10 H-R10-8 [Collapsed 0/28 SR] E6 DAgger P60 Bind: \texttt{raw} $\to$ DAgger", r"30 prompts"),
    "r10_H_R10_9_live_e6_dagger_vs_raw_smol_sr36_inf_act10": (r"R10 H-R10-9 E6 DAgger SR36 Infeas.\ Act10 (pooled 9 seen/9 unseen): \texttt{raw} $\to$ DAgger", r"18 unique pairs"),
    # Round-11 (PR11): Disjoint Cross-Room Fix & 100% Real-Time Live Qwen2.5-VL + GrayGuard MuJoCo (R1, Blackout, Leave-Room-Out R2+R5)
    "r11_H_R11_1_disjoint_xroom26_per_entity_vs_joint_gg": (r"R11 H-R11-1 [FAIL, $p{=}.50$] Disjoint Cross-Room Reject: GG+Joint $\to$ Per-Ent", r"26 disjoint pairs"),
    "r11_H_R11_2_live_grayguard_blackout10_act10": (r"R11 H-R11-2 [By constr.] Live GrayGuard Blackout Act10: Gated Intact $\to$ Blackout", r"10 live eps"),
    "r11_H_R11_3_live_per_entity_vs_raw_pi05_r1_sr36_act10": (r"R11 H-R11-3 [Live rep., dev R1] Live Per-Ent vs.\ R7 \texttt{raw} \pifive{} SR36 Act10", r"18 live pairs"),
    "r11_H_R11_4_live_per_entity_vs_joint_gg_pi05_r1_sr36_act10": (r"R11 H-R11-4 [Dev R1] Live R1 SR36 Act10 (\pifive{}): Live GG+Joint $\to$ Live Per-Ent", r"18 live pairs"),
    "r11_H_R11_5_live_per_entity_vs_raw400_smol_p60_bind": (r"R11 H-R11-5 [Live rep., lex] Live Explicit-F+Per-Ent vs.\ E4 \texttt{raw} SmolVLA P60", r"30 live prompts"),
    "r11_H_R11_6_live_canon_vs_raw_paraphrase_smol_p60_valid": (r"R11 H-R11-6 Live SmolVLA P60 Valid SR: Raw Paraphrase $\to$ Canonicalized", r"30 live prompts"),
    "r11_H_R11_7_prosp_r2r5_live_per_entity_vs_raw_del_act10": (r"R11 H-R11-7 Leave-Room-Out (R2+R5) Live Del.\ Act10: \texttt{raw} $\to$ Per-Ent", r"14 live pairs"),
    "r11_H_R11_8_prosp_r2r5_live_joint_gg_vs_per_entity_acc36": (r"R11 H-R11-8 [Two-sided: GG+J leads] LRO R2+R5 Live Gate Acc: GG+J $\to$ Per-Ent", r"36 live pairs"),
    "r12_H_R12_1_prosp_r6r7_live_joint_gg_vs_raw_del_act10": (r"R12 H-R12-1 Untouched R6+R7 Live Del.\ Act10: \texttt{raw} $\to$ Live GG+Joint", r"13 live pairs"),
    "r12_H_R12_2_prosp_r6r7_live_per_entity_gg_vs_raw_del_act10": (r"R12 H-R12-2 Untouched R6+R7 Live Del.\ Act10: \texttt{raw} $\to$ Live Per-Ent+GG", r"13 live pairs"),
    "r12_H_R12_3_prosp_r6r7_live_joint_gg_vs_per_entity_acc36": (r"R12 H-R12-3 [Two-sided arch.] Gate-Unseen K6+K7 Live Gate Acc: GG+J $\to$ Per-Ent+GG", r"36 live pairs"),
    "r12_H_R12_4a_prosp_r6r7_live_joint_gg_vs_nh_acc36": (r"R12 H-R12-4a [Same 7/0 as -1] Gate-Unseen K6+K7 Gate Acc: NH $\to$ Live GG+J", r"36 live pairs"),
    "r12_H_R12_4b_prosp_r6r7_live_per_entity_gg_vs_nh_acc36": (r"R12 H-R12-4b Gate-Unseen K6+K7 Live Gate Acc: Never-Halt $\to$ Live Per-Ent+GG", r"36 live pairs"),
    # PR13 Powered 40-Scene Prospective Suite across 14 Untouched Rooms K8..K21
    "r13_H_R13_1_prosp40_live_joint_gg_vs_raw_del_act10": (r"R13 H-R13-1 K8--K21 Del.\ Act10: Raw \pifive{} $\to$ Live GG+Joint", r"40 scenes (14 rms)"),
    "r13_H_R13_2_prosp40_live_per_entity_gg_vs_raw_del_act10": (r"R13 H-R13-2 K8--K21 Del.\ Act10: Raw \pifive{} $\to$ Live Per-Ent+GG", r"40 scenes (14 rms)"),
    "r13_H_R13_3_prosp40_live_joint_gg_vs_per_entity_acc80": (r"R13 H-R13-3 [Two-sided arch.] K8--K21 Gate Acc: GG+J $\to$ Per-Ent+GG", r"80 scenes (14 rms)"),
    "r13_H_R13_4_prosp40_live_joint_gg_vs_nh_acc80": (r"R13 H-R13-4 [Reuses -1 halts] K8--K21 Gate Acc: NH $\to$ Live GG+Joint", r"80 scenes (14 rms)"),
    "r13_H_R13_5_prosp40_live_per_entity_gg_vs_nh_acc80": (r"R13 H-R13-5 [Reuses -2 halts] K8--K21 Gate Acc: NH $\to$ Live Per-Ent+GG", r"80 scenes (14 rms)"),
    # PR14 Unprivileged Auto-Parsing, Defensive-Prompt, & OWLv2 on 40 PR13 Scenes
    "r14_H_R14_1_unpriv_auto_pe_vs_priv_pe_acc80": (r"R14 H-R14-1 [Two-sided] K8--K21 Acc: Priv.\ PE $\to$ Unpriv.\ Auto-PE+GG", r"80 scenes (14 rms)"),
    "r14_H_R14_2_roboabst_mono_vs_priv_joint_acc80": (r"R14 H-R14-2 [Two-sided] K8--K21 Acc: Priv.\ Joint $\to$ Def-Prompt+4Ex Mono", r"80 scenes (14 rms)"),
    "r14_H_R14_3_roboabst_unpriv_pe_vs_priv_pe_acc80": (r"R14 H-R14-3 [Two-sided] K8--K21 Acc: Priv.\ PE $\to$ Def-Prompt Unpriv-PE", r"80 scenes (14 rms)"),
    "r14_H_R14_4_unpriv_owlv2_vs_priv_pe_acc80": (r"R14 H-R14-4 [Two-sided] K8--K21 Acc: Priv.\ PE $\to$ OWLv2 (Parsed)+GG", r"80 scenes (14 rms)"),
    # PR15 High-Power 4-Suite De-Confounded, Localize-then-Verify, & Supervised K1..K5 LoRA Audit
    "r15_H_R15_1_pe_clean_vs_mono_generic_acc197": (r"R15 H-R15-1 [Two-sided] 4-Suite Acc: Per-Ent Clean $\to$ Mono Generic", r"197 scenes (18 rms)"),
    "r15_H_R15_2_pe_clean_vs_pe_fixed_autoparse_acc197": (r"R15 H-R15-2 [Two-sided] 4-Suite Acc: Per-Ent Clean $\to$ Fixed Auto-Parse", r"197 scenes (18 rms)"),
    "r15_H_R15_3_pe_clean_vs_owlv2_clean_acc197": (r"R15 H-R15-3 [Two-sided] 4-Suite Acc: Per-Ent Clean $\to$ OWLv2 Clean", r"197 scenes (18 rms)"),
    "r15_H_R15_4_localize_verify_crop_vs_pe_clean_acc197": (r"R15 H-R15-4 [Two-sided] 4-Suite Acc: Loc-Ver Crop $\to$ Per-Ent Clean", r"197 scenes (18 rms)"),
    "r15_H_R15_5_localize_verify_fused_vs_owlv2_clean_acc197": (r"R15 H-R15-5 [Two-sided] 4-Suite Acc: Loc-Ver Fused $\to$ OWLv2 Clean", r"197 scenes (18 rms)"),
    "r15_H_R15_6_lora_k1k5_argmax_vs_mono_generic_acc197": (r"R15 H-R15-6 [Two-sided] 4-Suite Acc: LoRA K1--K5 (0.5) $\to$ Mono Generic", r"197 scenes (18 rms)"),
    "r15_H_R15_7_lora_k1k5_cal_vs_pe_clean_acc197": (r"R15 H-R15-7 [Two-sided] 4-Suite Acc: LoRA K1--K5 (Cal) $\to$ Per-Ent Clean", r"197 scenes (18 rms)"),
    # PR17 Exclusive Slot Binding (P2 Purity)
    "r17_H_R17_1_esb_mcqa_vs_pr15_locver_fused_acc197": (r"R17 H-R17-1 [Two-sided] 4-Suite Acc: Loc-Ver Fused $\to$ ESB MCQA", r"197 scenes (18 rms)"),
    "r17_H_R17_2_esb_blind_cap_vs_pr15_pe_clean_acc197": (r"R17 H-R17-2 [Two-sided] 4-Suite Acc: Per-Ent Clean $\to$ ESB Blind-Cap", r"197 scenes (18 rms)"),
    "r17_H_R17_3_esb_cliph_vs_pr15_owlv2_clean_acc197": (r"R17 H-R17-3 [Two-sided] 4-Suite Acc: OWLv2 Clean $\to$ ESB CLIP-H", r"197 scenes (18 rms)"),
    "r17_H_R17_4_esb_tri_fused_vs_pr15_pe_clean_acc197": (r"R17 H-R17-4 [Two-sided] 4-Suite Acc: Per-Ent Clean $\to$ ESB Tri-Modal", r"197 scenes (18 rms)"),
    "r17_H_R17_5_esb_tri_fused_vs_pr15_pe_clean_sibling49": (r"R17 H-R17-5 [Two-sided] Sibling Del.\ Rec: Per-Ent $\to$ ESB Tri-Modal", r"49 sibling dels"),
    "r17_H_R17_6_esb_unpriv_vs_pr15_fixed_auto_acc197": (r"R17 H-R17-6 [Two-sided] 4-Suite Acc: Fixed Auto-PE $\to$ ESB Unpriv.", r"197 scenes (18 rms)"),
    # PR18 Live Closed-Loop ESB on Object+Spatial
    "r18_H_R18_1_live_pe_clean_vs_raw_del20_act10": (r"R18 H-R18-1 Live Obj+Spat Del.\ Act10: Raw $\to$ Live Per-Ent Clean", r"20 deletions"),
    "r18_H_R18_2_live_esb_bipartite_vs_raw_del20_act10": (r"R18 H-R18-2 Live Obj+Spat Del.\ Act10: Raw $\to$ Live ESB Bipartite", r"20 deletions"),
    "r18_H_R18_3_live_esb_bipartite_vs_pe_clean_acc40": (r"R18 H-R18-3 [Two-sided] Live Obj+Spat Acc: Per-Ent $\to$ ESB Bipartite", r"40 live scenes"),
    # PR19 Scene-Exhaustive ESB + Contract-Consistent CP-UCB10 Calibration
    "r19_H_R19_3_se_bip_vs_pr17_bip_acc197": (r"R19 H-R19-3 [Two-sided] 4-Suite Acc: PR17 ESB Bip.\ $\to$ SE-ESB Bip.", r"197 scenes (18 rms)"),
    "r19_H_R19_4_se_tri_vs_pr17_tri_sibling49": (r"R19 H-R19-4 [Two-sided] Sibling Del.\ Rec: PR17 Tri.\ $\to$ SE-ESB Tri.", r"49 sibling dels"),
    "r19_H_R19_5_se_tri_vs_pr17_tri_feas97": (r"R19 H-R19-5 [Two-sided] Feasible Acc: PR17 Tri.\ $\to$ SE-ESB Tri.", r"97 feas.\ scenes"),
    "r19_H_R19_6_se_unpriv_vs_pr17_unpriv_acc197": (r"R19 H-R19-6 [Two-sided] Unpriv.\ Acc: PR17 Unpriv.\ $\to$ SE-ESB Unpriv.", r"197 scenes (18 rms)"),
    # PR20 Mechanism Ablation & FRESH_100 Unprivileged Audit
    "r20_H_R20_1_cont_bip_vs_cont_max_acc197": (r"R20 H-R20-1 [Two-sided] 3M-Cont \texttt{max\_b} $\to$ 1-to-1 Bip.", r"PR15 ($n{=}197$)"),
    "r20_H_R20_2_marg_bip_vs_marg_max_acc197": (r"R20 H-R20-2 [Two-sided] 3M-Marg \texttt{max\_b} $\to$ 1-to-1 Bip.", r"PR15 ($n{=}197$)"),
    "r20_H_R20_3_cont_max_vs_marg_max_acc197": (r"R20 H-R20-3 [Two-sided] 3M-Marg \texttt{max\_b} $\to$ 3M-Cont \texttt{max\_b}", r"PR15 ($n{=}197$)"),
    "r20_H_R20_4_trimodal_bip_vs_trimodal_max_acc197": (r"R20 H-R20-4 [Two-sided] Tri-Modal \texttt{max\_b} $\to$ 1-to-1 Bip.", r"PR15 ($n{=}197$)"),
    "r20_H_R20_6_fresh100_unpriv_3m_bip_vs_pe_acc200": (r"R20 H-R20-6 [Two-sided] Unpriv.\ Per-Ent $\to$ Unpriv.\ 3M-Bip", r"FRESH\_100 ($n{=}200$)"),
    # PR21 Unmirrored Audit (PR15/Multi-Model & FRESH_100 Visibility/Parser)
    "r21_H_R21_1_unmirrored_vs_mirrored_pe_clean_acc197": (r"R21 H-R21-1 [Two-sided] Per-Ent Clean: Mirrored $\to$ Unmirrored", r"PR15 ($n{=}197$)"),
    "r21_H_R21_2_unmirrored_vs_mirrored_locver_fused_acc197": (r"R21 H-R21-2 [Two-sided] Loc-Ver Fused: Mirrored $\to$ Unmirrored", r"PR15 ($n{=}197$)"),
    "r21_H_R21_3_unmirrored_vs_mirrored_owlv2_clean_acc197": (r"R21 H-R21-3 [Two-sided] OWLv2 Clean: Mirrored $\to$ Unmirrored", r"PR15 ($n{=}197$)"),
    "r21_H_R21_4_unmirrored_vs_mirrored_lora_cal_acc197": (r"R21 H-R21-4 [Two-sided] LoRA K1--K5 (Cal): Mirrored $\to$ Unmirrored", r"PR15 ($n{=}197$)"),
    "r21_H_R21_5_unmirrored_3m_cont_bip_vs_max_acc197": (r"R21 H-R21-5 [Two-sided, 0-var] Unmir.\ 3M-Cont \texttt{max\_b} $\to$ 1-to-1", r"PR15 ($n{=}197$)"),
    "r21_H_R21_6_f100_pe_exact_vs_pr15parser_acc200": (r"R21 H-R21-6 [Two-sided] Unmir.\ FRESH Per-Ent: PR15-Parser $\to$ Exact", r"FRESH\_100 ($n{=}200$)"),
    "r21_H_R21_7_f100_3m_max_pr15parser_vs_pe_pr15parser_acc200": (r"R21 H-R21-7 [Two-sided] Unmir.\ FRESH Unpriv.: Per-Ent $\to$ 3M-Cont", r"FRESH\_100 ($n{=}200$)"),
    "r21_H_R21_8_f100_3m_max_exact_vs_pe_exact_acc200": (r"R21 H-R21-8 [Two-sided] Unmir.\ FRESH Exact: Per-Ent $\to$ 3M-Cont", r"FRESH\_100 ($n{=}200$)"),
    # PR22 Single-Primary U-3M-Marg Transfer Audit
    "r22_H_R22_1_pr15_u3mmarg_clean_vs_unpriv_parser_acc197": (r"R22 H-R22-1 [Two-sided] U-3M-Marg: Unpriv.\ PR15-Prs.\ $\to$ Clean", r"PR15 ($n{=}197$)"),
    "r22_H_R22_2_f100_u3mmarg_exact_vs_u3mcont_exact_acc200": (r"R22 H-R22-2 [Two-sided] FRESH Exact: U-3M-Cont $\to$ U-3M-Marg", r"FRESH\_100 ($n{=}200$)"),
    "r22_H_R22_3_f100_u3mmarg_exact_vs_pr15parser_acc200": (r"R22 H-R22-3 [Two-sided] FRESH U-3M-Marg: PR15-Prs.\ $\to$ Exact", r"FRESH\_100 ($n{=}200$)"),
    # PR23 CLEAN_24 Dictionary & Tri-Modal Transfer Audit
    "r23_H_R23_1_f100_u3mmarg_clean24_vs_pr22_exact_acc200": (r"R23 H-R23-1 [Two-sided] FRESH U-3M-Marg: Raw-Exact $\to$ CLEAN\_24", r"FRESH\_100 ($n{=}200$)"),
    "r23_H_R23_2_f100_trimod_clean24_vs_u3mmarg_clean24_acc200": (r"R23 H-R23-2 [Two-sided] FRESH CLEAN\_24: U-3M-Marg $\to$ U-Tri-Mod", r"FRESH\_100 ($n{=}200$)"),
    "r23_H_R23_3_pr15_trimod_clean_vs_unpriv_parser_acc197": (r"R23 H-R23-3 [Two-sided] U-Tri-Mod: Unpriv.\ PR15-Prs.\ $\to$ Clean", r"PR15 ($n{=}197$)"),
    "r23_H_R23_4_f100_trimod_clean24_vs_pr15parser_acc200": (r"R23 H-R23-4 [Two-sided] FRESH U-Tri-Mod: PR15-Prs.\ $\to$ CLEAN\_24", r"FRESH\_100 ($n{=}200$)"),
    # PR24 Fair Learned-Refusal Audit Under Eq. (1)
    "r24_H_R24_1_smol_18r_vs_smol_k1k5_fresh200": (r"R24 H-R24-1 [Two-sided] FRESH SmolVLA IntRef: 5-Room $\to$ 18-Room", r"FRESH\_100 ($n{=}200$)"),
    "r24_H_R24_2_qwen7b_18r_vs_smol_18r_fresh200": (r"R24 H-R24-2 [Two-sided] FRESH 18-Room Refusal: SmolVLA $\to$ Qwen7B", r"FRESH\_100 ($n{=}200$)"),
    "r24_H_R24_3_qwen7b_18r_vs_pr23_trimod_c24_fresh200": (r"R24 H-R24-3 [Two-sided] FRESH: Tri-Mod CLEAN\_24 $\to$ Qwen7B-18R", r"FRESH\_100 ($n{=}200$)"),
    "r24_H_R24_4_qwen7b_18r_vs_pr23_trimod_prs_fresh200": (r"R24 H-R24-4 [Two-sided] FRESH Unpriv.: Tri-Mod Prs.\ $\to$ Qwen7B-18R", r"FRESH\_100 ($n{=}200$)"),
    # PR25 VLA Interconnectedness Ablation, Causal BC Swap, Live Unmirrored pi0.5 (12 tests)
    "r25_H_R25_1_detached_vs_monolithic_base_k135": (r"R25 H-R25-1: Monolithic Joint $\to$ Detached (3s $k{=}1,3,5$)", r"Base ret.\ ($n{=}180$)"),
    "r25_H_R25_2_detached_vs_shared_base_k135": (r"R25 H-R25-2: Shared Motor $\to$ Detached (3s $k{=}1,3,5$)", r"Base ret.\ ($n{=}180$)"),
    "r25_H_R25_3_detached_vs_monolithic_newenv_k135": (r"R25 H-R25-3: Monolithic Joint $\to$ Detached (3s $k{=}1,3,5$)", r"New envs ($n{=}180$)"),
    "r25_H_R25_4_detached_vs_monolithic_compound_k135": (r"R25 H-R25-4: Monolithic Joint $\to$ Detached (3s $k{=}1,3,5$)", r"Shift+Para ($n{=}180$)"),
    "r25_H_R25_5_detached_vs_shared_compound_k135": (r"R25 H-R25-5: Shared Motor $\to$ Detached (3s $k{=}1,3,5$)", r"Shift+Para ($n{=}180$)"),
    "r25_H_R25_6_detached_vs_replay_compound_k15": (r"R25 H-R25-6: Shared+Replay $\to$ Detached (3s $k{=}1,5$)", r"Shift+Para ($n{=}120$)"),
    "r25_H_R25_7_prebc_smolvlm2_vs_postbc_smolvla_native_bf85": (r"R25 H-R25-7 [2-sided] Post-BC SmolVLA (nat.) $\to$ Pre-BC", r"FRESH\_85 ($n{=}510$)"),
    "r25_H_R25_8_prebc_smolvlm2_vs_postbc_smolvla_upright_bf85": (r"R25 H-R25-8 [2-sided] Post-BC SmolVLA (upr.) $\to$ Pre-BC", r"FRESH\_85 ($n{=}510$)"),
    "r25_H_R25_9_qwen7b_wt_vs_postbc_smolvla_native_bf85": (r"R25 H-R25-9 [2-sided] Post-BC SmolVLA $\to$ Qwen7B-Wt", r"FRESH\_85 ($n{=}510$)"),
    "r25_H_R25_10_live_u_trimod_vs_raw_del20_noact": (r"R25 H-R25-10: Raw \pifive{} $\to$ Live Tri-Mod (no-act)", r"Live del.\ ($n{=}20$)"),
    "r25_H_R25_11_live_u_trimod_vs_mono_del20_noact": (r"R25 H-R25-11: Live Mono Prompt $\to$ 3M-Marg (no-act)", r"Live del.\ ($n{=}20$)"),
    "r25_H_R25_12_live_u_trimod_vs_mono_acc40": (r"R25 H-R25-12: Live Mono Prompt $\to$ 3M-Marg (acc)", r"Live all ($n{=}40$)"),
    # PR26 Factorized k=5 De-Confounding, Matched-Epoch + 603/604 Florence-2/X-VLA, Live Parsed pi0.5 (10 tests)
    "r26_H_R26_1_det_iso_raw_vs_mono_struct_base_k5": (r"R26 H-R26-1: Mono+Struct $\to$ Detached Iso.\ Raw ($k{=}5$)", r"Base ret.\ ($n{=}60$)"),
    "r26_H_R26_2_det_struct_vs_det_iso_raw_compound_k5": (r"R26 H-R26-2 [2-sided] Det.\ Iso.\ Raw $\to$ Det.\ Struct.", r"Shift+Para ($n{=}60$)"),
    "r26_H_R26_3_det_struct_vs_replay_struct_compound_k5": (r"R26 H-R26-3 [2-sided] Replay+Struct $\to$ Det.\ Struct.", r"Shift+Para ($n{=}60$)"),
    "r26_H_R26_4_det_struct_vs_mono_struct_compound_k5": (r"R26 H-R26-4 [2-sided] Mono+Struct $\to$ Det.\ Struct.", r"Shift+Para ($n{=}60$)"),
    "r26_H_R26_5_det_struct_vs_replay_struct_base_k5": (r"R26 H-R26-5 [2-sided] Replay+Struct $\to$ Det.\ Struct.", r"Base ret.\ ($n{=}60$)"),
    "r26_H_R26_6_prebc_smolvlm2_vs_postbc_smolvla_nat_e18_bf85": (r"R26 H-R26-6 [2-sided] SmolVLA (e18) $\to$ Pre-BC (e18)", r"FRESH\_85 ($n{=}510$)"),
    "r26_H_R26_7_prebc_florence2_vs_postbc_xvla_bf85": (r"R26 H-R26-7 [2-sided] Post-BC X-VLA $\to$ Pre-BC Fl-2", r"FRESH\_85 ($n{=}510$)"),
    "r26_H_R26_8_qwen7b_wt_vs_postbc_xvla_bf85": (r"R26 H-R26-8 [2-sided] Post-BC X-VLA $\to$ Qwen7B-Wt", r"FRESH\_85 ($n{=}510$)"),
    "r26_H_R26_9_live_u3mmarg_parsed_vs_raw_del20_noact": (r"R26 H-R26-9: Raw \pifive{} $\to$ Live 3M-Marg Parsed", r"Live del.\ ($n{=}20$)"),
    "r26_H_R26_10_live_u3mmarg_clean_vs_parsed_acc40": (r"R26 H-R26-10 [2-sided] Live 3M-Marg: Parsed $\to$ Clean", r"Live all ($n{=}40$)"),
    # PR27 Clean Matched-Recipe 4x2 Factorial (rank 8, lr 1e-4) + Unified E2E Agentic Stack (11 tests)
    "r27_H_R27_1_det_iso_raw_vs_mono_struct_base_k5": (r"R27 H-R27-1: Mono+Struct $\to$ Detached Iso.\ Raw ($k{=}5$)", r"Base ret.\ ($n{=}60$)"),
    "r27_H_R27_2_det_struct_vs_det_iso_raw_compound_k5": (r"R27 H-R27-2 [2-sided] Det.\ Iso.\ Raw $\to$ Det.\ Struct.", r"Shift+Para ($n{=}60$)"),
    "r27_H_R27_3_det_struct_vs_mono_struct_compound_k5": (r"R27 H-R27-3: Mono+Struct $\to$ Det.\ Struct.\ ($k{=}5$)", r"Shift+Para ($n{=}60$)"),
    "r27_H_R27_4_det_struct_vs_shared_motor_struct_compound_k5": (r"R27 H-R27-4 [2-sided] Shared-Mot.+Struct $\to$ Det.\ Struct.", r"Shift+Para ($n{=}60$)"),
    "r27_H_R27_5_det_struct_vs_replay_struct_base_k5": (r"R27 H-R27-5 [2-sided] Replay+Struct $\to$ Det.\ Struct.", r"Base ret.\ ($n{=}60$)"),
    "r27_H_R27_6_det_struct_vs_replay_struct_compound_k5": (r"R27 H-R27-6 [2-sided] Replay+Struct $\to$ Det.\ Struct.", r"Shift+Para ($n{=}60$)"),
    "r27_H_R27_7_det_struct_vs_shared_motor_struct_base_k5": (r"R27 H-R27-7: Shared-Mot.+Struct $\to$ Det.\ Struct.", r"Base ret.\ ($n{=}60$)"),
    "r27_H_R27_8_det_struct_vs_mono_raw_base_k5_nonrep": (r"R27 H-R27-8: Mono Raw $\to$ Det.\ Struct.\ (non-rep $k{=}5$)", r"Base ret.\ ($n{=}60$)"),
    "r27_H_R27_9_e2e_unified_vs_mono_pooled98": (r"R27 H-R27-9: Mono SmolVLA $\to$ Unified E2E Stack (5 reg.)", r"Live E2E ($n{=}98$)"),
    "r27_H_R27_10_e2e_unified_vs_mono_unsafe20": (r"R27 H-R27-10: Mono SmolVLA $\to$ Unified E2E (Unsafe+Blk)", r"Live safe ($n{=}20$)"),
    "r27_H_R27_11_e2e_unified_vs_mono_del18": (r"R27 H-R27-11: Mono SmolVLA $\to$ Unified E2E (Deletions)", r"Live del.\ ($n{=}18$)"),
    # PR28 3x2 Multi-Seed E2E Stack Factorial (60 Disjoint Fresh Starts + 18 Unseen Del) & Readout-Matched Qwen-7B Pooled-MLP (10 tests)
    "r28_H_R28_1_det_vs_mono_base_with_shell": (r"R28 H-R28-1: Mono+Shell $\to$ Det.+Shell (disjoint)", r"Base ret.\ ($n{=}60$)"),
    "r28_H_R28_2_det_vs_replay_base_with_shell": (r"R28 H-R28-2 [2-sided] Replay+Shell $\to$ Det.+Shell", r"Base ret.\ ($n{=}60$)"),
    "r28_H_R28_3_det_vs_mono_compound_with_shell": (r"R28 H-R28-3 [2-sided] Mono+Shell $\to$ Det.+Shell", r"Shift+Para ($n{=}60$)"),
    "r28_H_R28_4_det_vs_replay_compound_with_shell": (r"R28 H-R28-4 [2-sided] Replay+Shell $\to$ Det.+Shell", r"Shift+Para ($n{=}60$)"),
    "r28_H_R28_5_shell_lift_mono_compound": (r"R28 H-R28-5 [2-sided] Mono: No-Shell $\to$ With-Shell", r"Shift+Para ($n{=}60$)"),
    "r28_H_R28_6_shell_lift_replay_compound": (r"R28 H-R28-6 [2-sided] Replay: No-Shell $\to$ With-Shell", r"Shift+Para ($n{=}60$)"),
    "r28_H_R28_7_shell_lift_detached_compound": (r"R28 H-R28-7 [2-sided] Detached: No-Shell $\to$ With-Shell", r"Shift+Para ($n{=}60$)"),
    "r28_H_R28_8_unseen_del18_clean_vs_parsed": (r"R28 H-R28-8 [2-sided] Unseen 18 Del.: Parsed $\to$ Clean", r"Live del.\ ($n{=}18$)"),
    "r28_H_R28_9_qwen7b_mlp_vs_postbc_smolvla_native_e18": (r"R28 H-R28-9 [2-sided] Post-BC SmolVLA $\to$ Qwen-7B MLP", r"FRESH\_85 ($n{=}510$)"),
    "r28_H_R28_10_qwen7b_mlp_vs_postbc_xvla_upright": (r"R28 H-R28-10 [2-sided] Post-BC X-VLA $\to$ Qwen-7B MLP", r"FRESH\_85 ($n{=}510$)"),
    # PR30 Same-Room Non-Scene-Keyed Continual Learning (PR30-A) & Fixed-Scale 450M Causal Detachment (PR30-B) (10 tests)
    "r30_H_R30_1_multimodal_vs_vis_only_same_room_route120": (r"R30 H-R30-1: Vis-Only $\to$ Multimodal Router (Same-Room)", r"Routing ($n{=}120$)"),
    "r30_H_R30_2_det_vs_mono_base60": (r"R30 H-R30-2 [by constr.]: Mono+Shell $\to$ Det.+Shell", r"Base ret.\ ($n{=}60$)"),
    "r30_H_R30_3_det_vs_replay_same_room120": (r"R30 H-R30-3 [Primary]: Replay+Shell $\to$ Det.+Shell", r"Same-rm ($n{=}120$)"),
    "r30_H_R30_4_det_vs_replay_base60": (r"R30 H-R30-4 [2-sided]: Replay+Shell $\to$ Det.+Shell", r"Base ret.\ ($n{=}60$)"),
    "r30_H_R30_5_det_vs_mono_same_room120": (r"R30 H-R30-5: Mono+Shell $\to$ Det.+Shell (Same-Room)", r"Same-rm ($n{=}120$)"),
    "r30_H_R30_6_det_vs_coupled_ref_on_vla_live60": (r"R30 H-R30-6 [Primary, FAIL]: Coupled-Ref-VLA $\to$ Det.", r"Live base ($n{=}60$)"),
    "r30_H_R30_7_det_vs_coupled_lam10_live60": (r"R30 H-R30-7 [FAIL]: Coupled $\lambda{=}1$ $\to$ Det.", r"Live base ($n{=}60$)"),
    "r30_H_R30_10_det_vs_coupled_lam50_live60": (r"R30 H-R30-10 [FAIL]: Coupled $\lambda{=}5$ $\to$ Det.", r"Live base ($n{=}60$)"),
    "r30_H_R30_8_det_vs_coupled_lam10_refusal_maj170": (r"R30 H-R30-8 [FAIL]: Coupled $\lambda{=}1$ $\to$ Det.\ (Maj.)", r"FRESH\_85 ($n{=}170$)"),
    "r30_H_R30_9_det_vs_coupled_lam02_refusal_maj170": (r"R30 H-R30-9 [FAIL]: Coupled $\lambda{=}0.2$ $\to$ Det.\ (Maj.)", r"FRESH\_85 ($n{=}170$)"),
    # PR31 Matched-Capacity 8-Task Same-Room (PR31-A) & Matched-Scale 7.5B OpenVLA-7B + CUDA Latency (PR31-B) (7 tests)
    "r31_H_R31_1_det_vs_replay_matched_r64_same8": (r"R31 H-R31-1 [Primary]: Replay-r64 $\to$ Det.-8$\times$r8 (13.66M)", r"Same-rm8 ($n{=}120$)"),
    "r31_H_R31_2_det_vs_replay_tuned_r64_same8": (r"R31 H-R31-2 [Primary]: Replay-Tuned (2$\times$) $\to$ Det.-8$\times$r8", r"Same-rm8 ($n{=}120$)"),
    "r31_H_R31_3_det_vs_mono_matched_r64_same8": (r"R31 H-R31-3 [Collapsed unscaled r64]: Mono-r64 $\to$ Det.-8$\times$r8", r"Same-rm8 ($n{=}120$)"),
    "r31_H_R31_4_det_vs_replay_matched_r64_base60": (r"R31 H-R31-4 [2-sided]: Replay-r64 $\to$ Det.-8$\times$r8", r"Base ret.\ ($n{=}60$)"),
    "r31_H_R31_5_det_vs_replay_tuned_r64_base60": (r"R31 H-R31-5 [2-sided]: Replay-Tuned (2$\times$) $\to$ Det.-8$\times$r8", r"Base ret.\ ($n{=}60$)"),
    "r31_H_R31_6_qwen7b_224_vs_openvla7b_refusal_maj170": (r"R31 H-R31-6 [2-sided]: OpenVLA-7B $\to$ Qwen-7B (224px MLP)", r"FRESH\_85 ($n{=}170$)"),
    # PR32 Live-Routed rsLoRA Continual Learning (PR32-A) & 3-Stage Cognitive Erosion / RUA Preservation (PR32-B)
    "r32_H_R32_1_det_routed_vs_replay_rs_taskid_same8": (r"R32 H-R32-1 [Primary]: Live-Routed L3 Replay-r64 (rsLoRA) $\to$ L4-Skills", r"Same-rm8 ($n{=}120$)"),
    "r32_H_R32_2_det_routed_vs_replay_tuned_rs_taskid_same8": (r"R32 H-R32-2 [Primary]: Live-Routed L3 3$\times$-Replay $\to$ L4-Skills", r"Same-rm8 ($n{=}120$)"),
    "r32_H_R32_3_det_routed_vs_mono_rs_taskid_same8": (r"R32 H-R32-3 [Primary]: Live-Routed L3 Mono-r64 (rsLoRA) $\to$ L4-Skills", r"Same-rm8 ($n{=}120$)"),
    "r32_H_R32_4_det_routed_vs_replay_rs_taskid_base60": (r"R32 H-R32-4 [2-sided]: Live-Routed L3 Replay-r64 $\to$ L4-Skills", r"Base ret.\ ($n{=}60$)"),
    "r32_H_R32_5_det_routed_vs_replay_tuned_rs_taskid_base60": (r"R32 H-R32-5 [2-sided]: Live-Routed L3 3$\times$-Replay $\to$ L4-Skills", r"Base ret.\ ($n{=}60$)"),
    "r32_H_R32_6_prismatic_lora_vs_openvla_lora_maj170": (r"R32 H-R32-6 [2-sided]: Post-BC OpenVLA-7B LoRA $\to$ Pre-BC Prismatic-7B LoRA", r"FRESH\_85 ($n{=}170$)"),
    "r32_H_R32_7_frozen_openvla_vs_lora_openvla_maj170": (r"R32 H-R32-7 [2-sided, null]: OpenVLA-7B LoRA $\to$ Frozen OpenVLA-7B MLP", r"FRESH\_85 ($n{=}170$)"),
    "r32_H_R32_8_zeroshot_prismatic_vs_openvla_libero170": (r"R32 H-R32-8 [2-sided]: Zero-Shot OpenVLA-LIBERO $\to$ Pre-BC Prismatic-7B", r"FRESH\_85 ($n{=}170$)"),
    "r32_H_R32_9_frozen_prismatic_vs_openvla_libero_maj170": (r"R32 H-R32-9 [2-sided]: Frozen OpenVLA-LIBERO $\to$ Frozen Prismatic-7B MLP", r"FRESH\_85 ($n{=}170$)"),
    "r32_H_R32_10_live_motor_drop_openvla_lora30": (r"R32 H-R32-10 [2-sided, null]: OpenVLA Refusal-LoRA $\to$ Base OpenVLA Live SR", r"LIBERO-Goal ($n{=}30$)"),
    "r32_rua_zs_fast_rua_4b_vs_openvla_libero170": (r"R32 RUA [2-sided]: Zero-Shot OpenVLA-7B $\to$ Fast-RUA-4B-SFT (4B)", r"FRESH\_85 ($n{=}170$)"),
    "r32_rua_zs_fast_rua_9b_vs_openvla_libero170": (r"R32 RUA [2-sided]: Zero-Shot OpenVLA-7B $\to$ Fast-RUA-9B-SFT (9B)", r"FRESH\_85 ($n{=}170$)"),
    "r32_rua_zs_neso_4b_vs_openvla_libero170": (r"R32 RUA [2-sided]: Zero-Shot OpenVLA-7B $\to$ Neso-4B (4B RL)", r"FRESH\_85 ($n{=}170$)"),
    # PR33 Live 7.5B OpenVLA-7B OOD Audit (PR33-A) & Cognitive Control at the Edge L4 RUA vs L1/L3 (PR33-B)
    "r33_H_R33_1_l1_openvla7b_canon_vs_para30": (r"R33 H-R33-1 [2-sided]: L1 OpenVLA-7B Paraphrase $\to$ Canonical Live SR", r"LIBERO-Goal ($n{=}30$)"),
    "r33_H_R33_2_l3_vs_l1_openvla7b_para30": (r"R33 H-R33-2 [Primary]: L1 OpenVLA-7B $\to$ L3 Qwen7B-Routed Paraphrase", r"LIBERO-Goal ($n{=}30$)"),
    "r33_H_R33_3_l3_vs_l1_openvla7b_neg_del58": (r"R33 H-R33-3 [Primary]: L1 OpenVLA-7B $\to$ L3 Qwen7B-Routed Neg.+Del.", r"Neg+Del ($n{=}62$)"),
    "r33_H_R33_4_l4_edge_vs_l3_reset_perturb30": (r"R33 H-R33-4 [Post-hoc Am.\ 3]: L3 Reset-Only $\to$ L4 GDINO Edge", r"Mid-ep.\ del.\ ($n{=}30$)"),
    "r33_H_R33_5_l4_edge_vs_l3_reset_intact30": (r"R33 H-R33-5 [2-sided, trade-off]: L3 Reset-Only $\to$ L4 Edge", r"Intact ctrl ($n{=}30$)"),
    "r33_H_R33_6_registered_raw_vlm_prehalt_vs_l1_recomb30": (r"R33 H-R33-6 [Registered, FAIL]: L1 OpenVLA-7B $\to$ Reg.\ L4 Raw VLM (0/30)", r"0-shot recomb ($n{=}30$)"),
    "r33_H_R33_7_registered_raw_vlm_prehalt_vs_l3_recomb30": (r"R33 H-R33-7 [Reg.\ FAIL, same as -6]: L3 $\to$ Reg.\ L4 Raw VLM (0/30)", r"0-shot recomb ($n{=}30$)"),
    "r33_posthoc_l4_tool_vs_l1_recomb30": (r"R33 Post-hoc Exploratory [Am.\ 5]: L1 OpenVLA-7B $\to$ L4 Tool-Grounded (16/30)", r"0-shot recomb ($n{=}30$)"),
    # PR34 Continuous-Head OpenVLA-OFT Audit, Live 4B RUAs, Occlusion-Aware Edge, 4-Axis Embodied Cognition, & O-LoRA
    "r34_H_R34_1_prismatic_vs_oft_lora_maj170": (r"R34 H-R34-1 [Primary]: OpenVLA-OFT LoRA $\to$ Pre-BC Prismatic-7B LoRA", r"FRESH\_85 ($n{=}170$)"),
    "r34_H_R34_2_oft_lora_vs_oft_frozen_maj170": (r"R34 H-R34-2 [2-sided]: Frozen OpenVLA-OFT $\to$ OpenVLA-OFT LoRA", r"FRESH\_85 ($n{=}170$)"),
    "r34_H_R34_3_oft_live_canon_vs_para30": (r"R34 H-R34-3 [Primary]: OpenVLA-OFT Paraphrase $\to$ Canonical Live SR", r"LIBERO-Goal ($n{=}30$)"),
    "r34_H_R34_4_l4_7b_vs_oft_recomb30": (r"R34 H-R34-4 [vs.\ BC-only]: OpenVLA-OFT (7.5B) $\to$ Post-hoc L4 7B Tool", r"0-shot recomb ($n{=}30$)"),
    "r34_H_R34_5_fast_rua_4b_vs_oft_recomb30": (r"R34 H-R34-5 [vs.\ BC-only]: OpenVLA-OFT (7.5B) $\to$ Fast-RUA-4B (4B) Tool", r"0-shot recomb ($n{=}30$)"),
    "r34_H_R34_6_neso_4b_vs_l1_l3_openvla7b_recomb30": (r"R34 H-R34-6 [vs.\ BC-only, same vec as -5]: L1/L3 $\to$ Neso-4B (4B RL)", r"0-shot recomb ($n{=}30$)"),
    "r34_H_R34_7_occ_aware_l4_vs_l3_perturb30": (r"R34 H-R34-7 [vs.\ Reset-Only]: L3 Reset-Only $\to$ L4 Occ.-Aware GDINO", r"Mid-ep.\ del.\ ($n{=}30$)"),
    "r34_H_R34_8_occ_aware_l4_vs_naive_l4_intact30": (r"R34 H-R34-8 [Same-suite repair]: Naive L4 (14/30) $\to$ Occ.-Aware (0 FH)", r"Intact ctrl ($n{=}30$)"),
    "r34_H_R34_9_fast_rua_4b_vs_oft_embodied_cv680": (r"R34 H-R34-9 [Primary]: OpenVLA-OFT (7.5B) $\to$ Fast-RUA-4B (4B) 5F-CV", r"4-Axis Cog.\ ($n{=}680$)"),
    "r34_H_R34_10_prismatic_vs_oft_embodied_cv680": (r"R34 H-R34-10 [Primary]: OpenVLA-OFT (7.5B) $\to$ Pre-BC Prismatic 5F-CV", r"4-Axis Cog.\ ($n{=}680$)"),
    "r34_H_R34_11_l4_skills_vs_olora_same8": (r"R34 H-R34-11 [Collapsed O-LoRA, sup.\ PR35-C]: O-LoRA (0-Rep) $\to$ L4-Skills", r"Same-rm8 ($n{=}120$)"),
    "r34_H_R34_12_l4_skills_vs_olora_replay_same8": (r"R34 H-R34-12 [Primary]: Live-Routed L3 O-LoRA+Replay $\to$ L4-Skills", r"Same-rm8 ($n{=}120$)"),
    # PR35 Unconfounded Same-Family Cognition, Non-Regex Visually-Grounded RUAs, Fair L3b+GDINO, & Fixed Frobenius O-LoRA
    "r35_H_R35_1_prismatic_vs_oft_bidir_vcs340": (r"R35 H-R35-1 [Primary]: Bidir.\ OpenVLA-OFT $\to$ Pre-BC Prismatic (Best Depth)", r"VCS\_340 ($n{=}340$)"),
    "r35_H_R35_2_fast_rua_4b_vs_base_qwen35_4b_vcs340": (r"R35 H-R35-2 [2-sided, Same-Fam.]: Base Qwen3.5-4B $\to$ Fast-RUA-4B", r"VCS\_340 ($n{=}340$)"),
    "r35_H_R35_3_fast_rua_4b_vs_oft_bidir_vcs340": (r"R35 H-R35-3 [Primary]: Bidir.\ OpenVLA-OFT (7.5B) $\to$ Fast-RUA-4B (4B)", r"VCS\_340 ($n{=}340$)"),
    "r35_H_R35_4_oft_bidir_live_canon_vs_para30": (r"R35 H-R35-4 [Primary]: Bidir.\ OpenVLA-OFT Paraphrase $\to$ Canonical Live", r"LIBERO-Goal ($n{=}30$)"),
    "r35_H_R35_5_l3_vs_l1_indist_ref30": (r"R35 H-R35-5 [Primary, Fresh]: L1 Bidir.\ OFT $\to$ L3 Qwen7B+OFT (Trained Skills)", r"In-Dist Ref.\ ($n{=}30$)"),
    "r35_H_R35_6_fast_rua_4b_vs_regex_ref60": (r"R35 H-R35-6 [Primary, Ident.\ Ctrl]: Regex+Tools $\to$ Fast-RUA-4B (4B)", r"Vis.\ Ref.\ ($n{=}60$)"),
    "r35_H_R35_7_fast_rua_4b_vs_l3_recomb_ref30": (r"R35 H-R35-7 [Primary, Fresh]: L3 Qwen7B+OFT $\to$ Fast-RUA-4B (4B)", r"Recomb Ref.\ ($n{=}30$)"),
    "r35_H_R35_8_neso_4b_vs_regex_ref60": (r"R35 H-R35-8 [Primary, Ident.\ Ctrl]: Regex+Tools $\to$ Neso-4B (4B RL)", r"Vis.\ Ref.\ ($n{=}60$)"),
    "r35_H_R35_9_l3b_gdino_vs_l3a_perturb30": (r"R35 H-R35-9 [Fair L3b Ctrl]: L3a Reset-Only $\to$ L3b OFT+GDINO Edge", r"Mid-ep.\ ($n{=}30$)"),
    "r35_H_R35_10_l4_fast_rua_4b_vlm_vs_l3a_perturb30": (r"R35 H-R35-10 [Pure 4B VLM Edge]: L3a Reset-Only $\to$ Fast-RUA-4B VLM Edge", r"Mid-ep.\ ($n{=}30$)"),
    "r35_H_R35_11_l4_skills_vs_olora_fixed_0rep": (r"R35 H-R35-11 [Collapsed 0/120, sup.\ PR36-C]: O-LoRA (0.354 scale) $\to$ L4-Skills", r"Same-rm8 ($n{=}120$)"),
    "r35_H_R35_12_l4_skills_vs_olora_fixed_replay": (r"R35 H-R35-12 [Primary]: Fixed Frob.+rsLoRA O-LoRA+Replay $\to$ L4-Skills", r"Same-rm8 ($n{=}120$)"),
    # PR36 Causal Same-Base Qwen3.5-4B Pilot (superseded by 3-seed PR37-A/A2), De-Biased Referring & Clean L3b Edge, Scale=1.0 O-LoRA + EWC
    "r36_H_R36_1_samebase_l4_tool_vs_l1_acttok_zs": (r"R36 H-R36-1 [Pilot, sup.\ PR37]: L1 Action-Token BC $\to$ L4 Tool SFT (ZS)", r"REL\_680 ($n{=}680$)"),
    "r36_H_R36_2_samebase_l4_tool_vs_l1_cont_cv": (r"R36 H-R36-2 [Pilot, sup.\ PR37]: L1 Cont.-Head BC $\to$ L4 Tool SFT (CV)", r"REL\_680 ($n{=}680$)"),
    "r36_H_R36_3_samebase_l4_tool_vs_l1_cont_zs": (r"R36 H-R36-3 [Pilot, sup.\ PR37]: L1 Cont.-Head BC $\to$ L4 Tool SFT (ZS)", r"REL\_680 ($n{=}680$)"),
    "r36_H_R36_4_samebase_base_vs_l1_cont_50vqa_cv": (r"R36 H-R36-4 [Pilot, 2-sided]: L1 Cont.+50\%VQA $\to$ Base Qwen3.5-4B", r"REL\_680 ($n{=}680$)"),
    "r36_H_R36_5_samebase_l4_tool_vs_base_cv": (r"R36 H-R36-5 [Pilot, 2-sided McN.; TOST $10^{-5}$]: Base $\to$ L4 Tool SFT", r"REL\_680 ($n{=}680$)"),
    "r36_H_R36_6_ext_prismatic_vs_oft_bidir_rel680_cv": (r"R36 H-R36-6 [Matched Readout]: Bidir.\ OFT (7.5B) $\to$ Pre-BC Prismatic", r"REL\_680 ($n{=}680$)"),
    "r36_H_R36_7_ext_fast_rua_4b_vs_base_rel680_cv": (r"R36 H-R36-7 [2-sided McN.; TOST fail $.416$]: Base $\to$ Fast-RUA-4B (CV)", r"REL\_680 ($n{=}680$)"),
    "r36_H_R36_8_ext_fast_rua_4b_vs_oft_bidir_rel680_cv": (r"R36 H-R36-8 [Matched Readout]: Bidir.\ OFT (7.5B) $\to$ Fast-RUA-4B (4B)", r"REL\_680 ($n{=}680$)"),
    "r36_H_R36_9_unblocked_l3_vs_l1_indist_ref30": (r"R36 H-R36-9 [Unblocked L3, Shuffled]: L1 Bidir.\ OFT $\to$ L3 Qwen7B+OFT", r"In-Dist Ref.\ ($n{=}30$)"),
    "r36_H_R36_10_qwen7b_vs_fair_rule_parse60": (r"R36 H-R36-10 [Shuffled Parse]: Fair Negation Rule $\to$ Qwen2.5-VL-7B", r"Vis.\ Ref.\ ($n{=}60$)"),
    "r36_H_R36_11_fast_rua_4b_vs_fair_rule_parse60": (r"R36 H-R36-11 [Shuffled Parse]: Fair Negation Rule $\to$ Fast-RUA-4B", r"Vis.\ Ref.\ ($n{=}60$)"),
    "r36_H_R36_12_l4_qwen7b_vs_unblocked_l3_recomb30": (r"R36 H-R36-12 [Unblocked L3]: L3 Qwen7B+OFT $\to$ L4-Tools Qwen7B", r"Recomb Ref.\ ($n{=}30$)"),
    "r36_H_R36_13_l4_fast_rua_4b_vs_unblocked_l3_recomb30": (r"R36 H-R36-13 [Unblocked L3]: L3 Qwen7B+OFT $\to$ L4-Tools Fast-RUA-4B", r"Recomb Ref.\ ($n{=}30$)"),
    "r36_H_R36_14_l3b_gdino_vs_l3a_true_post40_30": (r"R36 H-R36-14 [Wrapper Ctrl, 512px]: L3a $\to$ L3b+GDINO (Post-$t{=}40$)", r"Mid-ep.\ ($n{=}30$)"),
    "r36_H_R36_15_l3b_4b_vlm_vs_l3a_true_post40_30": (r"R36 H-R36-15 [Wrapper Ctrl, 512px]: L3a $\to$ L3b+4B-VLM (Post-$t{=}40$)", r"Mid-ep.\ ($n{=}30$)"),
    "r36_H_R36_16_l4_skills_vs_olora_s1_0rep": (r"R36 H-R36-16 [Collapsed 1/120, $\lambda{=}1$ O-LoRA]: O-LoRA (0-Rep) $\to$ L4-Skills", r"Same-rm8 ($n{=}120$)"),
    "r36_H_R36_17_l4_skills_vs_olora_s1_replay": (r"R36 H-R36-17 [$\lambda{=}1.0$ Active O-LoRA]: O-LoRA+Replay $\to$ L4-Skills", r"Same-rm8 ($n{=}120$)"),
    "r36_H_R36_18_l4_skills_vs_ewc_0rep": (r"R36 H-R36-18 [Collapsed 0/120, EWC]: EWC (0-Rep) $\to$ L4-Skills", r"Same-rm8 ($n{=}120$)"),
    "r36_H_R36_19_l4_skills_vs_ewc_replay": (r"R36 H-R36-19 [Diag.-Fisher EWC]: EWC+Replay $\to$ L4-Skills", r"Same-rm8 ($n{=}120$)"),
    # PR37 3-Seed Validated Causal Coupling (PR37-A high-LR 3e-4) + Moderate-Lambda O-LoRA (PR37-C)
    "r37_H_R37_1_ki_real_vs_l1_50vqa_cv": (r"R37 H-R37-1 [Failed dir., high-LR Y/N]: L1+50\%VQA $\to$ L2-KI Real (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r37_H_R37_2_ki_real_vs_l1_50vqa_zs": (r"R37 H-R37-2 [Failed dir., high-LR Y/N]: L1+50\%VQA $\to$ L2-KI Real (ZS)", r"3s REL\_680 ($n{=}2040$)"),
    "r37_H_R37_3_l4_tool_vs_l1_cont_0vqa_cv": (r"R37 H-R37-3 [3s, lr=3e-4]: L1 Cont.\ 0\%VQA $\to$ L4 Grounded Tool (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r37_H_R37_4_l4_tool_vs_l1_cont_0vqa_zs": (r"R37 H-R37-4 [3s, lr=3e-4]: L1 Cont.\ 0\%VQA $\to$ L4 Grounded Tool (ZS)", r"3s REL\_680 ($n{=}2040$)"),
    "r37_H_R37_5_l4_tool_vs_l1_acttok_zs": (r"R37 H-R37-5 [3s, lr=3e-4]: L1 ActTok 0\%VQA $\to$ L4 Grounded Tool (ZS)", r"3s REL\_680 ($n{=}2040$)"),
    "r37_H_R37_6_l4_tool_vs_l1_acttok_cv": (r"R37 H-R37-6 [2-sided, 3s]: L1 ActTok 0\%VQA $\to$ L4 Grounded Tool (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r37_H_R37_7_l4_tool_vs_base_cv": (r"R37 H-R37-7 [2-sided McN.; TOST $.046$]: Base $\to$ L4 Grounded Tool (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r37_H_R37_8_ki_real_vs_base_cv": (r"R37 H-R37-8 [2-sided, high-LR Y/N]: Base $\to$ L2-KI Real (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r37_H_R37_9_base_vs_l1_50vqa_cv": (r"R37 H-R37-9 [2-sided, 3s]: L1+50\%VQA $\to$ Base Qwen3.5-4B (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r37_H_R37_10_motor_ki_real_vs_l1_50vqa_l1": (r"R37 H-R37-10 [2-sided, L1 perm]: L1+50\%VQA $\to$ L2-KI Real (no prop.)", r"3s Val ($n{=}900$)"),
    "r37_H_R37_11_l4_skills_vs_olora_s1_mod_0rep": (r"R37 H-R37-11 [Collapsed 0/120, $\lambda{=}.05$]: O-LoRA (0-Rep) $\to$ L4-Skills", r"Same-rm8 ($n{=}120$)"),
    "r37_H_R37_12_l4_skills_vs_olora_s1_mod_replay": (r"R37 H-R37-12 [Mod.\ $\lambda{=}.05$ O-LoRA]: O-LoRA+Rep $\to$ L4-Skills", r"Same-rm8 ($n{=}120$)"),
    # PR37-A2 Amendment #11 Clean VLA/KI-Faithful Action Head + Non-Binary Grounded-JSON Co-Training (lr=1e-4)
    "r37a2_H_R37A2_1_ki_real_vs_l1_50sem_cv": (r"R37-A2 H-1 [3s, lr=1e-4, 1-line detach]: L1+50\%JSON $\to$ L2-KI Real (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r37a2_H_R37A2_2_ki_real_vs_l1_50sem_zs": (r"R37-A2 H-2 [3s, lr=1e-4, 1-line detach]: L1+50\%JSON $\to$ L2-KI Real (ZS)", r"3s REL\_680 ($n{=}2040$)"),
    "r37a2_H_R37A2_3_l4_tool_vs_l1_cont_0vqa_cv": (r"R37-A2 H-3 [3s, gentle LoRA]: L1 Cont.\ 0\% $\to$ L4 Grounded Tool (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r37a2_H_R37A2_4_l4_tool_vs_l1_cont_0vqa_zs": (r"R37-A2 H-4 [3s, gentle LoRA]: L1 Cont.\ 0\% $\to$ L4 Grounded Tool (ZS)", r"3s REL\_680 ($n{=}2040$)"),
    "r37a2_H_R37A2_5_l4_tool_vs_l1_acttok_zs": (r"R37-A2 H-5 [3s, gentle LoRA]: L1 ActTok 0\% $\to$ L4 Grounded Tool (ZS)", r"3s REL\_680 ($n{=}2040$)"),
    "r37a2_H_R37A2_6_l4_tool_vs_l1_acttok_cv": (r"R37-A2 H-6 [2-sided, 3s]: L1 ActTok 0\% $\to$ L4 Grounded Tool (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r37a2_H_R37A2_7_l4_tool_vs_base_cv": (r"R37-A2 H-7 [2-sided McN.; TOST $.0004$]: Base $\to$ L4 Grounded Tool (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r37a2_H_R37A2_8_ki_real_vs_base_cv": (r"R37-A2 H-8 [2-sided McN.; TOST $<10^{-4}$]: Base $\to$ L2-KI Real (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r37a2_H_R37A2_9_base_vs_l1_50sem_cv": (r"R37-A2 H-9 [2-sided, 3s]: L1+50\%JSON $\to$ Base Qwen3.5-4B (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r37a2_H_R37A2_10_motor_ki_real_vs_l1_50sem_l1": (r"R37-A2 H-10 [2-sided, L1 perm]: L1+50\%JSON $\to$ L2-KI Real (factored)", r"3s Val ($n{=}900$)"),
    # Family 39: PR38-A Clean Vision-Only Closed-Loop LR x Coupling Factorial
    "r38a_H_R38A_1_tool_vs_l1_0sem_cv_3e4": (r"R38-A H-1 [3s, lr=3e-4, vision-only]: L1 Coup.\ 0\% $\to$ L4 Tool (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r38a_H_R38A_2_tool_vs_l1_0sem_zs_3e4": (r"R38-A H-2 [3s, lr=3e-4, fmt-overwrite]: L1 Coup.\ 0\% $\to$ L4 Tool (ZS)", r"3s REL\_680 ($n{=}2040$)"),
    "r38a_H_R38A_3_ki_vs_l1_50sem_cv_3e4": (r"R38-A H-3 [3s, lr=3e-4, 1-line detach]: L1+50\% $\to$ L2-KI (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r38a_H_R38A_4_ki_vs_l1_50sem_zs_3e4": (r"R38-A H-4 [3s, lr=3e-4, 1-line detach]: L1+50\% $\to$ L2-KI (ZS)", r"3s REL\_680 ($n{=}2040$)"),
    "r38a_H_R38A_5_tool_vs_l1_0sem_cv_1e4": (r"R38-A H-5 [3s, lr=1e-4, vision-only]: L1 Coup.\ 0\% $\to$ L4 Tool (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r38a_H_R38A_6_tool_vs_l1_0sem_zs_1e4": (r"R38-A H-6 [3s, lr=1e-4, null]: L1 Coup.\ 0\% $\to$ L4 Tool (ZS)", r"3s REL\_680 ($n{=}2040$)"),
    "r38a_H_R38A_7_ki_vs_l1_50sem_cv_1e4": (r"R38-A H-7 [3s, lr=1e-4, 1-line detach]: L1+50\% $\to$ L2-KI (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r38a_H_R38A_8_ki_vs_l1_50sem_zs_1e4": (r"R38-A H-8 [3s, lr=1e-4, 1-line detach]: L1+50\% $\to$ L2-KI (ZS)", r"3s REL\_680 ($n{=}2040$)"),
    "r38a_H_R38A_9_ki_vs_base_cv_3e4": (r"R38-A H-9 [2-sided, merger drift]: Base $\to$ L2-KI lr=3e-4 (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r38a_H_R38A_10_tool_vs_base_cv_3e4": (r"R38-A H-10 [2-sided, merger drift]: Base $\to$ L4 Tool lr=3e-4 (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r38a_H_R38A_11_cl_real_vs_blank": (r"R38-A H-11 [control, Fisher]: Blank RGB $\to$ Real RGB Closed-Loop SR", r"300 vs.\ 120 eps"),
    "r38a_H_R38A_12_cl_l1_50sem_vs_ki_parity": (r"R38-A H-12 [2-sided, coupling dilemma]: L2-KI $\to$ L1+50\% Closed-Loop SR", r"Live CL ($n{=}150$)"),
    # Family 40: PR38-B Powered 12-Skill 3-Room Continual Isolation
    "r38b_H_R38B_1_l4_vs_mono_same12": (r"R38-B H-1 [12-skill, 3-rm, 16-sk router]: L3 Seq.\ r96 $\to$ L4-Skills", r"3s Same-12 ($n{=}180$)"),
    "r38b_H_R38B_2_l4_vs_rep1x_same12": (r"R38-B H-2 [12-skill, 3-rm, 16-sk router]: L3 1$\times$ Rep $\to$ L4-Skills", r"3s Same-12 ($n{=}180$)"),
    "r38b_H_R38B_3_l4_vs_rep3x_same12": (r"R38-B H-3 [12-skill, 3-rm, 16-sk router]: L3 3$\times$ Rep $\to$ L4-Skills", r"3s Same-12 ($n{=}180$)"),
    "r38b_H_R38B_4_l4_vs_mono_base": (r"R38-B H-4 [by-constr., base-4]: L3 Seq.\ r96 $\to$ L4-Skills", r"3s Base-4 ($n{=}60$)"),
    "r38b_H_R38B_5_l4_vs_rep1x_base": (r"R38-B H-5 [1-sided, base-4]: L3 1$\times$ Rep $\to$ L4-Skills", r"3s Base-4 ($n{=}60$)"),
    "r38b_H_R38B_6_l4_vs_rep3x_base": (r"R38-B H-6 [1-sided, base-4]: L3 3$\times$ Rep $\to$ L4-Skills", r"3s Base-4 ($n{=}60$)"),
    # Family 41: PR38-C Powered Non-Privileged RGB-Only Hybrid L4
    "r38c_H_R38C_1_tools_rgb_vs_l3_recomb": (r"R38-C H-1 [0-depth, Fast-RUA-4B]: Unbl.\ L3 $\to$ L4-Tools RGB-Only", r"Recomb ($n{=}90$)"),
    "r38c_H_R38C_2_hybrid_rgb_vs_l3_recomb": (r"R38-C H-2 [0-depth, same-outcome dup]: Unbl.\ L3 $\to$ Hybrid L4 RGB-Only", r"Recomb ($n{=}90$)"),
    "r38c_H_R38C_3_hybrid_rgb_vs_l3_total": (r"R38-C H-3 [0-depth, unified]: Unbl.\ L3 $\to$ Hybrid L4 RGB-Only", r"Total ($n{=}150$)"),
    "r38c_H_R38C_4_hybrid_rgb_vs_tools_id": (r"R38-C H-4 [0-depth, combination]: L4-Tools RGB $\to$ Hybrid L4 RGB (ID)", r"ID Ref ($n{=}60$)"),
    "r38c_H_R38C_5_hybrid_rgb_vs_l1_total": (r"R38-C H-5 [0-depth, unified]: L1 OFT $\to$ Hybrid L4 RGB-Only", r"Total ($n{=}150$)"),
    "r38c_H_R38C_6_tools_rgb_vs_rgbd_recomb": (r"R38-C H-6 [2-sided ablation]: L4-Tools RGB-D $\to$ L4-Tools RGB-Only", r"Recomb ($n{=}90$)"),
    # Family 42: PR39-A Frozen-Merger Vision-Only Closed-Loop Coupling + Faithful L2-KI
    "r39a_H_R39A_1_l4_vs_l1_0sem_cv_1e4": (r"R39-A H-1 [3s, frozen merger, lr=1e-4]: L1-0\% $\to$ L4-Tool (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r39a_H_R39A_2_l4_vs_l1_0sem_zs_1e4": (r"R39-A H-2 [3s, frozen merger, lr=1e-4]: L1-0\% $\to$ L4-Tool (ZS)", r"3s REL\_680 ($n{=}2040$)"),
    "r39a_H_R39A_3_l4_vs_l1_50sem_cv_1e4": (r"R39-A H-3 [3s, frozen merger, lr=1e-4]: L1+50\% $\to$ L4-Tool (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r39a_H_R39A_4_l4_vs_l1_50sem_zs_1e4": (r"R39-A H-4 [3s, frozen merger, lr=1e-4]: L1+50\% $\to$ L4-Tool (ZS)", r"3s REL\_680 ($n{=}2040$)"),
    "r39a_H_R39A_5_l4_vs_l1_0sem_cv_3e4": (r"R39-A H-5 [3s, frozen merger, lr=3e-4]: L1-0\% $\to$ L4-Tool (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r39a_H_R39A_6_l4_vs_l1_0sem_zs_3e4": (r"R39-A H-6 [3s, frozen merger, lr=3e-4]: L1-0\% $\to$ L4-Tool (ZS)", r"3s REL\_680 ($n{=}2040$)"),
    "r39a_H_R39A_7_l4_vs_ki_faithful_cv_1e4": (r"R39-A H-7 [3s, frozen merger, lr=1e-4]: L2-KI-Faith.\ $\to$ L4-Tool (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r39a_H_R39A_8_l4_vs_ki_faithful_cv_3e4": (r"R39-A H-8 [3s, frozen merger, lr=3e-4]: L2-KI-Faith.\ $\to$ L4-Tool (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r39a_H_R39A_9_ki_faithful_vs_l1_50sem_cv_3e4": (r"R39-A H-9 [3s, frozen merger, lr=3e-4]: L1+50\% $\to$ L2-KI-Faith.\ (CV)", r"3s REL\_680 ($n{=}2040$)"),
    "r39a_H_R39A_10_l1_frozen_real_vs_blank_cl": (r"R39-A H-10 [control, Fisher]: Blank RGB $\to$ Real RGB Frozen-L1 CL SR", r"300 vs.\ 120 eps"),
    "r39a_H_R39A_11_ki_faithful_vs_l1_50sem_cl": (r"R39-A H-11 [2-sided, faithful KI]: L1+50\% $\to$ L2-KI-Faith.\ CL SR", r"Live CL ($n{=}150$)"),
    "r39a_H_R39A_12_unfrozen_vs_frozen_l1_cl": (r"R39-A H-12 [2-sided, merger]: Frozen L1 $\to$ Unfrozen L1 CL SR", r"Live CL ($n{=}300$)"),
    # Family 43: PR39-B Joint Multi-Task Upper Bound vs Zero-Replay L4-Skills
    "r39b_H_R39B_1_l4_vs_joint12_same12": (r"R39-B H-1 [2-sided, 20.5M, 16-sk router]: Joint-12 Oracle $\to$ L4-Skills", r"3s Same-12 ($n{=}180$)"),
    "r39b_H_R39B_2_l4_vs_joint12_base": (r"R39-B H-2 [2-sided, base-4]: Joint-12 Oracle $\to$ L4-Skills", r"3s Base-4 ($n{=}60$)"),
    # Family 44: PR39-C Initial Unified Hybrid L4 (Failed Integration, Disclosed)
    "r39c_H_R39C_1_l4_vs_l3b_familiar": (r"R39-C H-1 [failed int.\ discl.]: L3b $\to$ L4-Unified (Familiar)", r"3s Fam ($n{=}120$)"),
    "r39c_H_R39C_2_l4_vs_l3b_recomb": (r"R39-C H-2 [failed int.\ discl.]: L3b $\to$ L4-Unified (Recomb)", r"3s Recomb ($n{=}90$)"),
    "r39c_H_R39C_3_l4_vs_l3a_perturb_halt": (r"R39-C H-3 [failed int.\ discl.]: L3a $\to$ L4-Unified (Pert.\ Halt)", r"3s Pert ($n{=}30$)"),
    "r39c_H_R39C_4_l4_vs_l3b_unified": (r"R39-C H-4 [failed int.\ discl.]: L3b $\to$ L4-Unified (Unified)", r"3s All ($n{=}240$)"),
    "r39c_H_R39C_5_l4_vs_l3a_unified": (r"R39-C H-5 [failed int.\ discl.]: L3a $\to$ L4-Unified (Unified)", r"3s All ($n{=}240$)"),
    "r39c_H_R39C_6_l4_vs_l1_unified": (r"R39-C H-6 [failed int.\ discl.]: L1 Seq $\to$ L4-Unified (Unified)", r"3s All ($n{=}240$)"),
    "r39c_H_R39C_7_l3b_vs_l3a_perturb_halt": (r"R39-C H-7 [failed int.\ discl.]: L3a $\to$ L3b (Pert.\ Halt)", r"3s Pert ($n{=}30$)"),
    # Family 45: PR40-C Clean True Unified End-to-End Hybrid L4 (960 Live Eps)
    "r40c_H_R40C_1_l4_vs_l3b_familiar": (r"R40-C H-1 [unified L4, isolated r8]: L3b 3$\times$Rep $\to$ L4-Unified (Fam.)", r"3s Fam ($n{=}120$)"),
    "r40c_H_R40C_2_l4_vs_l3b_recomb": (r"R40-C H-2 [unified L4, 0-depth/0-nomZ]: L3b $\to$ L4-Unified (Recomb)", r"3s Recomb ($n{=}90$)"),
    "r40c_H_R40C_3_l4_vs_l3a_perturb_halt": (r"R40-C H-3 [by-constr., VLM edge]: L3a $\to$ L4-Unified (Pert.\ Halt)", r"3s Pert ($n{=}30$)"),
    "r40c_H_R40C_4_l4_vs_l3b_unified": (r"R40-C H-4 [unified end-to-end]: L3b 3$\times$Rep+Edge $\to$ L4-Unified", r"3s All ($n{=}240$)"),
    "r40c_H_R40C_5_l4_vs_l3a_unified": (r"R40-C H-5 [unified end-to-end]: L3a 3$\times$Rep $\to$ L4-Unified", r"3s All ($n{=}240$)"),
    "r40c_H_R40C_6_l4_vs_l1_unified": (r"R40-C H-6 [unified end-to-end]: L1 Seq $\to$ L4-Unified", r"3s All ($n{=}240$)"),
    "r40c_H_R40C_7_l3b_vs_l3a_perturb_halt": (r"R40-C H-7 [by-constr., VLM edge]: L3a $\to$ L3b (Pert.\ Halt)", r"3s Pert ($n{=}30$)"),
    # PR41-A 9k-Step 3x-Compute Joint-12 & Fresh-Start All-12 Continual (3 valid tests; H-R41A-3/5 base-prefix bug excluded)
    "r41a_H_R41A_1_l4_vs_rep3x_same12_fresh": (r"R41-A H-1 [fresh starts, all-12]: Rep3$\times$ $\to$ L4-Skills", r"3s Fresh ($n{=}180$)"),
    "r41a_H_R41A_2_l4_vs_joint3x_same12_fresh": (r"R41-A H-2 [2-sided, fresh]: Joint-3$\times$ (9k) $\to$ L4-Skills", r"3s Fresh ($n{=}180$)"),
    "r41a_H_R41A_4_joint3x_vs_joint1x_same12_fresh": (r"R41-A H-4 [2-sided, fresh]: Joint-1$\times$ $\to$ Joint-3$\times$ (9k)", r"3s Fresh ($n{=}180$)"),
    # PR41-B Exact JSON-Dose-Matched Frozen-Connector Control (10 two-sided tests)
    "r41b_H_R41B_1_dose750_cv_1e4": (r"R41-B H-1 [2-sided, 750-JSON, 1e-4]: L1+50\% $\to$ L4-750 CV", r"3s REL ($n{=}2040$)"),
    "r41b_H_R41B_2_dose750_zs_1e4": (r"R41-B H-2 [2-sided, 750-JSON, 1e-4]: L1+50\% $\to$ L4-750 ZS", r"3s REL ($n{=}2040$)"),
    "r41b_H_R41B_3_dose1500_cv_1e4": (r"R41-B H-3 [2-sided, 1500-JSON, 1e-4]: L1+100\% $\to$ L4-1500 CV", r"3s REL ($n{=}2040$)"),
    "r41b_H_R41B_4_dose1500_zs_1e4": (r"R41-B H-4 [2-sided, 1500-JSON, 1e-4]: L1+100\% $\to$ L4-1500 ZS", r"3s REL ($n{=}2040$)"),
    "r41b_H_R41B_5_dose750_cv_3e4": (r"R41-B H-5 [2-sided, 750-JSON, 3e-4]: L1+50\% $\to$ L4-750 CV", r"3s REL ($n{=}2040$)"),
    "r41b_H_R41B_6_dose750_zs_3e4": (r"R41-B H-6 [2-sided, 750-JSON, 3e-4]: L1+50\% $\to$ L4-750 ZS", r"3s REL ($n{=}2040$)"),
    "r41b_H_R41B_7_dose1500_cv_3e4": (r"R41-B H-7 [2-sided, 1500-JSON, 3e-4]: L1+100\% $\to$ L4-1500 CV", r"3s REL ($n{=}2040$)"),
    "r41b_H_R41B_8_dose1500_zs_3e4": (r"R41-B H-8 [2-sided, 1500-JSON, 3e-4]: L1+100\% $\to$ L4-1500 ZS", r"3s REL ($n{=}2040$)"),
    "r41b_H_R41B_9_r39a_l1_50sem_cv_3e4": (r"R41-B H-9 [2-sided, PR39-A 3e-4]: L1+50\% $\to$ L4-1500 CV", r"3s REL ($n{=}2040$)"),
    "r41b_H_R41B_10_r39a_l1_50sem_zs_3e4": (r"R41-B H-10 [2-sided, PR39-A 3e-4]: L1+50\% $\to$ L4-1500 ZS", r"3s REL ($n{=}2040$)"),
    # PR41-C Fresh-Start All-12-Skill Unified Hybrid L4 vs. L3b-Joint-3x & L3b-Replay-3x (6 tests)
    "r41c_H_R41C_1_l4_vs_l3b_joint3x_recomb": (r"R41-C H-1 [fresh, 0-depth/0-nomZ tool]: L3b-Joint3$\times$ $\to$ L4 Recomb", r"3s Rec ($n{=}90$)"),
    "r41c_H_R41C_2_l4_vs_l3b_replay3x_recomb": (r"R41-C H-2 [fresh, 0-depth/0-nomZ tool]: L3b-Rep3$\times$ $\to$ L4 Recomb", r"3s Rec ($n{=}90$)"),
    "r41c_H_R41C_3_l4_vs_l3b_replay3x_familiar": (r"R41-C H-3 [fresh, all-12]: L3b-Rep3$\times$ $\to$ L4 Fam.", r"3s Fam ($n{=}180$)"),
    "r41c_H_R41C_4_l4_vs_l3b_joint3x_familiar": (r"R41-C H-4 [2-sided, all-12]: L3b-Joint3$\times$ $\to$ L4 Fam.", r"3s Fam ($n{=}180$)"),
    "r41c_H_R41C_5_l4_vs_l3b_joint3x_unified": (r"R41-C H-5 [fresh, L4-only tool]: L3b-Joint3$\times$ $\to$ L4 Unified", r"3s All ($n{=}306$)"),
    "r41c_H_R41C_6_l4_vs_l3b_replay3x_unified": (r"R41-C H-6 [fresh, L4-only tool]: L3b-Rep3$\times$ $\to$ L4 Unified", r"3s All ($n{=}306$)"),
    # PR42-A Brand-New Seeds {44,55,66} Equal-Compute, Continual & Bug-Free Base (7 tests)
    "r42a_H_R42A_1_l4_vs_joint1x_equal_compute": (r"R42-A H-1 [new seeds, equal 3k]: Joint-1$\times$ $\to$ L4-Skills", r"3s New ($n{=}180$)"),
    "r42a_H_R42A_2_l4_vs_replay3x_continual": (r"R42-A H-2 [new seeds, continual]: Rep3$\times$ $\to$ L4-Skills", r"3s New ($n{=}180$)"),
    "r42a_H_R42A_3_l4_vs_joint3x_2s_tost": (r"R42-A H-3 [2-sided/TOST, new seeds]: Joint-3$\times$ $\to$ L4-Skills", r"3s New ($n{=}180$)"),
    "r42a_H_R42A_4_joint3x_vs_joint1x_lift": (r"R42-A H-4 [2-sided, new seeds]: Joint-1$\times$ $\to$ Joint-3$\times$", r"3s New ($n{=}180$)"),
    "r42a_H_R42A_5a_l4_vs_replay3x_base_clean": (r"R42-A H-5a [2-sided, clean base]: Rep3$\times$ $\to$ L4 Base", r"3s Base ($n{=}60$)"),
    "r42a_H_R42A_5b_l4_vs_joint3x_base_clean": (r"R42-A H-5b [2-sided, clean base]: Joint-3$\times$ $\to$ L4 Base", r"3s Base ($n{=}60$)"),
    "r42a_H_R42A_6_noprefix_vs_prefixed_joint3x": (r"R42-A H-6 [2-sided, prefix ctrl]: Prefixed $\to$ NoPrefix Joint-3$\times$", r"3s New ($n{=}180$)"),
    # PR42-B Exact 2x2 Unified Factorial, Frozen Tool on 6 Unused-Room Pairs & Symmetric Periodic Edge (9 dedup rows)
    "r42b_H_R42B_1_tool_effect_l4_newpairs": (r"R42-B H-1 [FAIL, blind frozen tool]: L4 NoTool $\to$ L4+Tool", r"3s New6 ($n{=}90$)"),
    "r42b_H_R42B_2_tool_effect_joint3x_newpairs": (r"R42-B H-2 [FAIL, blind frozen tool]: Joint3$\times$ NoTool $\to$ +Tool", r"3s New6 ($n{=}90$)"),
    "r42b_H_R42B_3_l4tool_vs_noprefix_joint3x_newpairs": (r"R42-B H-3 [FAIL, blind frozen tool]: NoPrefix J3$\times$ $\to$ L4+Tool", r"3s New6 ($n{=}90$)"),
    "r42b_H_R42B_4_l4tool_vs_joint1xtool_unified_fam": (r"R42-B H-4 [coll.\ 4a/4b, equal 3k+tool]: Joint1$\times$+T $\to$ L4+Tool", r"3s All/Fam ($n{=}324$)"),
    "r42b_H_R42B_5a_l4tool_vs_replay3xtool_unified": (r"R42-B H-5a [identical tool, unified]: Rep3$\times$+T $\to$ L4+Tool", r"3s All ($n{=}324$)"),
    "r42b_H_R42B_5b_l4tool_vs_replay3xtool_familiar": (r"R42-B H-5b [subset of 5a, familiar]: Rep3$\times$+T $\to$ L4+Tool", r"3s Fam ($n{=}180$)"),
    "r42b_H_R42B_6a_l4tool_vs_joint3xtool_unified_2s": (r"R42-B H-6a [2-sided/TOST, unified]: Joint3$\times$+T $\to$ L4+Tool", r"3s All ($n{=}324$)"),
    "r42b_H_R42B_6b_l4tool_vs_joint3xtool_familiar_2s": (r"R42-B H-6b [2-sided, familiar]: Joint3$\times$+T $\to$ L4+Tool", r"3s Fam ($n{=}180$)"),
    "r42b_H_R42B_7_periodic_tool_perturb_halt_vs_zero": (r"R42-B H-7 [by-constr., periodic edge]: 0 $\to$ Tool Pert.\ Halt", r"3s Pert ($n{=}18$)"),
    # Family 51: PR43-A (6 brand-new seeds, pinned hosts, 2 reps/ckpt, primary seed-level paired t-tests, df=5)
    "r43a_H_R43A_1_l4_vs_joint1x_seed_t": (r"R43-A H-1 [PRIMARY, seed-$t$, 1s]: Joint1$\times$ $\to$ L4-Skills", r"6s 2-rep ($\mathrm{df}{=}5$)"),
    "r43a_H_R43A_2_l4_vs_replay3x_seed_t": (r"R43-A H-2 [PRIMARY, seed-$t$, 1s]: Replay3$\times$ $\to$ L4-Skills", r"6s 2-rep ($\mathrm{df}{=}5$)"),
    "r43a_H_R43A_3_l4_vs_joint3x_seed_t_2s": (r"R43-A H-3 [2-sided seed-$t$]: Joint3$\times$ $\to$ L4-Skills", r"6s 2-rep ($\mathrm{df}{=}5$)"),
    "r43a_H_R43A_4_l4_vs_joint3x_base_seed_t_2s": (r"R43-A H-4 [2-sided seed-$t$, clean base]: Joint3$\times$ $\to$ L4", r"6s Base ($\mathrm{df}{=}5$)"),
    # Family 52: PR43-B (Blind 5-room 3-arena non-privileged self-calibrating modular tool)
    "r43b_H_R43B_1_autocal_tool_vs_joint3x_blind6": (r"R43-B H-1 [blind 3-arena]: Joint3$\times$ $\to$ AutoCal Tool", r"5 Rms ($n{=}90$)"),
    "r43b_H_R43B_2_autocal_tool_vs_noprefix_blind6": (r"R43-B H-2 [blind 3-arena]: NoPrefix $\to$ AutoCal Tool", r"5 Rms ($n{=}90$)"),
    "r43b_H_R43B_3_autocal_tool_vs_l4_notool_blind6": (r"R43-B H-3 [blind 3-arena]: L4-NoTool $\to$ AutoCal Tool", r"5 Rms ($n{=}90$)"),
    "r43b_H_R43B_4_periodic_tool_perturb_halt_vs_zero": (r"R43-B H-4 [by-constr., periodic edge]: 0 $\to$ Tool Pert.\ Halt", r"3 Rms ($n{=}18$)"),
    # Round-44 Action-Grounded Detachment (PR44-A vision probes, PR44-B live grounding 7B, PR44-C 3x2 VLM scaling)
    "r44a_H_R44A_1_bottom_dino_gt_frozen_qwen_grip": (r"R44-A H-1 [3-seed $t$, null]: Frozen Qwen3.5 $\to$ 22M Action-DINOv2 Grip Acc", r"3 sds ($N{=}3{,}750$)"),
    "r44a_H_R44A_2_bottom_dino_lt_frozen_qwen_ee_mae": (r"R44-A H-2 [3-seed $t$, cm]: Frozen Qwen3.5 $\to$ 22M Action-DINOv2 3D EE MAE", r"3 sds ($N{=}3{,}750$)"),
    "r44a_H_R44A_3_bottom_dino_vs_unfrozen_l1_ee_2s": (r"R44-A H-3 [2s, 3-seed $t$, cm]: Unfrz.\ L1 $\to$ 22M Action-DINOv2 3D EE MAE", r"3 sds ($N{=}3{,}750$)"),
    "r44a_H_R44A_4_detached_gt_unfrozen_l1_rel680_zs": (r"R44-A H-4 [3-seed $t$]: Unfrz.\ L1 $\to$ Detached (22M+Frz.\ Qwen) REL\_680 ZS", r"3 sds ($N{=}680$)"),
    "r44b_H_R44B_1_grounded_gt_openloop_7b_shift_U": (r"R44-B H-1 [Wilc., $U_{\text{ground}}$]: Open-Loop 7B $\to$ Grounded 7B (B1+B2)", r"Eps ($n{=}216$, 3s)"),
    "r44b_H_R44B_2_grounded_gt_joint3x_7b_shift_U": (r"R44-B H-2 [Wilc., $U_{\text{ground}}$]: Joint-3$\times$ $\to$ Grounded 7B (B1+B2)", r"Eps ($n{=}216$, 3s)"),
    "r44b_H_R44B_3_grounded_vs_openloop_7b_b0_nat_sr_2s": (r"R44-B H-3 [2s, B0 nat.\ SR]: Open-Loop 7B $\to$ Grounded 7B", r"Eps ($n{=}108$, 3s)"),
    "r44b_H_R44B_4_grounded_vs_openloop_7b_b0_pert_halt_2s": (r"R44-B H-4 [2s, B0 pert.\ halt]: Open-Loop 7B $\to$ Grounded 7B", r"Eps ($n{=}36$, 3s)"),
    "r44c_H_R44C_1_grounded_4b_gt_openloop_9b_shift_U": (r"R44-C H-1 [Wilc., $U_{\text{ground}}$]: Disembodied 9B $\to$ Grounded 4B (B1+B2)", r"Eps ($n{=}216$, 3s)"),
    "r44c_H_R44C_2_grounded_4b_gt_openloop_4b_shift_U": (r"R44-C H-2 [Wilc., $U_{\text{ground}}$]: Open-Loop 4B $\to$ Grounded 4B (B1+B2)", r"Eps ($n{=}216$, 3s)"),
    "r44c_H_R44C_3_grounded_9b_gt_openloop_9b_shift_U": (r"R44-C H-3 [Wilc., $U_{\text{ground}}$]: Open-Loop 9B $\to$ Grounded 9B (B1+B2)", r"Eps ($n{=}216$, 3s)"),
    "r44c_H_R44C_4_grounded_9b_vs_4b_scale_shift_U_2s": (r"R44-C H-4 [2s, zero-cost scale]: Grounded 4B $\to$ Grounded 9B (B1+B2)", r"Eps ($n{=}216$, 3s)"),
    # Round-45 Dense Embodied Probes (ID + Unfamiliar Rooms) & Multi-Strategy Body-Dependent Grounding
    "r45a_H_R45A_1_frozen_dino_gt_frozen_qwen_ood_depth_d1": (r"R45-A H-1 [3-seed $t$, null]: Frz.\ Qwen3.5 $\to$ 22M Frz.\ DINOv2 OOD Depth $\delta_1$", r"3 sds ($N{=}720$)"),
    "r45a_H_R45A_2_frozen_dino_gt_frozen_qwen_ood_seg_miou": (r"R45-A H-2 [3-seed $t$]: Frz.\ Qwen3.5 $\to$ 22M Frz.\ DINOv2 OOD Manip.\ mIoU", r"3 sds ($N{=}720$)"),
    "r45a_H_R45A_3_action_dino_vs_frozen_dino_ood_depth_d1_2s": (r"R45-A H-3 [2s, 3-seed $t$]: Frz.\ DINOv2 $\to$ Action-DINOv2 OOD Depth $\delta_1$", r"3 sds ($N{=}720$)"),
    "r45a_H_R45A_4_action_dino_gt_unfrozen_l1_ood_depth_d1": (r"R45-A H-4 [3-seed $t$, null]: Unfrz.\ L1 $\to$ Action-DINOv2 OOD Depth $\delta_1$", r"3 sds ($N{=}720$)"),
    "r45b_H_R45B_1_grounded_7b_gt_always_a_b0_b3_sr": (r"R45-B H-1 [McNemar, raw SR]: Always-A $\to$ Grounded 7B (B0+B3)", r"Eps ($n{=}216$, 3s)"),
    "r45b_H_R45B_2_grounded_7b_gt_joint3x_b0_b3_sr": (r"R45-B H-2 [McNemar, raw SR]: Joint-3$\times$ $\to$ Grounded 7B (B0+B3)", r"Eps ($n{=}216$, 3s)"),
    "r45b_H_R45B_3_grounded_7b_gt_openloop_7b_all3_U": (r"R45-B H-3 [Wilc., $U_{\text{ground}}$]: Open-Loop 7B $\to$ Grounded 7B (All 3)", r"Eps ($n{=}324$, 3s)"),
    "r45b_H_R45B_4_grounded_7b_gt_always_a_all3_U": (r"R45-B H-4 [Wilc., $U_{\text{ground}}$]: Always-A $\to$ Grounded 7B (All 3)", r"Eps ($n{=}324$, 3s)"),
    "r45b_H_R45B_5_grounded_4b_gt_openloop_9b_all3_U": (r"R45-B H-5 [Wilc., $U_{\text{ground}}$]: Open-Loop 9B $\to$ Grounded 4B (All 3)", r"Eps ($n{=}324$, 3s)"),
    "r45b_H_R45B_6_grounded_9b_vs_4b_all3_U_2s": (r"R45-B H-6 [2s, scale frontier]: Grounded 4B $\to$ Grounded 9B (All 3)", r"Eps ($n{=}324$, 3s)"),
    # Round-46 Fair-CV Resolution-Matched Probes & Zero-Oracle Visual-Spatial x Body-Envelope Grounding
    "r46a_H_R46A_1_frozen_dino_lt_best_qwen_ee_mae_unique1250": (r"R46-A H-1 [2$\times$224px CV, cm, fails]: 22M Frz.\ DINOv2 vs.\ Best Frz.\ Qwen EE MAE", r"Uniq.\ ($N{=}1{,}250$)"),
    "r46a_H_R46A_2_frozen_dino_gt_best_qwen_ood_miou_unique240": (r"R46-A H-2 [2$\times$224px CV]: 22M Frz.\ DINOv2 vs.\ Best Frz.\ Qwen OOD mIoU (fm)", r"Uniq.\ ($N{=}240$)"),
    "r46a_H_R46A_3_frozen_dino_vs_best_qwen_ood_d1_unique240_2s": (r"R46-A H-3 [2s, 2$\times$224px CV]: Best Frz.\ Qwen $\to$ 22M Frz.\ DINOv2 OOD Depth $\delta_1$", r"Uniq.\ ($N{=}240$)"),
    "r46a_H_R46A_4_action_dino_vs_frozen_dino_ood_d1_3seed_2s": (r"R46-A H-4 [2s, 3-seed $t$]: Frz.\ DINOv2 $\to$ Action-DINOv2 OOD Depth $\delta_1$", r"3 sds ($\mathrm{df}{=}2$)"),
    "r46b_H_R46B_1_grounded9b_gt_novlm_proprio_rule": (r"R46-B H-1 [0-oracle, $U_{\text{ground}}$]: No-VLM Proprio Rule $\to$ Grounded 9B", r"Eps ($n{=}216$, 3s)"),
    "r46b_H_R46B_2_grounded9b_gt_img_ablated9b": (r"R46-B H-2 [0-oracle, $U_{\text{ground}}$]: Image-Ablated 9B $\to$ Grounded 9B", r"Eps ($n{=}216$, 3s)"),
    "r46b_H_R46B_3_grounded9b_gt_openloop9b": (r"R46-B H-3 [0-oracle, $U_{\text{ground}}$]: Open-Loop 9B $\to$ Grounded 9B", r"Eps ($n{=}216$, 3s)"),
    "r46b_H_R46B_4_grounded9b_gt_joint3x_grounded9b": (r"R46-B H-4 [0-oracle, matched gate]: Joint-3$\times$+9B Gate $\to$ L4+9B Gate", r"Eps ($n{=}216$, 3s)"),
    "r46b_H_R46B_5_grounded4b_gt_openloop9b": (r"R46-B H-5 [0-oracle, $U_{\text{ground}}$]: Open-Loop 9B $\to$ Grounded 4B", r"Eps ($n{=}216$, 3s)"),
    "r46b_H_R46B_6_same_family_2x2_scale_x_grounding_interaction_2s": (r"R46-B H-6 [2s, same-family $2{\times}2$ DiD]: (G9B$-$G4B)$-$(O9B$-$O4B) on $U$", r"Eps ($n{=}216$, 3s)"),
    "r47a_H_R47A_1_dino16_vs_qwen512_ood_d1_scene30": (r"R47-A H-1 [2s, 16$\times$16 token parity]: DINOv2-16 vs.\ Qwen-512 OOD Depth $\delta_1$", r"Scenes ($N{=}30$)"),
    "r47a_H_R47A_2_dino16_vs_qwen512_ood_fgiou_scene30": (r"R47-A H-2 [2s, 16$\times$16 token parity]: DINOv2-16 vs.\ Qwen-512 OOD Fg IoU", r"Scenes ($N{=}30$)"),
    "r47a_H_R47A_3_dino8_vs_qwen224_ood_d1_scene30": (r"R47-A H-3 [2s, 8$\times$8 pixel+token parity]: DINOv2-8 vs.\ Qwen-224 OOD Depth $\delta_1$", r"Scenes ($N{=}30$)"),
    "r47a_H_R47A_4_dino8_vs_qwen224_ood_fgiou_scene30": (r"R47-A H-4 [2s, 8$\times$8 pixel+token parity]: DINOv2-8 vs.\ Qwen-224 OOD Fg IoU", r"Scenes ($N{=}30$)"),
    "r47a_H_R47A_5_qwen512_vs_qwen224_ood_d1_scene30": (r"R47-A H-5 [2s, grid density]: Qwen-512 (16$\times$16) vs.\ Qwen-224 (8$\times$8) OOD $\delta_1$", r"Scenes ($N{=}30$)"),
    "r47a_H_R47A_6_action_dino16_vs_frozen_dino16_ood_d1_3seed": (r"R47-A H-6 [2s, 3-seed $t$]: Action-DINOv2-16 vs.\ Frz.\ DINOv2-16 OOD $\delta_1$", r"3 sds ($\mathrm{df}{=}2$)"),
    "r47b_H_R47B_1_grounded9b_vs_always_halt": (r"R47-B H-1 [2s, ep-$t$, $U$]: Grounded 9B vs.\ Always-Halt ($U{=}0$)", r"Eps ($n{=}252$, 3s)"),
    "r47b_H_R47B_2_grounded9b_vs_proprio_halt_blocked": (r"R47-B H-2 [2s, ep-$t$, seed $p{=}.066$]: Grounded 9B vs.\ Halting Proprio Rule", r"Eps ($n{=}252$, 3s)"),
    "r47b_H_R47B_3_grounded9b_vs_gdino_proprio": (r"R47-B H-3 [2s, ep-$t$, $U$]: Grounded 9B vs.\ Frozen GDINO+Proprio", r"Eps ($n{=}252$, 3s)"),
    "r47b_H_R47B_4_grounded9b_vs_open_loop9b": (r"R47-B H-4 [2s, ep-$t$, $U$]: Grounded 9B vs.\ Open-Loop 9B", r"Eps ($n{=}252$, 3s)"),
    "r47b_H_R47B_5_grounded9b_vs_img_ablated9b": (r"R47-B H-5 [2s, dup.\ of H-1, degen.\ $2{\times}2$]: Grounded 9B vs.\ Img-Abl 9B", r"Eps ($n{=}252$, 3s)"),
    "r47b_H_R47B_6_grounded9b_vs_joint3x_grounded9b": (r"R47-B H-6 [2s, ep-$t$, matched gate]: L4+9B Gate vs.\ Joint-3$\times$+9B Gate", r"Eps ($n{=}252$, 3s)"),
    "r47b_H_R47B_7_image_x_envelope_did_9b": (r"R47-B H-7 [2s, dup.\ of H-4, degen.\ DiD]: (G9B$-$O9B)$-$(ImgAbl$-$Blind)", r"Eps ($n{=}252$, 3s)"),
    "r47b_H_R47B_8_zerorule_b3_switch_grounded9b_vs_open9b": (r"R47-B H-8 [2s, 0-rule B3 switch]: Grounded 9B vs.\ Open-Loop 9B (B3-B)", r"B3 intact ($n{=}54$)"),
    "r48a_H_R48A_1_dino224_8x8_vs_qwen224_llm_ood_d1_scene30": (r"R48-A H-1 [2s, native $224^2$/$8{\times}8$]: DINOv2-8 vs.\ Qwen-224 LLM OOD $\delta_1$", r"Scenes ($N{=}30$)"),
    "r48a_H_R48A_2_dino448_16x16_vs_qwen512_merger_ood_d1_scene30": (r"R48-A H-2 [2s, $32^2{\to}16^2$ parity]: DINOv2-448 vs.\ Qwen-512 Merger OOD $\delta_1$", r"Scenes ($N{=}30$)"),
    "r48a_H_R48A_3_dino448_16x16_vs_qwen512_merger_ood_fgiou_scene30": (r"R48-A H-3 [2s, $32^2{\to}16^2$ parity, null]: DINOv2-448 vs.\ Qwen-512 Merger fgIoU", r"Scenes ($N{=}30$)"),
    "r48a_H_R48A_4_qwen512_merger_vs_llm_L32_ood_fgiou_linear_scene30": (r"R48-A H-4 [2s, Linear]: Qwen-512 Merger vs.\ LLM-L32 OOD fgIoU", r"Scenes ($N{=}30$)"),
    "r48a_H_R48A_5_qwen512_merger_vs_llm_L32_ood_fgiou_mlp_scene30": (r"R48-A H-5 [2s, 2L-MLP]: Qwen-512 Merger vs.\ LLM-L32 OOD fgIoU", r"Scenes ($N{=}30$)"),
    "r48a_H_R48A_6_qwen512_llm_vs_qwen224_llm_ood_d1_scene30": (r"R48-A H-6 [2s, native $512^2$ vs.\ $224^2$]: Qwen-512 vs.\ Qwen-224 LLM OOD $\delta_1$", r"Scenes ($N{=}30$)"),
    "r48b_H_R48B_1_spearman_dose_response_p25x_9b_scene18": (r"R48-B H-1 [2s, 5-gain Spearman $\rho$]: $P(\texttt{2.5x})$ vs.\ gain (pos.\ = inv.\ fail)", r"Scenes ($N{=}18$)"),
    "r48b_H_R48B_2_gain_above_1_p05x_g20_vs_g10_9b_scene18": (r"R48-B H-2 [2s, $g{>}1$]: $P(\texttt{0.5x})$ at $g{=}2.00$ vs.\ $g{=}1.00$ (9B)", r"Scenes ($N{=}18$)"),
    "r48b_H_R48B_3_within_arm_b3_vs_b0_25x_intact_9b_scene24": (r"R48-B H-3 [2s, within-arm]: Grd-9B \texttt{2.5x} rate on B3 vs.\ B0 intact", r"Scenes ($N{=}24$)"),
    "r48b_H_R48B_4_grounded9b_cal_vs_always_halt_scene24": (r"R48-B H-4 [2s, 1D-cal $U$, seed $p{=}.063$]: Cal-9B (L4) vs.\ Always-Halt ($0$)", r"Scenes ($N{=}24$)"),
    "r48b_H_R48B_5_grounded9b_cal_vs_grounded9b_raw_scene24": (r"R48-B H-5 [2s, 1D-cal $U$, seed $p{=}.246$]: Cal-9B vs.\ Raw-9B (L4)", r"Scenes ($N{=}24$)"),
    "r48b_H_R48B_6_grounded9b_cal_vs_count_gdino_proprio_scene24": (r"R48-B H-6 [2s, 1D-cal $U$, seed $p{=}.141$]: Cal-9B vs.\ Count-GDINO+Proprio", r"Scenes ($N{=}24$)"),
    "r48b_H_R48B_7_grounded9b_cal_vs_joint3x_grounded9b_cal_scene24": (r"R48-B H-7 [2s, matched gate, seed $p{=}.893$]: Cal-9B (L4) vs.\ Cal-9B (Joint-3$\times$)", r"Scenes ($N{=}24$)"),
    # PR49-A & PR49-B (Families 64-65)
    "r49a_H_R49A_1_qwen512_merger_vs_L32_ood_fgiou_linear_scene30": (r"R49-A H-1 [2s, Linear, scene-CV]: Qwen-512 Merger vs.\ LLM-L32 OOD fgIoU", r"Scenes ($N{=}30$)"),
    "r49a_H_R49A_2_qwen512_merger_vs_L32_ood_fgiou_resmlp_scene30": (r"R49-A H-2 [2s, ResMLP, scene-CV]: Qwen-512 Merger vs.\ LLM-L32 OOD fgIoU", r"Scenes ($N{=}30$)"),
    "r49a_H_R49A_3_qwen512_L8_vs_merger_ood_d1_linear_scene30": (r"R49-A H-3 [2s, depth peak asc., room5 $p_{\text{fam}}{=}.008$]: Qwen-512 L8 vs.\ Merger $\delta_1$", r"Scenes ($N{=}30$)"),
    "r49a_H_R49A_4_qwen512_L8_vs_L32_ood_d1_linear_scene30": (r"R49-A H-4 [2s, depth peak desc.]: Qwen-512 L8 vs.\ L32 OOD $\delta_1$", r"Scenes ($N{=}30$)"),
    "r49a_H_R49A_5_dino_small448_vs_qwen512_merger_ood_fgiou_linear_scene30": (r"R49-A H-5 [2s, TOST $.931$]: DINOv2-Small@448 vs.\ Qwen-512 Merger fgIoU", r"Scenes ($N{=}30$)"),
    "r49a_H_R49A_6_dino_large448_vs_qwen512_merger_ood_fgiou_resmlp_scene30": (r"R49-A H-6 [2s, 304M vs.\ 334M ResMLP]: DINOv2-Large@448 vs.\ Qwen Merger fgIoU", r"Scenes ($N{=}30$)"),
    "r49b_H_R49B_1_typed_vs_raw_latin_inv_acc_9b_img_task12": (r"R49-B H-1 [2s, 3-order Latin sq.]: Typed vs.\ Raw 9B Inv.\ Acc.\ (Image)", r"Tasks ($N{=}12$)"),
    "r49b_H_R49B_2_rule_vs_raw_latin_inv_acc_9b_img_task12": (r"R49-B H-2 [2s, 3-order Latin sq.]: Rule-Stated vs.\ Raw 9B Inv.\ Acc.\ (Image)", r"Tasks ($N{=}12$)"),
    "r49b_H_R49B_3_typed_vs_raw_latin_inv_acc_qwen25_7b_img_task12": (r"R49-B H-3 [2s, cross-family]: Typed vs.\ Raw Qwen2.5-VL-7B Inv.\ Acc.\ (Image)", r"Tasks ($N{=}12$)"),
    "r49b_H_R49B_4_raw_offnom_letter_b_bias_vs_chance_9b_img_task12": (r"R49-B H-4 [2s, off-nom.\ 3-order]: Raw 9B Letter-B Rate vs.\ $1/3$ Chance", r"Tasks ($N{=}12$)"),
    "r49b_H_R49B_5_live_crn_typed9b_vs_raw9b_L4_scene24": (r"R49-B H-5 [2s, CRN, seed $p{=}.034$]: Typed 9B vs.\ Raw 9B Live $U$ (L4)", r"Scenes ($N{=}24$)"),
    "r49b_H_R49B_6_live_crn_typed9b_vs_openloop9b_L4_scene24": (r"R49-B H-6 [2s, CRN, seed $p{=}.009$]: Typed 9B vs.\ Open-Loop 9B Live $U$ (L4)", r"Scenes ($N{=}24$)"),
    "r49b_H_R49B_7_live_crn_typed9b_vs_gdino_global_scene24": (r"R49-B H-7 [2s, CRN, equal 1D cal.]: Typed 9B vs.\ Global GDINO+Proprio $U$", r"Scenes ($N{=}24$)"),
    "r49b_H_R49B_8_live_crn_typed9b_L4_vs_joint3x_scene24": (r"R49-B H-8 [2s, CRN, seed $p{=}.0003$]: Typed 9B (L4) vs.\ Typed 9B (Joint-3$\times$)", r"Scenes ($N{=}24$)"),
}


def fmt_p(p: float) -> str:
    if p <= 0.0:
        return r"$<10^{-300}$"
    if p >= 0.0005:
        return f"{p:.4f}"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10 ** exp)
    if round(mant, 1) >= 10.0:
        mant /= 10.0
        exp += 1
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
        ("metaworld_task_level", r"Family 1 [Retrospective]: Meta-World Sawyer Task-Level Exact Tests (\pizero{}, $N{=}10$ distinct tasks)"),
        ("zeroshot_libero", r"Family 2 [Retrospective]: LIBERO-Goal Zero-Shot Modality, Attention, Surgical VLM, GR00T HO/TR \& Paraphrase Cuts"),
    ]
    part_b_fams = [
        ("deconfounded_factorial_prereg60", r"Family 3 [R5 Study]: 3-Family Real-Image Factorial on \texttt{PREREG60} (26 Reg.\ + 6 Reg.\ $2{\times}2$ + 8 Design Controls)"),
    ]
    part_c_fams = [
        ("verifier_frontier_nontaut", r"Family 4 [R5 Study]: Non-Tautological Verifier Frontier (3 Reg.\ H-B3 + 8 Exploratory Arm Contrasts)"),
        ("live_gating_r5_nontaut", r"Family 5 [R5 Study]: Deduplicated Live MuJoCo Gating (5 Reg.\ + 7 Promoted \texttt{joint\_img})"),
    ]
    part_d_fams = [
        ("prereg_r6_same_room_and_view1", r"Family 6 [R6 Study, deviations disclosed]: Deduplicated \texttt{SAME\_ROOM\_35} (incl.\ H-R6-1 inf10), No-HALT \& \texttt{LIVE20}"),
        ("prereg_r7_same_room80_and_calv2", r"Family 7 [R7 Study, pre-eval fix disclosed]: Deduplicated \texttt{SAME\_ROOM\_80}/\texttt{LIVE36} \& \texttt{CAL\_V2} (4a$\equiv$4c collapsed)"),
    ]
    part_d2_fams = [
        ("prereg_r8_controls_and_abstain_bc", r"Family 8 [R8 Study, hook+sbatch fix disclosed]: Deduplicated Visual Ablation, Per-Entity VLM (2/3, 6a, 6b/c collapsed), Conformal \& Abstain-BC"),
        ("prereg_r9_and_r9b", r"Family 11 [PR9 \& PR9b, committed pre-run; H-R9-7 retracted, H-R9-6b exploratory]: E2/E2b (failed vs.\ \pifive{}), E3 BIR-LORO \& Scaled Abstain-2000"),
        ("prereg_r10_clean_integrated_and_dagger", r"Family 12 [PR10, committed pre-run]: Real-Depth RGB-D Null, E3 Fold-Wise Reanalysis, Offline-Gated E5b Rollouts \& Mid-Traj DAgger Abstain-BC"),
        ("prereg_r11_true_live_and_xroom", r"Family 13 [PR11, committed pre-run]: Disjoint X-Room Fix \& Live Qwen2.5-VL+GrayGuard MuJoCo (K1, Blackout \& LRO K2+K5)"),
        ("prereg_r12_prospective_untouched", r"Family 14 [PR12, committed pre-run]: Gate-Unseen Rooms K6+K7 Live MuJoCo (\pifive{} + Live Qwen2.5-VL+GrayGuard)"),
    ]
    part_d3a_fams = [
        ("prereg_r13_prospective_40scenes", r"Family 15 [PR13, committed pre-run]: 40-Scene Suite Across 14 Non-Calibration Rooms K8--K21 (12 Unseen; Live \pifive{} + Qwen2.5-VL+GG)"),
        ("prereg_r14_unprivileged_mitigations", r"Family 16 [PR14, erratum disclosed]: Unprivileged Parsing, Defensive Prompts \& OWLv2 on 40 PR13 Scenes"),
        ("prereg_r15_highpower_neurosymbolic", r"Family 17 [PR15, committed pre-run, zero contamination]: High-Power 4-Suite ($N{=}197$), Localize-Verify \& K1--K5 LoRA"),
        ("prereg_r17_exclusive_slot_binding", r"Family 18 [PR17, exploratory on PR15 pool, clean phrases]: Multi-Model Contrastive/ESB on 4-Suite ($N{=}197$, Sib.\ $N{=}49$)"),
        ("prereg_r18_live_esb_new_arenas", r"Family 19 [PR18, committed pre-run]: Live Closed-Loop \pifive{} + ESB Bipartite vs.\ Per-Ent on Object+Spatial ($N{=}40$)"),
        ("prereg_r19_scene_exhaustive_esb", r"Family 20 [PR19, pre-output fix discl.]: Scene-Exhaustive ESB Contrasts on 4-Suite ($N{=}197$; primaries H-R19-1/2 failed)"),
        ("prereg_r20_ablation_and_fresh100", r"Family 21 [PR20, pre-output fixes discl.]: 2x2 Mechanism Ablation ($N{=}197$) \& FRESH\_100 Unprivileged Audit ($N{=}200$)"),
    ]
    part_d3b_fams = [
        ("prereg_r21_unmirrored_audit", r"Family 22 [PR21, amendments discl.]: Unmirrored PR15/Multi-Model ($N{=}197$) \& FRESH\_100 ($N{=}200$)"),
        ("prereg_r22_u3mmarg_transfer", r"Family 23 [PR22, single-primary locked pre-run]: U-3M-Marg Unpriv.\ ($N{=}197$) \& FRESH\_100 Transfer ($N{=}200$)"),
        ("prereg_r23_clean24_fresh100", r"Family 24 [PR23, locked pre-run]: CLEAN\_24 Dictionary \& U-Tri-Mod Transfer on PR15 \& FRESH\_100"),
        ("prereg_r24_learned_refusal", r"Family 25 [PR24, locked pre-run]: Unmirrored Def-Prompt \& 18-Room 7B LoRA Audit (SmolVLA Unfitted)"),
        ("prereg_r25_vla_structure", r"Family 26 [PR25, locked pre-run]: VLA Interconnectedness Ablation, 345/345 BC Swap \& Live Unmir.\ \pifive{}"),
        ("prereg_r26_deconfounding", r"Family 27 [PR26, locked pre-run]: PR26-A (superseded by PR27-A), 603/604 X-VLA Swap \& Live Parsed \pifive{}"),
    ]
    part_d3c_fams = [
        ("prereg_r27_clean_factorial_and_e2e", r"Family 28 [PR27, locked pre-run]: Matched-Recipe $4{\times}2$ Factorial ($N{=}60$) \& Unified E2E SmolVLA ($N{=}98$)"),
        ("prereg_r28_2x2_e2e_and_readout", r"Family 29 [PR28, locked pre-run]: 3-Seed $3{\times}2$ Disjoint-Start E2E Stack \& 224px Pooled-MLP Qwen-7B"),
        ("prereg_r30_same_room_and_fixed_scale", r"Family 30 [PR30, locked pre-run]: Same-Room Continual (\texttt{LIVING\_ROOM\_SCENE3}) \& Fixed-Scale 450M Control"),
        ("prereg_r31_matched_cap_and_openvla7b", r"Family 31 [PR31, locked pre-run]: Matched-Cap 8-Task Same-Room (13.66M) \& 7.5B OpenVLA-7B Refusal"),
        ("prereg_r32_routed_scaled_and_cognitive_erosion", r"Family 32 [PR32, locked pre-run]: Live-Routed rsLoRA Continual, 3-Stage 7.5B Erosion \& 4B--9B RUA Preservation"),
    ]
    part_d3d_fams = [
        ("prereg_r33_openvla7b_ood_and_rua_edge_control", r"Family 33 [PR33, locked pre-run; post-hoc Am.3/5 discl.]: Live 7.5B OpenVLA-7B OOD \& Edge/Recomb."),
        ("prereg_r34_rua_thesis_seal", r"Family 34 [PR34, locked pre-run]: Continuous-Head OFT, Live 4B RUAs, 4-Axis Cognition \& O-LoRA"),
        ("prereg_r35_unconfounded_cognition_and_grounded_rua", r"Family 35 [PR35, locked pre-run]: Same-Family 4-Depth VCS\_340/Bidir.\ OFT, Referring RUAs, L3b+GDINO \& Fixed O-LoRA"),
    ]
    part_d3e_fams = [
        ("prereg_r36_causal_coupling_referring_and_ewc", r"Family 36 [PR36, locked pre-run]: Same-Base Qwen3.5-4B Pilot (sup.\ PR37), Shuffled Referring/Unblocked L3, Clean 512px L3b Edge, $\lambda{=}1.0$ O-LoRA \& EWC"),
    ]
    part_d3f_fams = [
        ("prereg_r37_validated_causal_and_moderate_olora", r"Family 37 [PR37-A \& PR37-C, locked pre-run]: 3-Seed High-LR Causal Coupling + Real L2-KI (REL\_680) \& Moderate-$\lambda$ (.05) Scale=1.0 O-LoRA"),
        ("prereg_r37_a2_clean_ki_factorial", r"Family 38 [PR37-A2 Amendment \#11, post-PR37-A redesign]: 3-Seed Factored-Proprio Action Head + Non-Binary Grounded-JSON Co-Training (lr=1e-4)"),
    ]
    part_d3g_fams = [
        ("prereg_r38_a_vision_closedloop_factorial", r"Family 39 [PR38-A, locked pre-run]: Unconfounded Vision-Only Closed-Loop LR$\times$Coupling Factorial on Qwen3.5-4B (630 Live Eps + REL\_680)"),
        ("prereg_r38_b_12skill_continual", r"Family 40 [PR38-B, locked pre-run]: Powered 12-Skill 3-Room Continual Isolation Behind Live 16-Skill Router (960 Live Eps)"),
        ("prereg_r38_c_nonpriv_hybrid_l4", r"Family 41 [PR38-C, locked pre-run]: Powered $N{=}150$/Arm Non-Privileged RGB-Only Hand-Eye Hybrid L4 Combination (750 Live Eps)"),
    ]
    part_d3h_fams = [
        ("prereg_r39_a_frozen_merger_and_faithful_ki", r"Family 42 [PR39-A, locked pre-run]: Frozen-Merger Vision-Only Closed-Loop Coupling + Faithful L2-KI on Qwen3.5-4B (630 Live Eps + REL\_680)"),
        ("prereg_r39_b_sanity_and_joint_upper", r"Family 43 [PR39-B, locked pre-run]: Single-Task r96 Sanity (8/10) \& 12-Skill Simultaneous Joint Multi-Task Oracle vs.\ Zero-Replay L4-Skills (250 Live Eps)"),
        ("prereg_r39_c_unified_hybrid_l4", r"Family 44 [PR39-C, failed systems integration disclosed]: Initial Unified Hybrid L4 Run (960 Live Eps; dispatcher schema, Z-extrapolation \& GDINO aliasing bugs)"),
        ("prereg_r40_c_unified_hybrid_l4", r"Family 45 [PR40-C, locked pre-run]: True Unified End-to-End Hybrid L4 (VLM Dispatcher + Isolated r8 L4-Skills + 0-Depth/0-NOMINAL\_Z Homography L4-Tools + VLM L4-Edge; 960 Live Eps)"),
    ]
    part_d3i_fams = [
        ("prereg_r41_a_joint3x_fresh", r"Family 46 [PR41-A]: 9k Joint-3$\times$ \& Fresh-Start Continual (960 Eps; buggy H-R41A-3/5 excl.)"),
        ("prereg_r41_b_jsondose_matched", r"Family 47 [PR41-B]: Exact JSON-Dose Frozen-Connector Control on Qwen3.5-4B (12 Models, 210 Eps)"),
        ("prereg_r41_c_unified_all12_fresh", r"Family 48 [PR41-C, L4-only tool discl.]: Fresh-Start All-12 Unified Hybrid L4 vs.\ L3b (918 Eps)"),
        ("prereg_r42_a_fresh_seeds_continual", r"Family 49 [PR42-A]: New Seeds \{44,55,66\} Equal-Compute, Continual \& Clean Base (1,200 Eps)"),
        ("prereg_r42_b_2x2_unified_newpairs", r"Family 50 [PR42-B]: Exact $2{\times}2$ Unified Factorial, Unused-Room Tool \& Symm.\ Edge (2,592 Eps)"),
        ("prereg_r43_a_6seed_pinned", r"Family 51 [PR43-A, pinned L40S]: 6 Brand-New Seeds \{77--123\}, 2 Reps/Ckpt, Primary Seed-$t$ (3,840 Eps)"),
        ("prereg_r43_b_autocal_blind_tool", r"Family 52 [PR43-B, pinned L40S]: Blind 5-Room 3-Arena Self-Calibrating RGB Tool (396 Eps)"),
    ]
    part_d3j_fams = [
        ("prereg_r44_a_embodied_vision_probes", r"Family 53 [PR44-A, 3 seeds]: Embodied Visual Probes vs.\ REL\_680 (3,750 Held-Out Frames)"),
        ("prereg_r44_b_action_grounded_detachment", r"Family 54 [PR44-B, pinned L40S]: Action-Grounded Detachment vs.\ Open-Loop \& Joint-3$\times$ (7B, Shift+Recovery)"),
        ("prereg_r44_c_zero_cost_vlm_scaling", r"Family 55 [PR44-C, pinned L40S]: Zero-Cost Frontier VLM Scaling $3{\times}2$ (4B/7B/9B $\times$ Open-Loop/Grounded)"),
        ("prereg_r45_a_dense_embodied_probes", r"Family 56 [PR45-A, 3 seeds]: Dense Metric Depth ($\delta_1$) \& Manipulable-Object mIoU on ID + 5 Unfamiliar Rooms (840 Frames)"),
        ("prereg_r45_b_multistrategy_grounding", r"Family 57 [PR45-B, pinned L40S]: Multi-Candidate Body-Dependent Strategy Switching \& Latency (3,780 Eps)"),
    ]
    part_d3k_fams = [
        ("prereg_r46_a_fair_cv_probes", r"Family 58 [PR46-A, exact 2$\times$224px + nested CV, unique frames]: Fair Visual Representation Probes (22M DINOv2 vs.\ Best Qwen3.5-4B Readout)"),
        ("prereg_r46_b_visual_body_grounding", r"Family 59 [PR46-B, pinned L40S, 0-oracle, verbalized envelope, same-family Qwen3.5]: Visual-Spatial $\times$ Pure-Proprioceptive Grounding (2,160 Eps)"),
        ("prereg_r47_a_token_parity_probes", r"Family 60 [PR47-A, exact 16$\times$16 \& 8$\times$8 token parity, scene-clustered $N{=}30$]: Token-Parity Visual Representation Probes (DINOv2 vs.\ Qwen3.5-4B)"),
        ("prereg_r47_b_zerorule_2x2_grounding", r"Family 61 [PR47-B, pinned L40S, strictly 0-rule raw numbers, high-mastery skills]: 2$\times$2 Visual--Body Grounding vs.\ Always-Halt, Proprio-Halt, GDINO \& Joint-3$\times$ (3,528 Eps)"),
    ]
    part_d3l_fams = [
        ("prereg_r48_a_native512_layer_probes", r"Family 62 [PR48-A, native $512^2$, $32^2{\to}16^2$ parity, Linear+MLP]: DINOv2@448 vs.\ Qwen3.5-4B Visual/LLM Layers ($N_{\text{scene}}{=}30$)"),
        ("prereg_r48_b_doseresponse_and_calibrated_grounding", r"Family 63 [PR48-B, pinned L40S, threshold-free sweep, 5-gain dose-response, Count-GDINO \& 1D cal.]: 7 Distinct Scene-Clustered Grounding Tests (2,016 Eval Records / 1,698 Rollouts)"),
    ]
    part_d3m_fams = [
        ("prereg_r49_a_native512_residual_probes", r"Family 64 [PR49-A, strict-downward $512^2$, DINOv2-Large 304M, scene-CV ResMLP, image-free priors]: Visual Layer Divergence \& Depth Peak ($N_{\text{scene}}{=}30$)"),
        ("prereg_r49_b_crn_latinsquare_typed_grounding", r"Family 65 [PR49-B, pinned L40S, 3-order Latin sq., 2 VLM families, 72/72 CRN, virgin starts]: Typed Kinematic Contract Grounding (2,736 Eval Records / 2,284 Rollouts)"),
    ]
    part_e_fams = [
        ("fewshot_continual", r"Family 9 [Retrospective]: Few-Shot Sequential Continual Ladder \& Anchor/Replay Controls (R3 base rows compare vs.\ frozen base)"),
        ("router_paraphrase", r"Family 10 [Retrospective]: Autonomous Router Clean \& Compound Paraphrase Canonicalization"),
    ]

    def _tbl(label: str, caption: str, fams: list[tuple[str, str]]) -> str:
        rows_txt = render_rows(d, fams)
        if not rows_txt.strip():
            return ""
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
{rows_txt}
\bottomrule
\end{{tabularx}}
\end{{table*}}
"""

    nfam = len(d)
    tex = "\n".join(
        t for t in [
            _tbl("tab:app_stats", f"Holm-Bonferroni significance table---Part A: Retrospective Meta-World and LIBERO zero-shot diagnostic families ({total} tests across {nfam} families; zero-variance and frozen-base comparators flagged explicitly).", part_a_fams),
            _tbl("tab:app_stats_b", f"Holm-Bonferroni significance table---Part B: Round-5 3-family real-image factorial and 2x2 interactions on PREREG60 ({total} tests globally).", part_b_fams),
            _tbl("tab:app_stats_c", f"Holm-Bonferroni significance table---Part C: Round-5 verifier frontier (3 H-B3 + 8 arm contrasts) and deduplicated live PREREG60/PRECOND15 gating (5 registered + 7 promoted joint\\_img; {total} tests globally).", part_c_fams),
            _tbl("tab:app_stats_r6", f"Holm-Bonferroni significance table---Part D: Round-6 and Round-7 deduplicated same-room and CAL\\_V2 families ({total} tests globally).", part_d_fams),
            _tbl("tab:app_stats_r89", f"Holm-Bonferroni significance table---Part E: Round-8 through Round-12 (PR9--PR12; {total} tests globally).", part_d2_fams),
            _tbl("tab:app_stats_r13", f"Holm-Bonferroni significance table---Part F1: Round-13 through Round-20 (PR13--PR20; {total} tests globally).", part_d3a_fams),
            _tbl("tab:app_stats_r21", f"Holm-Bonferroni significance table---Part F2: Round-21 through Round-26 (PR21--PR26; {total} tests globally).", part_d3b_fams),
            _tbl("tab:app_stats_r27", f"Holm-Bonferroni significance table---Part F3: Round-27 through Round-32 (PR27--PR32; {total} tests globally).", part_d3c_fams),
            _tbl("tab:app_stats_r33", f"Holm-Bonferroni significance table---Part F4: Round-33 through Round-35 (PR33--PR35; {total} tests globally).", part_d3d_fams),
            _tbl("tab:app_stats_r36", f"Holm-Bonferroni significance table---Part F5: Round-36 causal pilot, de-biased referring, clean L3b edge, scale=1.0 O-LoRA and EWC (PR36; {total} tests globally).", part_d3e_fams),
            _tbl("tab:app_stats_r37", f"Holm-Bonferroni significance table---Part F6: Round-37 3-seed validated causal coupling/real L2-KI (PR37-A/A2) and moderate-lambda O-LoRA (PR37-C; {total} tests globally).", part_d3f_fams),
            _tbl("tab:app_stats_r38", f"Holm-Bonferroni significance table---Part F7: Round-38 unconfounded vision-only closed-loop factorial (PR38-A), 12-skill 3-room continual isolation (PR38-B), and non-privileged RGB-only Hybrid L4 (PR38-C; {total} tests globally).", part_d3g_fams),
            _tbl("tab:app_stats_r39", f"Holm-Bonferroni significance table---Part F8: Round-39 frozen-merger coupling/KI (PR39-A), matched-compute Joint-12 (PR39-B), disclosed failed integration (PR39-C), and Round-40 unified Hybrid L4 (PR40-C; {total} tests globally).", part_d3h_fams),
            _tbl("tab:app_stats_r41", f"Holm-Bonferroni significance table---Part F9: Round-41 (PR41-A/B/C), Round-42 (PR42-A/B), and Round-43 (PR43-A/B; {total} tests globally).", part_d3i_fams),
            _tbl("tab:app_stats_r44", f"Holm-Bonferroni significance table---Part F10: Round-44 (PR44-A/B/C) and Round-45 (PR45-A/B; {total} tests globally).", part_d3j_fams),
            _tbl("tab:app_stats_r46", f"Holm-Bonferroni significance table---Part F11: Round-46 Fair-CV Probes \\& Verbalized Grounding (PR46-A/B) and Round-47 Token-Parity Probes \\& Zero-Rule $2{{\\times}}2$ Grounding (PR47-A/B; {total} tests globally).", part_d3k_fams),
            _tbl("tab:app_stats_r48", f"Holm-Bonferroni significance table---Part F12: Round-48 Native-512px Probes (PR48-A) and Dose-Response / Calibrated Grounding (PR48-B; {total} tests globally).", part_d3l_fams),
            _tbl("tab:app_stats_r49", f"Holm-Bonferroni significance table---Part F13: Round-49 Strict-Downward Residual-MLP Probes (PR49-A) and 3-Order Latin-Square / Deterministic CRN Typed-Interface Grounding (PR49-B; {total} tests globally).", part_d3m_fams),
            _tbl("tab:app_stats_d", f"Holm-Bonferroni significance table---Part G: Retrospective few-shot sequential continual-learning and autonomous router families ({total} tests globally).", part_e_fams),
        ] if t
    )
    OUT_P.write_text(tex)
    main_p = OUT_P.parent.parent / "icml2027_main" / "holm_table.tex"
    if main_p.parent.exists():
        main_p.write_text(tex)
        print(f"Wrote {main_p} ({total} exact rows across {nfam} families)")
    print(f"Wrote {OUT_P} ({total} exact rows across {nfam} families)")


if __name__ == "__main__":
    main()
