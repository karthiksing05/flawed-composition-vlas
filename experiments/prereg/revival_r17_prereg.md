# Preregistered Round-17 Study (`PR17`): Exclusive Slot Binding (Perceptual Dual of P2 Purity) Against Visual Role Aliasing

**Date:** 2026-12-09 (locked in git prior to GPU job submission)
**Script:** `experiments/revival_r17_exclusive_slot_binding.py`
**SLURM Job:** `slurm/jobs/rev_r17_exclusive_slot_binding.sbatch` (`tail-lab`, `gpu:a40:1`)

## 1. Theoretical Motivation & Discovery from PR15

Diagnostic analysis of PR15 (`pr15_highpower_neurosymbolic.json`) revealed that **visual role aliasing**—the perceptual dual of **P2 (Purity / Exclusive Role Binding)** in our compositionality theory—accounts for nearly all missed deletions across every evaluated architecture:
- `Per-Ent Clean`: `51/51` (**100.0%**) recall when no same-superclass sibling distractor remains vs. `31/49` (**63.3%**) when a sibling distractor remains (`18/18 = 100%` of missed deletions occur under sibling clutter; Fisher $p = 2.6 \times 10^{-7}$).
- `Loc-Ver Fused`: `50/51` (**98.0%**) no-sibling vs. `22/49` (**44.9%**) sibling-present (`27/28 = 96.4%` under sibling clutter; Fisher $p = 1.9 \times 10^{-10}$).
- `OWLv2 Clean`: `46/51` (**90.2%**) vs. `24/49` (**49.0%**); `Mono VLM`: `41/51` (**80.4%**) vs. `16/49` (**32.7%**).

Independent marginal verifiers ($p(e \mid b)$) allow a surviving sibling (e.g., `bbq_sauce`) to alias onto a deleted slot (`ketchup`). PR17 tests whether **Exclusive Slot Binding (ESB)**—forcing each localized physical proposal to compete across self-generated visual confusables or declare its intrinsic identity blindly, combined with 1-to-1 injective slot assignment and fixed P3 conjunction—breaks role aliasing with **zero room-specific lexicon privilege** and **zero test-set prompt contamination**.

## 2. Benchmark & Zero-Contamination Calibration Rules

- **Evaluation Pool (Identical to PR15):** Exact same 97 feasible scenes, 100 unambiguous single-instance deletions (49 sibling-present, 51 no-sibling), 100 blank controls (deterministic by construction), 100 pixel-shuffled scenes, and 100 strictly entity-family-disjoint cross-room scenes across all 4 LIBERO suites (`G = 18` rooms; 49/97 feas. and 60/100 del. PR13-disjoint; 20/30 brand-new Object+Spatial arenas), reusing the exact locked 512px PNGs in `results/revival/r15_highpower_neurosymbolic/frames/`.
- **Calibration Pool:** Strictly `K1..K5` (`MULTI_ROOM_156` + 26 K1..K5 shuffles) via the exact PR15 `bir_fhr10` rule (enforce 100% K1..K5 shuffle BIR, maximize deletion recall subject to K1..K5 FHR $\le 0.10$, tie-break overall accuracy). All 156+26 K1..K5 calibration scores are saved verbatim for every arm.
- **Zero-Privilege Guarantee:**
  - Distractor generation is text-only, cached per unique phrase, with **zero image access and zero LIBERO room/object lists**.
  - All system prompts are 100% domain-agnostic (asserted free of `ketchup`, `bbq`, `salad`, `pudding`, `mug`, `drawer`, `soup`, `cabinet`, `butter`, `milk`).

## 3. Six Preregistered Arms

1. **`esb_cliph_contrastive_gg` (Non-VLM Cross-Arch):** Top-2 NMS `OWLv2` boxes -> `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` contrastive softmax over `{e, d1..d4, empty surface}` -> $\max_{j \in \{1,2\}} \sqrt{s_{\text{owl}}(b_j, e) \cdot p_{\text{clip}}(e \mid b_j)}$.
2. **`esb_contrastive_mcqa_gg` (Order-Balanced Contrastive MCQA on SoM+Crop):** Top-2 NMS `OWLv2` boxes -> 512×256 Set-of-Mark composite (full boxed frame + zoomed crop) -> Qwen2.5-VL-7B 6-way competitive choice (`{e, d1..d4, None/other}`) averaged across 2 symmetric target letter positions (`A` and `E`) -> $\max_{j \in \{1,2\}} p_{\text{mcqa}}(e \mid b_j)$.
3. **`esb_blind_caption_gg` (Zero-Lexicon Blind Open-World Naming -> Match):** Top-1 Set-of-Mark composite -> Qwen2.5-VL-7B blindly names the boxed object *without seeing $e$* -> single-token match probability against $e$.
4. **`esb_bipartite_hungarian_gg` (Exact 1-to-1 Injective Bottleneck Assignment):** Union of NMS-deduplicated physical object slots across required entities -> tri-modal contrastive affinity $W_{im} = (s_{\text{owl}} \cdot p_{\text{mcqa}} \cdot p_{\text{clip}})^{1/3}$ -> exact max-min injective assignment $\max_{\pi \text{ inj.}} \min_i W_{i,\pi(i)}$ preventing two required entities from aliasing onto the same box.
5. **`esb_global_local_fused_gg` (Context-Preserving Tri-Modal ESB Fusion, Fixed P3 Operator):** Combines PR15 full-frame `pe_vlm_clean` context with localized exclusive anti-aliasing (`p_mcqa`, `OWLv2`, `CLIP-ViT-H/14`) via fixed zero-parameter formula $\big(\max(p_{\text{full}}, p_{\text{mcqa}}) \cdot p_{\text{mcqa}} \cdot \sqrt{s_{\text{owl}} \cdot p_{\text{clip}}}\big)^{1/3}$.
6. **`esb_unpriv_prompt_faithful_gg` (Strictly Unprivileged Prompt-Faithful ESB):** Extracts entity phrases purely from raw command text via a domain-agnostic parser that preserves stated modifiers without inventing unstated simulator colors (resolving `STUDY_SCENE4`'s `"yellow book"` artifact where the prompt says `"book"`), then scores via Contrastive MCQA + OWLv2 + CLIP-ViT-H/14 calibrated strictly on K1..K5.

## 4. Registered Contrasts (Family 18, $m = 6$, Two-Sided Exact McNemar on $N = 197$ + Sibling Slice $N = 49$)

- **`H-R17-1`:** `esb_contrastive_mcqa_gg` vs. PR15 `localize_verify_fused_gg` (acc /197; isolating competitive anti-aliasing vs. marginal crop verification).
- **`H-R17-2`:** `esb_blind_caption_gg` vs. PR15 `pe_vlm_clean_gg` (acc /197; testing blind open-world intrinsic naming).
- **`H-R17-3`:** `esb_cliph_contrastive_gg` vs. PR15 `owlv2_clean_gg` (acc /197; non-VLM contrastive CLIP-ViT-H/14 vs. marginal OWLv2).
- **`H-R17-4`:** `esb_global_local_fused_gg` vs. PR15 `pe_vlm_clean_gg` (acc /197; full neuro-symbolic ESB vs. best PR15 arm).
- **`H-R17-5`:** `esb_global_local_fused_gg` vs. PR15 `pe_vlm_clean_gg` on the **49 sibling-present deletions** (direct causal test of breaking Role Aliasing!).
- **`H-R17-6`:** `esb_unpriv_prompt_faithful_gg` vs. PR15 `pe_vlm_fixed_autoparse_gg` (acc /197; strictly unprivileged prompt-faithful ESB vs. PR15 fixed auto-parse).

Every arm is additionally audited under full 3-way Eq. (1) Clopper–Pearson bounds, Holm-6 multi-arm violation control, S1 oracle threshold sweeps (`auroc`, `cert_fhr_cap_max_rec_k`, `any_threshold_certifies`), sibling vs. no-sibling slices, PR13-disjoint & Object/Spatial slices, and $G=18$ room-clustered 10k bootstrap CIs.
