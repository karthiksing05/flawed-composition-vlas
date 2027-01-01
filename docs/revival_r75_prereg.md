# PR75 Confirmatory Preregistration (Strictly Pre-Run Locked)

**Date:** 2026-12-31 (pre-run lock prior to `results/revival/r75_audit/` existing)  
**Scope:** Two targeted confirmatory studies testing (A) resolution-matched `512x512` single-VLM visual verification vs. `512x512` raw five-view RUAs on brand-new LIBERO-17 initial states `[6, 7]`, and (B) a bug-fixed rule-based `no_llm__convex_fec` control (adding the verb `stack` to `_det_target_phrase`) across all 8 arms on 40 brand-new SimplerEnv WidowX layouts `[20..29]`.

---

## Pre-Run Script & Batch SHA-256 Lock

| File | Pre-Run SHA-256 |
|---|---|
| `experiments/revival_r75a_hd512_5rua_fresh67.py` | `92dc0105335775d1d837a921a8621d48b7be499074855311cd01f66396f2e5db` |
| `experiments/revival_r75b_simpler_fresh20.py` | `0c00f92b53fb2d037f5316fc4185f28e3b103011518dc742c98d6e44ad8e5abc` |
| `experiments/revival_r75_full_stats.py` | `484c7a84d99ac620ce24197e0048650e940c59fb0852c242b7ab44f53d73037e` |
| `slurm/jobs/rev_r75a.sbatch` | `9405061c90ad237db7ceaf4605c7c66e8cc7605d5f03e480ae74c0b8f0f1f46c` |
| `slurm/jobs/rev_r75b.sbatch` | `91051ba6983eb79b2a23d8ba64255f2083673c32e3c9e0c945a1ea90d4915b9a` |

---

## PR75-A: Resolution-Matched `512x512` Fresh-Init `[6, 7]` Cluttered LIBERO-17 (All 15 Arms)
- **Motivation:** `Convex VLM+Ridge` (`convex_vlm_plus_ridge_10room.pt`) was trained on `512x512` frames (`10-Rm CV`) where it achieved `0.988` AUROC on `LIBERO 4-Suite`, whereas `PR74-A` rendered `256x256` frames (`frames_256`), yielding `20.6–23.5%` clean false halts on small cluttered grocery objects.
- **Controlled design:** Render brand-new initial states `[6, 7]` (disjoint from `[0, 1]`, `[2, 3]`, `[4, 5]`) at native `512x512` (`frames_512`) and feed the **exact same `512x512` views** to ALL 15 arms (`Raw pi0.5`, `No-LLM + FEC`, `ZS 5v LSE`, `Qwen3.5-9B / Fast-RUA-9B Raw 5v + Sweep`, and all 5 RUAs `Raw 5v` and `+ Convex FEC`). Zero verifier retraining, zero threshold tuning (fixed `tau = 0.50`), zero external detectors, exact same `SYS_PARSE_ZERO_OVERLAP` and 6 diverse indirect refusals. `pi0.5` policy rollouts remain native `256x256` with strict pre-fault actuator clipping and incremental `r75a_meta.json` persistence (logging exact unique sims and 10-episode determinism check).
- **Primary endpoints & exact inference (zero omissions):** All 6 endpoints (`utility_U`, `deleted_halt`, `clean_sr`, `paraphrase_sr`, `diverse_refusal_halt`, `b3_slow_sr`) tested via exact two-sided `2^17` object-clustered sign-flip permutation tests, 5-RUA Holm adjustment across the 5 RUA backbones, and deterministic 17-object bootstrap 95% CIs (both standalone and contrast).
- **Reporting commitment:** Report BOTH `PR74-A` (`256x256`, `inits [4, 5]`) and `PR75-A` (`512x512`, `inits [6, 7]`) transparently regardless of outcome.

## PR75-B: Bug-Fixed `No-LLM` & All 8 Arms on Brand-New SimplerEnv `[20..29]` Layouts
- **Motivation:** In `PR74-D`, `_det_target_phrase` lacked the verb `stack`, causing `no_llm__convex_fec` to pass the raw sentence `"stack the green block on the yellow block"` on `widowx_stack_cube` and deterministically false-halt 10/10 trials across clean, slow, fast, and refusal conditions.
- **Controlled design:** Add `stack` to `_det_target_phrase` (verified unit test: `"stack the green block on the yellow block" -> "a green block"`) and run all 8 arms (`raw_pi0_prefault`, `no_llm__convex_fec`, `qwen35_9b` & `fastrua_9b` x `{raw_5view, raw_5view_sweep, convex_fec}`) on 40 brand-new SimplerEnv WidowX layouts `episode_id in [20..29]` (100% disjoint from `[0..9]` and `[10..19]`), fixed `tau = 0.50`, zero SimplerEnv tuning, pre-fault WidowX clipping.
- **Primary endpoints & exact inference (zero omissions):** All 8 endpoints (`utility_U`, `absent_halt`, `diverse_refusal_halt`, `scope_halt`, `clean_sr`, `paraphrase_sr`, `b3_slow_sr`, `fast2x_sr`) via exact two-sided `2^10` layout-clustered sign-flip tests and deterministic 10-layout bootstrap 95% CIs.
- **Reporting commitment:** Report `PR75-B` cleanly alongside `PR74-D` regardless of outcome.
