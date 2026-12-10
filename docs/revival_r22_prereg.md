# Preregistered Round 22 (`PR22`): Single-Primary Transfer, Phrase-Sensitivity, and Latency Audit of `U-3M-Marg`

## 1. Motivation & Design
In `PR21-A` (18 arms on the reused 197-item unmirrored 4-suite pool), `U-3M-Marg` (`OWLv2` top-2 NMS + 2-way `CLIP-ViT-H-14` marginal softmax + `Qwen2.5-VL-7B` localized crop Yes/No, geometric mean `max_b`, `min` across entities, `GrayGuard std >= 5.0`) was the sole gate to meet uncorrected one-sided item-level Eq. (1) bounds on clean fixed phrases (`4/97` FHR, `80/100` recall, `100/100` true pixel-shuffle, `97/100` cross-room; `bir_fhr10` and `cp_ucb10` select identical `tau = 0.2016`). However, `PR21` did not test `U-3M-Marg` under:
1. the original `"a yellow book"` phrase on `F94–F96` (`PR15` 4-suite phrase sensitivity),
2. unprivileged parsing (`PR15` verbatim parser, zero hand-written dictionary),
3. the genuinely fresh 100-room procedural `FRESH_100` pool (`98/100` MuJoCo visibility-verified, `96/100` strict PR15 parser) — either with exact template phrases (`bookfix` and `origbook`) or unprivileged parsing, or
4. single-query GPU inference latency.

`PR22` locks `U-3M-Marg` as the **sole gate architecture** — importing all scoring constants, unmirroring, calibration, Clopper-Pearson, and full 3-clause sweep functions verbatim from `revival_r21_unmirrored_audit.py` — and evaluates it across all five previously untested settings plus a parity re-check on `PR15` clean phrases (`max_abs_diff < 5e-3` asserted) and 20-query A40 latency profiling.

## 2. Locked File Digests (Pre-Submission)
- Script: `experiments/revival_r22_u3mmarg_transfer.py`
  SHA-256: `29de2a29103bf8c62e1ce7089f0362cdd3ed527e34e3ee09b10ece103a7b44b9`
- SLURM Batch: `slurm/jobs/rev_r22.sbatch`
  SHA-256: `6b0db38b6889adac18391cb23073e3cafd743b23da2a92ea72b92e8123388ff4`
- Output JSON (fresh directory, zero overwrites):
  `results/revival/r22_u3mmarg_transfer/pr22_u3mmarg_transfer.json`

## 3. Registered Arms, Prospective Primary Test, and Paired Hypotheses (`Family 23: F23 PR22`, $m = 3$)
All arms use unmirrored 512px frames (`ImageOps.mirror`), true per-pixel shuffle controls (same seeds as `PR21`), and strict dual K1–K5 calibration (`bir_fhr10` and `cp_ucb10`, zero silent fallbacks).

### Registered Arms (Single Gate Architecture: `U-3M-Marg`)
1. `u_3m_marg_pr15_clean_recheck` — Parity self-check vs. `PR21-A` (`assert max_abs_diff < 5e-3`).
2. `u_3m_marg_pr15_origbook` — Phrase-fix sensitivity on `PR15` (`F94–F96` as `"a yellow book"` instead of `"a book"`). Reports exact FHR, recall, cross-room, and Eq. (1) verdict unchanged.
3. `u_3m_marg_pr15_unpriv_pr15parser` — Unprivileged `PR15` evaluation using verbatim `PR15` parses saved in `PR21-A` (zero hand-written dictionary).
4. **`u_3m_marg_fresh100_exact_bookfix` (Prospective Single-Primary Transfer Test)** — `U-3M-Marg` evaluated on the fresh 100-room `FRESH_100` pool (exact template phrases + `"a book"` fix), reporting full Eq. (1) 3-way verdicts (1-sided and 2-sided Clopper-Pearson), `vis_verified_98` slice, `vis_and_no_yellow_book` slice, and 5-arena breakdown.
5. `u_3m_marg_fresh100_exact_origbook` — `FRESH_100` exact template phrases with original `"a yellow book"`.
6. `u_3m_marg_fresh100_pr15parser` — `FRESH_100` unprivileged evaluation using verbatim `PR15` parses saved in `PR21-B` (zero hand-written dictionary).

### Registered Paired Hypotheses (`Family 23`, Two-Sided Exact McNemar at `bir_fhr10`)
- **`H-R22-1` ($n=197$):** `u_3m_marg_pr15_clean_recheck` vs. `u_3m_marg_pr15_unpriv_pr15parser` (effect of removing hand-written phrases on `U-3M-Marg` accuracy on `PR15`).
- **`H-R22-2` ($n=200$):** `u_3m_marg_fresh100_exact_bookfix` vs. `PR21-B` `f100_u_3m_cont_max_exact_gg` (marginal vs. contrastive 3-model ensemble on `FRESH_100` exact phrases).
- **`H-R22-3` ($n=200$):** `u_3m_marg_fresh100_exact_bookfix` vs. `u_3m_marg_fresh100_pr15parser` (effect of removing exact template phrases on `U-3M-Marg` accuracy on `FRESH_100`).

### Reporting Commitment
Every outcome — whether `U-3M-Marg` certifies, fails to certify, or violates Eq. (1) under `origbook`, unprivileged parsing, or `FRESH_100` — will be reported verbatim in the paper and supplement, alongside exact A40 single-query latency (median and p90 ms).
