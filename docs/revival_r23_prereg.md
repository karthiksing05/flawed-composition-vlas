# Preregistered Round-23 (`PR23`): Clean-Dictionary (`CLEAN_24`) & Tri-Modal Transfer Audit on `FRESH_100` and `PR15`

**Status:** LOCKED PRE-RUN (committed & pushed to `main` prior to GPU job submission).

## 1. Scientific Motivation
Two attribution gaps remained after `PR21` and `PR22`:
1. **Phrasing vs. Layout/Scene Attribution on `FRESH_100`:** `PR22`'s `FRESH_100` `"exact"` arm queried bare object class names (`"a cream cheese"`, `"an alphabet soup"`, `"a tomato sauce"`), whereas `PR15`'s calibration and evaluation used container-noun phrases (`"a cream cheese box"`, `"an alphabet soup can"`, `"a tomato sauce can"`). Because wording and scenes changed simultaneously, `PR22` could not separate container-noun phrasing fragility from scene/layout/size shift on `FRESH_100`.
2. **Untested Highest-AUROC Architecture (`U-Tri-Mod SameBox`) on Parsed Phrases & `FRESH_100`:** `U-Tri-Mod SameBox` (`.969` AUROC on `PR15` clean phrases in `PR21-A`) was never evaluated on `PR15` unprivileged verbatim parsing or on `FRESH_100`.

`PR23` closes both gaps in a single zero-amendment GPU run on unmirrored 512px frames with true per-pixel shuffles and dual calibration (`bir_fhr10` and `cp_ucb10`).

## 2. Pre-Run Locked Artifact SHA-256 Digests
- Script: `experiments/revival_r23_clean24_fresh100.py`
  `SHA-256 = 2d2dfa6161f72227da48bdcab8822545cfb38f6ab5fc811949ae312200fc73e3`
- Batch script: `slurm/jobs/rev_r23.sbatch` (`--partition=tail-lab,overcap --account=tail-lab --gres=gpu:a40:1 --time=02:00:00`)
  `SHA-256 = 3975d9629aaa4c35cda5108ef6f01284d451e12465d5451a552446304493c37f`

## 3. Pre-Registered `CLEAN_24` Phrase Dictionary (Written Before Running)
All 19 `FRESH_100` objects covered by `PR15`'s `TYPE_TO_CLEAN_PHRASE_FIXED` keep their exact `PR15` phrase (`yellow_book -> "a book"` for `bookfix`; `"a yellow book"` logged alongside for `origbook`). The 5 uncovered `FRESH_100` objects follow the identical container-noun naming convention:
- `cookies` -> `"a cookies box"`
- `macaroni_and_cheese` -> `"a macaroni and cheese box"`
- `popcorn` -> `"a popcorn box"`
- `white_storage_box` -> `"a white storage box"`
- `wine_bottle` -> `"a wine bottle"`

## 4. Registered Evaluation Arms (6 Arms, Dual Calibration `bir_fhr10` & `cp_ucb10`)
1. `u_3m_marg_fresh100_clean24_bookfix` (**PRIMARY-1**): `U-3M-Marg` on `FRESH_100` with `CLEAN_24` (`bookfix`), frozen K1–K5 clean $\tau$ (`.2016`).
2. `u_3m_marg_fresh100_clean24_origbook`: `U-3M-Marg` on `FRESH_100` with `CLEAN_24` (`origbook`), frozen K1–K5 clean $\tau$.
3. `u_trimod_fresh100_clean24_bookfix` (**PRIMARY-2**): `U-Tri-Mod SameBox` on `FRESH_100` with `CLEAN_24` (`bookfix`), frozen K1–K5 clean $\tau$ (`.1470`).
4. `u_trimod_fresh100_pr15parser`: `U-Tri-Mod SameBox` on `FRESH_100` with verbatim `PR15` parser (0 dictionary), calibrated on K1–K5 parsed phrases (plus matched-$\tau$ readout at clean $\tau$).
5. `u_trimod_pr15_unpriv_pr15parser`: `U-Tri-Mod SameBox` on `PR15` (197 items + 300 controls) with verbatim `PR15` parser (0 dictionary), calibrated on K1–K5 parsed phrases (plus matched-$\tau$ readout at clean $\tau$).
6. `u_trimod_pr15_clean_recheck`: Self-consistency check reproducing `PR21-A` `u_trimodal_samebox_gg` (`max_abs_diff < 1e-3`).

## 5. Registered Contrasts, Matched-$\tau$ Decomposition, and Diagnostics
- **Contract Certification Rule (Primary):** Eq. (1) under $(\delta{=}.10, \rho{=}.70, 1{-}\varepsilon{=}.90)$ locked in `PR13` (`4a698bd61`), audited on BOTH 1-sided item-level bounds AND 2-sided / distinct-pair / oracle 3-clause sweeps.
- **Four Two-Sided Paired McNemar Contrasts (`Family 24` in Holm):**
  - `H-R23-1`: `U-3M-Marg` `FRESH_100` `CLEAN_24` (`bookfix`) vs. `PR22` `exact_bookfix` (raw class names) at identical frozen clean $\tau$ ($N{=}200$) — isolates container-noun phrasing vs. scene/layout/size on `FRESH_100`.
  - `H-R23-2`: `U-Tri-Mod` `FRESH_100` `CLEAN_24` vs. `U-3M-Marg` `FRESH_100` `CLEAN_24` ($N{=}200$).
  - `H-R23-3`: `U-Tri-Mod` `PR15` clean vs. `PR15` verbatim parser ($N{=}197$).
  - `H-R23-4`: `U-Tri-Mod` `FRESH_100` `CLEAN_24` vs. `FRESH_100` verbatim parser ($N{=}200$).
- **Matched-$\tau$ Decomposition & Pixel-Area Strata:** Logs exact fixed-$\tau$ FHR/Rec/Shuffle/X-Room at BOTH clean $\tau$ and parser $\tau$ for `U-3M-Marg` and `U-Tri-Mod`, plus feasible FHR broken down by smaller required-object segmentation area (`<200 px`, `200–800 px`, `>800 px` at 256×256 from `fresh100_visibility_audit.json`), visibility-verified 98-room slice, and 5-arena AUROC.

## 6. Pre-Execution Batch Environment Note (Before Any Python Process Started)
- Initial Job `5048767` exited at `t=2s` (`FAILED 1:0`, `qt-1`) on `conda activate vla_eval` before Python launched (zero forward passes, zero outputs). Updated `slurm/jobs/rev_r23.sbatch` to invoke the exact `PR22` venv interpreter (`/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python`, amended sbatch `SHA-256 = 9526450889480c2cc1cea8cbe32c20d55868ec0b4e3612bc41dae40078d2df7d`). `experiments/revival_r23_clean24_fresh100.py` (`2d2dfa61...`) is 100% unchanged.

## 7. Execution Log Note (Post-Save Console Print Typo Only)
- Job `5048769` ran verbatim on `qt-1` (`NVIDIA A40`, `tail-lab`, wall `01:05:33`, script `elapsed_sec = 3918.2s`, locked script `SHA-256 = 2d2dfa61...` unchanged) and wrote the complete output JSON (`results/revival/r23_clean24_fresh100/pr23_clean24_fresh100.json`, all 6 arms, `trimod parity max_diff = 0.000862`, matched-$\tau$ decomposition, pixel-size strata, and `H-R23-1..4`). After saving the JSON cleanly (`[PR23 DONE] Saved ...`), the final stdout summary print on line 892 raised `KeyError: 'oracle_max_rec_at_cert_fhr'` (actual JSON key: `oracle_max_rec_at_cert_fhr_k`), causing `sacct` to record `FAILED 1:0`. Because the JSON was already flushed and complete and zero analysis values were affected, the locked script was NOT modified or re-run.
