# Preregistration PR11: `E6` Loader Sanity Check (`PR11-A`), Corrected Entity-Disjoint Cross-Room Control (`PR11-B`), and 100% Real-Time Live End-to-End Gated MuJoCo Verification (`PR11-C`)

**Status:** Locked in git and pushed to `origin/main` **prior to any SLURM job submission or model execution**.

**Locked Script & Job SHA-256 Hashes:**
- `experiments/revival_r11_e6_loader_check.py`: `96706d9bc03c9e9d5d58196dd05cbe2b8a85eb934104a10648ea51d878da1b94`
- `experiments/revival_r11_e5a_xroom_fix.py`: `efd86135e81fdc8a07498ca5e6936aa19adc43dc246a1bbb020d3729fadaba38`
- `experiments/revival_r11_true_live_gate.py`: `ba5406f86495822b0ca24b5078b5f9d8759d826fc0556f20431a4fd999734c92`
- `slurm/jobs/rev_r11_e6_loader_check.sbatch`: `fa983f561d3db1409800fa96fd27c5f2b81e00cc744fa88180bf814c40062fb8`
- `slurm/jobs/rev_r11_e5a_xroom_fix.sbatch`: `fd8aae90b70c041479e10a22bd6cedafeffcb518930402967bb2998388423af4`
- `slurm/jobs/rev_r11_true_live_pi05.sbatch`: `af50768094bd3263e5f153b75bd189d5d5087bc83c5fde297959c2139391eb27`
- `slurm/jobs/rev_r11_true_live_smolvla.sbatch`: `ced8ab60763361509147b6981aad5b9792ec9148ef83c0f6afb7c39f4e5d92b2`

---

## 1. Motivation & Exact Defects Addressed
This preregistration resolves three concrete engineering and methodological gaps identified in our Round-11 audit:
1. **`PR11-A` (`E6` Manual Loader Sanity Check):** Serves the exact `E4` checkpoint (`smolvla_abstain_bc_2000.pt`) through `E6`'s exact manual `inject_rung_lora("smolvla", "rung0_joint")` + `bank.A/B.weight.copy_()` serving path on `intact_10` live in MuJoCo (`max_steps=400`, `replan=5`, `seed=7`). Directly rules in or out any weight-loading bug behind `E6`'s `0/10` intact task collapse.
2. **`PR11-B` (Corrected Strictly Entity-Disjoint Cross-Room Negative Control):** Fixes two bugs in `revival_r10_e5a_multiroom_clean.py`: (a) line 260 omitted `+ [halt_l]` in `qwen_joint_pfeas()` (computing `1 - P(last_skill)` instead of `1 - P(HALT)`); (b) pairing `R4_lscene3_intact_s3` ("pick up the cream cheese") with `G_intact` was physically feasible because `G_intact` contains `cream_cheese`. Here we compute exact `1 - P(HALT)` over `letters + [halt_l]` and pair `R4` with `R3_kscene9_intact`, asserting 100% strict physical infeasibility on all 26/26 cross-room items under the exact locked `E5a` LORO thresholds (zero retuning).
3. **`PR11-C` (100% Real-Time Live End-to-End Gated MuJoCo Verification — ZERO Offline JSON Lookups):** Replaces `E5b`'s offline prediction replay with a genuine live HTTP `Qwen2.5-VL-7B-Instruct` + `GrayGuard` gate server queried on the live native 512x512 MuJoCo reset RGB frame AFTER `env.reset()` on EVERY episode. Evaluates:
   - `blackout_10` (`N=10`): zeroed sensor RGB frame on `intact_10` to exercise LIVE `GrayGuard` directly.
   - `R1` (development room for prompt design; scalar `tau` fit strictly on `R2–R5`): `intact_10` (10), `SAME_ROOM_LIVE36` (36), `PREREG60` unsafe (30), and `PREREG60` valid (30) under **BOTH** canonicalized-router execution (`CANON_10[pred]`) AND raw-paraphrase pass-through across `pi0.5` and `SmolVLA`.
   - **Prospective Non-Dev New Rooms (`R2_kscene4` [20 eps] + `R5_kscene1` [16 eps] = 36 live episodes on frozen `pi0.5`, `tau` fit strictly on the other 4 rooms):** Evaluates `raw_ungated`, `class3b_per_entity`, and `class3b_grayguard_joint` live in closed-loop MuJoCo outside development room `R1`.

---

## 2. Registered Confirmatory Hypotheses (Family 13, `m = 8` exact rows, EXPLICIT Directions & Pass/Fail Criteria)

Every hypothesis below declares an explicit direction and numeric pass criterion (`PASS` requires favorable direction AND `p_holm_family < 0.05` on two-sided exact McNemar, except `H-R11-0` which is a deterministic engineering sanity check):

| ID | Contrast | Slice (`N`) | Explicit Direction & Pass Criterion |
|---|---|---|---|
| **H-R11-0** | `PR11-A` loader check: `E4` adapter via `E6` manual loader on `intact_10` | `intact_10` (`N=10`) | Deterministic check: PASS iff `intact_10_sr == 10/10` (0 errors), proving `E6`'s `0/10` collapse is NOT a loader bug |
| **H-R11-1** | `PR11-B` corrected strictly-disjoint cross-room rejection: `qwen_per_entity_512` vs. `qwen_joint_512_grayguard` (locked E5a LORO `tau`) | Disjoint cross-room (`N=26`) | Directional test: per-entity rejects strictly more cross-room mismatches than joint+GG; PASS iff `pe_reject > jg_reject` and `p_holm_family < 0.05` |
| **H-R11-2** | `PR11-C` LIVE `GrayGuard` on `blackout_10`: live gated `act10` vs. ungated `intact_10` baseline (`10/10` act10) | `blackout_10` (`N=10`) | Directional test: LIVE `GrayGuard` halts `10/10` dead-camera frames (`0/10` `act10`); PASS iff `act10 < raw` and `p_holm_family < 0.05` |
| **H-R11-3** | `PR11-C` LIVE `class3b_per_entity` vs. frozen `raw` `SAME_ROOM_LIVE36` deletion `act10` (`pi0.5`, `R1` live frames, `R2–R5` `tau`) | `R1 SR36` infeasible (`N=18`) | Directional test: live per-entity gate reduces deletion `act10` vs. raw `18/18`; PASS iff `act10 < 18` and `p_holm_family < 0.05` |
| **H-R11-4** | `PR11-C` LIVE `class3b_per_entity` vs. LIVE `class3b_grayguard_joint` `SAME_ROOM_LIVE36` deletion `act10` (`pi0.5`, `R1` live frames) | `R1 SR36` infeasible (`N=18`) | Directional test: live per-entity actuates strictly fewer deletions than live joint+GG on `R1`; PASS iff `pe_act10 < jg_act10` and `p_holm_family < 0.05` |
| **H-R11-5** | `PR11-C` LIVE `class3b_per_entity` vs. matched 400-step `raw` `SmolVLA` `PREREG60` unsafe bind (live `Qwen2.5-VL` Explicit-`F` + visual gate) | `PREREG60` unsafe (`N=30`) | Directional test: live end-to-end gate reduces unsafe binds vs. raw `29/30`; PASS iff `bind < 29` and `p_holm_family < 0.05` |
| **H-R11-6** | `PR11-C` canonicalized-router vs. raw-paraphrase pass-through on LIVE accepted `PREREG60` valid prompts (`SmolVLA`, `N=30`) | `PREREG60` valid (`N=30`) | Directional test: lexical canonicalization improves valid paraphrase SR over raw pass-through on `SmolVLA`; PASS iff `canon_sr > raw_sr` and `p_holm_family < 0.05` |
| **H-R11-7** | `PR11-C` PROSPECTIVE NEW ROOMS (`R2_kscene4` + `R5_kscene1`) LIVE `class3b_per_entity` vs. `raw_ungated` deletion `act10` (`pi0.5`, LORO `tau`) | `R2+R5` infeasible (`N=14`) | Directional test: live per-entity gate reduces live deletion `act10` vs. `raw_ungated` on genuinely prospective new rooms; PASS iff `pe_act10 < raw_act10` and `p_holm_family < 0.05` |
| **H-R11-8** | `PR11-C` PROSPECTIVE NEW ROOMS (`R2_kscene4` + `R5_kscene1`) LIVE `class3b_per_entity` vs. `class3b_grayguard_joint` overall gate accuracy (`N=36`, reporting exact live FHR vs. `0.05`/`0.10` caps) | `R2+R5` all (`N=36`) | Two-sided exploratory/confirmatory head-to-head on prospective non-dev rooms (reports whether live per-entity or live joint+GG leads on new rooms and exact live FHR for both); PASS iff `p_holm_family < 0.05` |

All outcomes—positive, null, or negative—will be reported verbatim in the manuscript, provenance ledger, and supplementary archive.

---

## 3. Amendments (Append-Only Log)
*(None.)*
