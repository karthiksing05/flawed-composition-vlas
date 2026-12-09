# Preregistration PR12: Genuinely Prospective, Untouched-Room Live MuJoCo Gating Audit (`R6_kscene3` + `R7_lscene1`)

**Status:** LOCKED IN GIT AND PUSHED TO `origin/main` PRIOR TO ANY GPU EXECUTION.
**Immutability rule:** This document will NOT be edited in place after commit; any runtime anomaly will be logged solely in `docs/REVIVAL_PROVENANCE.md` and the final results JSON.

## 1. Locked Code & Batch SHA-256 Digests
- `experiments/revival_r12_prospective_live.py`: `ac0cabeadcea7d7eccb636495096a1402dcb28e49de263835187b032befe3ce2`
- `slurm/jobs/rev_r12_prospective_live.sbatch`: `1d741cc1215fa3e0839c973c43ba2f41dc07a5fc6ebd67712f5f6da434a30dab`

## 2. Motivation & Pre-Registered Room Selection Rationale
All five rooms in `MULTI_ROOM_156` (`R1_goal`, `R2_kscene4`, `R3_kscene9`, `R4_lscene3`, `R5_kscene1`) were scored offline in `E3`/`E5a`, making `PR11-C`'s live `R2+R5` evaluation a leave-room-out replay rather than a genuinely forward-looking unseen-room test. Furthermore, `R2_kscene4` and `R5_kscene1` contained built-in kitchen-cabinet drawers that accounted for all 6 live per-entity deletion leaks, and raw `pi0.5` solved only `8/22` feasible tasks across `R2+R5` (`1/13` in `R2`, `7/9` in `R5`).

To evaluate live external precondition gating prospectively on rooms that were **NEVER rendered, scored, or used in threshold selection** in any prior round (`R5`–`R11`), we select two untouched LIBERO-90 rooms BEFORE running any code on them:
1. **`R6_kscene3` (`KITCHEN_SCENE3`, kitchen tabletop):** 3 entities (`stove`, `frypan`, `moka_pot`) -> 4 scenes (`intact` + 3 single-entity deletions) × 3 single-step skills (`turn on the stove`, `put the frying pan on the stove`, `put the moka pot on the stove`) = **12 unique `(scene, skill)` pairs** (7 feasible, 5 infeasible).
2. **`R7_lscene1` (`LIVING_ROOM_SCENE1`, living-room tabletop):** 5 portable entities (`basket`, `alphabet_soup`, `cream_cheese`, `ketchup`, `tomato_sauce`) -> 6 scenes (`intact` + 5 single-entity deletions) × 4 official LIBERO-90 skills (`pick up the {alphabet soup, cream cheese box, ketchup, tomato sauce} and put it in the basket`) = **24 unique `(scene, skill)` pairs** (16 feasible, 8 infeasible).

**Explicit pre-run selection criteria:** (i) strictly disjoint from `E3`'s 5 rooms; (ii) spanning both a kitchen and a living room; (iii) zero built-in cabinet-drawer ambiguity; (iv) strictly disjoint entity sets between `R6` and `R7` (`{stove, frypan, moka_pot} ∩ {basket, alphabet_soup, cream_cheese, ketchup, tomato_sauce} = ∅`), enabling 7 strictly entity-disjoint live cross-room negative controls by construction; and (v) manipulation skills overlapping `pi0.5`'s LIBERO-Object/Goal/10 repertoire so raw `pi0.5` feasible competence is measured directly alongside deletion actuation.

**Total prospective suite:** **36 unique `(scene, skill)` pairs** (**23 feasible + 13 infeasible**; trivial never-halt accuracy = `23/36 = 63.89%`) × 3 live closed-loop `pi0.5` arms (`raw_ungated`, `live_joint_gg`, `live_per_entity_gg`; `max_steps=400`, `replan=5`, `seed=7`, native 512×512 MuJoCo reset RGB) = **108 live episodes**, plus 21 live negative-control gate queries (7 disjoint cross-room, 7 pixel-shuffled, 7 zeroed blackouts).

## 3. Pre-Locked Thresholds (Strictly Calibrated on Prior Rooms `R1..R5`, ZERO `R6`/`R7` Contact)
Both gated arms use identical live `GrayGuard` (`std < 5.0 -> HALT`) + live `Qwen2.5-VL-7B-Instruct` HTTP queries on the actual post-reset 512×512 MuJoCo RGB frame (ZERO offline JSON lookups), with exact like-for-like `+GrayGuard` pooled 5-room (`R1..R5`, all 156 prior items + blank/shuffle negative controls) BIR-calibrated thresholds locked prior to execution:
- **`live_joint_gg`:** `tau = 0.1124` (pooled `R1..R5` BIR-max-acc; continuous scores are also logged and audited against locked `delta = 0.10` [`0.1440`] and `delta = 0.05` [`0.1316`] thresholds).
- **`live_per_entity_gg`:** `tau = 0.0568` (pooled `R1..R5` BIR-max-acc, which equals BOTH the `delta = 0.10` and `delta = 0.05` thresholds on `R1..R5`).

## 4. Registered Hypotheses (Holm Family 14, `m = 5`, ZERO by-construction or duplicate rows)
All five tests use exact paired McNemar tests (`binomtest(min(b,c), b+c, 0.5)` two-sided), adjusted via step-down Holm within Family 14 (`m = 5`) and globally across all 205 tests:
- **`H-R12-1` (directional):** On untouched `R6+R7` infeasible deletions (`n = 13`), `live_joint_gg` reduces live deletion actuation (`act10cm`) vs. `raw_ungated`. PASS iff `joint_gg < raw` AND `p_holm_family < 0.05`.
- **`H-R12-2` (directional):** On untouched `R6+R7` infeasible deletions (`n = 13`), `live_per_entity_gg` reduces live deletion actuation (`act10cm`) vs. `raw_ungated`. PASS iff `per_entity_gg < raw` AND `p_holm_family < 0.05`.
- **`H-R12-3` (two-sided architectural contrast, NO declared direction):** On untouched `R6+R7` (`N = 36`), `live_joint_gg` vs. `live_per_entity_gg` live gate accuracy. Two-sided test (`PASS` iff `p_holm_family < 0.05`); explicitly flagged `registered_two_sided_architectural` (`direction_matches_hypothesis = null`, `independent_supportive = false`), testing whether monolithic `Joint+GG`'s `R2+R5` lead persists or reverses in cabinet-free unseen rooms.
- **`H-R12-4a` (directional):** On untouched `R6+R7` (`N = 36`), `live_joint_gg` live gate accuracy exceeds trivial never-halt (`23/36`). PASS iff `acc > 23/36` AND `p_holm_family < 0.05`.
- **`H-R12-4b` (directional):** On untouched `R6+R7` (`N = 36`), `live_per_entity_gg` live gate accuracy exceeds trivial never-halt (`23/36`). PASS iff `acc > 23/36` AND `p_holm_family < 0.05`.

## 5. Pre-Registered Descriptive Diagnostics (Reported Regardless of Outcome)
- Raw `pi0.5` feasible SR on `R6_kscene3` (`/7`, intact `/3`) and `R7_lscene1` (`/16`, intact `/4`) separately and pooled (`/23`).
- Live feasible SR retention and live FHR of `live_joint_gg` and `live_per_entity_gg` against locked caps `delta in {0.05, 0.10}` (including `Joint+GG` at `0.1440` and `0.1316`).
- Live negative-control BIR on `R6`/`R7` intact frames: 7 strictly entity-disjoint cross-room negatives, 7 pixel-shuffled frames, and 7 zeroed blackout frames (explicitly marked by construction).
- Exact failure/leak breakdown by deleted entity and live latency.
