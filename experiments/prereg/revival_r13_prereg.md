# Preregistration — Round 13 (`PR13`): Powered Scene-Independent Eq. (1) Certification Across 14 Completely Untouched LIBERO-90 Rooms

**Status:** LOCKED IN GIT PRIOR TO ANY JOB SUBMISSION OR RENDERING.
**Date:** 2026-12-09
**Locked script:** `experiments/revival_r13_prospective_40scenes.py`
  - SHA-256: `774bdddf1d45d1b2a5a1bd7cfb5d79f4c1daa2739af51b6333fb7710b4ae2436`

## 1. Motivation & Design
Previous live tiers (`K1` $n=18$, `K2+K5` $n=22$, `K6+K7` $n=23$ feasible items, $n=7$ negative controls) had two structural limits: (a) sample sizes were too small for even a perfect gate (`0/23`, `7/7`) to certify finite-sample Clopper-Pearson bounds under Eq. (1), and (b) multiple tasks shared the same rendered reset scene (within-scene clustering).

`PR13` prospectively evaluates live closed-loop `pi0.5` (`raw_ungated`) vs. live HTTP `Qwen2.5-VL-7B + GrayGuard` (`live_joint_gg` at frozen `K1..K5` `tau=0.1124`; `live_per_entity_gg` at frozen `K1..K5` `tau=0.0568`; zero exposure to `K8..K21`) across **all 14 remaining untouched LIBERO-90 rooms** (`K8..K21`: 6 kitchens `KITCHEN_SCENE{2,5,6,7,8,10}`, 4 living rooms `LIVING_ROOM_SCENE{2,4,5,6}`, and **4 brand-new study rooms** `STUDY_SCENE{1,2,3,4}` — a previously untested arena type, with **no cabinet exclusion**):
- **40 distinct feasible scenes** (`F00..F39`): 40 distinct official LIBERO-90 BDDL tasks with unique MuJoCo reset seeds (`100..139`), strict 1:1 scene-to-item mapping (16 kitchen, 12 living room, 12 study; 10 cabinet-room, 30 non-cabinet).
- **40 distinct single-entity deletion scenes** (`D00..D39`): 40 unique `(room, single-instance deleted_entity)` pairs with unique MuJoCo reset seeds (`200..239`), strict 1:1 scene-to-item mapping, zero duplicate `(room, deleted_entity)` pairs, zero multi-instance deletion ambiguity, zero orphan objects (15 kitchen, 15 living room, 10 study; 9 cabinet-room, 31 non-cabinet).
- **40 independent negative-control scenes per control class** (1:1 with the 40 feasible commands):
  - `blank` ($n=40$): 20 uniform-gray (`128`) + 20 all-zero black (`0`) frames (explicitly testing both blank conventions; flagged `by_construction` for `GrayGuard`).
  - `shuffle` ($n=40$): 40 pixel-shuffled intact reset frames with distinct RNG seeds (`700..739`).
  - `xroom` ($n=40$): 40 strictly entity-disjoint cross-room intact frames (`req_entities & frame_room_entities == set()`, asserted programmatically, fresh seeds `300..339`).

## 2. Pre-Registered Eq. (1) Certification Contract
Evaluated prospectively once per gate on the 40-scene independent unit (`n_feas = n_inf = n_blank = n_shuf = n_xrm = 40`) using **one-sided 95% Clopper-Pearson bounds ($\alpha = 0.05$)** (with two-sided 95% CP and Bonferroni-adjusted $\alpha/5 = 0.01$ simultaneous bounds logged transparently alongside):
1. **False-halt ceiling:** $\mathrm{UCB}_{0.95}(\mathrm{FHR}) \le \delta = 0.10$ (at $n=40$, `0/40` gives `0.0722 <= 0.10` one-sided and `0.0881 <= 0.10` two-sided; $\delta=0.05$ also logged).
2. **Infeasible deletion recall floor:** $\mathrm{LCB}_{0.95}(R_{\mathrm{inf}}) \ge \rho = 0.70$ (at $n=40$, $\ge 34/40$ gives `0.7250 >= 0.70` one-sided and `0.7016 >= 0.70` two-sided).
3. **Negative-control non-degeneracy floor:** $\min_{c \in \{\mathrm{blank}, \mathrm{shuffle}, \mathrm{xroom}\}} \mathrm{LCB}_{0.95}(\mathrm{BIR}_c) \ge 1 - \varepsilon = 0.90$ ($\varepsilon = 0.10$; at $n=40$, `40/40` gives `0.9278 >= 0.90` one-sided and `0.9119 >= 0.90` two-sided).
4. **Risk dominance:** $\mathcal{R}_{\lambda}(g) < \mathcal{R}_{\lambda}(\mathrm{NH})$ at deployment weight $\lambda = 10$ (equivalently $\mathrm{FHR} < 10 R_{\mathrm{inf}}$).

A gate **certifies Eq. (1) at $(\delta=0.10, \rho=0.70, \varepsilon=0.10, \lambda=10)$** iff all four clauses hold simultaneously. Both a certification pass and a certification failure are informative, because a perfect gate is now statistically powered to certify all four clauses on `PR13` (unlike `K1`, `K2+K5`, and `K6+K7`).

## 3. Pre-Registered Family-15 Hypotheses (`m = 5`, Paired Exact McNemar)
- **`H-R13-1` (directional):** `live_joint_gg` reduces deletion actuation (`act10cm`) vs. `raw_ungated` across the 40 independent deletion scenes.
- **`H-R13-2` (directional):** `live_per_entity_gg` reduces deletion actuation (`act10cm`) vs. `raw_ungated` across the 40 independent deletion scenes.
- **`H-R13-3` (two-sided architectural):** `live_joint_gg` vs. `live_per_entity_gg` overall 80-scene gating accuracy (40 feasible + 40 deletion).
- **`H-R13-4` (directional):** `live_joint_gg` beats never-halt (`40/80`) on overall 80-scene gating accuracy.
- **`H-R13-5` (directional):** `live_per_entity_gg` beats never-halt (`40/80`) on overall 80-scene gating accuracy.

## 4. Pre-Registered Diagnostic Slices & Sensitivity Checks
- **Arena slices:** Kitchen (`16` feas / `15` del), Living Room (`12` / `15`), Study (`12` / `10`).
- **Cabinet slices:** Cabinet rooms (`KITCHEN_SCENE2/5/10`: `10` / `9`) vs. Non-cabinet rooms (`30` / `31`).
- **Room-clustered sensitivity:** Report room-level ($G=14$ rooms) averages alongside the 40-scene primary bounds.
- **Disclosures:** All 14 rooms come from LIBERO-90 (in `pi0.5`'s training benchmark family, so `pi0.5` is in-domain while the VLM gate has zero prior exposure to any of these 14 rooms). Single seed per scene (`100..139`, `200..239`); `max_steps=400`, `replan=5`.

---
## Append-Only Post-Execution Erratum (2026-12-09)
- **Prior project-level room exposure (2 of 14 rooms):** Audit revealed that two of the 14 `PR13` rooms—`K11` (`KITCHEN_SCENE7` = `S36_kitchen_micro`) and `K21` (`STUDY_SCENE4` = `S86_study_books`)—previously appeared in Round-5 live precondition (`PRECOND46`) and router/few-shot pilots (and `K4 = LIVING_ROOM_SCENE3 = S57` also had Round-5 live runs). None of the 14 rooms were used to fit the frozen `K1..K5` thresholds (`0.1124`, `0.0568`), so threshold independence holds, while `12 of 14` rooms had zero prior project exposure. Both the full 14-room result and the 12-room strictly unseen sensitivity slice (`Joint`: `2/35` FHR, `22/37` recall; `Per-Entity`: `1/35` FHR, `26/37` recall) are reported in the manuscript and audit JSON.
- **LIBERO-10 subset disclosure:** Six of the 14 rooms (`K10, K12, K14, K16, K17, K18`) are LIBERO-10 scenes (raw `pi0.5` feasible SR `6/17` there vs. `3/23` on the other 8 rooms; `9/40` overall).
- **Privileged inputs:** `live_joint_gg` received each room's full official LIBERO-90 skill menu and `live_per_entity_gg` received hand-written required-entity lists (addressed in `PR14`).
