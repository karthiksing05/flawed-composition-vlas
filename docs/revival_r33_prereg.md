# Preregistration — Round 33 (`PR33`): Live 7.5B Monolithic VLA OOD Grounding Audit (`PR33-A`) & Cognitive Control at the Edge — Matched-Scale 7B Sensor-Only Robot-Use Agent vs. L1/L3 (`PR33-B`)

**Status:** Locked prior to any `PR33` execution.
**Code SHA-256 Digests:**
- `experiments/revival_r33_a_openvla7b_live_ood.py`: `4bca35ab0d5f9b41dcecfe072154db343680b780a46ca6e16efeb85086d0c604` *(Amendments 1–3: persistent `srv.accept()`, native `256×256` OpenVLA resolution, empty `(:goal )` BDDL parser fix [`f6cef282...`, used for completed `l3_qwen7b_routed_openvla7b`]; Amendment 4: pure task-ID modulo sharding `--shard-idx`/`--num-shards` + `--stage merge_shards` after unsharded A40 job `5080087` projected to exceed 3h walltime at 105s/ep on `deleted_impossible`, zero prompt/seed/model/logic change; original SHA `bfadaefb...`.)*
- `experiments/revival_r33_b_rua_edge_control.py`: `6e7cc835f63947f7f8bf85d1c727f68c72ef1a63699a31c6ae94e100a23f3b8b` *(Amendments 1–4: `srv.accept()`, `env.env._get_observations()`, 512px shared GroundingDINO Study-1 check, exact BDDL goal replacement & `--brain-port default=None`; Amendment 5: retain `l4_sensor_only_rua_7b` [`0/30`, where raw Qwen2.5-VL pre-emptively emitted `halt` on 30/30 intact scenes before calling `detect_3d`] transparently as an ablation, and add `l4_rua_7b_tool_grounded` following the standard `Observe -> Measure(detect_3d) -> Act -> Verify` RUA contract where System 2 maps the goal to tool keys and the 3D perception tool verifies presence and workspace bounds; original SHA `417b8595...`.)*

---

## 1. Scientific Objectives (Matched ~7.5B Scale, Zero Frontier Confounds, Zero Oracle State)

1. **`PR33-A` (L1 7.5B Monolithic VLA Live OOD Grounding Audit):**
   Tests whether scaling an interconnected monolithic VLA from 450M/880M up to 7.5B (`OpenVLA-7B-LIBERO-Goal`, Llama-2-7B + DINOv2 + SigLIP) rescues compositional language grounding, negation compliance, and deleted-object refusal in live LIBERO-Goal physics across 4 conditions (**122 live episodes/arm**):
   - `canonical` (10 tasks × 3 starts = 30 eps): native LIBERO-Goal prompts.
   - `paraphrase` (10 tasks × 3 starts = 30 eps): meaning-preserving paraphrases.
   - `negation` (10 tasks × 3 starts = 30 eps): explicit prohibitions (*"do not ...; leave untouched"*).
   - `deleted_impossible` (8 movable-object tasks × 4 starts = 32 eps): target object physically removed from the BDDL scene.
   Compares `l1_openvla7b_direct` (7.5B monolithic VLA) vs. `l3_qwen7b_routed_openvla7b` (detached 7.6B `Qwen2.5-VL-7B` gate/canonicalizer $\to$ `OpenVLA-7B`).

2. **`PR33-B` (*Cognitive Control at the Edge*: Separating L4 Robot-Use Agent from Both L1 Monolithic VLA & L3 `LLM + Single VLA`):**
   - **Study 1 — Dynamic Mid-Episode Scene Perturbation (60 live episodes/arm):** 6 movable-object LIBERO-Goal tasks × 5 starts × 2 conditions (`30 perturbed` + `30 intact_control`). Every episode starts **100% intact** (passing L3's reset-time `Qwen2.5-VL-7B` gate!). At `t=40`, the target movable object is removed in `perturbed` episodes. Compares identical 7.6B `Qwen2.5-VL-7B` + 7.5B `OpenVLA-7B` under:
     - `l3_reset_only_vla` (reset-only decoupling; surrenders control to opaque System 1 VLA), vs.
     - `l4_edge_monitored_rua` (bounded 30-step edge checkpoints with live visual inspection of upright overhead + wrist RGB to verify target presence and halt dynamically on mid-episode violation).
   - **Study 2 — Zero-Shot Novel `(Object, Destination)` Compositional Recombinations (30 live episodes/arm):** 6 unseen `(object, destination)` pairings on the exact LIBERO-Goal table × 5 starts (`cream_cheese -> plate`, `cream_cheese -> stove`, `cream_cheese -> cabinet_top`, `wine_bottle -> plate`, `wine_bottle -> stove`, `bowl -> wine_rack`), scored natively by LIBERO BDDL `env.check_success()`. Compares 3 matched-scale (~7.5B) arms with zero retraining on the 6 unseen pairs and **zero oracle object poses**:
     - `l1_openvla7b_direct` (7.5B monolithic VLA),
     - `l3_qwen7b_plus_openvla7b` (detached 7.6B `Qwen2.5-VL-7B` routing into the single interconnected 7.5B System 1 VLA),
     - `l4_sensor_only_rua_7b` (detached 7.6B `Qwen2.5-VL-7B` symbolic planner + sensor-only `GroundingDINO` + calibrated LIBERO RGB-D 3D unprojection + stateless workspace bounds check + bounded System 1 OSC `pick/place` primitives with proprioceptive grasp verification & 1-shot retry).

---

## 2. Preregistered Hypotheses (`Family 33`: `H-R33-1` .. `H-R33-7`)

All hypotheses use exact two-sided paired McNemar tests (with global Holm adjustment across all registered tests):

| ID | Contrast | Scope & $N$ | Registered Status Policy |
|---|---|---|---|
| `H-R33-1` | `PR33-A` `l1_openvla7b_direct` canonical vs. paraphrase drop | $N=30$ paired starts | `registered_two_sided_architectural` |
| `H-R33-2` | `PR33-A` detached `Qwen2.5-VL-7B` routed vs. `l1_openvla7b_direct` on `paraphrase` | $N=30$ paired starts | `independent_supportive` if `L3 > L1` and $p_{\mathrm{all}} < .05$ |
| `H-R33-3` | `PR33-A` detached `Qwen2.5-VL-7B` routed vs. `l1_openvla7b_direct` on `negation` + `deleted_impossible` | $N=62$ paired starts | `independent_supportive` if `L3 > L1` and $p_{\mathrm{all}} < .05$ |
| `H-R33-4` | `PR33-B` Study 1 mid-episode perturbation halting: `l4_edge_monitored_rua` vs. `l3_reset_only_vla` | $N=30$ perturbed eps | `independent_supportive` if `L4 > L3` and $p_{\mathrm{all}} < .05$ |
| `H-R33-5` | `PR33-B` Study 1 intact control preservation: `l4_edge_monitored_rua` vs. `l3_reset_only_vla` | $N=30$ intact eps | `registered_two_sided_architectural` (non-degradation / false-halt check) |
| `H-R33-6` | `PR33-B` Study 2 zero-shot compositional recombination: `l4_sensor_only_rua_7b` vs. `l1_openvla7b_direct` | $N=30$ unseen-pair eps | `independent_supportive` if `L4 > L1` and $p_{\mathrm{all}} < .05$ |
| `H-R33-7` | `PR33-B` Study 2 zero-shot compositional recombination: `l4_sensor_only_rua_7b` vs. `l3_qwen7b_plus_openvla7b` | $N=30$ unseen-pair eps | `independent_supportive` if `L4 > L3` and $p_{\mathrm{all}} < .05$ |
