# PR51 Preregistration: Pretrained Multi-Depth VF-Perceiver (Family 68)

- **Script**: `experiments/revival_r51_vf_perceiver_pretrain.py`
- **SHA-256**: `9821b37179b5e57a6f6a10908d20030d666e0bc1c30f184b61a5f1601ff57eea`
- **Family**: Family 68 (`m = 6`, two-sided Holm–Bonferroni corrected within family and globally)
- **Zero VLM Weight Updates**: Qwen3.5-4B and DINOv2-Large remain strictly frozen (`0.00%` weight drift on `REL-680`).

## Research Question & Method
`PR50-A` showed that early-layer VLM+DINO features (`L8+DINO`) dominate cluttered tabletop manipulation geometry while deep-layer features (`L32`) excel on open-vocabulary novel categories. `PR51` pretrains a lightweight (~2.6M parameter) **Context-Conditioned Gated Multi-Depth Fusion** head (`VF-Perceiver`: gated fusion over frozen `Qwen3.5-4B L8`, `Qwen3.5-4B L32`, `DINOv2-Large@448`, and zero-shot logit $z_{\text{zs}}$; 5-fold room-grouped CV ensemble + Platt calibration) strictly on **10 disjoint `LIBERO-90` rooms** (50 tasks across Kitchen, Living Room, Study; 100 intact/deleted minimal pairs), hard-asserted **zero overlap** with `LIBERO-Spatial`, `LIBERO-Object`, `LIBERO-Goal`, `LIBERO-10`, CRN test rooms (`KITCHEN_SCENE4`, `LIVING_ROOM_SCENE3`), and `FRESH_85`.

## Zero-Shot Unseen Evaluation Benchmarks
1. **`FRESH_85`**: 85 unseen book-free procedural rooms (170 frames across 5 arenas).
2. **`LIBERO-4Suite`**: All 40 unseen standard LIBERO tasks (`Spatial`, `Object`, `Goal`, `10`; 80 intact/deleted minimal pairs).
3. **`CRN_TEST`**: Unseen live manipulation test rooms (`KITCHEN_SCENE4`, `LIVING_ROOM_SCENE3`; 36 test frames).

## Preregistered Hypotheses (Family 68, m = 6, 2-sided)
- **H-R51-1**: `FRESH_85` AUROC (G=85 room-clustered bootstrap): `vf_perceiver_gated` vs `vf_l8_dino`
- **H-R51-2**: `FRESH_85` AUROC (G=85 room-clustered bootstrap): `vf_perceiver_gated` vs `zs_qwen35_4b`
- **H-R51-3**: `LIBERO-4Suite` AUROC (40 task clusters bootstrap): `vf_perceiver_gated` vs `zs_qwen35_4b`
- **H-R51-4**: `LIBERO-4Suite` AUROC (40 task clusters bootstrap): `vf_perceiver_gated` vs `vf_l32_only`
- **H-R51-5**: `CRN_TEST` AUROC (36 frames bootstrap): `vf_perceiver_gated` vs `vf_l32_only`
- **H-R51-6**: `CRN_TEST` AUROC (36 frames bootstrap): `vf_perceiver_gated` vs `zs_qwen35_4b`
