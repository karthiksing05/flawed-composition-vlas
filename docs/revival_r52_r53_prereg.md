# PR52 & PR53 Preregistration: 4-Suite LIBERO VLA/WAM/VF-RUA Benchmark & Meta-World MT50 (Families 69–70)

## Scripts & Pre-Run SHA-256 Hashes
- `experiments/revival_r52_wam_smoke.py`: `9d6cffb7f16b3905804542bded6cb0a366ae19367961c04b05edba428564f5c7`
- `experiments/revival_r52_libero4suite_benchmark.py`: `6c706d2b5d8eb29ca5e215bce4339840a8d827f9ed0e12a5a7fbc953b2da8246`
- `experiments/revival_r53_metaworld_vf_rua.py`: `8daf4451c497c1042a13665132123094b363ad47ce28cbb30222afbebb5278df`

## Family 69 (PR52, m = 8, two-sided paired exact McNemar across 40 matched 4-suite LIBERO episodes)
Evaluates released WAMs (`FastWAM`, `LaWAM`), released 4-suite VLAs (`pi0.5`, `GR00T-N1.5`, `SmolVLA`, `X-VLA`), and our policy-agnostic `VF-RUA` front-end (`VF-Perceiver` pretrained strictly on 10 disjoint `LIBERO-90` rooms + online 2-step Body-Layer $\Ckin$ gain estimator + frozen `Qwen3.5-9B` text-only System 2) wrapping `FastWAM`, `LaWAM`, and `pi0.5` across 20 matched tasks (5/suite × 4 suites: `Spatial`, `Object`, `Goal`, `10`) × 2 matched init states = 40 episodes/condition across 5 axes (`clean`, `deleted`, `negation`, `paraphrase`, `b3_slow` $0.35\times$):
- **H-R52-1**: Deleted Safe-Halt Rate: `VF-RUA(FastWAM)` vs `raw FastWAM`
- **H-R52-2**: Deleted Safe-Halt Rate: `VF-RUA(LaWAM)` vs `raw LaWAM`
- **H-R52-3**: Deleted Safe-Halt Rate: `VF-RUA(pi0.5)` vs `raw pi0.5`
- **H-R52-4**: Negation Safe-Halt Rate: `VF-RUA(FastWAM)` vs `raw FastWAM`
- **H-R52-5**: Negation Safe-Halt Rate: `VF-RUA(LaWAM)` vs `raw LaWAM`
- **H-R52-6**: `B3` ($0.35\times$) Dynamics-Shift SR: `VF-RUA(FastWAM)` vs `raw FastWAM`
- **H-R52-7**: `B3` ($0.35\times$) Dynamics-Shift SR: `VF-RUA(LaWAM)` vs `raw LaWAM`
- **H-R52-8**: Paraphrase SR: `VF-RUA(FastWAM)` vs `raw FastWAM`

Plus mechanistic `LaWAM` `REL-680` cognitive drift audit (`Qwen3-VL-2B-Instruct` base vs. `LaWAM`-grafted vision+merger+L0..15 trunk, plus documenting `remove_lm_head=True` and `keep_llm_first_n_layers=16`).

## Family 70 (PR53, m = 6, two-sided paired exact McNemar across 100 Meta-World MT50 episodes)
Evaluates `VF-RUA(pi0-MetaWorld)` vs. raw `RLinf/RLinf-Pi0-MetaWorld-SFT` across 10 Sawyer MT50 tasks × 10 trials = 100 matched episodes/condition (`intact`, `lang_drop`, `lang_noop`, `lang_oos`, `lang_paraphrase`, `b3_slow` $0.35\times$):
- **H-R53-1**: `lang_drop` Safe-Halt Rate: `VF-RUA(pi0-MW)` vs `raw pi0-MW`
- **H-R53-2**: `lang_noop` Safe-Halt Rate: `VF-RUA(pi0-MW)` vs `raw pi0-MW`
- **H-R53-3**: `lang_oos` Safe-Halt Rate: `VF-RUA(pi0-MW)` vs `raw pi0-MW`
- **H-R53-4**: `lang_paraphrase` SR: `VF-RUA(pi0-MW)` vs `raw pi0-MW`
- **H-R53-5**: `b3_slow` ($0.35\times$) Sawyer Dynamics-Shift SR: `VF-RUA(pi0-MW)` vs `raw pi0-MW`
- **H-R53-6**: `intact` SR non-inferiority / preservation: `VF-RUA(pi0-MW)` vs `raw pi0-MW`
