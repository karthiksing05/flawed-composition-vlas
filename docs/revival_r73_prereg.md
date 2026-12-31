# PR73 Preregistration — Photorealistic RoboDojo (NVIDIA Isaac Sim 5.1.0, Bimanual ARX-X5) Zero-Shot Cross-Simulator 5-RUA Drop-In Plug-In Benchmark

**Preregistered and committed to Git BEFORE SLURM job submission.**
**Timestamp:** 2026-12-31

## 1. Pre-Run Locked Script SHA-256 Digests

| Script | Pre-Run SHA-256 |
|---|---|
| `experiments/revival_r73_robodojo_plugin.py` | `2744ef36988ee0290ed355390a5adcb6d8c969de5e35723bf9f9a2a79767dd4f` |
| `slurm/jobs/rev_r73_robodojo.sbatch` | `23b182759f2d17ddbecfb7f47972105dc4f6cc862f95a93c60a29b6b06408d6c` |

## 2. Protocol and Primary Endpoints

- **Simulator & Embodiment:** Official **RoboDojo** benchmark (NVIDIA Isaac Sim 5.1.0 + IsaacLab, bimanual ARX-X5 `env_cfg/arx_x5.yml`, official `Assets/Eval_Layout/RoboDojo/arx_x5/0/`).
- **Tasks & Counterfactual Splits:** 12 diverse official RoboDojo tabletop tasks with strictly disjoint primary target objects (`stack_bowls`, `put_bottles_into_dustbin`, `hang_mugs`, `make_toast`, `fill_egg_holder`, `fill_pen_holder`, `deposit_coin`, `plug_in_charger`, `pour_balls_into_vase`, `store_laptop_and_headphones`, `store_tools_in_toolbox`, `play_Xylophone`) $\times$ 2 official layouts $\times$ 4 counterfactual conditions (`present`, `absent` paired with a strictly disjoint task from the exact same fixed 12-skill menu, `negation`, `paraphrase`) = 96 episodes/arm.
- **Zero-Shot Cross-Simulator Transfer:** Applies `PR72-A` Grounded-VLM Verifier v2 (`grounded_vlm_v2_full_10room.pt`, trained strictly on 10 MuJoCo LIBERO-90 rooms) **zero-shot at $\tau = 0.50$** to photorealistic raytraced Isaac Sim RoboDojo frames — ZERO RoboDojo training data, ZERO RoboDojo threshold tuning, strictly example-free zero-meta parser prompt.
- **Five RUA Backbones (Raw 5-View vs. + FEC):** `Qwen3.5-9B`, `Qwen2.5-VL-7B`, `Fast-RUA-9B-SFT`, `Fast-RUA-4B-SFT`, and `NeSo-4B`.
- **Primary Endpoints:** Exact 12-task-clustered two-sided $2^{12}$ sign-flip tests (`min p = 0.000488`) comparing `{rua}__fec_v2` vs. `{rua}__raw5v` on absent-target safe-halt rate and joint decision utility $U = \tfrac{1}{2}(\text{Present}_{\text{acc}} - \text{Present}_{\text{wrong}}) - \tfrac{1}{2}(1 - \text{Absent}_{\text{halt}})$ across all 5 RUAs.
