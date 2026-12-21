#!/bin/bash
#SBATCH --job-name=rev_r53_mw
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r53_mw_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r53_mw_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python
MW_PY=/coc/flash10/ksingara3/robot/metaworld/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"
echo "=== PR53-MW Stage 1: Frozen Qwen3.5-9B S2 Decisions on $(hostname) $(date) ==="
$QWEN35_PY -u experiments/revival_r53_metaworld_vf_rua.py --stage s2_decisions

echo "=== PR53-MW Stage 2: Raw pi0-MetaWorld under B3 0.35x Dynamics Shift $(date) ==="
$MW_PY -u experiments/revival_r53_metaworld_vf_rua.py --stage eval_mw --mode b3_slow

echo "=== PR53-MW Stage 3: VF-RUA(pi0-MetaWorld) across all 6 conditions $(date) ==="
for MODE in intact lang_drop lang_noop lang_oos lang_paraphrase b3_slow; do
  echo "--- VF-RUA(pi0-MW) mode=$MODE $(date) ---"
  $MW_PY -u experiments/revival_r53_metaworld_vf_rua.py --stage eval_mw --mode "$MODE" --use_vf_rua
done
echo "=== PR53-MW COMPLETE $(date) ==="
