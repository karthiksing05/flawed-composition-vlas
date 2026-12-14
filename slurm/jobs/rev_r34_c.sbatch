#!/bin/bash
#SBATCH --job-name=rev_pr34_c
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr34_c_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr34_c_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
OVLA_PY=/coc/flash10/ksingara3/robot/openvla/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
LIBERO_PY=$ROBOT/examples/libero/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$REPO/experiments:$ROBOT/src:$ROBOT/third_party/libero

cd "$REPO"
echo "=== PR34-C 4-Axis Embodied Cognition Suite (680 queries x 8 models) start $(date) on $(hostname) ==="

# Step 1: Build deterministic 680-query dataset on 85 FRESH_85 MuJoCo rooms
$LIBERO_PY -u experiments/revival_r34_c_embodied_cognition_suite.py --stage build_dataset

# Step 2: 4 VLA Ladder Stages (7.5B)
for MK in stage0_prismatic stage1_openvla_oxe stage2_openvla_libero stage2_openvla_oft; do
  $OVLA_PY -u experiments/revival_r34_c_embodied_cognition_suite.py --stage eval_vla --model-key "$MK"
done

# Step 3: 4 Matched/Sub-7B RUAs (4B-9B; Qwen2.5-VL-7B uses smolvla venv without liger-kernels)
for MK in fast_rua_4b fast_rua_9b neso_4b; do
  $QWEN35_PY -u experiments/revival_r34_c_embodied_cognition_suite.py --stage eval_rua --model-key "$MK"
done
$SMOL_PY -u experiments/revival_r34_c_embodied_cognition_suite.py --stage eval_rua --model-key qwen25_7b

# Step 4: Summarize
$OVLA_PY -u experiments/revival_r34_c_embodied_cognition_suite.py --stage summarize
echo "=== PR34-C COMPLETE $(date) ==="
