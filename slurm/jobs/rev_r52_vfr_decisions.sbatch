#!/bin/bash
#SBATCH --job-name=rev_r52_vfr_s2
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r52_vfr_s2_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r52_vfr_s2_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"
echo "=== [PR52 VF-RUA S2] Step 1: Render 80 4-suite frames on $(hostname) $(date) ==="
$LIBERO_PY -u experiments/revival_r52_libero4suite_benchmark.py --mode render_frames
echo "=== [PR52 VF-RUA S2] Step 2: Extract DINOv2-Large@448 $(date) ==="
$SMOL_PY -u experiments/revival_r52_libero4suite_benchmark.py --mode extract_dino
echo "=== [PR52 VF-RUA S2] Step 3: Zero-shot VF-Perceiver (PR51) + Frozen Qwen3.5-9B S2 $(date) ==="
$QWEN35_PY -u experiments/revival_r52_libero4suite_benchmark.py --mode run_vf_rua_decisions
echo "=== [PR52 VF-RUA S2] COMPLETE $(date) ==="
