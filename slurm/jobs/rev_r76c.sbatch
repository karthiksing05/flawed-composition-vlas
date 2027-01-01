#!/bin/bash
#SBATCH --job-name=rev_r76c_simp
#SBATCH --partition=overcap,tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r76c_simp_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r76c_simp_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
cd /nethome/ksingara3/flash/flawed-composition-vlas

SIMP_PY=/coc/flash10/ksingara3/robot/simpler/.venv_pi0/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

MODE=${1:-all}
if [ "$MODE" = "prep" ] || [ "$MODE" = "all" ]; then
    echo "=== [PR76-C Stage 1: Dump Fresh SimplerEnv [30..39] Frames] on $(hostname) $(date) ==="
    $SIMP_PY -u experiments/revival_r76c_simpler_unmemoized_3039.py --stage dump_frames
    echo "=== [PR76-C Stage 2-4: Parse, Raw5v, Training-Free ZS5 Score, VF-RUA Gates] $(date) ==="
    $QWEN35_PY -u experiments/revival_r76c_simpler_unmemoized_3039.py --stage all_prep --models qwen35_9b,fastrua_9b
fi
if [ "$MODE" = "roll_p1" ] || [ "$MODE" = "all" ]; then
    echo "=== [PR76-C Stage 5a: Unmemoized Live Rollouts Part 1 (4 arms)] $(date) ==="
    $SIMP_PY -u experiments/revival_r76c_simpler_unmemoized_3039.py --stage rollouts --arms raw_pi0_bridge,strong_no_llm__alg1,qwen35_9b__raw_5view,qwen35_9b__raw_5view_sweep
fi
if [ "$MODE" = "roll_p2" ] || [ "$MODE" = "all" ]; then
    echo "=== [PR76-C Stage 5b: Unmemoized Live Rollouts Part 2 (4 arms)] $(date) ==="
    $SIMP_PY -u experiments/revival_r76c_simpler_unmemoized_3039.py --stage rollouts --arms qwen35_9b__vf_rua_alg1,fastrua_9b__raw_5view,fastrua_9b__raw_5view_sweep,fastrua_9b__vf_rua_alg1
fi
echo "=== [PR76-C ($MODE) COMPLETE] $(date) ==="
