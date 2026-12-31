#!/bin/bash
#SBATCH --job-name=rev_r73_rdojo
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r73_rdojo_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r73_rdojo_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
export OMNI_KIT_ACCEPT_EULA=YES
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME=/coc/flash10/ksingara3/robot/.cache
export XDG_DATA_HOME=/coc/flash10/ksingara3/robot/.local/share
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO=/nethome/ksingara3/flash/flawed-composition-vlas
RDOJO_PY=/coc/flash10/ksingara3/robot/venvs/robodojo/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python

cd "$REPO"
echo "=== [PR73 Stage 1: Capture 12 Official RoboDojo IsaacSim 5.1.0 Tasks (2 layouts each)] on $(hostname) $(date) ==="
TASKS=(stack_bowls put_bottles_into_dustbin hang_mugs make_toast fill_egg_holder fill_pen_holder deposit_coin plug_in_charger pour_balls_into_vase store_laptop_and_headphones store_tools_in_toolbox play_Xylophone)
for t in "${TASKS[@]}"; do
    if [ ! -f "results/revival/r73_robodojo/cap__${t}.json" ]; then
        timeout 240 "$RDOJO_PY" -u experiments/revival_r73_robodojo_plugin.py --stage capture_task --task "$t" --layouts 0,1 || echo "[WARN] $t capture exited non-zero"
    fi
done

"$QWEN35_PY" -u experiments/revival_r73_robodojo_plugin.py --stage build_manifest

echo "=== [PR73 Stage 2: 5-RUA Parse & Raw-5v on Photorealistic RoboDojo] $(date) ==="
"$QWEN35_PY" -u experiments/revival_r73_robodojo_plugin.py --stage parse_and_raw --models qwen35_9b,fastrua_9b,fastrua_4b,neso_4b
"$SMOL_PY" -u experiments/revival_r73_robodojo_plugin.py --stage parse_and_raw --models qwen25_7b

echo "=== [PR73 Stage 3: Zero-Shot LIBERO-Trained Verifier v2 Scoring on RoboDojo] $(date) ==="
"$QWEN35_PY" -u experiments/revival_r73_robodojo_plugin.py --stage score_v2

echo "=== [PR73 Stage 4: 5-RUA + FEC Text-Only Gates (Zero-Shot tau=0.50)] $(date) ==="
"$QWEN35_PY" -u experiments/revival_r73_robodojo_plugin.py --stage fec_gates --models qwen35_9b,fastrua_9b,fastrua_4b,neso_4b
"$SMOL_PY" -u experiments/revival_r73_robodojo_plugin.py --stage fec_gates --models qwen25_7b

"$QWEN35_PY" -u experiments/revival_r73_robodojo_plugin.py --stage summarize
echo "=== [PR73 ROBODOJO COMPLETE] $(date) ==="
