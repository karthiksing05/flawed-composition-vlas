#!/bin/bash
#SBATCH --job-name=rev_r65b_midep
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=56G
#SBATCH --time=02:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r65b_midep_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r65b_midep_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
OPENPI_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"
VLA_PORT=$((19600 + (SLURM_JOB_ID % 500)))
PERC_PORT=$((VLA_PORT + 1))
echo "=== [R65B Closed-Loop Mid-Episode Disagreement] on $(hostname) ports=$VLA_PORT,$PERC_PORT $(date) ==="

"$OPENPI_PY" -u experiments/revival_r52_libero4suite_benchmark.py --mode serve_vla --model_tag pi05 --port "$VLA_PORT" &
PID_VLA=$!
"$QWEN35_PY" -u experiments/revival_r65_mid_episode_and_wrist.py --stage serve_perceiver --perc_port "$PERC_PORT" &
PID_PERC=$!

for p in "$VLA_PORT" "$PERC_PORT"; do
  for i in $(seq 1 180); do
    if "$LIBERO_PY" -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$p)); s.close()" 2>/dev/null; then break; fi
    sleep 2
  done
done

"$LIBERO_PY" -u experiments/revival_r65_mid_episode_and_wrist.py --stage eval_mid_episode --vla_port "$VLA_PORT" --perc_port "$PERC_PORT"
wait $PID_VLA || true
wait $PID_PERC || true
echo "=== [R65B COMPLETE] $(date) ==="
