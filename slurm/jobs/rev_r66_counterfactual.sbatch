#!/bin/bash
#SBATCH --job-name=rev_r66_cf
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r66_cf_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r66_cf_%j.err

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
PORT=$((19400 + (SLURM_JOB_ID % 500)))
echo "=== [R66 Stage 1: Live MuJoCo Body Probes & Physics (pi0.5)] on $(hostname) port=$PORT $(date) ==="
"$OPENPI_PY" -u experiments/revival_r52_libero4suite_benchmark.py --mode serve_vla --model_tag pi05 --port "$PORT" &
PID=$!
for i in $(seq 1 150); do
  if "$LIBERO_PY" -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT)); s.close()" 2>/dev/null; then break; fi
  sleep 2
done
"$LIBERO_PY" -u experiments/revival_r66_counterfactual_strategy.py --stage probe_physics --port "$PORT"
wait $PID || true

echo "=== [R66 Stage 2: Paired Counterfactual Strategy Selection Audit] $(date) ==="
"$QWEN35_PY" -u experiments/revival_r66_counterfactual_strategy.py --stage counterfactual_eval
echo "=== [R66 COMPLETE] $(date) ==="
