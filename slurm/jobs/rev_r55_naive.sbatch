#!/bin/bash
#SBATCH --job-name=rev_r55_naive
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=consu,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r55_naive_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r55_naive_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
QWEN_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
OPENPI_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python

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
echo "=== [R55] Stage 2: Closed-loop Naive Raw-Image RUA (pi0.5) + LIBERO case-study frames on $(hostname) $(date) ==="
PORT=$((19900 + (SLURM_JOB_ID % 500)))
$OPENPI_PY -u experiments/revival_r52_libero4suite_benchmark.py --mode serve_vla --model_tag pi05 --port "$PORT" &
PID=$!
for i in $(seq 1 180); do
  if $LIBERO_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT)); s.close()" 2>/dev/null; then break; fi
  sleep 2
done
$LIBERO_PY -u experiments/revival_r55_naive_rua_and_cases.py --stage eval_lib --port "$PORT"
wait $PID || true

echo "=== [R55] Stage 3: summarize $(date) ==="
$QWEN_PY -u experiments/revival_r55_naive_rua_and_cases.py --stage summarize
echo "=== R55 COMPLETE $(date) ==="
