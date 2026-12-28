#!/bin/bash
#SBATCH --job-name=rev_r68a_lib
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu,olivaw,oppy,chomps,clank,gideon
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r68a_lib_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r68a_lib_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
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
PORT=$((19800 + (SLURM_JOB_ID % 500)))
echo "=== [PR68-A Live LIBERO Main Arms] on $(hostname) port=$PORT $(date) ==="
"$OPENPI_PY" -u experiments/revival_r68_live_libero.py --mode serve_vla --port "$PORT" &
PID=$!
for i in $(seq 1 150); do
  if "$LIBERO_PY" -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT)); s.close()" 2>/dev/null; then break; fi
  sleep 2
done
"$LIBERO_PY" -u experiments/revival_r68_live_libero.py --mode run_main --port "$PORT"
wait $PID || true
echo "=== [PR68-A MAIN COMPLETE] $(date) ==="
