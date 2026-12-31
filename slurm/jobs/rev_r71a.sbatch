#!/bin/bash
#SBATCH --job-name=rev_r71a_lib17
#SBATCH --partition=overcap
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r71a_lib17_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r71a_lib17_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export PYTHONPATH=/coc/flash10/ksingara3/robot/openpi/third_party/libero:${PYTHONPATH:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /nethome/ksingara3/flash/flawed-composition-vlas

LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
OPENPI_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

PI_PORT=$((19200 + SLURM_JOB_ID % 700))
PID_PI=""
cleanup() {
    [ -n "$PID_PI" ] && kill $PID_PI 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

echo "=== [PR71-A Stage 0: Dump Menus] on $(hostname) $(date) ==="
$LIBERO_PY -u experiments/revival_r71a_libero17_fixes.py --stage dump_menus

echo "=== [PR71-A Stage 1: Example-Free Zero-Meta Parse Audit] $(date) ==="
$QWEN35_PY -u experiments/revival_r71a_libero17_fixes.py --stage parse_audit

echo "=== [PR71-A Stage 2: Live pi0.5 Rollouts (3 Fix Arms)] $(date) ==="
$OPENPI_PY -u experiments/revival_r68_live_libero.py --mode serve_vla --port $PI_PORT &
PID_PI=$!
for i in $(seq 1 180); do
    if $LIBERO_PY -c "import socket; s=socket.create_connection(('127.0.0.1',$PI_PORT),1); s.close()" 2>/dev/null; then
        echo "[PR71-A] Live pi0.5 server ready after ${i}s"
        break
    fi
    sleep 1
done
$LIBERO_PY -u experiments/revival_r71a_libero17_fixes.py --stage rollouts --pi05-port $PI_PORT
echo "=== [PR71-A COMPLETE] $(date) ==="
