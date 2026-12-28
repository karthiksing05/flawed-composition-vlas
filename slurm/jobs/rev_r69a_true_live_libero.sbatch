#!/bin/bash
#SBATCH --job-name=rev_r69a_lib
#SBATCH --partition=overcap
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r69a_lib_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r69a_lib_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
cd /nethome/ksingara3/flash/flawed-composition-vlas

LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
OPENPI_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

PI_PORT=$((18900 + SLURM_JOB_ID % 900))
QW_PORT=$((19900 + SLURM_JOB_ID % 900))

$OPENPI_PY experiments/revival_r68_live_libero.py --mode serve_pi05 --port $PI_PORT &
PID_PI=$!
$QWEN35_PY experiments/revival_r69_qwen_live_server.py --port $QW_PORT &
PID_QW=$!

cleanup() {
    kill $PID_PI $PID_QW 2>/dev/null || true
    wait $PID_PI $PID_QW 2>/dev/null || true
}
trap cleanup EXIT

# Wait for both live servers to bind
for i in $(seq 1 180); do
    if $LIBERO_PY -c "import socket; s1=socket.create_connection(('127.0.0.1',$PI_PORT),1); s1.close(); s2=socket.create_connection(('127.0.0.1',$QW_PORT),1); s2.close()" 2>/dev/null; then
        echo "[PR69-A] Both live servers ready after ${i}s"
        break
    fi
    sleep 1
done

$LIBERO_PY experiments/revival_r69_true_live_libero.py --pi05-port $PI_PORT --qwen-port $QW_PORT
