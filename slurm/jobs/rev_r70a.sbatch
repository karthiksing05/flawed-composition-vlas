#!/bin/bash
#SBATCH --job-name=rev_r70a_lib17
#SBATCH --partition=overcap
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r70a_lib17_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r70a_lib17_%j.err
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

PI_PORT=$((19000 + SLURM_JOB_ID % 900))
QW_PORT=$((20000 + SLURM_JOB_ID % 900))
PID_QW=""
PID_PI=""
cleanup() {
    [ -n "$PID_QW" ] && kill $PID_QW 2>/dev/null || true
    [ -n "$PID_PI" ] && kill $PID_PI 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

# Phase 1: Live online Qwen3.5-9B zero-meta verifier + System 2 gates (skip if all 1,020 gates done)
if [ ! -f results/revival/r70_audit/libero_17obj/live_online_gates_17obj.json ] || [ "$(grep -c '"halted"' results/revival/r70_audit/libero_17obj/live_online_gates_17obj.json)" -lt 1020 ]; then
$QWEN35_PY -u experiments/revival_r70_qwen_live_server.py --port $QW_PORT &
PID_QW=$!
for i in $(seq 1 180); do
    if $LIBERO_PY -c "import socket; s=socket.create_connection(('127.0.0.1',$QW_PORT),1); s.close()" 2>/dev/null; then
        echo "[PR70-A] Live Qwen server ready after ${i}s"
        break
    fi
    sleep 1
done
$LIBERO_PY -u experiments/revival_r70a_libero_17obj_online.py --stage gates --qwen-port $QW_PORT
kill $PID_QW 2>/dev/null || true
wait $PID_QW 2>/dev/null || true
PID_QW=""
sleep 3
fi

# Phase 2: Live per-episode-seeded pi0.5 rollouts on the EXACT same GPU node
$OPENPI_PY -u experiments/revival_r68_live_libero.py --mode serve_vla --port $PI_PORT &
PID_PI=$!
for i in $(seq 1 180); do
    if $LIBERO_PY -c "import socket; s=socket.create_connection(('127.0.0.1',$PI_PORT),1); s.close()" 2>/dev/null; then
        echo "[PR70-A] Live pi0.5 server ready after ${i}s"
        break
    fi
    sleep 1
done
$LIBERO_PY -u experiments/revival_r70a_libero_17obj_online.py --stage rollouts --pi05-port $PI_PORT
echo "=== [PR70-A COMPLETE] $(date) ==="
