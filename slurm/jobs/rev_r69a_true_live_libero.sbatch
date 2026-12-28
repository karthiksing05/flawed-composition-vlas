#!/bin/bash
#SBATCH --job-name=rev_r69a_lib
#SBATCH --partition=tail-lab,overcap
#SBATCH --gres=gpu:1
#SBATCH --exclude=hal,jill,walle,asimo,c3po,johnny5,t1000,tars,vicki,neo,smith,ripl-s1,eva,kipp,gideon,chomps,friday,vincent,clank,bmo,flexo,bishop,olivaw,oppy,sky1,sky2,spd-13,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r69a_lib_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r69a_lib_%j.err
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

PI_PORT=$((18900 + SLURM_JOB_ID % 900))
QW_PORT=$((19900 + SLURM_JOB_ID % 900))
PID_QW=""
PID_PI=""
cleanup() {
    [ -n "$PID_QW" ] && kill $PID_QW 2>/dev/null || true
    [ -n "$PID_PI" ] && kill $PID_PI 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

# Phase 1: Live online Qwen3.5-9B verifier + System 2 gates (skip if all 1,200 live gates already completed)
if [ ! -f results/revival/r69_audit/libero/live_online_gates.json ] || [ "$(grep -c '"halted"' results/revival/r69_audit/libero/live_online_gates.json)" -lt 1200 ]; then
$QWEN35_PY experiments/revival_r69_qwen_live_server.py --port $QW_PORT &
PID_QW=$!
for i in $(seq 1 180); do
    if $LIBERO_PY -c "import socket; s=socket.create_connection(('127.0.0.1',$QW_PORT),1); s.close()" 2>/dev/null; then
        echo "[PR69-A] Live Qwen server ready after ${i}s"
        break
    fi
    sleep 1
done
$LIBERO_PY experiments/revival_r69_true_live_libero.py --stage gates --qwen-port $QW_PORT
kill $PID_QW 2>/dev/null || true
wait $PID_QW 2>/dev/null || true
PID_QW=""
sleep 3
fi

# Phase 2: Live per-episode-seeded pi0.5 rollouts on the exact same node (14 GB VRAM)
$OPENPI_PY experiments/revival_r68_live_libero.py --mode serve_vla --port $PI_PORT &
PID_PI=$!
for i in $(seq 1 180); do
    if $LIBERO_PY -c "import socket; s=socket.create_connection(('127.0.0.1',$PI_PORT),1); s.close()" 2>/dev/null; then
        echo "[PR69-A] Live pi0.5 server ready after ${i}s"
        break
    fi
    sleep 1
done
$LIBERO_PY experiments/revival_r69_true_live_libero.py --stage rollouts --pi05-port $PI_PORT
