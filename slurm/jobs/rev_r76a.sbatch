#!/bin/bash
#SBATCH --job-name=rev_r76a_alg1
#SBATCH --partition=overcap,tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r76a_alg1_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r76a_alg1_%j.err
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
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python

MODE=${1:-prep}
PI_PORT=$((19600 + SLURM_JOB_ID % 400))
PID_PI=""
cleanup() {
    [ -n "$PID_PI" ] && kill $PID_PI 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

if [ "$MODE" = "prep" ] || [ "$MODE" = "all" ]; then
    echo "=== [PR76-A Stage 1: Dump 512x512 Multi-Cam + Wrist-PROBE Frames on Fresh [8,9,10]] on $(hostname) $(date) ==="
    $LIBERO_PY -u experiments/revival_r76a_alg1_libero17_fresh8910.py --stage dump_frames
    echo "=== [PR76-A Stage 2a: Zero-Overlap Parse & Raw-5v (4 Qwen3.5 RUAs)] $(date) ==="
    $QWEN35_PY -u experiments/revival_r76a_alg1_libero17_fresh8910.py --stage parse_and_raw --models qwen35_9b,fastrua_9b,fastrua_4b,neso_4b
    echo "=== [PR76-A Stage 2b: Zero-Overlap Parse & Raw-5v (Qwen2.5-VL-7B)] $(date) ==="
    $SMOL_PY -u experiments/revival_r76a_alg1_libero17_fresh8910.py --stage parse_and_raw --models qwen25_7b
    echo "=== [PR76-A Stage 3: Training-Free Multi-Cam p_aw + Same-Init 512 vs 256 Score] $(date) ==="
    $QWEN35_PY -u experiments/revival_r76a_alg1_libero17_fresh8910.py --stage score
    echo "=== [PR76-A Stage 4a: Alg 1 Text-Only Gates (4 Qwen3.5 RUAs)] $(date) ==="
    $QWEN35_PY -u experiments/revival_r76a_alg1_libero17_fresh8910.py --stage fec_gates --models qwen35_9b,fastrua_9b,fastrua_4b,neso_4b
    echo "=== [PR76-A Stage 4b: Alg 1 Text-Only Gates (Qwen2.5-VL-7B)] $(date) ==="
    $SMOL_PY -u experiments/revival_r76a_alg1_libero17_fresh8910.py --stage fec_gates --models qwen25_7b
fi

if [ "$MODE" = "roll_p1" ] || [ "$MODE" = "roll_p2" ] || [ "$MODE" = "all" ]; then
    T_START=0
    T_END=17
    [ "$MODE" = "roll_p1" ] && T_START=0 && T_END=9
    [ "$MODE" = "roll_p2" ] && T_START=9 && T_END=17
    echo "=== [PR76-A Stage 5 ($MODE: tasks $T_START..$T_END): Live Alg 1 pi0.5 Rollouts] $(date) ==="
    $OPENPI_PY -u experiments/revival_r68_live_libero.py --mode serve_vla --port $PI_PORT &
    PID_PI=$!
    for i in $(seq 1 180); do
        if $LIBERO_PY -c "import socket; s=socket.create_connection(('127.0.0.1',$PI_PORT),1); s.close()" 2>/dev/null; then
            echo "[PR76-A] Live pi0.5 server ready after ${i}s"
            break
        fi
        sleep 1
    done
    $LIBERO_PY -u experiments/revival_r76a_alg1_libero17_fresh8910.py --stage rollouts --pi05_port $PI_PORT --task_start $T_START --task_end $T_END
fi
echo "=== [PR76-A ($MODE) COMPLETE] $(date) ==="
