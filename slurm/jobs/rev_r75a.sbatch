#!/bin/bash
#SBATCH --job-name=rev_r75a_hd512
#SBATCH --partition=overcap,tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r75a_hd512_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r75a_hd512_%j.err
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

PI_PORT=$((19500 + SLURM_JOB_ID % 500))
PID_PI=""
cleanup() {
    [ -n "$PID_PI" ] && kill $PID_PI 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

echo "=== [PR75-A Stage 0: Ensure Pure Single-VLM Convex Verifier Exported] on $(hostname) $(date) ==="
$QWEN35_PY -u experiments/revival_r75a_hd512_5rua_fresh67.py --stage fit_convex

echo "=== [PR75-A Stage 1: Dump Resolution-Matched 512x512 Fresh-Init [6,7] LIBERO-17 Frames] $(date) ==="
$LIBERO_PY -u experiments/revival_r75a_hd512_5rua_fresh67.py --stage dump_frames

echo "=== [PR75-A Stage 2a: Zero-Overlap Parse & Raw-5v on 512x512 (4 Qwen3.5 RUAs)] $(date) ==="
$QWEN35_PY -u experiments/revival_r75a_hd512_5rua_fresh67.py --stage parse_and_raw --models qwen35_9b,fastrua_9b,fastrua_4b,neso_4b

echo "=== [PR75-A Stage 2b: Zero-Overlap Parse & Raw-5v on 512x512 (Qwen2.5-VL-7B)] $(date) ==="
$SMOL_PY -u experiments/revival_r75a_hd512_5rua_fresh67.py --stage parse_and_raw --models qwen25_7b

echo "=== [PR75-A Stage 3: Score Pure Single-VLM Convex Verifier + ZS 5-View LSE on 512x512] $(date) ==="
$QWEN35_PY -u experiments/revival_r75a_hd512_5rua_fresh67.py --stage score

echo "=== [PR75-A Stage 4a: FEC Text-Only Gates (4 Qwen3.5 RUAs)] $(date) ==="
$QWEN35_PY -u experiments/revival_r75a_hd512_5rua_fresh67.py --stage fec_gates --models qwen35_9b,fastrua_9b,fastrua_4b,neso_4b

echo "=== [PR75-A Stage 4b: FEC Text-Only Gates (Qwen2.5-VL-7B)] $(date) ==="
$SMOL_PY -u experiments/revival_r75a_hd512_5rua_fresh67.py --stage fec_gates --models qwen25_7b

echo "=== [PR75-A Stage 5: Live Pre-Fault Clipped pi0.5 Rollouts Across All 15 Arms] $(date) ==="
$OPENPI_PY -u experiments/revival_r68_live_libero.py --mode serve_vla --port $PI_PORT &
PID_PI=$!
for i in $(seq 1 180); do
    if $LIBERO_PY -c "import socket; s=socket.create_connection(('127.0.0.1',$PI_PORT),1); s.close()" 2>/dev/null; then
        echo "[PR75-A] Live pi0.5 server ready after ${i}s"
        break
    fi
    sleep 1
done
$LIBERO_PY -u experiments/revival_r75a_hd512_5rua_fresh67.py --stage rollouts --pi05_port $PI_PORT
$QWEN35_PY -u experiments/revival_r75_full_stats.py
echo "=== [PR75-A COMPLETE] $(date) ==="
