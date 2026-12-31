#!/bin/bash
#SBATCH --job-name=rev_r72b_5rua
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r72b_5rua_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r72b_5rua_%j.err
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

PI_PORT=$((19300 + SLURM_JOB_ID % 600))
PID_PI=""
cleanup() {
    [ -n "$PID_PI" ] && kill $PID_PI 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

echo "=== [PR72-B Stage 1: Dump LIBERO-17 Frames] on $(hostname) $(date) ==="
$LIBERO_PY -u experiments/revival_r72b_universal_rua_plugin.py --stage dump_frames

echo "=== [PR72-B Stage 2a: Parse & Raw-5v for Qwen3.5-9B, Fast-RUA-9B, Fast-RUA-4B, NeSo-4B] $(date) ==="
$QWEN35_PY -u experiments/revival_r72b_universal_rua_plugin.py --stage parse_and_raw --models qwen35_9b,fastrua_9b,fastrua_4b,neso_4b

echo "=== [PR72-B Stage 2b: Parse & Raw-5v for Qwen2.5-VL-7B] $(date) ==="
$SMOL_PY -u experiments/revival_r72b_universal_rua_plugin.py --stage parse_and_raw --models qwen25_7b

echo "=== [PR72-B Stage 3: Score Upgraded Grounded-VLM Verifier v2] $(date) ==="
if [ ! -f results/revival/r72_audit/universal_rua_libero17/verifier_v2_scores.json ]; then
    $QWEN35_PY -u experiments/revival_r72b_universal_rua_plugin.py --stage score_v2
else
    echo "[PR72-B] Skipping Stage 3 (verifier_v2_scores.json already exists)."
fi

echo "=== [PR72-B Stage 4a: FEC Text-Only Gates (4 Qwen3.5 RUAs)] $(date) ==="
$QWEN35_PY -u experiments/revival_r72b_universal_rua_plugin.py --stage fec_gates --models qwen35_9b,fastrua_9b,fastrua_4b,neso_4b

echo "=== [PR72-B Stage 4b: FEC Text-Only Gates (Qwen2.5-VL-7B)] $(date) ==="
$SMOL_PY -u experiments/revival_r72b_universal_rua_plugin.py --stage fec_gates --models qwen25_7b

echo "=== [PR72-B Stage 5: Live CRN pi0.5 Rollouts Across All 5 RUA Pairs + Controls] $(date) ==="
$OPENPI_PY -u experiments/revival_r68_live_libero.py --mode serve_vla --port $PI_PORT &
PID_PI=$!
for i in $(seq 1 180); do
    if $LIBERO_PY -c "import socket; s=socket.create_connection(('127.0.0.1',$PI_PORT),1); s.close()" 2>/dev/null; then
        echo "[PR72-B] Live pi0.5 server ready after ${i}s"
        break
    fi
    sleep 1
done
$LIBERO_PY -u experiments/revival_r72b_universal_rua_plugin.py --stage rollouts --pi05-port $PI_PORT
echo "=== [PR72-B COMPLETE] $(date) ==="
