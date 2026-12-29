#!/bin/bash
#SBATCH --job-name=rev_r70d_simp
#SBATCH --partition=overcap
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r70d_simp_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r70d_simp_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
cd /nethome/ksingara3/flash/flawed-composition-vlas

SIMPLER_PY=/coc/flash10/ksingara3/robot/simpler/.venv_pi0/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

QW_PORT=$((21000 + SLURM_JOB_ID % 900))
$QWEN35_PY -u experiments/revival_r70_qwen_live_server.py --port $QW_PORT --mode dual_only &
PID_QW=$!

cleanup() {
    kill $PID_QW 2>/dev/null || true
    wait $PID_QW 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 180); do
    if $SIMPLER_PY -c "import socket; s=socket.create_connection(('127.0.0.1',$QW_PORT),1); s.close()" 2>/dev/null; then
        echo "[PR70-D] Live Qwen server ready after ${i}s"
        break
    fi
    sleep 1
done

$SIMPLER_PY -u experiments/revival_r70d_simpler_clean.py --qwen-port $QW_PORT
echo "=== [PR70-D COMPLETE] $(date) ==="
