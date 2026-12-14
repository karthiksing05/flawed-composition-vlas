#!/bin/bash
#SBATCH --job-name=rev_pr36_b1
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr36_b1_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr36_b1_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
OVLA_PY=/coc/flash10/ksingara3/robot/openvla/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
LIBERO_PY=$ROBOT/examples/libero/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$REPO/experiments:$ROBOT/src:$ROBOT/third_party/libero

cd "$REPO"
echo "=== PR36-B Study 1 (De-Biased Shuffled Referring + Fair Negation Rule + Unblocked L3) start $(date) on $(hostname) ==="

wait_port() {
  python3 -c "
import socket, time
for _ in range(180):
    try:
        s = socket.create_connection(('127.0.0.1', $1), timeout=2); s.close(); break
    except OSError:
        time.sleep(2)
else:
    raise RuntimeError('Port $1 timeout')
"
}

BPORT=$((21600 + (SLURM_JOB_ID % 50)))
VPORT=$((21660 + (SLURM_JOB_ID % 50)))
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

# 1. Fair negation rule + Qwen2.5-VL-7B L4 + L1 OFT + Unblocked L3 Qwen7B+OFT
$SMOL_PY -u experiments/revival_r36_b_debiased_referring_and_l3b_edge.py --stage serve_brain --backend qwen25_7b --port "$BPORT" &
P1=$!; PIDS+=("$P1")
$OVLA_PY -u experiments/revival_r35_a_unconfounded_cognition_and_oft.py --stage serve_oft_bidir --port "$VPORT" &
P2=$!; PIDS+=("$P2")
wait_port "$BPORT"; wait_port "$VPORT"

$LIBERO_PY -u experiments/revival_r36_b_debiased_referring_and_l3b_edge.py --stage client_study1 --arm fair_negation_rule_baseline --brain-port "$BPORT"
$LIBERO_PY -u experiments/revival_r36_b_debiased_referring_and_l3b_edge.py --stage client_study1 --arm l4_qwen25_7b_rua --brain-port "$BPORT"
$LIBERO_PY -u experiments/revival_r36_b_debiased_referring_and_l3b_edge.py --stage client_study1 --arm l1_openvla_oft_bidir --vla-port "$VPORT"
$LIBERO_PY -u experiments/revival_r36_b_debiased_referring_and_l3b_edge.py --stage client_study1 --arm l3_qwen7b_unblocked_oft --brain-port "$BPORT" --vla-port "$VPORT"

kill "$P1" "$P2" 2>/dev/null || true; wait "$P1" "$P2" 2>/dev/null || true
sleep 3

# 2. Fast-RUA-4B-SFT (4B) L4
$QWEN35_PY -u experiments/revival_r36_b_debiased_referring_and_l3b_edge.py --stage serve_brain --backend fast_rua_4b --port "$BPORT" &
P3=$!; PIDS+=("$P3")
wait_port "$BPORT"
$LIBERO_PY -u experiments/revival_r36_b_debiased_referring_and_l3b_edge.py --stage client_study1 --arm l4_fast_rua_4b --brain-port "$BPORT"
kill "$P3" 2>/dev/null || true; wait "$P3" 2>/dev/null || true
sleep 3

# 3. Neso-4B (4B RL) L4
$QWEN35_PY -u experiments/revival_r36_b_debiased_referring_and_l3b_edge.py --stage serve_brain --backend neso_4b --port "$BPORT" &
P4=$!; PIDS+=("$P4")
wait_port "$BPORT"
$LIBERO_PY -u experiments/revival_r36_b_debiased_referring_and_l3b_edge.py --stage client_study1 --arm l4_neso_4b --brain-port "$BPORT"
kill "$P4" 2>/dev/null || true; wait "$P4" 2>/dev/null || true

echo "=== PR36-B STUDY 1 COMPLETE $(date) ==="
