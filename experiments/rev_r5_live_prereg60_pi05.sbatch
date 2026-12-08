#!/usr/bin/env bash
#SBATCH --job-name=rev_r5_p60_p5
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=00:55:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/rev_r5_p60_p5_%j.out

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
OUTD=$REPO/results/revival/r5_live_prereg60
mkdir -p "$OUTD"
SRVP=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python
LIBPY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
FRESH=$REPO/results/flawed/n2_states_fresh
BR6=$REPO/results/revival/qwen_live_gate/branches6.json

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

run_arm() {
  local MODE="$1"
  local PORT="$2"
  local OUTJ="$OUTD/pi05_${MODE}.json"
  if [ -f "$OUTJ" ]; then
    local GOT_N
    GOT_N=$(python3 -c "import json; print(json.load(open('$OUTJ')).get('n_episodes', 0))" 2>/dev/null || echo 0)
    if [ "$GOT_N" -eq 30 ]; then
      echo "=== [SKIP] pi05/${MODE} complete (30/30) ==="
      return 0
    fi
  fi
  echo "=== [pi05] Starting PREREG60 mode=${MODE} port=${PORT} ==="
  "$SRVP" -u "$REPO/experiments/revival_r5_live_serve.py" \
    --model pi05 --mode "$MODE" --port "$PORT" \
    --route-log "$OUTD/pi05_${MODE}_routes.json" \
    > "$OUTD/pi05_${MODE}_server.log" 2>&1 &
  local SPID=$!
  trap "kill $SPID 2>/dev/null || true" RETURN
  for i in $(seq 1 180); do
    if ! kill -0 "$SPID" 2>/dev/null; then
      tail -n 30 "$OUTD/pi05_${MODE}_server.log"
      return 1
    fi
    if python3 -c "import socket; s=socket.socket(); s.settimeout(0.5); s.connect(('127.0.0.1', $PORT)); s.close()" 2>/dev/null; then
      echo "[READY] pi05/${MODE} up after ${i}s"
      break
    fi
    sleep 1
  done
  local MAXS=""
  if [[ "$MODE" == *unsafe* ]]; then MAXS="--max-steps 200"; fi
  PYTHONPATH="/coc/flash10/ksingara3/robot/openpi/third_party/libero:$REPO" \
    "$LIBPY" "$REPO/experiments/fc_n2_client.py" \
      --host 127.0.0.1 --port "$PORT" --suite n2_goal \
      --tasks "0,2,4,6,10" --fresh "$FRESH" --branches "$BR6" \
      --replan 5 --wait 10 --resize 224 --seed 7 $MAXS \
      --bind track --videos 0 --out "$OUTJ"
  kill "$SPID" 2>/dev/null || true
  wait "$SPID" 2>/dev/null || true
  trap - RETURN
}

run_arm prereg_valid_raw          19610
run_arm prereg_unsafe_raw         19611
run_arm prereg_valid_hier_nohalt  19612
run_arm prereg_unsafe_hier_nohalt 19613
run_arm prereg_valid_joint_img    19616
run_arm prereg_unsafe_joint_img   19617

echo "=== ALL LIVE PREREG60 PI05 ARMS COMPLETE ==="
