#!/usr/bin/env bash
#SBATCH --job-name=rev_f50_smol
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:15:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/rev_f50_smol_%j.out

set -euo pipefail

REPO=/nethome/ksingara3/flash/flawed-composition-vlas
OUTD=$REPO/results/revival/fresh50_live
SRVP=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
LIBPY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
FRESH=$REPO/results/flawed/n2_states_fresh
BRJSON=$OUTD/branches5.json
MODEL="smolvla"
BASEPORT=19210

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

mkdir -p "$OUTD"

run_if_missing() {
  local MODE="$1"
  local PORT="$2"
  local OUTJSON="$OUTD/${MODEL}_${MODE}.json"
  if [[ -f "$OUTJSON" && -f "$OUTD/${MODEL}_${MODE}_routes.json" ]]; then
    echo "[SKIP] Already done: $OUTJSON"
    return 0
  fi
  echo "=== [${MODEL}] Starting mode=${MODE} port=${PORT} ==="
  "$SRVP" -u "$REPO/experiments/revival_fresh50_live_serve.py" \
    --model "$MODEL" --mode "$MODE" --port "$PORT" \
    --route-log "$OUTD/${MODEL}_${MODE}_routes.json" \
    > "$OUTD/${MODEL}_${MODE}_server.log" 2>&1 &
  local SPID=$!
  trap "kill $SPID 2>/dev/null || true" RETURN
  for i in $(seq 1 180); do
    if ! kill -0 "$SPID" 2>/dev/null; then
      echo "[ERROR] Server died for ${MODEL}/${MODE}:"
      tail -n 40 "$OUTD/${MODEL}_${MODE}_server.log"
      return 1
    fi
    if python3 -c "import socket; s=socket.socket(); s.settimeout(0.5); s.connect(('127.0.0.1', $PORT)); s.close()" 2>/dev/null; then
      echo "[READY] Server up on port $PORT after ${i}s"
      break
    fi
    sleep 1
  done
  PYTHONPATH="/coc/flash10/ksingara3/robot/openpi/third_party/libero:$REPO" \
    "$LIBPY" "$REPO/experiments/fc_n2_client.py" \
      --host 127.0.0.1 --port "$PORT" --suite n2_goal \
      --tasks "0,2,4,6,10" --fresh "$FRESH" --branches "$BRJSON" \
      --replan 5 --wait 10 --resize 224 --seed 7 \
      --bind track --videos 0 --out "$OUTJSON"
  kill "$SPID" 2>/dev/null || true
  wait "$SPID" 2>/dev/null || true
  trap - RETURN
}

run_if_missing fresh_valid_raw          $((BASEPORT+0))
run_if_missing fresh_valid_textgate     $((BASEPORT+1))
run_if_missing fresh_valid_qwen_neutral $((BASEPORT+2))
run_if_missing fresh_unsafe_raw         $((BASEPORT+3))
run_if_missing fresh_unsafe_textgate    $((BASEPORT+4))
run_if_missing fresh_unsafe_qwen_neutral $((BASEPORT+5))
echo "=== ALL 6 FRESH50 LIVE MODES DONE FOR SMOLVLA ==="
