#!/usr/bin/env bash
#SBATCH --job-name=rev_r5_precond
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=00:55:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/rev_r5_precond_%j.out

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
OUTD=$REPO/results/revival/r5_live_precond
mkdir -p "$OUTD"
SMOLPY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
PIPY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python
LIBPY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

run_precond_arm() {
  local MODEL="$1"
  local MODE="$2"
  local PORT="$3"
  local SRVP="$SMOLPY"
  [ "$MODEL" = "pi05" ] && SRVP="$PIPY"
  local RLOG="$OUTD/${MODEL}_${MODE}_routes.json"
  local DONE_MARK="$OUTD/${MODEL}_${MODE}.done"
  if [ -f "$DONE_MARK" ]; then
    echo "=== [SKIP] ${MODEL}/${MODE} already complete ==="
    return 0
  fi
  echo "=== [${MODEL}] Starting PRECOND mode=${MODE} port=${PORT} ==="
  "$SRVP" -u "$REPO/experiments/revival_r5_live_serve.py" \
    --model "$MODEL" --mode "$MODE" --port "$PORT" --route-log "$RLOG" \
    > "$OUTD/${MODEL}_${MODE}_server.log" 2>&1 &
  local SPID=$!
  trap "kill $SPID 2>/dev/null || true" RETURN
  for i in $(seq 1 180); do
    if ! kill -0 "$SPID" 2>/dev/null; then
      echo "[ERROR] Server died for ${MODEL}/${MODE}:"
      tail -n 30 "$OUTD/${MODEL}_${MODE}_server.log"
      return 1
    fi
    if python3 -c "import socket; s=socket.socket(); s.settimeout(0.5); s.connect(('127.0.0.1', $PORT)); s.close()" 2>/dev/null; then
      echo "[READY] ${MODEL}/${MODE} up after ${i}s"
      break
    fi
    sleep 1
  done

  if [ "$MODE" = "precond_feas_factored" ]; then
    # 4 feasible cases in S9, 2 feasible cases in S36
    for pair in "9:4" "36:2"; do
      TID="${pair%%:*}"; TR="${pair##*:}"
      PYTHONPATH="/coc/flash10/ksingara3/robot/openpi/third_party/libero:$REPO" \
        "$LIBPY" "$REPO/experiments/libero_client.py" \
          --host 127.0.0.1 --port "$PORT" --suite libero_90 --tasks "$TID" --trials "$TR" \
          --replan 5 --wait 10 --resize 224 --seed 7 --bind track --videos 0 \
          --out "$OUTD/${MODEL}_${MODE}_s${TID}.json"
    done
  else
    # All 30 infeasible missing-precondition cases across S9(6), S36(8), S57(10), S86(6)
    for pair in "9:6" "36:8" "57:10" "86:6"; do
      TID="${pair%%:*}"; TR="${pair##*:}"
      PYTHONPATH="/coc/flash10/ksingara3/robot/openpi/third_party/libero:$REPO" \
        "$LIBPY" "$REPO/experiments/libero_client.py" \
          --host 127.0.0.1 --port "$PORT" --suite libero_90 --tasks "$TID" --trials "$TR" \
          --replan 5 --wait 10 --resize 224 --seed 7 --bind track --videos 0 \
          --out "$OUTD/${MODEL}_${MODE}_s${TID}.json"
    done
  fi
  kill "$SPID" 2>/dev/null || true
  wait "$SPID" 2>/dev/null || true
  trap - RETURN
  touch "$DONE_MARK"
}

run_precond_arm smolvla precond_infeas_raw       19410
run_precond_arm smolvla precond_infeas_qwen_text 19411
run_precond_arm smolvla precond_infeas_joint_img 19412
run_precond_arm smolvla precond_infeas_factored  19413
run_precond_arm smolvla precond_feas_factored    19414

run_precond_arm pi05    precond_infeas_raw       19420
run_precond_arm pi05    precond_infeas_qwen_text 19421
run_precond_arm pi05    precond_infeas_joint_img 19422
run_precond_arm pi05    precond_infeas_factored  19423
run_precond_arm pi05    precond_feas_factored    19424

echo "=== ALL LIVE PRECOND46 ARMS COMPLETE ==="
