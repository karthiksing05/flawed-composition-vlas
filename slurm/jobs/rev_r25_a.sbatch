#!/bin/bash
#SBATCH --job-name=rev_pr25_a
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr25_a_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr25_a_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
LIBERO_PY=$ROBOT/examples/libero/.venv/bin/python

ARM=${ARM:?ARM must be set (monolithic_joint|shared_motor|shared_motor_replay|detached_structured)}
KS=${KS:-"1 3 5"}
SEEDS=${SEEDS:-"11 22 33"}
TRIALS=${TRIALS:-5}
STEPS=${STEPS:-250}

case "$ARM" in
  monolithic_joint)    RUNG=rung0_joint ;;
  shared_motor)        RUNG=rung1_shared ;;
  shared_motor_replay) RUNG=rung1_shared_replay ;;
  detached_structured) RUNG=rung3_structured ;;
  *) echo "Unknown ARM=$ARM"; exit 2 ;;
esac

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$ROBOT/src:$ROBOT/third_party/libero

echo "=== PR25-A ARM=$ARM (RUNG=$RUNG) KS=[$KS] SEEDS=[$SEEDS] TRIALS=$TRIALS on $(hostname) ($(date)) ==="

free_port() {
  $SMOL_PY -c "import socket,sys; s=socket.socket(); s.bind(('127.0.0.1', int(sys.argv[1]))); s.close()" "$1" 2>/dev/null
}

run_phase() {
  local outd="$1"
  local k="$2"
  local sd="$3"
  local tag="$4"
  local suite="$5"
  local tasks="$6"
  local extra_srv="$7"
  local out_json="$outd/eval_${ARM}_${tag}.json"
  local rlog="$outd/route_${ARM}_${tag}.json"

  if [ -f "$out_json" ]; then
    local n_ep
    n_ep=$($SMOL_PY -c "import json,sys; d=json.load(open(sys.argv[1])); print(sum(len(t.get('episodes',[])) for t in d.get('tasks',{}).values()))" "$out_json" 2>/dev/null || echo 0)
    if [ "$n_ep" -ge $((4 * TRIALS)) ]; then
      echo "[PR25-A] skip existing complete $out_json ($n_ep eps)"
      return 0
    fi
    rm -f "$out_json"
  fi

  local PORT=$((9300 + (SLURM_JOB_ID % 400) + (RANDOM % 200)))
  local SLOG="$outd/srv_${ARM}_${tag}_${SLURM_JOB_ID}.log"
  local up=0
  local SRV=""
  for attempt in 1 2 3; do
    for _ in $(seq 1 40); do free_port "$PORT" && break; PORT=$((9300 + RANDOM % 600)); done
    $SMOL_PY "$REPO/experiments/revival_r25_a_sample_eff_ladder.py" \
      --stage serve --arm "$ARM" --out-dir "$outd" --k "$k" --seed "$sd" \
      --port "$PORT" --route-log "$rlog" $extra_srv > "$SLOG" 2>&1 &
    SRV=$!
    for _ in $(seq 1 120); do
      sleep 2
      if grep -q -E "server listening" "$SLOG" 2>/dev/null; then up=1; break; fi
      if ! kill -0 "$SRV" 2>/dev/null; then break; fi
    done
    [ "$up" = 1 ] && break
    kill "$SRV" 2>/dev/null || true
    wait "$SRV" 2>/dev/null || true
    PORT=$((9300 + RANDOM % 600))
  done

  if [ "$up" != 1 ]; then
    echo "[PR25-A] ERROR: server failed for $ARM k=$k sd=$sd $tag"
    tail -n 30 "$SLOG" || true
    exit 3
  fi

  cd "$ROBOT"
  $LIBERO_PY "$REPO/experiments/libero_client.py" \
    --port "$PORT" --suite "$suite" --tasks "$tasks" --trials "$TRIALS" \
    --videos 0 --out "$out_json"
  local rc=$?
  kill "$SRV" 2>/dev/null || true
  wait "$SRV" 2>/dev/null || true
  echo "[PR25-A] done $ARM k=$k sd=$sd $tag rc=$rc ($(date))"
  [ "$rc" = 0 ] || exit "$rc"
}

for K in $KS; do
  for SD in $SEEDS; do
    OUTD="$REPO/results/revival/r25_a_sample_eff/k${K}_s${SD}"
    mkdir -p "$OUTD"
    if [ ! -f "$OUTD/${RUNG}.pt" ]; then
      echo "[PR25-A] Training $ARM ($RUNG) k=$K seed=$SD..."
      $SMOL_PY "$REPO/experiments/revival_fewshot_vla.py" \
        --stage train --model smolvla --rung "$RUNG" --k "$K" \
        --steps "$STEPS" --out-dir "$OUTD" --seed "$SD"
    fi
    run_phase "$OUTD" "$K" "$SD" "base_goal" "libero_goal" "0,1,2,5" ""
    run_phase "$OUTD" "$K" "$SD" "new_env" "libero_90" "36,41,57,86" ""
    run_phase "$OUTD" "$K" "$SD" "new_env_compound" "libero_90" "36,41,57,86" "--bg-jitter --paraphrase"
  done
done

echo "=== PR25-A ARM=$ARM COMPLETE ($(date)) ==="
