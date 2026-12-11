#!/bin/bash
#SBATCH --job-name=rev_pr26_a
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,chappie,spd-13,gundam,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr26_a_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr26_a_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
LIBERO_PY=$ROBOT/examples/libero/.venv/bin/python

ARM=${ARM:?ARM must be set (detached_isolated_raw|shared_replay_structured|monolithic_joint_structured)}
SEEDS=${SEEDS:-"11 22 33"}
TRIALS=${TRIALS:-5}
STEPS=${STEPS:-250}

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$ROBOT/src:$ROBOT/third_party/libero

echo "=== PR26-A ARM=$ARM k=5 SEEDS=[$SEEDS] TRIALS=$TRIALS on $(hostname) ($(date)) ==="

free_port() {
  $SMOL_PY -c "import socket,sys; s=socket.socket(); s.bind(('127.0.0.1', int(sys.argv[1]))); s.close()" "$1" 2>/dev/null
}

run_phase() {
  local outd="$1"
  local sd="$2"
  local tag="$3"
  local suite="$4"
  local tasks="$5"
  local extra_srv="$6"
  local out_json="$outd/eval_${ARM}_${tag}.json"
  local rlog="$outd/route_${ARM}_${tag}.json"

  if [ -f "$out_json" ]; then
    local n_ep
    n_ep=$($SMOL_PY -c "import json,sys; d=json.load(open(sys.argv[1])); print(sum(len(t.get('episodes',[])) for t in d.get('tasks',{}).values()))" "$out_json" 2>/dev/null || echo 0)
    if [ "$n_ep" -ge $((4 * TRIALS)) ]; then
      echo "[PR26-A] skip existing complete $out_json ($n_ep eps)"
      return 0
    fi
    rm -f "$out_json"
  fi

  local PORT=$((9400 + (SLURM_JOB_ID % 400) + (RANDOM % 200)))
  local SLOG="$outd/srv_${ARM}_${tag}_${SLURM_JOB_ID}.log"
  local up=0
  local SRV=""
  for attempt in 1 2 3; do
    for _ in $(seq 1 40); do free_port "$PORT" && break; PORT=$((9400 + RANDOM % 600)); done
    $SMOL_PY "$REPO/experiments/revival_r26_a_factorized_ablation.py" \
      --stage serve --arm "$ARM" --out-dir "$outd" --k 5 --seed "$sd" \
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
    PORT=$((9400 + RANDOM % 600))
  done

  if [ "$up" != 1 ]; then
    echo "[PR26-A] ERROR: server failed for $ARM k=5 sd=$sd $tag"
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
  echo "[PR26-A] done $ARM k=5 sd=$sd $tag rc=$rc ($(date))"
  [ "$rc" = 0 ] || exit "$rc"
}

for SD in $SEEDS; do
  OUTD="$REPO/results/revival/r26_a_factorized/k5_s${SD}"
  mkdir -p "$OUTD"
  $SMOL_PY "$REPO/experiments/revival_r26_a_factorized_ablation.py" \
    --stage train --arm "$ARM" --k 5 --steps "$STEPS" --out-dir "$OUTD" --seed "$SD"
  run_phase "$OUTD" "$SD" "base_goal" "libero_goal" "0,1,2,5" ""
  run_phase "$OUTD" "$SD" "new_env" "libero_90" "36,41,57,86" ""
  run_phase "$OUTD" "$SD" "new_env_compound" "libero_90" "36,41,57,86" "--bg-jitter --paraphrase"
done

echo "=== PR26-A ARM=$ARM COMPLETE ($(date)) ==="
