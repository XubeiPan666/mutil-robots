#!/bin/bash -l
#SBATCH --partition=a40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a40:1
set -eo pipefail

: "${PROJECT_WS:?Set PROJECT_WS before submitting}"
stage=${1:-}
case "$stage" in
  baseline) unset xb_OPENAI_API_KEY OPENAI_API_KEY ;;
  correct) : "${xb_OPENAI_API_KEY:?Set xb_OPENAI_API_KEY before submitting correct}" ;;
  *) echo "Usage: sbatch eval_stack4000.sh baseline|correct" >&2; exit 2 ;;
esac

RESEARCH_ROOT="$PROJECT_WS/code/mutil-robots-r1-gpt6"
R1_CONFIG="pi05_intent_ar_r1_no_comm_fixed_order"
CHECKPOINT="$PROJECT_WS/checkpoints/$R1_CONFIG/${R1_CONFIG}_paper6_full_5041486/29999"
RUN="$PROJECT_WS/eval_runs/r1_${stage}_4000_${SLURM_JOB_ID}"
PORT=$((20000 + SLURM_JOB_ID % 30000))
mkdir -p "$RUN"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"

(
  unset xb_OPENAI_API_KEY OPENAI_API_KEY
  source "$PROJECT_WS/load_env.sh"
  cd "$RESEARCH_ROOT"
  export PYTHONNOUSERSITE=1
  export PYTHONPATH="$RESEARCH_ROOT:$RESEARCH_ROOT/src:$RESEARCH_ROOT/packages/openpi-client/src"
  export XLA_PYTHON_CLIENT_MEM_FRACTION=0.75
  exec uv run --project "$PROJECT_WS/code/mutil-robots" --no-sync --with flask \
    python -m r1_gpt6.serve --checkpoint-dir "$CHECKPOINT" --port "$PORT"
) >"$RUN/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

URL="http://127.0.0.1:$PORT/health"
for ((attempt = 0; attempt < 120; attempt++)); do
  kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 30 "$RUN/server.log"; exit 1; }
  if curl --noproxy '*' -fsS --max-time 2 "$URL" >"$RUN/health.json" 2>/dev/null; then
    break
  fi
  sleep 5
done
curl --noproxy '*' -fsS --max-time 3 "$URL" >"$RUN/health.json"

source "$PROJECT_WS/load_eval_env.sh"
cd "$RESEARCH_ROOT"
(
  reviewer=()
  if [[ "$stage" == correct ]]; then
    export OPENAI_API_KEY="$xb_OPENAI_API_KEY"
    unset xb_OPENAI_API_KEY
    reviewer=(--reviewer api)
  fi
  exec python -m r1_gpt6.rollout \
    --stage "$stage" "${reviewer[@]}" --max-sim-steps 4000 --max-waypoints 4000 \
    --condition indomain --seed 1000 \
    --port "$PORT" --output "$RUN/episode"
)
cat "$RUN/episode/metrics.json"
