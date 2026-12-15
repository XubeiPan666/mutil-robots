#!/usr/bin/env bash
# amax: one local inference process and independent simulator workers, all by UUID.
set -eo pipefail
ws=${PROJECT_WS:-/data6/pxb/mutil-robots}
repo=$(cd "$(dirname "$0")/../.." && pwd)
output=${1:?absolute new output directory}
policy_gpu=${2:?R1 GPU UUID}
shift 2
[[ "$output" = /* && "$policy_gpu" == GPU-* && $# -gt 0 ]] || exit 2
[[ $(nvidia-smi -i "$policy_gpu" --query-gpu=name --format=csv,noheader) == "NVIDIA GeForce RTX 3090" ]] || exit 2
mkdir "$output"
checkpoint=${R1_CHECKPOINT:-$ws/checkpoints/pi05_robofactory_r1_atomic_v2/R1-RoboFactory-11Tasks-A6000/29999}
git -C "$repo" rev-parse HEAD > "$output/commit"
(
    source "$ws/load_env.sh"
    cd "$repo"
    export PYTHONPATH="$repo:$repo/src:$repo/packages/openpi-client/src"
    export CUDA_VISIBLE_DEVICES="$policy_gpu" XLA_PYTHON_CLIENT_MEM_FRACTION=.80
    exec python -u -m r1_gpt6.robofactory.serve_r1 "$checkpoint" "$output/port"
) >"$output/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for i in {1..300}; do
    if [[ -s "$output/port" ]]; then break; fi
    kill -0 "$pid" || exit 1
    sleep 1
done
test -s "$output/port"
source "$ws/load_eval_env.sh"
cd "$ws/research/per-arm-replanning/robofactory-original/upstream"
export PYTHONPATH="$repo:$PWD"
python -u -m r1_gpt6.robofactory.batch "$output" --seed "${SEED:-1000}" --r1-port "$(cat "$output/port")" --gpus "$@"
