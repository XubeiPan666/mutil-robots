#!/usr/bin/env bash
# amax: one or more local inference processes and independent simulator workers, all by UUID.
set -eo pipefail
ws=${PROJECT_WS:-/data6/pxb/mutil-robots}
repo=$(cd "$(dirname "$0")/../.." && pwd)
output=${1:?absolute new output directory}
IFS=, read -ra policies <<< "${2:?comma-separated R1 GPU UUIDs}"
shift 2
[[ "$output" = /* && ${#policies[@]} -gt 0 && $# -ge ${#policies[@]} ]] || exit 2
declare -A used
for gpu in "${policies[@]}" "$@"; do
    [[ "$gpu" =~ ^GPU-[a-f0-9-]{36}$ && -z "${used[$gpu]:-}" ]] || exit 2
    used[$gpu]=1
done
for gpu in "${policies[@]}"; do
    case $(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader) in
        "NVIDIA GeForce RTX 3090"|"NVIDIA RTX A6000") ;;
        *) exit 2 ;;
    esac
done
mkdir "$output"
checkpoint=${R1_CHECKPOINT:-$ws/checkpoints/pi05_robofactory_r1_atomic_v2/R1-RoboFactory-11Tasks-A6000/29999}
export PROJECT_WS="$ws"
if [[ "${R1_CONTROLLER:-legacy}" = tool_call ]]; then
    export R1_GPT_EFFORT="${R1_GPT_EFFORT:-medium}"
fi
if [[ "$checkpoint" == */pi05_robofactory_r1_skill_lora_atomic_v3/* ]]; then
    export RF_R1_CONFIG=pi05_robofactory_r1_skill_lora_atomic_v3
fi
git -C "$repo" rev-parse HEAD > "$output/commit"
pids=()
ports=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
for i in "${!policies[@]}"; do
    suffix=""
    if ((i > 0)); then suffix="_$i"; fi
    ports+=("$output/port$suffix")
    (
        source "$ws/load_env.sh"
        cd "$repo"
        export PYTHONPATH="$repo:$repo/src:$repo/packages/openpi-client/src"
        export CUDA_VISIBLE_DEVICES="${policies[$i]}" XLA_PYTHON_CLIENT_MEM_FRACTION=.80
        exec python -u -m r1_gpt6.robofactory.serve_r1 "$checkpoint" "${ports[$i]}"
    ) >"$output/server$suffix.log" 2>&1 &
    pids+=("$!")
done
args=()
for i in "${!ports[@]}"; do
    for attempt in {1..300}; do
        kill -0 "${pids[$i]}" || exit 1
        if [[ -s "${ports[$i]}" ]]; then break; fi
        sleep 1
    done
    test -s "${ports[$i]}"
    port=$(cat "${ports[$i]}")
    echo "POLICY ${policies[$i]} on $port"
    args+=(--r1-port "$port")
done
source "$ws/load_eval_env.sh"
cd "$ws/research/per-arm-replanning/robofactory-original/upstream"
export PYTHONPATH="$repo:$PWD"
results=${RF_RESULTS:-$output}
mkdir -p "$results"
if [[ -n "${RF_CASES:-}" ]]; then
    read -r -a cases <<< "$RF_CASES"
    (( ${#cases[@]} > 0 )) || exit 2
    for pair in "${cases[@]}"; do args+=(--case "$pair"); done
fi
if [[ -n "${R1_PREFIX:-}" ]]; then args+=(--r1-prefix "$R1_PREFIX"); fi
if [[ "${RF_ACG_WRIST:-0}" = 1 ]]; then args+=(--acg-wrist); fi
if [[ -n "${RF_MAX_SIM_STEPS:-}" ]]; then args+=(--max-sim-steps "$RF_MAX_SIM_STEPS"); fi
if [[ "${R1_CONTROLLER:-legacy}" = plan_correct || "${R1_CONTROLLER:-legacy}" = adaptive || "${R1_CONTROLLER:-legacy}" = joint ||
      "${R1_CONTROLLER:-legacy}" = adaptive_uncertain || "${R1_CONTROLLER:-legacy}" = joint_uncertain ||
      "${R1_CONTROLLER:-legacy}" = joint_risk || "${R1_CONTROLLER:-legacy}" = joint_semantic ||
      "${R1_CONTROLLER:-legacy}" = joint_temporal || "${R1_CONTROLLER:-legacy}" = tool_call ]]; then
    unset OPENAI_API_KEY xb_OPENAI_API_KEY
    export PATH="$ws/tools/bin:$PATH" NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
fi
flock -n "$results/batch.lock" python -u -m r1_gpt6.robofactory.batch "$results" --seed "${SEED:-1000}" \
    --episodes "${EPISODES:-1}" --retries "${RF_RETRIES:-0}" "${args[@]}" \
    --workers-per-gpu "${RF_WORKERS_PER_GPU:-1}" --r1-controller "${R1_CONTROLLER:-legacy}" --gpus "$@"
