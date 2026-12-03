# Sourced by training and evaluation launchers after resolving PROJECT_WS.
# The argument is the standalone default list of physical GPUs.
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    RUN_ID=$SLURM_JOB_ID
else
    if command -v ws_find >/dev/null; then
        echo "On Alex, submit this launcher with sbatch." >&2
        return 2
    fi
    RUN_ID="local_$(date -u +%Y%m%dT%H%M%SZ)_${BASHPID}"
    export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-$1}"
fi
