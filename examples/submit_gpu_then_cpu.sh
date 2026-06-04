#!/bin/bash
# Submit a GPU sampling job followed by a CPU post-processing job.
# The CPU job starts only after the GPU job completes successfully.
#
# Usage:
#   ./submit_gpu_then_cpu.sh --config examples/mctp_nn_t0_gpu.yaml
#   ./submit_gpu_then_cpu.sh --config examples/mctp_nn_t0_gpu.yaml --quick
#
# All arguments are forwarded to both jobs.  The CPU job additionally
# receives --no-sampling-only to override the sampling_only: true in the
# GPU config and run full post-processing (SNR, corner plot, remap).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_SCRIPT="${SCRIPT_DIR}/run_bilby_nrsur7dq4nn_gh200.sh"
CPU_SCRIPT="${SCRIPT_DIR}/run_bilby_nrsur7dq4nn.sh"

if [[ $# -eq 0 ]]; then
    echo "Usage: $0 --config /path/to/config.yaml [extra python args]"
    exit 1
fi

GPU_JOB=$(sbatch --parsable "${GPU_SCRIPT}" "$@")
echo "Submitted GPU sampling job : ${GPU_JOB}"

CPU_JOB=$(sbatch --parsable \
    --dependency=afterok:${GPU_JOB} \
    --time=0:30:00 \
    "${CPU_SCRIPT}" "$@" --no-sampling-only)
echo "Submitted CPU post-proc job: ${CPU_JOB}  (depends on ${GPU_JOB})"

echo ""
echo "Chain: GPU ${GPU_JOB} → CPU ${CPU_JOB}"
echo "Monitor with: squeue -j ${GPU_JOB},${CPU_JOB}"
