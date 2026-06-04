#!/bin/bash
#SBATCH --job-name=nn_pe
#SBATCH --output=nn_pe_quick_%j.out
#SBATCH --error=nn_pe_quick_%j.err
#SBATCH --time=0:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --partition=uri-cpu,cpu,cpu-preempt

# ── Usage ────────────────────────────────────────────────────────────────
# sbatch run_bilby_nrsur7dq4nn.sh --config /path/to/config.yaml
# Any additional arguments are forwarded directly to the Python script, e.g.:
# sbatch run_bilby_nrsur7dq4nn.sh --config /path/to/config.yaml --npool 60

# ── Parse arguments ──────────────────────────────────────────────────────
if [[ $# -eq 0 ]]; then
    echo "Error: --config <file> is required."
    echo "Usage: sbatch $0 --config /path/to/config.yaml [extra python args]"
    exit 1
fi

# ── Environment ──────────────────────────────────────────────────────────
REPO_ROOT="/home/mpuerrer_uri_edu/projects/jax-nrsur7dq4-nn"
VENV_ROOT="/home/mpuerrer_uri_edu/projects/jax-nrsur7dq4-nn/.venv"

ml load uri/main
ml load Python/3.10.4-GCCcore-11.3.0-bare
ml load GSL/2.8-GCC-13.3.0
source "${VENV_ROOT}/bin/activate"

export LAL_DATA_PATH=/work/pi_mpuerrer_uri_edu/mp/lal

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# ── XLA / JAX settings ───────────────────────────────────────────────────
export JAX_PLATFORM_NAME=cpu
export JAX_PLATFORMS=cpu
export CUDA_VISIBLE_DEVICES=""
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

# ── Run ──────────────────────────────────────────────────────────────────
echo "Host      : $(hostname)"
echo "CPUs      : ${SLURM_CPUS_PER_TASK}"
echo "XLA_FLAGS : ${XLA_FLAGS}"
echo "Args      : $@"
echo ""

python "${REPO_ROOT}/examples/bilby_run_nrsur7dq4nn.py" "$@" --npool 16

