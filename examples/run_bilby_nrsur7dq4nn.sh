#!/bin/bash
#SBATCH --job-name=nn_gw150914
#SBATCH --output=nn_gw150914_%j.out
#SBATCH --error=nn_gw150914_%j.err
#SBATCH --time=1-23:59:59
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --partition=uri-cpu,cpu,cpu-preempt
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ashwin.girish@uri.edu
#SBATCH --account=pi_mpuerrer_uri_edu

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
REPO_ROOT="/work/pi_mpuerrer_uri_edu/projects/jax-nrsur7dq4-nn"
VENV_ROOT="/work/pi_mpuerrer_uri_edu/projects/jax-nrsur7dq4-nn/test_jax_nrsur"

ml load uri/main
ml load Python/3.10.4-GCCcore-11.3.0-bare
source "${VENV_ROOT}/bin/activate"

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

python "${REPO_ROOT}/examples/event_pe/test_new_script/bilby_run_nrsur7dq4nn.py" "$@"