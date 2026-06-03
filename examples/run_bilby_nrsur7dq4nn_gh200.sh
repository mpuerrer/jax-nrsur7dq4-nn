#!/bin/bash
#SBATCH --job-name=nn_pe_gpu
#SBATCH --output=nn_pe_gpu_%j.out
#SBATCH --error=nn_pe_gpu_%j.err
#SBATCH --time=4:00:00
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --partition=arm-gpu

# ── Usage ────────────────────────────────────────────────────────────────
# sbatch run_bilby_nrsur7dq4nn_gh200.sh --config /path/to/config.yaml
# Any additional arguments are forwarded directly to the Python script, e.g.:
# sbatch run_bilby_nrsur7dq4nn_gh200.sh --config pinned_mctp_nn_t0_gpu.yaml --npool 32

if [[ $# -eq 0 ]]; then
    echo "Error: --config <file> is required."
    echo "Usage: sbatch $0 --config /path/to/config.yaml [extra python args]"
    exit 1
fi

# ── Environment ──────────────────────────────────────────────────────────
REPO_ROOT="/work/pi_mpuerrer_uri_edu/projects/jax-nrsur7dq4-nn"
VENV_ROOT="/work/pi_mpuerrer_uri_edu/projects/jax-nrsur7dq4-nn-gh200-venv"

ml load python/3.12.3
ml load cuda/12.4.1
ml load gsl/2.8
# gsl module doesn't always populate LD_LIBRARY_PATH; gwsurrogate needs
# libgslcblas.so at runtime so add it explicitly.
export LD_LIBRARY_PATH="$(gsl-config --prefix)/lib:${LD_LIBRARY_PATH}"
export LAL_DATA_PATH=/work/pi_mpuerrer_uri_edu/projects/

source "${VENV_ROOT}/bin/activate"

# ── JAX / XLA settings ───────────────────────────────────────────────────
export JAX_PLATFORMS=gpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # don't grab all HBM at startup
export JAX_PLATFORMS=cuda
export JAX_COMPILATION_CACHE_DIR=/work/pi_mpuerrer_uri_edu/projects/jax-nrsur7dq4-nn/.xla_cache

export LAL_DATA_PATH=/work/pi_mpuerrer_uri_edu/projects

# ── Run ──────────────────────────────────────────────────────────────────
echo "Host      : $(hostname)"
echo "Arch      : $(uname -m)"
echo "GPU       : $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Args      : $@"
echo ""

python "${REPO_ROOT}/examples/bilby_run_nrsur7dq4nn.py" "$@"
