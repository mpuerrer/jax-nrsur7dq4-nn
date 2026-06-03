#!/bin/bash
#SBATCH --job-name=gh200_venv_setup
#SBATCH --output=gh200_venv_setup_%j.out
#SBATCH --error=gh200_venv_setup_%j.err
#SBATCH --time=0:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=arm-gpu
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mpuerrer@uri.edu

REPO_ROOT="/work/pi_mpuerrer_uri_edu/projects/jax-nrsur7dq4-nn"
VENV_ROOT="/work/pi_mpuerrer_uri_edu/projects/jax-nrsur7dq4-nn-gh200-venv"

# ── Environment ──────────────────────────────────────────────────────────
ml load python/3.12.3
ml load cuda/12.4.1
ml load gsl/2.8

echo "=== node    : $(hostname) ==="
echo "=== arch    : $(uname -m) ==="
echo "=== python  : $(which python3) / $(python3 --version) ==="
echo "=== nvidia  ==="
nvidia-smi
echo ""

# ── Create venv ──────────────────────────────────────────────────────────
python3 -m venv "${VENV_ROOT}"
source "${VENV_ROOT}/bin/activate"
pip install --upgrade pip wheel

# ── JAX with CUDA 12 ─────────────────────────────────────────────────────
pip install "jax[cuda12]"

# ── Verify GPU visible before going further ───────────────────────────────
python - <<'EOF'
import jax
devs = jax.devices()
backend = jax.default_backend()
print(f"JAX devices  : {devs}")
print(f"JAX backend  : {backend}")
assert backend == "gpu", f"Expected gpu backend, got {backend!r}"
print("GPU check PASSED")
EOF

# ── Project + bilby dependencies
cd "${REPO_ROOT}"
pip install -e .
pip install bilby matplotlib pytest pytest-cov ruff

# Set compiler flags so pip's build finds the headers
export CFLAGS="-I$(gsl-config --prefix)/include"
export LDFLAGS="-L$(gsl-config --prefix)/lib"

pip install gwsurrogate

# ── Smoke-test imports ────────────────────────────────────────────────────
python - <<'EOF'
import jax_nrsur7dq4_nn
print("jax_nrsur7dq4_nn import OK")
import bilby
print("bilby import OK")
import equinox
print("equinox import OK")
EOF

echo ""
echo "=== venv setup complete: ${VENV_ROOT} ==="
