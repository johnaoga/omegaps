# Sourced by every job script. Adapt the module line to your site.
# module load GCC CMake Python/3.11
source "$HOME/.cargo/env" 2>/dev/null || true
source "$(git rev-parse --show-toplevel 2>/dev/null || pwd)/.venv/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export PYTHONUNBUFFERED=1
OMEGAPS=./target/release/omegaps
mkdir -p logs results
