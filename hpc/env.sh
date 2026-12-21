# Sourced by every job script (run from the repository root).
# CECI clusters (lemaitre4, manneback): Python 3.12 from the 2024a toolchain, Rust from ~/.cargo.
module load releases/2024a >/dev/null 2>&1 || true
module load Python/3.12.3-GCCcore-13.3.0 >/dev/null 2>&1 || true
source "$HOME/.cargo/env" 2>/dev/null || true
ROOT=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
source "$ROOT/.venv/bin/activate"
# Gurobi WLS license: kept next to the checkout, never committed (see .gitignore)
export GRB_LICENSE_FILE=${GRB_LICENSE_FILE:-$ROOT/gurobi.lic}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export PYTHONUNBUFFERED=1
OMEGAPS=$ROOT/target/release/omegaps
mkdir -p logs results
