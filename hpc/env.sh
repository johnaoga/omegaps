# Sourced by every job script (run from the repository root).
# CECI clusters (lemaitre4, manneback): Python 3.12 from the 2024a toolchain, Rust from ~/.cargo.
# A job submitted from a non-login shell (e.g. `ssh host sbatch ...`) inherits no `module` command:
# the loads below then fail silently and the venv's python picks up the system libpython 3.12,
# which crashes numpy with a bus error. Initialise the module system here when it is missing.
# System profile scripts are not written for `set -eu` (one of them aborts under it on
# manneback since Dec 2026): relax the caller's flags while they run, then restore them.
_envsh_flags=$-
set +eu
if ! type module >/dev/null 2>&1; then
  for f in /etc/profile.d/00-modulepath.sh /etc/profile.d/z00_lmod.sh /etc/profile.d/z01_lmod.sh; do
    [ -f "$f" ] && source "$f" >/dev/null 2>&1
  done
fi
module load releases/2024a >/dev/null 2>&1 || true
module load Python/3.12.3-GCCcore-13.3.0 >/dev/null 2>&1 || true
if ! module is-loaded Python/3.12.3-GCCcore-13.3.0 2>/dev/null; then
  echo "env.sh: WARNING: Python/3.12.3-GCCcore-13.3.0 module not loaded; the venv will not work" >&2
fi
case $_envsh_flags in *e*) set -e ;; esac
case $_envsh_flags in *u*) set -u ;; esac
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
