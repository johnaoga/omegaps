#!/usr/bin/env bash
# One-time setup on the cluster (login node or a short interactive job). Run from the repo root:
#   bash hpc/setup.sh
# Adapt the `module load` line to your site (`module avail cmake gcc python`).
set -euo pipefail
cd "$(dirname "$0")/.."

# 0) Toolchain modules (site-specific; comment out what your cluster does not need)
# module load GCC CMake Python/3.11

# 1) Rust, user-level (no root needed)
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
source "$HOME/.cargo/env"

# 2) omegaps with the HiGHS MIP backend (HiGHS is compiled from source by the highs crate: ~4 min)
cargo build --release --features mip
cargo test --release --features mip 2>&1 | grep -E "^test result" | sort | uniq -c

# 3) Python environment for omegaps-relax (CPU-only PyTorch is enough: models are tiny)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy pandas scipy matplotlib
pip install torch --index-url https://download.pytorch.org/whl/cpu
# F9 baseline: BoolXAI; its pins (numpy 1.24, scikit-learn 1.2) predate Python 3.12, it runs without them
pip install --no-deps boolxai==1.0.0

# 4) Data: the 13 CP4IM sets, converted to omegaps .dat
if [ ! -f data/cp4im/hepa.dat ]; then
  git clone --depth 1 https://github.com/aia-uclouvain/pydl8.5.git /tmp/pydl85_$USER
  python relax/convert_cp4im.py /tmp/pydl85_$USER/datasets data/cp4im
fi

# 5) Smoke test: E0 exactness checks (about 10 s)
python relax/check_exactness.py
echo "setup OK"
