#!/bin/bash
# F11: Local-MIP (Lin et al., CP 2024) on the 65 X3 MIPs. Build Local-MIP 2.0.10 once (C++20, static libstdc++):
#   git clone https://github.com/shaowei-cai-group/Local-MIP ext/localmip && cd ext/localmip && mkdir build-static && cd build-static
#   module load releases/2024a GCC/13.3.0 CMake/3.29.3-GCCcore-13.3.0
#   cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" .. && make Local-MIP
# The .mps / .sol files: run_grb.py --write-mps through the Gurobi queue (results/x3/mps), copied to results/f11/mps.
#   sbatch --array=0-714 --export=ALL,LOCAL_MIP=/path/Local-MIP hpc/f11_localmip.sbatch
#   python relax/f11_localmip.py summary
#SBATCH --job-name=f11_localmip
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/f11_localmip.py run --index $SLURM_ARRAY_TASK_ID --out results/f11 --mps results/f11/mps --bin "$LOCAL_MIP"
