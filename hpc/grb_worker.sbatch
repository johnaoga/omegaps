#!/bin/bash
# Gurobi queue worker. Submit exactly TWO (the WLS academic license allows ~2 sessions):
#   python hpc/make_grb_tasks.py && sbatch hpc/grb_worker.sbatch && sbatch hpc/grb_worker.sbatch
#SBATCH --job-name=grb_worker
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
source hpc/env.sh
export GRB_THREADS=$SLURM_CPUS_PER_TASK
python relax/grb_queue.py --tasks results/grb_queue/tasks.txt --state results/grb_queue
