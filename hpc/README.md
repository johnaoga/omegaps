# Running the experiments on a Slurm cluster

1. `bash hpc/setup.sh` once (edit the `module load` lines first). It must end with `setup OK`.
2. Uncomment `--account` / `--partition` in each `.sbatch` file.
3. Submit: `sbatch hpc/e1_gap.sbatch`, `hpc/e4_planted.sbatch`, `hpc/e2_mip.sbatch`,
   `hpc/e3_hybrid.sbatch`, `hpc/e10_stability.sbatch` (any order; E1 and E4 first).
4. Monitor: `sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS`. Resubmit failed tasks with
   `sbatch --array=<ids> hpc/<script>`; sweeps skip runs that already finished.
5. Send back `tar czf results_$(date +%F).tgz results logs`.

| Script | Experiment | Array x CPUs | Wall time | Core-hours (max) |
|---|---|---|---|---|
| e1_gap.sbatch | E1 rounding gap, 13 sets x 3 tasks x 5 relaxations x 10 seeds | 64 x 1 | 4 h | 256 |
| e2_mip.sbatch | E2 cold MIP, 1 h, 65 circuits | 65 x 4 | 1 h 15 | 325 |
| e3_hybrid.sbatch | E3 gradient model -> warm MIP (+ local branching) | 65 x 4 | 2 h 30 | 650 |
| e4_planted.sbatch | E4 planted m-of-n, 90 configurations | 90 x 1 | 3 h | 270 |
| e10_stability.sbatch | E10 10 seeds x 10 CV folds | 128 x 1 | 6 h | 768 |

Notes
- Keep PyTorch at one thread per process (`--threads 1`): the models are tiny and extra threads
  thrash (20x slower next to a MIP process in our tests).
- The HiGHS log written by `--mip-log` ends with a "P-D integral" line: that is the E3 metric.
- `omegaps eval <task> --data f.dat --k K [--soft] --params model.json` recomputes the error of
  any exported model; e3_hybrid.sbatch stores it as `eval.json` next to each model.
