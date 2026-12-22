# Changes (December 2026): gradient backend, MIP warm starts, cluster scripts

## Rust (omegaps)
- `omegaps eval <task> --data f.dat --k K [--soft] --params model.json`: error of a given model.
- Every JSON report now has `on_params` (sorted Param NodeIds), reusable by `eval` and `--warm-start`.
- MIP: `--warm-start model.json` (complete feasible start: every auxiliary variable is computed by
  `Model::evaluate`), `--local-branching r` (Hamming ball around the start), `--mip-log file`
  (HiGHS log; its "P-D integral" line is the E3 metric).
- New property test: a radius-0 local-branching solve must return the warm start with its true error.

## Python (`relax/`, new)
- `omegaps_relax/tasks.py`: exact expected loss (closed forms, T3) for CL, RL, PDT, CC, BMF and
  alpha-gates (Poisson-binomial); discrete evaluators matching omegaps.
- `omegaps_relax/relax.py`: competing relaxations for E1 (naive propagation, Goedel, weighted
  threshold, straight-through).
- `omegaps_relax/train.py`: Adam on box or logit parameters, prototype initialisation, optional
  deterministic annealing and a two-phase hybrid; T1 rounding (asserts monotonicity); vectorised
  1-flip polish.
- `omegaps_relax/export.py`: omegaps NodeId layout, `omegaps eval` wrapper.
- `run_relax.py` (one run), `sweep.py` (resumable sharded grids e1, e1h, e10), `e4_planted.py`,
  `check_exactness.py` (E0), `convert_cp4im.py`.

## Data
- `data/cp4im/*.dat`: the 13 CP4IM sets from aia-uclouvain/pydl8.5, label moved to the last column.

## Cluster
- `hpc/`: setup, environment, and Slurm arrays for E1, E2, E3, E4, E10 (see hpc/README.md).

## Known open issues
- CP 2019 clustering objective has trivial optima (needs a minimum cluster size) before E7.
- Soft-gate thresholds are unary in the MIP (n-fold symmetry).
- The alpha-gate learner is slow and did not yet recover planted m-of-n targets (E4).
