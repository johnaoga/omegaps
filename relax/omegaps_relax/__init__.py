"""omegaps-relax: exact-expectation gradient backend for the omegaps circuit language.

The discrete parameters of a pattern-set circuit are relaxed to independent Bernoulli
probabilities; the training objective is the *exact* expected loss F(theta) = E[L(W)].
F is affine in every coordinate, so
  * T1: min over the box equals the discrete minimum, and sequential rounding never
        raises the loss (``rounding.round_t1``);
  * T2: a vertex is a KKT point iff it is a 1-flip local optimum (``rounding.polish``).

Modules
-------
data       CP4IM .dat loader and the omegaps stratified CV splits (SplitMix64, seed 42)
tasks      closed-form expected outputs (torch) and discrete evaluators (numpy) for
           CL, RL, PDT, CC (exactly-one, Lagrangian coverage), BMF; optional alpha-gates
relax      the competing relaxations used in E1 (naive propagation, Goedel min/max,
           weighted threshold with annealing, straight-through)
train      projected-Adam training of F, then T1 rounding and 1-flip polish
export     omegaps ParameterSet export (NodeIds) for cross-checking and MIP warm starts
"""

__version__ = "0.1.0"
