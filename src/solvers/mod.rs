pub mod greedy;
pub mod local_search;
pub mod mip;
pub mod result;

use crate::circuit::circuit::Circuit;
use crate::data::database::Database;
use crate::solvers::result::SolverResult;

/// A unified solver trait.  Both `GreedySolver` and `MipSolver` implement this.
pub trait Solver {
    type Config: Default;

    fn solve(
        &self,
        circuit: &Circuit,
        database: &Database,
        config: &Self::Config,
    ) -> anyhow::Result<SolverResult>;
}

/// Algorithm 1 (see [`greedy::solve_greedy`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct GreedySolver;

impl Solver for GreedySolver {
    type Config = greedy::GreedyConfig;

    fn solve(
        &self,
        circuit: &Circuit,
        database: &Database,
        config: &Self::Config,
    ) -> anyhow::Result<SolverResult> {
        Ok(greedy::solve_greedy(circuit, database, config))
    }
}

/// MIP back-end (see [`mip::solve_mip`]); fails unless built with `--features mip`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MipSolver;

impl Solver for MipSolver {
    type Config = mip::MipConfig;

    fn solve(
        &self,
        circuit: &Circuit,
        database: &Database,
        config: &Self::Config,
    ) -> anyhow::Result<SolverResult> {
        mip::solve_mip(circuit, database, config)
    }
}
