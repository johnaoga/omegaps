//! Result types returned by solvers.
//!
//! See specs.md § Solver Output.

use crate::circuit::circuit::ParameterSet;
use std::time::Duration;

/// The output of a solver run.
#[derive(Debug, Clone)]
pub struct SolverResult {
    /// The best parameter assignment found.
    pub params: ParameterSet,
    /// The minimum error achieved.
    pub error: usize,
    /// Wall-clock time taken (optional).
    pub elapsed: Option<Duration>,
    /// For MIP: the optimality gap as a fraction in [0, 1] (0.0 = proven optimal,
    /// 1.0 = no bound). None for Greedy (always heuristic).
    pub mip_gap: Option<f64>,
    /// For MIP: the solver proved optimality (within its gap tolerance).
    pub proved_optimal: bool,
    /// The time limit was hit; `params` is the best solution found so far.
    pub timed_out: bool,
}

impl SolverResult {
    pub fn new(params: ParameterSet, error: usize) -> Self {
        Self {
            params,
            error,
            elapsed: None,
            mip_gap: None,
            proved_optimal: false,
            timed_out: false,
        }
    }

    pub fn with_elapsed(mut self, elapsed: Duration) -> Self {
        self.elapsed = Some(elapsed);
        self
    }

    pub fn with_mip_gap(mut self, gap: f64) -> Self {
        self.mip_gap = Some(gap);
        self
    }

    /// Elapsed time in whole milliseconds (0 if unknown).
    pub fn runtime_ms(&self) -> u64 {
        self.elapsed.map_or(0, |d| d.as_millis() as u64)
    }

    /// For MIP: proven optimal. For Greedy: converged (did not hit the time limit).
    pub fn is_optimal(&self) -> bool {
        match self.mip_gap {
            Some(gap) => self.proved_optimal || gap == 0.0,
            None => !self.timed_out, // Greedy reports convergence
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_solver_result_new() {
        let r = SolverResult::new(ParameterSet::new(), 5);
        assert_eq!(r.error, 5);
        assert!(r.elapsed.is_none());
        assert!(r.mip_gap.is_none());
    }

    #[test]
    fn test_solver_result_with_elapsed() {
        let r = SolverResult::new(ParameterSet::new(), 0).with_elapsed(Duration::from_secs(1));
        assert!(r.elapsed.is_some());
    }

    #[test]
    fn test_solver_result_greedy_is_optimal_by_convention() {
        let r = SolverResult::new(ParameterSet::new(), 0);
        assert!(r.is_optimal());
    }
}
