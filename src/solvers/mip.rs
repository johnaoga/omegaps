//! MIP (Mixed-Integer Programming) solver via HiGHS.
//! This module is feature-gated: compile with `--features mip` and install HiGHS.
//!
//! See specs.md § MIP Solver and CLAUDE.md § Phase 6.
//!
//! Gate linearisation constraints:
//!   AND(x₁..xₘ) → y:  y ≤ xᵢ ∀i;  y ≥ Σxᵢ−(m−1);  y ≥ 0
//!   OR(x₁..xₘ) → y:   y ≥ xᵢ ∀i;  y ≤ Σxᵢ;         y ≤ 1
//!   NOT(x) → y:        y = 1 − x
//!
//! One copy of the circuit is created per transaction; parameters are shared.
//!
//! Macro gates are expanded on the fly: ⊙ is an OR of `wᵢ ∧ vᵢ`, ⊗ is an AND of
//! `¬wᵢ ∨ vᵢ`, and the soft gate uses `uᵢ = wᵢ ∧ vᵢ` with the big-M pair
//! `Σuᵢ − α ≥ −A(1−y)` and `Σuᵢ − α ≤ (N+1)y − 1`. Since inputs are constants in each
//! copy, most literals simplify away; negations are free (a literal is `x` or `1 − x`).
//! The objective adds one continuous error variable per example.

use crate::circuit::circuit::Circuit;
use crate::data::database::Database;
use crate::solvers::result::SolverResult;

/// Abort before building a model with more (examples × nodes) than this: e.g. BMF on
/// Mush expands to ~1M examples and would exhaust memory.
pub const MAX_MODEL_SIZE: usize = 50_000_000;

/// Configuration for the MIP solver.
#[derive(Debug, Clone)]
pub struct MipConfig {
    /// Time limit in seconds (None = no limit).
    pub time_limit_secs: Option<f64>,
    /// MIP optimality gap tolerance (default 1e-4).
    pub gap_tolerance: f64,
    /// Number of solver threads (None = HiGHS default).
    pub threads: Option<u32>,
}

impl Default for MipConfig {
    fn default() -> Self {
        Self {
            time_limit_secs: None,
            gap_tolerance: 1e-4,
            threads: None,
        }
    }
}

#[cfg(feature = "mip")]
mod model {
    use std::collections::BTreeMap;

    use highs::{Col, RowProblem};

    /// A Boolean value inside the MIP: a constant, or a binary variable possibly negated.
    #[derive(Debug, Clone, Copy)]
    pub enum Lit {
        Const(bool),
        Var { var: usize, neg: bool },
    }

    impl Lit {
        pub fn negate(self) -> Lit {
            match self {
                Lit::Const(b) => Lit::Const(!b),
                Lit::Var { var, neg } => Lit::Var { var, neg: !neg },
            }
        }
    }

    /// `Σ coef·var + constant`.
    #[derive(Default)]
    pub struct Lin {
        terms: BTreeMap<usize, f64>,
        constant: f64,
    }

    impl Lin {
        pub fn add(&mut self, lit: Lit, coef: f64) -> &mut Self {
            match lit {
                Lit::Const(b) => {
                    if b {
                        self.constant += coef;
                    }
                }
                Lit::Var { var, neg } => {
                    if neg {
                        // coef·(1 − x)
                        self.constant += coef;
                        *self.terms.entry(var).or_insert(0.0) -= coef;
                    } else {
                        *self.terms.entry(var).or_insert(0.0) += coef;
                    }
                }
            }
            self
        }
    }

    pub struct Model {
        pub problem: RowProblem,
        cols: Vec<Col>,
    }

    impl Model {
        pub fn new() -> Self {
            Self {
                problem: RowProblem::new(),
                cols: Vec::new(),
            }
        }

        pub fn n_vars(&self) -> usize {
            self.cols.len()
        }

        pub fn binary(&mut self, cost: f64) -> usize {
            self.cols
                .push(self.problem.add_integer_column(cost, 0.0..=1.0));
            self.cols.len() - 1
        }

        pub fn continuous(&mut self, cost: f64) -> usize {
            self.cols.push(self.problem.add_column(cost, 0.0..=1.0));
            self.cols.len() - 1
        }

        fn row(&mut self, lin: &Lin, lo: Option<f64>, hi: Option<f64>) {
            let factors: Vec<(Col, f64)> = lin
                .terms
                .iter()
                .filter(|&(_, &c)| c != 0.0)
                .map(|(&v, &c)| (self.cols[v], c))
                .collect();
            let shift = lin.constant;
            match (lo, hi) {
                (Some(l), Some(h)) => self.problem.add_row((l - shift)..=(h - shift), &factors),
                (Some(l), None) => self.problem.add_row((l - shift).., &factors),
                (None, Some(h)) => self.problem.add_row(..=(h - shift), &factors),
                (None, None) => {}
            }
        }

        /// `lin ≥ lo`
        pub fn ge(&mut self, lin: &Lin, lo: f64) {
            self.row(lin, Some(lo), None);
        }

        /// `lin ≤ hi`
        pub fn le(&mut self, lin: &Lin, hi: f64) {
            self.row(lin, None, Some(hi));
        }

        /// `y = ∧ lits`: `y ≤ lᵢ`, `y ≥ Σlᵢ − (m−1)`.
        pub fn and(&mut self, lits: &[Lit]) -> Lit {
            let mut vars = Vec::new();
            for &l in lits {
                match l {
                    Lit::Const(false) => return Lit::Const(false),
                    Lit::Const(true) => {}
                    v => vars.push(v),
                }
            }
            match vars.len() {
                0 => Lit::Const(true),
                1 => vars[0],
                m => {
                    let y = Lit::Var {
                        var: self.binary(0.0),
                        neg: false,
                    };
                    let mut sum = Lin::default();
                    sum.add(y, 1.0);
                    for &l in &vars {
                        self.le(Lin::default().add(y, 1.0).add(l, -1.0), 0.0);
                        sum.add(l, -1.0);
                    }
                    self.ge(&sum, -(m as f64 - 1.0));
                    y
                }
            }
        }

        /// `y = ∨ lits`: `y ≥ lᵢ`, `y ≤ Σlᵢ`.
        pub fn or(&mut self, lits: &[Lit]) -> Lit {
            let negated: Vec<Lit> = lits.iter().map(|l| l.negate()).collect();
            self.and(&negated).negate()
        }

        /// `y = (Σ terms ≥ α)` with `N = terms.len()` and `α ∈ [0, max_alpha]`.
        pub fn at_least(&mut self, terms: &[Lit], alpha: &Lin, max_alpha: usize) -> Lit {
            let n = terms.len() as f64;
            let a = max_alpha as f64;
            let y = Lit::Var {
                var: self.binary(0.0),
                neg: false,
            };
            let mut diff = Lin::default();
            for &t in terms {
                diff.add(t, 1.0);
            }
            for (&v, &c) in &alpha.terms {
                *diff.terms.entry(v).or_insert(0.0) -= c;
            }
            diff.constant -= alpha.constant;
            // y = 1 ⇒ Σu − α ≥ 0
            diff.add(y, -a);
            self.ge(&diff, -a);
            diff.add(y, a);
            // y = 0 ⇒ Σu − α ≤ −1
            diff.add(y, -(n + 1.0));
            self.le(&diff, -1.0);
            y
        }
    }
}

/// Run the MIP solver on the given circuit and database.
///
/// Requires the `mip` feature and HiGHS to be installed.
///
/// # Errors
/// Returns an error if HiGHS is unavailable or model construction fails.
#[cfg(feature = "mip")]
pub fn solve_mip(
    circuit: &Circuit,
    database: &Database,
    config: &MipConfig,
) -> anyhow::Result<SolverResult> {
    use std::time::Instant;

    use highs::{HighsModelStatus, Sense};

    use crate::circuit::circuit::ParameterSet;
    use crate::circuit::eval::{compute_error, TrainingSet};
    use crate::circuit::node::{Node, Threshold};
    use model::{Lin, Lit, Model};

    let start = Instant::now();
    let ts = TrainingSet::new(circuit.kind, database);
    let n = ts.n_examples();
    if n == 0 {
        let mut r = SolverResult::new(ParameterSet::new(), 0)
            .with_elapsed(start.elapsed())
            .with_mip_gap(0.0);
        r.proved_optimal = true;
        return Ok(r);
    }
    let size = n.saturating_mul(circuit.len());
    if size > MAX_MODEL_SIZE {
        anyhow::bail!(
            "MIP model too large: {} examples × {} nodes exceeds {} (BMF expands every cell into an example); use the greedy solver",
            n, circuit.len(), MAX_MODEL_SIZE
        );
    }

    let mut model = Model::new();
    let mut param_var = vec![usize::MAX; circuit.len()];
    for p in circuit.param_node_ids() {
        param_var[p] = model.binary(0.0);
    }

    let mut lit = vec![Lit::Const(false); circuit.len()];
    for e in 0..n {
        for (id, node) in circuit.nodes.iter().enumerate() {
            let value = match node {
                Node::Input { item } => Lit::Const(ts.column(*item).get(e)),
                Node::Param { .. } => Lit::Var {
                    var: param_var[id],
                    neg: false,
                },
                Node::And { children } => {
                    let ls: Vec<Lit> = children.iter().map(|&c| lit[c]).collect();
                    model.and(&ls)
                }
                Node::Or { children } => {
                    let ls: Vec<Lit> = children.iter().map(|&c| lit[c]).collect();
                    model.or(&ls)
                }
                Node::Not { child } => lit[*child].negate(),
                Node::SelectableOr { params, inputs } => {
                    let terms: Vec<Lit> = params
                        .iter()
                        .zip(inputs)
                        .map(|(&p, &x)| model.and(&[lit[p], lit[x]]))
                        .collect();
                    model.or(&terms)
                }
                Node::SelectableAnd { params, inputs } => {
                    let terms: Vec<Lit> = params
                        .iter()
                        .zip(inputs)
                        .map(|(&p, &x)| model.or(&[lit[p].negate(), lit[x]]))
                        .collect();
                    model.and(&terms)
                }
                Node::SoftGate {
                    params,
                    inputs,
                    threshold,
                } => {
                    let terms: Vec<Lit> = params
                        .iter()
                        .zip(inputs)
                        .map(|(&p, &x)| model.and(&[lit[p], lit[x]]))
                        .collect();
                    let mut alpha = Lin::default();
                    let max_alpha = match threshold {
                        Threshold::Fixed(a) => {
                            alpha.add(Lit::Const(true), *a as f64);
                            *a
                        }
                        Threshold::Learned(tps) => {
                            for &t in tps {
                                alpha.add(lit[t], 1.0);
                            }
                            tps.len()
                        }
                    };
                    let all_const = terms.iter().all(|t| matches!(t, Lit::Const(_)))
                        && matches!(threshold, Threshold::Fixed(_));
                    if all_const {
                        let sum = terms
                            .iter()
                            .filter(|t| matches!(t, Lit::Const(true)))
                            .count();
                        Lit::Const(sum >= max_alpha)
                    } else {
                        model.at_least(&terms, &alpha, max_alpha)
                    }
                }
            };
            lit[id] = value;
        }
        // Error of this example: z ≥ |root − target|.
        let root = lit[circuit.root];
        let target = ts.targets().get(e);
        if !matches!(root, Lit::Const(_)) {
            let z = Lit::Var {
                var: model.continuous(1.0),
                neg: false,
            };
            let wrong = if target { root.negate() } else { root };
            model.ge(Lin::default().add(z, 1.0).add(wrong, -1.0), 0.0);
        }
    }

    let n_vars = model.n_vars();
    let mut highs_model = model.problem.optimise(Sense::Minimise);
    highs_model.make_quiet();
    if let Some(t) = config.time_limit_secs {
        highs_model.set_option("time_limit", t);
    }
    highs_model.set_option("mip_rel_gap", config.gap_tolerance);
    if let Some(threads) = config.threads {
        highs_model.set_option("threads", threads as i32);
    }
    let solved = highs_model.solve();
    let status = solved.status();
    if matches!(status, HighsModelStatus::Infeasible) {
        anyhow::bail!("MIP model is infeasible (this indicates a linearisation bug)");
    }
    let solution = solved.get_solution();
    let columns = solution.columns();
    if columns.len() != n_vars {
        anyhow::bail!(
            "MIP solver found no solution within the time limit (status {:?})",
            status
        );
    }
    let params = ParameterSet::from_ids(
        circuit
            .param_node_ids()
            .into_iter()
            .filter(|&p| columns[param_var[p]] > 0.5),
    );
    let error = compute_error(circuit, &params, database);
    let proved_optimal = matches!(status, HighsModelStatus::Optimal);
    let raw_gap = solved.mip_gap();
    let gap = if error == 0 || (proved_optimal && !raw_gap.is_finite()) {
        0.0
    } else if raw_gap.is_finite() {
        raw_gap.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let mut result = SolverResult::new(params, error)
        .with_elapsed(start.elapsed())
        .with_mip_gap(gap);
    result.proved_optimal = proved_optimal;
    result.timed_out = !proved_optimal;
    Ok(result)
}

/// Stub available without the `mip` feature.
#[cfg(not(feature = "mip"))]
pub fn solve_mip(
    _circuit: &Circuit,
    _database: &Database,
    _config: &MipConfig,
) -> anyhow::Result<SolverResult> {
    anyhow::bail!("MIP solver requires the `mip` feature: cargo build --features mip. Also install HiGHS: https://highs.dev")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(not(feature = "mip"))]
    fn test_mip_errors_without_feature() {
        use crate::circuit::circuit::CircuitBuilder;
        use crate::circuit::node::Node;
        use crate::data::database::{Database, LabeledTransaction};

        let mut b = CircuitBuilder::new();
        let i0 = b.add_node(Node::Input { item: 0 });
        let c = b.build(i0);
        let db = Database {
            transactions: vec![LabeledTransaction {
                items: vec![true],
                label: Some(true),
            }],
        };
        let res = solve_mip(&c, &db, &MipConfig::default());
        assert!(res.is_err(), "should return error without mip feature");
    }

    #[cfg(feature = "mip")]
    mod with_highs {
        use super::*;
        use crate::circuit::circuit::ParameterSet;
        use crate::circuit::eval::compute_error;
        use crate::circuit::eval::testgen::random_circuit;
        use crate::data::database::LabeledTransaction;
        use crate::data::loader::parse_dat_str;
        use crate::problems::{boolean_matrix_factorization, conceptual_clustering, Problem};
        use proptest::prelude::*;

        /// Minimum error over all 2^|W| parameter assignments.
        fn brute_force(c: &Circuit, db: &Database) -> usize {
            let ps = c.param_node_ids();
            (0u64..1 << ps.len())
                .map(|mask| {
                    let on = ParameterSet::from_ids(
                        (0..ps.len()).filter(|i| mask >> i & 1 == 1).map(|i| ps[i]),
                    );
                    compute_error(c, &on, db)
                })
                .min()
                .unwrap()
        }

        #[test]
        fn test_mip_matches_brute_force_on_every_problem() {
            let d1 = parse_dat_str("1 1 0 1\n0 1 1 1\n1 0 0 0\n1 1 1 0\n0 0 1 0\n", true).unwrap();
            for problem in [
                Problem::ConceptLearning,
                Problem::RuleLearning,
                Problem::PatternDecisionTree,
            ] {
                for soft in [false, true] {
                    let c = problem.build_circuit(&d1, 1, soft).unwrap();
                    let res = solve_mip(&c, &d1, &MipConfig::default()).unwrap();
                    assert_eq!(res.error, brute_force(&c, &d1), "{} soft={}", problem, soft);
                    assert!(res.proved_optimal);
                }
            }
            let unlabeled = parse_dat_str("1 1 0\n0 1 1\n1 0 0\n", false).unwrap();
            let cc = conceptual_clustering::build_circuit(3, 2);
            let res = solve_mip(&cc, &unlabeled, &MipConfig::default()).unwrap();
            assert_eq!(res.error, brute_force(&cc, &unlabeled), "cc");
            let bmf = boolean_matrix_factorization::build_circuit(3, 3, 1);
            let res = solve_mip(&bmf, &unlabeled, &MipConfig::default()).unwrap();
            assert_eq!(res.error, brute_force(&bmf, &unlabeled), "bmf");
        }

        #[test]
        fn test_mip_bmf_example_6() {
            let d2 = parse_dat_str(
                "1 1 0 0 0\n1 1 0 0 0\n1 1 1 1 1\n0 0 1 1 1\n0 0 1 1 1\n",
                false,
            )
            .unwrap();
            let c = boolean_matrix_factorization::build_circuit(5, 5, 2);
            let res = solve_mip(&c, &d2, &MipConfig::default()).unwrap();
            assert_eq!(res.error, 0);
        }

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(64))]

            /// The linearisation of every gate type (incl. soft gates with learned α) is exact:
            /// the MIP optimum equals the brute-force optimum.
            #[test]
            fn proptest_mip_is_exact_on_small_circuits(
                seed in any::<u64>(),
                m in 1usize..4,
                gates in 1usize..6,
                rows in proptest::collection::vec((proptest::collection::vec(any::<bool>(), 3), any::<bool>()), 1..8),
            ) {
                let c = random_circuit(seed, m, gates);
                prop_assume!(c.param_node_ids().len() <= 12);
                let db = Database {
                    transactions: rows.iter()
                        .map(|(items, label)| LabeledTransaction { items: items[..m].to_vec(), label: Some(*label) })
                        .collect(),
                };
                let res = solve_mip(&c, &db, &MipConfig::default()).unwrap();
                prop_assert_eq!(res.error, brute_force(&c, &db));
                prop_assert_eq!(res.error, compute_error(&c, &res.params, &db));
            }
        }
    }
}
