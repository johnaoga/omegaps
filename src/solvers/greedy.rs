//! Greedy parameter-learning solver (Algorithm 1 from the paper).
//!
//! See specs.md § Greedy Solver and CLAUDE.md § Phase 5.
//!
//! Algorithm 1:
//! ```text
//! W ← ∅  (or all-ones for CC/BMF)
//! minErr ← error(W, D)
//! loop:
//!   w* ← argmin_{i ∈ P \ W}  error(W ∪ {i}, D)
//!   if error(W ∪ {w*}) < minErr:
//!       W ← W ∪ {w*};  minErr ← error(W ∪ {w*}, D)
//!   else: break
//!   if P \ W = ∅ or minErr = 0: break
//! return W
//! ```
//!
//! Tie-breaking: lowest NodeId wins.
//!
//! With `start_all_on` (CC/BMF), W starts as the set of all params and a step *removes*
//! a param instead — equivalent to the paper's trick of inserting ¬ between params and
//! their uses. Either way, every param is flipped at most once.
//!
//! Each candidate flip is scored incrementally: all gates are kept as bitsets over the
//! examples and only the flipped param's ancestors are recomputed.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use crate::circuit::bitset::BitSet;
use crate::circuit::circuit::{Circuit, ParameterSet};
use crate::circuit::eval::{BitEvaluator, Overlay, TrainingSet};
use crate::circuit::node::{Node, NodeId, Threshold};
use crate::data::database::Database;
use crate::solvers::result::SolverResult;

/// Configuration for the Greedy solver.
#[derive(Debug, Clone)]
pub struct GreedyConfig {
    /// If true, start with ALL params set to 1 (for CC/BMF).
    /// If false, start with all params set to 0 (for CL/RL/PDT).
    pub start_all_on: bool,

    /// OR-root optimisation (paper p.9): when the root is a SelectableOr over dedicated
    /// Param nodes (concept selectors in CL, labels in RL/PDT), those params are not
    /// searched over; after every candidate step they are re-assigned directly, by
    /// adding the root input that most reduces the error until none does. When the
    /// root inputs are mutually exclusive (RL, PDT) this is the optimal (majority)
    /// labelling. Ignored when the root is not of that form.
    ///
    /// On by default: without it, opening a new concept in CL needs two simultaneous
    /// flips (its selector and one of its items), so Algorithm 1 gets stuck early.
    pub or_root_optimisation: bool,

    /// Stop after this much time and return the best solution so far.
    pub time_limit: Option<Duration>,

    /// Start every learned SoftGate threshold at α = 1 (its first unary threshold param on)
    /// instead of α = 0. With α = 0 a soft gate covers every example whatever its items, and
    /// with α = 1 but no item it covers none, so no single flip from the all-off start can
    /// open a useful soft pattern: Algorithm 1 stopped at the constant (majority) model.
    /// From α = 1, adding an item opens an OR pattern, and raising α tightens it towards an AND.
    /// Ignored when start_all_on is set and for circuits without soft gates.
    pub soft_alpha_one: bool,
}

impl Default for GreedyConfig {
    fn default() -> Self {
        Self {
            start_all_on: false,
            or_root_optimisation: true,
            time_limit: None,
            soft_alpha_one: true,
        }
    }
}

/// The root's selectable params and their inputs, for the OR-root optimisation.
struct RootSelection {
    params: Vec<NodeId>,
    inputs: Vec<NodeId>,
}

impl RootSelection {
    /// `Some` if the root is a SelectableOr whose params are distinct Param nodes used
    /// nowhere else.
    fn detect(circuit: &Circuit, parents: &[Vec<NodeId>]) -> Option<Self> {
        let root = circuit.root;
        let Node::SelectableOr { params, inputs } = &circuit.nodes[root] else {
            return None;
        };
        let mut seen = HashSet::new();
        for &p in params {
            if !circuit.nodes[p].is_param()
                || !seen.insert(p)
                || parents[p] != [root]
                || inputs.contains(&p)
            {
                return None;
            }
        }
        let mut pairs: Vec<(NodeId, NodeId)> =
            params.iter().copied().zip(inputs.iter().copied()).collect();
        pairs.sort_unstable();
        let (params, inputs) = pairs.into_iter().unzip();
        Some(Self { params, inputs })
    }

    /// Best selection for the current values of the root inputs, by forward selection
    /// (lowest NodeId wins ties). Returns the error and which params to turn on.
    fn choose(&self, ev: &BitEvaluator<'_>, overlay: &Overlay) -> (usize, Vec<bool>) {
        let ts = ev.training_set();
        let targets = ts.targets();
        let xs: Vec<_> = self.inputs.iter().map(|&x| ev.bits(x, overlay)).collect();
        let mut covered = BitSet::zeros(ts.n_examples());
        let mut err = targets.count_ones();
        let mut chosen = vec![false; xs.len()];
        loop {
            let mut best: Option<(usize, usize)> = None;
            for (j, x) in xs.iter().enumerate() {
                if chosen[j] {
                    continue;
                }
                let mut c = covered.clone();
                c.or_assign(x);
                let e = c.xor_count(targets);
                let better = match best {
                    None => true,
                    Some((_, be)) => e < be,
                };
                if e < err && better {
                    best = Some((j, e));
                }
            }
            let Some((j, e)) = best else { break };
            chosen[j] = true;
            covered.or_assign(&xs[j]);
            err = e;
        }
        (err, chosen)
    }

    /// Turn on exactly the chosen root params and refresh the root.
    fn apply(&self, ev: &mut BitEvaluator<'_>, chosen: &[bool], root: NodeId) {
        for (&p, &v) in self.params.iter().zip(chosen) {
            ev.set_param(p, v);
        }
        ev.recompute(&[root]);
    }
}

/// For each param, its ancestors in increasing NodeId order.
fn ancestor_lists(
    circuit: &Circuit,
    parents: &[Vec<NodeId>],
    params: &[NodeId],
) -> Vec<Vec<NodeId>> {
    let mut seen = vec![false; circuit.len()];
    params
        .iter()
        .map(|&p| {
            let mut out = Vec::new();
            let mut stack = vec![p];
            while let Some(u) = stack.pop() {
                for &q in &parents[u] {
                    if !seen[q] {
                        seen[q] = true;
                        out.push(q);
                        stack.push(q);
                    }
                }
            }
            for &q in &out {
                seen[q] = false;
            }
            out.sort_unstable();
            out
        })
        .collect()
}

/// Run the Greedy solver on the given circuit and database.
///
/// # Arguments
/// * `circuit` - The Boolean circuit whose parameters we are learning.
/// * `database` - The labelled dataset.
/// * `config`  - Solver configuration.
///
/// # Returns
/// A `SolverResult` with the best parameter assignment found and its error.
pub fn solve_greedy(circuit: &Circuit, database: &Database, config: &GreedyConfig) -> SolverResult {
    let start = Instant::now();
    let ts = TrainingSet::new(circuit.kind, database);
    let all_params = circuit.param_node_ids();
    let mut on = vec![false; circuit.len()];
    for &p in &all_params {
        on[p] = config.start_all_on;
    }
    if config.soft_alpha_one && !config.start_all_on {
        for node in &circuit.nodes {
            if let Node::SoftGate {
                threshold: Threshold::Learned(ts),
                ..
            } = node
            {
                if let Some(&t0) = ts.first() {
                    if circuit.nodes[t0].is_param() {
                        on[t0] = true;
                    }
                }
            }
        }
    }
    if ts.n_examples() == 0 {
        let params = ParameterSet::from_ids(all_params.into_iter().filter(|&p| on[p]));
        return SolverResult::new(params, 0).with_elapsed(start.elapsed());
    }

    let parents = circuit.parents();
    let selection = if config.or_root_optimisation {
        RootSelection::detect(circuit, &parents)
    } else {
        None
    };
    let fixed: HashSet<NodeId> = selection
        .iter()
        .flat_map(|s| s.params.iter().copied())
        .collect();
    let candidates: Vec<NodeId> = all_params
        .iter()
        .copied()
        .filter(|p| !fixed.contains(p))
        .collect();
    let ancestors = ancestor_lists(circuit, &parents, &candidates);
    let mut ev = BitEvaluator::from_on(circuit, &ts, on);

    let mut min_err = match &selection {
        Some(s) => {
            let (err, chosen) = s.choose(&ev, &Overlay::new());
            s.apply(&mut ev, &chosen, circuit.root);
            err
        }
        None => ev.error(&Overlay::new()),
    };

    let mut flipped = vec![false; candidates.len()];
    let mut timed_out = false;
    while min_err > 0 && flipped.iter().any(|&f| !f) {
        if config
            .time_limit
            .is_some_and(|limit| start.elapsed() >= limit)
        {
            timed_out = true;
            break;
        }
        // w* ← argmin over unflipped params (strict `<` keeps the lowest NodeId on ties).
        let mut best: Option<(usize, usize, Option<Vec<bool>>)> = None;
        for (ci, &p) in candidates.iter().enumerate() {
            if flipped[ci] {
                continue;
            }
            let (err, chosen) = ev.try_flip(p, &ancestors[ci], |ev, overlay| match &selection {
                Some(s) => {
                    let (e, chosen) = s.choose(ev, overlay);
                    (e, Some(chosen))
                }
                None => (ev.error(overlay), None),
            });
            let better = match &best {
                None => true,
                Some((_, best_err, _)) => err < *best_err,
            };
            if better {
                best = Some((ci, err, chosen));
            }
        }
        match best {
            Some((ci, err, chosen)) if err < min_err => {
                let p = candidates[ci];
                let v = !ev.is_on(p);
                ev.set_param(p, v);
                ev.recompute(&ancestors[ci]);
                if let (Some(s), Some(chosen)) = (&selection, chosen) {
                    s.apply(&mut ev, &chosen, circuit.root);
                }
                debug_assert_eq!(ev.error(&Overlay::new()), err);
                flipped[ci] = true;
                min_err = err;
            }
            _ => break,
        }
    }

    let mut result = SolverResult::new(ev.params(), min_err).with_elapsed(start.elapsed());
    result.timed_out = timed_out;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::circuit::CircuitBuilder;
    use crate::circuit::node::Node;
    use crate::data::database::{Database, LabeledTransaction};

    /// A simple circuit: OR(w0 AND x0, w1 AND x1) — SelectableOr with 2 params.
    fn two_pattern_selectable_or() -> Circuit {
        let mut b = CircuitBuilder::new();
        let p0 = b.add_node(Node::Param { param_id: 0 });
        let p1 = b.add_node(Node::Param { param_id: 1 });
        let i0 = b.add_node(Node::Input { item: 0 });
        let i1 = b.add_node(Node::Input { item: 1 });
        let sor = b.add_node(Node::SelectableOr {
            params: vec![p0, p1],
            inputs: vec![i0, i1],
        });
        b.build(sor)
    }

    /// Database: positive examples have item0=1, negative have item0=0.
    fn db_item0_positive() -> Database {
        Database {
            transactions: vec![
                LabeledTransaction {
                    items: vec![true, false],
                    label: Some(true),
                },
                LabeledTransaction {
                    items: vec![true, true],
                    label: Some(true),
                },
                LabeledTransaction {
                    items: vec![false, true],
                    label: Some(false),
                },
                LabeledTransaction {
                    items: vec![false, false],
                    label: Some(false),
                },
            ],
        }
    }

    /// Soft CL (one α-gate) on data where item 0 decides the label: from the all-off start
    /// (α = 0) no single flip helps; from α = 1 the greedy selects item 0 and reaches 0 errors.
    #[test]
    fn test_greedy_soft_cl_leaves_trivial_model() {
        let db = db_item0_positive();
        let c = crate::problems::concept_learning::build_soft_circuit(2, 1);
        let old = solve_greedy(
            &c,
            &db,
            &GreedyConfig {
                soft_alpha_one: false,
                ..GreedyConfig::default()
            },
        );
        let new = solve_greedy(&c, &db, &GreedyConfig::default());
        assert_eq!(old.error, 2, "all-off start keeps the constant model");
        assert_eq!(new.error, 0);
    }

    #[test]
    fn test_greedy_returns_result() {
        let c = two_pattern_selectable_or();
        let db = db_item0_positive();
        let res = solve_greedy(&c, &db, &GreedyConfig::default());
        // Just check it returns without panic
        let _ = res;
    }

    #[test]
    fn test_greedy_zero_error_on_separable_problem() {
        // Selecting p0 (which pairs with x0) should give 0 error
        let c = two_pattern_selectable_or();
        let db = db_item0_positive();
        let res = solve_greedy(&c, &db, &GreedyConfig::default());
        assert_eq!(res.error, 0, "greedy should find perfect separation");
    }

    #[test]
    fn test_greedy_selects_param_covering_positives() {
        let c = two_pattern_selectable_or();
        let db = db_item0_positive();
        let res = solve_greedy(&c, &db, &GreedyConfig::default());
        // p0 (NodeId 0) covers item0, which separates the classes
        assert!(
            res.params.contains(0),
            "param p0 (NodeId 0) should be selected"
        );
        assert!(
            !res.params.contains(1),
            "param p1 (NodeId 1) covers item1 — adds no value"
        );
    }

    #[test]
    fn test_greedy_starts_all_on_for_cc() {
        // With start_all_on=true, the initial parameter set has all params on.
        // The solver should still return a valid result.
        let c = two_pattern_selectable_or();
        let db = db_item0_positive();
        let config = GreedyConfig {
            start_all_on: true,
            ..Default::default()
        };
        let res = solve_greedy(&c, &db, &config);
        assert!(res.error <= 4, "error must be at most |D|");
    }

    #[test]
    fn test_greedy_tie_breaking_lowest_node_id_wins() {
        // Build a circuit where p0 and p1 are symmetric:
        // positive: item0=1 AND item1=1; negative: item0=0 AND item1=0
        // Both params give the same error reduction. Lowest NodeId (p0) wins.
        let c = two_pattern_selectable_or();
        let db = Database {
            transactions: vec![
                LabeledTransaction {
                    items: vec![true, true],
                    label: Some(true),
                },
                LabeledTransaction {
                    items: vec![false, false],
                    label: Some(false),
                },
            ],
        };
        let res = solve_greedy(&c, &db, &GreedyConfig::default());
        // Both give error 0; first tried is NodeId 0 (p0)
        assert!(
            res.params.contains(0),
            "tie broken by lowest NodeId — should select p0"
        );
    }

    #[test]
    fn test_greedy_stops_when_no_improvement() {
        // All transactions are positive and circuit is SelectableOr over 2 items.
        // Adding more params beyond the first useful one should not decrease error.
        let c = two_pattern_selectable_or();
        let db = Database {
            transactions: vec![
                LabeledTransaction {
                    items: vec![true, false],
                    label: Some(true),
                },
                LabeledTransaction {
                    items: vec![true, true],
                    label: Some(true),
                },
            ],
        };
        let res = solve_greedy(&c, &db, &GreedyConfig::default());
        // No negatives → error 0 with any single positive-covering param
        assert_eq!(res.error, 0);
    }

    use crate::circuit::eval::compute_error;
    use crate::data::loader::parse_dat_str;
    use crate::problems::{
        boolean_matrix_factorization, concept_learning, conceptual_clustering,
        pattern_decision_tree, rule_learning,
    };

    const D1: &str = "1 1 1 0 0 1\n0 1 1 0 1 1\n1 0 0 1 0 1\n1 1 0 1 0 1\n0 0 0 0 0 0\n1 1 1 1 1 0\n0 0 1 0 1 0\n";
    const D2: &str = "1 1 0 0 0\n1 1 0 0 0\n1 1 1 1 1\n0 0 1 1 1\n0 0 1 1 1\n";

    #[test]
    fn test_greedy_reported_error_matches_compute_error() {
        let db = parse_dat_str(D1, true).unwrap();
        for c in [
            concept_learning::build_circuit(5, 3),
            rule_learning::build_circuit(5, 3),
            pattern_decision_tree::build_circuit(5, 2),
        ] {
            let res = solve_greedy(&c, &db, &GreedyConfig::default());
            assert_eq!(res.error, compute_error(&c, &res.params, &db));
        }
    }

    #[test]
    fn test_greedy_rl_and_pdt_on_d1() {
        // t6 (all ones) is negative: any itemset covering a positive also covers it, so
        // RL needs a rule that singles t6 out; PDT can, via a negated test, reach 0.
        let db = parse_dat_str(D1, true).unwrap();
        let rl = solve_greedy(
            &rule_learning::build_circuit(5, 3),
            &db,
            &GreedyConfig::default(),
        );
        assert!(rl.error <= 1, "RL: {}", rl.error);
        let pdt = solve_greedy(
            &pattern_decision_tree::build_circuit(5, 2),
            &db,
            &GreedyConfig::default(),
        );
        assert!(pdt.error <= 1, "PDT: {}", pdt.error);
    }

    #[test]
    fn test_greedy_bmf_example_6() {
        let db = parse_dat_str(D2, false).unwrap();
        let c = boolean_matrix_factorization::build_circuit(5, 5, 2);
        let config = GreedyConfig {
            start_all_on: true,
            ..Default::default()
        };
        let res = solve_greedy(&c, &db, &config);
        assert!(res.error <= 2, "BMF k=2 on D2: {}", res.error);
        assert_eq!(res.error, compute_error(&c, &res.params, &db));
    }

    #[test]
    fn test_greedy_cc_improves_on_all_ones_start() {
        let db = parse_dat_str(D1, false).unwrap();
        let c = conceptual_clustering::build_circuit(db.num_items(), 2);
        let config = GreedyConfig {
            start_all_on: true,
            ..Default::default()
        };
        let start = compute_error(&c, &ParameterSet::from_ids(c.param_node_ids()), &db);
        let res = solve_greedy(&c, &db, &config);
        assert!(res.error < start, "start {} final {}", start, res.error);
        assert_eq!(res.error, compute_error(&c, &res.params, &db));
    }

    #[test]
    fn test_greedy_zero_time_limit_returns_start() {
        let db = parse_dat_str(D1, true).unwrap();
        let c = rule_learning::build_circuit(5, 2);
        let config = GreedyConfig {
            time_limit: Some(Duration::ZERO),
            ..Default::default()
        };
        let res = solve_greedy(&c, &db, &config);
        assert!(res.timed_out);
        assert!(!res.is_optimal());
    }

    #[test]
    fn test_greedy_empty_database() {
        let c = concept_learning::build_circuit(3, 2);
        let res = solve_greedy(&c, &Database::new(), &GreedyConfig::default());
        assert_eq!(res.error, 0);
        assert!(res.params.is_empty());
    }

    mod properties {
        use super::*;
        use crate::circuit::eval::testgen::random_circuit;
        use proptest::prelude::*;

        proptest! {
            /// The greedy never ends worse than its starting point, and reports the true error.
            #[test]
            fn proptest_greedy_never_increases_error(
                seed in any::<u64>(),
                m in 1usize..5,
                gates in 1usize..10,
                all_on in any::<bool>(),
                or_root in any::<bool>(),
                rows in proptest::collection::vec((proptest::collection::vec(any::<bool>(), 4), any::<bool>()), 1..10),
            ) {
                let c = random_circuit(seed, m, gates);
                let db = Database {
                    transactions: rows.iter()
                        .map(|(items, label)| LabeledTransaction { items: items[..m].to_vec(), label: Some(*label) })
                        .collect(),
                };
                let config = GreedyConfig { start_all_on: all_on, or_root_optimisation: or_root, time_limit: None, soft_alpha_one: true };
                let start = if all_on { ParameterSet::from_ids(c.param_node_ids()) } else { ParameterSet::new() };
                let res = solve_greedy(&c, &db, &config);
                prop_assert_eq!(res.error, compute_error(&c, &res.params, &db));
                if !or_root {
                    prop_assert!(res.error <= compute_error(&c, &start, &db));
                }
            }
        }
    }
}
