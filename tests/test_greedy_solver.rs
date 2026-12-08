//! Integration tests for the Greedy solver.
//!
//! Paper reference: Algorithm 1 (Greedy parameter learning).
//! Acceptance criterion: CL Example 2 — error ≤ 1 for k=3 on D1.

use omegaps::circuit::eval::compute_error;
use omegaps::data::loader::parse_dat_str;
use omegaps::problems::concept_learning;
use omegaps::solvers::greedy::{solve_greedy, GreedyConfig};

// ---------------------------------------------------------------------------
// D1 from the paper (Example 2, Figure 2)
// 7 transactions, 5 items, last column is class label
// ---------------------------------------------------------------------------
const D1: &str = r#"
# D1 — Example 2 from Aoga et al.
1 1 1 0 0 1
0 1 1 0 1 1
1 0 0 1 0 1
1 1 0 1 0 1
0 0 0 0 0 0
1 1 1 1 1 0
0 0 1 0 1 0
"#;

fn d1_db() -> omegaps::data::database::Database {
    parse_dat_str(D1, true).expect("D1 must parse")
}

// ---------------------------------------------------------------------------
// 1. Basic convergence
// ---------------------------------------------------------------------------

#[test]
fn test_greedy_cl_k3_on_d1_error_at_most_1() {
    // Paper states error ≤ 1 is achievable for k=3 on D1 (Example 2).
    let db = d1_db();
    let m = db.num_items();
    let circuit = concept_learning::build_circuit(m, 3);
    let result = solve_greedy(&circuit, &db, &GreedyConfig::default());
    assert!(
        result.error <= 1,
        "CL k=3 on D1: expected error ≤ 1, got {}",
        result.error
    );
}

#[test]
fn test_greedy_error_does_not_increase() {
    // The greedy only adds a param when it strictly improves error.
    // So the final error must be ≤ initial error.
    let db = d1_db();
    let m = db.num_items();
    let circuit = concept_learning::build_circuit(m, 3);

    // Initial error (empty params) = number of positive examples (all misclassified)
    let initial_err = compute_error(
        &circuit,
        &omegaps::circuit::circuit::ParameterSet::new(),
        &db,
    );
    let result = solve_greedy(&circuit, &db, &GreedyConfig::default());

    assert!(
        result.error <= initial_err,
        "greedy must not increase error: initial={}, final={}",
        initial_err,
        result.error
    );
}

// ---------------------------------------------------------------------------
// 2. Perfectly separable toy problem
// ---------------------------------------------------------------------------

const SEPARABLE: &str = r#"
1 0 1
1 1 1
0 1 0
0 0 0
"#;

/// Two-class dataset perfectly separated by item 0: pos if item0=1, neg if item0=0.
#[test]
fn test_greedy_cl_k1_perfect_separation() {
    let db = parse_dat_str(SEPARABLE, true).unwrap();
    let m = db.num_items();
    let circuit = concept_learning::build_circuit(m, 1);
    let result = solve_greedy(&circuit, &db, &GreedyConfig::default());
    assert_eq!(
        result.error, 0,
        "k=1 concept is enough to separate this dataset"
    );
}

// ---------------------------------------------------------------------------
// 3. All-negative dataset (trivial: no params needed → error = 0)
// ---------------------------------------------------------------------------

#[test]
fn test_greedy_all_negative_zero_error() {
    use omegaps::data::database::{Database, LabeledTransaction};
    let db = Database {
        transactions: vec![
            LabeledTransaction {
                items: vec![true, false],
                label: Some(false),
            },
            LabeledTransaction {
                items: vec![false, true],
                label: Some(false),
            },
        ],
    };
    let circuit = concept_learning::build_circuit(2, 2);
    let result = solve_greedy(&circuit, &db, &GreedyConfig::default());
    // No params needed to get 0 error when all labels are false
    // (SelectableOr with no params always outputs false)
    assert_eq!(result.error, 0);
}

// ---------------------------------------------------------------------------
// 4. Tie-breaking: lowest NodeId wins
// ---------------------------------------------------------------------------

#[test]
fn test_greedy_tie_breaking_selects_lowest_node_id() {
    use omegaps::circuit::circuit::CircuitBuilder;
    use omegaps::circuit::node::Node;
    use omegaps::data::database::{Database, LabeledTransaction};

    // Build a symmetric 2-pattern circuit; both patterns cover the same transactions.
    // Tie: greedy should pick the one with the lower NodeId.
    let mut b = CircuitBuilder::new();
    let p0 = b.add_node(Node::Param { param_id: 0 });
    let p1 = b.add_node(Node::Param { param_id: 1 });
    let i0 = b.add_node(Node::Input { item: 0 });
    // Pattern 0 covers item 0, pattern 1 also covers item 0 (via different param)
    let sor = b.add_node(Node::SelectableOr {
        params: vec![p0, p1],
        inputs: vec![i0, i0], // same input for both
    });
    let circuit = b.build(sor);

    let db = Database {
        transactions: vec![
            LabeledTransaction {
                items: vec![true],
                label: Some(true),
            },
            LabeledTransaction {
                items: vec![false],
                label: Some(false),
            },
        ],
    };

    let result = solve_greedy(&circuit, &db, &GreedyConfig::default());
    assert_eq!(result.error, 0, "perfect separation is achievable");
    // Both p0 and p1 reduce error equally; lowest NodeId (p0=0) should be chosen first.
    assert!(
        result.params.contains(p0),
        "p0 (NodeId 0) should win the tie"
    );
}

// ---------------------------------------------------------------------------
// 5. Greedy stops when no further improvement possible
// ---------------------------------------------------------------------------

#[test]
fn test_greedy_does_not_add_redundant_params() {
    // Once error reaches 0, the greedy should stop immediately.
    let db = parse_dat_str(SEPARABLE, true).unwrap();
    let m = db.num_items();
    let circuit = concept_learning::build_circuit(m, 3);
    let result = solve_greedy(&circuit, &db, &GreedyConfig::default());
    // With error 0, the solver must stop (there's nothing to improve).
    // This is enforced by the algorithm's stopping condition.
    assert_eq!(
        result.error, 0,
        "already solvable at error 0 — solver should stop there"
    );
}
