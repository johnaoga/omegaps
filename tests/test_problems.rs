//! Integration tests for problem circuit builders.
//!
//! Each test verifies that the circuit built by a problem module has the
//! correct structure (node counts, root type, etc.) and that it evaluates
//! correctly on hand-crafted examples.

use omegaps::circuit::circuit::ParameterSet;
use omegaps::circuit::eval::{compute_error, eval_circuit};
use omegaps::circuit::node::Node;
use omegaps::data::database::{Database, LabeledTransaction};
use omegaps::problems::{concept_learning, conceptual_clustering, rule_learning};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn db(rows: &[(&[bool], bool)]) -> Database {
    Database {
        transactions: rows
            .iter()
            .map(|(items, label)| LabeledTransaction {
                items: items.to_vec(),
                label: Some(*label),
            })
            .collect(),
    }
}

// ---------------------------------------------------------------------------
// Concept Learning
// ---------------------------------------------------------------------------

#[test]
fn test_cl_root_is_selectable_or() {
    let c = concept_learning::build_circuit(4, 3);
    assert!(matches!(c.nodes[c.root], Node::SelectableOr { .. }));
}

#[test]
fn test_cl_has_k_selectable_and_nodes() {
    let k = 3;
    let c = concept_learning::build_circuit(4, k);
    let count = c
        .nodes
        .iter()
        .filter(|n| matches!(n, Node::SelectableAnd { .. }))
        .count();
    assert_eq!(count, k);
}

#[test]
fn test_cl_param_count_is_k_times_m_plus_1() {
    let (m, k) = (5, 3);
    let c = concept_learning::build_circuit(m, k);
    assert_eq!(c.param_node_ids().len(), k * (m + 1));
}

/// Paper Example 2: D1, k=3, greedy finds error ≤ 1.
/// Here we just verify the circuit structure is correct for the problem dimensions.
#[test]
fn test_cl_d1_circuit_has_correct_dimensions() {
    // D1 has 5 items (after removing label column) and we use k=3
    let c = concept_learning::build_circuit(5, 3);
    assert_eq!(c.nodes.iter().filter(|n| n.is_input()).count(), 5);
    assert_eq!(
        c.nodes
            .iter()
            .filter(|n| matches!(n, Node::SelectableAnd { .. }))
            .count(),
        3
    );
}

#[test]
fn test_cl_all_params_on_requires_all_items() {
    // With all params on, every pattern requires every item (SelectableAnd semantics:
    // a param on means "this item is required"), and every pattern is selected.
    let c = concept_learning::build_circuit(3, 2);
    let all_on = ParameterSet::from_ids(c.param_node_ids());
    assert!(eval_circuit(&c, &all_on, &[true, true, true]));
    assert!(!eval_circuit(&c, &all_on, &[true, false, false]));
}

// ---------------------------------------------------------------------------
// Rule Learning
// ---------------------------------------------------------------------------

#[test]
fn test_rl_circuit_builds() {
    let _ = rule_learning::build_circuit(4, 2);
}

#[test]
fn test_rl_has_m_input_nodes() {
    let m = 5;
    let c = rule_learning::build_circuit(m, 2);
    assert_eq!(c.nodes.iter().filter(|n| n.is_input()).count(), m);
}

#[test]
fn test_rl_has_k_selectable_and_nodes() {
    let k = 3;
    let c = rule_learning::build_circuit(4, k);
    let count = c
        .nodes
        .iter()
        .filter(|n| matches!(n, Node::SelectableAnd { .. }))
        .count();
    assert_eq!(count, k);
}

// ---------------------------------------------------------------------------
// Conceptual Clustering
// ---------------------------------------------------------------------------

#[test]
fn test_cc_circuit_builds() {
    let _ = conceptual_clustering::build_circuit(4, 2);
}

#[test]
fn test_cc_circuit_has_k_selectable_and_nodes() {
    let k = 3;
    let c = conceptual_clustering::build_circuit(5, k);
    let count = c
        .nodes
        .iter()
        .filter(|n| matches!(n, Node::SelectableAnd { .. }))
        .count();
    assert_eq!(count, k);
}

/// For CC: a transaction covered by exactly 1 cluster → not an error.
#[test]
fn test_cc_error_metric_exactly_one_cluster() {
    // Build a 2-cluster CC circuit over 2 items
    let c = conceptual_clustering::build_circuit(2, 2);

    // With zero params, both (empty) clusters match every transaction → each is covered
    // twice → every transaction is an error, whatever its label.
    let unlabeled = Database {
        transactions: vec![
            LabeledTransaction {
                items: vec![true, false],
                label: None,
            },
            LabeledTransaction {
                items: vec![false, true],
                label: None,
            },
        ],
    };
    assert_eq!(compute_error(&c, &ParameterSet::new(), &unlabeled), 2);
    assert!(!eval_circuit(&c, &ParameterSet::new(), &[true, false]));

    // Cluster 1 = {item0}, cluster 2 = {item1}: each transaction is covered exactly once.
    let ands: Vec<usize> = (0..c.len())
        .filter(|&i| matches!(c.nodes[i], Node::SelectableAnd { .. }))
        .collect();
    let item_param = |and: usize, item: usize| match &c.nodes[and] {
        Node::SelectableAnd { params, .. } => params[item],
        _ => unreachable!(),
    };
    let ps = ParameterSet::from_ids([item_param(ands[0], 0), item_param(ands[1], 1)]);
    assert_eq!(compute_error(&c, &ps, &unlabeled), 0);
    assert_eq!(
        compute_error(&c, &ps, &db(&[(&[true, true], true)])),
        1,
        "covered twice"
    );
}
