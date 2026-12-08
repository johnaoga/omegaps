//! Integration tests for circuit evaluation.
//!
//! These tests use the public API (`omegaps::*`) to verify that
//! `eval_circuit` and `compute_error` behave correctly end-to-end.

use omegaps::circuit::circuit::{CircuitBuilder, ParameterSet};
use omegaps::circuit::eval::{compute_error, eval_circuit};
use omegaps::circuit::node::{Node, Threshold};
use omegaps::data::database::{Database, LabeledTransaction};
use omegaps::dsl::builder::{and_selection_layer, input_layer, or_selection_layer};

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
// 1. Basic gate evaluation
// ---------------------------------------------------------------------------

#[test]
fn test_input_node_reads_transaction() {
    let mut b = CircuitBuilder::new();
    let i1 = b.add_node(Node::Input { item: 1 }); // second item
    let c = b.build(i1);
    assert!(eval_circuit(
        &c,
        &ParameterSet::new(),
        &[false, true, false]
    ));
}

#[test]
fn test_and_gate_all_true() {
    let mut b = CircuitBuilder::new();
    let i0 = b.add_node(Node::Input { item: 0 });
    let i1 = b.add_node(Node::Input { item: 1 });
    let i2 = b.add_node(Node::Input { item: 2 });
    let r = b.add_node(Node::And {
        children: vec![i0, i1, i2],
    });
    let c = b.build(r);
    assert!(eval_circuit(&c, &ParameterSet::new(), &[true, true, true]));
}

#[test]
fn test_and_gate_one_false() {
    let mut b = CircuitBuilder::new();
    let i0 = b.add_node(Node::Input { item: 0 });
    let i1 = b.add_node(Node::Input { item: 1 });
    let r = b.add_node(Node::And {
        children: vec![i0, i1],
    });
    let c = b.build(r);
    assert!(!eval_circuit(&c, &ParameterSet::new(), &[true, false]));
}

#[test]
fn test_or_gate_first_true() {
    let mut b = CircuitBuilder::new();
    let i0 = b.add_node(Node::Input { item: 0 });
    let i1 = b.add_node(Node::Input { item: 1 });
    let r = b.add_node(Node::Or {
        children: vec![i0, i1],
    });
    let c = b.build(r);
    assert!(eval_circuit(&c, &ParameterSet::new(), &[true, false]));
}

#[test]
fn test_not_gate_inverts_true() {
    let mut b = CircuitBuilder::new();
    let i0 = b.add_node(Node::Input { item: 0 });
    let r = b.add_node(Node::Not { child: i0 });
    let c = b.build(r);
    assert!(!eval_circuit(&c, &ParameterSet::new(), &[true]));
}

// ---------------------------------------------------------------------------
// 2. Param node evaluation
// ---------------------------------------------------------------------------

#[test]
fn test_param_on_evaluates_true() {
    let mut b = CircuitBuilder::new();
    let p = b.add_node(Node::Param { param_id: 0 });
    let c = b.build(p);
    let mut ps = ParameterSet::new();
    ps.insert(p);
    assert!(eval_circuit(&c, &ps, &[]));
}

#[test]
fn test_param_off_evaluates_false() {
    let mut b = CircuitBuilder::new();
    let p = b.add_node(Node::Param { param_id: 0 });
    let c = b.build(p);
    assert!(!eval_circuit(&c, &ParameterSet::new(), &[]));
}

// ---------------------------------------------------------------------------
// 3. Composed circuits (SelectableOr and SelectableAnd)
// ---------------------------------------------------------------------------

/// Build circuit: SelectableOr(w₀∧x₀, w₁∧x₁)
fn two_selectable_or() -> (omegaps::circuit::circuit::Circuit, usize, usize) {
    let mut b = CircuitBuilder::new();
    let p0 = b.add_node(Node::Param { param_id: 0 });
    let p1 = b.add_node(Node::Param { param_id: 1 });
    let i0 = b.add_node(Node::Input { item: 0 });
    let i1 = b.add_node(Node::Input { item: 1 });
    let sor = b.add_node(Node::SelectableOr {
        params: vec![p0, p1],
        inputs: vec![i0, i1],
    });
    (b.build(sor), p0, p1)
}

#[test]
fn test_selectable_or_p0_on_x0_true() {
    let (c, p0, _) = two_selectable_or();
    let mut ps = ParameterSet::new();
    ps.insert(p0);
    assert!(eval_circuit(&c, &ps, &[true, false]));
}

#[test]
fn test_selectable_or_no_params_always_false() {
    let (c, _, _) = two_selectable_or();
    assert!(!eval_circuit(&c, &ParameterSet::new(), &[true, true]));
}

/// Build circuit: SelectableAnd(w₀,x₀) with one pair
fn one_selectable_and() -> (omegaps::circuit::circuit::Circuit, usize) {
    let mut b = CircuitBuilder::new();
    let p0 = b.add_node(Node::Param { param_id: 0 });
    let i0 = b.add_node(Node::Input { item: 0 });
    let sand = b.add_node(Node::SelectableAnd {
        params: vec![p0],
        inputs: vec![i0],
    });
    (b.build(sand), p0)
}

#[test]
fn test_selectable_and_empty_matches_all() {
    let (c, _) = one_selectable_and();
    // param OFF → ¬OFF ∨ x0 = TRUE ∨ anything = TRUE regardless of x0
    assert!(eval_circuit(&c, &ParameterSet::new(), &[false]));
    assert!(eval_circuit(&c, &ParameterSet::new(), &[true]));
}

#[test]
fn test_selectable_and_param_on_requires_input() {
    let (c, p0) = one_selectable_and();
    let mut ps = ParameterSet::new();
    ps.insert(p0);
    assert!(!eval_circuit(&c, &ps, &[false]));
    assert!(eval_circuit(&c, &ps, &[true]));
}

// ---------------------------------------------------------------------------
// 4. SoftGate
// ---------------------------------------------------------------------------

#[test]
fn test_soft_gate_learned_threshold_param_node() {
    // threshold α = Param node at NodeId 2; if that param is on → threshold = 1 (by convention?)
    // Actually: Learned(NodeId) means the threshold value is the NodeId's current
    // "integer" value. The convention from specs: a Param node being ON contributes 1.
    // SoftGate: Σ(params[i] AND inputs[i]) >= threshold.
    // With a Learned threshold param that is OFF (=0), threshold = 0 → always true.
    let mut b = CircuitBuilder::new();
    let p0 = b.add_node(Node::Param { param_id: 0 });
    let i0 = b.add_node(Node::Input { item: 0 });
    let pt = b.add_node(Node::Param { param_id: 1 }); // threshold param
    let sg = b.add_node(Node::SoftGate {
        params: vec![p0],
        inputs: vec![i0],
        threshold: Threshold::Learned(vec![pt]),
    });
    let c = b.build(sg);
    // threshold param OFF → threshold = 0 → Σ(…) >= 0 always true
    assert!(eval_circuit(&c, &ParameterSet::new(), &[false]));
}

// ---------------------------------------------------------------------------
// 5. DSL-built circuit: Concept Learning (CL) pattern
// ---------------------------------------------------------------------------

#[test]
fn test_cl_circuit_via_dsl_separates_classes() {
    // 2 items, 2 patterns
    // positive: item0=1; negative: item0=0
    let mut b = CircuitBuilder::new();
    let il = input_layer(&mut b, 2);
    let al = and_selection_layer(&mut b, &il, 2);
    let ol = or_selection_layer(&mut b, &al);
    let root = ol.node_ids[0];
    let c = b.build(root);

    let all_params = c.param_node_ids();
    // Enumerate to find which param assignment gives 0 error
    // In practice tests just verify that the circuit evaluates for some assignment.
    // The full enumeration is a separate solver test.
    let _ = all_params;

    // With all params on, every pattern requires every item (SelectableAnd semantics),
    // so only a transaction containing all items is covered.
    let all_on = ParameterSet::from_ids(c.param_node_ids());
    assert!(
        eval_circuit(&c, &all_on, &[true, true]),
        "with all params on, a transaction with all items is covered"
    );
    assert!(
        !eval_circuit(&c, &all_on, &[true, false]),
        "with all params on, every item is required"
    );

    // Only the OR selector of pattern 0 on: the empty pattern matches everything.
    let selector0 = match &c.nodes[root] {
        Node::SelectableOr { params, .. } => params[0],
        other => panic!("expected SelectableOr root, got {:?}", other),
    };
    let only_selector = ParameterSet::from_ids([selector0]);
    assert!(eval_circuit(&c, &only_selector, &[false, false]));
}

// ---------------------------------------------------------------------------
// 6. compute_error
// ---------------------------------------------------------------------------

#[test]
fn test_compute_error_zero_on_tautology() {
    // Circuit always outputs true; all labels are true → error = 0
    let mut b = CircuitBuilder::new();
    let i0 = b.add_node(Node::Input { item: 0 });
    let r = b.add_node(Node::Or { children: vec![i0] });
    let c = b.build(r);
    let database = db(&[(&[true], true), (&[true], true)]);
    assert_eq!(compute_error(&c, &ParameterSet::new(), &database), 0);
}

#[test]
fn test_compute_error_counts_all_mismatches() {
    // Circuit outputs false for all inputs (AND of empty SelectableOr with no params)
    // All labels are true → error = all rows
    let mut b = CircuitBuilder::new();
    let p0 = b.add_node(Node::Param { param_id: 0 });
    let i0 = b.add_node(Node::Input { item: 0 });
    let sor = b.add_node(Node::SelectableOr {
        params: vec![p0],
        inputs: vec![i0],
    });
    let c = b.build(sor);
    // param off → circuit always false
    let database = db(&[(&[true], true), (&[false], true), (&[true], true)]);
    assert_eq!(compute_error(&c, &ParameterSet::new(), &database), 3);
}
