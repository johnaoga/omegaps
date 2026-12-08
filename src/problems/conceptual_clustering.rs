//! Conceptual Clustering (CC) circuit builder.
//!
//! Architecture: k SelectableAnd nodes (one cluster per pattern),
//! combined via an OR gate at the root.
//! Error metric: a transaction is "wrong" if it matches ≠ 1 cluster.
//! Greedy init: W = all params (all-ones start).
//!
//! See specs.md § Conceptual Clustering.

use crate::circuit::circuit::{Circuit, CircuitBuilder, CircuitKind};
use crate::circuit::node::Node;
use crate::dsl::builder::{input_layer, not_layer, pattern_layer};

/// Build the Conceptual Clustering circuit for `m` items and `k` clusters.
///
/// The k cluster descriptions are SelectableAnd patterns C₁..Cₖ. The root computes
/// "covered by exactly one cluster": `∨_j (C_j ∧ ∧_{i≠j} ¬C_i)`. The circuit has
/// [`CircuitKind::Clustering`], so every transaction has target 1 and the error is
/// the number of transactions covered by zero or by several clusters.
///
/// With all params on, every cluster requires every item and covers (almost) nothing;
/// this is the all-ones greedy start.
///
/// # Arguments
/// * `m` - Number of Boolean items in each transaction.
/// * `k` - Number of clusters.
///
/// # Returns
/// A `Circuit` encoding the CC learning problem.
pub fn build_circuit(m: usize, k: usize) -> Circuit {
    build(m, k, false)
}

/// Conceptual clustering with soft cluster descriptions (Section 7).
pub fn build_soft_circuit(m: usize, k: usize) -> Circuit {
    build(m, k, true)
}

fn build(m: usize, k: usize, soft: bool) -> Circuit {
    let mut b = CircuitBuilder::new();
    let items = input_layer(&mut b, m);
    let clusters = pattern_layer(&mut b, &items, k, soft);
    let negated = not_layer(&mut b, &clusters);
    let only: Vec<_> = (0..k)
        .map(|j| {
            let mut children = vec![clusters.get(j)];
            children.extend((0..k).filter(|&i| i != j).map(|i| negated.get(i)));
            b.add_node(Node::And { children })
        })
        .collect();
    let root = b.add_node(Node::Or { children: only });
    b.build_with_kind(root, CircuitKind::Clustering)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cc_circuit_builds_without_panic() {
        let _ = build_circuit(4, 3);
    }

    #[test]
    fn test_cc_error_counts_transactions_not_covered_exactly_once() {
        use crate::circuit::circuit::ParameterSet;
        use crate::circuit::eval::compute_error;
        use crate::circuit::node::Node;
        use crate::data::database::{Database, LabeledTransaction};

        // Clusters: C1 = {item0}, C2 = {item1}.
        let c = build_circuit(2, 2);
        let ands: Vec<_> = (0..c.len())
            .filter(|&i| matches!(c.nodes[i], Node::SelectableAnd { .. }))
            .collect();
        let Node::SelectableAnd { params: p1, .. } = &c.nodes[ands[0]] else {
            unreachable!()
        };
        let Node::SelectableAnd { params: p2, .. } = &c.nodes[ands[1]] else {
            unreachable!()
        };
        let ps = ParameterSet::from_ids([p1[0], p2[1]]);
        let tx = |items: Vec<bool>| LabeledTransaction { items, label: None };
        let db = Database {
            transactions: vec![
                tx(vec![true, false]),  // C1 only → ok
                tx(vec![false, true]),  // C2 only → ok
                tx(vec![true, true]),   // both → error
                tx(vec![false, false]), // none → error
            ],
        };
        assert_eq!(compute_error(&c, &ps, &db), 2);
    }

    #[test]
    fn test_cc_circuit_has_k_selectable_and_nodes() {
        let k = 3;
        let c = build_circuit(4, k);
        use crate::circuit::node::Node;
        let and_count = c
            .nodes
            .iter()
            .filter(|n| matches!(n, Node::SelectableAnd { .. }))
            .count();
        assert_eq!(and_count, k);
    }
}
