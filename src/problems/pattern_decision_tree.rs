//! Pattern Decision Tree (PDT) circuit builder.
//!
//! Architecture: a binary tree of depth d where each internal node
//! is a SelectableAnd (the conjunctive pattern for that branch).
//!
//! See specs.md § Pattern Decision Tree.

use crate::circuit::circuit::{Circuit, CircuitBuilder};
use crate::circuit::node::Node;
use crate::dsl::builder::{input_layer, not_layer, or_selection_layer, pattern_layer};
use crate::dsl::layer::Layer;

/// Build the PDT circuit for `m` items and depth `d`.
///
/// A PDT of depth d has 2^d − 1 internal nodes and 2^d leaves.
/// Internal nodes are patterns stored in heap order (node `i` has children `2i+1`,
/// `2i+2`); a transaction goes left when the pattern matches and right otherwise.
/// Leaf `ℓ` (left to right) fires when its whole path is followed, and the root is a
/// SelectableOr over the leaves whose params are the leaf labels. Exactly one leaf
/// fires per transaction.
///
/// # Arguments
/// * `m` - Number of Boolean items in each transaction.
/// * `d` - Depth of the decision tree.
///
/// # Returns
/// A `Circuit` encoding the PDT learning problem.
pub fn build_circuit(m: usize, d: usize) -> Circuit {
    build(m, d, false)
}

/// PDT whose internal nodes are soft patterns (Section 7).
pub fn build_soft_circuit(m: usize, d: usize) -> Circuit {
    build(m, d, true)
}

/// Depth of the smallest complete tree with at least `k` internal nodes:
/// `d = ⌈log₂(k + 1)⌉`.
pub fn depth_for_k(k: usize) -> usize {
    let mut d = 0;
    while (1usize << d) - 1 < k {
        d += 1;
    }
    d
}

/// The path from the root to leaf `leaf` of a depth-`d` tree, as
/// `(internal node index, goes_left)` pairs.
pub fn leaf_path(d: usize, leaf: usize) -> Vec<(usize, bool)> {
    let mut node = 0;
    (0..d)
        .map(|level| {
            let right = (leaf >> (d - 1 - level)) & 1 == 1;
            let step = (node, !right);
            node = 2 * node + 1 + right as usize;
            step
        })
        .collect()
}

fn build(m: usize, d: usize, soft: bool) -> Circuit {
    let mut b = CircuitBuilder::new();
    let items = input_layer(&mut b, m);
    let tests = pattern_layer(&mut b, &items, (1 << d) - 1, soft);
    let negated = not_layer(&mut b, &tests);
    let leaves: Vec<_> = (0..1usize << d)
        .map(|leaf| {
            let children = leaf_path(d, leaf)
                .into_iter()
                .map(|(i, left)| if left { tests.get(i) } else { negated.get(i) })
                .collect();
            b.add_node(Node::And { children })
        })
        .collect();
    let out = or_selection_layer(&mut b, &Layer::new(leaves));
    b.build(out.get(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pdt_circuit_builds_without_panic() {
        let _ = build_circuit(4, 2);
    }

    #[test]
    fn test_depth_for_k() {
        assert_eq!(depth_for_k(1), 1);
        assert_eq!(depth_for_k(2), 2);
        assert_eq!(depth_for_k(3), 2);
        assert_eq!(depth_for_k(4), 3);
        assert_eq!(depth_for_k(7), 3);
    }

    #[test]
    fn test_leaf_paths() {
        assert_eq!(leaf_path(2, 0), vec![(0, true), (1, true)]);
        assert_eq!(leaf_path(2, 1), vec![(0, true), (1, false)]);
        assert_eq!(leaf_path(2, 2), vec![(0, false), (2, true)]);
        assert_eq!(leaf_path(2, 3), vec![(0, false), (2, false)]);
    }

    #[test]
    fn test_pdt_structure_counts() {
        use crate::circuit::node::Node;
        let (m, d) = (4, 2);
        let c = build_circuit(m, d);
        let tests = c
            .nodes
            .iter()
            .filter(|n| matches!(n, Node::SelectableAnd { .. }))
            .count();
        assert_eq!(tests, 3);
        // 3 tests × 4 items + 4 leaf labels
        assert_eq!(c.param_node_ids().len(), 3 * m + 4);
    }

    #[test]
    fn test_pdt_circuit_has_m_input_nodes() {
        let m = 4;
        let c = build_circuit(m, 2);
        let input_count = c.nodes.iter().filter(|n| n.is_input()).count();
        assert_eq!(input_count, m);
    }
}
