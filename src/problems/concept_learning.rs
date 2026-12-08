//! Concept Learning (CL) circuit builder.
//!
//! Architecture (from specs.md § Problem Encodings):
//! ```text
//! InputLayer(m)  →  AndSelectionLayer(k)  →  OrSelectionLayer
//! ```
//! Root = SelectableOr with k Param nodes (one per pattern).
//! Each SelectableAnd has m Param nodes (which items appear in pattern j).
//! Total params: k*m (item params) + k (selector params) = k*(m+1).
//!
//! See specs.md § Concept Learning.

use crate::circuit::circuit::{Circuit, CircuitBuilder};
use crate::dsl::builder::{input_layer, or_selection_layer, pattern_layer};

/// Build the Concept Learning circuit for `m` items and `k` patterns.
///
/// # Arguments
/// * `m` - Number of Boolean items in each transaction.
/// * `k` - Number of patterns (conjuncts) in the disjunction.
///
/// # Returns
/// A `Circuit` with the CL architecture. The root is the SelectableOr node.
pub fn build_circuit(m: usize, k: usize) -> Circuit {
    build(m, k, false)
}

/// Concept Learning with soft patterns (Section 7): each concept fires when at least
/// α of its selected items are present.
pub fn build_soft_circuit(m: usize, k: usize) -> Circuit {
    build(m, k, true)
}

fn build(m: usize, k: usize, soft: bool) -> Circuit {
    let mut b = CircuitBuilder::new();
    let items = input_layer(&mut b, m);
    let patterns = pattern_layer(&mut b, &items, k, soft);
    let out = or_selection_layer(&mut b, &patterns);
    b.build(out.get(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::node::Node;

    #[test]
    fn test_cl_circuit_root_is_selectable_or() {
        let c = build_circuit(4, 2);
        assert!(
            matches!(c.nodes[c.root], Node::SelectableOr { .. }),
            "root must be SelectableOr"
        );
    }

    #[test]
    fn test_cl_circuit_has_k_selectable_and_nodes() {
        let k = 3;
        let c = build_circuit(4, k);
        let and_count = c
            .nodes
            .iter()
            .filter(|n| matches!(n, Node::SelectableAnd { .. }))
            .count();
        assert_eq!(and_count, k, "should have exactly k SelectableAnd nodes");
    }

    #[test]
    fn test_cl_circuit_has_m_input_nodes() {
        let m = 5;
        let c = build_circuit(m, 2);
        let input_count = c.nodes.iter().filter(|n| n.is_input()).count();
        assert_eq!(input_count, m);
    }

    #[test]
    fn test_cl_circuit_param_count() {
        let (m, k) = (4, 2);
        let c = build_circuit(m, k);
        // k*m item params + k selector params = k*(m+1)
        let param_count = c.param_node_ids().len();
        assert_eq!(param_count, k * (m + 1), "k*(m+1) params expected");
    }
}
