//! DSL layer macros that build standard circuit patterns.
//!
//! Each macro takes a `CircuitBuilder` and an optional previous `Layer` and
//! adds a new layer of nodes, returning the resulting `Layer`.
//!
//! See specs.md § DSL Layer Macros and CLAUDE.md § Phase 3.

use crate::circuit::circuit::CircuitBuilder;
use crate::circuit::node::{Node, NodeId, Threshold};
use crate::dsl::layer::Layer;

/// Create `m` Input nodes (one per item in a transaction).
///
/// Returns a Layer of `m` NodeIds.
/// No builder needed — Input nodes have no children.
pub fn input_layer(builder: &mut CircuitBuilder, m: usize) -> Layer {
    Layer::new(
        (0..m)
            .map(|item| builder.add_node(Node::Input { item }))
            .collect(),
    )
}

/// `n` fresh Param nodes.
fn fresh_params(builder: &mut CircuitBuilder, n: usize) -> Vec<NodeId> {
    (0..n).map(|_| builder.add_param()).collect()
}

/// Create `k` SelectableAnd nodes, one per desired pattern.
///
/// Each SelectableAnd node gets its own `len(input)` fresh Param nodes (param `i` on
/// means "input `i` is required") and takes the `input` Layer as data edges.
/// Nodes are added pattern by pattern: the params of pattern `j`, then its gate.
///
/// Returns a Layer of `k` NodeIds (the SelectableAnd nodes); `k * len(input)` Param
/// nodes are created in total.
pub fn and_selection_layer(builder: &mut CircuitBuilder, input: &Layer, k: usize) -> Layer {
    let nodes = (0..k)
        .map(|_| {
            let params = fresh_params(builder, input.len());
            builder.add_node(Node::SelectableAnd {
                params,
                inputs: input.node_ids.clone(),
            })
        })
        .collect();
    Layer::new(nodes)
}

/// Create one Not node per node in the input Layer.
///
/// Returns a Layer of Not nodes, same length as input.
pub fn not_layer(builder: &mut CircuitBuilder, input: &Layer) -> Layer {
    Layer::new(
        input
            .node_ids
            .iter()
            .map(|&child| builder.add_node(Node::Not { child }))
            .collect(),
    )
}

/// Create a single SelectableOr node over the entire input Layer.
///
/// One Param node is created per input node (the "which pattern contributes" param).
/// Returns a Layer containing the single SelectableOr NodeId.
pub fn or_selection_layer(builder: &mut CircuitBuilder, input: &Layer) -> Layer {
    let params = fresh_params(builder, input.len());
    let id = builder.add_node(Node::SelectableOr {
        params,
        inputs: input.node_ids.clone(),
    });
    Layer::new(vec![id])
}

/// Create `k` SoftGate nodes, one per soft rule.
///
/// Each SoftGate gets:
/// - `inputs`: the NodeIds from the input Layer.
/// - `params`: len(input) fresh Param nodes (which inputs are selected).
/// - `threshold`: `Learned` with len(input) fresh Param nodes, α = number of them on
///   (unary encoding, so α ranges over 0..=len(input)).
///
/// Returns a Layer of `k` NodeIds (the SoftGate nodes).
pub fn soft_layer(builder: &mut CircuitBuilder, input: &Layer, k: usize) -> Layer {
    let nodes = (0..k)
        .map(|_| {
            let params = fresh_params(builder, input.len());
            let alpha = fresh_params(builder, input.len());
            builder.add_node(Node::SoftGate {
                params,
                inputs: input.node_ids.clone(),
                threshold: Threshold::Learned(alpha),
            })
        })
        .collect();
    Layer::new(nodes)
}

/// `k` pattern nodes over `input`: SelectableAnd itemsets, or soft gates when `soft`.
pub fn pattern_layer(builder: &mut CircuitBuilder, input: &Layer, k: usize, soft: bool) -> Layer {
    if soft {
        soft_layer(builder, input, k)
    } else {
        and_selection_layer(builder, input, k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::node::Node;

    fn input_len() -> usize {
        3
    }

    fn get_input_layer(builder: &mut CircuitBuilder) -> Layer {
        input_layer(builder, input_len())
    }

    // -----------------------------------------------------------------------
    // input_layer
    // -----------------------------------------------------------------------
    #[test]
    fn test_input_layer_has_correct_size() {
        let mut b = CircuitBuilder::new();
        let l = input_layer(&mut b, 4);
        assert_eq!(l.len(), 4);
    }

    #[test]
    fn test_input_layer_nodes_are_input_type() {
        let mut b = CircuitBuilder::new();
        let l = input_layer(&mut b, 3);
        let c = b.build(*l.node_ids.last().unwrap());
        for id in &l.node_ids {
            assert!(c.nodes[*id].is_input(), "expected Input node at id {}", id);
        }
    }

    #[test]
    fn test_input_layer_items_are_sequential() {
        let mut b = CircuitBuilder::new();
        let l = input_layer(&mut b, 3);
        let c = b.build(*l.node_ids.last().unwrap());
        for (expected_item, id) in l.node_ids.iter().enumerate() {
            match &c.nodes[*id] {
                Node::Input { item } => assert_eq!(*item, expected_item),
                other => panic!("expected Input node, got {:?}", other),
            }
        }
    }

    // -----------------------------------------------------------------------
    // and_selection_layer
    // -----------------------------------------------------------------------
    #[test]
    fn test_and_selection_layer_returns_k_nodes() {
        let mut b = CircuitBuilder::new();
        let il = get_input_layer(&mut b);
        let al = and_selection_layer(&mut b, &il, 2);
        assert_eq!(al.len(), 2, "k=2 → 2 SelectableAnd nodes");
    }

    #[test]
    fn test_and_selection_layer_creates_param_nodes() {
        let mut b = CircuitBuilder::new();
        let il = get_input_layer(&mut b);
        // Before the layer: 3 input nodes
        let _ = and_selection_layer(&mut b, &il, 2);
        let c = b.build(5); // just any valid root
                            // Should have 3 input + 3*2 params + 2 SelectableAnd = 11 nodes
        let param_count = c.param_node_ids().len();
        assert_eq!(param_count, input_len() * 2, "k*m Param nodes created");
    }

    // -----------------------------------------------------------------------
    // not_layer
    // -----------------------------------------------------------------------
    #[test]
    fn test_not_layer_same_size_as_input() {
        let mut b = CircuitBuilder::new();
        let il = get_input_layer(&mut b);
        let nl = not_layer(&mut b, &il);
        assert_eq!(nl.len(), il.len());
    }

    #[test]
    fn test_not_layer_nodes_are_not_type() {
        let mut b = CircuitBuilder::new();
        let il = get_input_layer(&mut b);
        let nl = not_layer(&mut b, &il);
        let c = b.build(*nl.node_ids.last().unwrap());
        for id in &nl.node_ids {
            assert!(
                matches!(c.nodes[*id], Node::Not { .. }),
                "expected Not at {}",
                id
            );
        }
    }

    // -----------------------------------------------------------------------
    // or_selection_layer
    // -----------------------------------------------------------------------
    #[test]
    fn test_or_selection_layer_returns_one_node() {
        let mut b = CircuitBuilder::new();
        let il = get_input_layer(&mut b);
        let al = and_selection_layer(&mut b, &il, 2);
        let ol = or_selection_layer(&mut b, &al);
        assert_eq!(ol.len(), 1);
    }

    #[test]
    fn test_or_selection_layer_node_is_selectable_or() {
        let mut b = CircuitBuilder::new();
        let il = get_input_layer(&mut b);
        let al = and_selection_layer(&mut b, &il, 2);
        let ol = or_selection_layer(&mut b, &al);
        let root = ol.node_ids[0];
        let c = b.build(root);
        assert!(
            matches!(c.nodes[root], Node::SelectableOr { .. }),
            "expected SelectableOr node"
        );
    }

    // -----------------------------------------------------------------------
    // soft_layer
    // -----------------------------------------------------------------------
    #[test]
    fn test_soft_layer_returns_k_nodes() {
        let mut b = CircuitBuilder::new();
        let il = get_input_layer(&mut b);
        let sl = soft_layer(&mut b, &il, 3);
        assert_eq!(sl.len(), 3);
    }

    #[test]
    fn test_soft_layer_nodes_are_soft_gate_type() {
        let mut b = CircuitBuilder::new();
        let il = get_input_layer(&mut b);
        let sl = soft_layer(&mut b, &il, 2);
        let root = *sl.node_ids.last().unwrap();
        let c = b.build(root);
        for id in &sl.node_ids {
            assert!(
                matches!(c.nodes[*id], Node::SoftGate { .. }),
                "expected SoftGate at {}",
                id
            );
        }
    }

    #[test]
    fn test_and_selection_layer_node_count() {
        let mut b = CircuitBuilder::new();
        let il = get_input_layer(&mut b);
        let _ = and_selection_layer(&mut b, &il, 2);
        // 3 inputs + 2 × (3 params + 1 SelectableAnd)
        assert_eq!(b.len(), 3 + 2 * 4);
    }

    #[test]
    fn test_soft_layer_threshold_has_one_param_per_input() {
        let mut b = CircuitBuilder::new();
        let il = get_input_layer(&mut b);
        let sl = soft_layer(&mut b, &il, 1);
        let c = b.build(sl.node_ids[0]);
        match &c.nodes[sl.node_ids[0]] {
            Node::SoftGate {
                threshold: Threshold::Learned(ts),
                ..
            } => {
                assert_eq!(ts.len(), input_len());
                assert!(ts.iter().all(|&t| c.nodes[t].is_param()));
            }
            other => panic!("expected SoftGate, got {:?}", other),
        }
    }

    #[test]
    fn test_soft_layer_threshold_is_learned() {
        let mut b = CircuitBuilder::new();
        let il = get_input_layer(&mut b);
        let sl = soft_layer(&mut b, &il, 1);
        let root = sl.node_ids[0];
        let c = b.build(root);
        match &c.nodes[root] {
            Node::SoftGate {
                threshold: Threshold::Learned(_),
                ..
            } => {}
            other => panic!("expected Learned threshold, got {:?}", other),
        }
    }
}
