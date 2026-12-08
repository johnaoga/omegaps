//! Rule List Learning (RL) circuit builder.
//!
//! Architecture (from specs.md § Problem Encodings):
//! ```text
//! InputLayer(m)  →  AndSelectionLayer(k)        (k conjunctive rules)
//!                →  NotLayer(k)                  (negate each rule output for the "else" chain)
//!                →  OrSelectionLayer              (which rule fires)
//! ```
//! In the paper's formulation, a rule list R₁, R₂, … Rₖ, default classifies a transaction
//! by the first rule that fires. The DSL models this using SelectableAnd (each rule) +
//! label parameters (which class the firing rule predicts).
//!
//! See specs.md § Rule List Learning.

use crate::circuit::circuit::{Circuit, CircuitBuilder};
use crate::circuit::node::Node;
use crate::dsl::builder::{input_layer, not_layer, or_selection_layer, pattern_layer};
use crate::dsl::layer::Layer;

/// Build the Rule List Learning circuit for `m` items and `k` rules.
///
/// Layer 1 holds the k rule bodies R₁..Rₖ. Layer 2 holds the order constraints
/// `fire_j = R_j ∧ ¬R₁ ∧ … ∧ ¬R_{j−1}` plus the default `fire_{k+1} = ¬R₁ ∧ … ∧ ¬Rₖ`.
/// The root is a SelectableOr over the `fire_j` whose k+1 params are the rule labels
/// L₁..L_{k+1} (the last one is the default rule's label). Exactly one `fire_j` is true
/// per transaction, which is what makes the OR-root greedy optimisation exact.
///
/// # Arguments
/// * `m` - Number of Boolean items in each transaction.
/// * `k` - Number of rules in the rule list (excluding the default rule).
///
/// # Returns
/// A `Circuit` encoding the rule-list learning problem.
pub fn build_circuit(m: usize, k: usize) -> Circuit {
    build(m, k, false)
}

/// Rule list whose rule bodies are soft patterns (Section 7).
pub fn build_soft_circuit(m: usize, k: usize) -> Circuit {
    build(m, k, true)
}

fn build(m: usize, k: usize, soft: bool) -> Circuit {
    let mut b = CircuitBuilder::new();
    let items = input_layer(&mut b, m);
    let rules = pattern_layer(&mut b, &items, k, soft);
    let negated = not_layer(&mut b, &rules);
    let mut fires: Vec<_> = (0..k)
        .map(|j| {
            let mut children = vec![rules.get(j)];
            children.extend_from_slice(&negated.node_ids[..j]);
            b.add_node(Node::And { children })
        })
        .collect();
    fires.push(b.add_node(Node::And {
        children: negated.node_ids.clone(),
    }));
    let out = or_selection_layer(&mut b, &Layer::new(fires));
    b.build(out.get(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rl_circuit_builds_without_panic() {
        let _ = build_circuit(4, 2);
    }

    #[test]
    fn test_rl_circuit_has_m_input_nodes() {
        let m = 4;
        let c = build_circuit(m, 2);
        let input_count = c.nodes.iter().filter(|n| n.is_input()).count();
        assert_eq!(input_count, m);
    }

    #[test]
    fn test_rl_has_k_plus_1_labels() {
        use crate::circuit::node::Node;
        let c = build_circuit(4, 3);
        match &c.nodes[c.root] {
            Node::SelectableOr { params, .. } => assert_eq!(params.len(), 4),
            other => panic!("root must be SelectableOr, got {:?}", other),
        }
        // 3 rules × 4 items + 4 labels
        assert_eq!(c.param_node_ids().len(), 3 * 4 + 4);
    }

    #[test]
    fn test_rl_first_matching_rule_decides() {
        use crate::circuit::circuit::ParameterSet;
        use crate::circuit::eval::eval_circuit;
        use crate::circuit::node::Node;
        // m=2, k=2. Rule 1 = {item0} → label 0; rule 2 = {} (always) → label 1.
        let c = build_circuit(2, 2);
        let ands: Vec<_> = (0..c.len())
            .filter(|&i| matches!(c.nodes[i], Node::SelectableAnd { .. }))
            .collect();
        let Node::SelectableAnd { params: r1, .. } = &c.nodes[ands[0]] else {
            unreachable!()
        };
        let Node::SelectableOr { params: labels, .. } = &c.nodes[c.root] else {
            unreachable!()
        };
        let ps = ParameterSet::from_ids([r1[0], labels[1]]);
        assert!(
            !eval_circuit(&c, &ps, &[true, false]),
            "rule 1 fires → label 0"
        );
        assert!(
            eval_circuit(&c, &ps, &[false, true]),
            "rule 2 fires → label 1"
        );
    }

    #[test]
    fn test_rl_circuit_has_k_selectable_and_nodes() {
        let k = 3;
        let c = build_circuit(4, k);
        use crate::circuit::node::Node;
        let and_count = c
            .nodes
            .iter()
            .filter(|n| matches!(n, Node::SelectableAnd { .. }))
            .count();
        assert_eq!(and_count, k, "one SelectableAnd per rule");
    }
}
