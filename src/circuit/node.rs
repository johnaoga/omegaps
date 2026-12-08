/// NodeId is simply the index of a node in `Circuit::nodes`.
/// Nodes must be stored in topological order (all children before their parent).
pub type NodeId = usize;

/// Threshold for a SoftGate: either a fixed integer or a learned parameter node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Threshold {
    /// A fixed integer threshold (not learned).
    Fixed(usize),
    /// The threshold α is learned, in unary: α = number of these nodes that are on.
    /// The NodeIds normally refer to dedicated Param nodes in the same circuit, so a
    /// gate over n inputs gets n threshold params and α ranges over 0..=n.
    Learned(Vec<NodeId>),
}

/// A node in a Boolean circuit.
///
/// Nodes are arranged as a DAG. The index in `Circuit::nodes` is the node's `NodeId`.
/// All children must have lower NodeIds than their parent (topological invariant).
#[derive(Debug, Clone)]
pub enum Node {
    /// An input variable — bound to `transaction[item]` during evaluation.
    /// `item` is a 0-based index into the transaction's item vector.
    Input { item: usize },

    /// A parameter variable — belongs to W.
    /// Its Boolean value is determined by whether its NodeId is in the ParameterSet.
    /// `param_id` is a sequential counter for bookkeeping; use the NodeId for ParameterSet lookup.
    Param { param_id: usize },

    /// AND gate: output = ∧ of all children.
    And { children: Vec<NodeId> },

    /// OR gate: output = ∨ of all children.
    Or { children: Vec<NodeId> },

    /// NOT gate: output = ¬child.
    Not { child: NodeId },

    /// Selectable OR macro ⊙(w, v):
    ///   output = (params[0] ∧ inputs[0]) ∨ (params[1] ∧ inputs[1]) ∨ … ∨ (params[n] ∧ inputs[n])
    /// `params` and `inputs` must have the same length.
    /// params[i] must be Param nodes; inputs[i] can be any node.
    SelectableOr {
        params: Vec<NodeId>,
        inputs: Vec<NodeId>,
    },

    /// Selectable AND macro ⊗(w, v):
    ///   output = (¬params[0] ∨ inputs[0]) ∧ (¬params[1] ∨ inputs[1]) ∧ … ∧ (¬params[n] ∨ inputs[n])
    /// A param being false means "don't require this input" (vacuously satisfied).
    /// A param being true means "require this input to be true".
    /// `params` and `inputs` must have the same length.
    SelectableAnd {
        params: Vec<NodeId>,
        inputs: Vec<NodeId>,
    },

    /// Soft gate ⊘(v, w, α):
    ///   output = Σᵢ (params[i] ∧ inputs[i]) ≥ threshold
    /// Used for soft-rule classifiers (Section 7 of paper).
    SoftGate {
        params: Vec<NodeId>,
        inputs: Vec<NodeId>,
        threshold: Threshold,
    },
}

impl Node {
    /// Return all NodeIds this node depends on (its children).
    pub fn children(&self) -> Vec<NodeId> {
        match self {
            Node::Input { .. } | Node::Param { .. } => vec![],
            Node::And { children } | Node::Or { children } => children.clone(),
            Node::Not { child } => vec![*child],
            Node::SelectableOr { params, inputs } | Node::SelectableAnd { params, inputs } => {
                params.iter().chain(inputs.iter()).copied().collect()
            }
            Node::SoftGate {
                params,
                inputs,
                threshold,
            } => {
                let mut deps: Vec<NodeId> = params.iter().chain(inputs.iter()).copied().collect();
                if let Threshold::Learned(ts) = threshold {
                    deps.extend(ts.iter().copied());
                }
                deps
            }
        }
    }

    /// Returns true if this node is a Param node.
    pub fn is_param(&self) -> bool {
        matches!(self, Node::Param { .. })
    }

    /// Returns true if this node is an Input node.
    pub fn is_input(&self) -> bool {
        matches!(self, Node::Input { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_input_node_has_no_children() {
        let n = Node::Input { item: 0 };
        assert!(n.children().is_empty());
    }

    #[test]
    fn test_param_node_has_no_children() {
        let n = Node::Param { param_id: 0 };
        assert!(n.children().is_empty());
    }

    #[test]
    fn test_and_node_children() {
        let n = Node::And {
            children: vec![0, 1, 2],
        };
        assert_eq!(n.children(), vec![0, 1, 2]);
    }

    #[test]
    fn test_not_node_children() {
        let n = Node::Not { child: 3 };
        assert_eq!(n.children(), vec![3]);
    }

    #[test]
    fn test_selectable_or_children_includes_params_and_inputs() {
        let n = Node::SelectableOr {
            params: vec![0, 1],
            inputs: vec![2, 3],
        };
        let children = n.children();
        assert!(children.contains(&0));
        assert!(children.contains(&1));
        assert!(children.contains(&2));
        assert!(children.contains(&3));
    }

    #[test]
    fn test_soft_gate_with_learned_threshold_includes_threshold_in_children() {
        let n = Node::SoftGate {
            params: vec![0],
            inputs: vec![1],
            threshold: Threshold::Learned(vec![5]),
        };
        assert!(n.children().contains(&5));
    }

    #[test]
    fn test_is_param() {
        assert!(Node::Param { param_id: 0 }.is_param());
        assert!(!Node::Input { item: 0 }.is_param());
    }
}
