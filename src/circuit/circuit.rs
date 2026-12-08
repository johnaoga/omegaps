use crate::circuit::node::{Node, NodeId};
use std::collections::HashSet;

/// How a circuit's output is compared against the database, i.e. which training
/// examples and targets the error is computed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CircuitKind {
    /// One example per transaction, target = class label (CL, RL, PDT).
    /// Unlabelled transactions are treated as negatives.
    #[default]
    Supervised,
    /// One example per transaction, target = 1 for all (CC). The circuit itself
    /// outputs "covered by exactly one cluster", so error = #transactions covered ≠ 1 times.
    Clustering,
    /// One example per cell (t, i) of an `n_rows × n_cols` matrix (BMF). Input items
    /// `0..n_rows` are one-hot row indicators, `n_rows..n_rows+n_cols` column indicators;
    /// target = D[t][i].
    MatrixFactorization { n_rows: usize, n_cols: usize },
}

/// A validated Boolean circuit (DAG, topologically sorted).
/// Nodes are stored in topological order: all children before their parent.
#[derive(Debug, Clone)]
pub struct Circuit {
    /// The nodes in topological order. `nodes[i]` has NodeId `i`.
    pub nodes: Vec<Node>,
    /// The root node (the output of the circuit).
    pub root: NodeId,
    /// Which examples/targets the circuit is trained on.
    pub kind: CircuitKind,
}

impl Circuit {
    /// For every node, the (deduplicated) list of nodes that use it as a child.
    pub fn parents(&self) -> Vec<Vec<NodeId>> {
        let mut parents: Vec<Vec<NodeId>> = vec![Vec::new(); self.nodes.len()];
        for (id, node) in self.nodes.iter().enumerate() {
            for child in node.children() {
                if parents[child].last() != Some(&id) {
                    parents[child].push(id);
                }
            }
        }
        parents
    }

    /// Return the NodeIds of all Param nodes in the circuit.
    pub fn param_node_ids(&self) -> Vec<NodeId> {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(id, n)| if n.is_param() { Some(id) } else { None })
            .collect()
    }

    /// Return the NodeIds of all Input nodes in the circuit.
    pub fn input_node_ids(&self) -> Vec<NodeId> {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(id, n)| if n.is_input() { Some(id) } else { None })
            .collect()
    }

    /// Total number of nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

/// Builds a Circuit by accumulating nodes in topological order.
/// Every node must only reference previously-added NodeIds.
#[derive(Debug, Default)]
pub struct CircuitBuilder {
    nodes: Vec<Node>,
    n_params: usize,
}

impl CircuitBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of nodes added so far.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Add a node to the circuit, returning its NodeId.
    ///
    /// # Panics
    /// Panics if any child NodeId referenced by the node does not already exist
    /// in the builder (topological order violation), or if a selectable/soft gate
    /// has different numbers of params and inputs.
    pub fn add_node(&mut self, node: Node) -> NodeId {
        let id = self.nodes.len();
        // Validate topological order: every child must have a lower id.
        for child_id in node.children() {
            assert!(
                child_id < id,
                "Topological order violation: child NodeId {} must be < current NodeId {}",
                child_id,
                id
            );
        }
        match &node {
            Node::SelectableOr { params, inputs }
            | Node::SelectableAnd { params, inputs }
            | Node::SoftGate { params, inputs, .. } => assert_eq!(
                params.len(),
                inputs.len(),
                "params and inputs must have the same length"
            ),
            Node::Param { .. } => self.n_params += 1,
            _ => {}
        }
        self.nodes.push(node);
        id
    }

    /// Add a fresh Param node with the next sequential `param_id`.
    pub fn add_param(&mut self) -> NodeId {
        let param_id = self.n_params;
        self.add_node(Node::Param { param_id })
    }

    /// Finalise the circuit, designating `root` as the output node.
    /// The circuit is a [`CircuitKind::Supervised`] one.
    ///
    /// # Panics
    /// Panics if `root` is not a valid NodeId in the builder.
    pub fn build(self, root: NodeId) -> Circuit {
        self.build_with_kind(root, CircuitKind::Supervised)
    }

    /// Finalise the circuit with an explicit [`CircuitKind`].
    ///
    /// # Panics
    /// Panics if `root` is not a valid NodeId in the builder.
    pub fn build_with_kind(self, root: NodeId, kind: CircuitKind) -> Circuit {
        assert!(
            root < self.nodes.len(),
            "Root NodeId {} out of bounds (circuit has {} nodes)",
            root,
            self.nodes.len()
        );
        Circuit {
            nodes: self.nodes,
            root,
            kind,
        }
    }
}

/// A set of parameter node ids that are "on" (assigned value 1 / true).
/// Stored as a `HashSet<NodeId>` for O(1) membership tests.
#[derive(Debug, Clone, Default)]
pub struct ParameterSet(pub HashSet<NodeId>);

impl ParameterSet {
    pub fn new() -> Self {
        Self(HashSet::new())
    }

    pub fn from_ids(ids: impl IntoIterator<Item = NodeId>) -> Self {
        Self(ids.into_iter().collect())
    }

    /// Is the Param node with the given NodeId "on"?
    pub fn contains(&self, node_id: NodeId) -> bool {
        self.0.contains(&node_id)
    }

    pub fn insert(&mut self, node_id: NodeId) {
        self.0.insert(node_id);
    }

    pub fn remove(&mut self, node_id: NodeId) {
        self.0.remove(&node_id);
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The "on" NodeIds in increasing order.
    pub fn sorted(&self) -> Vec<NodeId> {
        let mut ids: Vec<NodeId> = self.0.iter().copied().collect();
        ids.sort_unstable();
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::node::Node;

    fn build_simple_and_circuit() -> (Circuit, NodeId, NodeId, NodeId) {
        let mut b = CircuitBuilder::new();
        let i0 = b.add_node(Node::Input { item: 0 });
        let i1 = b.add_node(Node::Input { item: 1 });
        let and = b.add_node(Node::And {
            children: vec![i0, i1],
        });
        let c = b.build(and);
        (c, i0, i1, and)
    }

    #[test]
    fn test_builder_returns_sequential_node_ids() {
        let mut b = CircuitBuilder::new();
        assert_eq!(b.add_node(Node::Input { item: 0 }), 0);
        assert_eq!(b.add_node(Node::Input { item: 1 }), 1);
        assert_eq!(
            b.add_node(Node::And {
                children: vec![0, 1]
            }),
            2
        );
    }

    #[test]
    fn test_circuit_len_matches_nodes_added() {
        let (c, _, _, _) = build_simple_and_circuit();
        assert_eq!(c.len(), 3);
    }

    #[test]
    fn test_circuit_root_is_correct() {
        let (c, _, _, and) = build_simple_and_circuit();
        assert_eq!(c.root, and);
    }

    #[test]
    #[should_panic(expected = "Topological order violation")]
    fn test_builder_panics_on_topological_violation() {
        let mut b = CircuitBuilder::new();
        // Reference NodeId 5 before it exists.
        b.add_node(Node::And { children: vec![5] });
    }

    #[test]
    fn test_param_node_ids_returns_only_params() {
        let mut b = CircuitBuilder::new();
        let p0 = b.add_node(Node::Param { param_id: 0 });
        let i0 = b.add_node(Node::Input { item: 0 });
        let _ = b.add_node(Node::And {
            children: vec![p0, i0],
        });
        let c = b.build(2);
        assert_eq!(c.param_node_ids(), vec![p0]);
    }

    #[test]
    fn test_add_param_assigns_sequential_param_ids() {
        let mut b = CircuitBuilder::new();
        b.add_node(Node::Input { item: 0 });
        let p0 = b.add_param();
        let p1 = b.add_param();
        let c = b.build(p1);
        assert!(matches!(c.nodes[p0], Node::Param { param_id: 0 }));
        assert!(matches!(c.nodes[p1], Node::Param { param_id: 1 }));
    }

    #[test]
    #[should_panic(expected = "same length")]
    fn test_builder_panics_on_arity_mismatch() {
        let mut b = CircuitBuilder::new();
        let p = b.add_param();
        b.add_node(Node::SelectableOr {
            params: vec![p],
            inputs: vec![],
        });
    }

    #[test]
    fn test_parents() {
        let (c, i0, i1, and) = build_simple_and_circuit();
        let parents = c.parents();
        assert_eq!(parents[i0], vec![and]);
        assert_eq!(parents[i1], vec![and]);
        assert!(parents[and].is_empty());
    }

    #[test]
    fn test_parameter_set_contains() {
        let mut ps = ParameterSet::new();
        ps.insert(3);
        assert!(ps.contains(3));
        assert!(!ps.contains(4));
    }

    #[test]
    fn test_parameter_set_remove() {
        let mut ps = ParameterSet::from_ids([1, 2, 3]);
        ps.remove(2);
        assert!(!ps.contains(2));
        assert!(ps.contains(1));
        assert!(ps.contains(3));
    }
}
