//! A `Layer` is a thin wrapper around a list of NodeIds that form one "layer"
//! of the circuit as built by the DSL macros.
//!
//! See specs.md § DSL Layer Macros.

use crate::circuit::node::NodeId;

/// A layer of NodeIds (one "row" of gates in the circuit).
/// DSL macros produce and consume Layers.
#[derive(Debug, Clone)]
pub struct Layer {
    pub node_ids: Vec<NodeId>,
}

impl Layer {
    pub fn new(node_ids: Vec<NodeId>) -> Self {
        Self { node_ids }
    }

    pub fn len(&self) -> usize {
        self.node_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.node_ids.is_empty()
    }

    /// The `idx`-th node of the layer.
    pub fn get(&self, idx: usize) -> NodeId {
        self.node_ids[idx]
    }

    /// Wrap explicit, hand-wired node ids into a layer (`Layer::compose` in specs.md).
    pub fn compose(node_ids: &[NodeId]) -> Self {
        Self::new(node_ids.to_vec())
    }
}

impl From<Vec<NodeId>> for Layer {
    fn from(ids: Vec<NodeId>) -> Self {
        Self::new(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layer_len() {
        let l = Layer::new(vec![0, 1, 2]);
        assert_eq!(l.len(), 3);
    }

    #[test]
    fn test_layer_empty() {
        let l = Layer::new(vec![]);
        assert!(l.is_empty());
    }

    #[test]
    fn test_layer_from_vec() {
        let l: Layer = vec![4, 5].into();
        assert_eq!(l.node_ids, vec![4, 5]);
    }
}
