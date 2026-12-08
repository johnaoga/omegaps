//! Circuit evaluation: given a circuit, a parameter set, and a transaction,
//! compute the Boolean output of the circuit.
//!
//! See specs.md § Circuit Evaluation and § Objective Function.

use std::borrow::Cow;
use std::collections::HashMap;

use crate::circuit::bitset::BitSet;
use crate::circuit::circuit::{Circuit, CircuitKind, ParameterSet};
use crate::circuit::node::{Node, NodeId, Threshold};
use crate::data::database::{Database, Transaction};

/// Evaluate a Boolean circuit on a single transaction.
///
/// Returns `true` if the root node evaluates to 1 (true).
///
/// # Arguments
/// * `circuit` - The circuit to evaluate (nodes in topological order).
/// * `params`  - The current parameter assignment (which Param nodes are "on").
/// * `tx`      - The Boolean transaction (item vector) to evaluate on.
///
/// # Panics
/// Panics if `tx` is too short to satisfy any `Input { item }` node,
/// or if the circuit is structurally invalid.
pub fn eval_circuit(circuit: &Circuit, params: &ParameterSet, tx: &[bool]) -> bool {
    let mut v = vec![false; circuit.len()];
    for (id, node) in circuit.nodes.iter().enumerate() {
        let value = match node {
            Node::Input { item } => *tx.get(*item).unwrap_or_else(|| {
                panic!(
                    "transaction has {} items but Input node {} reads item {}",
                    tx.len(),
                    id,
                    item
                )
            }),
            Node::Param { .. } => params.contains(id),
            Node::And { children } => children.iter().all(|&c| v[c]),
            Node::Or { children } => children.iter().any(|&c| v[c]),
            Node::Not { child } => !v[*child],
            Node::SelectableOr { params: ps, inputs } => {
                ps.iter().zip(inputs).any(|(&p, &x)| v[p] && v[x])
            }
            Node::SelectableAnd { params: ps, inputs } => {
                ps.iter().zip(inputs).all(|(&p, &x)| !v[p] || v[x])
            }
            Node::SoftGate {
                params: ps,
                inputs,
                threshold,
            } => {
                let sum = ps
                    .iter()
                    .zip(inputs)
                    .filter(|&(&p, &x)| v[p] && v[x])
                    .count();
                let alpha = match threshold {
                    Threshold::Fixed(a) => *a,
                    Threshold::Learned(ts) => ts.iter().filter(|&&t| v[t]).count(),
                };
                sum >= alpha
            }
        };
        v[id] = value;
    }
    v[circuit.root]
}

/// Number of training examples a circuit of the given kind sees on `database`
/// (transactions, or cells for BMF).
pub fn num_examples(kind: CircuitKind, database: &Database) -> usize {
    match kind {
        CircuitKind::Supervised | CircuitKind::Clustering => database.len(),
        CircuitKind::MatrixFactorization { n_rows, n_cols } => n_rows * n_cols,
    }
}

/// The training examples derived from a database for a given [`CircuitKind`], stored
/// column-wise: one bitset per input item (over examples) plus a target bitset.
#[derive(Debug, Clone)]
pub struct TrainingSet {
    n_examples: usize,
    columns: Vec<BitSet>,
    targets: BitSet,
}

impl TrainingSet {
    /// # Panics
    /// Panics if the rows of `database` have different lengths, or (for BMF) if the
    /// database dimensions do not match the circuit's `n_rows × n_cols`.
    pub fn new(kind: CircuitKind, database: &Database) -> Self {
        let n = database.len();
        let m = database.num_items();
        for (t, tx) in database.transactions.iter().enumerate() {
            assert_eq!(
                tx.items.len(),
                m,
                "transaction {} has {} items, expected {}",
                t,
                tx.items.len(),
                m
            );
        }
        let rows = &database.transactions;
        match kind {
            CircuitKind::Supervised | CircuitKind::Clustering => {
                let columns = (0..m)
                    .map(|i| BitSet::from_fn(n, |t| rows[t].items[i]))
                    .collect();
                let targets = match kind {
                    CircuitKind::Clustering => BitSet::ones(n),
                    _ => BitSet::from_fn(n, |t| rows[t].label.unwrap_or(false)),
                };
                Self {
                    n_examples: n,
                    columns,
                    targets,
                }
            }
            CircuitKind::MatrixFactorization { n_rows, n_cols } => {
                assert!(
                    n == n_rows && (m == n_cols || n == 0),
                    "BMF circuit expects a {}×{} matrix, database is {}×{}",
                    n_rows,
                    n_cols,
                    n,
                    m
                );
                let cells = n_rows * n_cols;
                let mut columns: Vec<BitSet> = Vec::with_capacity(n_rows + n_cols);
                for t in 0..n_rows {
                    columns.push(BitSet::from_fn(cells, |e| e / n_cols == t));
                }
                for i in 0..n_cols {
                    columns.push(BitSet::from_fn(cells, |e| e % n_cols == i));
                }
                let targets = BitSet::from_fn(cells, |e| rows[e / n_cols].items[e % n_cols]);
                Self {
                    n_examples: cells,
                    columns,
                    targets,
                }
            }
        }
    }

    pub fn n_examples(&self) -> usize {
        self.n_examples
    }

    pub fn n_inputs(&self) -> usize {
        self.columns.len()
    }

    /// The examples on which input item `item` is true.
    ///
    /// # Panics
    /// Panics if `item` is out of range.
    pub fn column(&self, item: usize) -> &BitSet {
        self.columns.get(item).unwrap_or_else(|| {
            panic!(
                "Input node reads item {} but examples only have {} items",
                item,
                self.columns.len()
            )
        })
    }

    pub fn targets(&self) -> &BitSet {
        &self.targets
    }

    /// The input vector of example `e` (as a transaction for [`eval_circuit`]).
    pub fn example(&self, e: usize) -> Transaction {
        self.columns.iter().map(|c| c.get(e)).collect()
    }
}

/// Value of a node across all examples: a bitset, or a constant (Param nodes).
#[derive(Clone, Copy)]
enum Val<'b> {
    Bits(&'b BitSet),
    Const(bool),
}

/// Values recomputed for a tentative parameter flip, shadowing the stored ones.
pub type Overlay = HashMap<NodeId, BitSet>;

/// Evaluates a circuit on all examples of a [`TrainingSet`] at once, one bitset per gate.
///
/// Input nodes read the training-set columns directly and Param nodes are constants,
/// so only gate values are stored. The greedy solver flips a parameter tentatively
/// with [`BitEvaluator::try_flip`], which recomputes just the parameter's ancestors.
pub struct BitEvaluator<'a> {
    circuit: &'a Circuit,
    ts: &'a TrainingSet,
    on: Vec<bool>,
    values: Vec<BitSet>,
}

impl<'a> BitEvaluator<'a> {
    pub fn new(circuit: &'a Circuit, ts: &'a TrainingSet, params: &ParameterSet) -> Self {
        let on = (0..circuit.len()).map(|id| params.contains(id)).collect();
        Self::from_on(circuit, ts, on)
    }

    /// `on[id]` gives the value of Param node `id` (entries for other nodes are ignored).
    pub fn from_on(circuit: &'a Circuit, ts: &'a TrainingSet, on: Vec<bool>) -> Self {
        assert_eq!(on.len(), circuit.len());
        let mut ev = Self {
            circuit,
            ts,
            on,
            values: vec![BitSet::default(); circuit.len()],
        };
        let all: Vec<NodeId> = (0..circuit.len()).collect();
        ev.recompute(&all);
        ev
    }

    pub fn is_on(&self, param: NodeId) -> bool {
        self.on[param]
    }

    /// Set a Param value. Call [`BitEvaluator::recompute`] on its ancestors afterwards.
    pub fn set_param(&mut self, param: NodeId, value: bool) {
        self.on[param] = value;
    }

    /// Recompute the stored values of `ids` (must be in increasing order).
    pub fn recompute(&mut self, ids: &[NodeId]) {
        let empty = Overlay::new();
        for &id in ids {
            if self.is_gate(id) {
                let v = self.compute(id, &empty);
                self.values[id] = v;
            }
        }
    }

    /// Current "on" Param nodes.
    pub fn params(&self) -> ParameterSet {
        ParameterSet::from_ids(
            self.circuit
                .param_node_ids()
                .into_iter()
                .filter(|&p| self.on[p]),
        )
    }

    pub fn training_set(&self) -> &TrainingSet {
        self.ts
    }

    /// Flip `param`, recompute `ancestors` (increasing order) into an overlay, score the
    /// result with `score`, then undo the flip. Stored values are left untouched.
    pub fn try_flip<R>(
        &mut self,
        param: NodeId,
        ancestors: &[NodeId],
        score: impl FnOnce(&Self, &Overlay) -> R,
    ) -> R {
        self.on[param] = !self.on[param];
        let mut overlay = Overlay::new();
        for &id in ancestors {
            if self.is_gate(id) {
                let v = self.compute(id, &overlay);
                overlay.insert(id, v);
            }
        }
        let r = score(&*self, &overlay);
        self.on[param] = !self.on[param];
        r
    }

    /// Value of node `id` over all examples, taking `overlay` into account.
    pub fn bits<'b>(&'b self, id: NodeId, overlay: &'b Overlay) -> Cow<'b, BitSet> {
        match self.val(id, overlay) {
            Val::Bits(b) => Cow::Borrowed(b),
            Val::Const(v) => Cow::Owned(BitSet::constant(self.ts.n_examples(), v)),
        }
    }

    /// Number of examples where the root disagrees with the target.
    pub fn error(&self, overlay: &Overlay) -> usize {
        let targets = self.ts.targets();
        match self.val(self.circuit.root, overlay) {
            Val::Bits(b) => b.xor_count(targets),
            Val::Const(true) => self.ts.n_examples() - targets.count_ones(),
            Val::Const(false) => targets.count_ones(),
        }
    }

    fn is_gate(&self, id: NodeId) -> bool {
        !matches!(
            self.circuit.nodes[id],
            Node::Input { .. } | Node::Param { .. }
        )
    }

    fn val<'b>(&'b self, id: NodeId, overlay: &'b Overlay) -> Val<'b> {
        match &self.circuit.nodes[id] {
            Node::Input { item } => Val::Bits(self.ts.column(*item)),
            Node::Param { .. } => Val::Const(self.on[id]),
            _ => Val::Bits(overlay.get(&id).unwrap_or(&self.values[id])),
        }
    }

    fn compute(&self, id: NodeId, overlay: &Overlay) -> BitSet {
        use Val::{Bits, Const};
        let n = self.ts.n_examples();
        let val = move |c: NodeId| self.val(c, overlay);
        match &self.circuit.nodes[id] {
            Node::Input { .. } | Node::Param { .. } => unreachable!("not a gate"),
            Node::And { children } => {
                let mut acc = BitSet::ones(n);
                for &c in children {
                    match val(c) {
                        Const(true) => {}
                        Const(false) => return BitSet::zeros(n),
                        Bits(b) => acc.and_assign(b),
                    }
                }
                acc
            }
            Node::Or { children } => {
                let mut acc = BitSet::zeros(n);
                for &c in children {
                    match val(c) {
                        Const(false) => {}
                        Const(true) => return BitSet::ones(n),
                        Bits(b) => acc.or_assign(b),
                    }
                }
                acc
            }
            Node::Not { child } => match val(*child) {
                Const(v) => BitSet::constant(n, !v),
                Bits(b) => {
                    let mut r = b.clone();
                    r.negate();
                    r
                }
            },
            Node::SelectableOr { params, inputs } => {
                let mut acc = BitSet::zeros(n);
                for (&p, &x) in params.iter().zip(inputs) {
                    match (val(p), val(x)) {
                        (Const(false), _) | (_, Const(false)) => {}
                        (Const(true), Const(true)) => return BitSet::ones(n),
                        (Const(true), Bits(b)) | (Bits(b), Const(true)) => acc.or_assign(b),
                        (Bits(a), Bits(b)) => acc.or_and_assign(a, b),
                    }
                }
                acc
            }
            Node::SelectableAnd { params, inputs } => {
                let mut acc = BitSet::ones(n);
                for (&p, &x) in params.iter().zip(inputs) {
                    match (val(p), val(x)) {
                        (Const(false), _) | (_, Const(true)) => {}
                        (Const(true), Const(false)) => return BitSet::zeros(n),
                        (Const(true), Bits(b)) => acc.and_assign(b),
                        (Bits(a), Const(false)) => acc.and_not_assign(a),
                        (Bits(a), Bits(b)) => acc.and_not_or_assign(a, b),
                    }
                }
                acc
            }
            Node::SoftGate {
                params,
                inputs,
                threshold,
            } => {
                let mut sum = vec![0u32; n];
                for (&p, &x) in params.iter().zip(inputs) {
                    add_conjunction(&mut sum, val(p), val(x));
                }
                let mut alpha = vec![0u32; n];
                match threshold {
                    Threshold::Fixed(a) => alpha.fill(*a as u32),
                    Threshold::Learned(ts) => {
                        for &t in ts {
                            add_conjunction(&mut alpha, val(t), Const(true));
                        }
                    }
                }
                BitSet::from_fn(n, |e| sum[e] >= alpha[e])
            }
        }
    }
}

/// `counts[e] += a[e] ∧ b[e]` for every example `e`.
fn add_conjunction(counts: &mut [u32], a: Val<'_>, b: Val<'_>) {
    use Val::{Bits, Const};
    match (a, b) {
        (Const(false), _) | (_, Const(false)) => {}
        (Const(true), Const(true)) => counts.iter_mut().for_each(|c| *c += 1),
        (Const(true), Bits(x)) | (Bits(x), Const(true)) => {
            for e in x.iter_ones() {
                counts[e] += 1;
            }
        }
        (Bits(x), Bits(y)) => {
            for e in x.iter_ones() {
                if y.get(e) {
                    counts[e] += 1;
                }
            }
        }
    }
}

/// Compute the total prediction error of a circuit+params pair over the whole database.
///
/// For CL/RL/PDT/CC: error = Σ_{(T, a) ∈ D} |C(W, T) − a|
/// where a ∈ {0, 1} is the class label (or cluster membership for CC).
///
/// For CC specifically: a transaction contributes 1 to error if it is covered by
/// a number of clusters ≠ 1 (not exactly one cluster).
///
/// For BMF: each original cell (t, i) is a separate training example; error = #cells
/// where the reconstruction disagrees with the original.
///
/// # Arguments
/// * `circuit`  - The circuit to evaluate.
/// * `params`   - The current parameter assignment.
/// * `database` - The labelled dataset.
///
/// Returns the total integer error (count of misclassified transactions / cells).
pub fn compute_error(circuit: &Circuit, params: &ParameterSet, database: &Database) -> usize {
    let ts = TrainingSet::new(circuit.kind, database);
    if ts.n_examples() == 0 {
        return 0;
    }
    BitEvaluator::new(circuit, &ts, params).error(&Overlay::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::circuit::CircuitBuilder;
    use crate::circuit::node::Node;
    use crate::data::database::{Database, LabeledTransaction};

    // -----------------------------------------------------------------------
    // Helper: build a trivial AND circuit: root = AND(x0, x1)
    // -----------------------------------------------------------------------
    fn and_circuit() -> Circuit {
        let mut b = CircuitBuilder::new();
        let i0 = b.add_node(Node::Input { item: 0 });
        let i1 = b.add_node(Node::Input { item: 1 });
        let r = b.add_node(Node::And {
            children: vec![i0, i1],
        });
        b.build(r)
    }

    fn or_circuit() -> Circuit {
        let mut b = CircuitBuilder::new();
        let i0 = b.add_node(Node::Input { item: 0 });
        let i1 = b.add_node(Node::Input { item: 1 });
        let r = b.add_node(Node::Or {
            children: vec![i0, i1],
        });
        b.build(r)
    }

    fn not_circuit() -> Circuit {
        let mut b = CircuitBuilder::new();
        let i0 = b.add_node(Node::Input { item: 0 });
        let r = b.add_node(Node::Not { child: i0 });
        b.build(r)
    }

    // -----------------------------------------------------------------------
    // AND gate
    // -----------------------------------------------------------------------
    #[test]
    fn test_and_tt() {
        let c = and_circuit();
        assert!(eval_circuit(&c, &ParameterSet::new(), &[true, true]));
    }

    #[test]
    fn test_and_tf() {
        let c = and_circuit();
        assert!(!eval_circuit(&c, &ParameterSet::new(), &[true, false]));
    }

    #[test]
    fn test_and_ff() {
        let c = and_circuit();
        assert!(!eval_circuit(&c, &ParameterSet::new(), &[false, false]));
    }

    // -----------------------------------------------------------------------
    // OR gate
    // -----------------------------------------------------------------------
    #[test]
    fn test_or_tf() {
        let c = or_circuit();
        assert!(eval_circuit(&c, &ParameterSet::new(), &[true, false]));
    }

    #[test]
    fn test_or_ff() {
        let c = or_circuit();
        assert!(!eval_circuit(&c, &ParameterSet::new(), &[false, false]));
    }

    // -----------------------------------------------------------------------
    // NOT gate
    // -----------------------------------------------------------------------
    #[test]
    fn test_not_true_input() {
        let c = not_circuit();
        assert!(!eval_circuit(&c, &ParameterSet::new(), &[true]));
    }

    #[test]
    fn test_not_false_input() {
        let c = not_circuit();
        assert!(eval_circuit(&c, &ParameterSet::new(), &[false]));
    }

    // -----------------------------------------------------------------------
    // Param gate: value is determined by ParameterSet membership
    // -----------------------------------------------------------------------
    #[test]
    fn test_param_on_when_in_param_set() {
        let mut b = CircuitBuilder::new();
        let p = b.add_node(Node::Param { param_id: 0 });
        let c = b.build(p);
        let mut ps = ParameterSet::new();
        ps.insert(p); // param NodeId 0 is "on"
        assert!(eval_circuit(&c, &ps, &[]));
    }

    #[test]
    fn test_param_off_when_not_in_param_set() {
        let mut b = CircuitBuilder::new();
        let p = b.add_node(Node::Param { param_id: 0 });
        let c = b.build(p);
        // Empty ParameterSet → param is off
        assert!(!eval_circuit(&c, &ParameterSet::new(), &[]));
    }

    // -----------------------------------------------------------------------
    // SelectableOr: output = any (params[i] AND inputs[i])
    // -----------------------------------------------------------------------
    #[test]
    fn test_selectable_or_selected_and_active() {
        // param0 ON, input0 TRUE → output TRUE
        let mut b = CircuitBuilder::new();
        let p0 = b.add_node(Node::Param { param_id: 0 });
        let i0 = b.add_node(Node::Input { item: 0 });
        let sor = b.add_node(Node::SelectableOr {
            params: vec![p0],
            inputs: vec![i0],
        });
        let c = b.build(sor);
        let mut ps = ParameterSet::new();
        ps.insert(p0);
        assert!(eval_circuit(&c, &ps, &[true]));
    }

    #[test]
    fn test_selectable_or_param_off() {
        // param0 OFF → output FALSE even if input is TRUE
        let mut b = CircuitBuilder::new();
        let p0 = b.add_node(Node::Param { param_id: 0 });
        let i0 = b.add_node(Node::Input { item: 0 });
        let sor = b.add_node(Node::SelectableOr {
            params: vec![p0],
            inputs: vec![i0],
        });
        let c = b.build(sor);
        // param not in set → off
        assert!(!eval_circuit(&c, &ParameterSet::new(), &[true]));
    }

    #[test]
    fn test_selectable_or_all_zero_returns_false() {
        let mut b = CircuitBuilder::new();
        let p0 = b.add_node(Node::Param { param_id: 0 });
        let i0 = b.add_node(Node::Input { item: 0 });
        let sor = b.add_node(Node::SelectableOr {
            params: vec![p0],
            inputs: vec![i0],
        });
        let c = b.build(sor);
        assert!(!eval_circuit(&c, &ParameterSet::new(), &[false]));
    }

    // -----------------------------------------------------------------------
    // SelectableAnd: output = all (NOT params[i] OR inputs[i])
    // empty param set → all vacuously true → output TRUE
    // -----------------------------------------------------------------------
    #[test]
    fn test_selectable_and_empty_params_matches_everything() {
        let mut b = CircuitBuilder::new();
        let p0 = b.add_node(Node::Param { param_id: 0 });
        let i0 = b.add_node(Node::Input { item: 0 });
        let sand = b.add_node(Node::SelectableAnd {
            params: vec![p0],
            inputs: vec![i0],
        });
        let c = b.build(sand);
        // param0 OFF → ¬OFF ∨ input = TRUE ∨ anything = TRUE
        assert!(eval_circuit(&c, &ParameterSet::new(), &[false]));
    }

    #[test]
    fn test_selectable_and_param_on_input_false() {
        // param ON, input FALSE → ¬TRUE ∨ FALSE = FALSE → output FALSE
        let mut b = CircuitBuilder::new();
        let p0 = b.add_node(Node::Param { param_id: 0 });
        let i0 = b.add_node(Node::Input { item: 0 });
        let sand = b.add_node(Node::SelectableAnd {
            params: vec![p0],
            inputs: vec![i0],
        });
        let c = b.build(sand);
        let mut ps = ParameterSet::new();
        ps.insert(p0);
        assert!(!eval_circuit(&c, &ps, &[false]));
    }

    #[test]
    fn test_selectable_and_param_on_input_true() {
        // param ON, input TRUE → ¬TRUE ∨ TRUE = TRUE → output TRUE
        let mut b = CircuitBuilder::new();
        let p0 = b.add_node(Node::Param { param_id: 0 });
        let i0 = b.add_node(Node::Input { item: 0 });
        let sand = b.add_node(Node::SelectableAnd {
            params: vec![p0],
            inputs: vec![i0],
        });
        let c = b.build(sand);
        let mut ps = ParameterSet::new();
        ps.insert(p0);
        assert!(eval_circuit(&c, &ps, &[true]));
    }

    // -----------------------------------------------------------------------
    // SoftGate: Σ(params[i] AND inputs[i]) >= threshold
    // -----------------------------------------------------------------------
    #[test]
    fn test_soft_gate_fixed_threshold_met() {
        let mut b = CircuitBuilder::new();
        let p0 = b.add_node(Node::Param { param_id: 0 });
        let p1 = b.add_node(Node::Param { param_id: 1 });
        let i0 = b.add_node(Node::Input { item: 0 });
        let i1 = b.add_node(Node::Input { item: 1 });
        let sg = b.add_node(Node::SoftGate {
            params: vec![p0, p1],
            inputs: vec![i0, i1],
            threshold: Threshold::Fixed(2),
        });
        let c = b.build(sg);
        let mut ps = ParameterSet::new();
        ps.insert(p0);
        ps.insert(p1);
        // Both params on, both inputs true → sum=2 ≥ 2 → true
        assert!(eval_circuit(&c, &ps, &[true, true]));
    }

    #[test]
    fn test_soft_gate_fixed_threshold_not_met() {
        let mut b = CircuitBuilder::new();
        let p0 = b.add_node(Node::Param { param_id: 0 });
        let p1 = b.add_node(Node::Param { param_id: 1 });
        let i0 = b.add_node(Node::Input { item: 0 });
        let i1 = b.add_node(Node::Input { item: 1 });
        let sg = b.add_node(Node::SoftGate {
            params: vec![p0, p1],
            inputs: vec![i0, i1],
            threshold: Threshold::Fixed(2),
        });
        let c = b.build(sg);
        let mut ps = ParameterSet::new();
        ps.insert(p0); // only one param on
                       // sum=1 < 2 → false
        assert!(!eval_circuit(&c, &ps, &[true, true]));
    }

    // -----------------------------------------------------------------------
    // compute_error: sum of per-transaction misclassifications
    // -----------------------------------------------------------------------
    #[test]
    fn test_compute_error_zero_on_perfect_circuit() {
        // AND(x0, x1): labels match the logical AND
        let c = and_circuit();
        let db = Database {
            transactions: vec![
                LabeledTransaction {
                    items: vec![true, true],
                    label: Some(true),
                },
                LabeledTransaction {
                    items: vec![true, false],
                    label: Some(false),
                },
                LabeledTransaction {
                    items: vec![false, true],
                    label: Some(false),
                },
                LabeledTransaction {
                    items: vec![false, false],
                    label: Some(false),
                },
            ],
        };
        assert_eq!(compute_error(&c, &ParameterSet::new(), &db), 0);
    }

    #[test]
    fn test_compute_error_counts_mismatches() {
        // AND(x0, x1): labels are all true → 3 of 4 are wrong
        let c = and_circuit();
        let db = Database {
            transactions: vec![
                LabeledTransaction {
                    items: vec![true, true],
                    label: Some(true),
                },
                LabeledTransaction {
                    items: vec![true, false],
                    label: Some(true),
                }, // mismatch
                LabeledTransaction {
                    items: vec![false, true],
                    label: Some(true),
                }, // mismatch
                LabeledTransaction {
                    items: vec![false, false],
                    label: Some(true),
                }, // mismatch
            ],
        };
        assert_eq!(compute_error(&c, &ParameterSet::new(), &db), 3);
    }
}

/// Random-circuit generator shared by property tests.
#[cfg(test)]
pub(crate) mod testgen {
    use super::*;
    use crate::circuit::circuit::CircuitBuilder;

    /// SplitMix64 — tiny deterministic RNG for building random circuits from a seed.
    pub struct Rng(pub u64);

    impl Rng {
        pub fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        pub fn below(&mut self, n: usize) -> usize {
            (self.next_u64() % n as u64) as usize
        }
    }

    /// A random circuit over `m ≥ 1` items with `n_gates` gates of every kind.
    /// The root is the last gate.
    pub fn random_circuit(seed: u64, m: usize, n_gates: usize) -> Circuit {
        let mut r = Rng(seed);
        let mut b = CircuitBuilder::new();
        let mut pool: Vec<NodeId> = (0..m)
            .map(|item| b.add_node(Node::Input { item }))
            .collect();
        let mut root = pool[0];
        for _ in 0..n_gates {
            let arity = 1 + r.below(3);
            let mut picks = Vec::with_capacity(arity);
            for _ in 0..arity {
                picks.push(pool[r.below(pool.len())]);
            }
            let kind = r.below(7);
            let fresh = |b: &mut CircuitBuilder, k: usize| -> Vec<NodeId> {
                (0..k).map(|_| b.add_param()).collect()
            };
            let node = match kind {
                0 => Node::And { children: picks },
                1 => Node::Or { children: picks },
                2 => Node::Not { child: picks[0] },
                3 => Node::SelectableOr {
                    params: fresh(&mut b, arity),
                    inputs: picks,
                },
                4 => Node::SelectableAnd {
                    params: fresh(&mut b, arity),
                    inputs: picks,
                },
                5 => Node::SoftGate {
                    params: fresh(&mut b, arity),
                    inputs: picks,
                    threshold: Threshold::Fixed(r.below(arity + 1)),
                },
                _ => {
                    let alpha = fresh(&mut b, r.below(arity + 1));
                    Node::SoftGate {
                        params: fresh(&mut b, arity),
                        inputs: picks,
                        threshold: Threshold::Learned(alpha),
                    }
                }
            };
            root = b.add_node(node);
            pool.push(root);
        }
        b.build(root)
    }
}

#[cfg(test)]
mod more_tests {
    use super::testgen::random_circuit;
    use super::*;
    use crate::circuit::circuit::CircuitBuilder;
    use crate::data::database::LabeledTransaction;
    use proptest::prelude::*;

    /// Exhaustive truth tables of the macro gates over 2 params × 2 inputs.
    #[test]
    fn test_macro_gates_truth_tables() {
        for kind in 0..3 {
            let mut b = CircuitBuilder::new();
            let p = [b.add_param(), b.add_param()];
            let x = [
                b.add_node(Node::Input { item: 0 }),
                b.add_node(Node::Input { item: 1 }),
            ];
            let (params, inputs) = (p.to_vec(), x.to_vec());
            let root = b.add_node(match kind {
                0 => Node::SelectableOr { params, inputs },
                1 => Node::SelectableAnd { params, inputs },
                _ => Node::SoftGate {
                    params,
                    inputs,
                    threshold: Threshold::Fixed(2),
                },
            });
            let c = b.build(root);
            for mask in 0..16u32 {
                let (w, v) = (
                    [mask & 1 != 0, mask & 2 != 0],
                    [mask & 4 != 0, mask & 8 != 0],
                );
                let ps = ParameterSet::from_ids((0..2).filter(|&i| w[i]).map(|i| p[i]));
                let expected = match kind {
                    0 => (w[0] && v[0]) || (w[1] && v[1]),
                    1 => (!w[0] || v[0]) && (!w[1] || v[1]),
                    _ => ((w[0] && v[0]) as usize + (w[1] && v[1]) as usize) >= 2,
                };
                assert_eq!(
                    eval_circuit(&c, &ps, &v),
                    expected,
                    "gate {} mask {:04b}",
                    kind,
                    mask
                );
            }
        }
    }

    #[test]
    fn test_learned_threshold_counts_on_params() {
        let mut b = CircuitBuilder::new();
        let w: Vec<_> = (0..3).map(|_| b.add_param()).collect();
        let x: Vec<_> = (0..3)
            .map(|item| b.add_node(Node::Input { item }))
            .collect();
        let t: Vec<_> = (0..3).map(|_| b.add_param()).collect();
        let sg = b.add_node(Node::SoftGate {
            params: w.clone(),
            inputs: x,
            threshold: Threshold::Learned(t.clone()),
        });
        let c = b.build(sg);
        // All 3 items selected, α = 2: needs at least 2 of the 3 items.
        let ps = ParameterSet::from_ids(w.iter().copied().chain([t[0], t[2]]));
        assert!(eval_circuit(&c, &ps, &[true, true, false]));
        assert!(!eval_circuit(&c, &ps, &[true, false, false]));
    }

    #[test]
    fn test_bmf_training_set_expands_cells() {
        let db = Database {
            transactions: vec![
                LabeledTransaction {
                    items: vec![true, false, true],
                    label: None,
                },
                LabeledTransaction {
                    items: vec![false, false, true],
                    label: None,
                },
            ],
        };
        let ts = TrainingSet::new(
            CircuitKind::MatrixFactorization {
                n_rows: 2,
                n_cols: 3,
            },
            &db,
        );
        assert_eq!(ts.n_examples(), 6);
        assert_eq!(ts.n_inputs(), 5);
        // Cell (1, 2): row indicator 1 and column indicator 2 are on.
        assert_eq!(ts.example(5), vec![false, true, false, false, true]);
        assert_eq!(ts.targets().iter_ones().collect::<Vec<_>>(), vec![0, 2, 5]);
    }

    #[test]
    fn test_clustering_targets_are_all_true() {
        let db = Database {
            transactions: vec![
                LabeledTransaction {
                    items: vec![true],
                    label: None
                };
                3
            ],
        };
        let ts = TrainingSet::new(CircuitKind::Clustering, &db);
        assert_eq!(ts.targets().count_ones(), 3);
    }

    fn database(rows: &[(Vec<bool>, bool)], m: usize) -> Database {
        Database {
            transactions: rows
                .iter()
                .map(|(items, label)| LabeledTransaction {
                    items: items[..m].to_vec(),
                    label: Some(*label),
                })
                .collect(),
        }
    }

    fn params_from_mask(c: &Circuit, mask: u64) -> ParameterSet {
        ParameterSet::from_ids(
            c.param_node_ids()
                .into_iter()
                .enumerate()
                .filter(|(i, _)| (mask >> (i % 64)) & 1 == 1)
                .map(|(_, p)| p),
        )
    }

    proptest! {
        /// The bitset evaluator agrees with per-transaction `eval_circuit`, and 0 ≤ error ≤ |D|.
        #[test]
        fn proptest_compute_error_matches_scalar_eval(
            seed in any::<u64>(),
            m in 1usize..5,
            gates in 1usize..12,
            mask in any::<u64>(),
            rows in proptest::collection::vec((proptest::collection::vec(any::<bool>(), 4), any::<bool>()), 0..12),
        ) {
            let c = random_circuit(seed, m, gates);
            let db = database(&rows, m);
            let ps = params_from_mask(&c, mask);
            let expected = db.transactions.iter()
                .filter(|t| eval_circuit(&c, &ps, &t.items) != t.label.unwrap())
                .count();
            let err = compute_error(&c, &ps, &db);
            prop_assert_eq!(err, expected);
            prop_assert!(err <= db.len());
        }

        /// `try_flip` scores exactly what a full re-evaluation with the flipped param gives.
        #[test]
        fn proptest_try_flip_matches_full_recompute(
            seed in any::<u64>(),
            m in 1usize..5,
            gates in 1usize..12,
            mask in any::<u64>(),
            rows in proptest::collection::vec((proptest::collection::vec(any::<bool>(), 4), any::<bool>()), 1..12),
        ) {
            let c = random_circuit(seed, m, gates);
            let db = database(&rows, m);
            let ps = params_from_mask(&c, mask);
            let ts = TrainingSet::new(c.kind, &db);
            let mut ev = BitEvaluator::new(&c, &ts, &ps);
            for p in c.param_node_ids() {
                let later: Vec<NodeId> = (p + 1..c.len()).collect();
                let flipped = ev.try_flip(p, &later, |ev, ov| ev.error(ov));
                let mut ps2 = ps.clone();
                if ps2.contains(p) { ps2.remove(p) } else { ps2.insert(p) }
                prop_assert_eq!(flipped, compute_error(&c, &ps2, &db));
            }
            prop_assert_eq!(ev.error(&Overlay::new()), compute_error(&c, &ps, &db));
        }
    }
}
