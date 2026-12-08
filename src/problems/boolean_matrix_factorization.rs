//! Boolean Matrix Factorization (BMF) circuit builder.
//!
//! Architecture: given an m×n binary matrix M, BMF finds k binary rank-1 matrices
//! whose Boolean OR approximates M. This is modelled by:
//! - k SelectableAnd nodes (each is one rank-1 component: a row-pattern AND col-pattern)
//! - An OR gate combining them (reconstruction of cell (t,i))
//!
//! The database expansion: each original cell (t, i) becomes a training example.
//! Row memberships are row params; column memberships are col params.
//! Greedy init: W = all params.
//! Warning: Mush dataset reaches ~967K rows after expansion.
//!
//! See specs.md § Boolean Matrix Factorization.

use crate::circuit::circuit::{Circuit, CircuitBuilder, CircuitKind, ParameterSet};
use crate::circuit::node::Node;
use crate::dsl::builder::input_layer;

/// Build the BMF circuit for a matrix with `m` rows, `n` columns, and `k` factors.
///
/// Inputs are the one-hot indicators of a cell (t, i): items `0..m` for the row and
/// `m..m+n` for the column (see [`CircuitKind::MatrixFactorization`]). Factor j is
/// `A_j(t) ∧ B_j(i)` where `A_j` and `B_j` are SelectableOr nodes over the row and
/// column indicators; the root is the OR of the k factors (the Boolean product A∘B).
///
/// Params, created factor by factor, are `m` row params (on = row in factor) followed
/// by `n` column params that pass through a ¬ node (on = column *not* in factor). With
/// all params on, every factor has all rows but no column, i.e. is empty: the all-ones
/// greedy start then grows factors one column at a time and prunes their rows. (If the
/// column params were not negated, all-on would make the k factors identical full
/// blocks, and no single flip could ever change the reconstruction.)
///
/// # Arguments
/// * `m` - Number of row items (row-membership parameters).
/// * `n` - Number of column items (column-membership parameters).
/// * `k` - Number of rank-1 factors (components).
///
/// # Returns
/// A `Circuit` encoding the BMF learning problem.
pub fn build_circuit(m: usize, n: usize, k: usize) -> Circuit {
    let mut b = CircuitBuilder::new();
    let indicators = input_layer(&mut b, m + n);
    let (rows, cols) = indicators.node_ids.split_at(m);
    let factors: Vec<_> = (0..k)
        .map(|_| {
            let row_params: Vec<_> = (0..m).map(|_| b.add_param()).collect();
            let col_params: Vec<_> = (0..n).map(|_| b.add_param()).collect();
            let col_in: Vec<_> = col_params
                .iter()
                .map(|&p| b.add_node(Node::Not { child: p }))
                .collect();
            let a = b.add_node(Node::SelectableOr {
                params: row_params,
                inputs: rows.to_vec(),
            });
            let bb = b.add_node(Node::SelectableOr {
                params: col_in,
                inputs: cols.to_vec(),
            });
            b.add_node(Node::And {
                children: vec![a, bb],
            })
        })
        .collect();
    let root = b.add_node(Node::Or { children: factors });
    b.build_with_kind(
        root,
        CircuitKind::MatrixFactorization {
            n_rows: m,
            n_cols: n,
        },
    )
}

/// One learned rank-1 factor: the rows and columns it covers (0-based).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Factor {
    pub rows: Vec<usize>,
    pub cols: Vec<usize>,
}

/// Decode the factors of a circuit built by [`build_circuit`].
///
/// # Panics
/// Panics if `circuit` is not a BMF circuit.
pub fn factors(circuit: &Circuit, params: &ParameterSet) -> Vec<Factor> {
    let CircuitKind::MatrixFactorization { n_rows, n_cols } = circuit.kind else {
        panic!("not a BMF circuit");
    };
    let ps = circuit.param_node_ids();
    let per_factor = n_rows + n_cols;
    if per_factor == 0 {
        return Vec::new();
    }
    ps.chunks(per_factor)
        .map(|chunk| Factor {
            rows: (0..n_rows).filter(|&t| params.contains(chunk[t])).collect(),
            cols: (0..n_cols)
                .filter(|&i| !params.contains(chunk[n_rows + i]))
                .collect(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::circuit::eval::compute_error;
    use crate::data::loader::parse_dat_str;

    #[test]
    fn test_bmf_circuit_builds_without_panic() {
        let _ = build_circuit(3, 4, 2);
    }

    #[test]
    fn test_bmf_param_count() {
        let c = build_circuit(3, 4, 2);
        assert_eq!(c.param_node_ids().len(), 2 * (3 + 4));
    }

    /// Params setting factor j to the given rows × cols.
    fn params_for(c: &Circuit, factors: &[(&[usize], &[usize])]) -> ParameterSet {
        let CircuitKind::MatrixFactorization { n_rows, n_cols } = c.kind else {
            unreachable!()
        };
        let ps = c.param_node_ids();
        let mut on = ParameterSet::new();
        for (j, (rows, cols)) in factors.iter().enumerate() {
            let base = j * (n_rows + n_cols);
            rows.iter().for_each(|&t| on.insert(ps[base + t]));
            (0..n_cols)
                .filter(|i| !cols.contains(i))
                .for_each(|i| on.insert(ps[base + n_rows + i]));
        }
        on
    }

    #[test]
    fn test_bmf_exact_factorisation_has_zero_error() {
        let db = parse_dat_str("1 1 0\n1 1 0\n0 0 1\n", false).unwrap();
        let c = build_circuit(3, 3, 2);
        let ps = params_for(&c, &[(&[0, 1], &[0, 1]), (&[2], &[2])]);
        assert_eq!(compute_error(&c, &ps, &db), 0);
        assert_eq!(
            factors(&c, &ps),
            vec![
                Factor {
                    rows: vec![0, 1],
                    cols: vec![0, 1]
                },
                Factor {
                    rows: vec![2],
                    cols: vec![2]
                }
            ]
        );
    }

    #[test]
    fn test_bmf_all_on_reconstructs_zero_matrix() {
        let db = parse_dat_str("1 1 0\n1 0 0\n", false).unwrap();
        let c = build_circuit(2, 3, 2);
        let all = ParameterSet::from_ids(c.param_node_ids());
        assert_eq!(compute_error(&c, &all, &db), 3, "error = number of ones");
    }
}
