//! Example: Boolean Matrix Factorization on D2.
//!
//! Paper Example 6: k=2 factors on D2 → error=2.
//!
//! Run: `cargo run --example boolean_matrix_factorization`

use omegaps::data::loader::load_dat;
use omegaps::problems::boolean_matrix_factorization;
use omegaps::solvers::greedy::{solve_greedy, GreedyConfig};

fn main() {
    // D2: 5×5 matrix; no label column.
    let db = load_dat("examples/data/d2.dat", false).expect("examples/data/d2.dat must exist");

    let (n_rows, n_cols) = (db.len(), db.num_items());
    println!("Dataset D2: {}×{} binary matrix", n_rows, n_cols);

    let k = 2;
    // BMF circuit operates on a cell-expanded database (n_rows × n_cols cells).
    // The build_circuit takes (m=n_rows, n=n_cols, k).
    let circuit = boolean_matrix_factorization::build_circuit(n_rows, n_cols, k);
    println!(
        "\nBMF circuit: k={}, {} nodes, {} params",
        k,
        circuit.len(),
        circuit.param_node_ids().len()
    );

    // BMF greedy starts with all params on (all-ones initialisation).
    let config = GreedyConfig {
        start_all_on: true,
        ..Default::default()
    };
    let result = solve_greedy(&circuit, &db, &config);

    println!("\nGreedy result:");
    for line in omegaps::problems::describe(
        omegaps::Problem::BooleanMatrixFactorization,
        &circuit,
        &result.params,
    ) {
        println!("  {}", line);
    }
    println!("  Error (reconstruction error): {}", result.error);
    assert!(
        result.error <= 2,
        "Paper Example 6: expected error=2, got {}",
        result.error
    );
    println!("\n✓ Paper Example 6 satisfied: error ≤ 2 for k=2 on D2");
}
