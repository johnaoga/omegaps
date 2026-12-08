//! Example: Pattern Decision Tree on D1.
//!
//! Run: `cargo run --example pattern_decision_tree`

use omegaps::data::loader::load_dat;
use omegaps::problems::pattern_decision_tree;
use omegaps::solvers::greedy::{solve_greedy, GreedyConfig};

fn main() {
    let db = load_dat("examples/data/d1.dat", true).expect("examples/data/d1.dat must exist");

    println!(
        "Dataset D1: {} transactions, {} items",
        db.len(),
        db.num_items()
    );

    let depth = 2; // 2^depth = 4 leaves
    let circuit = pattern_decision_tree::build_circuit(db.num_items(), depth);
    println!(
        "\nPDT circuit: depth={}, {} nodes, {} params",
        depth,
        circuit.len(),
        circuit.param_node_ids().len()
    );

    let config = GreedyConfig {
        or_root_optimisation: true,
        ..Default::default()
    };
    let result = solve_greedy(&circuit, &db, &config);

    println!("\nGreedy result:");
    for line in omegaps::problems::describe(
        omegaps::Problem::PatternDecisionTree,
        &circuit,
        &result.params,
    ) {
        println!("  {}", line);
    }
    println!("  Error:  {}", result.error);
    println!("  Params: {:?}", {
        let mut ids: Vec<_> = result.params.0.iter().copied().collect();
        ids.sort();
        ids
    });
}
