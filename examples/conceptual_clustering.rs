//! Example: Conceptual Clustering on D1 (unlabeled).
//!
//! Run: `cargo run --example conceptual_clustering`

use omegaps::data::loader::load_dat;
use omegaps::problems::conceptual_clustering;
use omegaps::solvers::greedy::{solve_greedy, GreedyConfig};

fn main() {
    // Load D1 without labels (unsupervised clustering).
    let db = load_dat("examples/data/d1.dat", false).expect("examples/data/d1.dat must exist");

    println!(
        "Dataset D1 (unlabeled): {} transactions, {} items",
        db.len(),
        db.num_items()
    );

    let k = 2;
    let circuit = conceptual_clustering::build_circuit(db.num_items(), k);
    println!(
        "\nCC circuit: k={}, {} nodes, {} params",
        k,
        circuit.len(),
        circuit.param_node_ids().len()
    );

    // CC starts with all params = 1 (all-ones initialisation).
    let config = GreedyConfig {
        start_all_on: true,
        ..Default::default()
    };
    let result = solve_greedy(&circuit, &db, &config);

    println!("\nGreedy result:");
    for line in omegaps::problems::describe(
        omegaps::Problem::ConceptualClustering,
        &circuit,
        &result.params,
    ) {
        println!("  {}", line);
    }
    println!(
        "  CC error (transactions covered by ≠ 1 cluster): {}",
        result.error
    );
    println!("  Params: {:?}", {
        let mut ids: Vec<_> = result.params.0.iter().copied().collect();
        ids.sort();
        ids
    });
}
