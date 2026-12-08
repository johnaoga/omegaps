//! Example: Concept Learning on D1.
//!
//! Paper Example 2: k=3 patterns on D1 → error ≤ 1.
//! Expected output: best params, error ≤ 1.
//!
//! Run: `cargo run --example concept_learning`

use omegaps::data::loader::load_dat;
use omegaps::problems::concept_learning;
use omegaps::solvers::greedy::{solve_greedy, GreedyConfig};

fn main() {
    let db = load_dat("examples/data/d1.dat", true).expect("examples/data/d1.dat must exist");

    println!(
        "Dataset D1: {} transactions, {} items",
        db.len(),
        db.num_items()
    );
    println!("  Positive: {}", db.num_positive());
    println!("  Negative: {}", db.num_negative());

    let k = 3;
    let circuit = concept_learning::build_circuit(db.num_items(), k);
    println!(
        "\nConcept Learning circuit: k={}, {} nodes, {} params",
        k,
        circuit.len(),
        circuit.param_node_ids().len()
    );

    let result = solve_greedy(&circuit, &db, &GreedyConfig::default());
    println!("\nGreedy result:");
    for line in
        omegaps::problems::describe(omegaps::Problem::ConceptLearning, &circuit, &result.params)
    {
        println!("  {}", line);
    }
    println!("  Error:  {}", result.error);
    println!("  Params: {:?}", {
        let mut ids: Vec<_> = result.params.0.iter().copied().collect();
        ids.sort();
        ids
    });

    assert!(
        result.error <= 1,
        "Expected error ≤ 1 (paper Example 2), got {}",
        result.error
    );
    println!("\n✓ Paper Example 2 satisfied: error ≤ 1 for k=3 on D1");
}
