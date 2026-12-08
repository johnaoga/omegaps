//! Example: Rule List Learning with soft rules (Section 7) on D1.
//!
//! A soft rule fires when at least α of its selected items are present; α is learned.
//! Soft gates are meant for the MIP solver: from the empty start, a greedy step can only
//! flip one param, but making a soft rule useful needs an item and α to change together.
//!
//! Run: `cargo run --example soft_rules --features mip`
//! (without `--features mip` it falls back to the greedy solver)

use omegaps::data::loader::load_dat;
use omegaps::problems::{describe, rule_learning};
use omegaps::solvers::greedy::{solve_greedy, GreedyConfig};
use omegaps::Problem;

fn main() {
    let db = load_dat("examples/data/d1.dat", true).expect("examples/data/d1.dat must exist");

    println!(
        "Dataset D1: {} transactions, {} items",
        db.len(),
        db.num_items()
    );

    let k = 2;
    let circuit = rule_learning::build_soft_circuit(db.num_items(), k);
    println!(
        "\nSoft rule list circuit: k={}, {} nodes, {} params",
        k,
        circuit.len(),
        circuit.param_node_ids().len()
    );

    let result = if cfg!(feature = "mip") {
        println!("\nSolving with MIP (HiGHS)...");
        omegaps::solvers::mip::solve_mip(&circuit, &db, &Default::default())
            .expect("MIP solve failed")
    } else {
        println!("\nBuilt without `--features mip`: using the greedy solver.");
        solve_greedy(&circuit, &db, &GreedyConfig::default())
    };

    println!("\nResult:");
    for line in describe(Problem::RuleLearning, &circuit, &result.params) {
        println!("  {}", line);
    }
    println!("  Error: {}", result.error);
    if let Some(gap) = result.mip_gap {
        println!("  MIP gap: {:.4}", gap);
    }
}
