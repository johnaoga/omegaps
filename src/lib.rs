//! omegaps — Boolean circuit DSL for pattern-set mining.
//!
//! Implements the ΩPs-DSL from "Modeling Pattern Set Mining using Boolean Circuits"
//! (Aoga, Nijssen, Schaus — UCLouvain).
//!
//! # Quickstart
//!
//! ```rust,no_run
//! use omegaps::problems::concept_learning;
//! use omegaps::data::loader::load_dat;
//! use omegaps::solvers::greedy::{GreedyConfig, solve_greedy};
//!
//! let db = load_dat("examples/data/d1.dat", true).unwrap();
//! let circuit = concept_learning::build_circuit(db.num_items(), 3);
//! let result = solve_greedy(&circuit, &db, &GreedyConfig::default());
//! println!("Error: {}", result.error);
//! ```

pub mod circuit;
pub mod data;
pub mod dsl;
pub mod problems;
pub mod solvers;

// Re-export frequently used types.
pub use circuit::circuit::{Circuit, CircuitBuilder, CircuitKind, ParameterSet};
pub use circuit::node::{Node, NodeId, Threshold};
pub use data::database::{Database, LabeledTransaction, Transaction};
pub use problems::Problem;
pub use solvers::result::SolverResult;
pub use solvers::{GreedySolver, MipSolver, Solver};
