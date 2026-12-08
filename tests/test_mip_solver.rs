//! Integration tests for the MIP solver (requires `--features mip` and HiGHS).
//!
//! When compiled without the `mip` feature, only stub tests run.

#[cfg(not(feature = "mip"))]
use omegaps::circuit::circuit::CircuitBuilder;
#[cfg(not(feature = "mip"))]
use omegaps::circuit::node::Node;
#[cfg(not(feature = "mip"))]
use omegaps::data::database::{Database, LabeledTransaction};
use omegaps::solvers::mip::{solve_mip, MipConfig};

#[cfg(not(feature = "mip"))]
fn two_item_db() -> Database {
    Database {
        transactions: vec![
            LabeledTransaction {
                items: vec![true, false],
                label: Some(true),
            },
            LabeledTransaction {
                items: vec![false, true],
                label: Some(false),
            },
            LabeledTransaction {
                items: vec![true, true],
                label: Some(true),
            },
            LabeledTransaction {
                items: vec![false, false],
                label: Some(false),
            },
        ],
    }
}

#[test]
#[cfg(not(feature = "mip"))]
fn test_mip_errors_without_feature_flag() {
    let mut b = CircuitBuilder::new();
    let i0 = b.add_node(Node::Input { item: 0 });
    let c = b.build(i0);
    let res = solve_mip(&c, &two_item_db(), &MipConfig::default());
    assert!(res.is_err(), "should return Err when mip feature is absent");
    let msg = res.unwrap_err().to_string();
    assert!(
        msg.contains("mip"),
        "error message should mention the feature"
    );
}

#[test]
#[cfg(feature = "mip")]
fn test_mip_cl_k1_perfect_separation() {
    // A SelectableOr with one pattern over item 0 should achieve error 0 on a separable dataset.
    use omegaps::data::loader::parse_dat_str;
    use omegaps::problems::concept_learning;

    let db = parse_dat_str("1 0 1\n1 1 1\n0 1 0\n0 0 0\n", true).unwrap();
    let circuit = concept_learning::build_circuit(db.num_items(), 1);
    let result = solve_mip(&circuit, &db, &MipConfig::default()).unwrap();
    assert_eq!(
        result.error, 0,
        "MIP should find error=0 for a perfectly separable 1-pattern problem"
    );
}

#[test]
#[cfg(feature = "mip")]
fn test_mip_reports_gap() {
    use omegaps::data::loader::parse_dat_str;
    use omegaps::problems::concept_learning;

    let db = parse_dat_str("1 0 1\n0 1 0\n", true).unwrap();
    let circuit = concept_learning::build_circuit(db.num_items(), 1);
    let result = solve_mip(&circuit, &db, &MipConfig::default()).unwrap();
    // A tiny problem should be solved to optimality.
    assert!(result.mip_gap.is_some(), "MIP should report a gap");
    assert!(
        result.mip_gap.unwrap() < 1e-3,
        "gap should be near 0 for small problem"
    );
}

#[test]
#[cfg(feature = "mip")]
fn test_mip_cl_k3_on_d1_error_at_most_1() {
    use omegaps::data::loader::parse_dat_str;
    use omegaps::problems::concept_learning;

    let d1 = "1 1 1 0 0 1\n0 1 1 0 1 1\n1 0 0 1 0 1\n1 1 0 1 0 1\n0 0 0 0 0 0\n1 1 1 1 1 0\n0 0 1 0 1 0\n";
    let db = parse_dat_str(d1, true).unwrap();
    let circuit = concept_learning::build_circuit(db.num_items(), 3);
    let result = solve_mip(&circuit, &db, &MipConfig::default()).unwrap();
    assert!(
        result.error <= 1,
        "MIP CL k=3 on D1: expected error ≤ 1, got {}",
        result.error
    );
}
