//! Integration tests for the CP4IM data loader.

use omegaps::data::loader::{load_dat, parse_dat_str};

const D1_SAMPLE: &str = r#"
# D1 — small concept-learning dataset (from paper Example 2)
1 1 1 0 0 1
0 1 1 0 1 1
1 0 0 1 0 1
1 1 0 1 0 1
0 0 0 0 0 0
1 1 1 1 1 0
0 0 1 0 1 0
"#;

// Same but with class label as the last column
const D1_LABELED: &str = r#"
# D1 labeled
1 1 1 0 0 1
0 1 1 0 1 1
1 0 0 1 0 1
1 1 0 1 0 1
0 0 0 0 0 0
1 1 1 1 1 0
0 0 1 0 1 0
"#;

// ---------------------------------------------------------------------------
// parse_dat_str — no labels
// ---------------------------------------------------------------------------

#[test]
fn test_parse_no_labels_row_count() {
    let db = parse_dat_str(D1_SAMPLE, false).unwrap();
    assert_eq!(db.len(), 7, "7 data rows");
}

#[test]
fn test_parse_no_labels_item_count() {
    let db = parse_dat_str(D1_SAMPLE, false).unwrap();
    assert_eq!(db.num_items(), 6, "6 items per row");
}

#[test]
fn test_parse_no_labels_all_unlabeled() {
    let db = parse_dat_str(D1_SAMPLE, false).unwrap();
    assert!(db.transactions.iter().all(|t| t.label.is_none()));
}

#[test]
fn test_parse_first_row_values() {
    let db = parse_dat_str(D1_SAMPLE, false).unwrap();
    assert_eq!(
        db.transactions[0].items,
        vec![true, true, true, false, false, true]
    );
}

// ---------------------------------------------------------------------------
// parse_dat_str — with labels
// ---------------------------------------------------------------------------

#[test]
fn test_parse_labeled_strips_last_column() {
    let db = parse_dat_str(D1_LABELED, true).unwrap();
    assert_eq!(
        db.num_items(),
        5,
        "last column is label; 5 data items remain"
    );
}

#[test]
fn test_parse_labeled_reads_labels_correctly() {
    let db = parse_dat_str(D1_LABELED, true).unwrap();
    // Last column of D1_LABELED: 1,1,1,1,0,0,0
    let labels: Vec<_> = db.transactions.iter().map(|t| t.label).collect();
    assert_eq!(labels[0], Some(true));
    assert_eq!(labels[4], Some(false));
    assert_eq!(labels[5], Some(false));
    assert_eq!(labels[6], Some(false));
}

// ---------------------------------------------------------------------------
// Comment and blank-line handling
// ---------------------------------------------------------------------------

#[test]
fn test_comment_lines_skipped() {
    let content = "# full comment\n1 0\n# another\n0 1\n";
    let db = parse_dat_str(content, false).unwrap();
    assert_eq!(db.len(), 2);
}

#[test]
fn test_blank_lines_skipped() {
    let content = "\n1 0\n\n\n0 1\n\n";
    let db = parse_dat_str(content, false).unwrap();
    assert_eq!(db.len(), 2);
}

// ---------------------------------------------------------------------------
// load_dat — filesystem
// ---------------------------------------------------------------------------

#[test]
fn test_load_d1_dat() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/data/d1.dat");
    let db = load_dat(path, true).expect("d1.dat must load");
    assert!(!db.is_empty(), "d1.dat is not empty");
    assert!(db.num_items() > 0, "d1.dat has at least one item");
}

#[test]
fn test_load_d2_dat() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/data/d2.dat");
    let db = load_dat(path, false).expect("d2.dat must load");
    assert!(!db.is_empty(), "d2.dat is not empty");
}

#[test]
fn test_load_nonexistent_file_returns_error() {
    let res = load_dat("/nonexistent/path/file.dat", false);
    assert!(
        res.is_err(),
        "loading a nonexistent file must return an error"
    );
}
