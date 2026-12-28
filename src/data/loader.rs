//! CP4IM dataset loader.
//!
//! Format (`.dat` files):
//! - Lines starting with `#` are comments and are skipped.
//! - Each data row is a sequence of space-separated `0`/`1` values.
//! - The last column, if present and binary, is treated as the class label.
//! - If NO label column is specified at load time, all items are data items
//!   and labels are `None` (for unsupervised problems).
//!
//! See specs.md § Data Loading and `examples/data/d1.dat`.

use crate::data::database::{Database, LabeledTransaction};
use anyhow::{anyhow, bail, Context, Result};
use std::path::Path;

/// Load a CP4IM `.dat` file.
///
/// # Arguments
/// * `path`       - Path to the `.dat` file.
/// * `has_labels` - If `true`, the last column is stripped and used as the class label.
///   If `false`, all columns are data items and all labels are `None`.
///
/// # Errors
/// Returns an error if the file cannot be read or any line cannot be parsed.
pub fn load_dat(path: impl AsRef<Path>, has_labels: bool) -> Result<Database> {
    let path = path.as_ref();
    if path.extension().and_then(|e| e.to_str()) == Some("ombp") {
        return load_ombp(path, has_labels);
    }
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("cannot read dataset {}", path.display()))?;
    parse_dat_str(&content, has_labels)
        .with_context(|| format!("cannot parse dataset {}", path.display()))
}

/// Load a packed `.ombp` file: b"OMBP", u64 n, u64 m (little-endian), then n rows of m+1
/// bytes, the last one being the label (written by relax/omegaps_relax/ls.py::write_ombp).
pub fn load_ombp(path: &Path, has_labels: bool) -> Result<Database> {
    let buf =
        std::fs::read(path).with_context(|| format!("cannot read dataset {}", path.display()))?;
    if buf.len() < 20 || &buf[..4] != b"OMBP" {
        bail!("{}: not an OMBP file", path.display());
    }
    let n = u64::from_le_bytes(buf[4..12].try_into()?) as usize;
    let m = u64::from_le_bytes(buf[12..20].try_into()?) as usize;
    let body = &buf[20..];
    if body.len() != n * (m + 1) {
        bail!(
            "{}: expected {} bytes of rows, found {}",
            path.display(),
            n * (m + 1),
            body.len()
        );
    }
    let mut transactions = Vec::with_capacity(n);
    for row in body.chunks_exact(m + 1) {
        if has_labels {
            transactions.push(LabeledTransaction {
                items: row[..m].iter().map(|&b| b != 0).collect(),
                label: Some(row[m] != 0),
            });
        } else {
            transactions.push(LabeledTransaction {
                items: row.iter().map(|&b| b != 0).collect(),
                label: None,
            });
        }
    }
    Ok(Database { transactions })
}

/// Parse a `.dat`-format string directly (useful for tests without hitting the filesystem).
///
/// Same rules as `load_dat` but takes the file content as a string.
///
/// # Errors
/// Returns an error on a token other than `0`/`1`, or if rows have different lengths.
pub fn parse_dat_str(content: &str, has_labels: bool) -> Result<Database> {
    let mut transactions = Vec::new();
    let mut width: Option<usize> = None;
    for (lineno, raw) in content.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let values = line
            .split_whitespace()
            .map(|tok| match tok {
                "0" => Ok(false),
                "1" => Ok(true),
                _ => Err(anyhow!(
                    "line {}: expected 0 or 1, found {:?}",
                    lineno + 1,
                    tok
                )),
            })
            .collect::<Result<Vec<bool>>>()?;
        match width {
            None => width = Some(values.len()),
            Some(w) if w != values.len() => {
                bail!(
                    "line {}: expected {} values, found {}",
                    lineno + 1,
                    w,
                    values.len()
                )
            }
            Some(_) => {}
        }
        let tx = if has_labels {
            let (&label, items) = values.split_last().expect("non-empty line has a token");
            LabeledTransaction {
                items: items.to_vec(),
                label: Some(label),
            }
        } else {
            LabeledTransaction {
                items: values,
                label: None,
            }
        };
        transactions.push(tx);
    }
    Ok(Database { transactions })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
# comment line — should be ignored
1 0 1 1
0 1 0 0
1 1 1 1
"#;

    const SAMPLE_LABELED: &str = r#"
# comment
1 0 1 1
0 1 0 0
1 1 1 0
"#;

    #[test]
    fn test_parse_dat_str_skips_comments() {
        let db = parse_dat_str(SAMPLE, false).unwrap();
        assert_eq!(db.len(), 3, "three data rows, comment skipped");
    }

    #[test]
    fn test_parse_dat_str_no_labels_all_items_present() {
        let db = parse_dat_str(SAMPLE, false).unwrap();
        assert_eq!(db.num_items(), 4);
        assert!(db.transactions.iter().all(|t| t.label.is_none()));
    }

    #[test]
    fn test_parse_dat_str_with_labels_strips_last_column() {
        let db = parse_dat_str(SAMPLE_LABELED, true).unwrap();
        assert_eq!(
            db.num_items(),
            3,
            "last column is the label, 3 data items remain"
        );
    }

    #[test]
    fn test_parse_dat_str_with_labels_reads_label_correctly() {
        let db = parse_dat_str(SAMPLE_LABELED, true).unwrap();
        // Last column: 1, 0, 0
        assert_eq!(db.transactions[0].label, Some(true));
        assert_eq!(db.transactions[1].label, Some(false));
        assert_eq!(db.transactions[2].label, Some(false));
    }

    #[test]
    fn test_parse_dat_str_items_are_correct() {
        let db = parse_dat_str(SAMPLE, false).unwrap();
        assert_eq!(db.transactions[0].items, vec![true, false, true, true]);
        assert_eq!(db.transactions[1].items, vec![false, true, false, false]);
    }

    #[test]
    fn test_parse_dat_str_empty_lines_skipped() {
        let content = "\n\n# comment\n\n1 0\n\n0 1\n";
        let db = parse_dat_str(content, false).unwrap();
        assert_eq!(db.len(), 2);
    }

    #[test]
    fn test_parse_dat_str_rejects_non_binary_token() {
        assert!(parse_dat_str("1 0 2\n", false).is_err());
    }

    #[test]
    fn test_parse_dat_str_rejects_ragged_rows() {
        assert!(parse_dat_str("1 0 1\n1 0\n", false).is_err());
    }

    #[test]
    fn test_load_dat_file_d1() {
        // d1.dat is committed under examples/data/
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/data/d1.dat");
        let db = load_dat(path, true).expect("d1.dat should load successfully");
        assert!(!db.is_empty(), "d1.dat must have at least one row");
    }
}
