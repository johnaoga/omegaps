//! Core data types: Boolean transactions and labelled datasets.
//!
//! See specs.md § Data Types.

/// A Boolean item vector (one transaction / row in the dataset).
/// `true` means the item is present; `false` means absent.
pub type Transaction = Vec<bool>;

/// A transaction with an optional class label.
#[derive(Debug, Clone, PartialEq)]
pub struct LabeledTransaction {
    /// The Boolean item vector.
    pub items: Transaction,
    /// The class label: `Some(true)` = positive, `Some(false)` = negative,
    /// `None` = unlabeled (used in unsupervised problems like CC/BMF).
    pub label: Option<bool>,
}

/// A Boolean database: a collection of (transaction, label) pairs.
#[derive(Debug, Clone)]
pub struct Database {
    pub transactions: Vec<LabeledTransaction>,
}

impl Database {
    pub fn new() -> Self {
        Self {
            transactions: Vec::new(),
        }
    }

    /// Total number of transactions.
    pub fn len(&self) -> usize {
        self.transactions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.transactions.is_empty()
    }

    /// Number of items (columns) in the first transaction, or 0 if empty.
    pub fn num_items(&self) -> usize {
        self.transactions
            .first()
            .map(|t| t.items.len())
            .unwrap_or(0)
    }

    /// Number of transactions with a positive label.
    pub fn num_positive(&self) -> usize {
        self.transactions
            .iter()
            .filter(|t| t.label == Some(true))
            .count()
    }

    /// Number of transactions with a negative label.
    pub fn num_negative(&self) -> usize {
        self.transactions
            .iter()
            .filter(|t| t.label == Some(false))
            .count()
    }
}

impl Default for Database {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_db() -> Database {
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
            ],
        }
    }

    #[test]
    fn test_len() {
        assert_eq!(small_db().len(), 3);
    }

    #[test]
    fn test_num_items() {
        assert_eq!(small_db().num_items(), 2);
    }

    #[test]
    fn test_num_positive() {
        assert_eq!(small_db().num_positive(), 2);
    }

    #[test]
    fn test_num_negative() {
        assert_eq!(small_db().num_negative(), 1);
    }

    #[test]
    fn test_empty_database() {
        let db = Database::new();
        assert!(db.is_empty());
        assert_eq!(db.num_items(), 0);
    }
}
