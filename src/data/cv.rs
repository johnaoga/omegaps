//! Stratified k-fold cross-validation splits.
//!
//! Splits are deterministic for a given seed (specs.md fixes the seed to 42) and do not
//! depend on any external RNG crate, so results are reproducible across machines.

use crate::data::database::Database;

/// The seed used for all CV splits (specs.md § Decisions Log).
pub const CV_SEED: u64 = 42;

/// SplitMix64: small, fast, deterministic PRNG.
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Fisher–Yates shuffle.
    pub fn shuffle<T>(&mut self, xs: &mut [T]) {
        for i in (1..xs.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            xs.swap(i, j);
        }
    }
}

/// Split transaction indices into `k` stratified folds (the test set of each fold).
///
/// Positives, negatives and unlabelled transactions are shuffled separately and dealt
/// round-robin, so every fold has (almost) the same class ratio. Each fold is sorted.
///
/// # Panics
/// Panics if `k < 2` or `k > database.len()`.
pub fn stratified_folds(database: &Database, k: usize, seed: u64) -> Vec<Vec<usize>> {
    assert!(k >= 2, "cross-validation needs at least 2 folds");
    assert!(
        k <= database.len(),
        "{} folds but only {} transactions",
        k,
        database.len()
    );
    let mut rng = SplitMix64::new(seed);
    let mut groups: [Vec<usize>; 3] = Default::default();
    for (t, tx) in database.transactions.iter().enumerate() {
        let g = match tx.label {
            Some(true) => 0,
            Some(false) => 1,
            None => 2,
        };
        groups[g].push(t);
    }
    let mut folds = vec![Vec::new(); k];
    let mut next = 0;
    for group in &mut groups {
        rng.shuffle(group);
        for &t in group.iter() {
            folds[next % k].push(t);
            next += 1;
        }
    }
    for fold in &mut folds {
        fold.sort_unstable();
    }
    folds
}

/// The sub-database made of the given transaction indices (in that order).
pub fn subset(database: &Database, indices: &[usize]) -> Database {
    Database {
        transactions: indices
            .iter()
            .map(|&t| database.transactions[t].clone())
            .collect(),
    }
}

/// The indices `0..n` that are not in `fold` (which must be sorted).
pub fn complement(n: usize, fold: &[usize]) -> Vec<usize> {
    (0..n).filter(|t| fold.binary_search(t).is_err()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::database::LabeledTransaction;

    fn db(pos: usize, neg: usize) -> Database {
        let tx = |label| LabeledTransaction {
            items: vec![true],
            label: Some(label),
        };
        Database {
            transactions: (0..pos)
                .map(|_| tx(true))
                .chain((0..neg).map(|_| tx(false)))
                .collect(),
        }
    }

    #[test]
    fn test_folds_partition_all_transactions() {
        let d = db(13, 7);
        let folds = stratified_folds(&d, 5, CV_SEED);
        let mut all: Vec<usize> = folds.iter().flatten().copied().collect();
        all.sort_unstable();
        assert_eq!(all, (0..20).collect::<Vec<_>>());
    }

    #[test]
    fn test_folds_are_stratified() {
        let d = db(10, 10);
        for fold in stratified_folds(&d, 5, CV_SEED) {
            let pos = fold
                .iter()
                .filter(|&&t| d.transactions[t].label == Some(true))
                .count();
            assert_eq!(pos, 2);
            assert_eq!(fold.len(), 4);
        }
    }

    #[test]
    fn test_folds_are_deterministic() {
        let d = db(9, 6);
        assert_eq!(
            stratified_folds(&d, 3, CV_SEED),
            stratified_folds(&d, 3, CV_SEED)
        );
    }

    #[test]
    fn test_complement() {
        assert_eq!(complement(5, &[1, 3]), vec![0, 2, 4]);
    }
}
