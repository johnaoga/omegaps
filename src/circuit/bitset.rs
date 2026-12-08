//! A minimal fixed-length bitset used to evaluate a circuit on all examples at once.
//!
//! Bit `e` of a node's bitset is the node's value on example `e`. Invariant: bits at
//! positions `>= len` are always zero, so `count_ones` and comparisons stay exact.

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BitSet {
    words: Vec<u64>,
    len: usize,
}

impl BitSet {
    pub fn zeros(len: usize) -> Self {
        Self {
            words: vec![0; len.div_ceil(64)],
            len,
        }
    }

    pub fn ones(len: usize) -> Self {
        let mut s = Self {
            words: vec![!0; len.div_ceil(64)],
            len,
        };
        s.clear_tail();
        s
    }

    pub fn constant(len: usize, value: bool) -> Self {
        if value {
            Self::ones(len)
        } else {
            Self::zeros(len)
        }
    }

    pub fn from_fn(len: usize, mut f: impl FnMut(usize) -> bool) -> Self {
        let mut s = Self::zeros(len);
        for i in 0..len {
            if f(i) {
                s.words[i / 64] |= 1 << (i % 64);
            }
        }
        s
    }

    fn clear_tail(&mut self) {
        let r = self.len % 64;
        if r != 0 {
            if let Some(last) = self.words.last_mut() {
                *last &= (1u64 << r) - 1;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, i: usize) -> bool {
        assert!(
            i < self.len,
            "bit index {} out of range (len {})",
            i,
            self.len
        );
        (self.words[i / 64] >> (i % 64)) & 1 == 1
    }

    pub fn set(&mut self, i: usize, value: bool) {
        assert!(
            i < self.len,
            "bit index {} out of range (len {})",
            i,
            self.len
        );
        if value {
            self.words[i / 64] |= 1 << (i % 64);
        } else {
            self.words[i / 64] &= !(1 << (i % 64));
        }
    }

    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Number of positions where `self` and `other` differ.
    pub fn xor_count(&self, other: &BitSet) -> usize {
        debug_assert_eq!(self.len, other.len);
        self.words
            .iter()
            .zip(&other.words)
            .map(|(a, b)| (a ^ b).count_ones() as usize)
            .sum()
    }

    /// `self ← ¬self`
    pub fn negate(&mut self) {
        for w in &mut self.words {
            *w = !*w;
        }
        self.clear_tail();
    }

    /// `self ← self ∧ other`
    pub fn and_assign(&mut self, other: &BitSet) {
        debug_assert_eq!(self.len, other.len);
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a &= b;
        }
    }

    /// `self ← self ∨ other`
    pub fn or_assign(&mut self, other: &BitSet) {
        debug_assert_eq!(self.len, other.len);
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a |= b;
        }
    }

    /// `self ← self ∧ ¬other`
    pub fn and_not_assign(&mut self, other: &BitSet) {
        debug_assert_eq!(self.len, other.len);
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a &= !b;
        }
    }

    /// `self ← self ∨ (x ∧ y)`
    pub fn or_and_assign(&mut self, x: &BitSet, y: &BitSet) {
        debug_assert_eq!(self.len, x.len);
        debug_assert_eq!(self.len, y.len);
        for ((a, b), c) in self.words.iter_mut().zip(&x.words).zip(&y.words) {
            *a |= b & c;
        }
    }

    /// `self ← self ∧ (¬x ∨ y)`
    pub fn and_not_or_assign(&mut self, x: &BitSet, y: &BitSet) {
        debug_assert_eq!(self.len, x.len);
        debug_assert_eq!(self.len, y.len);
        for ((a, b), c) in self.words.iter_mut().zip(&x.words).zip(&y.words) {
            *a &= !b | c;
        }
    }

    /// Iterate over the positions of set bits, in increasing order.
    pub fn iter_ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(wi, &w)| {
            let mut w = w;
            std::iter::from_fn(move || {
                if w == 0 {
                    return None;
                }
                let tz = w.trailing_zeros() as usize;
                w &= w - 1;
                Some(wi * 64 + tz)
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ones_clears_tail() {
        let s = BitSet::ones(70);
        assert_eq!(s.count_ones(), 70);
    }

    #[test]
    fn test_negate_keeps_tail_clear() {
        let mut s = BitSet::zeros(3);
        s.negate();
        assert_eq!(s.count_ones(), 3);
    }

    #[test]
    fn test_set_get_and_iter_ones() {
        let mut s = BitSet::zeros(130);
        for i in [0, 63, 64, 129] {
            s.set(i, true);
        }
        assert!(s.get(63) && !s.get(62));
        assert_eq!(s.iter_ones().collect::<Vec<_>>(), vec![0, 63, 64, 129]);
    }

    #[test]
    fn test_xor_count() {
        let a = BitSet::from_fn(10, |i| i % 2 == 0);
        let b = BitSet::zeros(10);
        assert_eq!(a.xor_count(&b), 5);
    }

    #[test]
    fn test_and_not_or_assign() {
        let mut acc = BitSet::ones(4);
        let x = BitSet::from_fn(4, |i| i < 2); // 1100
        let y = BitSet::from_fn(4, |i| i == 0); // 1000
        acc.and_not_or_assign(&x, &y); // ¬x ∨ y = 1011
        assert_eq!(acc.iter_ones().collect::<Vec<_>>(), vec![0, 2, 3]);
    }
}
