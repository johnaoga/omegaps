//! Bit-parallel local search for pattern-set circuits (memo X1/X2).
//!
//! Circuits: concept learning (CL, OR of switched patterns), rule lists (RL, first match
//! decides), pattern decision trees (PDT, complete tree in heap order, left = pattern covers).
//! Patterns are itemsets (cover iff every selected item is present) or alpha-gates
//! (cover iff #selected items present >= alpha). Semantics are those of
//! `relax/omegaps_relax/tasks.py` and of omegaps' circuits.
//!
//! Every move is scored exactly. For a pattern t, with the other patterns fixed, the circuit
//! output on row i depends on cov_t(i) only through a *context*: `G` = rows where being covered
//! makes the row wrong and not being covered makes it right, `H` = the reverse. Then
//!   errors(cov') = const + |cov' & G| - |cov' & H|
//! so the effect of any new cover of t is two popcounts over 64-row words. The new covers of
//! all add / drop / swap / threshold moves of t are formed word by word from the item columns
//! (for alpha-gates from the bitsets of rows whose count equals alpha-1 or alpha).
//!
//! Move sets
//!   flips : every single-parameter change: add or drop one item, set alpha to any value,
//!           flip one top-layer bit (CL switch, RL / PDT label)               [Theorem 2's 1-flips]
//!   swaps : flips + drop one item and add another in the same pattern, and for alpha-gates
//!           add an item and raise alpha / drop an item and lower alpha
//!   full  : swaps + permutations (exchange two rules, with or without labels; two tree tests)
//!   rk    : the stochastic local search of Rückert & Kramer (ICML 2003, Algorithm 2),
//!           target-driven moves from a random misclassified row with noise pg1, pg2, ps.
//! The first three are run as descent + iterated local search (perturb one pattern, descend,
//! accept if no worse); `rk` runs its own random walk and keeps the best model seen.
//! The submodule `gates` (F8) extends the walk to alpha-gates and searches itemset circuits
//! in the larger space of gates.

use std::time::Instant;

mod gates;
pub use gates::run_gate_space;

pub type Word = u64;

// ------------------------------------------------------------------------------------ data
/// Column-major bit-packed binary data: item j's column is `cols[j*nw .. (j+1)*nw]`.
pub struct BitData {
    pub n: usize,
    pub m: usize,
    pub nw: usize,
    pub cols: Vec<Word>,
    pub y: Vec<Word>,
    pub full: Vec<Word>,
}

impl BitData {
    /// From a row-major 0/1 matrix `x` (n*m) and labels `y` (n).
    pub fn from_dense(n: usize, m: usize, x: &[u8], y: &[u8]) -> Self {
        let nw = n.div_ceil(64).max(1);
        let mut cols = vec![0 as Word; m * nw];
        let mut yy = vec![0 as Word; nw];
        for i in 0..n {
            let (w, b) = (i / 64, i % 64);
            let row = &x[i * m..(i + 1) * m];
            for (j, &v) in row.iter().enumerate() {
                if v != 0 {
                    cols[j * nw + w] |= 1 << b;
                }
            }
            if y[i] != 0 {
                yy[w] |= 1 << b;
            }
        }
        let mut full = vec![!0 as Word; nw];
        if n % 64 != 0 {
            full[nw - 1] = (1u64 << (n % 64)) - 1;
        }
        if n == 0 {
            full[0] = 0;
        }
        BitData {
            n,
            m,
            nw,
            cols,
            y: yy,
            full,
        }
    }
    #[inline]
    pub fn col(&self, j: usize) -> &[Word] {
        &self.cols[j * self.nw..(j + 1) * self.nw]
    }
    #[inline]
    pub fn bit(&self, i: usize, j: usize) -> bool {
        (self.cols[j * self.nw + i / 64] >> (i % 64)) & 1 == 1
    }
    #[inline]
    pub fn label(&self, i: usize) -> bool {
        (self.y[i / 64] >> (i % 64)) & 1 == 1
    }
    pub fn n_pos(&self) -> usize {
        pc(&self.y)
    }
}

#[inline]
fn pc(a: &[Word]) -> usize {
    a.iter().map(|w| w.count_ones() as usize).sum()
}
#[inline]
fn pc2(a: &[Word], b: &[Word]) -> i64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x & y).count_ones() as i64)
        .sum()
}
/// |c & G| - |c & H|
#[inline]
fn dgh(c: &[Word], g: &[Word], h: &[Word]) -> i64 {
    let mut s = 0i64;
    for w in 0..c.len() {
        s += (c[w] & g[w]).count_ones() as i64 - (c[w] & h[w]).count_ones() as i64;
    }
    s
}

// ------------------------------------------------------------------------------------ rng
#[derive(Clone)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut r = Rng(seed ^ 0x5DEECE66D);
        for _ in 0..4 {
            r.next();
        }
        r
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % (n as u64)) as usize
    }
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

// ------------------------------------------------------------------------------------ spec / model
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    Cl,
    Rl,
    Pdt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moves {
    Flips,
    Swaps,
    Full,
    Rk,
}

#[derive(Clone, Debug)]
pub struct Spec {
    pub task: Task,
    pub k: usize,
    pub depth: usize,
    pub soft: bool,
    /// cost per selected item (objective = errors + lam * #items)
    pub lam: f64,
    /// at most this many items per pattern
    pub max_items: usize,
    /// at most this many items in all patterns together (every pattern counts, also CL patterns
    /// switched off and rules that decide no row; F10)
    pub max_total: usize,
}

impl Spec {
    pub fn n_top(&self) -> usize {
        match self.task {
            Task::Cl => self.k,
            Task::Rl => self.k + 1,
            Task::Pdt => 1 << self.depth,
        }
    }
}

/// A discrete model: items per pattern, alpha per pattern (alpha-gates), top-layer bits
/// (CL: switches S; RL: labels L of the k rules then the default; PDT: leaf labels).
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub items: Vec<Vec<usize>>,
    pub alpha: Vec<usize>,
    pub top: Vec<bool>,
}

// ------------------------------------------------------------------------------------ state
pub struct State<'a> {
    pub d: &'a BitData,
    pub sp: Spec,
    pub mo: Model,
    cov: Vec<Vec<Word>>,
    cnt: Vec<Vec<u16>>,
    pub err: usize,
    pub obj: f64,
    pub evals: u64,
}

#[derive(Clone, Copy, Debug)]
enum Mv {
    Add(usize, usize),
    Drop(usize, usize),
    Swap(usize, usize, usize),
    Alpha(usize, usize),
    AddUp(usize, usize),
    DropDown(usize, usize),
}

const EPS: f64 = 1e-9;

impl<'a> State<'a> {
    pub fn new(d: &'a BitData, sp: Spec, mo: Model) -> Self {
        assert_eq!(mo.items.len(), sp.k);
        assert_eq!(mo.top.len(), sp.n_top());
        let mut s = State {
            d,
            cov: vec![vec![0; d.nw]; sp.k],
            cnt: vec![Vec::new(); sp.k],
            sp,
            mo,
            err: 0,
            obj: 0.0,
            evals: 0,
        };
        if s.mo.alpha.len() != s.sp.k {
            s.mo.alpha = vec![1; s.sp.k];
        }
        for t in 0..s.sp.k {
            s.mo.items[t].sort_unstable();
            s.mo.items[t].dedup();
            s.recompute_pattern(t);
        }
        s.refresh();
        s
    }

    pub fn lits(&self) -> usize {
        self.mo.items.iter().map(|v| v.len()).sum()
    }

    /// Most items pattern t may hold, given the per-pattern cap and the total cap (with the other
    /// patterns as they are). Can be 0 under the total cap.
    pub fn cap(&self, t: usize) -> usize {
        let others = self.lits() - self.mo.items[t].len();
        self.sp
            .max_items
            .min(self.sp.max_total.saturating_sub(others))
    }

    fn recompute_pattern(&mut self, t: usize) {
        let d = self.d;
        if !self.sp.soft {
            let c = &mut self.cov[t];
            c.copy_from_slice(&d.full);
            for &j in &self.mo.items[t] {
                for (w, x) in c.iter_mut().zip(d.col(j)) {
                    *w &= x;
                }
            }
        } else {
            let mut cnt = vec![0u16; d.n];
            for &j in &self.mo.items[t] {
                let col = d.col(j);
                for (w, &word) in col.iter().enumerate() {
                    let mut x = word;
                    while x != 0 {
                        let b = x.trailing_zeros() as usize;
                        cnt[w * 64 + b] += 1;
                        x &= x - 1;
                    }
                }
            }
            let a = self.mo.alpha[t] as u16;
            let c = &mut self.cov[t];
            for w in c.iter_mut() {
                *w = 0;
            }
            for (i, &v) in cnt.iter().enumerate() {
                if v >= a {
                    c[i / 64] |= 1 << (i % 64);
                }
            }
            self.cnt[t] = cnt;
        }
    }

    /// Circuit output with pattern covers `cov` (bit-parallel).
    fn output_with(&self, cov: &[Vec<Word>], top: &[bool]) -> Vec<Word> {
        let d = self.d;
        let nw = d.nw;
        let mut out = vec![0 as Word; nw];
        match self.sp.task {
            Task::Cl => {
                for t in 0..self.sp.k {
                    if top[t] {
                        for w in 0..nw {
                            out[w] |= cov[t][w];
                        }
                    }
                }
            }
            Task::Rl => {
                let mut und = d.full.clone();
                for r in 0..self.sp.k {
                    for w in 0..nw {
                        if top[r] {
                            out[w] |= und[w] & cov[r][w];
                        }
                        und[w] &= !cov[r][w];
                    }
                }
                if top[self.sp.k] {
                    for w in 0..nw {
                        out[w] |= und[w];
                    }
                }
            }
            Task::Pdt => {
                let mut stack = vec![(0usize, d.full.clone())];
                let k = self.sp.k;
                while let Some((node, reach)) = stack.pop() {
                    if node >= k {
                        if top[node - k] {
                            for w in 0..nw {
                                out[w] |= reach[w];
                            }
                        }
                        continue;
                    }
                    let l: Vec<Word> = (0..nw).map(|w| reach[w] & cov[node][w]).collect();
                    let r: Vec<Word> = (0..nw).map(|w| reach[w] & !cov[node][w]).collect();
                    stack.push((2 * node + 1, l));
                    stack.push((2 * node + 2, r));
                }
            }
        }
        for w in 0..nw {
            out[w] &= d.full[w];
        }
        out
    }

    fn errors_with(&self, cov: &[Vec<Word>], top: &[bool]) -> usize {
        let out = self.output_with(cov, top);
        out.iter()
            .zip(&self.d.y)
            .zip(&self.d.full)
            .map(|((o, y), f)| ((o ^ y) & f).count_ones() as usize)
            .sum()
    }

    pub fn refresh(&mut self) {
        self.err = self.errors_with(&self.cov, &self.mo.top);
        self.obj = self.err as f64 + self.sp.lam * self.lits() as f64;
    }

    pub fn output(&self) -> Vec<Word> {
        self.output_with(&self.cov, &self.mo.top)
    }

    /// Output of the PDT subtree rooted at `node` (heap order), on all rows.
    fn subtree_out(&self, node: usize) -> Vec<Word> {
        let k = self.sp.k;
        let d = self.d;
        if node >= k {
            return if self.mo.top[node - k] {
                d.full.clone()
            } else {
                vec![0; d.nw]
            };
        }
        let l = self.subtree_out(2 * node + 1);
        let r = self.subtree_out(2 * node + 2);
        let c = &self.cov[node];
        (0..d.nw).map(|w| (c[w] & l[w]) | (!c[w] & r[w])).collect()
    }

    /// (G, H) of pattern t: rows where covering is wrong and not covering right, and vice versa.
    fn context(&self, t: usize) -> (Vec<Word>, Vec<Word>) {
        let d = self.d;
        let nw = d.nw;
        let k = self.sp.k;
        let (reach, oa, ob): (Vec<Word>, Vec<Word>, Vec<Word>) = match self.sp.task {
            Task::Cl => {
                if !self.mo.top[t] {
                    return (vec![0; nw], vec![0; nw]);
                }
                let mut ob = vec![0 as Word; nw];
                for u in 0..k {
                    if u != t && self.mo.top[u] {
                        for w in 0..nw {
                            ob[w] |= self.cov[u][w];
                        }
                    }
                }
                (d.full.clone(), d.full.clone(), ob)
            }
            Task::Rl => {
                let mut reach = d.full.clone();
                for u in 0..t {
                    for w in 0..nw {
                        reach[w] &= !self.cov[u][w];
                    }
                }
                let oa = if self.mo.top[t] {
                    d.full.clone()
                } else {
                    vec![0; nw]
                };
                let mut und = d.full.clone();
                let mut ob = vec![0 as Word; nw];
                for r in t + 1..k {
                    for w in 0..nw {
                        if self.mo.top[r] {
                            ob[w] |= und[w] & self.cov[r][w];
                        }
                        und[w] &= !self.cov[r][w];
                    }
                }
                if self.mo.top[k] {
                    for w in 0..nw {
                        ob[w] |= und[w];
                    }
                }
                (reach, oa, ob)
            }
            Task::Pdt => {
                // path from the root to t
                let mut path = vec![t];
                let mut n = t;
                while n > 0 {
                    n = (n - 1) / 2;
                    path.push(n);
                }
                path.reverse();
                let mut reach = d.full.clone();
                for win in path.windows(2) {
                    let (p, c) = (win[0], win[1]);
                    let left = c == 2 * p + 1;
                    for w in 0..nw {
                        reach[w] &= if left {
                            self.cov[p][w]
                        } else {
                            !self.cov[p][w]
                        };
                    }
                }
                (
                    reach,
                    self.subtree_out(2 * t + 1),
                    self.subtree_out(2 * t + 2),
                )
            }
        };
        let mut g = vec![0 as Word; nw];
        let mut h = vec![0 as Word; nw];
        for w in 0..nw {
            let ea = oa[w] ^ d.y[w];
            let eb = ob[w] ^ d.y[w];
            let r = reach[w] & d.full[w];
            g[w] = r & ea & !eb;
            h[w] = r & eb & !ea;
        }
        (g, h)
    }

    /// Best move of pattern t: (move, change of the objective).
    fn best_pattern_move(
        &mut self,
        t: usize,
        swaps: bool,
        g: &[Word],
        h: &[Word],
    ) -> Option<(Mv, f64)> {
        if self.sp.soft {
            self.best_soft_move(t, swaps, g, h)
        } else {
            self.best_itemset_move(t, swaps, g, h)
        }
    }

    fn best_itemset_move(
        &mut self,
        t: usize,
        swaps: bool,
        g: &[Word],
        h: &[Word],
    ) -> Option<(Mv, f64)> {
        let d = self.d;
        let nw = d.nw;
        let lam = self.sp.lam;
        let cur = &self.cov[t];
        let d0 = dgh(cur, g, h);
        let items = self.mo.items[t].clone();
        let mut ins = vec![false; d.m];
        for &j in &items {
            ins[j] = true;
        }
        let mut best: Option<(Mv, f64)> = None;
        let consider = |mv: Mv, delta: f64, best: &mut Option<(Mv, f64)>| {
            if best.map_or(true, |(_, b)| delta < b - EPS) {
                *best = Some((mv, delta));
            }
        };
        let mut evals = 0u64;
        let cg: Vec<Word> = (0..nw).map(|w| cur[w] & g[w]).collect();
        let ch: Vec<Word> = (0..nw).map(|w| cur[w] & h[w]).collect();
        if items.len() < self.cap(t) {
            for j in 0..d.m {
                if ins[j] {
                    continue;
                }
                let delta = (pc2(&cg, d.col(j)) - pc2(&ch, d.col(j)) - d0) as f64 + lam;
                evals += 1;
                consider(Mv::Add(t, j), delta, &mut best);
            }
        }
        let mut di = vec![0 as Word; nw];
        let mut dg = vec![0 as Word; nw];
        let mut dh = vec![0 as Word; nw];
        for (pos, &i) in items.iter().enumerate() {
            di.copy_from_slice(&d.full);
            for (q, &j) in items.iter().enumerate() {
                if q != pos {
                    for (w, x) in di.iter_mut().zip(d.col(j)) {
                        *w &= x;
                    }
                }
            }
            let delta = (dgh(&di, g, h) - d0) as f64 - lam;
            evals += 1;
            consider(Mv::Drop(t, i), delta, &mut best);
            if swaps {
                for w in 0..nw {
                    dg[w] = di[w] & g[w];
                    dh[w] = di[w] & h[w];
                }
                for j in 0..d.m {
                    if ins[j] {
                        continue;
                    }
                    let delta = (pc2(&dg, d.col(j)) - pc2(&dh, d.col(j)) - d0) as f64;
                    evals += 1;
                    consider(Mv::Swap(t, i, j), delta, &mut best);
                }
            }
        }
        self.evals += evals;
        best
    }

    fn best_soft_move(
        &mut self,
        t: usize,
        swaps: bool,
        g: &[Word],
        h: &[Word],
    ) -> Option<(Mv, f64)> {
        let d = self.d;
        let nw = d.nw;
        let lam = self.sp.lam;
        let items = self.mo.items[t].clone();
        let ns = items.len();
        let a = self.mo.alpha[t];
        let amax = (ns + 1).min(d.m.max(1));
        // EQ_c for c = 0..=ns, GE_c for c = 0..=ns+1
        let cnt = &self.cnt[t];
        let mut eq = vec![vec![0 as Word; nw]; ns + 1];
        for (i, &v) in cnt.iter().enumerate() {
            eq[v as usize][i / 64] |= 1 << (i % 64);
        }
        let mut ge = vec![vec![0 as Word; nw]; ns + 2];
        ge[ns] = eq[ns].clone();
        for c in (0..ns).rev() {
            ge[c] = (0..nw).map(|w| ge[c + 1][w] | eq[c][w]).collect();
        }
        let zero = vec![0 as Word; nw];
        let eqc = |c: isize| -> &Vec<Word> {
            if c < 0 || c as usize > ns {
                &zero
            } else {
                &eq[c as usize]
            }
        };
        let gec = |c: usize| -> &Vec<Word> {
            if c > ns + 1 {
                &ge[ns + 1]
            } else {
                &ge[c]
            }
        };
        let d0 = dgh(gec(a), g, h);
        let mut ins = vec![false; d.m];
        for &j in &items {
            ins[j] = true;
        }
        let mut best: Option<(Mv, f64)> = None;
        let mut evals = 0u64;
        let consider = |mv: Mv, delta: f64, best: &mut Option<(Mv, f64)>| {
            if best.map_or(true, |(_, b)| delta < b - EPS) {
                *best = Some((mv, delta));
            }
        };
        // threshold to any value
        for a2 in 0..=amax {
            if a2 != a {
                evals += 1;
                consider(
                    Mv::Alpha(t, a2),
                    (dgh(gec(a2), g, h) - d0) as f64,
                    &mut best,
                );
            }
        }
        let e_am1 = eqc(a as isize - 1);
        let e_a = eqc(a as isize);
        let gm1: Vec<Word> = (0..nw).map(|w| e_am1[w] & g[w]).collect();
        let hm1: Vec<Word> = (0..nw).map(|w| e_am1[w] & h[w]).collect();
        let ga: Vec<Word> = (0..nw).map(|w| e_a[w] & g[w]).collect();
        let ha: Vec<Word> = (0..nw).map(|w| e_a[w] & h[w]).collect();
        let d_ge_a1 = dgh(gec(a + 1), g, h);
        let d_eq_a = pc(&ga) as i64 - pc(&ha) as i64;
        let d_eq_am1 = pc(&gm1) as i64 - pc(&hm1) as i64;
        let can_add = ns < self.cap(t);
        for j in 0..d.m {
            if ins[j] {
                continue;
            }
            let cj = d.col(j);
            if can_add {
                // add j: GE_a | (EQ_{a-1} & x_j)
                let dd = pc2(&gm1, cj) - pc2(&hm1, cj);
                evals += 1;
                consider(Mv::Add(t, j), dd as f64 + lam, &mut best);
                if swaps {
                    // add j and alpha+1: GE_{a+1} | (EQ_a & x_j)
                    let dd = d_ge_a1 + pc2(&ga, cj) - pc2(&ha, cj) - d0;
                    evals += 1;
                    consider(Mv::AddUp(t, j), dd as f64 + lam, &mut best);
                }
            }
        }
        for &i in &items {
            let ci = d.col(i);
            // drop i: GE_{a+1} | (EQ_a & !x_i)
            let dd = d_ge_a1 + d_eq_a - (pc2(&ga, ci) - pc2(&ha, ci)) - d0;
            evals += 1;
            consider(Mv::Drop(t, i), dd as f64 - lam, &mut best);
            if swaps {
                if a >= 1 {
                    // drop i and alpha-1: GE_a | (EQ_{a-1} & !x_i)
                    let dd = d_eq_am1 - (pc2(&gm1, ci) - pc2(&hm1, ci));
                    evals += 1;
                    consider(Mv::DropDown(t, i), dd as f64 - lam, &mut best);
                }
                // swap i -> j: GE_{a+1} | (EQ_a & (!x_i | x_j)) | (EQ_{a-1} & !x_i & x_j)
                for j in 0..d.m {
                    if ins[j] {
                        continue;
                    }
                    let cj = d.col(j);
                    let mut s = 0i64;
                    for w in 0..nw {
                        let lose = ci[w] & !cj[w];
                        let gain = !ci[w] & cj[w];
                        s -=
                            (ga[w] & lose).count_ones() as i64 - (ha[w] & lose).count_ones() as i64;
                        s += (gm1[w] & gain).count_ones() as i64
                            - (hm1[w] & gain).count_ones() as i64;
                    }
                    evals += 1;
                    consider(
                        Mv::Swap(t, i, j),
                        (d_ge_a1 + d_eq_a + s - d0) as f64,
                        &mut best,
                    );
                }
            }
        }
        self.evals += evals;
        best
    }

    fn apply(&mut self, mv: Mv) {
        let t = match mv {
            Mv::Add(t, j) => {
                self.mo.items[t].push(j);
                t
            }
            Mv::Drop(t, i) => {
                self.mo.items[t].retain(|&x| x != i);
                t
            }
            Mv::Swap(t, i, j) => {
                self.mo.items[t].retain(|&x| x != i);
                self.mo.items[t].push(j);
                t
            }
            Mv::Alpha(t, a) => {
                self.mo.alpha[t] = a;
                t
            }
            Mv::AddUp(t, j) => {
                self.mo.items[t].push(j);
                self.mo.alpha[t] += 1;
                t
            }
            Mv::DropDown(t, i) => {
                self.mo.items[t].retain(|&x| x != i);
                self.mo.alpha[t] -= 1;
                t
            }
        };
        self.mo.items[t].sort_unstable();
        self.recompute_pattern(t);
        self.refresh();
    }

    /// Best improving top-layer bit flip; applied if it improves. Returns true if applied.
    fn top_flip_pass(&mut self) -> bool {
        let mut best = (self.err, usize::MAX);
        for b in 0..self.mo.top.len() {
            self.mo.top[b] = !self.mo.top[b];
            let e = self.errors_with(&self.cov, &self.mo.top);
            self.evals += 1;
            self.mo.top[b] = !self.mo.top[b];
            if e < best.0 {
                best = (e, b);
            }
        }
        if best.1 != usize::MAX {
            self.mo.top[best.1] = !self.mo.top[best.1];
            self.refresh();
            return true;
        }
        false
    }

    fn swap_patterns(&mut self, t: usize, u: usize) {
        self.mo.items.swap(t, u);
        self.mo.alpha.swap(t, u);
        self.cov.swap(t, u);
        self.cnt.swap(t, u);
    }

    /// Best improving permutation (RL: two rules, with or without their labels; PDT: two tests).
    fn perm_pass(&mut self) -> bool {
        if self.sp.task == Task::Cl {
            return false;
        }
        let k = self.sp.k;
        let mut best = (self.err, None);
        for t in 0..k {
            for u in t + 1..k {
                for lab in [false, true] {
                    if lab && self.sp.task != Task::Rl {
                        continue;
                    }
                    self.swap_patterns(t, u);
                    if lab {
                        self.mo.top.swap(t, u);
                    }
                    let e = self.errors_with(&self.cov, &self.mo.top);
                    self.evals += 1;
                    self.swap_patterns(t, u);
                    if lab {
                        self.mo.top.swap(t, u);
                    }
                    if e < best.0 {
                        best = (e, Some((t, u, lab)));
                    }
                }
            }
        }
        if let (_, Some((t, u, lab))) = best {
            self.swap_patterns(t, u);
            if lab {
                self.mo.top.swap(t, u);
            }
            self.refresh();
            return true;
        }
        false
    }

    /// Descent to a local optimum of the move set (best move per pattern, patterns in random
    /// order, then top-layer flips and permutations). Returns false if the deadline was hit.
    pub fn descend(&mut self, moves: Moves, rng: &mut Rng, deadline: Option<Instant>) -> bool {
        let swaps = matches!(moves, Moves::Swaps | Moves::Full);
        let perms = moves == Moves::Full;
        let mut order: Vec<usize> = (0..self.sp.k).collect();
        loop {
            let mut improved = false;
            rng.shuffle(&mut order);
            for &t in order.iter() {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
                let (g, h) = self.context(t);
                if let Some((mv, delta)) = self.best_pattern_move(t, swaps, &g, &h) {
                    if delta < -EPS {
                        let before = self.obj;
                        self.apply(mv);
                        debug_assert!(
                            (self.obj - (before + delta)).abs() < 1e-6,
                            "move {:?}: predicted {} got {}",
                            mv,
                            before + delta,
                            self.obj
                        );
                        improved = true;
                    }
                }
            }
            if self.top_flip_pass() {
                improved = true;
            }
            if perms && self.perm_pass() {
                improved = true;
            }
            if !improved {
                return true;
            }
        }
    }

    /// Items present in row i.
    fn row_items(&self, i: usize) -> Vec<usize> {
        (0..self.d.m).filter(|&j| self.d.bit(i, j)).collect()
    }

    fn random_pattern(&mut self, t: usize, rng: &mut Rng) {
        let m = self.d.m;
        let s = (1 + rng.below(4)).min(m).min(self.sp.max_items.max(1)).min(
            self.sp
                .max_total
                .saturating_sub(self.lits() - self.mo.items[t].len()),
        );
        let mut v: Vec<usize> = Vec::new();
        while v.len() < s {
            let j = rng.below(m);
            if !v.contains(&j) {
                v.push(j);
            }
        }
        self.mo.items[t] = v;
        if self.sp.soft {
            self.mo.alpha[t] = if s == 0 { 1 } else { 1 + rng.below(s) };
        }
    }

    /// A random positive row's present items, 1..=4 of them (any row for PDT).
    fn proto_pattern(&mut self, t: usize, rng: &mut Rng) {
        let d = self.d;
        let want_pos = self.sp.task != Task::Pdt && d.n_pos() > 0;
        let row = loop {
            let r = rng.below(d.n);
            if !want_pos || d.label(r) {
                break r;
            }
        };
        let mut pres = self.row_items(row);
        if pres.is_empty() {
            self.random_pattern(t, rng);
            return;
        }
        rng.shuffle(&mut pres);
        let s = (1 + rng.below(4))
            .min(pres.len())
            .min(self.sp.max_items.max(1))
            .min(
                self.sp
                    .max_total
                    .saturating_sub(self.lits() - self.mo.items[t].len()),
            );
        pres.truncate(s);
        self.mo.items[t] = pres;
        if self.sp.soft {
            self.mo.alpha[t] = s.max(1);
        }
    }

    /// Majority labels for RL rules / default and PDT leaves, given the covers (exact best).
    pub fn refit_labels(&mut self) {
        let d = self.d;
        let nw = d.nw;
        let k = self.sp.k;
        let maj = |set: &[Word], cur: bool| -> bool {
            let n = pc(set);
            let p = pc2(set, &d.y) as usize;
            if 2 * p > n {
                true
            } else if 2 * p < n {
                false
            } else {
                cur
            }
        };
        match self.sp.task {
            Task::Cl => {}
            Task::Rl => {
                let mut und = d.full.clone();
                for r in 0..k {
                    let f: Vec<Word> = (0..nw).map(|w| und[w] & self.cov[r][w]).collect();
                    self.mo.top[r] = maj(&f, self.mo.top[r]);
                    for w in 0..nw {
                        und[w] &= !self.cov[r][w];
                    }
                }
                self.mo.top[k] = maj(&und, self.mo.top[k]);
            }
            Task::Pdt => {
                let mut stack = vec![(0usize, d.full.clone())];
                while let Some((node, reach)) = stack.pop() {
                    if node >= k {
                        self.mo.top[node - k] = maj(&reach, self.mo.top[node - k]);
                        continue;
                    }
                    let l: Vec<Word> = (0..nw).map(|w| reach[w] & self.cov[node][w]).collect();
                    let r: Vec<Word> = (0..nw).map(|w| reach[w] & !self.cov[node][w]).collect();
                    stack.push((2 * node + 1, l));
                    stack.push((2 * node + 2, r));
                }
            }
        }
        self.refresh();
    }

    fn perturb(&mut self, rng: &mut Rng, gate_kick: bool) {
        let t = rng.below(self.sp.k);
        if gate_kick && self.sp.soft && rng.below(2) == 0 {
            // Gate kick (memo F1): half of the restarts keep the gate and toggle 2-5 random
            // items (2 times in 3), or draw a wide random gate with a random alpha.
            let m = self.d.m;
            let cap = if self.sp.max_total == usize::MAX {
                self.sp.max_items.min(m).max(1)
            } else {
                self.cap(t).min(m)
            };
            if rng.below(3) != 0 && !self.mo.items[t].is_empty() {
                for _ in 0..2 + rng.below(4) {
                    let j = rng.below(m);
                    if let Some(p) = self.mo.items[t].iter().position(|&i| i == j) {
                        self.mo.items[t].remove(p);
                    } else if self.mo.items[t].len() < cap {
                        self.mo.items[t].push(j);
                    }
                }
                let n = self.mo.items[t].len().max(1);
                self.mo.alpha[t] = self.mo.alpha[t].clamp(1, n);
            } else if cap == 0 {
                self.mo.items[t].clear();
                self.mo.alpha[t] = 1;
            } else {
                let s = 1 + rng.below((m / 2).max(1).min(cap));
                let mut v: Vec<usize> = (0..m).collect();
                rng.shuffle(&mut v);
                v.truncate(s);
                self.mo.items[t] = v;
                self.mo.alpha[t] = 1 + rng.below(s);
            }
            self.mo.items[t].sort_unstable();
            self.recompute_pattern(t);
            self.refresh();
            return;
        }
        if rng.below(4) != 0 {
            self.proto_pattern(t, rng);
        } else {
            self.random_pattern(t, rng);
        }
        self.mo.items[t].sort_unstable();
        if self.sp.task == Task::Cl {
            self.mo.top[t] = true;
        } else if rng.unit() < 0.3 {
            let b = rng.below(self.mo.top.len());
            self.mo.top[b] = !self.mo.top[b];
        }
        self.recompute_pattern(t);
        self.refresh();
    }

    pub fn set_model(&mut self, mo: &Model) {
        self.mo = mo.clone();
        for t in 0..self.sp.k {
            self.recompute_pattern(t);
        }
        self.refresh();
    }

    // -------------------------------------------------------------- Rückert & Kramer (2003)
    fn row_out(&self, c: &[bool]) -> bool {
        let k = self.sp.k;
        let top = &self.mo.top;
        match self.sp.task {
            Task::Cl => (0..k).any(|t| top[t] && c[t]),
            Task::Rl => match (0..k).find(|&r| c[r]) {
                Some(r) => top[r],
                None => top[k],
            },
            Task::Pdt => {
                let mut node = 0;
                while node < k {
                    node = if c[node] { 2 * node + 1 } else { 2 * node + 2 };
                }
                top[node - k]
            }
        }
    }

    /// One step of Algorithm 2 (generalised to RL/PDT: a pattern is a candidate when changing
    /// its cover of the chosen row alone would correct that row). Itemset patterns only.
    fn rk_step(&mut self, rng: &mut Rng, pg1: f64, pg2: f64, ps: f64) -> bool {
        let d = self.d;
        let k = self.sp.k;
        if self.err == 0 {
            return false;
        }
        let out = self.output();
        // a uniformly random misclassified row
        let mut r = rng.below(self.err);
        let mut row = usize::MAX;
        for w in 0..d.nw {
            let mis = (out[w] ^ d.y[w]) & d.full[w];
            let c = mis.count_ones() as usize;
            if r < c {
                let mut x = mis;
                for _ in 0..r {
                    x &= x - 1;
                }
                row = w * 64 + x.trailing_zeros() as usize;
                break;
            }
            r -= c;
        }
        let yv = d.label(row);
        let c: Vec<bool> = (0..k)
            .map(|t| (self.cov[t][row / 64] >> (row % 64)) & 1 == 1)
            .collect();
        let mut gen = Vec::new();
        let mut spe = Vec::new();
        let mut c2 = c.clone();
        for t in 0..k {
            c2[t] = !c2[t];
            if self.row_out(&c2) == yv {
                if c[t] {
                    spe.push(t);
                } else {
                    gen.push(t);
                }
            }
            c2[t] = c[t];
        }
        if gen.is_empty() && spe.is_empty() {
            // No single cover change corrects this row (e.g. RL / PDT labels that agree on both
            // sides): a random-walk step on a random pattern that decides the row.
            let path: Vec<usize> = match self.sp.task {
                Task::Cl => (0..k).collect(),
                Task::Rl => (0..k).take_while(|&r| r == 0 || !c[r - 1]).collect(),
                Task::Pdt => {
                    let mut v = Vec::new();
                    let mut node = 0;
                    while node < k {
                        v.push(node);
                        node = if c[node] { 2 * node + 1 } else { 2 * node + 2 };
                    }
                    v
                }
            };
            let t = path[rng.below(path.len())];
            let full = self.mo.items[t].len() >= self.cap(t);
            if !self.mo.items[t].is_empty() && (full || rng.below(2) == 0) {
                let i = self.mo.items[t][rng.below(self.mo.items[t].len())];
                self.apply(Mv::Drop(t, i));
            } else if full {
                return false;
            } else {
                let cands: Vec<usize> =
                    (0..d.m).filter(|j| !self.mo.items[t].contains(j)).collect();
                if cands.is_empty() {
                    return false;
                }
                self.apply(Mv::Add(t, cands[rng.below(cands.len())]));
            }
            if self.sp.task != Task::Cl {
                self.refit_labels();
            }
            return true;
        }
        let do_gen = if yv {
            !gen.is_empty()
        } else {
            spe.is_empty() && !gen.is_empty()
        };
        if do_gen {
            let t = if rng.unit() < pg1 {
                gen[rng.below(gen.len())]
            } else {
                // the term that differs in the fewest literals from the row (random tie-break)
                let miss = |t: usize| self.mo.items[t].iter().filter(|&&j| !d.bit(row, j)).count();
                let best = gen.iter().map(|&t| miss(t)).min().unwrap();
                let cands: Vec<usize> = gen.iter().copied().filter(|&t| miss(t) == best).collect();
                cands[rng.below(cands.len())]
            };
            let items = self.mo.items[t].clone();
            if items.is_empty() {
                return false;
            }
            let i = if rng.unit() < pg2 {
                items[rng.below(items.len())]
            } else {
                // the literal of t whose removal lowers the score most
                let (g, h) = self.context(t);
                let d0 = dgh(&self.cov[t], &g, &h);
                let mut best = (i64::MAX, Vec::new());
                for (pos, &i) in items.iter().enumerate() {
                    let mut di = d.full.clone();
                    for (q, &j) in items.iter().enumerate() {
                        if q != pos {
                            for (w, x) in di.iter_mut().zip(d.col(j)) {
                                *w &= x;
                            }
                        }
                    }
                    let delta = dgh(&di, &g, &h) - d0;
                    self.evals += 1;
                    if delta < best.0 {
                        best = (delta, vec![i]);
                    } else if delta == best.0 {
                        best.1.push(i);
                    }
                }
                best.1[rng.below(best.1.len())]
            };
            self.apply(Mv::Drop(t, i));
        } else {
            if spe.is_empty() {
                return false;
            }
            let t = spe[rng.below(spe.len())];
            if self.mo.items[t].len() >= self.cap(t) {
                return false;
            }
            let ins: Vec<bool> = {
                let mut v = vec![false; d.m];
                for &j in &self.mo.items[t] {
                    v[j] = true;
                }
                v
            };
            let j = if rng.unit() < ps {
                // a random literal that excludes the row
                let cands: Vec<usize> = (0..d.m).filter(|&j| !ins[j] && !d.bit(row, j)).collect();
                if cands.is_empty() {
                    return false;
                }
                cands[rng.below(cands.len())]
            } else {
                // a literal whose addition lowers the score most (random tie-break)
                let (g, h) = self.context(t);
                let cur = &self.cov[t];
                let cg: Vec<Word> = (0..d.nw).map(|w| cur[w] & g[w]).collect();
                let ch: Vec<Word> = (0..d.nw).map(|w| cur[w] & h[w]).collect();
                let mut best = (i64::MAX, Vec::new());
                for j in 0..d.m {
                    if ins[j] {
                        continue;
                    }
                    let v = pc2(&cg, d.col(j)) - pc2(&ch, d.col(j));
                    self.evals += 1;
                    if v < best.0 {
                        best = (v, vec![j]);
                    } else if v == best.0 {
                        best.1.push(j);
                    }
                }
                if best.1.is_empty() {
                    return false;
                }
                best.1[rng.below(best.1.len())]
            };
            self.apply(Mv::Add(t, j));
        }
        if self.sp.task != Task::Cl {
            self.refit_labels();
        }
        true
    }
}

// ------------------------------------------------------------------------------------ drivers
pub struct LsConfig {
    pub moves: Moves,
    pub budget_s: f64,
    pub seed: u64,
    /// stop when the best objective is at most this (None: use the whole budget)
    pub target: Option<f64>,
    /// descend once and stop (no iterated local search)
    pub descent_only: bool,
    pub pg1: f64,
    pub pg2: f64,
    pub ps: f64,
    /// alpha-gate circuits: keep-the-gate restarts (memo F1)
    pub gate_kick: bool,
    /// patterns perturbed per ILS kick (memo F3; 1 = the X1/X2 setting)
    pub kick_size: usize,
    /// restart from a fresh random model after this many seconds without a new best (memo F3)
    pub restart_after: Option<f64>,
    /// hybrid H1 (itemset circuits): an ILS kick is, with probability rk_mix, a burst of rk_kick
    /// Rückert-Kramer target-driven steps instead of a pattern re-draw (0 = off)
    pub rk_kick: usize,
    pub rk_mix: f64,
    /// hybrid H1: accept the descended model even if worse (a walk; the best is kept aside)
    pub rk_accept_any: bool,
    /// hybrid H2 (moves = rk): exact descent with the full move set every this many RK steps (0 = off)
    pub rk_polish_every: u64,
    /// portfolio hybrid (memo, Dec 2026; itemset circuits): time slices of a persistent RK walk and of
    /// the ILS, slices doubling every cycle of 4; the best model of each walk slice is descended and
    /// handed to the ILS if not worse; a fresh walk per cycle
    pub hybrid: bool,
    /// portfolio noise: rotate through 4 fixed settings (no tuning) or use (pg1, pg2, ps)
    pub hybrid_rotate: bool,
    /// F8: the example-driven walk on alpha-gates (`moves = rk` or `hybrid` with `soft`)
    pub gate_walk: bool,
    /// F8: search an itemset circuit over gates, then tighten (see `run_gate_space`)
    pub gate_space: bool,
}

pub struct LsResult {
    pub start_obj: f64,
    pub start_err: usize,
    pub first_obj: f64,
    pub first_s: f64,
    pub best: Model,
    pub best_obj: f64,
    pub best_err: usize,
    pub best_s: f64,
    pub iters: u64,
    pub evals: u64,
    pub total_s: f64,
    /// (seconds, best objective, best errors) at every improvement of the best model
    pub trace: Vec<(f64, f64, usize)>,
}

pub fn run(st: &mut State, cfg: &LsConfig) -> LsResult {
    let t0 = Instant::now();
    let deadline = t0 + std::time::Duration::from_secs_f64(cfg.budget_s.max(0.0));
    let mut rng = Rng::new(cfg.seed.wrapping_mul(1_000_003).wrapping_add(7));
    if cfg.moves == Moves::Rk && st.sp.task == Task::Cl {
        // a k-term DNF: every term is active
        for b in st.mo.top.iter_mut() {
            *b = true;
        }
        st.refresh();
    }
    let start_obj = st.obj;
    let start_err = st.err;
    let mut trace = vec![(0.0, st.obj, st.err)];
    let hit = |o: f64| cfg.target.is_some_and(|tg| o <= tg + EPS);
    let mut iters = 0u64;
    if cfg.moves == Moves::Rk {
        assert!(
            !st.sp.soft || cfg.gate_walk,
            "rk moves are defined for itemset patterns only (alpha-gates: --gate-walk)"
        );
        if st.sp.task != Task::Cl {
            st.refit_labels();
        }
        let mut best = (st.mo.clone(), st.obj, st.err, 0.0);
        if st.obj < start_obj - EPS {
            trace.push((t0.elapsed().as_secs_f64(), st.obj, st.err));
        }
        let first_obj = st.obj;
        while Instant::now() < deadline && !hit(best.1) && st.err > 0 {
            iters += 1;
            if st.sp.soft {
                st.gate_step(&mut rng, cfg.pg1, cfg.pg2, cfg.ps);
            } else {
                st.rk_step(&mut rng, cfg.pg1, cfg.pg2, cfg.ps);
            }
            if cfg.rk_polish_every > 0 && iters % cfg.rk_polish_every == 0 {
                st.descend(Moves::Full, &mut rng, Some(deadline));
            }
            if st.obj < best.1 - EPS {
                let s = t0.elapsed().as_secs_f64();
                best = (st.mo.clone(), st.obj, st.err, s);
                trace.push((s, st.obj, st.err));
            }
        }
        return LsResult {
            start_obj,
            start_err,
            first_obj,
            first_s: 0.0,
            best: best.0,
            best_obj: best.1,
            best_err: best.2,
            best_s: best.3,
            iters,
            evals: st.evals,
            total_s: t0.elapsed().as_secs_f64(),
            trace,
        };
    }
    st.descend(cfg.moves, &mut rng, Some(deadline));
    let first_obj = st.obj;
    let first_s = t0.elapsed().as_secs_f64();
    let mut best = (st.mo.clone(), st.obj, st.err, first_s);
    if st.obj < start_obj - EPS {
        trace.push((first_s, st.obj, st.err));
    }
    let mut cur = st.obj;
    let mut last_new = t0.elapsed().as_secs_f64();
    // adaptive kick choice (rk_mix < 0): credit = (successes + 1) / (tries + 2) per kick type,
    // where a success is a kick whose descent ends strictly below the current objective
    let mut credit = [(0u64, 0u64); 2]; // [rk, re-draw] (successes, tries)
    if !cfg.descent_only && (!st.sp.soft || cfg.gate_walk) && cfg.hybrid {
        let noises = [
            (0.25, 0.05, 0.05),
            (0.1, 0.1, 0.05),
            (0.5, 0.05, 0.05),
            (0.25, 0.25, 0.25),
        ];
        let fresh_walk = |rng: &mut Rng, st: &State| {
            let mut w = random_model(&st.sp, st.d.m, rng);
            if st.sp.task == Task::Cl {
                for b in w.top.iter_mut() {
                    *b = true;
                }
            }
            w
        };
        let mut walk = fresh_walk(&mut rng, st);
        let mut ils = st.mo.clone();
        let mut slice = 0.02f64;
        let mut round = 0usize;
        while Instant::now() < deadline && !hit(best.1) {
            // walk slice
            let end = t0.elapsed().as_secs_f64() + slice;
            let (a, b, c) = if cfg.hybrid_rotate {
                noises[round % noises.len()]
            } else {
                (cfg.pg1, cfg.pg2, cfg.ps)
            };
            st.set_model(&walk);
            if st.sp.task != Task::Cl {
                st.refit_labels();
            }
            let mut wb = (st.mo.clone(), st.obj);
            while t0.elapsed().as_secs_f64() < end
                && Instant::now() < deadline
                && st.err > 0
                && !hit(wb.1)
            {
                iters += 1;
                let moved = if st.sp.soft {
                    st.gate_step(&mut rng, a, b, c)
                } else {
                    st.rk_step(&mut rng, a, b, c)
                };
                if !moved {
                    break;
                }
                if st.obj < wb.1 - EPS {
                    wb = (st.mo.clone(), st.obj);
                }
            }
            walk = st.mo.clone();
            st.set_model(&wb.0);
            st.descend(cfg.moves, &mut rng, Some(deadline));
            if st.obj <= cur + EPS {
                cur = st.obj;
                ils = st.mo.clone();
            }
            if st.obj < best.1 - EPS {
                let s = t0.elapsed().as_secs_f64();
                best = (st.mo.clone(), st.obj, st.err, s);
                trace.push((s, st.obj, st.err));
            }
            // ILS slice
            let end = t0.elapsed().as_secs_f64() + slice;
            st.set_model(&ils);
            while t0.elapsed().as_secs_f64() < end && Instant::now() < deadline && !hit(best.1) {
                iters += 1;
                let saved = st.mo.clone();
                st.perturb(&mut rng, cfg.gate_kick);
                let fin = st.descend(cfg.moves, &mut rng, Some(deadline));
                if st.obj <= cur + EPS {
                    cur = st.obj;
                    if st.obj < best.1 - EPS {
                        let s = t0.elapsed().as_secs_f64();
                        best = (st.mo.clone(), st.obj, st.err, s);
                        trace.push((s, st.obj, st.err));
                    }
                } else {
                    st.set_model(&saved);
                }
                if !fin {
                    break;
                }
            }
            ils = st.mo.clone();
            round += 1;
            if round % noises.len() == 0 {
                slice *= 2.0;
                walk = fresh_walk(&mut rng, st);
            }
        }
    } else if !cfg.descent_only {
        while Instant::now() < deadline && !hit(best.1) {
            iters += 1;
            if let Some(ra) = cfg.restart_after {
                let now = t0.elapsed().as_secs_f64();
                if now - last_new > ra {
                    // stagnation: a fresh random model, descended; the best model is kept aside
                    let fresh = random_model(&st.sp, st.d.m, &mut rng);
                    st.set_model(&fresh);
                    let finished = st.descend(cfg.moves, &mut rng, Some(deadline));
                    cur = st.obj;
                    last_new = t0.elapsed().as_secs_f64();
                    if st.obj < best.1 - EPS {
                        best = (st.mo.clone(), st.obj, st.err, last_new);
                        trace.push((last_new, st.obj, st.err));
                    }
                    if !finished {
                        break;
                    }
                    continue;
                }
            }
            let saved = st.mo.clone();
            let use_rk = cfg.rk_kick > 0 && !st.sp.soft && {
                if cfg.rk_mix >= 0.0 {
                    rng.unit() < cfg.rk_mix
                } else {
                    let r = |c: (u64, u64)| (c.0 as f64 + 1.0) / (c.1 as f64 + 2.0);
                    let (a, b) = (r(credit[0]), r(credit[1]));
                    rng.unit() < (a / (a + b)).clamp(0.05, 0.95)
                }
            };
            let kind = if use_rk { 0 } else { 1 };
            if use_rk {
                for _ in 0..cfg.rk_kick {
                    if Instant::now() >= deadline
                        || st.err == 0
                        || !st.rk_step(&mut rng, cfg.pg1, cfg.pg2, cfg.ps)
                    {
                        break;
                    }
                    if st.obj < best.1 - EPS {
                        let s = t0.elapsed().as_secs_f64();
                        best = (st.mo.clone(), st.obj, st.err, s);
                        trace.push((s, st.obj, st.err));
                        last_new = s;
                    }
                }
            } else {
                for _ in 0..cfg.kick_size.max(1) {
                    st.perturb(&mut rng, cfg.gate_kick);
                }
            }
            let finished = st.descend(cfg.moves, &mut rng, Some(deadline));
            credit[kind].1 += 1;
            if st.obj < cur - EPS {
                credit[kind].0 += 1;
            }
            if st.obj <= cur + EPS || cfg.rk_accept_any {
                cur = st.obj;
                if st.obj < best.1 - EPS {
                    let s = t0.elapsed().as_secs_f64();
                    best = (st.mo.clone(), st.obj, st.err, s);
                    trace.push((s, st.obj, st.err));
                    last_new = s;
                }
            } else {
                st.set_model(&saved);
            }
            if !finished {
                break;
            }
        }
    }
    LsResult {
        start_obj,
        start_err,
        first_obj,
        first_s,
        best: best.0,
        best_obj: best.1,
        best_err: best.2,
        best_s: best.3,
        iters,
        evals: st.evals,
        total_s: t0.elapsed().as_secs_f64(),
        trace,
    }
}

/// Random model (as relax/omegaps_relax/search.py::random_model): 1..=4 random items per
/// pattern, fair-coin top bits, alpha uniform in 1..=#items.
pub fn random_model(sp: &Spec, m: usize, rng: &mut Rng) -> Model {
    let mut items = Vec::new();
    let mut alpha = Vec::new();
    let mut left = sp.max_total;
    for _ in 0..sp.k {
        let s = (1 + rng.below(4)).min(m).min(sp.max_items.max(1)).min(left);
        left -= s;
        let mut v = Vec::new();
        while v.len() < s {
            let j = rng.below(m);
            if !v.contains(&j) {
                v.push(j);
            }
        }
        v.sort_unstable();
        alpha.push(if s == 0 { 1 } else { 1 + rng.below(s) });
        items.push(v);
    }
    let top = (0..sp.n_top()).map(|_| rng.below(2) == 1).collect();
    Model { items, alpha, top }
}

/// Prototype model: every pattern is 1..=4 present items of a random positive row (any row
/// for PDT), alpha = #items; CL switches on; RL / PDT labels by majority.
pub fn prototype_model(sp: &Spec, d: &BitData, rng: &mut Rng) -> Model {
    let mut mo = Model {
        items: vec![Vec::new(); sp.k],
        alpha: vec![1; sp.k],
        top: vec![true; sp.n_top()],
    };
    let mut st = State::new(d, sp.clone(), mo.clone());
    for t in 0..sp.k {
        st.proto_pattern(t, rng);
        st.mo.items[t].sort_unstable();
        st.recompute_pattern(t);
    }
    st.refresh();
    st.refit_labels();
    mo.items = st.mo.items.clone();
    mo.alpha = st.mo.alpha.clone();
    mo.top = st.mo.top.clone();
    mo
}

/// Training errors of a model on other data (e.g. a test set or the full data).
pub fn errors_on(d: &BitData, sp: &Spec, mo: &Model) -> usize {
    State::new(d, sp.clone(), mo.clone()).err
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, m: usize, seed: u64) -> BitData {
        let mut r = Rng::new(seed);
        let x: Vec<u8> = (0..n * m).map(|_| (r.below(3) == 0) as u8).collect();
        let y: Vec<u8> = (0..n)
            .map(|i| (x[i * m] | x[i * m + 1] & x[i * m + 2]) ^ (r.below(10) == 0) as u8)
            .collect();
        BitData::from_dense(n, m, &x, &y)
    }

    fn scalar_errors(d: &BitData, sp: &Spec, mo: &Model) -> usize {
        let mut e = 0;
        for i in 0..d.n {
            let c: Vec<bool> = (0..sp.k)
                .map(|t| {
                    let have = mo.items[t].iter().filter(|&&j| d.bit(i, j)).count();
                    if sp.soft {
                        have >= mo.alpha[t]
                    } else {
                        have == mo.items[t].len()
                    }
                })
                .collect();
            let out = match sp.task {
                Task::Cl => (0..sp.k).any(|t| mo.top[t] && c[t]),
                Task::Rl => match (0..sp.k).find(|&r| c[r]) {
                    Some(r) => mo.top[r],
                    None => mo.top[sp.k],
                },
                Task::Pdt => {
                    let mut node = 0;
                    while node < sp.k {
                        node = if c[node] { 2 * node + 1 } else { 2 * node + 2 };
                    }
                    mo.top[node - sp.k]
                }
            };
            e += (out != d.label(i)) as usize;
        }
        e
    }

    /// Every predicted move delta equals the recomputed objective, for all circuits.
    #[test]
    fn deltas_are_exact() {
        for (n, seed) in [(130usize, 1u64), (64, 2), (257, 3)] {
            let d = data(n, 12, seed);
            for task in [Task::Cl, Task::Rl, Task::Pdt] {
                for soft in [false, true] {
                    for lam in [0.0, 0.3] {
                        let k = if task == Task::Pdt { 3 } else { 4 };
                        let sp = Spec {
                            task,
                            k,
                            depth: 2,
                            soft,
                            lam,
                            max_items: usize::MAX,
                            max_total: usize::MAX,
                        };
                        let mut rng = Rng::new(seed * 7 + 1);
                        for _ in 0..5 {
                            let mo = random_model(&sp, d.m, &mut rng);
                            let mut st = State::new(&d, sp.clone(), mo.clone());
                            assert_eq!(st.err, scalar_errors(&d, &sp, &mo));
                            for t in 0..k {
                                let (g, h) = st.context(t);
                                // enumerate all moves by brute force through best_* on a copy
                                let base = st.obj;
                                let items = st.mo.items[t].clone();
                                let mut moves = Vec::new();
                                for j in 0..d.m {
                                    if !items.contains(&j) {
                                        moves.push(Mv::Add(t, j));
                                        if soft {
                                            moves.push(Mv::AddUp(t, j));
                                        }
                                        for &i in &items {
                                            moves.push(Mv::Swap(t, i, j));
                                        }
                                    }
                                }
                                for &i in &items {
                                    moves.push(Mv::Drop(t, i));
                                    if soft && st.mo.alpha[t] >= 1 {
                                        moves.push(Mv::DropDown(t, i));
                                    }
                                }
                                let best = st.best_pattern_move(t, true, &g, &h);
                                let mut best_bf = f64::INFINITY;
                                for mv in moves {
                                    let mut s2 = State::new(&d, sp.clone(), st.mo.clone());
                                    s2.apply(mv);
                                    best_bf = best_bf.min(s2.obj - base);
                                    assert_eq!(s2.err, scalar_errors(&d, &sp, &s2.mo));
                                }
                                if soft {
                                    for a in 0..=(items.len() + 1).min(d.m) {
                                        if a == st.mo.alpha[t] {
                                            continue;
                                        }
                                        let mut s2 = State::new(&d, sp.clone(), st.mo.clone());
                                        s2.apply(Mv::Alpha(t, a));
                                        best_bf = best_bf.min(s2.obj - base);
                                    }
                                }
                                if let Some((mv, delta)) = best {
                                    let mut s2 = State::new(&d, sp.clone(), st.mo.clone());
                                    s2.apply(mv);
                                    assert!(
                                        (s2.obj - base - delta).abs() < 1e-9,
                                        "{task:?} soft={soft} {mv:?}"
                                    );
                                    assert!(
                                        (delta - best_bf).abs() < 1e-9,
                                        "{task:?} soft={soft}: {delta} vs {best_bf}"
                                    );
                                }
                            }
                            // descent and ILS keep the bookkeeping exact
                            let cfg = LsConfig {
                                moves: Moves::Full,
                                budget_s: 0.05,
                                seed,
                                target: None,
                                descent_only: false,
                                pg1: 0.25,
                                pg2: 0.25,
                                ps: 0.25,
                                gate_kick: seed % 2 == 1,
                                kick_size: 1 + (seed as usize % 3),
                                restart_after: if seed % 2 == 0 { Some(0.01) } else { None },
                                rk_kick: if soft { 0 } else { 20 },
                                rk_mix: if seed % 2 == 0 { 0.5 } else { -1.0 },
                                rk_accept_any: seed % 3 == 0,
                                rk_polish_every: 0,
                                hybrid: seed % 4 == 1,
                                hybrid_rotate: seed % 8 == 1,
                                gate_walk: false,
                                gate_space: false,
                            };
                            let r = run(&mut st, &cfg);
                            assert_eq!(r.best_err, scalar_errors(&d, &sp, &r.best));
                            if !soft {
                                let mut st2 = State::new(&d, sp.clone(), mo.clone());
                                let cfg = LsConfig {
                                    moves: Moves::Rk,
                                    ..cfg
                                };
                                let r = run(&mut st2, &cfg);
                                assert_eq!(r.best_err, scalar_errors(&d, &sp, &r.best));
                            }
                        }
                    }
                }
            }
        }
    }
}
