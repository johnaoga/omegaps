//! F8: search in the space of m-of-n gates.
//!
//! 1. `gate_step`: the example-driven walk of Rückert & Kramer, extended to alpha-gates. A random
//!    misclassified row is drawn, and one gate that can correct it is moved one unit towards the
//!    row. With margin = (#selected items present in the row) - alpha, the moves that raise the
//!    margin by one are: add a present item; drop an absent item and lower alpha; lower alpha.
//!    The moves that lower it by one are: add an absent item and raise alpha; drop a present item;
//!    raise alpha. On an AND (alpha = #items) the second move of the first list is "remove a
//!    failing literal" and the first of the second list is "add an excluding literal". (The original
//!    walk's greedy choices range over all literals, also those that leave the row as it is.)
//! 2. `tighten`: turns every gate into an AND, one unit of slack (#items - alpha) at a time, always
//!    by the change that costs the fewest training errors.
//! 3. `run_gate_space`: solves an itemset circuit by searching over gates and tightening. An AND is
//!    a gate without slack, so no itemset model is lost.
use super::*;

impl<'a> State<'a> {
    /// A uniformly random misclassified row.
    fn random_error_row(&self, rng: &mut Rng) -> Option<usize> {
        if self.err == 0 {
            return None;
        }
        let d = self.d;
        let out = self.output();
        let mut r = rng.below(self.err);
        for w in 0..d.nw {
            let mut x = (out[w] ^ d.y[w]) & d.full[w];
            let c = x.count_ones() as usize;
            if r < c {
                for _ in 0..r {
                    x &= x - 1;
                }
                return Some(w * 64 + x.trailing_zeros() as usize);
            }
            r -= c;
        }
        None
    }

    /// One step of the example-driven walk on alpha-gates. Returns false if no move exists.
    pub(super) fn gate_step(&mut self, rng: &mut Rng, pg1: f64, pg2: f64, ps: f64) -> bool {
        let d = self.d;
        let k = self.sp.k;
        let Some(row) = self.random_error_row(rng) else {
            return false;
        };
        let yv = d.label(row);
        let c: Vec<bool> = (0..k)
            .map(|t| (self.cov[t][row / 64] >> (row % 64)) & 1 == 1)
            .collect();
        let (mut gen, mut spe) = (Vec::new(), Vec::new());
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
        // no single gate corrects the row: move any gate, in either direction
        let blocked = gen.is_empty() && spe.is_empty();
        let (t, up) = if blocked {
            // as rk_step: a random gate on the row's decision path (RL: the rules up to the
            // first that fires; PDT: the nodes on its path; CL: any gate)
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
            (t, !c[t])
        } else if (yv && !gen.is_empty()) || spe.is_empty() {
            let need = |t: usize| self.mo.alpha[t] as i64 - self.cnt[t][row] as i64;
            let t = if rng.unit() < pg1 {
                gen[rng.below(gen.len())]
            } else {
                let b = gen.iter().map(|&t| need(t)).min().unwrap();
                let v: Vec<usize> = gen.iter().copied().filter(|&t| need(t) == b).collect();
                v[rng.below(v.len())]
            };
            (t, true)
        } else {
            (spe[rng.below(spe.len())], false)
        };
        let mv = self.unit_move(
            t,
            row,
            up,
            blocked || rng.unit() < if up { pg2 } else { ps },
            rng,
        );
        match mv {
            Some(mv) => self.apply(mv),
            None => {
                // a gate with no legal unit move (e.g. empty): draw it again
                self.random_pattern(t, rng);
                self.recompute_pattern(t);
                self.refresh();
            }
        }
        if self.sp.task != Task::Cl {
            self.refit_labels();
        }
        true
    }

    /// A move of gate t that changes the margin of `row` by one unit (up or down): a random one
    /// (kind first, then item), or the one with the best training objective, ties at random.
    fn unit_move(
        &mut self,
        t: usize,
        row: usize,
        up: bool,
        random: bool,
        rng: &mut Rng,
    ) -> Option<Mv> {
        let d = self.d;
        let a = self.mo.alpha[t];
        let items = &self.mo.items[t];
        let ns = items.len();
        let can_add = ns < self.cap(t).min(d.m);
        let mut ins = vec![false; d.m];
        for &j in items {
            ins[j] = true;
        }
        // three kinds of moves; `with` lists the items each can use
        let (mut k0, mut k1) = (Vec::new(), Vec::new());
        for j in 0..d.m {
            let x = d.bit(row, j);
            if up {
                if can_add && !ins[j] && x {
                    k0.push(Mv::Add(t, j));
                } else if ins[j] && !x && a >= 2 {
                    k1.push(Mv::DropDown(t, j));
                }
            } else if can_add && !ins[j] && !x {
                k0.push(Mv::AddUp(t, j));
            } else if ins[j] && x && ns > a {
                k1.push(Mv::Drop(t, j));
            }
        }
        let k2 = if up && a >= 2 {
            vec![Mv::Alpha(t, a - 1)]
        } else if !up && a < ns {
            vec![Mv::Alpha(t, a + 1)]
        } else {
            vec![]
        };
        let kinds: Vec<Vec<Mv>> = [k0, k1, k2].into_iter().filter(|v| !v.is_empty()).collect();
        if kinds.is_empty() {
            return None;
        }
        if random {
            let v = &kinds[rng.below(kinds.len())];
            return Some(v[rng.below(v.len())]);
        }
        // exact scores: only rows at the boundary count (cnt = alpha - 1 when moving up, alpha down)
        let (g, h) = self.context(t);
        let edge = if up { a as i64 - 1 } else { a as i64 };
        let mut eg = vec![0 as Word; d.nw];
        let mut eh = vec![0 as Word; d.nw];
        for (i, &v) in self.cnt[t].iter().enumerate() {
            if v as i64 == edge {
                let b = 1u64 << (i % 64);
                eg[i / 64] |= b & g[i / 64];
                eh[i / 64] |= b & h[i / 64];
            }
        }
        let all = pc(&eg) as i64 - pc(&eh) as i64;
        let with = |j: usize| pc2(&eg, d.col(j)) - pc2(&eh, d.col(j));
        let lam = self.sp.lam;
        let mut best = (f64::INFINITY, Vec::new());
        let mut evals = 0;
        for mv in kinds.into_iter().flatten() {
            let s = match mv {
                Mv::Add(_, j) => with(j) as f64 + lam,
                Mv::DropDown(_, j) => (all - with(j)) as f64 - lam,
                Mv::AddUp(_, j) => -(all - with(j)) as f64 + lam,
                Mv::Drop(_, j) => -with(j) as f64 - lam,
                Mv::Alpha(..) => (if up { all } else { -all }) as f64,
                Mv::Swap(..) => unreachable!(),
            };
            evals += 1;
            if s < best.0 - EPS {
                best = (s, vec![mv]);
            } else if (s - best.0).abs() <= EPS {
                best.1.push(mv);
            }
        }
        self.evals += evals;
        Some(best.1[rng.below(best.1.len())])
    }

    /// Total slack: sum over gates of #items - alpha (0 iff every gate is an AND).
    pub fn slack(&self) -> usize {
        (0..self.sp.k)
            .map(|t| self.mo.items[t].len().abs_diff(self.mo.alpha[t]))
            .sum()
    }

    /// Turn every gate into an AND, one unit of slack at a time, each time by the change (raise
    /// alpha, or drop one item) with the best training objective.
    pub fn tighten(&mut self) {
        for t in 0..self.sp.k {
            if self.mo.alpha[t] == 0 {
                self.mo.items[t].clear(); // always true = the empty AND
            }
            self.mo.alpha[t] = self.mo.alpha[t].min(self.mo.items[t].len());
            self.recompute_pattern(t);
        }
        self.refresh();
        while let Some(t) = (0..self.sp.k).find(|&t| self.mo.alpha[t] < self.mo.items[t].len()) {
            let a = self.mo.alpha[t];
            let (g, h) = self.context(t);
            let mut eg = vec![0 as Word; self.d.nw];
            let mut eh = vec![0 as Word; self.d.nw];
            for (i, &v) in self.cnt[t].iter().enumerate() {
                if v as usize == a {
                    let b = 1u64 << (i % 64);
                    eg[i / 64] |= b & g[i / 64];
                    eh[i / 64] |= b & h[i / 64];
                }
            }
            let mut best = (-(pc(&eg) as f64 - pc(&eh) as f64), Mv::Alpha(t, a + 1));
            for &j in &self.mo.items[t] {
                let col = self.d.col(j);
                let s = -(pc2(&eg, col) - pc2(&eh, col)) as f64 - self.sp.lam;
                if s < best.0 - EPS {
                    best = (s, Mv::Drop(t, j));
                }
            }
            self.apply(best.1);
        }
    }
}

/// Itemset circuit `sp` searched over gates. Time slices of growing length alternate between
/// (1) the gate search (`run` on the same circuit with alpha-gates, continued from its last model)
/// and (2) tightening its best model to ANDs, then the usual descent + ILS on itemsets.
pub fn run_gate_space(d: &BitData, sp: &Spec, start: Model, cfg: &LsConfig) -> LsResult {
    assert!(
        !sp.soft,
        "gate space is a search space for itemset circuits"
    );
    let t0 = Instant::now();
    let left = || cfg.budget_s - t0.elapsed().as_secs_f64();
    let hit = |o: f64| cfg.target.is_some_and(|tg| o <= tg + EPS);
    let soft = Spec {
        soft: true,
        ..sp.clone()
    };
    let mut gate = start.clone();
    gate.alpha = gate.items.iter().map(|v| v.len()).collect();
    let mut and = State::new(d, sp.clone(), start);
    let (start_obj, start_err) = (and.obj, and.err);
    let mut best = (and.mo.clone(), and.obj, and.err, 0.0);
    let mut trace = vec![(0.0, and.obj, and.err)];
    let (mut iters, mut evals) = (0u64, 0u64);
    let mut slice = 0.05f64;
    let mut round = 0u64;
    let mut first = None;
    while left() > 0.0 && !hit(best.1) && best.1 > EPS {
        // (1) gates
        let mut gs = State::new(d, soft.clone(), gate);
        let c = LsConfig {
            budget_s: slice.min(left()),
            seed: cfg.seed.wrapping_mul(9_176).wrapping_add(round),
            gate_kick: true,
            gate_space: false,
            ..*cfg
        };
        let r = run(&mut gs, &c);
        iters += r.iters;
        evals += r.evals;
        gate = r.best.clone();
        // (2) tighten, then search over itemsets
        let mut ts = State::new(d, soft.clone(), r.best);
        ts.tighten();
        if ts.obj <= and.obj + EPS {
            and.set_model(&ts.mo);
        }
        if left() <= 0.0 && and.obj >= best.1 - EPS {
            break;
        }
        let c = LsConfig {
            budget_s: (slice / 2.0).min(left()).max(0.0),
            seed: cfg.seed.wrapping_mul(5_381).wrapping_add(round),
            hybrid: false,
            gate_space: false,
            ..*cfg
        };
        let base = t0.elapsed().as_secs_f64();
        let r = run(&mut and, &c);
        iters += r.iters;
        evals += r.evals;
        and.set_model(&r.best);
        first.get_or_insert((r.first_obj, base + r.first_s));
        if r.best_obj < best.1 - EPS {
            let s = base + r.best_s;
            best = (r.best.clone(), r.best_obj, r.best_err, s);
            trace.push((s, r.best_obj, r.best_err));
        }
        round += 1;
        if round % 4 == 0 {
            slice *= 2.0;
            // a fresh start in gate space per cycle; the itemset model is kept
            let mut rng = Rng::new(cfg.seed.wrapping_mul(31).wrapping_add(round));
            gate = random_model(&soft, d.m, &mut rng);
        }
    }
    let (first_obj, first_s) = first.unwrap_or((start_obj, 0.0));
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
        evals,
        total_s: t0.elapsed().as_secs_f64(),
        trace,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, m: usize, seed: u64) -> BitData {
        let mut r = Rng::new(seed);
        let x: Vec<u8> = (0..n * m).map(|_| (r.below(5) < 3) as u8).collect();
        let y: Vec<u8> = (0..n)
            .map(|i| {
                let c: u8 = x[i * m..i * m + 5].iter().sum();
                (c >= 4) as u8 ^ (r.below(12) == 0) as u8
            })
            .collect();
        BitData::from_dense(n, m, &x, &y)
    }

    fn spec(task: Task, soft: bool) -> Spec {
        Spec {
            task,
            k: 3,
            depth: 2,
            soft,
            lam: 0.0,
            max_items: usize::MAX,
            max_total: usize::MAX,
        }
    }

    /// Unit moves change the row's margin by exactly one, and the chosen one is the best of all.
    #[test]
    fn unit_moves_are_exact() {
        let d = data(200, 9, 4);
        let mut rng = Rng::new(11);
        for task in [Task::Cl, Task::Rl, Task::Pdt] {
            for _ in 0..60 {
                let sp = spec(task, true);
                let mo = random_model(&sp, d.m, &mut rng);
                let mut st = State::new(&d, sp.clone(), mo);
                let (t, row, up) = (rng.below(3), rng.below(d.n), rng.below(2) == 0);
                let margin = |s: &State| s.cnt[t][row] as i64 - s.mo.alpha[t] as i64;
                let m0 = margin(&st);
                let Some(best) = st.unit_move(t, row, up, false, &mut rng) else {
                    continue;
                };
                let score = |mv: Mv| {
                    let mut s = State::new(&d, sp.clone(), st.mo.clone());
                    s.apply(mv);
                    (s.obj, margin(&s))
                };
                let (b, mb) = score(best);
                assert_eq!(mb - m0, if up { 1 } else { -1 });
                for _ in 0..40 {
                    let mv = st
                        .clone_for_test()
                        .unit_move(t, row, up, true, &mut rng)
                        .unwrap();
                    let (o, m1) = score(mv);
                    assert_eq!(m1 - m0, if up { 1 } else { -1 }, "{mv:?}");
                    assert!(b <= o + 1e-9, "{best:?} {b} vs {mv:?} {o}");
                }
            }
        }
    }

    impl<'a> State<'a> {
        fn clone_for_test(&self) -> State<'a> {
            State::new(self.d, self.sp.clone(), self.mo.clone())
        }
    }

    /// Tightening leaves only ANDs, and an AND gate model is worth the same as the itemset model.
    #[test]
    fn tighten_gives_ands() {
        let d = data(300, 10, 9);
        let mut rng = Rng::new(5);
        for task in [Task::Cl, Task::Rl, Task::Pdt] {
            for _ in 0..30 {
                let sp = spec(task, true);
                let mut mo = random_model(&sp, d.m, &mut rng);
                mo.alpha[0] = rng.below(3);
                let mut st = State::new(&d, sp, mo);
                st.tighten();
                assert_eq!(st.slack(), 0);
                assert_eq!(st.err, errors_on(&d, &spec(task, false), &st.mo));
            }
        }
    }

    /// F10: every search keeps the total number of items within --max-total, and reports true errors.
    #[test]
    fn total_cap_holds() {
        let d = data(300, 10, 7);
        let base = || LsConfig {
            moves: Moves::Full,
            budget_s: 0.06,
            seed: 1,
            target: None,
            descent_only: false,
            pg1: 0.25,
            pg2: 0.1,
            ps: 0.1,
            gate_kick: false,
            kick_size: 1,
            restart_after: Some(0.01),
            rk_kick: 0,
            rk_mix: 1.0,
            rk_accept_any: false,
            rk_polish_every: 0,
            hybrid: false,
            hybrid_rotate: true,
            gate_walk: false,
            gate_space: false,
        };
        let mut rng = Rng::new(3);
        for task in [Task::Cl, Task::Rl, Task::Pdt] {
            for soft in [false, true] {
                for cap in [0usize, 1, 2, 4, 7, 20] {
                    let sp = Spec {
                        max_total: cap,
                        ..spec(task, soft)
                    };
                    let variants = [
                        base(),
                        LsConfig {
                            gate_kick: true,
                            ..base()
                        },
                        LsConfig {
                            hybrid: true,
                            gate_walk: soft,
                            ..base()
                        },
                        LsConfig {
                            moves: Moves::Rk,
                            gate_walk: soft,
                            ..base()
                        },
                        LsConfig {
                            moves: Moves::Swaps,
                            ..base()
                        },
                    ];
                    for (v, cfg) in variants.iter().enumerate() {
                        let mo = random_model(&sp, d.m, &mut rng);
                        assert!(mo.items.iter().map(|x| x.len()).sum::<usize>() <= cap);
                        let mut st = State::new(&d, sp.clone(), mo);
                        let r = run(
                            &mut st,
                            &LsConfig {
                                seed: v as u64,
                                ..*cfg
                            },
                        );
                        let tot: usize = r.best.items.iter().map(|x| x.len()).sum();
                        assert!(
                            tot <= cap,
                            "{task:?} soft={soft} cap={cap} variant {v}: {tot}"
                        );
                        assert!(st.lits() <= cap, "current model over the cap");
                        assert_eq!(r.best_err, errors_on(&d, &sp, &r.best));
                    }
                    if !soft {
                        let r = run_gate_space(
                            &d,
                            &sp,
                            random_model(&sp, d.m, &mut rng),
                            &LsConfig {
                                gate_space: true,
                                hybrid: true,
                                gate_walk: true,
                                ..base()
                            },
                        );
                        assert!(r.best.items.iter().map(|x| x.len()).sum::<usize>() <= cap);
                        assert_eq!(r.best_err, errors_on(&d, &sp, &r.best));
                    }
                }
            }
        }
    }

    /// The gate walk, the gate hybrid and the gate-space search report true errors.
    #[test]
    fn gate_searches_report_true_errors() {
        let d = data(300, 10, 3);
        let cfg = LsConfig {
            moves: Moves::Full,
            budget_s: 0.15,
            seed: 1,
            target: None,
            descent_only: false,
            pg1: 0.25,
            pg2: 0.1,
            ps: 0.1,
            gate_kick: true,
            kick_size: 1,
            restart_after: None,
            rk_kick: 0,
            rk_mix: 1.0,
            rk_accept_any: false,
            rk_polish_every: 0,
            hybrid: true,
            hybrid_rotate: true,
            gate_walk: true,
            gate_space: false,
        };
        for task in [Task::Cl, Task::Rl, Task::Pdt] {
            let mut rng = Rng::new(2);
            let sp = spec(task, true);
            let mut st = State::new(&d, sp.clone(), random_model(&sp, d.m, &mut rng));
            let r = run(&mut st, &cfg);
            assert_eq!(r.best_err, errors_on(&d, &sp, &r.best));
            let mut st = State::new(&d, sp.clone(), random_model(&sp, d.m, &mut rng));
            let r = run(
                &mut st,
                &LsConfig {
                    moves: Moves::Rk,
                    ..cfg
                },
            );
            assert_eq!(r.best_err, errors_on(&d, &sp, &r.best));
            let sp = spec(task, false);
            let r = run_gate_space(
                &d,
                &sp,
                random_model(&sp, d.m, &mut rng),
                &LsConfig {
                    gate_space: true,
                    ..cfg
                },
            );
            assert_eq!(r.best_err, errors_on(&d, &sp, &r.best));
            assert!(r.total_s < 1.0);
        }
    }
}
