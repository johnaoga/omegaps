use criterion::{criterion_group, criterion_main, Criterion};
use omegaps::data::loader::parse_dat_str;
use omegaps::problems::concept_learning;
use omegaps::solvers::greedy::{solve_greedy, GreedyConfig};

const D1: &str =
    "1 1 1 0 0 1\n0 1 1 0 1 1\n1 0 0 1 0 1\n1 1 0 1 0 1\n0 0 0 0 0 0\n1 1 1 1 1 0\n0 0 1 0 1 0\n";

fn bench_greedy_cl_k3_d1(c: &mut Criterion) {
    let db = parse_dat_str(D1, true).unwrap();
    let circuit = concept_learning::build_circuit(db.num_items(), 3);
    c.bench_function("greedy_cl_k3_d1", |b| {
        b.iter(|| solve_greedy(&circuit, &db, &GreedyConfig::default()))
    });
}

criterion_group!(benches, bench_greedy_cl_k3_d1);
criterion_main!(benches);
