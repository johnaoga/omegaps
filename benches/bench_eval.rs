use criterion::{criterion_group, criterion_main, Criterion};
use omegaps::circuit::circuit::{CircuitBuilder, ParameterSet};
use omegaps::circuit::eval::eval_circuit;
use omegaps::circuit::node::Node;

fn bench_eval_deep_and(c: &mut Criterion) {
    let mut b = CircuitBuilder::new();
    let nodes: Vec<_> = (0..20)
        .map(|i| b.add_node(Node::Input { item: i }))
        .collect();
    let root = b.add_node(Node::And { children: nodes });
    let circuit = b.build(root);
    let tx: Vec<bool> = vec![true; 20];
    let ps = ParameterSet::new();
    c.bench_function("eval_and_20_inputs", |b| {
        b.iter(|| eval_circuit(&circuit, &ps, &tx))
    });
}

criterion_group!(benches, bench_eval_deep_and);
criterion_main!(benches);
