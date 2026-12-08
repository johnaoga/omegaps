# CLAUDE.md — omegaps

> A Rust DSL + solver framework that models k-pattern-set mining problems as parameter
> learning on Boolean circuits, with Greedy and MIP (HiGHS) back-ends.

## What this is

`omegaps` reimplements the system from "Modeling Pattern Set Mining using Boolean Circuits"
(Aoga, Nijssen, Schaus — UCLouvain) in Rust. The core idea: a user builds a Boolean circuit
(DAG of AND/OR/NOT gates + macro gates) using layer-builder macros, defines an objective
(prediction error over a Boolean database), then hands it to either a Greedy or MIP solver.
This unifies five learning problems — Concept Learning (CL), Rule List Learning (RL),
Pattern Decision Trees (PDT), Conceptual Clustering (CC), Boolean Matrix Factorization (BMF).

## Current state

**Implemented.** Circuit eval (scalar + bitset), loader, CV, DSL, all five problems, greedy,
MIP (feature `mip`), CLI (`run`/`bench`/`info`), examples, experiment scripts.
The phase notes below are kept as design documentation.

## Module map

| Module | File | Depends on |
|--------|------|------------|
| `circuit::node` | `src/circuit/node.rs` | nothing |
| `circuit::circuit` | `src/circuit/circuit.rs` | node |
| `circuit::eval` | `src/circuit/eval.rs` | circuit, node |
| `dsl::layer` | `src/dsl/layer.rs` | node |
| `dsl::builder` | `src/dsl/builder.rs` | circuit, layer |
| `data::database` | `src/data/database.rs` | nothing |
| `data::loader` | `src/data/loader.rs` | database |
| `solvers::result` | `src/solvers/result.rs` | node |
| `solvers::greedy` | `src/solvers/greedy.rs` | circuit, eval, database, result |
| `solvers::mip` | `src/solvers/mip.rs` | circuit, database, result |
| `problems::*` | `src/problems/*.rs` | dsl::builder |

## Recommended implementation order

### Phase 1 — Core circuit (make `tests/test_circuit_eval.rs` pass)
1. `src/circuit/node.rs` — Node enum is already defined; nothing to do
2. `src/circuit/circuit.rs` — implement `CircuitBuilder::add_node`, `build()`
3. `src/circuit/eval.rs` — implement `eval_circuit()`, `compute_error()`

Key logic for each gate type:
- `And { children }`: output = all children are true
- `Or { children }`: output = any child is true
- `Not { child }`: output = !child
- `SelectableOr { params, inputs }`: output = any (params[i] AND inputs[i])
  Semantics: `(w₁∧v₁) ∨ (w₂∧v₂) ∨ … ∨ (wₙ∧vₙ)`
- `SelectableAnd { params, inputs }`: output = all (NOT params[i] OR inputs[i])
  Semantics: `(¬w₁∨v₁) ∧ (¬w₂∨v₂) ∧ … ∧ (¬wₙ∨vₙ)`
  — a param being false means "don't require this input", true means "require it"
- `SoftGate { params, inputs, threshold }`: count selected+active inputs; compare to threshold
  `Σᵢ (params[i] AND inputs[i]) ≥ α`
- `Input { item }`: look up `transaction[item]`
- `Param { param_id }`: look up `params.contains(node_id)` — note: use the NodeId of the
  Param node itself, not param_id, to check membership in ParameterSet

Topological eval: use the node's index in `circuit.nodes` as its NodeId; iterate in order
(nodes are stored in topological order by the builder).

### Phase 2 — Data loading (make `tests/test_data_loader.rs` pass)
4. `src/data/loader.rs` — parse CP4IM `.dat` format
   Format: each row is space-separated 0/1 values; last column is optional class label.
   Lines starting with `#` are comments and should be skipped.
   See `examples/data/d1.dat` for reference.

### Phase 3 — DSL macros (make `tests/test_circuit_eval.rs` DSL section pass)
5. `src/dsl/layer.rs` — Layer is already a thin wrapper; nothing much to do
6. `src/dsl/builder.rs` — implement each layer macro:
   - `input_layer(m)` → creates m Input nodes, returns Layer
   - `and_selection_layer(builder, input, k)` → k SelectableAnd nodes
   - `not_layer(builder, input)` → one Not per node
   - `or_selection_layer(builder, input)` → one SelectableOr node
   - `soft_layer(builder, input, k)` → k SoftGate nodes with Learned threshold

### Phase 4 — Problems (make `tests/test_problems.rs` pass)
7. Implement `build_circuit` in each problems/ module
   Follow the circuit architecture from specs.md § Problem Encodings

### Phase 5 — Greedy solver (make `tests/test_greedy_solver.rs` pass)
8. `src/solvers/greedy.rs` — Algorithm 1 from the paper:
   ```
   W ← ∅;  minErr ← error(W, D)
   loop:
       w* ← argmin_{i ∈ P \ W}  error(W ∪ {i}, D)
       if error(W ∪ {w*}) < minErr: W ← W ∪ {w*}; minErr updated
       else: break
       if P \ W = ∅ or minErr = 0: break
   return W
   ```
   Tie-breaking: lowest NodeId wins.
   OR-root optimisation: when root is SelectableOr and task is RL/PDT, the top-level
   label params can be assigned analytically per transaction (see specs.md § Greedy Solver).
   CC/BMF initialisation: start with all params = 1 (W = all param NodeIds).

### Phase 6 — MIP solver (make `tests/test_mip_solver.rs` pass) [optional — needs HiGHS]
9. `src/solvers/mip.rs` — gate linearisation (see specs.md § MIP Solver table)
   Gate linearisation constraints:
   - AND(x₁..xₘ) → y: `y ≤ xᵢ ∀i`, `y ≥ Σxᵢ−(m−1)`, `y ≥ 0`
   - OR(x₁..xₘ) → y:  `y ≥ xᵢ ∀i`, `y ≤ Σxᵢ`, `y ≤ 1`
   - NOT(x) → y: `y = 1 − x`
   Create one copy of the circuit per transaction; params are shared.

## How to run tests

```bash
# Run all tests (most will fail until implemented)
cargo test

# Run only circuit eval tests
cargo test --test test_circuit_eval

# Run only greedy solver tests
cargo test --test test_greedy_solver

# Run with output visible
cargo test -- --nocapture

# Run with proptest (property tests are inline in source modules)
cargo test proptest

# Build in release for experiments
cargo build --release
```

## Run an example

```bash
cargo run --example concept_learning
cargo run --example rule_learning
```

## CLI usage (once implemented)

```bash
# Greedy concept learning, k=3, on D1
cargo run -- run cl --data examples/data/d1.dat --k 3 --solver greedy

# MIP rule learning, k=3, time limit 60s
cargo run -- run rl --data examples/data/d1.dat --k 3 --solver mip --time-limit 60

# Dataset info
cargo run -- info --data examples/data/d1.dat
```

## Decisions already made (from specs.md)

| Decision | Rationale |
|----------|-----------|
| Rust instead of Scala/JVM | No 8GB memory requirement; better perf on large datasets |
| HiGHS as default MIP solver | Open-source MIT, excellent performance, `highs` Rust crate |
| Builder DSL (not parsed language) | Type-safe construction; no parser complexity |
| `todo!()` for all stubs | Panics at runtime → tests fail clearly without hiding errors |
| Fixed seed 42 for k-fold CV | Reproducibility across machines |
| k-fold CV in Rust | Python only needed for plotting |

## Things to be careful about

- `Threshold::Learned(Vec<NodeId>)` is **unary**: α = number of those params that are on.
- `Circuit::kind` (`CircuitKind`) decides the examples/targets: `Supervised` (labels),
  `Clustering` (target 1 for all; the CC circuit outputs "exactly one cluster covers"),
  `MatrixFactorization` (one example per cell, one-hot row/col inputs).
- `GreedyConfig::default()` has `or_root_optimisation: true` — plain Algorithm 1 stalls at
  error 2 on D1 (opening a concept needs selector + item at once). Root selectors/labels
  are re-chosen by forward selection after each step.
- BMF column params are wired through ¬ (on = column *excluded*), so all-on = empty factors.
  Without this, all-on gives k identical full factors and no single flip helps.
- Greedy is weak on CC (D1, k=2: greedy error 6 vs MIP 1) and on soft gates (it cannot move an
  item and α together); the paper only reports MIP for those. MIP is validated against brute
  force on random circuits (`solvers::mip` tests).
- The greedy keeps every gate as a bitset over examples (`BitEvaluator`) and only recomputes
  a flipped param's ancestors.
- `ParameterSet` stores **NodeId** values (the index of the Param node in `circuit.nodes`),
  NOT `param_id`. When checking if a Param node is "on", check `params.0.contains(&node_id)`.
- Nodes in `circuit.nodes` MUST be stored in topological order (parents after children).
  The builder must enforce this by only allowing you to reference previously-added nodes.
- SelectableAnd semantics: a param being **false** means the input is ignored (not required);
  **true** means the input IS required. So an empty pattern (all params false) matches everything.
- For CC/BMF, the greedy starts with ALL params set to 1 (inverted from CL/RL/PDT).
- `compute_error` for CC is NOT the same as CL: CC error = #transactions covered by ≠ 1 cluster.
- BMF expands the database: each original cell (t, i) becomes a new training example.
  This can reach ~1M rows for Mush. Add an early abort with a warning for MIP.
- MIP gap is reported as a fraction [0, 1], not percentage.

## Out of scope (don't implement)

- Gradient-based / continuous optimization
- Non-Boolean features
- File-based DSL interpreter
- Meta-heuristic / large neighborhood search
- Circuit visualization / Graphviz export

## Success

All tests in `tests/` pass with `cargo test`. The examples in `examples/` produce output
matching the paper's examples (CL Example 2: error ≤ 1 for k=3 on D1; BMF Example 6:
error=2 for k=2 on D2).

See `specs.md` for complete acceptance criteria and the full formal background.
