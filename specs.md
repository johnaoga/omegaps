# ΩPs-DSL — Pattern-Set Mining via Boolean Circuits

> A domain-specific language and solver framework for modeling k-pattern-set mining problems
> (concept learning, rule list learning, decision trees, conceptual clustering, Boolean matrix
> factorization) as parameter learning on Boolean circuits, with Greedy and MIP back-ends.
>
> **Language**: Rust (reimplementation of the original Scala/JVM system described in
> "Modeling Pattern Set Mining using Boolean Circuits", Aoga, Nijssen & Schaus, UCLouvain.)

---

## Overview

| Field | Value |
|-------|-------|
| **What it is** | Embedded Rust DSL + solver framework (library + CLI) |
| **Problem it solves** | Finds small sets of discrete patterns (itemsets, rules, trees) that best explain Boolean data |
| **Key idea** | Reformulate pattern-set mining as *parameter learning on Boolean circuits*; standard MIP / greedy optimization then applies generically |
| **Users** | ML / data-mining researchers who want to compare learning models without re-implementing solvers from scratch |
| **Crate name** | `omegaps` (binary: `omegaps`, library: `omegaps::*`) |

---

## Background & Formal Definitions

### Database

An **unsupervised** Boolean database:

```
D = { (t, T_t) | t ∈ T, T_t ⊆ I }
```

A **supervised** database adds a label:

```
D = { (t, T_t, a_t) | t ∈ T, T_t ⊆ I, a_t ∈ {0,1} }
```

where `I = {1,…,m}` is the item set and `T = {1,…,n}` is the transaction set.

The database is equivalently a Boolean matrix `D_{t,i} ∈ {0,1}`.

### Boolean Circuit

A Boolean circuit `C` is a directed acyclic graph `G(V, E)` where:
- Nodes of in-degree 0 → input variables.
- Exactly one node has out-degree 0 → output.
- Each internal node is labeled with an operator from {∧, ∨, ¬}.

Variables are partitioned into `X` (input, bound to transaction data) and `W` (parameters, to be learned).

### Parameter Learning Problem

Given circuit `C`, partition `(X, W)`, and database `D`:

```
minimise  Σ_{(t,T_t,a_t)∈D}  |C(W, T_t) − a_t|
```

where `C(W, T_t)` fixes all `X`-variables to the items present in `T_t`.

### Macro Gates (shorthands)

| Gate | Symbol | Expansion | Role |
|------|--------|-----------|------|
| Selectable OR | `⊙(w,v)` | `(w₁∧v₁) ∨ … ∨ (wₙ∧vₙ)` | OR where params choose which inputs count |
| Selectable AND | `⊗(w,v)` | `(¬w₁∨v₁) ∧ … ∧ (¬wₙ∨vₙ)` | AND where params choose which inputs are required |
| Soft gate | `⊘(v,w,α)` | `Σᵢ vᵢwᵢ ≥ α` | At least α selected inputs must be true |

---

## Scope

### What it does
- Provides a builder DSL for constructing Boolean circuits via layer macros (`InputLayer`, `AndSelectionLayer`, `OrSelectionLayer`, `NotLayer`, `Layer`, `SoftLayer`).
- Evaluates a circuit on a Boolean transaction and computes prediction error.
- Solves parameter learning via **Greedy** (Algorithm 1 from the paper).
- Solves parameter learning via **MIP** (linearisation of each gate type, via HiGHS solver).
- Loads CP4IM-format Boolean datasets (`.dat` files).
- Exports learned patterns (parameter set W) and statistics (error, runtime, MIP gap).
- Ships example programs for each of the five modeled problems.
- Ships experiment scripts that reproduce Table 1 and Figure 5 from the paper.

### What it does NOT do (explicit non-features)
- Does not implement gradient-based / continuous optimization.
- Does not handle non-Boolean (e.g. numeric, ordinal) features natively.
- Does not expose a file-based DSL interpreter (the DSL is a Rust builder API; scripts are `.rs` files).
- Does not bundle a MIP solver binary — users must have HiGHS or CBC on PATH, or enable the `coin_cbc` feature.
- Does not implement the meta-heuristic (large neighborhood search) extension mentioned as future work.
- Does not visualize circuit graphs (no built-in renderer).

---

## Technical Stack

| Component | Choice | Notes |
|-----------|--------|-------|
| Language | Rust 2021 edition | stable toolchain |
| MIP solver binding | `highs` crate (HiGHS v1.x) | feature-gated; falls back to CBC via `coin_cbc` |
| Greedy solver | stdlib only | no external deps |
| Data loading | custom parser | CP4IM `.dat` format (space-separated Boolean matrix + optional label column) |
| CLI | `clap` v4 | subcommands: `run`, `bench`, `info` |
| Serialisation | `serde` + `serde_json` | stats output |
| Testing | `cargo test` + `proptest` | property tests for circuit evaluation |
| Benchmarking | `criterion` | solver timing |
| Experiment runner | `cargo xtask` or shell scripts | calls `omegaps bench` on each dataset |

---

## Architecture

```
omegaps/
├── src/
│   ├── lib.rs               # re-exports; public API surface
│   ├── circuit/
│   │   ├── mod.rs
│   │   ├── node.rs          # Node enum + NodeId
│   │   ├── circuit.rs       # Circuit (DAG) + builder
│   │   └── eval.rs          # eval_node(), eval_circuit()
│   ├── dsl/
│   │   ├── mod.rs
│   │   ├── layer.rs         # Layer type + LayerHandle
│   │   └── macros.rs        # InputLayer, AndSelectionLayer, etc.
│   ├── data/
│   │   ├── mod.rs
│   │   ├── database.rs      # Database struct
│   │   └── loader.rs        # CP4IM .dat parser
│   ├── solvers/
│   │   ├── mod.rs           # Solver trait
│   │   ├── greedy.rs        # GreedySolver (Algorithm 1)
│   │   ├── mip.rs           # MipSolver (HiGHS/CBC backend)
│   │   └── result.rs        # SolverResult, SolverStats
│   ├── problems/
│   │   ├── mod.rs
│   │   ├── concept_learning.rs
│   │   ├── rule_learning.rs
│   │   ├── decision_tree.rs
│   │   ├── conceptual_clustering.rs
│   │   └── bmf.rs
│   └── main.rs              # CLI entry point
├── examples/
│   ├── README.md
│   ├── data/                # small hand-crafted datasets (D1, D2 from paper)
│   ├── concept_learning.rs
│   ├── rule_learning.rs
│   ├── decision_tree.rs
│   ├── conceptual_clustering.rs
│   └── bmf.rs
├── experiments/
│   ├── README.md
│   ├── download_datasets.sh # fetches CP4IM datasets
│   ├── run_table1.sh        # reproduces Table 1 (all datasets, k=5)
│   ├── run_figure5.sh       # reproduces Figure 5 (Hepa, k=1..5)
│   ├── results/             # output JSON files land here
│   └── analysis/
│       ├── table1.py        # formats Table 1 from JSON results
│       └── figure5.py       # plots Figure 5
├── Cargo.toml
└── CLAUDE.md                # context for future Claude Code sessions
```

Data flow for a typical solve:
```
User writes builder code
        │
        ▼
  DSL macros (dsl/)
  build layers + connect edges
        │
        ▼
  circuit::Circuit  (DAG: NodeId → Node, edges)
        │
  ┌─────┴──────┐
  │            │
  Greedy     MipSolver
  Solver       │ linearises each gate
  (Algorithm 1)│ calls HiGHS/CBC
  │            │
  └─────┬──────┘
        │
  SolverResult { params_W, error, runtime, gap? }
        │
        ▼
   print / JSON export
```

---

## Core Data Structures

### `Node` (circuit/node.rs)

```rust
pub type NodeId = usize;

#[derive(Debug, Clone)]
pub enum Node {
    /// Input variable — bound to D_{t,i} for transaction t
    Input { item: usize },

    /// Parameter variable — boolean decision variable in W
    Param { param_id: usize },

    /// AND gate: output = ∧ of children
    And { children: Vec<NodeId> },

    /// OR gate: output = ∨ of children
    Or { children: Vec<NodeId> },

    /// NOT gate: output = ¬child
    Not { child: NodeId },

    /// Selectable OR macro ⊙: (w₁∧v₁) ∨ … ∨ (wₙ∧vₙ)
    /// `params` are NodeId of Param nodes; `inputs` are NodeId of data-side nodes
    SelectableOr { params: Vec<NodeId>, inputs: Vec<NodeId> },

    /// Selectable AND macro ⊗: (¬w₁∨v₁) ∧ … ∧ (¬wₙ∨vₙ)
    SelectableAnd { params: Vec<NodeId>, inputs: Vec<NodeId> },

    /// Soft gate ⊘(v, w, α): Σ vᵢwᵢ ≥ α
    /// α is itself a Param node when learned, or a fixed usize
    SoftGate { params: Vec<NodeId>, inputs: Vec<NodeId>, threshold: Threshold },
}

pub enum Threshold {
    Fixed(usize),
    Learned(NodeId),  // α is a parameter
}
```

### `Circuit` (circuit/circuit.rs)

```rust
pub struct Circuit {
    pub nodes: Vec<Node>,  // indexed by NodeId
    pub output: NodeId,    // the single output node
    pub params: Vec<NodeId>,  // all Param NodeIds (= W)
    pub inputs: Vec<NodeId>,  // all Input NodeIds (= X)
}
```

### `Database` (data/database.rs)

```rust
pub struct Database {
    pub n_transactions: usize,       // |T|
    pub n_items: usize,              // |I|
    pub data: Vec<Vec<bool>>,        // data[t][i]
    pub labels: Option<Vec<bool>>,   // a_t for supervised tasks
}
```

### `ParameterSet` (solvers/result.rs)

```rust
/// A subset of parameter nodes set to True (the rest are False)
pub struct ParameterSet(pub HashSet<NodeId>);

pub struct SolverResult {
    pub params: ParameterSet,
    pub error: usize,            // objective value
    pub runtime_ms: u64,
    pub mip_gap: Option<f64>,    // only for MIP
    pub proved_optimal: bool,
}
```

### `Layer` (dsl/layer.rs)

```rust
/// A named collection of NodeIds, as returned by DSL macros
pub struct Layer {
    pub nodes: Vec<NodeId>,
}

impl Layer {
    pub fn network(&self, circuit: &Circuit) -> Network { … }
    pub fn get(&self, idx: usize) -> NodeId { self.nodes[idx] }
}
```

---

## Features (what the system must do)

### DSL Layer Macros

Each macro appends new nodes to a `CircuitBuilder` and returns a `Layer`.

#### `InputLayer(m: usize) -> Layer`
- Creates `m` Input nodes, one per item in `I`.
- **Output**: Layer of `m` input nodes.

#### `AndSelectionLayer(input: &Layer, k: usize) -> Layer`
- Creates `k` SelectableAnd nodes.
- Each node has `m` param edges (one per item) and takes `input` as data edges.
- **Output**: Layer of `k` nodes; each represents one candidate pattern (itemset).
- Corresponds to Layer 1 in Fig. 2 of the paper (item selection per rule/concept).

#### `NotLayer(input: &Layer) -> Layer`
- Creates one NOT node per node in `input`.
- **Output**: Layer of same size.

#### `OrSelectionLayer(input: &Layer) -> Layer`
- Creates one SelectableOr node.
- Selectable over all nodes in `input`.
- **Output**: Layer of 1 node (the OR output).

#### `SoftLayer(input: &Layer, k: usize) -> Layer`
- Creates `k` SoftGate nodes.
- Each has selectable params over `input` nodes; threshold α is itself a learned param.
- Used for soft-rule classifiers (Section 7 of paper).

#### `Layer::compose(node_exprs: &[NodeId]) -> Layer`
- Wraps explicit node IDs into a layer.
- Used when hand-wiring order constraints (Layer 2 for rule lists).

#### `.network() -> Circuit`
- Finalises and returns the DAG.

### Circuit Evaluation

```rust
fn eval_circuit(
    circuit: &Circuit,
    transaction: &[bool],   // X assignment: item → true/false
    params: &ParameterSet,  // W assignment: which params are true
) -> bool
```

- Topological order traversal.
- For `SelectableOr(params, inputs)`: compute `∨ᵢ (params[i] ∧ inputs[i])`.
- For `SelectableAnd(params, inputs)`: compute `∧ᵢ (¬params[i] ∨ inputs[i])`.
- For `SoftGate`: count selected active inputs, compare to threshold.
- Returns the Boolean value at `circuit.output`.

### Error Computation

```rust
fn compute_error(
    circuit: &Circuit,
    db: &Database,
    params: &ParameterSet,
) -> usize
```

- Σ over transactions of `|C(W, T_t) − a_t|`.
- For unsupervised tasks (BMF, CC): error defined per problem (see `problems/`).

### Greedy Solver (Algorithm 1)

```
W ← ∅;  minErr ← error(W, D)
loop:
    w* ← argmin_{i ∈ P \ W}  error(W ∪ {i}, D)
    if error(W ∪ {w*}) < minErr:
        W ← W ∪ {w*};  minErr ← error(W, D)
    else: break
    if P \ W = ∅ or minErr = 0: break
return W
```

**Optimisation for OR-rooted circuits** (rule lists, PDTs): when the root is a SelectableOr node, the optimal label assignment for each transaction can be computed directly from the choices below — do not search over the top-level OR's param children during the greedy loop (see paper p.9).

**Initialisation for CC / BMF**: start with all params = 1 (insert ¬ nodes between params and their connections, i.e. negate the initial W as described in paper p.10).

**Inputs**: `Circuit`, `Database`, optional `TimeLimit`.
**Output**: `SolverResult`.

### MIP Solver

Linearises the Boolean circuit:

| Gate type | Variables | Constraints |
|-----------|-----------|-------------|
| AND(x₁,…,xₘ) → y | y ∈ {0,1} | y ≤ xᵢ ∀i; y ≥ Σxᵢ−(m−1); y ≥ 0 |
| OR(x₁,…,xₘ) → y | y ∈ {0,1} | y ≥ xᵢ ∀i; y ≤ Σxᵢ; y ≤ 1 |
| NOT(x) → y | y ∈ {0,1} | y = 1 − x |
| SoftGate(v,w,α) → y | uᵢ=vᵢ∧wᵢ | uᵢ ≤ vᵢ; uᵢ ≤ wᵢ; Σuᵢ − α + (1−y)n ≥ 0; Σuᵢ − α − yn + 1 ≤ 0 |

For each transaction `t`, a **copy of the circuit** is instantiated (input variables fixed to `D_{t,i}`).
Parameters W are **shared** across all copies.
Objective: `min Σ_t  [ y_t · (1 − a_t)  +  (1 − y_t) · a_t ]`  (= total error).

**MIP back-end**: use the `highs` Rust crate (default) or `coin_cbc` (feature flag).
Accept a `time_limit_secs: u64` and report the gap at timeout.

**Pre-solving**: the MIP pre-solver in HiGHS/CBC often reduces variables and constraints dramatically (paper reports >97% reduction on Audi dataset). No custom pre-solver is needed; rely on the solver's built-in.

**Inputs**: `Circuit`, `Database`, `SolverConfig { time_limit_secs, threads }`.
**Output**: `SolverResult` with `mip_gap` and `proved_optimal`.

---

## Problem Encodings (`problems/`)

Each problem module exposes a function:
```rust
pub fn build_circuit(m: usize, k: usize) -> (Circuit, CircuitKind)
```
where `CircuitKind` determines greedy initialisation and OR-root optimisation.

### Concept Learning (CL)
- Layer 1: `AndSelectionLayer(input, k)` → k itemsets.
- Layer 2: `OrSelectionLayer(layer1)` → predict 1 if any concept covers transaction.
- Label a_t from database; minimise misclassification.
- Fig. 3a of paper.

### Rule List Learning (RL)
- Layer 1: `AndSelectionLayer(input, k)` → k rule bodies (itemsets).
- Layer 2: order constraint nodes (default rule ∅ → L^(k)): each rule r fires only if all previous rules did not match.
- Layer 3: `Layer(labels L^(1)..L^(k))` → class label per rule (each is a Param).
- Root: SelectableOr with order constraints.
- Fig. 2 of paper.
- OR-root greedy optimisation applies.

### Pattern Decision Tree (PDT)
- Complete binary tree of depth `d = ceil(log2(k+1))`.
- Layer 1: `AndSelectionLayer(input, k)` → k internal node itemsets.
- Each leaf node is a label parameter.
- Left branch fires when itemset present; right branch fires when absent (¬).
- Root: OR over leaf predictions.
- Fig. 3b of paper.

### Conceptual Clustering (CC)
- Same as CL circuit, but training label = 1 for all transactions; error = #transactions not covered by exactly one cluster.
- Greedy starts with all params = 1 (inverted initialisation).
- Fig. 3c of paper.

### Boolean Matrix Factorization (BMF)
- Expand database: each cell (t, i) becomes an example; item = {t-index, i-index}.
- Layer bottom: identifies transaction-sets and itemsets.
- Layer top: Boolean matrix product.
- Two SelectableOr nodes representing A and B matrices.
- Error = #mismatched cells.
- Greedy starts with all params = 1.
- Fig. 3d of paper.

---

## Data Model

### CP4IM `.dat` format
```
# Optional header with metadata
<item_1> <item_2> ... <item_m>   # space-separated row for transaction 1
...
```
For supervised datasets the last column is a class label (0 or 1).

### Internal representation
```rust
Database {
    n_transactions: usize,
    n_items: usize,
    data: Vec<BitVec>,        // dense bit-packed rows (ndarray or bitvec crate)
    labels: Option<Vec<bool>>,
}
```

Use `bitvec` for efficient bitwise AND when computing covers.

---

## Error Handling (design)

| Situation | Handling |
|-----------|----------|
| Dataset file not found | `anyhow::Error` → `cli` prints message and exits 1 |
| MIP solver not found on PATH | Early check at startup; informative error with install hint |
| MIP infeasible | Treated as "no solution found within time limit" |
| k > n_items | Return error from builder (not a panic) |
| Zero transactions | Return `SolverResult { error: 0, params: ∅, … }` immediately |
| Cycle in DAG (should not happen via DSL) | Debug-assert in eval; in release, detect in `network()` with DFS |
| Time limit exceeded (greedy) | Return best-so-far result with `proved_optimal: false` |

---

## Testing Strategy

### Unit tests (co-located in source files)
- `eval.rs`: eval each gate type on all 2ⁿ input combos for small n.
- `loader.rs`: parse each example `.dat` file; check dimensions.
- `greedy.rs`: on D₁ (Fig. 1a of paper) with k=3 for RL, verify error ≤ 1.
- `mip.rs`: same small instance, verify same optimal error as greedy.
- `dsl/`: build a rule-list circuit with m=3, k=3 (Algorithm 2 from paper); assert node count.

### Property tests (`proptest`)
- `eval_circuit` agrees with truth-table for all 2^|W| assignments on small circuits.
- `greedy_solver` never increases the error after convergence.
- `compute_error` ≥ 0 and ≤ n_transactions.

### Integration tests (`tests/`)
- Full solve on each example `.dat` file for each problem type.
- Assert error within expected range (± 1 of paper's Table 1 for small datasets).

### Experiment validation
- `run_table1.sh` outputs JSON; `table1.py` asserts that test accuracy is within 5% of paper values (tolerance for solver version differences).

---

## CLI Design

```
omegaps run <problem> --data <file.dat> --k <int> --solver <greedy|mip> [--time-limit <secs>] [--output <file.json>]
omegaps bench --data-dir <dir> --k <int> --solver <greedy|mip> [--time-limit <secs>]
omegaps info --data <file.dat>   # print dataset stats
```

**Problems**: `cl` (concept learning), `rl` (rule list), `pdt` (decision tree), `cc` (conceptual clustering), `bmf` (Boolean matrix factorisation).

Output JSON schema:
```json
{
  "dataset": "hepa",
  "problem": "cl",
  "k": 5,
  "solver": "mip",
  "error": 12,
  "train_accuracy": 0.91,
  "runtime_ms": 1072340,
  "mip_gap": 0.03,
  "proved_optimal": false,
  "params": [[1,3,5], [2,4], ...]
}
```

---

## Examples Folder (`examples/`)

Each example is a self-contained Rust program compilable with `cargo run --example <name>`.

| File | Problem | Dataset | k | Purpose |
|------|---------|---------|---|---------|
| `concept_learning.rs` | CL | `examples/data/d1.dat` (Fig. 1a, 4×5) | 3 | Minimal worked example matching paper Example 2 |
| `rule_learning.rs` | RL | `examples/data/d1.dat` | 3 | Shows layer 2 order constraints; matches Example 3 |
| `decision_tree.rs` | PDT | `examples/data/d1.dat` | 2 | Matches Fig. 1c (depth-1 tree, 2 internal nodes) |
| `conceptual_clustering.rs` | CC | `examples/data/d1.dat` | 3 | Matches Example 5 |
| `bmf.rs` | BMF | `examples/data/d2.dat` (Fig. 1b, 4×4) | 2 | Matches Example 6 (error=2) |
| `soft_rules.rs` | RL+soft | `examples/data/d1.dat` | 2 | Demonstrates soft gate (Section 7) |

### `examples/data/d1.dat` (the paper's running example D₁)
```
1 1 1 0 1 1
1 1 0 1 1 0
1 0 1 1 1 1
1 0 1 1 0 1
```
(5 items + 1 class label column; transactions 1–4; labels +,−,+,+)

### `examples/data/d2.dat` (D₂, unsupervised, 4×4)
```
0 0 0 1
1 1 1 0
1 1 1 1
0 0 1 0
```

---

## Experiments Folder (`experiments/`)

### Dataset acquisition
`download_datasets.sh` fetches the 13 CP4IM datasets from https://dtai.cs.kuleuven.be/CP4IM/datasets/:

| Dataset | |T| | |I| | Positive rate |
|---------|----|----|----|
| Audi | 216 | 148 | 0.26 |
| Aust | 653 | 125 | 0.55 |
| HeCl | 296 | 95 | 0.54 |
| Hepa | 137 | 68 | 0.81 |
| KrKp | 3196 | 74 | 0.52 |
| Lymp | 148 | 68 | 0.55 |
| Mush | 8124 | 119 | 0.52 |
| PrTu | 336 | 31 | 0.24 |
| Soyb | 630 | 50 | 0.15 |
| Spli | 3190 | 287 | 0.52 |
| TTT | 958 | 27 | 0.65 |
| Vote | 435 | 48 | 0.61 |
| Zoo | 101 | 36 | 0.41 |

### Table 1 Reproduction (`run_table1.sh`)
- For each dataset × {CL, RL, PDT, CC, BMF} × {Greedy, MIP} × {±soft gates for applicable}:
  - Run with k=5, time limit=3600s, 10-fold stratified CV.
  - Record: train accuracy, test accuracy, MIP gap, runtime.
- Output: `results/table1_<dataset>_<problem>_<solver>.json`
- `analysis/table1.py` aggregates into a LaTeX-compatible table.

Experiment identifiers (matching paper notation):
- `MIP4CL-α`: MIP solver, Concept Learning, without soft gates
- `MIP4CL+α`: MIP solver, Concept Learning, with soft gates
- `G4CL`: Greedy solver, Concept Learning
- `MIP4RL-α/+α`, `G4RL`: same for Rule List
- `MIP4PDT-α/+α`, `G4PDT`: same for PDT
- `MIP4CC-α/+α`: same for CC
- `MIP4BMF-α/+α`: same for BMF

### Figure 5 Reproduction (`run_figure5.sh`)
- Dataset: Hepa only.
- Vary k ∈ {1, 2, 3, 4, 5}.
- Problems: CL, RL, PDT with/without soft gates.
- Metrics: train accuracy, test accuracy, MIP gap, runtime.
- Output: `results/figure5_<problem>_<solver>_k<k>.json`
- `analysis/figure5.py` plots the 4-panel figure (requires matplotlib).

### Timing baseline
- Paper ran on JVM with 8GB RAM, Intel Core i5 2.7GHz, macOS 10.13.3.
- Rust implementation should be significantly faster; document the machine spec in `experiments/README.md`.
- Time limit: 3600s per solve (match paper).

---

## Gap Analysis

### Missing from paper specification
- **CP4IM dataset format**: not specified in the paper; must be inferred from the repository. Confirm whether the last column is always the class label or uses a separate label file.
- **10-fold CV split strategy**: the paper says "stratified" but the split seed is not documented. Use a fixed seed (42) for reproducibility; note in README.
- **Greedy tie-breaking**: when two parameter flips give the same error reduction, the paper does not specify tie-breaking. Implement deterministic tie-breaking (lowest `param_id` wins).
- **OR-root greedy optimisation detail**: the paper asserts it without full algorithm. Implement it as: for each transaction, find the first matching rule (sorted by rule index); if none matches, assign to default rule.
- **MIP objective for CC/BMF**: the paper uses error defined differently (not binary cross-entropy). Implement as: CC → #transactions not covered by exactly one cluster; BMF → #mismatched cells in A∘B vs D.

### Technical design gaps (Rust-specific)
- **MIP integer variable type**: the HiGHS Rust API (`highs` crate) is higher-level; verify it supports binary integer variables. If not, fall back to continuous relaxation with rounding or use `coin_cbc`.
- **Large dataset memory**: for Mush (8124 × 119 × k copies in MIP), the constraint matrix can be large. Use sparse matrix construction (CSR format) if available in the solver API.
- **Soft gate MIP encoding**: the paper gives the encoding for ⊘ in terms of `uᵢ = vᵢ ∧ wᵢ` and linear constraints; verify this is correctly linearised (Section 12 of supplementary / Section 7).
- **BMF data expansion**: "each cell (t,i) becomes an example" — this expands the database to n×m examples. For Mush this is 8124×119 ≈ 967K rows. The MIP approach will likely hit memory limits. Add an early abort with a warning.

### Not implemented (follow-up work)
- Meta-heuristic / large neighborhood search (future work in paper).
- Mixed networks combining Boolean and continuous parameters (Section 7 mentions future work).
- Circuit visualisation (export to Graphviz DOT).
- Interactive parameter inspection (which patterns were learned).

### Security / correctness
- No security concerns (offline tool, no network access after dataset download).
- Key correctness risk: the MIP linearisation. Must be validated against Greedy on small instances where both should reach the same optimum.

---

## Decisions Log

| Decision | Rationale |
|----------|-----------|
| Rust instead of Scala/JVM | Eliminates JVM overhead and 8GB memory requirement; better performance on large datasets; easier distribution |
| HiGHS as default MIP solver | Open-source, permissive license (MIT), excellent performance, good Rust bindings (`highs` crate) |
| Builder DSL (not a parsed language) | Avoids parser complexity; type-safe circuit construction; Rust macros can sugar the syntax if needed |
| `bitvec` for database rows | Cover computation (AND of transaction with itemset mask) is the inner-loop bottleneck; SIMD-friendly bit operations matter |
| k-fold CV in Rust | Avoids Python dependency for the main experiment loop; Python only for plotting |
| 3600s time limit | Matches paper; allows direct comparison |
| Fixed seed 42 for CV | Reproducibility across machines and versions |
