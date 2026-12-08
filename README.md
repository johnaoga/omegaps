<h1>
<img src="omegaps.png" alt="omegaps" width="20%" align="center"/>
Boolean Circuit DSL for Pattern-Set Mining
</h1>

> Rust reimplementation of the **ΩPs-DSL** from  
> *"Modeling Pattern Set Mining using Boolean Circuits"*  
> (Aoga, Nijssen, Schaus — UCLouvain /CP 2019)

---

## What it does

`omegaps` frames five classical pattern-set mining problems as **parameter learning on Boolean circuits**:

| Problem | Abbreviation | Supervisory signal |
|---------|-------------|-------------------|
| Concept Learning | CL | class labels |
| Rule List Learning | RL | class labels |
| Pattern Decision Trees | PDT | class labels |
| Conceptual Clustering | CC | none (unsupervised) |
| Boolean Matrix Factorization | BMF | none (unsupervised) |

A unified `Solver` interface (Greedy and optional MIP via HiGHS) finds the best parameter assignment.

<img src="omegaps_representation.png" alt="omegaps representation" width="100%"/>

---

## Quickstart

```bash
# Build
cargo build --release

# Run CL Example 2 from the paper (k=3, D1 dataset)
cargo run --example concept_learning

# CLI
cargo run -- run cl --data examples/data/d1.dat --k 3 --solver greedy
cargo run -- info  --data examples/data/d1.dat
```

---

## Project layout

```
omegaps/
├── src/
│   ├── circuit/      node.rs · circuit.rs · eval.rs
│   ├── dsl/          layer.rs · builder.rs
│   ├── data/         database.rs · loader.rs
│   ├── solvers/      result.rs · greedy.rs · mip.rs
│   ├── problems/     concept_learning · rule_learning · pdt · cc · bmf
│   ├── lib.rs
│   └── main.rs       (CLI)
├── tests/            integration tests (all failing until implemented)
├── examples/         runnable examples + data/d1.dat, data/d2.dat
├── experiments/      scripts to reproduce Table 1 and Figure 5
├── AGENT.md         dense AI context for Claude Code
└── specs.md          full formal specification
```

---

## Running tests

```bash
cargo test                                    # all
cargo test --test test_circuit_eval           # Phase 1: start here
cargo test --test test_data_loader            # Phase 2
cargo test --test test_problems               # Phase 4
cargo test --test test_greedy_solver          # Phase 5
cargo test --test test_mip_solver --features mip  # Phase 6 (needs HiGHS)
```

---

## MIP solver (optional)

The MIP solver requires [HiGHS](https://highs.dev) and is feature-gated:

```bash
# Install HiGHS (Ubuntu/Debian)
sudo apt-get install libhighs-dev

# Build with MIP support
cargo build --features mip
cargo test  --features mip
```

---

## Reproducing paper experiments

```bash
# Download CP4IM datasets from http://dtai.cs.kuleuven.be/CP4IM/
# Place them in experiments/datasets/

cargo build --release

# Table 1: 10-fold CV on 13 datasets (WITH_MIP=1 for MIP rows)
./experiments/run_table1.sh

# Figure 5: Hepa sensitivity (k=1..5)
./experiments/run_figure5.sh
```

---

## Implementation status

All five problems, the greedy solver, the MIP solver (`--features mip`), the CLI and the
experiment scripts are implemented. See `AGENT.md` § *Things to be careful about* for the
design decisions that go beyond the paper (unary soft-gate thresholds, OR-root greedy
optimisation on by default, BMF column-param negation).

---

## Citation

If you use this code in your research, please cite:

```bibtex
@InProceedings{aoga2019modeling,
author="Aoga, John O. R.
and Nijssen, Siegfried
and Schaus, Pierre",
editor="Schiex, Thomas
and de Givry, Simon",
title="Modeling Pattern Set Mining Using Boolean Circuits",
booktitle="Principles and Practice of Constraint Programming",
year="2019",
publisher="Springer International Publishing",
address="Cham",
pages="621--638",
abstract="Researchers in machine learning and data mining are increasingly getting used to modeling machine learning and data mining problems as parameter learning problems over network structures. However, this is not yet the case for several pattern set mining problems, such as concept learning, rule list learning, conceptual clustering, and Boolean matrix factorization. In this paper, we propose a new modeling language that allows modeling these problems. The key idea in this modeling language is that pattern set mining problems are modeled as discrete parameter learning problems over Boolean circuits. To solve the resulting optimisation problems, we show that standard optimization techniques from the constraint programming literature can be used, including mixed integer programming solvers and a local search algorithm. Our experiments on various standard machine learning datasets demonstrate that this approach, despite its genericity, permits learning high quality models.",
isbn="978-3-030-30048-7"
}

```

## License

MIT © John O.R. Aoga, UCLouvain
