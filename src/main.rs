//! CLI entry point for omegaps.
//!
//! Usage:
//!   cargo run -- run cl  --data examples/data/d1.dat --k 3 --solver greedy
//!   cargo run -- run rl  --data examples/data/d1.dat --k 3 --solver mip --time-limit 60
//!   cargo run -- run bmf --data examples/data/d2.dat --k 2
//!   cargo run -- run cl  --data hepa.dat --k 5 --cv-folds 10 --output hepa_cl.json
//!   cargo run -- bench   --data-dir experiments/datasets --k 5
//!   cargo run -- info    --data examples/data/d1.dat
//!
//! See specs.md § CLI and CLAUDE.md § CLI usage.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::Serialize;

use omegaps::circuit::eval::{compute_error, num_examples};
use omegaps::data::cv::{complement, stratified_folds, subset, CV_SEED};
use omegaps::data::database::Database;
use omegaps::data::loader::load_dat;
use omegaps::problems::{describe, patterns, Problem};
use omegaps::solvers::greedy::solve_greedy;
use omegaps::solvers::mip::{solve_mip, MipConfig};
use omegaps::{Circuit, SolverResult};

#[derive(Parser)]
#[command(
    name = "omegaps",
    about = "Boolean circuit DSL for pattern-set mining (ΩPs-DSL)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
enum SolverKind {
    Greedy,
    Mip,
}

#[derive(Args, Clone)]
struct SolveArgs {
    /// Number of patterns / rules / tree tests / clusters / factors (k)
    #[arg(long)]
    k: usize,
    /// Solver
    #[arg(long, value_enum, default_value = "greedy")]
    solver: SolverKind,
    /// Time limit in seconds (both solvers; greedy returns its best-so-far)
    #[arg(long)]
    time_limit: Option<f64>,
    /// Use soft patterns (Σ selected items ≥ learned α) instead of itemsets
    #[arg(long)]
    soft: bool,
    /// MIP solver threads
    #[arg(long)]
    threads: Option<u32>,
    /// MIP warm start: a JSON file with an "on_params" list of Param NodeIds
    /// (any report written by `run --output`, or by omegaps-relax)
    #[arg(long)]
    warm_start: Option<PathBuf>,
    /// MIP local branching radius around the warm start (Hamming distance on parameters)
    #[arg(long, requires = "warm_start")]
    local_branching: Option<usize>,
    /// Write the HiGHS log (bound trajectory) to this file
    #[arg(long)]
    mip_log: Option<PathBuf>,
}

/// The "on_params" list of a JSON model file.
fn read_on_params(path: &Path) -> Result<Vec<usize>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("cannot read {}", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text)?;
    let arr = v
        .get("on_params")
        .and_then(|a| a.as_array())
        .with_context(|| format!("{}: no \"on_params\" array", path.display()))?;
    arr.iter()
        .map(|x| {
            x.as_u64()
                .map(|u| u as usize)
                .context("on_params must hold non-negative integers")
        })
        .collect()
}

#[derive(Subcommand)]
enum Commands {
    /// Run a learning problem.
    Run {
        /// Problem type: cl, rl, pdt, cc, bmf
        #[arg(value_name = "PROBLEM")]
        problem: Problem,
        /// Path to the .dat dataset file
        #[arg(long)]
        data: PathBuf,
        #[command(flatten)]
        solve: SolveArgs,
        /// The last column is a class label (default: yes for cl/rl/pdt, no for cc/bmf)
        #[arg(long, conflicts_with = "no_labels")]
        labels: bool,
        /// The file has no class-label column
        #[arg(long)]
        no_labels: bool,
        /// Stratified k-fold cross-validation (seed 42); reports test error
        #[arg(long)]
        cv_folds: Option<usize>,
        /// Write the JSON report to this file
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Run problems on every .dat file of a directory (labelled CP4IM datasets).
    Bench {
        #[arg(long)]
        data_dir: PathBuf,
        #[command(flatten)]
        solve: SolveArgs,
        /// Comma-separated problems
        #[arg(long, value_delimiter = ',', default_value = "cl,rl,pdt")]
        problems: Vec<Problem>,
        /// Write one JSON report per run into this directory
        #[arg(long)]
        output_dir: Option<PathBuf>,
    },
    /// Evaluate a given parameter assignment (JSON with "on_params") on a dataset.
    Eval {
        #[arg(value_name = "PROBLEM")]
        problem: Problem,
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        k: usize,
        #[arg(long)]
        soft: bool,
        /// The file has no class-label column
        #[arg(long)]
        no_labels: bool,
        /// The last column is a class label (for cc/bmf files that carry one)
        #[arg(long)]
        labels: bool,
        /// JSON file with an "on_params" list of Param NodeIds
        #[arg(long)]
        params: PathBuf,
    },
    /// Print dataset info.
    Info {
        #[arg(long)]
        data: PathBuf,
        /// The file has no class-label column
        #[arg(long)]
        no_labels: bool,
    },
}

#[derive(Serialize)]
struct CvReport {
    folds: usize,
    seed: u64,
    mean_error: f64,
    std_error: f64,
    mean_train_accuracy: f64,
    mean_test_accuracy: f64,
    mean_time_ms: f64,
    fold_test_errors: Vec<usize>,
}

#[derive(Serialize)]
struct RunReport {
    dataset: String,
    problem: String,
    k: usize,
    solver: SolverKind,
    soft: bool,
    n_transactions: usize,
    n_items: usize,
    /// Training error of the model learned on the full dataset.
    error: usize,
    train_accuracy: f64,
    runtime_ms: u64,
    mip_gap: Option<f64>,
    proved_optimal: bool,
    timed_out: bool,
    /// Items of every learned pattern (0-based), in circuit order.
    params: Vec<Vec<usize>>,
    /// The Param NodeIds that are on (reusable with `eval --params` and `--warm-start`).
    on_params: Vec<usize>,
    model: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cv: Option<CvReport>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Run {
            problem,
            data,
            solve: args,
            labels,
            no_labels,
            cv_folds,
            output,
        } => {
            let has_labels = if labels {
                true
            } else if no_labels {
                false
            } else {
                problem.is_supervised()
            };
            let db = load_dat(&data, has_labels)?;
            let mut report = run_once(problem, &data, &db, &args)?;
            if let Some(folds) = cv_folds {
                report.cv = Some(cross_validate(problem, &db, &args, folds)?);
            }
            print_report(&report);
            if let Some(path) = output {
                write_json(&path, &report)?;
            }
            Ok(())
        }
        Commands::Bench {
            data_dir,
            solve: args,
            problems,
            output_dir,
        } => bench(&data_dir, &args, &problems, output_dir.as_deref()),
        Commands::Info { data, no_labels } => info(&data, !no_labels),
        Commands::Eval {
            problem,
            data,
            k,
            soft,
            no_labels,
            labels,
            params,
        } => {
            let has_labels = if labels {
                true
            } else if no_labels {
                false
            } else {
                problem.is_supervised()
            };
            let db = load_dat(&data, has_labels)?;
            let circuit = problem.build_circuit(&db, k, soft)?;
            let on = read_on_params(&params)?;
            let n_params = circuit.param_node_ids().len();
            let valid: std::collections::HashSet<usize> =
                circuit.param_node_ids().into_iter().collect();
            if let Some(bad) = on.iter().find(|p| !valid.contains(p)) {
                bail!("NodeId {} is not a parameter of this circuit", bad);
            }
            let ps = omegaps::ParameterSet::from_ids(on.iter().copied());
            let error = compute_error(&circuit, &ps, &db);
            let examples = num_examples(circuit.kind, &db);
            println!(
                "{{\"error\": {}, \"examples\": {}, \"n_params\": {}, \"n_on\": {}}}",
                error,
                examples,
                n_params,
                on.len()
            );
            Ok(())
        }
    }
}

fn dataset_name(path: &Path) -> String {
    path.file_stem().map_or_else(
        || path.display().to_string(),
        |s| s.to_string_lossy().into_owned(),
    )
}

fn validate(problem: Problem, db: &Database, solve: &SolveArgs) -> Result<()> {
    if db.is_empty() {
        bail!("the dataset has no transactions");
    }
    if solve.k == 0 {
        bail!("--k must be at least 1");
    }
    if solve.k > db.num_items() {
        bail!(
            "--k {} exceeds the number of items ({})",
            solve.k,
            db.num_items()
        );
    }
    if problem.is_supervised() && db.transactions.iter().any(|t| t.label.is_none()) {
        bail!(
            "{} needs class labels; the last column of the file is used as the label",
            problem
        );
    }
    Ok(())
}

fn solve(
    problem: Problem,
    circuit: &Circuit,
    db: &Database,
    args: &SolveArgs,
) -> Result<SolverResult> {
    match args.solver {
        SolverKind::Greedy => {
            let mut config = problem.greedy_config();
            config.time_limit = args.time_limit.map(Duration::from_secs_f64);
            Ok(solve_greedy(circuit, db, &config))
        }
        SolverKind::Mip => {
            let warm_start = match &args.warm_start {
                Some(p) => Some(read_on_params(p)?),
                None => None,
            };
            let config = MipConfig {
                time_limit_secs: args.time_limit,
                threads: args.threads,
                warm_start,
                local_branching: args.local_branching,
                log_file: args.mip_log.as_ref().map(|p| p.display().to_string()),
                ..Default::default()
            };
            solve_mip(circuit, db, &config)
        }
    }
}

fn accuracy(error: usize, examples: usize) -> f64 {
    if examples == 0 {
        1.0
    } else {
        1.0 - error as f64 / examples as f64
    }
}

fn run_once(problem: Problem, path: &Path, db: &Database, args: &SolveArgs) -> Result<RunReport> {
    validate(problem, db, args)?;
    let circuit = problem.build_circuit(db, args.k, args.soft)?;
    let result = solve(problem, &circuit, db, args)?;
    let examples = num_examples(circuit.kind, db);
    let params = match problem {
        Problem::BooleanMatrixFactorization => {
            omegaps::problems::boolean_matrix_factorization::factors(&circuit, &result.params)
                .into_iter()
                .flat_map(|f| [f.rows, f.cols])
                .collect()
        }
        _ => patterns(&circuit, &result.params)
            .into_iter()
            .map(|p| p.items)
            .collect(),
    };
    Ok(RunReport {
        dataset: dataset_name(path),
        problem: problem.to_string(),
        k: args.k,
        solver: args.solver,
        soft: args.soft,
        n_transactions: db.len(),
        n_items: db.num_items(),
        error: result.error,
        train_accuracy: accuracy(result.error, examples),
        runtime_ms: result.runtime_ms(),
        mip_gap: result.mip_gap,
        proved_optimal: result.mip_gap.is_some() && result.proved_optimal,
        timed_out: result.timed_out,
        params,
        on_params: result.params.sorted(),
        model: describe(problem, &circuit, &result.params),
        cv: None,
    })
}

fn cross_validate(
    problem: Problem,
    db: &Database,
    args: &SolveArgs,
    folds: usize,
) -> Result<CvReport> {
    if problem == Problem::BooleanMatrixFactorization {
        bail!("cross-validation is not defined for BMF (the model is tied to the matrix rows)");
    }
    if folds < 2 || folds > db.len() {
        bail!(
            "--cv-folds must be between 2 and the number of transactions ({})",
            db.len()
        );
    }
    let mut test_errors = Vec::with_capacity(folds);
    let (mut train_acc, mut test_acc, mut time_ms) = (0.0, 0.0, 0.0);
    for (i, test_idx) in stratified_folds(db, folds, CV_SEED).iter().enumerate() {
        let train = subset(db, &complement(db.len(), test_idx));
        let test = subset(db, test_idx);
        let circuit = problem.build_circuit(&train, args.k, args.soft)?;
        let result =
            solve(problem, &circuit, &train, args).with_context(|| format!("fold {}", i + 1))?;
        let test_err = compute_error(&circuit, &result.params, &test);
        train_acc += accuracy(result.error, train.len());
        test_acc += accuracy(test_err, test.len());
        time_ms += result.runtime_ms() as f64;
        test_errors.push(test_err);
    }
    let f = folds as f64;
    let mean = test_errors.iter().sum::<usize>() as f64 / f;
    let var = test_errors
        .iter()
        .map(|&e| (e as f64 - mean).powi(2))
        .sum::<f64>()
        / f;
    Ok(CvReport {
        folds,
        seed: CV_SEED,
        mean_error: mean,
        std_error: var.sqrt(),
        mean_train_accuracy: train_acc / f,
        mean_test_accuracy: test_acc / f,
        mean_time_ms: time_ms / f,
        fold_test_errors: test_errors,
    })
}

fn print_report(r: &RunReport) {
    println!(
        "dataset: {} ({} transactions, {} items)",
        r.dataset, r.n_transactions, r.n_items
    );
    println!(
        "problem: {}{}",
        r.problem,
        if r.soft { " (soft)" } else { "" }
    );
    println!("solver: {:?}", r.solver);
    println!("k: {}", r.k);
    println!("error: {}", r.error);
    println!("train_accuracy: {:.4}", r.train_accuracy);
    println!("runtime_ms: {}", r.runtime_ms);
    if let Some(gap) = r.mip_gap {
        println!("mip_gap: {:.4}", gap);
        println!("proved_optimal: {}", r.proved_optimal);
    }
    if r.timed_out {
        println!("time limit reached: best solution so far");
    }
    println!("model:");
    for line in &r.model {
        println!("  {}", line);
    }
    if let Some(cv) = &r.cv {
        println!("cv_folds: {} (seed {})", cv.folds, cv.seed);
        println!("mean_error: {:.4}", cv.mean_error);
        println!("std_error: {:.4}", cv.std_error);
        println!("mean_train_accuracy: {:.4}", cv.mean_train_accuracy);
        println!("mean_test_accuracy: {:.4}", cv.mean_test_accuracy);
        println!("mean_time: {:.1}", cv.mean_time_ms);
    }
}

fn write_json(path: &Path, report: &RunReport) -> Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    }
    let json = serde_json::to_string_pretty(report)?;
    std::fs::write(path, json + "\n").with_context(|| format!("cannot write {}", path.display()))
}

fn bench(
    dir: &Path,
    args: &SolveArgs,
    problems: &[Problem],
    output_dir: Option<&Path>,
) -> Result<()> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("cannot read directory {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "dat"))
        .collect();
    files.sort();
    if files.is_empty() {
        bail!("no .dat files in {}", dir.display());
    }
    println!("dataset,problem,k,solver,soft,error,train_accuracy,runtime_ms,mip_gap");
    for path in &files {
        let db = load_dat(path, true)?;
        for &problem in problems {
            match run_once(problem, path, &db, args) {
                Ok(r) => {
                    let gap = r.mip_gap.map_or_else(String::new, |g| format!("{:.4}", g));
                    println!(
                        "{},{},{},{:?},{},{},{:.4},{},{}",
                        r.dataset,
                        r.problem,
                        r.k,
                        r.solver,
                        r.soft,
                        r.error,
                        r.train_accuracy,
                        r.runtime_ms,
                        gap
                    );
                    if let Some(out) = output_dir {
                        let solver = format!("{:?}", r.solver).to_lowercase();
                        let name = format!(
                            "{}_{}_{}{}.json",
                            r.dataset,
                            r.problem,
                            solver,
                            if r.soft { "_soft" } else { "" }
                        );
                        write_json(&out.join(name), &r)?;
                    }
                }
                Err(e) => eprintln!("{} {}: {:#}", dataset_name(path), problem, e),
            }
        }
    }
    Ok(())
}

fn info(path: &Path, has_labels: bool) -> Result<()> {
    let db = load_dat(path, has_labels)?;
    let n = db.len();
    let m = db.num_items();
    let ones: usize = db
        .transactions
        .iter()
        .map(|t| t.items.iter().filter(|&&b| b).count())
        .sum();
    println!("dataset: {}", dataset_name(path));
    println!("num_transactions: {}", n);
    println!("num_items: {}", m);
    if has_labels {
        println!("num_positive: {}", db.num_positive());
        println!("num_negative: {}", db.num_negative());
        if n > 0 {
            println!("positive_rate: {:.2}", db.num_positive() as f64 / n as f64);
        }
    }
    if n * m > 0 {
        println!("density: {:.3}", ones as f64 / (n * m) as f64);
    }
    Ok(())
}
