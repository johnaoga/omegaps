//! omegaps-ls: bit-parallel local search for CL / RL / PDT circuits (itemsets or alpha-gates).
//!
//!   omegaps-ls --data hepa.dat --task rl --k 5 --moves full --start random --budget 60 --seed 3
//!   omegaps-ls --data big.ombp --task cl --k 5 --start model.json --budget 600 --out r.json
//!
//! Data: a CP4IM `.dat` file (last column = label) or a packed `.ombp` file
//! (b"OMBP", u64 n, u64 m little-endian, then n rows of m+1 bytes, the label last).
//! Start: `random`, `prototype`, or a JSON model in the Python layout
//! {"A": k x m 0/1, "S": k (cl) | "L": k+1 (rl) or 2^depth (pdt), "alpha": k (soft)}.
//! Output: JSON with the start, first-descent and best objective, the trace of improvements
//! and the best model in the same layout (plus `test_errors` with --test-data).

use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Parser;
use serde_json::{json, Value};

use omegaps::data::loader::load_dat;
use omegaps::solvers::local_search::{
    errors_on, prototype_model, random_model, run, run_gate_space, BitData, LsConfig, Model, Moves,
    Rng, Spec, State, Task,
};

#[derive(Parser)]
#[command(
    name = "omegaps-ls",
    about = "Bit-parallel local search for pattern-set circuits"
)]
struct Args {
    #[arg(long)]
    data: PathBuf,
    /// cl, rl or pdt
    #[arg(long)]
    task: String,
    /// patterns (cl, rl); for pdt use --depth
    #[arg(long, default_value_t = 5)]
    k: usize,
    #[arg(long, default_value_t = 2)]
    depth: usize,
    #[arg(long)]
    soft: bool,
    /// flips, swaps, full or rk
    #[arg(long, default_value = "full")]
    moves: String,
    /// random, prototype or a JSON model file
    #[arg(long, default_value = "random")]
    start: String,
    #[arg(long, default_value_t = 60.0)]
    budget: f64,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// stop once the best objective is at most this
    #[arg(long)]
    target: Option<f64>,
    /// one descent, no iterated local search
    #[arg(long)]
    descent_only: bool,
    /// cost per selected item
    #[arg(long, default_value_t = 0.0)]
    lam: f64,
    /// at most this many items per pattern
    #[arg(long)]
    max_items: Option<usize>,
    /// at most this many items in all patterns together (F10)
    #[arg(long)]
    max_total: Option<usize>,
    /// Rückert-Kramer noise (pg1 = pg2 = ps)
    #[arg(long, default_value_t = 0.25)]
    noise: f64,
    /// Rückert-Kramer noise settings one by one (override --noise)
    #[arg(long)]
    pg1: Option<f64>,
    #[arg(long)]
    pg2: Option<f64>,
    #[arg(long)]
    ps: Option<f64>,
    /// alpha-gate circuits: half of the ILS restarts keep the gate and toggle a few items
    #[arg(long)]
    gate_kick: bool,
    /// patterns perturbed per ILS kick
    #[arg(long, default_value_t = 1)]
    kick_size: usize,
    /// restart from a fresh random model after this many seconds without a new best
    #[arg(long)]
    restart_after: Option<f64>,
    /// hybrid: ILS kicks are bursts of this many Rückert-Kramer steps (itemset circuits; 0 = off)
    #[arg(long, default_value_t = 0)]
    rk_kick: usize,
    /// hybrid: probability that a kick is an RK burst (negative: adaptive, by each kick type's success rate)
    #[arg(long, default_value_t = 1.0)]
    rk_mix: f64,
    /// hybrid: accept the descended model after a kick even if worse
    #[arg(long)]
    rk_accept_any: bool,
    /// hybrid with --moves rk: exact descent every this many RK steps (0 = off)
    #[arg(long, default_value_t = 0)]
    rk_polish_every: u64,
    /// portfolio hybrid (itemset circuits): time slices of an RK walk and the ILS
    #[arg(long)]
    hybrid: bool,
    /// portfolio noise: "rotate" (4 fixed settings, no tuning) or "fixed" (pg1, pg2, ps)
    #[arg(long, default_value = "rotate")]
    hybrid_noise: String,
    /// F8: example-driven walk for alpha-gates (with --soft and --hybrid or --moves rk)
    #[arg(long)]
    gate_walk: bool,
    /// F8: search an itemset circuit over m-of-n gates, then tighten to ANDs (without --soft)
    #[arg(long, conflicts_with = "soft")]
    gate_space: bool,
    /// also report the errors of the best model on this data (same format)
    #[arg(long)]
    test_data: Vec<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// omit the model from the output
    #[arg(long)]
    no_model: bool,
}

fn load(path: &Path) -> Result<BitData> {
    if path.extension().and_then(|e| e.to_str()) == Some("ombp") {
        let mut f =
            std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut head = [0u8; 20];
        f.read_exact(&mut head)?;
        if &head[..4] != b"OMBP" {
            bail!("{}: not an OMBP file", path.display());
        }
        let n = u64::from_le_bytes(head[4..12].try_into()?) as usize;
        let m = u64::from_le_bytes(head[12..20].try_into()?) as usize;
        let mut buf = vec![0u8; n * (m + 1)];
        f.read_exact(&mut buf)?;
        let mut x = vec![0u8; n * m];
        let mut y = vec![0u8; n];
        for i in 0..n {
            x[i * m..(i + 1) * m].copy_from_slice(&buf[i * (m + 1)..i * (m + 1) + m]);
            y[i] = buf[i * (m + 1) + m];
        }
        return Ok(BitData::from_dense(n, m, &x, &y));
    }
    let db = load_dat(path, true)?;
    let n = db.len();
    let m = db.num_items();
    let mut x = vec![0u8; n * m];
    let mut y = vec![0u8; n];
    for (i, t) in db.transactions.iter().enumerate() {
        for (j, &b) in t.items.iter().enumerate() {
            x[i * m + j] = b as u8;
        }
        y[i] = t.label.context("unlabelled row")? as u8;
    }
    Ok(BitData::from_dense(n, m, &x, &y))
}

fn model_from_json(v: &Value, sp: &Spec, m: usize) -> Result<Model> {
    let a = v
        .get("A")
        .and_then(|a| a.as_array())
        .context("model: no A")?;
    if a.len() != sp.k {
        bail!("model has {} patterns, expected {}", a.len(), sp.k);
    }
    let mut items = Vec::new();
    for row in a {
        let row = row.as_array().context("A row")?;
        if row.len() != m {
            bail!("model rows have {} items, data has {}", row.len(), m);
        }
        items.push(
            row.iter()
                .enumerate()
                .filter(|(_, x)| x.as_f64().unwrap_or(0.0) > 0.5)
                .map(|(j, _)| j)
                .collect(),
        );
    }
    let key = if sp.task == Task::Cl { "S" } else { "L" };
    let top: Vec<bool> = v
        .get(key)
        .and_then(|a| a.as_array())
        .with_context(|| format!("model: no {key}"))?
        .iter()
        .map(|x| x.as_f64().unwrap_or(0.0) > 0.5)
        .collect();
    if top.len() != sp.n_top() {
        bail!(
            "model: {} has {} entries, expected {}",
            key,
            top.len(),
            sp.n_top()
        );
    }
    let alpha = match v.get("alpha").and_then(|a| a.as_array()) {
        Some(a) => a.iter().map(|x| x.as_u64().unwrap_or(1) as usize).collect(),
        None => vec![1; sp.k],
    };
    Ok(Model { items, alpha, top })
}

fn model_to_json(mo: &Model, sp: &Spec, m: usize) -> Value {
    let a: Vec<Vec<u8>> = mo
        .items
        .iter()
        .map(|it| {
            let mut r = vec![0u8; m];
            for &j in it {
                r[j] = 1;
            }
            r
        })
        .collect();
    let top: Vec<u8> = mo.top.iter().map(|&b| b as u8).collect();
    let key = if sp.task == Task::Cl { "S" } else { "L" };
    let mut v = json!({ "A": a, key: top, "items": mo.items });
    if sp.soft {
        v["alpha"] = json!(mo.alpha);
    }
    v
}

fn main() -> Result<()> {
    let a = Args::parse();
    let task = match a.task.as_str() {
        "cl" => Task::Cl,
        "rl" => Task::Rl,
        "pdt" => Task::Pdt,
        t => bail!("unknown task {t}"),
    };
    let moves = match a.moves.as_str() {
        "flips" => Moves::Flips,
        "swaps" => Moves::Swaps,
        "full" => Moves::Full,
        "rk" => Moves::Rk,
        mv => bail!("unknown move set {mv}"),
    };
    let t_load = std::time::Instant::now();
    let d = load(&a.data)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let k = if task == Task::Pdt {
        (1 << a.depth) - 1
    } else {
        a.k
    };
    let sp = Spec {
        task,
        k,
        depth: a.depth,
        soft: a.soft,
        lam: a.lam,
        max_items: a.max_items.unwrap_or(usize::MAX),
        max_total: a.max_total.unwrap_or(usize::MAX),
    };
    let t0 = std::time::Instant::now();
    let mut rng = Rng::new(a.seed.wrapping_mul(7919).wrapping_add(13));
    let start = match a.start.as_str() {
        "random" => random_model(&sp, d.m, &mut rng),
        "prototype" => prototype_model(&sp, &d, &mut rng),
        p => {
            let v: Value = serde_json::from_str(
                &std::fs::read_to_string(p).with_context(|| format!("read {p}"))?,
            )?;
            let mo = model_from_json(&v, &sp, d.m)?;
            if let Some(t) = mo.items.iter().position(|v| v.len() > sp.max_items) {
                anyhow::bail!(
                    "start model pattern {t} has {} items, above --max-items {}",
                    mo.items[t].len(),
                    sp.max_items
                );
            }
            let tot: usize = mo.items.iter().map(|v| v.len()).sum();
            if tot > sp.max_total {
                anyhow::bail!(
                    "start model has {tot} items, above --max-total {}",
                    sp.max_total
                );
            }
            mo
        }
    };
    let mut st = State::new(&d, sp.clone(), start);
    let start_s = t0.elapsed().as_secs_f64();
    let cfg = LsConfig {
        moves,
        budget_s: a.budget - start_s,
        seed: a.seed,
        target: a.target,
        descent_only: a.descent_only,
        pg1: a.pg1.unwrap_or(a.noise),
        pg2: a.pg2.unwrap_or(a.noise),
        ps: a.ps.unwrap_or(a.noise),
        gate_kick: a.gate_kick,
        kick_size: a.kick_size,
        restart_after: a.restart_after,
        rk_kick: a.rk_kick,
        rk_mix: a.rk_mix,
        rk_accept_any: a.rk_accept_any,
        rk_polish_every: a.rk_polish_every,
        hybrid: a.hybrid,
        hybrid_rotate: a.hybrid_noise != "fixed",
        gate_walk: a.gate_walk,
        gate_space: a.gate_space,
    };
    let r = if a.gate_space {
        run_gate_space(&d, &sp, st.mo.clone(), &cfg)
    } else {
        run(&mut st, &cfg)
    };
    if let Some(t) = r.best.items.iter().position(|v| v.len() > sp.max_items) {
        anyhow::bail!(
            "internal error: pattern {t} of the best model exceeds --max-items {}",
            sp.max_items
        );
    }
    let lits: usize = r.best.items.iter().map(|v| v.len()).sum();
    if lits > sp.max_total {
        anyhow::bail!(
            "internal error: the best model has {lits} items, above --max-total {}",
            sp.max_total
        );
    }
    let mut out = json!({
        "task": a.task, "k": k, "depth": a.depth, "soft": a.soft, "moves": a.moves, "start": a.start,
        "seed": a.seed, "budget": a.budget, "gate_kick": a.gate_kick, "kick_size": a.kick_size, "restart_after": a.restart_after, "rk_kick": a.rk_kick, "rk_mix": a.rk_mix, "rk_accept_any": a.rk_accept_any, "rk_polish_every": a.rk_polish_every, "hybrid": a.hybrid, "hybrid_noise": a.hybrid_noise, "pg1": cfg.pg1, "pg2": cfg.pg2, "ps": cfg.ps, "lam": a.lam, "max_items": a.max_items, "max_total": a.max_total,
        "n": d.n, "m": d.m, "load_s": load_s, "start_s": start_s,
        "start_obj": r.start_obj, "start_err": r.start_err,
        "first_obj": r.first_obj, "first_s": r.first_s + start_s,
        "best_obj": r.best_obj, "best_err": r.best_err, "best_s": r.best_s + start_s,
        "iters": r.iters, "evals": r.evals, "total_s": r.total_s + start_s, "literals": lits,
        "trace": r.trace.iter().map(|&(s, o, e)| json!([s + start_s, o, e])).collect::<Vec<_>>(),
    });
    if !a.no_model {
        out["model"] = model_to_json(&r.best, &sp, d.m);
    }
    if !a.test_data.is_empty() {
        let mut te = Vec::new();
        for p in &a.test_data {
            let dt = load(p)?;
            if dt.m != d.m {
                bail!("{}: {} items, training data has {}", p.display(), dt.m, d.m);
            }
            te.push(json!({"path": p.display().to_string(), "n": dt.n, "errors": errors_on(&dt, &sp, &r.best)}));
        }
        out["test"] = json!(te);
    }
    let s = serde_json::to_string(&out)?;
    match &a.out {
        Some(p) => std::fs::write(p, s + "\n")?,
        None => println!("{s}"),
    }
    Ok(())
}
