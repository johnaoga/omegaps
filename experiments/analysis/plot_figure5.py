#!/usr/bin/env python3
"""Plot Figure 5 (Hepa sensitivity: accuracy and runtime vs k) from results CSV."""
import csv
import sys
from collections import defaultdict


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "experiments/results/figure5.csv"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "experiments/results/figure5.png"

    series = defaultdict(lambda: {"k": [], "train": [], "test": [], "time": []})
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            name = f"{row['solver'].upper()}4{row['problem'].upper()}"
            if row["solver"] == "mip":
                name += "+α" if row["soft"] else "-α"
            s = series[name]
            s["k"].append(int(row["k"]))
            s["train"].append(float(row["train_accuracy"] or "nan"))
            s["test"].append(float(row["test_accuracy"] or "nan"))
            s["time"].append(float(row["mean_time_ms"] or "nan") / 1000.0)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"matplotlib not found — printing {csv_path} as text")
        for name, s in sorted(series.items()):
            for k, tr, te in zip(s["k"], s["train"], s["test"]):
                print(f"{name:12s} k={k}  train={tr:.3f}  test={te:.3f}")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, s in sorted(series.items()):
        axes[0].plot(s["k"], s["train"], marker="o", label=name)
        axes[1].plot(s["k"], s["test"], marker="o", label=name)
        axes[2].plot(s["k"], s["time"], marker="o", label=name)
    for ax, title in zip(axes, ["Train accuracy", "Test accuracy", "Runtime (s)"]):
        ax.set_xlabel("k")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[2].set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.suptitle("Figure 5 — Hepa")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
