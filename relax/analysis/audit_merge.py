#!/usr/bin/env python3
"""Merge the audit-A3 reruns (fold-wise binarisation) with the untouched results, for the summaries.

The reruns cover the 18 X6 datasets whose items change when the encoder is fit on training rows
only; the 6 purely nominal X6 datasets (same items on every fold) and the 13 CP4IM datasets keep
their original results. Writes symlinks / filtered copies under --out:
  <out>/e14, e6c, e6d          -> <results>/... (CP4IM, unchanged)
  <out>/x6/{e6c,e6d}            rerun files for the 18, original files for the 6
  <out>/x6/e14/*.jsonl          rerun rows for the 18 + original rows for the 6
  <out>/f7/{circ,trees}/*.json  rerun jobs for the 18, original jobs otherwise
  <out>/f4/jobs/*.json          rerun thresholds jobs (all on X6 numeric data), original CNF / scoring jobs

  python relax/analysis/audit_merge.py --results <runs>/results --out <dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

RERUN = "credit-g pima heart-statlog ionosphere sonar breast-w wdbc spambase banknote blood ilpd phoneme kc1 pc1 qsar haberman churn climate".split()


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R, O = a.results, a.out
    if os.path.exists(O):
        shutil.rmtree(O)
    os.makedirs(O)
    for d in ("e14", "e6c", "e6d"):
        link(os.path.join(R, d), os.path.join(O, d))
    counts = {}
    for sub in ("e6c", "e6d"):
        os.makedirs(os.path.join(O, "x6", sub))
        for f in glob.glob(os.path.join(R, "x6", sub, "*")):
            b = os.path.basename(f)
            ds = next((d for d in RERUN if b == d + ".jsonl" or b.startswith(d + "_")), None)
            src = os.path.join(R, "x6fe", sub, b) if ds else f
            if ds and not os.path.exists(src):
                raise SystemExit(f"missing rerun file {src}")
            link(src, os.path.join(O, "x6", sub, b))
            counts[f"x6/{sub} rerun" if ds else f"x6/{sub} kept"] = counts.get(f"x6/{sub} rerun" if ds else f"x6/{sub} kept", 0) + 1
    os.makedirs(os.path.join(O, "x6", "e14"))
    with open(os.path.join(O, "x6", "e14", "merged.jsonl"), "w") as out:
        n_new = n_old = 0
        for f in glob.glob(os.path.join(R, "x6fe", "e14", "*.jsonl")):
            for ln in open(f):
                out.write(ln)
                n_new += 1
        for f in glob.glob(os.path.join(R, "x6", "e14", "*.jsonl")):
            for ln in open(f):
                if json.loads(ln)["dataset"] not in RERUN:
                    out.write(ln)
                    n_old += 1
    counts["x6/e14 rows rerun"], counts["x6/e14 rows kept"] = n_new, n_old
    for exp, parts in (("f7", ("circ", "trees")), ("f4", ("jobs",))):
        for p in parts:
            os.makedirs(os.path.join(O, exp, p))
            for f in glob.glob(os.path.join(R, exp, p, "*.json")):
                b = os.path.basename(f)
                ds = json.load(open(f)).get("dataset")
                new = os.path.join(R, exp + "fe", p, b)
                use = ds in RERUN
                if use and not os.path.exists(new):
                    raise SystemExit(f"missing rerun job {new}")
                link(new if use else f, os.path.join(O, exp, p, b))
                k = f"{exp}/{p} {'rerun' if use else 'kept'}"
                counts[k] = counts.get(k, 0) + 1
    for k, v in sorted(counts.items()):
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
