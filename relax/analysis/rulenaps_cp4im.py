"""RuleNaps on the 13 CP4IM datasets, as an input to the E5c decision (rulenaps-car in e5_baselines.py).

For every dataset, dense (all items) and with the sparse binarization (items of support <= 1/2, lossless
here), RuleNaps is trained on the whole data with the label as two extra items, under three settings:
  exp      the authors' experiments.py BASE_PARAMETERS (loss v2, psi 1/2, decay 0.3/0.5, lr 1e-3, 50 epochs)
  tuned    the authors' tuned parameters for their synthetic setting 1 (decay 1.43/6.51, lr 1.57e-3, 72 ep, batch 16)
  noreg    no horizontal/vertical decay, lr 1e-2, 50 epochs (the most permissive setting we tried)
and the extracted rules are counted: all, with a label item anywhere, with a label item in the tail and a
non-empty body (the only ones usable as class-association rules).

Usage: BASELINES_DIR=build_deps python relax/analysis/rulenaps_cp4im.py data/cp4im out.jsonl
"""
import glob, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import e5_baselines as B  # noqa: E402
from omegaps_relax import data as D  # noqa: E402

CFG = {"exp": dict(hor=0.3, ver=0.5, lr=1e-3, epochs=50),
       "tuned": dict(hor=1.43, ver=6.51, lr=0.00157, epochs=72, batch=16),
       "noreg": dict(hor=0.0, ver=0.0, lr=1e-2, epochs=50)}
src, out = sys.argv[1], sys.argv[2]
done = set()
if os.path.exists(out):
    done = {(r["dataset"], r["sparse"], r["cfg"]) for r in map(json.loads, open(out))}
for f in sorted(glob.glob(os.path.join(src, "*.dat"))):
    ds = os.path.splitext(os.path.basename(f))[0]
    X, y = D.load_dat(f)
    m = X.shape[1]
    for sparse in (False, True):
        for name, c in CFG.items():
            if (ds, sparse, name) in done:
                continue
            t = time.time()
            R = B.rulenaps_rules(X, y, 0, sparse=sparse, **c)
            lab_any = [r for r in R if any(i >= m for i in r[0] + r[1])]
            car = [r for r in R if r[0] and any(i >= m for i in r[1]) and not any(i >= m for i in r[0])]
            row = dict(dataset=ds, sparse=sparse, cfg=name, n_items=int(len(B.sparse_columns(X)) if sparse else m),
                       rules=len(R), with_label=len(lab_any), car_rules=len(car),
                       mean_len=float(np.mean([len(h) + len(tl) for h, tl in R])) if R else 0.0,
                       examples=[[list(h), list(tl)] for h, tl in R[:5]], secs=time.time() - t)
            with open(out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
