"""Sanity check of the published RuleNaps code (github s8lu/rulenaps, tag KDD = main e8f1d49) on the
authors' own synthetic data, with the authors' own training configuration.

Why: as a classifier baseline (e5_baselines.py, rulenaps-car / rulenaps-car-sparse) RuleNaps never put
the label item in a rule on the CP4IM data, dense or with the sparse binarization (items of support
<= 1/2 only, lossless here). Before reporting that, this script checks whether the code recovers the
planted rules of the paper's experiment 1 at all.

Setup (in a scratch copy of rulenaps/src, cwd = that src folder):
  1. data/generation.py draws rule lengths with poisson(size=1) and uses them as scalars, which
     NumPy >= 2 rejects: replace `poisson(lam=..., size=1)` by `int(poisson(lam=..., size=1)[0])`.
  2. python -m data.experiments -n 1          # 10 configs x 5 draws, 1000 x 1000, 200 rules
  3. python <this file> ../data/synthetic/1/data_1000-1000-200-1.5-1.5-0.05-1.0-1.0-0.0-0.0001-0.001_1.dat 9
     (index 9 = the authors' tuned parameters for confidence 1.0 in run_experiments_for_setting1)

Result here (torch 2.16 CPU, numpy 2.5, Python 3.12; the repository's requirements.txt is missing,
so the authors' versions are unknown): 0 of 200 planted rules recovered, no rule extracted at all;
the largest encoder weight after 133 epochs is 0.036, below the 0.2 extraction threshold.
"""
import sys, os, time, torch
sys.path.insert(0, os.getcwd())
from utils.experiments.experiments import BASE_PARAMETERS
from model.parameters import get_new_updated_instance_given_parameter_dict
from model.network import learn_destructive_net
from utils.result_generation import binarize_tensor_with_dynamic_thresholds
import utils.seed
f = sys.argv[1]; idx = int(sys.argv[2])
tuned = {"horizontal_weight_decay_head": [1.43, 0.71, 1.57, 0.92, 4.3, 0.51, 2.26, 1.51, 2.88, 1.84],
         "vertical_weight_decay_head": [6.51, 3.72, 1.47, 2.17, 3.05, 7.18, 5.15, 10.37, 6.73, 3.65],
         "learning_rate": [0.00157, 0.00077, 0.00136, 0.00085, 0.00179, 0.00115, 0.00088, 0.00044, 0.00151, 0.00046],
         "train_batch_size": [16, 16, 16, 16, 16, 64, 16, 16, 64, 16],
         "epochs": [72, 150, 93, 80, 96, 142, 147, 138, 86, 133]}
utils.seed.fix_random_seed(1)
P = get_new_updated_instance_given_parameter_dict(BASE_PARAMETERS, {k: v[idx] for k, v in tuned.items()})
P.update_filenames(f, f[:-4] + "_chk", None)
P.save_weights = False
t = time.time()
_, W, _, _, _ = learn_destructive_net(P)
hb, tb = binarize_tensor_with_dynamic_thresholds(W.detach(), 0.2, 0.01)
found = set()
for h, tt in zip(hb, tb):
    a = tuple(torch.nonzero(h).view(-1).tolist()); b = tuple(torch.nonzero(tt).view(-1).tolist())
    if a or b: found.add((a, b))
gt = set()
for line in open(f[:-4] + "_rules.txt"):
    if "->" in line:
        l, r = line.split("->"); r = r.split("(")[0]
        gt.add((tuple(sorted(int(x) for x in l.replace("[", " ").replace("]", " ").replace(",", " ").split())),
                tuple(sorted(int(x) for x in r.replace("[", " ").replace("]", " ").replace(",", " ").split()))))
exact = len(found & gt)
print(f"W max {float(W.max()):.3f}; found {len(found)} rules, ground truth {len(gt)}, exact matches {exact}; {time.time()-t:.0f}s")
print("examples found:", list(found)[:5]); print("examples gt:", list(gt)[:3])
