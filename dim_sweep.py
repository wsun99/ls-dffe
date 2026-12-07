"""
Controlled input-dimension sweep (paper Section 4.6): one fixed regression problem, embedded in D dimensions.

The problem is Friedman #1 [18]: 4,000 samples of 10 uniform variables (5 informative) and their targets,
generated once (seed 42) and identical for every D. Two embeddings vary only the input representation:

  projected    X = X_core @ P + 0.05 * noise,  P ~ N(0, 1)^(10 x D)   (the Friedman-50D construction;
               D = 50 reproduces the paper's Friedman-50D data exactly)
  distractors  X = [X_core, U(0, 1)^(D - 10)]                         (D - 10 irrelevant features)

For every (embedding, D, seed) the five Table-1 models are evaluated with their Friedman-50D settings, kept
fixed across D (no per-D tuning): regime A (80/20 split; ID RMSE, R^2 and AURC normalized by the target sd)
and regime C (cluster holdout as in main.make_splits; OOD AUROC).

Usage:
  python dim_sweep.py                                       # full grid -> results/dim_sweep_raw.csv
  python dim_sweep.py --embeddings projected --dims 50 --seeds 0
  python figures.py dims                                    # plot it
Rows already in the CSV are skipped, so an interrupted run can be resumed.
"""
import argparse
import csv
import os
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_friedman1
from sklearn.metrics import r2_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from benchmark_utils import compute_aurc
from encode import train_secant_encoder
from ls_dffe import LatentSpaceDFFE
from main import DEFAULT_SPECS, build_model, fit_model, lsdffe_configs, predict_with_reliability

EMBEDDINGS = ["projected", "distractors"]
DIMS = [10, 20, 50, 100, 200, 500]
SETTINGS = "friedman_50d"          # hyperparameters (epochs) of the Friedman-50D benchmark, for every D
OUT = "results/dim_sweep_raw.csv"
FIELDS = ["embedding", "D", "seed", "model", "ID RMSE", "ID R2", "AURC", "OOD AUROC", "seconds"]
N, DATA_SEED = 4000, 42


def make_data(embedding: str, D: int):
    """Same samples and targets for every D; only the input embedding changes."""
    rng = np.random.default_rng(DATA_SEED)
    X_core, y = make_friedman1(n_samples=N, n_features=10, noise=0.1, random_state=DATA_SEED)
    if embedding == "projected":   # identical call order to benchmark_utils (Friedman-50D at D = 50)
        proj = rng.normal(0, 1, size=(10, D))
        X = X_core @ proj + 0.05 * rng.normal(0, 1, size=(N, D))
    elif embedding == "distractors":
        if D < 10:
            raise ValueError("distractors needs D >= 10")
        X = np.hstack([X_core, rng.uniform(0, 1, size=(N, D - 10))])
    else:
        raise ValueError(embedding)
    return X.astype(np.float32), y.astype(np.float32)


def splits(X, y, seed):
    """Regime A and regime C exactly as main.make_splits does them."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    sx, sy = StandardScaler().fit(X_tr), StandardScaler().fit(y_tr.reshape(-1, 1))
    X_tr, X_te = sx.transform(X_tr), sx.transform(X_te)
    y_tr, y_te = sy.transform(y_tr.reshape(-1, 1)).ravel(), sy.transform(y_te.reshape(-1, 1)).ravel()
    with threadpool_limits(limits=1):
        km = KMeans(n_clusters=6, random_state=seed, n_init=10).fit(X_tr)
    c_tr, c_te = km.labels_, km.predict(X_te)
    return {"A": (X_tr, y_tr, X_te, y_te),
            "C": (X_tr[c_tr != 0], y_tr[c_tr != 0], X_te[c_te != 0], np.vstack([X_tr[c_tr == 0], X_te[c_te == 0]]))}


def fit(kind, X, y, seed):
    if kind == "lsdffe":
        config, inference = lsdffe_configs({}, X.shape[1], seed, SETTINGS)
        return LatentSpaceDFFE(train_secant_encoder(X, y, config), **inference).build_case_base(X, y)
    return fit_model(kind, build_model(kind, X.shape[1], seed), X, y, SETTINGS)


def evaluate(kind, sp, seed):
    X_tr, y_tr, X_te, y_te = sp["A"]
    pred, rel = predict_with_reliability(kind, fit(kind, X_tr, y_tr, seed), X_te)
    X_fit, y_fit, X_in, X_out = sp["C"]
    m = fit(kind, X_fit, y_fit, seed)
    r = np.concatenate([predict_with_reliability(kind, m, X_in)[1], predict_with_reliability(kind, m, X_out)[1]])
    labels = np.r_[np.ones(len(X_in)), np.zeros(len(X_out))]
    # targets are standardized with the training sd, so RMSE and AURC are already in units of sigma_ref
    return {"ID RMSE": root_mean_squared_error(y_te, pred), "ID R2": r2_score(y_te, pred),
            "AURC": compute_aurc(y_te, pred, rel),
            "OOD AUROC": roc_auc_score(labels, r) if len(np.unique(r)) > 1 else 0.5}


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--embeddings", nargs="+", default=EMBEDDINGS, choices=EMBEDDINGS)
    ap.add_argument("--dims", nargs="+", type=int, default=DIMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {(r["embedding"], int(r["D"]), int(r["seed"]), r["model"]) for r in csv.DictReader(f)}
    new_file = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for emb in args.embeddings:
            for D in args.dims:
                X, y = make_data(emb, D)
                for seed in args.seeds:
                    sp = None
                    for label, kind, _ in DEFAULT_SPECS:
                        if (emb, D, seed, label) in done:
                            continue
                        sp = sp or splits(X, y, seed)
                        t0 = time.perf_counter()
                        res = evaluate(kind, sp, seed)
                        row = {"embedding": emb, "D": D, "seed": seed, "model": label,
                               **{k: f"{v:.6f}" for k, v in res.items()}, "seconds": f"{time.perf_counter() - t0:.1f}"}
                        w.writerow(row)
                        f.flush()
                        print(row, flush=True)


if __name__ == "__main__":
    main()
