"""
Sensitivity of LS-DFFE and the MC-Dropout baseline to the number of training epochs (paper Appendix B).

Selection is done on a validation split, never on the test split: for each (dataset, seed), 20% of the
regime-A training data is held out, both models are trained on the remaining 80% for each epoch budget,
and the RMSE on the held-out part is recorded (standardized targets). LS-DFFE uses the benchmark
encoder/inference settings with only `epochs` changed; MC-Dropout uses its benchmark settings.

Usage:
  python epoch_sweep.py                                   # all datasets, seeds 0-4
  python epoch_sweep.py --datasets ct_slice --seeds 0 1   # a subset (rows are appended to the CSV)
  python figures.py epochs                                # plot results/epoch_sweep_raw.csv
"""
import argparse
import csv
import dataclasses
import os
import time

import torch
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

from encode import train_secant_encoder
from ls_dffe import LatentSpaceDFFE
from main import DATASETS, build_model, lsdffe_configs, make_splits

EPOCHS = [20, 45, 80, 150, 250]
OUT = "results/epoch_sweep_raw.csv"
FIELDS = ["dataset", "seed", "model", "epochs", "val_rmse", "seconds"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", nargs="+", type=int, default=EPOCHS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0: torch default)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    new_file = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for ds in args.datasets:
            for seed in args.seeds:
                sp = make_splits(ds, seed, verbose=False)
                X, y = sp["A"]["fit"]
                X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=seed)
                # Base config without the per-dataset epoch default: the sweep sets epochs explicitly.
                config, inference = lsdffe_configs({}, sp["D"], seed)
                for ep in args.epochs:
                    t0 = time.perf_counter()
                    enc = train_secant_encoder(X_tr, y_tr, dataclasses.replace(config, epochs=ep))
                    pred = LatentSpaceDFFE(enc, **inference).build_case_base(X_tr, y_tr).predict(X_val)[0]
                    rows = [("LS-DFFE", root_mean_squared_error(y_val, pred), time.perf_counter() - t0)]

                    t0 = time.perf_counter()
                    mc = build_model("mcdropout", sp["D"], seed)
                    mc.fit(X_tr, y_tr, epochs=ep)
                    rows.append(("MC-Dropout MLP", root_mean_squared_error(y_val, mc.predict(X_val)[0]),
                                 time.perf_counter() - t0))
                    for model, rmse, sec in rows:
                        row = {"dataset": ds, "seed": seed, "model": model, "epochs": ep,
                               "val_rmse": f"{rmse:.6f}", "seconds": f"{sec:.1f}"}
                        w.writerow(row)
                        f.flush()
                        print(row, flush=True)


if __name__ == "__main__":
    main()
