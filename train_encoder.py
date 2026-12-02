"""
LS-DFFE Step 1: train and save secant-consistent encoders.

One encoder is trained per (dataset, seed, regime A/B/C, encoder config) on exactly the same split
that Step 2 (main.py / ablation.py) evaluates. Checkpoints are written to
    <ckpt-dir>/<dataset>/seed<seed>/<regime>-<config-hash>.pt
and contain the encoder weights, its config, the encoded latent case base, and a fingerprint of the
training data. Step 2 then needs no training at all:  python main.py --encoder-mode load

Usage:
  python train_encoder.py                                   # default LS-DFFE encoder, all datasets, seeds 0-4
  python train_encoder.py --datasets ct_slice --seeds 0     # a subset
  python train_encoder.py --ablation                        # also the encoder variants used by ablation.py
  python train_encoder.py --force                           # retrain even if checkpoints exist

Every trained encoder logs its per-epoch training losses (stored in the checkpoint and in
<checkpoint>.history.csv). To judge under-/overfitting, run a diagnostic instead, which holds out part
of each regime's fit data as a validation set and records train and validation loss curves:
  python train_encoder.py --val-frac 0.2 --datasets ct_slice --seeds 0 --regimes A
  python train_encoder.py --val-frac 0.2 --datasets ct_slice --seeds 0 --set epochs=150 hidden_dim=64
Diagnostic runs never touch the checkpoints used by main.py / ablation.py: they write only
<diag-dir>/<dataset>/seed<seed>/<regime>-<config-hash>.history.csv (+ .png with --plot) and print a
summary per run, including the LS-DFFE prediction RMSE on the validation set.
"""
import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

from ablation import ABLATION_SPECS
from encode import ENCODER_FIELDS, EncoderConfig, add_case_ids, train_secant_encoder
from encoder_history import diagnose, format_diagnosis, plot_history, save_history_csv
from ls_dffe import LatentSpaceDFFE
from main import (DATASETS, DEFAULT_CKPT_DIR, DEFAULT_SPECS, REGIMES, encoder_checkpoint_path,
                  ensure_encoder, lsdffe_configs, make_splits)

DEFAULT_DIAG_DIR = "diagnostics/encoder"


def encoder_variants(specs, input_dim, seed, overrides=None, dataset=None):
    """
    Unique encoder configs among the LS-DFFE specs (inference-only variants share an encoder), as
    (label, config, inference params). `overrides` replaces EncoderConfig fields in every config.
    """
    configs = {}
    for label, kind, kwargs in specs:
        if kind == "lsdffe":
            config, inference = lsdffe_configs(kwargs, input_dim, seed, dataset)
            if overrides:
                config = dataclasses.replace(config, **overrides)
            configs.setdefault(config.key(), (label, config, inference))
    return list(configs.values())


def parse_overrides(items):
    """['epochs=150', 'hidden_dim=64'] -> {'epochs': 150, 'hidden_dim': 64}, typed like EncoderConfig."""
    types = {f.name: f.type for f in dataclasses.fields(EncoderConfig)}
    out = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or key not in ENCODER_FIELDS or key in ("input_dim", "seed"):
            raise SystemExit(f"--set: expected KEY=VALUE with KEY one of "
                             f"{sorted(ENCODER_FIELDS - {'input_dim', 'seed'})}, got {item!r}")
        out[key] = int(value) if types[key] in (int, "int") else float(value)
    return out


def run_diagnostic(ds, seed, regime, sp, label, config, inference, val_frac, diag_dir, plot):
    """Trains on (1 - val_frac) of the regime's fit data, logging train/val curves; no checkpoint is saved."""
    X_fit, y_fit = sp[regime]["fit"]
    X_tr, X_val, y_tr, y_val = train_test_split(X_fit, y_fit, test_size=val_frac, random_state=seed)
    history = []
    t0 = time.perf_counter()
    encoder = train_secant_encoder(X_tr, y_tr, config, history=history, X_val=X_val, y_val=y_val)
    seconds = time.perf_counter() - t0

    # Downstream check: LS-DFFE with the training part as case base, predicting the validation part.
    dffe = LatentSpaceDFFE(encoder, **inference).build_case_base(X_tr, y_tr)
    val_rmse = root_mean_squared_error(y_val, dffe.predict(X_val)[0])

    path = save_history_csv(history, Path(diag_dir) / ds / f"seed{seed}" / f"{regime}-{config.key()}.history.csv")
    print(f"[{ds} seed={seed} {regime}] {label:<34} d={config.latent_dim:<3} h={config.hidden_dim:<4} "
          f"epochs={config.epochs:<4} ({seconds:5.1f}s) -> {path}")
    print(f"    {format_diagnosis(diagnose(history))}")
    print(f"    LS-DFFE validation RMSE (standardized y): {val_rmse:.4f}  "
          f"[n_train={len(X_tr)}, n_val={len(X_val)}]")
    if plot:
        png = plot_history(history, path.with_suffix(".png"),
                           title=f"{ds} seed={seed} {regime} | {label} | {config.key()}")
        print(f"    plot -> {png}")


def main():
    ap = argparse.ArgumentParser(description="LS-DFFE Step 1: train and save encoders.")
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--regimes", nargs="+", default=list(REGIMES), choices=REGIMES)
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    ap.add_argument("--ablation", action="store_true", help="also train the encoder variants in ablation.py")
    ap.add_argument("--force", action="store_true", help="retrain and overwrite existing checkpoints")
    diag = ap.add_argument_group("diagnostics (train/validation loss curves; checkpoints are not touched)")
    diag.add_argument("--val-frac", type=float, default=0.0,
                      help="hold out this fraction of each regime's fit data as a validation set and log "
                           "train/val curves instead of training checkpoints (e.g. 0.2)")
    diag.add_argument("--set", nargs="+", metavar="KEY=VALUE", dest="overrides",
                      help="override encoder hyperparameters in diagnostic runs, e.g. epochs=150 hidden_dim=64")
    diag.add_argument("--diag-dir", default=DEFAULT_DIAG_DIR)
    diag.add_argument("--plot", action="store_true", help="also write PNG loss curves (needs matplotlib)")
    args = ap.parse_args()

    specs = DEFAULT_SPECS + (ABLATION_SPECS if args.ablation else [])
    if not 0.0 <= args.val_frac < 1.0:
        raise SystemExit("--val-frac must be in [0, 1)")
    if args.overrides and args.val_frac == 0.0:
        raise SystemExit("--set is only for diagnostic runs (with --val-frac); to change the benchmark encoder, "
                         "edit its spec in main.py / ablation.py")
    overrides = parse_overrides(args.overrides)
    if args.plot:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            raise SystemExit("--plot needs matplotlib (pip install matplotlib); the CSV histories do not")

    if args.val_frac > 0.0:
        t_start = time.perf_counter()
        for ds in args.datasets:
            for seed in args.seeds:
                sp = make_splits(ds, seed, verbose=False)
                for label, config, inference in encoder_variants(specs, sp["D"], seed, overrides, ds):
                    for regime in args.regimes:
                        run_diagnostic(ds, seed, regime, sp, label, config, inference, args.val_frac,
                                       args.diag_dir, args.plot)
        print(f"\nDone in {time.perf_counter() - t_start:.1f}s.")
        return

    mode = "train" if args.force else "auto"
    n_trained = n_skipped = n_ids = 0
    t_start = time.perf_counter()

    for ds in args.datasets:
        for seed in args.seeds:
            sp = make_splits(ds, seed, verbose=False)
            for label, config, _ in encoder_variants(specs, sp["D"], seed, dataset=ds):
                for regime in args.regimes:
                    X_fit, y_fit = sp[regime]["fit"]
                    path = encoder_checkpoint_path(args.ckpt_dir, ds, seed, regime, config)
                    t0 = time.perf_counter()
                    trained = ensure_encoder(path, config, X_fit, y_fit, mode, case_ids=sp[regime]["fit_ids"],
                                             meta={"dataset": ds, "seed": seed, "regime": regime, "label": label})
                    status = f"trained in {time.perf_counter() - t0:5.1f}s" if trained else "exists, skipped"
                    # Checkpoints from before row ids were stored get them attached (no retraining).
                    if not trained and add_case_ids(path, sp[regime]["fit_ids"], X_fit, y_fit):
                        status = "exists, row ids added"
                        n_ids += 1
                    n_trained += trained
                    n_skipped += not trained
                    print(f"[{ds} seed={seed} {regime}] {label:<34} d={config.latent_dim:<3} -> {path}  ({status})")

    print(f"\nDone: {n_trained} trained, {n_skipped} already present ({n_ids} given row ids), "
          f"{time.perf_counter() - t_start:.1f}s total.")


if __name__ == "__main__":
    main()
