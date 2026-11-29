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
"""
import argparse
import time

from ablation import ABLATION_SPECS
from encode import add_case_ids
from main import (DATASETS, DEFAULT_CKPT_DIR, DEFAULT_SPECS, REGIMES, encoder_checkpoint_path,
                  ensure_encoder, lsdffe_configs, make_splits)


def encoder_variants(specs, input_dim, seed):
    """Unique encoder configs among the LS-DFFE specs (inference-only variants share an encoder)."""
    configs = {}
    for label, kind, kwargs in specs:
        if kind == "lsdffe":
            config, _ = lsdffe_configs(kwargs, input_dim, seed)
            configs.setdefault(config.key(), (label, config))
    return list(configs.values())


def main():
    ap = argparse.ArgumentParser(description="LS-DFFE Step 1: train and save encoders.")
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--regimes", nargs="+", default=list(REGIMES), choices=REGIMES)
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    ap.add_argument("--ablation", action="store_true", help="also train the encoder variants in ablation.py")
    ap.add_argument("--force", action="store_true", help="retrain and overwrite existing checkpoints")
    args = ap.parse_args()

    specs = DEFAULT_SPECS + (ABLATION_SPECS if args.ablation else [])
    mode = "train" if args.force else "auto"
    n_trained = n_skipped = n_ids = 0
    t_start = time.perf_counter()

    for ds in args.datasets:
        for seed in args.seeds:
            sp = make_splits(ds, seed, verbose=False)
            for label, config in encoder_variants(specs, sp["D"], seed):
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
