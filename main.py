import argparse
import csv
import os
import random
import time
import warnings
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.metrics import root_mean_squared_error, r2_score, roc_auc_score

from encode import ENCODER_FIELDS, EncoderConfig, data_fingerprint, save_encoder, train_secant_encoder
from encoder_history import save_history_csv
from ls_dffe import LatentSpaceDFFE
from benchmark_utils import MCDropoutRegressor, load_benchmark_dataset, compute_aurc

warnings.filterwarnings("ignore")

GP_MAX_TRAIN = 1500
NN_EPOCHS = 45
DEFAULT_CKPT_DIR = "checkpoints"
REGIMES = ("A", "B", "C")
ENCODER_MODES = ("auto", "load", "train")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Each spec is (label shown in tables, model kind, extra constructor kwargs).
DEFAULT_SPECS = [
    ("LS-DFFE (Ours)", "lsdffe", {}),
    ("kNN Regressor", "knn", {}),
    ("HistGradientBoosting", "hgb", {}),
    ("MC-Dropout MLP", "mcdropout", {}),
    ("Gaussian Process", "gp", {}),
]

DATASETS = ["friedman_50d", "superconductivity", "ct_slice"]
# Main metrics. ID/Extrap RMSE are normalized by one reference scale per (dataset, seed),
# sigma_ref = sd of the regime-A training targets, so both regimes share the same units;
# AURC (a mean squared error) is normalized by sigma_ref^2.
METRICS = ["ID RMSE", "ID R2", "AURC", "Extrap RMSE", "OOD AUROC", "Latency"]
# The same errors in the dataset's original target units.
RAW_METRICS = ["ID RMSE (raw)", "AURC (raw)", "Extrap RMSE (raw)"]


def default_latent_dim(input_dim: int) -> int:
    return min(32, max(20, input_dim // 8))


def build_model(kind: str, input_dim: int, seed: int, **kwargs):
    set_seed(seed)
    if kind == "knn":
        return KNeighborsRegressor(**{"n_neighbors": 12, "weights": "distance", **kwargs})
    if kind == "hgb":
        return HistGradientBoostingRegressor(random_state=seed, **kwargs)
    if kind == "mcdropout":
        return MCDropoutRegressor(input_dim=input_dim, **{"hidden_dim": 128, **kwargs})
    if kind == "gp":
        return make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(kernel=RBF(1.0) + WhiteKernel(0.1), normalize_y=True, random_state=seed),
        )
    raise ValueError(f"Unknown model kind: {kind}")


def fit_model(kind: str, model, X_tr, y_tr, dataset: str = None):
    if kind == "gp":
        sub = min(GP_MAX_TRAIN, len(X_tr))
        model.fit(X_tr[:sub], y_tr[:sub])
    elif kind == "mcdropout":
        model.fit(X_tr, y_tr, epochs=MCDROPOUT_EPOCHS.get(dataset, NN_EPOCHS))
    else:
        model.fit(X_tr, y_tr)
    return model


# ---------------------------------------------------------------------------------------------
# LS-DFFE: Step 1 (encoder training -> checkpoint) and Step 2 (inference from checkpoint)
# ---------------------------------------------------------------------------------------------
# Training epochs of the two neural models, chosen per dataset by validation RMSE over the grid
# 20/45/80/150/250 (epoch_sweep.py: 20% of the regime-A training data held out, 5 seeds; the same rule for
# both models). The test split is never used for this choice.
DATASET_ENCODER_DEFAULTS = {          # LS-DFFE encoder (a spec's own kwargs still take precedence)
    "friedman_50d": {"epochs": 250},
}
MCDROPOUT_EPOCHS = {"friedman_50d": 250, "superconductivity": 250, "ct_slice": 250}


def lsdffe_configs(kwargs: dict, input_dim: int, seed: int, dataset: str = None):
    """
    Splits LS-DFFE spec kwargs into an EncoderConfig (Step 1) and inference parameters (Step 2).
    Encoder fields not given in `kwargs` come from DATASET_ENCODER_DEFAULTS[dataset], then the globals.
    """
    enc = {k: v for k, v in kwargs.items() if k in ENCODER_FIELDS}
    inf = {k: v for k, v in kwargs.items() if k not in ENCODER_FIELDS}
    for k, v in DATASET_ENCODER_DEFAULTS.get(dataset, {}).items():
        enc.setdefault(k, v)
    enc.setdefault("latent_dim", default_latent_dim(input_dim))
    enc.setdefault("epochs", NN_EPOCHS)
    enc.setdefault("seed", seed)
    config = EncoderConfig(input_dim=input_dim, **enc)
    inference = {"k_neighbors": 12, "m_active_rules": 15, "normalize_latent": False, **inf}
    return config, inference


def encoder_checkpoint_path(ckpt_dir, dataset: str, seed: int, regime: str, config: EncoderConfig) -> Path:
    return Path(ckpt_dir) / dataset / f"seed{seed}" / f"{regime}-{config.key()}.pt"


def ensure_encoder(path: Path, config: EncoderConfig, X_fit, y_fit, mode: str = "auto", meta=None,
                   case_ids=None) -> bool:
    """
    Step 1. mode='auto': train only if the checkpoint is missing; 'train': always (re)train;
    'load': never train (raises if missing). Returns True if an encoder was trained.
    """
    if mode not in ENCODER_MODES:
        raise ValueError(f"encoder mode must be one of {ENCODER_MODES}")
    if mode == "load" or (mode == "auto" and path.exists()):
        if not path.exists():
            raise FileNotFoundError(f"Missing encoder checkpoint {path}; run train_encoder.py first (or use --encoder-mode auto)")
        return False
    t0 = time.perf_counter()
    history = []
    encoder = train_secant_encoder(X_fit, y_fit, config, history=history)
    save_encoder(path, encoder, config, X_fit, y_fit, case_ids=case_ids, history=history,
                 meta={**(meta or {}), "train_seconds": round(time.perf_counter() - t0, 2)})
    save_history_csv(history, history_path(path))
    return True


def history_path(ckpt_path) -> Path:
    """Per-epoch training losses of a checkpoint are also written next to it as CSV."""
    return Path(ckpt_path).with_suffix(".history.csv")


def get_lsdffe(dataset: str, seed: int, regime: str, X_fit, y_fit, kwargs: dict,
               ckpt_dir=DEFAULT_CKPT_DIR, encoder_mode: str = "auto", case_ids=None) -> LatentSpaceDFFE:
    """
    Step 1 (if needed) + Step 2: returns an inference-ready LS-DFFE for one dataset/seed/regime.
    `case_ids` (row ids of X_fit) are stored with a newly trained encoder; they are only used when
    the checkpoint itself has none (e.g. one written before row ids existed).
    """
    config, inference = lsdffe_configs(kwargs, X_fit.shape[1], seed, dataset)
    path = encoder_checkpoint_path(ckpt_dir, dataset, seed, regime, config)
    ensure_encoder(path, config, X_fit, y_fit, encoder_mode, case_ids=case_ids,
                   meta={"dataset": dataset, "seed": seed, "regime": regime})
    return LatentSpaceDFFE.from_checkpoint(path, expected_fingerprint=data_fingerprint(X_fit, y_fit),
                                           case_ids=case_ids, **inference)


def predict_with_reliability(kind: str, model, X):
    """Returns (predictions, reliability). Models without an uncertainty signal get a constant 0.5."""
    if kind == "gp":
        pred, std = model.predict(X, return_std=True)
        return pred, np.exp(-std)
    if kind in ("mcdropout", "lsdffe"):
        return model.predict(X)
    return model.predict(X), np.full(len(X), 0.5)


def make_splits(dataset_name: str, seed: int, data_seed: int = 42, max_samples: int = 8000, verbose: bool = True):
    """
    Builds the three evaluation regimes (paper Sec. 4.1). Deterministic given (dataset, seed), so
    Step 1 (train_encoder.py) and Step 2 (main.py) see identical splits.
    Inputs and targets are z-scored with training-split statistics (paper Sec. 3.1).
    Every regime also carries the row ids of its samples ("fit_ids", ...), i.e. row indices into the
    full cached dataset, so explanations can point at the real records (benchmark_utils.load_rows).
    """
    X, y, ids = load_benchmark_dataset(dataset_name, random_state=data_seed, max_samples=max_samples, return_ids=True)
    N, D = X.shape

    # A. Standard Interpolation Split (80/20)
    X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(X, y, ids, test_size=0.2, random_state=seed)
    sx = StandardScaler().fit(X_tr)
    sy = StandardScaler().fit(y_tr.reshape(-1, 1))
    X_tr_s, X_te_s = sx.transform(X_tr), sx.transform(X_te)
    y_tr_s = sy.transform(y_tr.reshape(-1, 1)).flatten()
    y_te_s = sy.transform(y_te.reshape(-1, 1)).flatten()

    # B. Target-Boundary Extrapolation Split (Hold out top 15% of y)
    cutoff = np.percentile(y, 85)
    m_tr, m_te = y <= cutoff, y > cutoff
    sx_e = StandardScaler().fit(X[m_tr])
    sy_e = StandardScaler().fit(y[m_tr].reshape(-1, 1))
    X_e_tr, y_e_tr = sx_e.transform(X[m_tr]), sy_e.transform(y[m_tr].reshape(-1, 1)).flatten()
    X_e_te, y_e_te = sx_e.transform(X[m_te]), sy_e.transform(y[m_te].reshape(-1, 1)).flatten()

    # C. Feature-Cluster Holdout Split (OOD Detection)
    # The case base is the training points outside cluster 0. In-distribution queries are
    # HELD-OUT test points from the retained clusters (never seen during fitting); OOD queries
    # are all points (train + test) belonging to the held-out cluster 0.
    # Single-threaded: with several threads, floating-point reduction order can flip near-ties between
    # the n_init restarts, so the clustering (and this split) would depend on the machine's thread count.
    with threadpool_limits(limits=1):
        km = KMeans(n_clusters=6, random_state=seed, n_init=10).fit(X_tr_s)
    tr_clusters, te_clusters = km.labels_, km.predict(X_te_s)
    X_ood_fit, y_ood_fit = X_tr_s[tr_clusters != 0], y_tr_s[tr_clusters != 0]
    X_ood_in = X_te_s[te_clusters != 0]
    X_ood_out = np.concatenate([X_tr_s[tr_clusters == 0], X_te_s[te_clusters == 0]])
    id_ood_out = np.concatenate([id_tr[tr_clusters == 0], id_te[te_clusters == 0]])

    if verbose:
        print(f"Dataset Shape  -> Samples (N): {N:,} | Features (D): {D}")
        print(f"Target Range   -> Min: {y.min():.2f}, Max: {y.max():.2f}, Mean: {y.mean():.2f}")
        print(f"OOD Split      -> case base: {len(X_ood_fit):,} | ID queries: {len(X_ood_in):,} | OOD queries: {len(X_ood_out):,}")

    return {
        "N": N, "D": D,
        # Reference scale for reporting errors in every regime (from training data only).
        "sigma_ref": float(sy.scale_[0]),
        "A": {"fit": (X_tr_s, y_tr_s), "test": (X_te_s, y_te_s), "x_scaler": sx, "y_scaler": sy,
              "fit_ids": id_tr, "test_ids": id_te},
        "B": {"fit": (X_e_tr, y_e_tr), "test": (X_e_te, y_e_te), "x_scaler": sx_e, "y_scaler": sy_e,
              "fit_ids": ids[m_tr], "test_ids": ids[m_te]},
        "C": {"fit": (X_ood_fit, y_ood_fit), "in": X_ood_in, "out": X_ood_out,
              "fit_ids": id_tr[tr_clusters != 0], "in_ids": id_te[te_clusters != 0], "out_ids": id_ood_out},
    }


def run_benchmark(dataset_name: str = "friedman_50d", seed: int = 42, specs=None,
                  data_seed: int = 42, max_samples: int = 8000,
                  ckpt_dir=DEFAULT_CKPT_DIR, encoder_mode: str = "auto"):
    """
    Runs regimes A/B/C for every model spec. `data_seed` fixes dataset generation/subsampling
    so all seeds see the same N cases (paper Sec. 4.1); `seed` drives the splits and model init.
    LS-DFFE encoders are loaded from / saved to `ckpt_dir` according to `encoder_mode`.
    """
    specs = DEFAULT_SPECS if specs is None else specs
    print(f"\n{'='*78}")
    print(f"BENCHMARK DATASET: {dataset_name.upper()} | seed={seed}")
    print(f"{'='*78}")
    sp = make_splits(dataset_name, seed, data_seed, max_samples)
    D, sigma_ref = sp["D"], sp["sigma_ref"]

    results = []
    for label, kind, kwargs in specs:
        print(f"Evaluating {label}...")

        def fitted(regime):
            X_fit, y_fit = sp[regime]["fit"]
            if kind == "lsdffe":
                return get_lsdffe(dataset_name, seed, regime, X_fit, y_fit, kwargs, ckpt_dir, encoder_mode,
                                  case_ids=sp[regime]["fit_ids"])
            return fit_model(kind, build_model(kind, D, seed, **kwargs), X_fit, y_fit, dataset_name)

        # Split A: Interpolation; training time is excluded from inference latency
        X_te_s, y_te_s = sp["A"]["test"]
        m_id = fitted("A")
        t0 = time.perf_counter()
        y_pred, rel_id = predict_with_reliability(kind, m_id, X_te_s)
        latency_ms = ((time.perf_counter() - t0) / len(X_te_s)) * 1000.0

        # Errors are computed in original target units, then normalized by sigma_ref.
        y_te_raw, y_pred_raw = to_raw(sp["A"]["y_scaler"], y_te_s), to_raw(sp["A"]["y_scaler"], y_pred)
        rmse_id_raw = root_mean_squared_error(y_te_raw, y_pred_raw)
        aurc_id_raw = compute_aurc(y_te_raw, y_pred_raw, rel_id)
        r2_id = r2_score(y_te_raw, y_pred_raw)

        # Split B: Extrapolation (the model works on regime-B standardized targets; errors use sigma_ref too)
        X_e_te, y_e_te = sp["B"]["test"]
        y_ext_pred, _ = predict_with_reliability(kind, fitted("B"), X_e_te)
        rmse_ext_raw = root_mean_squared_error(to_raw(sp["B"]["y_scaler"], y_e_te), to_raw(sp["B"]["y_scaler"], y_ext_pred))

        # Split C: OOD Detection AUROC -- one fitted model scores both ID and OOD queries
        m_ood = fitted("C")
        _, r_in = predict_with_reliability(kind, m_ood, sp["C"]["in"])
        _, r_out = predict_with_reliability(kind, m_ood, sp["C"]["out"])
        ood_labels = np.concatenate([np.ones(len(r_in)), np.zeros(len(r_out))])
        ood_scores = np.concatenate([r_in, r_out])
        ood_auroc = roc_auc_score(ood_labels, ood_scores) if len(np.unique(ood_scores)) > 1 else 0.5000

        results.append({
            "Dataset": dataset_name,
            "Seed": seed,
            "Model": label,
            "ID RMSE": rmse_id_raw / sigma_ref,
            "ID R2": r2_id,
            "AURC": aurc_id_raw / sigma_ref ** 2,
            "Extrap RMSE": rmse_ext_raw / sigma_ref,
            "OOD AUROC": ood_auroc,
            "Latency": latency_ms,
            "ID RMSE (raw)": rmse_id_raw,
            "AURC (raw)": aurc_id_raw,
            "Extrap RMSE (raw)": rmse_ext_raw,
            "sigma_ref": sigma_ref,
        })

    print(f"\nRESULTS ({dataset_name.upper()}, seed={seed}, errors normalized by sigma_ref={sigma_ref:.4f}):")
    print(format_table(results, ["Model"]))
    return results


def to_raw(y_scaler, y_std) -> np.ndarray:
    """Maps standardized targets/predictions back to original units."""
    return y_scaler.inverse_transform(np.asarray(y_std, dtype=np.float64).reshape(-1, 1)).ravel()


def _mean_std(values):
    v = np.asarray(values, dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def format_table(rows, group_cols, metrics=METRICS):
    """Markdown table grouped by `group_cols` (order of first appearance), mean ± std over seeds."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[c] for c in group_cols), []).append(r)
    n_seeds = max(len(g) for g in groups.values())
    arrows = {"ID RMSE": "↓", "ID R2": "↑", "AURC": "↓", "Extrap RMSE": "↓", "OOD AUROC": "↑", "Latency": "(ms/q)",
              "ID RMSE (raw)": "↓", "AURC (raw)": "↓", "Extrap RMSE (raw)": "↓"}
    head = group_cols + [f"{m} {arrows[m]}" for m in metrics]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join([" :--- "] * len(group_cols) + [" :---: "] * len(metrics)) + "|"]
    for key, g in groups.items():
        cells = list(map(str, key))
        for m in metrics:
            mu, sd = _mean_std([r[m] for r in g])
            cells.append(f"{mu:.4f} ± {sd:.4f}" if n_seeds > 1 else f"{mu:.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_rows_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_suite(datasets, seeds, specs, out_dir, name, group_cols=("Dataset", "Model"), title="",
              ckpt_dir=DEFAULT_CKPT_DIR, encoder_mode="auto"):
    """Runs every dataset x seed, checkpointing raw rows to CSV after each run, and writes a markdown summary."""
    os.makedirs(out_dir, exist_ok=True)
    raw_path, md_path = os.path.join(out_dir, f"{name}_raw.csv"), os.path.join(out_dir, f"{name}.md")
    rows = []
    for ds in datasets:
        for seed in seeds:
            rows += run_benchmark(ds, seed=seed, specs=specs, ckpt_dir=ckpt_dir, encoder_mode=encoder_mode)
            save_rows_csv(rows, raw_path)

    table = format_table(rows, list(group_cols))
    raw_table = format_table(rows, list(group_cols), RAW_METRICS)
    with open(md_path, "w") as f:
        f.write(f"# {title or name}\n\n")
        f.write(f"Datasets: {', '.join(datasets)} | seeds: {list(seeds)} | mean ± std (sample std over seeds). "
                f"ID and Extrap RMSE are normalized by sigma_ref (sd of the regime-A training targets) and AURC by "
                f"sigma_ref^2, so both regimes share one scale per dataset. Latency excludes training.\n\n")
        f.write(table + "\n\n")
        f.write("## Errors in original target units\n\n" + raw_table + "\n")
    print(f"\n{'='*78}\nSUMMARY over seeds {list(seeds)}\n{'='*78}\n{table}\n\nOriginal target units:\n{raw_table}")
    print(f"\nWrote {md_path} and {raw_path}")
    return rows


def add_common_args(ap, default_datasets=DATASETS):
    ap.add_argument("--datasets", nargs="+", default=default_datasets, choices=DATASETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR, help="where LS-DFFE encoder checkpoints live")
    ap.add_argument("--encoder-mode", default="auto", choices=ENCODER_MODES,
                    help="auto: load encoder if saved, else train+save | load: Step 2 only, require saved encoders "
                         "| train: retrain and overwrite encoders")
    return ap


def parse_args():
    return add_common_args(argparse.ArgumentParser(description="LS-DFFE benchmark (paper Table 1), Step 2.")).parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_suite(args.datasets, args.seeds, DEFAULT_SPECS, args.out_dir, "table1",
              title="Table 1: Quantitative comparison across benchmarks",
              ckpt_dir=args.ckpt_dir, encoder_mode=args.encoder_mode)
