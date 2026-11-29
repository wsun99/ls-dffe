from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import fetch_openml, make_friedman1


class MCDropoutRegressor:
    """
    Multi-Layer Perceptron with Monte Carlo Dropout at inference
    to produce both point predictions and epistemic reliability scores.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        dropout_p: float = 0.15,
        n_mc_samples: int = 30,
        device: str = "cpu"
    ):
        self.device = torch.device(device)
        self.n_mc_samples = n_mc_samples
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, 1)
        ).to(self.device)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 45, batch_size: int = 128, lr: float = 1e-3):
        ds = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32).view(-1, 1)
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        self.net.train()
        for _ in range(epochs):
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.net(bx), by)
                loss.backward()
                opt.step()

    def predict(self, X: np.ndarray):
        self.net.train()  # Keep dropout active for MC sampling
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        preds = []
        with torch.no_grad():
            for _ in range(self.n_mc_samples):
                preds.append(self.net(X_t).cpu().numpy().flatten())

        preds = np.stack(preds, axis=0)
        mean_pred = np.mean(preds, axis=0)
        std_uncertainty = np.std(preds, axis=0)
        reliability = np.exp(-std_uncertainty / (np.std(mean_pred) + 1e-6))
        return mean_pred, reliability


DATA_DIR = Path(__file__).resolve().parent / "data"
OPENML_IDS = {"superconductivity": 43174, "ct_slice": 46300}
ALL_DATASETS = ["friedman_50d", "superconductivity", "ct_slice"]


def _cache_path(name: str, random_state: int) -> Path:
    # Friedman-50D is synthetic and depends on the generation seed; OpenML sets are stored in full.
    return DATA_DIR / (f"{name}_seed{random_state}.npz" if name == "friedman_50d" else f"{name}.npz")


def _load_full_dataset(name: str, random_state: int):
    """Returns the full (X, y) for `name`, reading from DATA_DIR and creating the cache on first use."""
    path = _cache_path(name, random_state)
    if path.exists():
        with np.load(path) as d:
            return d["X"], d["y"]

    if name == "friedman_50d":
        rng = np.random.default_rng(random_state)
        X_core, y = make_friedman1(n_samples=4000, n_features=10, noise=0.1, random_state=random_state)
        proj = rng.normal(0, 1, size=(10, 50))
        X = (X_core @ proj + 0.05 * rng.normal(0, 1, size=(4000, 50))).astype(np.float32)
        y = y.astype(np.float32)
        meta = {"source": "sklearn.make_friedman1 + random 10->50 projection", "generation_seed": random_state}
    elif name in OPENML_IDS:
        data = fetch_openml(data_id=OPENML_IDS[name], as_frame=False, parser="auto")
        X, y = data.data.astype(np.float32), data.target.astype(np.float32)
        meta = {"source": f"OpenML data_id={OPENML_IDS[name]} ({data.details.get('name')})",
                "feature_names": np.asarray(data.feature_names), "target_name": data.target_names[0]}
    else:
        raise ValueError(f"Unknown dataset: {name}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, y=y, **meta)
    print(f"Saved {name} {X.shape} -> {path}")
    return X, y


# ---------------------------------------------------------------------------------------------
# Curation: merge rows with identical feature vectors
# ---------------------------------------------------------------------------------------------
# Superconductivity's 81 features are computed from the elemental composition, so repeated
# measurements of one material (e.g. YBa2Cu3O7 appears 110 times, Tc 30-130 K) give identical
# inputs with different targets. Left in, they leak across train/test splits and make a target
# ambiguous for every model. Curation keeps one row per distinct feature vector with the mean
# target, in order of first occurrence (so a dataset without duplicates is unchanged).

UCI_SUPERCON_URL = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"


def curate_duplicates(X: np.ndarray, y: np.ndarray):
    """
    Returns (X_c, y_c, info): one row per distinct feature vector, target = mean over its group.
    info: n_merged (rows per group), y_sd (target sd within the group), first_row (original row
    index of the group's first row) and raw_group (curated row of every original row).
    """
    _, first, inv = np.unique(X, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(first)                    # groups in order of first occurrence
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    raw_group = rank[inv]
    n = np.bincount(raw_group)
    y64 = y.astype(np.float64)
    mean = np.bincount(raw_group, weights=y64) / n
    var = np.maximum(np.bincount(raw_group, weights=y64 ** 2) / n - mean ** 2, 0.0)
    info = {"n_merged": n.astype(np.int64), "y_sd": np.sqrt(var).astype(np.float32),
            "first_row": first[order].astype(np.int64), "raw_group": raw_group.astype(np.int64)}
    return X[first[order]], mean.astype(np.float32), info


def _load_supercon_materials():
    """
    Chemical formula of every superconductivity row, from the original UCI release (unique_m.csv),
    which is row-aligned with OpenML 43174. Cached in data/; returns None if unavailable (offline).
    """
    path = DATA_DIR / "superconductivity_materials.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            return d["material"]
    import csv, io, urllib.request, zipfile
    try:
        with urllib.request.urlopen(UCI_SUPERCON_URL, timeout=120) as r:
            payload = r.read()
    except OSError as e:
        print(f"Could not download material formulas ({e}); explanations will show row ids only")
        return None
    with zipfile.ZipFile(io.BytesIO(payload)) as z, z.open("unique_m.csv") as f:
        rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")))
    material = np.array([r["material"] for r in rows])
    tc = np.array([float(r["critical_temp"]) for r in rows], dtype=np.float32)
    _, y = _load_full_dataset("superconductivity", 42)
    if len(tc) != len(y) or not np.allclose(tc, y):
        print("UCI material file is not row-aligned with the cached dataset; ignoring it")
        return None
    np.savez_compressed(path, material=material, source=np.array(UCI_SUPERCON_URL + " (unique_m.csv)"))
    return material


def _curated_cache_path(name: str, random_state: int) -> Path:
    return _cache_path(name, random_state).with_name(_cache_path(name, random_state).stem + "_curated.npz")


def load_curated_dataset(name: str, random_state: int = 42):
    """Returns the curated full dataset as a dict (X, y, n_merged, y_sd, first_row, raw_group, names...)."""
    path = _curated_cache_path(name, random_state)
    if not path.exists():
        X, y = _load_full_dataset(name, random_state)
        Xc, yc, info = curate_duplicates(X, y)
        extra = {}
        with np.load(_cache_path(name, random_state), allow_pickle=False) as d:
            for k in ("feature_names", "target_name", "source"):
                if k in d:
                    extra[k] = d[k]
        if name == "superconductivity":
            material = _load_supercon_materials()
            if material is not None:
                # All formulas in each merged group, most frequent first, e.g. "Y1Ba2Cu3O7 (x110)"
                groups = {}
                for g, m in zip(info["raw_group"], material):
                    groups.setdefault(int(g), {}).setdefault(str(m), 0)
                    groups[int(g)][str(m)] += 1
                extra["material"] = np.array([
                    "; ".join(f"{m}" + (f" (x{c})" if c > 1 else "")
                              for m, c in sorted(groups[g].items(), key=lambda kv: (-kv[1], kv[0])))
                    for g in range(len(yc))])
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, X=Xc, y=yc, **info, **extra)
        print(f"Curated {name}: {len(X)} rows -> {len(Xc)} distinct feature vectors -> {path}")
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def load_benchmark_dataset(name: str, random_state: int = 42, max_samples: int = 8000, return_ids: bool = False):
    """
    Loads a curated benchmark dataset (duplicate feature vectors merged, see curate_duplicates).
    Real datasets are then subsampled to `max_samples` with a generator seeded by `random_state`.
    With return_ids=True also returns each sample's case id: its row index in the curated dataset,
    which load_rows() / case_info() map back to the original values and source records.
    """
    d = load_curated_dataset(name, random_state)
    X, y = d["X"], d["y"]
    ids = np.arange(len(X), dtype=np.int64)
    if len(X) > max_samples:
        rng = np.random.default_rng(random_state)
        ids = rng.choice(len(X), size=max_samples, replace=False).astype(np.int64)
        X, y = X[ids], y[ids]
    return (X, y, ids) if return_ids else (X, y)


def load_rows(name: str, case_ids, random_state: int = 42):
    """
    Looks up curated (unstandardized) rows by case id. Returns (X_rows, y_rows, feature_names, target_name).
    This is what lets an LS-DFFE explanation show the real cases behind each rule.
    """
    d = load_curated_dataset(name, random_state)
    case_ids = np.asarray(case_ids, dtype=np.int64)
    n_features = d["X"].shape[1]
    feature_names = [str(f) for f in d["feature_names"]] if "feature_names" in d else [f"x{i}" for i in range(n_features)]
    target_name = str(d["target_name"]) if "target_name" in d else "y"
    return d["X"][case_ids], d["y"][case_ids], feature_names, target_name


def case_info(name: str, case_ids, random_state: int = 42):
    """
    Provenance of curated cases: for each id, the number of original records merged into it, the
    target sd among them, the first original row index and (superconductivity) the chemical formulas.
    """
    d = load_curated_dataset(name, random_state)
    case_ids = np.asarray(case_ids, dtype=np.int64)
    out = {"n_merged": d["n_merged"][case_ids], "y_sd": d["y_sd"][case_ids], "first_row": d["first_row"][case_ids]}
    if "material" in d:
        out["material"] = d["material"][case_ids]
    return out


def compute_aurc(y_true: np.ndarray, y_pred: np.ndarray, reliability: np.ndarray) -> float:
    """
    Computes Area Under Risk-Coverage Curve (AURC, lower is better).
    Evaluates whether higher reliability scores correspond to lower squared error.
    """
    errors = (y_true - y_pred) ** 2
    order = np.argsort(reliability)[::-1]
    sorted_errors = errors[order]
    coverages = np.arange(1, len(errors) + 1) / len(errors)
    cumulative_risks = np.cumsum(sorted_errors) / np.arange(1, len(errors) + 1)
    return float(np.trapezoid(cumulative_risks, coverages))


if __name__ == "__main__":
    # Download / generate every benchmark dataset into ./data
    for ds in ALL_DATASETS:
        X, y = _load_full_dataset(ds, 42)
        d = load_curated_dataset(ds, 42)
        print(f"{ds:<18} raw X={X.shape} -> curated {d['X'].shape} ({_curated_cache_path(ds, 42).name})")
