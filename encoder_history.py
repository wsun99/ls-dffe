"""
Encoder training history: save/load per-epoch loss curves, diagnose under-/overfitting, plot.

Histories are written by train_encoder.py:
  * every trained checkpoint stores its history (running mini-batch losses) under "history", and a copy
    is written next to it as <checkpoint>.history.csv;
  * diagnostic runs (train_encoder.py --val-frac F) hold out a fraction F of the fit data and also record
    end-of-epoch train and validation losses, written to <diag-dir>/<dataset>/seed<seed>/<regime>-<key>.history.csv.

Usage:
  python encoder_history.py diagnostics/encoder/superconductivity/seed0/*.csv      # summary + verdict per file
  python encoder_history.py checkpoints/ct_slice/seed0/A-*.pt --plot                # also PNG curves (needs matplotlib)

The verdict is a heuristic on the total validation loss; the printed numbers are what to judge by.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

# Thresholds of the heuristic verdict (relative changes of the total validation loss).
OVERFIT_RISE = 0.05      # val loss ended >5% above its minimum
UNDERFIT_DROP = 0.02     # val loss still fell >2% over the last quarter of training ...
UNDERFIT_GAP = 0.10      # ... while val is within 10% of train (no generalization gap to protect)
LARGE_GAP = 0.50         # val >50% above train at the end


def save_history_csv(history, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        for row in history:
            w.writerow({k: (v if k == "epoch" else f"{v:.6g}") for k, v in row.items()})
    return path


def load_history(path) -> list:
    """Reads a history from a .history.csv file or from the "history" entry of a checkpoint (.pt)."""
    path = Path(path)
    if path.suffix == ".pt":
        import torch
        return list(torch.load(path, map_location="cpu", weights_only=True).get("history", []))
    with open(path, newline="") as f:
        return [{k: (int(v) if k == "epoch" else float(v)) for k, v in row.items()} for row in csv.DictReader(f)]


def _col(history, key):
    return np.array([row[key] for row in history], dtype=float)


def diagnose(history) -> dict:
    """
    Summarizes a history. With validation curves it returns a heuristic verdict:
      overfitting   -- total val loss ended clearly above its minimum (rose after the best epoch)
      underfitting? -- total val loss was still falling in the last quarter while train ~ val:
                       more epochs / capacity / learning rate may help
      large gap     -- val loss well above train loss at the end (capacity likely too high for the data)
      ok            -- none of the above
    Note the cosine schedule drives the LR to ~0 in the final epochs, which flattens all curves there.
    Without validation curves only the running training losses are summarized (verdict "no validation").
    """
    if not history:
        return {"verdict": "no history"}
    E = len(history)
    out = {"epochs": E}
    for k in ("total", "rec", "sup", "sec"):
        out[f"run_{k}_final"] = history[-1][f"run_{k}"]
    if "val_total" not in history[0]:
        out["verdict"] = "no validation"
        return out

    val, train = _col(history, "val_total"), _col(history, "train_total")
    best = int(np.argmin(val))
    q = max(0, int(round(0.75 * E)) - 1)                   # epoch index at 75% of training
    out.update({
        "best_epoch": best + 1,
        "val_best": val[best],
        "val_final": val[-1],
        "train_final": train[-1],
        "rise_after_best": val[-1] / val[best] - 1.0,
        "last_quarter_drop": 1.0 - val[-1] / val[q],
        "gap_final": val[-1] / train[-1] - 1.0,
    })
    for k in ("rec", "sup", "sec"):
        out[f"train_{k}_final"], out[f"val_{k}_final"] = history[-1][f"train_{k}"], history[-1][f"val_{k}"]

    verdicts = []
    if out["rise_after_best"] > OVERFIT_RISE:
        verdicts.append("overfitting")
    if out["gap_final"] > LARGE_GAP:
        verdicts.append("large gap")
    if out["last_quarter_drop"] > UNDERFIT_DROP and out["gap_final"] < UNDERFIT_GAP:
        verdicts.append("underfitting?")
    out["verdict"] = ", ".join(verdicts) or "ok"
    return out


def format_diagnosis(d: dict) -> str:
    if d["verdict"] == "no history":
        return d["verdict"]
    run = (f"running train loss (final): total {d['run_total_final']:.4f} | rec {d['run_rec_final']:.4f} "
           f"| sup {d['run_sup_final']:.4f} | sec {d['run_sec_final']:.4f}")
    if d["verdict"] == "no validation":
        return run + "  [no validation set: rerun with --val-frac to diagnose]"
    return (f"verdict: {d['verdict']:<14} val total {d['val_final']:.4f} (best {d['val_best']:.4f} @ epoch "
            f"{d['best_epoch']}/{d['epochs']}, +{100 * d['rise_after_best']:.1f}% since) | train {d['train_final']:.4f} "
            f"(gap {100 * d['gap_final']:+.1f}%) | last-quarter val drop {100 * d['last_quarter_drop']:.1f}%\n"
            f"    train/val  rec {d['train_rec_final']:.4f}/{d['val_rec_final']:.4f}  "
            f"sup {d['train_sup_final']:.4f}/{d['val_sup_final']:.4f}  "
            f"sec {d['train_sec_final']:.4f}/{d['val_sec_final']:.4f}")


def plot_history(history, path, title: str = "") -> Path:
    """Writes a 2x2 PNG: total, reconstruction, supervised and secant loss per epoch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = _col(history, "epoch")
    has_val = "val_total" in history[0]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, k, name in zip(axes.flat, ("total", "rec", "sup", "sec"),
                           ("Total (weighted)", "Reconstruction L_rec", "Supervised probe L_sup", "Secant L_sec")):
        if has_val:
            ax.plot(epochs, _col(history, f"train_{k}"), label="train (end of epoch)")
            ax.plot(epochs, _col(history, f"val_{k}"), label="validation")
            ax.plot(epochs, _col(history, f"run_{k}"), label="train (running)", alpha=0.4, linestyle=":")
        else:
            ax.plot(epochs, _col(history, f"run_{k}"), label="train (running)")
        ax.set_title(name)
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    axes[0, 0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description="Summarize / plot encoder training histories.")
    ap.add_argument("paths", nargs="+", help=".history.csv files or encoder checkpoints (.pt)")
    ap.add_argument("--plot", action="store_true", help="write <name>.history.png next to each input (needs matplotlib)")
    args = ap.parse_args()
    for p in args.paths:
        history = load_history(p)
        print(f"{p}\n    {format_diagnosis(diagnose(history))}")
        if args.plot and history:
            png = Path(p).with_suffix(".png" if p.endswith(".history.csv") else ".history.png")
            print(f"    plot -> {plot_history(history, png, title=Path(p).name)}")


if __name__ == "__main__":
    main()
