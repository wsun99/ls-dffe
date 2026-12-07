"""
Paper figures. Writes figures/<name>.svg (vector, used by the manuscript) and figures/<name>.png.

  python figures.py collect      # per-query predictions/reliabilities for Table-1 runs -> results/figure_data/
  python figures.py risk         # Figure 2: risk-coverage curves (needs `collect`)
  python figures.py reliability  # Figure 3: error by reliability quintile + rho for ID vs. OOD queries (needs `collect`)
  python figures.py schematic    # Figure 1: pipeline and the geometry of one rule
  python figures.py epochs       # Figure B1: validation RMSE vs. training epochs (needs epoch_sweep.py)
  python figures.py all          # everything above (collect only if its data is missing)

`collect` reruns Step 2 of Table 1 (encoders are loaded from checkpoints; baselines are refitted with the
same seeds) and checks that its AURC values reproduce results/table1_raw.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

FIG_DIR = Path("figures")
DATA_DIR = Path("results/figure_data")
SEEDS = [0, 1, 2, 3, 4]
DATASETS = ["friedman_50d", "superconductivity", "ct_slice"]
DATASET_TITLES = {"friedman_50d": "Friedman-50D", "superconductivity": "Superconductivity", "ct_slice": "CT Slice"}

# Validated categorical palette (fixed order). Text is never drawn in series colours.
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "magenta": "#e87ba4"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
MODEL_STYLE = {   # model -> (colour, linestyle, linewidth); line styles keep series apart in grayscale print
    "LS-DFFE (Ours)": (C["blue"], "-", 2.4),
    "kNN Regressor": (C["orange"], (0, (1.2, 1.6)), 1.6),
    "HistGradientBoosting": (C["aqua"], (0, (5, 2)), 1.6),
    "MC-Dropout MLP": (C["yellow"], (0, (6, 2, 1.5, 2)), 1.8),
    "Gaussian Process": (C["magenta"], (0, (2.5, 2)), 1.8),
}
DATASET_COLORS = {"friedman_50d": C["blue"], "superconductivity": C["orange"], "ct_slice": C["aqua"]}


def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.8,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "svg.fonttype": "path", "figure.facecolor": "white", "axes.facecolor": "white",
    })
    return plt


def _save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight",
                    pad_inches=0.04)
    print(f"wrote {FIG_DIR / name}.svg / .png")


# ---------------------------------------------------------------------------------------------
# Data collection (Table-1 runs, per query)
# ---------------------------------------------------------------------------------------------
def collect(datasets=DATASETS, seeds=SEEDS):
    from benchmark_utils import compute_aurc
    from main import DEFAULT_SPECS, build_model, fit_model, get_lsdffe, make_splits, predict_with_reliability

    reference = {}
    with open("results/table1_raw.csv", newline="") as f:
        for r in csv.DictReader(f):
            reference[(r["Dataset"], int(r["Seed"]), r["Model"])] = float(r["AURC"])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    worst = 0.0
    for ds in datasets:
        for seed in seeds:
            sp = make_splits(ds, seed, verbose=False)
            X_te, y_te = sp["A"]["test"]
            out = {"y": y_te, "sigma_ref": sp["sigma_ref"], "y_scale": sp["A"]["y_scaler"].scale_[0]}
            # Same order of operations as main.run_benchmark, so MC-Dropout draws the same random numbers.
            for label, kind, kwargs in DEFAULT_SPECS:
                X_fit, y_fit = sp["A"]["fit"]
                if kind == "lsdffe":
                    model = get_lsdffe(ds, seed, "A", X_fit, y_fit, kwargs, encoder_mode="load",
                                       case_ids=sp["A"]["fit_ids"])
                    pred, rel, expl = model.predict(X_te, return_explanations=True)
                    out["lsdffe_exact"] = np.array([e[0]["mode"] == "exact_match" for e in expl])
                    model_c = get_lsdffe(ds, seed, "C", *sp["C"]["fit"], kwargs, encoder_mode="load",
                                         case_ids=sp["C"]["fit_ids"])
                    out["lsdffe_rho_in"] = model_c.predict(sp["C"]["in"])[1]
                    out["lsdffe_rho_out"] = model_c.predict(sp["C"]["out"])[1]
                else:
                    model = fit_model(kind, build_model(kind, sp["D"], seed, **kwargs), X_fit, y_fit, ds)
                    pred, rel = predict_with_reliability(kind, model, X_te)
                out[f"pred::{label}"], out[f"rel::{label}"] = np.asarray(pred), np.asarray(rel)

                # Reproduction check against Table 1 (AURC normalized by sigma_ref^2, in raw target units).
                s = out["y_scale"]
                aurc = compute_aurc(y_te * s, np.asarray(pred) * s, np.asarray(rel)) / sp["sigma_ref"] ** 2
                ref = reference[(ds, seed, label)]
                worst = max(worst, abs(aurc - ref) / max(abs(ref), 1e-12))
                print(f"[{ds} seed={seed}] {label:<22} AURC {aurc:.6f} (Table 1: {ref:.6f})", flush=True)
            np.savez_compressed(DATA_DIR / f"{ds}_seed{seed}.npz", **out)
    print(f"largest relative AURC deviation from Table 1: {worst:.2e}")
    if worst > 1e-3:
        sys.exit("collected data does not reproduce Table 1; figures would not match the paper")


def _load(ds, seed):
    path = DATA_DIR / f"{ds}_seed{seed}.npz"
    if not path.exists():
        sys.exit(f"missing {path}; run `python figures.py collect` first")
    return np.load(path)


def _risk_curve(err2, rel, grid):
    """Selective risk (mean squared error of the most reliable fraction), exactly as compute_aurc orders it."""
    order = np.argsort(rel)[::-1]
    cum = np.cumsum(err2[order]) / np.arange(1, len(err2) + 1)
    cov = np.arange(1, len(err2) + 1) / len(err2)
    return np.interp(grid, cov, cum)


# ---------------------------------------------------------------------------------------------
# Figure 2: risk-coverage
# ---------------------------------------------------------------------------------------------
def fig_risk():
    plt = _setup_matplotlib()
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    grid = np.linspace(0.02, 1.0, 197)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, ds in zip(axes, DATASETS):
        curves = {}
        for seed in SEEDS:
            d = _load(ds, seed)
            for m in MODEL_STYLE:
                err2 = ((d[f"pred::{m}"] - d["y"]) * d["y_scale"] / d["sigma_ref"]) ** 2
                curves.setdefault(m, []).append(_risk_curve(err2, d[f"rel::{m}"], grid))
        for m, (col, ls, lw) in MODEL_STYLE.items():
            ax.plot(grid * 100, np.mean(curves[m], axis=0), color=col, linestyle=ls, linewidth=lw,
                    label=m.replace(" (Ours)", ""), zorder=3 if m.startswith("LS") else 2,
                    solid_capstyle="round", dash_capstyle="round")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(0, 100)
        ax.set_title(DATASET_TITLES[ds])
        ax.set_xlabel("coverage (%)")
    axes[0].set_ylabel("selective risk (MSE / $\\sigma_{ref}^2$)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.07),
               handlelength=3.2)
    fig.tight_layout(w_pad=1.2)
    _save(fig, "fig2_risk_coverage")


# ---------------------------------------------------------------------------------------------
# Figure 3: reliability vs. error, and rho for ID vs. OOD queries
# ---------------------------------------------------------------------------------------------
def fig_reliability():
    plt = _setup_matplotlib()
    from sklearn.metrics import roc_auc_score
    from matplotlib.ticker import NullFormatter

    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.95, wspace=0.12)
    ax_a = fig.add_subplot(gs[0, :])

    # (a) mean |error| per rho quintile, relative to the dataset's mean |error|; rule-based queries only
    # (exact matches have no rules; none occur in the benchmark test splits, but they are excluded if present).
    width, gap = 0.26, 0.02
    for k, ds in enumerate(DATASETS):
        per_seed = []
        for seed in SEEDS:
            d = _load(ds, seed)
            keep = ~d["lsdffe_exact"]
            m = "LS-DFFE (Ours)"
            err, rho = np.abs(d[f"pred::{m}"] - d["y"])[keep], d[f"rel::{m}"][keep]
            edges = np.quantile(rho, [0.2, 0.4, 0.6, 0.8])
            q = np.searchsorted(edges, rho, side="right")           # 0 = least reliable fifth
            per_seed.append([err[q == i].mean() / err.mean() for i in range(5)])
        per_seed = np.array(per_seed)
        mean, sd = per_seed.mean(0), per_seed.std(0, ddof=1)
        x = np.arange(5) + (k - 1) * (width + gap)
        ax_a.bar(x, mean, width, color=DATASET_COLORS[ds], label=DATASET_TITLES[ds], zorder=2)
        ax_a.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.8, zorder=3)
        ratio = per_seed[:, 0] / per_seed[:, 4]
        print(f"{ds}: least/most reliable fifth error ratio {ratio.mean():.2f} "
              f"(range {ratio.min():.2f}-{ratio.max():.2f})")
    ax_a.axhline(1.0, color=MUTED, linewidth=0.8, zorder=1)
    ax_a.set_xticks(range(5), ["1\nleast reliable", "2", "3", "4", "5\nmost reliable"])
    ax_a.set_xlabel("quintile of reliability $\\rho$")
    ax_a.set_ylabel("mean |error| / dataset mean")
    ax_a.set_title("(a) LS-DFFE error by reliability quintile (in-distribution test queries)", loc="left")
    ax_a.legend(frameon=False, ncol=3, loc="upper right")
    ax_a.grid(axis="x", visible=False)

    # (b) distribution of rho for held-out in-distribution queries vs. the held-out cluster (regime C).
    hist_axes = []
    for j, ds in enumerate(DATASETS):
        ax = fig.add_subplot(gs[1, j])
        r_in = np.concatenate([_load(ds, s)["lsdffe_rho_in"] for s in SEEDS])
        r_out = np.concatenate([_load(ds, s)["lsdffe_rho_out"] for s in SEEDS])
        auc = np.mean([roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
                       for a, b in ((_load(ds, s)["lsdffe_rho_in"], _load(ds, s)["lsdffe_rho_out"]) for s in SEEDS)])
        # Equal-width bins in log10(rho); bar height = share of queries. The 0.5% lowest values are pooled
        # into the first bin so a few near-zero scores do not stretch the axis.
        both = np.r_[r_in, r_out]
        lo, hi = np.log10(np.quantile(both, 0.005)), np.log10(both.max())
        bins = np.logspace(lo, hi, 31)
        for r, col, ls, lab in ((r_in, C["blue"], "-", "in-distribution queries"),
                                (r_out, C["orange"], (0, (3, 1.5)), "held-out feature cluster")):
            rc, wts = np.clip(r, bins[0], bins[-1]), np.full(len(r), 100.0 / len(r))
            ax.hist(rc, bins=bins, weights=wts, histtype="stepfilled", color=col, alpha=0.28, zorder=2)
            ax.hist(rc, bins=bins, weights=wts, histtype="step", color=col, linewidth=1.4, linestyle=ls,
                    label=lab, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{DATASET_TITLES[ds]}  (AUROC {auc:.2f})", fontsize=8.5)
        ax.set_xlabel("reliability $\\rho$ (log scale)")
        if j == 0:
            ax.set_ylabel("share of queries (%)")
            ax.text(0.0, 1.42, "(b) $\\rho$ of in-distribution queries vs. the held-out feature cluster (regime C)",
                    transform=ax.transAxes, fontsize=9.5, color=INK)
        else:
            ax.set_yticklabels([])
        ax.set_ylim(0, None)
        hist_axes.append(ax)
    ymax = max(a.get_ylim()[1] for a in hist_axes)
    for a in hist_axes:
        a.set_ylim(0, ymax)
    handles, labels = hist_axes[0].get_legend_handles_labels()
    hist_axes[0].legend(handles, labels, frameon=False, ncol=2, fontsize=7.6,
                        loc="lower left", bbox_to_anchor=(0.0, 1.13))
    _save(fig, "fig3_reliability")


# ---------------------------------------------------------------------------------------------
# Figure 1: schematic
# ---------------------------------------------------------------------------------------------
def fig_schematic():
    plt = _setup_matplotlib()
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Arc

    fig = plt.figure(figsize=(7.2, 5.3))
    ax = fig.add_axes([0, 0.50, 1, 0.50])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")
    ax.text(0.5, 41.8, "(a) LS-DFFE pipeline", fontsize=9.5, va="top")

    def box(x, y, w, h, title, body, fill="#f4f3f0", edge=MUTED):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                    facecolor=fill, edgecolor=edge, linewidth=0.9))
        ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=8.2, fontweight="bold")
        body_top = y + h - (7.0 if "\n" in title else 5.0)
        ax.text(x + w / 2, body_top, body, ha="center", va="top", fontsize=7.0, color=INK2, linespacing=1.3)

    def arrow(x0, y0, x1, y1, label=None, dy=1.2):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                     color=INK2, linewidth=1.0))
        if label:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha="center", va="bottom", fontsize=7.0, color=INK2)

    # Step 1 (offline) band and Step 2 (per query) band
    ax.text(1, 35.3, "Step 1 · offline", fontsize=7.2, color=MUTED, fontweight="bold")
    ax.text(1, 15.6, "Step 2 · per query", fontsize=7.2, color=MUTED, fontweight="bold")
    box(1, 20, 17, 13, "Training data", "$(\\mathbf{x}_i, y_i)$\n$D$ = 50 – 384")
    box(24, 20, 22, 13, "Secant-consistent\nencoder $f_\\theta$",
        "$\\lambda_{rec}L_{rec}+\\lambda_{sup}L_{sup}+\\lambda_{sec}L_{sec}$")
    box(52, 20, 21, 13, "Latent case base", "$\\mathbf{z}_i = f_\\theta(\\mathbf{x}_i)$, $y_i$\n$d$ = 20 – 32\nHNSW index")
    arrow(18.6, 26.5, 23.4, 26.5)
    arrow(46.6, 26.5, 51.4, 26.5)

    box(1, 0.5, 17, 13, "Query", "$\\mathbf{x}^*$")
    box(24, 0.5, 22, 13, "Encode + retrieve", "$\\mathbf{z}^* = f_\\theta(\\mathbf{x}^*)$\n$K$ nearest cases\n$O(\\log N)$")
    box(52, 0.5, 21, 13, "Rule synthesis", "$K(K{-}1)$ candidate rules\n$w_{ij}=\\mu^*_{close}(i)\\,\\mu_{par}(i,j)$\nkeep top $M$")
    box(79, 0.5, 20, 32.5, "Output", "", fill="#eef4fc", edge=C["blue"])
    ax.text(89, 23.5, "$\\hat{y}^* = \\dfrac{\\sum w_{ij}\\,\\tilde{y}^*_{ij}}{\\sum w_{ij}}$", ha="center", fontsize=8.6)
    ax.text(89, 14.5, "$\\rho = S(\\mathbf{x}^*)\\cdot C(\\mathbf{x}^*)$\nreliability", ha="center", fontsize=7.6,
            color=INK2, linespacing=1.4)
    ax.text(89, 6.0, "rule trace:\nanchor / direction\ncase ids", ha="center", fontsize=7.0, color=INK2,
            linespacing=1.35)
    arrow(18.6, 7, 23.4, 7)
    arrow(46.6, 7, 51.4, 7)
    arrow(73.6, 7, 78.4, 7)
    arrow(35, 19.4, 35, 14.1)
    ax.text(36.0, 16.2, "$f_\\theta$", fontsize=7.5, color=INK2)
    arrow(62.5, 19.4, 62.5, 14.1)

    # (b) geometry of one rule
    ax2 = fig.add_axes([0.02, 0.0, 0.62, 0.47])
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_xlim(-1.2, 7.0)
    ax2.set_ylim(-1.0, 2.9)
    ax2.text(-1.15, 2.85, "(b) Geometry of one rule in latent space", fontsize=9.5, va="top")
    zi, zj, zs = np.array([0.0, 0.0]), np.array([4.0, 1.0]), np.array([2.6, 1.75])
    v = zj - zi
    t = np.dot(zs - zi, v) / np.dot(v, v)
    foot = zi + t * v
    ext = zi + 1.45 * v
    ax2.plot(*np.c_[zi, ext], color=MUTED, linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
    ax2.add_patch(FancyArrowPatch(tuple(zi), tuple(zj), arrowstyle="-|>", mutation_scale=11, color=C["blue"],
                                  linewidth=1.8, shrinkA=4, shrinkB=5, zorder=3))
    ax2.add_patch(FancyArrowPatch(tuple(zi), tuple(zs), arrowstyle="-|>", mutation_scale=11, color=C["orange"],
                                  linewidth=1.6, shrinkA=4, shrinkB=5, zorder=3))
    ax2.plot(*np.c_[zs, foot], color=INK2, linewidth=0.8, linestyle=(0, (1.5, 1.5)), zorder=2)
    ang_v, ang_s = np.degrees(np.arctan2(v[1], v[0])), np.degrees(np.arctan2(*(zs - zi)[::-1]))
    ax2.add_patch(Arc(tuple(zi), 1.5, 1.5, theta1=ang_v, theta2=ang_s, color=INK2, linewidth=0.9))
    ax2.text(0.95, 0.5, "$\\theta$", fontsize=8.5, color=INK2)
    for p, name, off, col in ((zi, "$\\mathbf{z}_{(i)}$  anchor, $y_{(i)}$", (-0.2, -0.55), INK),
                              (zj, "$\\mathbf{z}_{(j)}$  direction, $y_{(j)}$", (0.15, -0.6), INK),
                              (zs, "$\\mathbf{z}^*$  query", (-0.55, 0.3), INK)):
        ax2.plot(*p, "o", markersize=6.5, color="white", markeredgecolor=INK, markeredgewidth=1.3, zorder=4)
        ax2.text(p[0] + off[0], p[1] + off[1], name, fontsize=8.0, color=col)
    ax2.plot(*foot, "o", markersize=4, color=INK2, zorder=4)
    ax2.text(foot[0] - 0.35, foot[1] - 0.85, "projection,\nposition $t$", fontsize=7.0, color=INK2)
    ax2.text(3.35, 1.2, "$\\mathbf{v}_{ij}$", fontsize=8.5, color=INK)
    ax2.text(0.85, 1.2, "$\\mathbf{v}_i^*$", fontsize=8.5, color=INK)
    ax2.text(-1.1, -0.95, "interpolation: $0 \\leq t \\leq 1$     extrapolation: $t<0$ or $t>1$ (dashed line)",
             fontsize=7.0, color=INK2)

    ax3 = fig.add_axes([0.64, 0.0, 0.36, 0.47])
    ax3.axis("off")
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    lines = [
        ("closeness of query to anchor", "$\\mu^*_{close}(i) = \\exp(-b\\,\\|\\mathbf{v}_i^*\\| / \\bar{d}_K)$"),
        ("parallelism of $\\mathbf{v}_i^*$ and $\\mathbf{v}_{ij}$", "$\\mu_{par}(i,j) = \\exp(-a\\,(1-|\\cos\\theta|))$"),
        ("projection along the secant", "$t = \\mathbf{v}_i^*\\cdot\\mathbf{v}_{ij} / \\|\\mathbf{v}_{ij}\\|^2$"),
        ("rule consequent", "$\\tilde{y}^*_{ij} = y_{(i)} + t\\,(y_{(j)} - y_{(i)})$"),
        ("firing strength", "$w_{ij} = \\mu^*_{close}(i)\\,\\mu_{par}(i,j)$"),
    ]
    y = 0.90
    for label, eq in lines:
        ax3.text(0.0, y, label, fontsize=7.2, color=INK2)
        ax3.text(0.0, y - 0.075, eq, fontsize=8.2, color=INK)
        y -= 0.19
    _save(fig, "fig1_schematic")


# ---------------------------------------------------------------------------------------------
# Figure B1: epoch sensitivity
# ---------------------------------------------------------------------------------------------
def fig_epochs(path="results/epoch_sweep_raw.csv"):
    plt = _setup_matplotlib()
    if not Path(path).exists():
        sys.exit(f"missing {path}; run `python epoch_sweep.py` first")
    from main import DATASET_ENCODER_DEFAULTS, MCDROPOUT_EPOCHS, NN_EPOCHS
    rows = list(csv.DictReader(open(path, newline="")))
    used = {"LS-DFFE": {ds: DATASET_ENCODER_DEFAULTS.get(ds, {}).get("epochs", NN_EPOCHS) for ds in DATASETS},
            "MC-Dropout MLP": {ds: MCDROPOUT_EPOCHS.get(ds, NN_EPOCHS) for ds in DATASETS}}
    styles = {"LS-DFFE": (C["blue"], "-", "o"), "MC-Dropout MLP": (C["orange"], (0, (4, 2)), "s")}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, ds in zip(axes, DATASETS):
        for model, (col, ls, mk) in styles.items():
            sel = [r for r in rows if r["dataset"] == ds and r["model"] == model]
            eps = sorted({int(r["epochs"]) for r in sel})
            vals = [np.array([float(r["val_rmse"]) for r in sel if int(r["epochs"]) == e]) for e in eps]
            mean, sd = np.array([v.mean() for v in vals]), np.array([v.std(ddof=1) for v in vals])
            ax.fill_between(eps, mean - sd, mean + sd, color=col, alpha=0.15, linewidth=0)
            ax.plot(eps, mean, color=col, linestyle=ls, linewidth=2, marker=mk, markersize=4.5,
                    markeredgecolor="white", markeredgewidth=0.8, label=model)
            k = eps.index(used[model][ds])                       # setting used in Table 1: ringed
            ax.plot(eps[k], mean[k], marker="o", markersize=11, markerfacecolor="none",
                    markeredgecolor=INK, markeredgewidth=1.1, zorder=5)
        ax.set_xscale("log")
        ax.set_xticks([20, 45, 80, 150, 250], ["20", "45", "80", "150", "250"])
        ax.minorticks_off()
        ax.set_title(DATASET_TITLES[ds])
        ax.set_xlabel("training epochs")
    axes[0].set_ylabel("validation RMSE (standardized $y$)")
    from matplotlib.lines import Line2D
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", markersize=9, markerfacecolor="none", markeredgecolor=INK,
                          markeredgewidth=1.1, linestyle="none"))
    labels.append("used in Table 1 (best on validation)")
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=1.2)
    _save(fig, "figB1_epochs")


def fig_dims(path="results/dim_sweep_raw.csv"):
    """Figure 4: ID RMSE and OOD AUROC against the input dimension D (dim_sweep.py)."""
    plt = _setup_matplotlib()
    if not Path(path).exists():
        sys.exit(f"missing {path}; run `python dim_sweep.py` first")
    rows = list(csv.DictReader(open(path, newline="")))
    panels = [("projected", "ID RMSE", "Projected: ID RMSE"), ("projected", "OOD AUROC", "Projected: OOD AUROC"),
              ("distractors", "ID RMSE", "Distractors: ID RMSE"), ("distractors", "OOD AUROC", "Distractors: OOD AUROC")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))
    for ax, (emb, metric, title) in zip(axes.ravel(), panels):
        for model, (col, ls, lw) in MODEL_STYLE.items():
            sel = [r for r in rows if r["embedding"] == emb and r["model"] == model]
            dims = sorted({int(r["D"]) for r in sel})
            vals = [np.array([float(r[metric]) for r in sel if int(r["D"]) == d]) for d in dims]
            mean = np.array([v.mean() for v in vals])
            sd = np.array([v.std(ddof=1) if len(v) > 1 else 0.0 for v in vals])
            if metric == "OOD AUROC" and np.allclose(mean, 0.5):
                continue                                       # constant-score baselines: 0.5 by construction
            ax.fill_between(dims, mean - sd, mean + sd, color=col, alpha=0.13, linewidth=0)
            ax.plot(dims, mean, color=col, linestyle=ls, linewidth=lw, marker="o", markersize=3.5,
                    markeredgecolor="white", markeredgewidth=0.6, label=model)
        ax.set_xscale("log")
        if metric == "ID RMSE":
            ax.set_yscale("log")
            ax.set_ylabel("ID RMSE / $\\sigma_{y}$")
        else:
            ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)))
            ax.set_ylabel("OOD AUROC")
        ticks = [10, 20, 50, 100, 200, 500]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_title(title)
        ax.set_xlabel("input dimension $D$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(h_pad=1.4, w_pad=1.4)
    _save(fig, "fig4_dimension")


def main():
    ap = argparse.ArgumentParser(description="Paper figures.")
    ap.add_argument("what", choices=["collect", "risk", "reliability", "schematic", "epochs", "dims", "all"])
    args = ap.parse_args()
    if args.what == "collect" or (args.what == "all" and not any(DATA_DIR.glob("*.npz"))):
        collect()
    if args.what in ("risk", "all"):
        fig_risk()
    if args.what in ("reliability", "all"):
        fig_reliability()
    if args.what in ("schematic", "all"):
        fig_schematic()
    if args.what in ("epochs", "all"):
        fig_epochs()
    if args.what in ("dims", "all"):
        fig_dims()


if __name__ == "__main__":
    main()
