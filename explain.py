"""
LS-DFFE explanation case study (paper Sec. 4.5): what a prediction's rule trace looks like in real units.

Uses a trained regime-A encoder (Step 1) and its case base, predicts the held-out test split with
explanations, and writes a Markdown report with:
  1. rule-concentration statistics over the rule-based test queries (how much of each prediction the top
     rules carry); queries whose encoding exactly matches a stored case are reported separately,
  2. how reliability rho relates to the actual error,
  3. two worked examples (a high- and a low-reliability query): every active rule with the real
     case ids, their targets in original units, and the input features in which the query differs
     most from its strongest anchor case.

Usage:
  python explain.py                                   # superconductivity, seed 0
  python explain.py --seed 2 --query-id 1234          # explain one specific test row
"""
import argparse
import re
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from benchmark_utils import case_info, load_rows
from main import DEFAULT_CKPT_DIR, DEFAULT_SPECS, get_lsdffe, make_splits


def lsdffe_kwargs():
    return next(kw for _, kind, kw in DEFAULT_SPECS if kind == "lsdffe")


def rules_to_reach(shares, frac):
    return int(np.searchsorted(np.cumsum(shares), frac - 1e-9) + 1)


def concentration_stats(explanations):
    shares = [np.array([r["share"] for r in rules]) for rules in explanations]
    top = lambda k: np.mean([s[:k].sum() for s in shares])
    n80 = np.array([rules_to_reach(s, 0.8) for s in shares])
    n_cases = np.mean([len({r["anchor_id"] for r in rules} | {r.get("direction_id", r["anchor_id"]) for r in rules})
                       for rules in explanations])
    n_anchors = np.mean([len({r["anchor_id"] for r in rules}) for rules in explanations])
    interp = np.mean([r["mode"] == "interpolation" for rules in explanations for r in rules])
    anchor_top = []
    for rules in explanations:
        g = {}
        for r in rules:
            g[r["anchor_id"]] = g.get(r["anchor_id"], 0.0) + r["share"]
        anchor_top.append(sorted(g.values(), reverse=True))
    a_top = lambda k: np.mean([sum(v[:k]) for v in anchor_top])
    return {"n_rules": np.mean([len(s) for s in shares]), "top1": top(1), "top3": top(3), "top5": top(5),
            "n80_median": float(np.median(n80)), "n80_mean": float(n80.mean()), "n_cases": n_cases,
            "n_anchors": n_anchors, "interp": interp,
            "a_top1": a_top(1), "a_top3": a_top(3)}


def fmt(v, d=2):
    return f"{v:.{d}f}"


def describe_case(ds, case_id, max_len=40):
    """'#id' plus provenance: chemical formula(s) when known, and how many original records were merged."""
    info = case_info(ds, [case_id])
    parts = []
    if "material" in info:
        m = re.sub(r" \(x\d+\)$", "", str(info["material"][0])) if ";" not in str(info["material"][0]) else str(info["material"][0])
        parts.append(m if len(m) <= max_len else m[:max_len - 1] + "…")
    n = int(info["n_merged"][0])
    if n > 1:
        parts.append(f"{n} records")
    return f"#{case_id}" + (f" ({', '.join(parts)})" if parts else "")


def explain_query(q, rules, rho, y_true_raw, y_pred_raw, ctx, n_rules, n_features):
    """Markdown section for one query."""
    ds, sx, sy, feat, tname, unit = ctx["dataset"], ctx["sx"], ctx["sy"], ctx["features"], ctx["target"], ctx["unit"]
    to_raw = lambda v: float(sy.inverse_transform(np.array([[v]]))[0, 0])
    qid = int(ctx["test_ids"][q])

    # Faithfulness: the prediction is exactly the share-weighted sum of the rule consequents.
    recon = sum(r["share"] * r["candidate_y"] for r in rules)
    support = float(np.mean([r["weight"] for r in rules]))
    consensus = rho / support if support > 0 else float("nan")

    if rules[0]["mode"] == "exact_match":
        cases = ", ".join(f"{describe_case(ds, r['anchor_id'])} = {fmt(to_raw(r['anchor_y']), 1)} {unit}" for r in rules)
        return (f"**Query {describe_case(ds, qid)}** | true {tname} = {fmt(y_true_raw)} {unit} | predicted = "
                f"{fmt(y_pred_raw)} {unit} | ρ = {rho:.3f}\n\nExact match with {len(rules)} stored case(s): {cases}; "
                f"their mean target is returned without rule synthesis.\n")
    if rules[0]["mode"] == "nearest_case":
        r = rules[0]
        return (f"**Query {describe_case(ds, qid)}** | true {tname} = {fmt(y_true_raw)} {unit} | predicted = "
                f"{fmt(y_pred_raw)} {unit} | ρ = 0\n\nNo rule fires (every firing strength is 0): the target of "
                f"the nearest case {describe_case(ds, r['anchor_id'])} is returned with zero reliability.\n")

    out = [f"**Query {describe_case(ds, qid)}** | true {tname} = {fmt(y_true_raw)} {unit} | "
           f"predicted = **{fmt(y_pred_raw)} {unit}** (error {fmt(y_pred_raw - y_true_raw):s} {unit}) | "
           f"reliability ρ = **{rho:.3f}** (support S = {support:.3f}, consensus C = {consensus:.3f})", ""]

    out += [f"| Rule | Anchor case *i* ({tname}) | Direction case *j* ({tname}) | ‖z\\*−z_i‖ | μ_close | μ_par | t | Mode | "
            f"Rule output ỹ_ij | Share |",
            "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for k, r in enumerate(rules[:n_rules], 1):
        out.append(f"| {k} | #{r['anchor_id']} ({fmt(to_raw(r['anchor_y']), 1)} {unit}) | "
                   f"#{r['direction_id']} ({fmt(to_raw(r['direction_y']), 1)} {unit}) | {fmt(r['anchor_distance'], 3)} | "
                   f"{fmt(r['mu_close_query'], 3)} | {fmt(r['mu_par'], 3)} | {fmt(r['projection_t'], 2)} | {r['mode']} | "
                   f"{fmt(to_raw(r['candidate_y']), 1)} {unit} | {100 * r['share']:.1f}% |")
    rest = rules[n_rules:]
    if rest:
        rest_share = sum(r["share"] for r in rest)
        rest_out = sum(r["share"] * r["candidate_y"] for r in rest) / rest_share
        out.append(f"| {n_rules + 1}–{len(rules)} | | | | | | | | {fmt(to_raw(rest_out), 1)} {unit} (avg.) | "
                   f"{100 * rest_share:.1f}% |")
    out += ["", f"Share-weighted sum of all {len(rules)} rule outputs = {fmt(to_raw(recon))} {unit} "
                f"(= the prediction; difference {abs(to_raw(recon) - y_pred_raw):.1e} {unit}).", ""]

    # The same rules grouped by anchor case: the real cases the prediction rests on.
    groups = {}
    for r in rules:
        groups.setdefault(r["anchor_id"], []).append(r)
    out += [f"Grouped by anchor case ({len(groups)} cases):", "",
            f"| Anchor case | {tname} | μ_close | Rules | Share | Mean rule output |", "| :--- | :---: | :---: | :---: | :---: | :---: |"]
    # (anchor described with its provenance: formula and number of merged records)
    for a, rs in sorted(groups.items(), key=lambda kv: -sum(r["share"] for r in kv[1])):
        sh = sum(r["share"] for r in rs)
        out.append(f"| {describe_case(ds, a)} | {fmt(to_raw(rs[0]['anchor_y']), 1)} {unit} | {fmt(rs[0]['mu_close_query'], 3)} | {len(rs)} | "
                   f"{100 * sh:.1f}% | {fmt(to_raw(sum(r['share'] * r['candidate_y'] for r in rs) / sh), 1)} {unit} |")
    out.append("")

    # Features: where does the query differ from its strongest anchor, and what do the rule-1 cases look like?
    r1 = rules[0]
    ids = [qid, r1["anchor_id"], r1["direction_id"]]
    X_raw, _, _, _ = load_rows(ds, ids)
    Xs = sx.transform(X_raw)
    order = np.argsort(-np.abs(Xs[0] - Xs[1]))[:n_features]
    out += [f"Rule 1: query {describe_case(ds, qid)}, anchor {describe_case(ds, r1['anchor_id'])}, "
            f"direction {describe_case(ds, r1['direction_id'])}.", "",
            f"Rule 1 cases in input space: the {n_features} features where the query differs most from anchor "
            f"#{r1['anchor_id']} (difference in training-set standard deviations):", "",
            f"| Feature | Query #{qid} | Anchor #{r1['anchor_id']} | Direction #{r1['direction_id']} | "
            f"Query − anchor (sd) |", "| :--- | ---: | ---: | ---: | ---: |"]
    for f in order:
        out.append(f"| `{feat[f]}` | {X_raw[0, f]:.4g} | {X_raw[1, f]:.4g} | {X_raw[2, f]:.4g} | {Xs[0, f] - Xs[1, f]:+.2f} |")
    median_gap = np.median(np.abs(Xs[0] - Xs[1]))
    out += ["", f"Median |query − anchor| over all {len(feat)} features: {median_gap:.2f} sd.", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="LS-DFFE explanation case study.")
    ap.add_argument("--dataset", default="superconductivity")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--query-id", type=int, nargs="*", help="case ids of test queries to explain (default: one "
                                                             "high- and one low-reliability query)")
    ap.add_argument("--rules", type=int, default=5, help="rules shown per query")
    ap.add_argument("--features", type=int, default=6, help="features shown per query")
    ap.add_argument("--unit", default=None, help="target unit label (default: K for superconductivity)")
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    unit = args.unit if args.unit is not None else ("K" if args.dataset == "superconductivity" else "")
    out_path = Path(args.out or f"results/explanation_{args.dataset}.md")

    sp = make_splits(args.dataset, args.seed, verbose=False)
    (X_fit, y_fit), (X_te, y_te) = sp["A"]["fit"], sp["A"]["test"]
    model = get_lsdffe(args.dataset, args.seed, "A", X_fit, y_fit, lsdffe_kwargs(), args.ckpt_dir, "load",
                       case_ids=sp["A"]["fit_ids"])
    y_pred, rho, expl = model.predict(X_te, return_explanations=True)
    sy = sp["A"]["y_scaler"]
    y_true_raw = sy.inverse_transform(y_te.reshape(-1, 1)).ravel()
    y_pred_raw = sy.inverse_transform(y_pred.reshape(-1, 1)).ravel()
    abs_err = np.abs(y_pred_raw - y_true_raw)
    _, _, features, target = load_rows(args.dataset, [0])
    ctx = {"dataset": args.dataset, "sx": sp["A"]["x_scaler"], "sy": sy, "features": features, "target": target,
           "unit": unit, "test_ids": sp["A"]["test_ids"]}

    exact = np.array([rules[0]["mode"] == "exact_match" for rules in expl])
    st = concentration_stats([rules for rules, e in zip(expl, exact) if not e])
    rho_spear = spearmanr(rho, abs_err).statistic
    # Quintiles over rule-based queries (exact matches all have rho = 1 and would fill the top quintile).
    rho_r, err_r = rho[~exact], abs_err[~exact]
    q = np.quantile(rho_r, [0.2, 0.8])
    err_lo, err_hi = err_r[rho_r <= q[0]].mean(), err_r[rho_r >= q[1]].mean()
    rmse = np.sqrt(np.mean((y_pred_raw - y_true_raw) ** 2))

    if args.query_id:
        pos = {int(i): k for k, i in enumerate(sp["A"]["test_ids"])}
        missing = [i for i in args.query_id if i not in pos]
        if missing:
            raise SystemExit(f"row ids {missing} are not in the seed-{args.seed} test split")
        picks = [("Selected query", pos[i]) for i in args.query_id]
    else:
        # Representative rather than cherry-picked: the median-error query within the top / bottom decile of rho.
        def median_error_query(mask):
            cand = np.flatnonzero(mask)
            return int(cand[np.argsort(abs_err[cand])[len(cand) // 2]])
        # Drawn from rule-based queries (exact matches involve no rules).
        d = np.quantile(rho[~exact], [0.1, 0.9])
        picks = [("High-reliability query (top 10% of ρ, median error within it)",
                  median_error_query(~exact & (rho >= d[1]))),
                 ("Low-reliability query (bottom 10% of ρ, median error within it)",
                  median_error_query(~exact & (rho <= d[0])))]

    ci = case_info(args.dataset, sp["A"]["fit_ids"])
    lines = [f"# LS-DFFE explanation case study: {args.dataset}, seed {args.seed}", "",
             f"Regime A test split: {len(X_te)} queries, case base of {len(X_fit)} training rows "
             f"(K = {model.K}, M = {model.M}). Case ids are row indices of the curated dataset "
             f"(`benchmark_utils.load_rows` / `case_info`; formulas and merged-record counts in parentheses). "
             f"Test RMSE = {rmse:.2f} {unit}.", "",
             f"Of the {len(X_fit)} stored cases, {int((ci['n_merged'] > 1).sum())} merge several original records with "
             f"identical inputs (up to {int(ci['n_merged'].max())}); their target is the mean of those records.", "",
             "## Exact matches", "",
             f"{exact.sum()} of {len(exact)} test queries encode to exactly the same latent vector as a stored case"
             + (f"; LS-DFFE returns the mean target of the matching cases (mean |error| "
                f"{abs_err[exact].mean():.2f} {unit} vs. {abs_err[~exact].mean():.2f} {unit} for rule-based queries)."
                if exact.any() else "."), "",
             f"## Rule concentration over the {(~exact).sum()} rule-based test queries", "",
             "| Statistic | Value |", "| :--- | ---: |",
             f"| Active rules per query | {st['n_rules']:.1f} |",
             f"| Weight share of the strongest rule | {100 * st['top1']:.1f}% |",
             f"| Weight share of the top 3 rules | {100 * st['top3']:.1f}% |",
             f"| Weight share of the top 5 rules | {100 * st['top5']:.1f}% |",
             f"| Rules needed for 80% of the weight (median / mean) | {st['n80_median']:.0f} / {st['n80_mean']:.1f} |",
             f"| Distinct anchor cases per explanation | {st['n_anchors']:.1f} |",
             f"| Weight share of the strongest anchor case (all its rules) | {100 * st['a_top1']:.1f}% |",
             f"| Weight share of the top 3 anchor cases | {100 * st['a_top3']:.1f}% |",
             f"| Distinct cases (anchors + directions) per explanation | {st['n_cases']:.1f} |",
             f"| Rules in interpolation mode (0 ≤ t ≤ 1) | {100 * st['interp']:.1f}% |", "",
             "## Reliability vs. actual error", "",
             f"All test queries. Spearman correlation between ρ and |error|: {rho_spear:.3f}"
             f" (rule-based queries only: {spearmanr(rho[~exact], abs_err[~exact]).statistic:.3f}). "
             f"Among rule-based queries, mean |error| in the 20% most reliable: {err_hi:.2f} {unit}; "
             f"in the 20% least reliable: {err_lo:.2f} {unit} ({err_lo / err_hi:.1f}×).", ""]
    for title, k in picks:
        lines += [f"## {title}", "",
                  explain_query(k, expl[k], float(rho[k]), y_true_raw[k], y_pred_raw[k], ctx, args.rules, args.features)]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
