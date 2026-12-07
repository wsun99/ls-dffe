# LS-DFFE

[![Paper DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24789298.svg)](https://doi.org/10.5281/zenodo.24789298) [![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24804704.svg)](https://doi.org/10.5281/zenodo.24804704)

Reference implementation and benchmark suite for the paper *Latent-Space Dynamic Fuzzy Function Estimation: Interpretable, Reliability-Aware Case-Based Regression in High Dimensions* (W. Sun, preprint on Zenodo, DOI [10.5281/zenodo.24789298](https://doi.org/10.5281/zenodo.24789298); see `LS_DFFE_Manuscript.pdf`).

LS-DFFE predicts a continuous target by
1. encoding inputs into a low-dimensional latent space with a secant-consistent encoder (paper §3.2),
2. retrieving the K nearest stored cases from an HNSW index (§3.3),
3. synthesizing `IF z* is close to z_i AND (z* − z_i) is parallel to (z_j − z_i) THEN y ≈ ỹ_ij` rules on the fly and defuzzifying them (§3.4),
4. returning a geometric reliability score ρ(x*) ∈ [0, 1] and an auditable rule trace (§3.5).

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
source .venv/bin/activate
```

`faiss-cpu` is optional; without it the index falls back to scikit-learn `NearestNeighbors` (exact search, slower).

### Datasets

| Name | N (raw) | N (curated) | D | Source |
|---|---|---|---|---|
| `friedman_50d` | 4,000 | 4,000 | 50 | synthetic: `make_friedman1` projected 10 → 50 dims |
| `superconductivity` | 21,263 | 15,164 | 81 | OpenML 43174 (= UCI 464); formulas from UCI `unique_m.csv` |
| `ct_slice` | 53,500 | 53,436 | 384 | OpenML 46300 |

Datasets are downloaded/generated automatically on first use and cached as `.npz` files in `data/`. To fetch them all up front:

```bash
python benchmark_utils.py
```

**Curation.** Every method is trained and evaluated on the *curated* data: rows with identical feature vectors are merged into one row whose target is the mean of the group (`curate_duplicates`, cached as `data/<name>_curated.npz`). This matters for superconductivity, whose features are computed from the chemical composition: repeated measurements of the same material give identical inputs with different critical temperatures (YBa₂Cu₃O₇ appears 110 times, with Tc from 30 to 130 K). Left in, such duplicates make the target ambiguous and leak between train and test splits. CT Slice has 64 duplicate pairs; Friedman-50D has none and is unchanged.

The curated real datasets are then subsampled to N = 8,000 with a fixed seed, so every run uses the same cases. `benchmark_utils.case_info(name, ids)` returns each case's provenance: number of merged records, target spread among them, first original row and, for superconductivity, its chemical formula(s).

## The two-step workflow

Almost all of LS-DFFE's cost is training the encoder; inference only encodes, builds the index, and evaluates rules. The two are therefore separate steps that can be run independently:

```
            Step 1: train_encoder.py                     Step 2: main.py / ablation.py
  data ──► split ──► train encoder ──► checkpoint ──► load ──► HNSW index ──► fuzzy rules ──► ŷ, ρ, rule trace
                     (minutes)        (.pt file)              (seconds)
```

| | Step 1: encoder | Step 2: inference |
|---|---|---|
| Code | `encode.py` | `ls_dffe.py` |
| Script | `train_encoder.py` | `main.py`, `ablation.py` |
| Hyperparameters | `latent_dim`, `hidden_dim`, `lambda_rec`, `lambda_sup`, `lambda_sec`, `k_local`, `epochs`, `batch_size`, `lr`, `weight_decay`, `seed` (all in `EncoderConfig`) | `k_neighbors` (K), `m_active_rules` (M), `a_parallel` (a), `b_close_query` (b), `b_close_nbr`, `gamma_consensus` (γ), `normalize_latent`, `hnsw_m`, `hnsw_ef` |
| Changing them | needs retraining | no retraining |

So you can retune the fuzzy rule base as often as you like against a fixed set of trained encoders.

### Step 1: train and save encoders

```bash
python train_encoder.py                                  # default encoder, all datasets, seeds 0–4, regimes A/B/C
python train_encoder.py --datasets ct_slice --seeds 0    # a subset
python train_encoder.py --ablation                       # also the encoder variants used by ablation.py
python train_encoder.py --force                          # retrain even if checkpoints already exist
```

Each benchmark regime trains on different data, so one encoder is trained per **(dataset, seed, regime, encoder config)**. Existing checkpoints are skipped unless `--force` is given.

Training epochs of the neural models are chosen per dataset by validation RMSE (`python epoch_sweep.py`, never the test split): the LS-DFFE encoder uses 250 on friedman_50d and 45 elsewhere (`DATASET_ENCODER_DEFAULTS` in `main.py`), and the MC-Dropout baseline uses 250 everywhere (`MCDROPOUT_EPOCHS`).

### Encoder training history: is the configuration under- or overfitting?

Every trained encoder records its per-epoch losses (total and the three terms `L_rec`, `L_sup`, `L_sec`, as running mini-batch means, plus the learning rate). The history is stored in the checkpoint under `"history"` and written next to it as `<checkpoint>.history.csv`. Logging does not change the trained weights.

Those are training losses only. To judge fit, run a **diagnostic**: it holds out a fraction of each regime's fit data as a validation set and logs comparable end-of-epoch train and validation losses:

```bash
python train_encoder.py --val-frac 0.2 --datasets ct_slice --seeds 0 --regimes A
python train_encoder.py --val-frac 0.2 --datasets ct_slice --seeds 0 --regimes A --set epochs=150 hidden_dim=64
python encoder_history.py diagnostics/encoder/ct_slice/seed0/*.csv --plot     # re-summarize / plot later
```

Diagnostic runs never write or overwrite the checkpoints used by Step 2. They write `diagnostics/encoder/<dataset>/seed<seed>/<regime>-<config-hash>.history.csv` (and `<regime>-<config-hash>.history.png` loss curves with `--plot`; matplotlib is listed in `requirements.txt` and only needed for plotting). For each run they print:

- a heuristic verdict on the total validation loss: `overfitting` (it ended >5% above its minimum), `large gap` (val >50% above train), `underfitting?` (still falling >2% over the last quarter while val ≈ train), or `ok`;
- final train/val values of each loss term;
- the LS-DFFE prediction RMSE on the validation set. That number is the one that matters downstream. Encoder losses are only a proxy, and a lower validation loss does not always give a lower RMSE.

`--set KEY=VALUE` overrides any `EncoderConfig` field (`latent_dim`, `hidden_dim`, `epochs`, `lr`, `weight_decay`, `batch_size`, `lambda_*`, `k_local`, ...) for the diagnostic run, so per-dataset configurations can be compared. The cosine LR schedule decays to ~0 at the last epoch, which flattens every curve there; judge the trend over the run, not only the final epochs.

### Step 2: inference and evaluation

```bash
python main.py --encoder-mode load       # Table 1: all models, all datasets, seeds 0–4
python ablation.py --encoder-mode load   # Table 2: component ablation on superconductivity
```

The controlled input-dimension study (paper Sec. 4.6, Figure 4, Appendix D) trains its encoders in memory and needs no checkpoints: `python dim_sweep.py` (one fixed Friedman #1 problem embedded in D = 10…500 dimensions, two embeddings, all models, seeds 0–4; about 2–3 hours on a CPU), then `python figures.py dims`. Finished rows are skipped, so an interrupted run resumes.

`--encoder-mode` controls how LS-DFFE gets its encoder:

| Mode | Behaviour |
|---|---|
| `auto` (default) | load the checkpoint if it exists, otherwise train it and save it |
| `load` | Step 2 only: never trains, and fails with a clear error if a checkpoint is missing |
| `train` | always retrain and overwrite checkpoints |

Common options for both scripts: `--datasets`, `--seeds`, `--out-dir` (default `results/`), `--ckpt-dir` (default `checkpoints/`). The baselines (kNN, HistGradientBoosting, MC-Dropout MLP, Gaussian Process) have no saved state and are refitted on every run.

### Checkpoints

```
checkpoints/<dataset>/seed<seed>/<regime>-<config-hash>.pt
```

Each file contains the encoder weights, its `EncoderConfig`, the encoded latent case base (z, y, case ids) for that regime's training data, and a fingerprint of that data. Checkpoints written before case ids existed (format 1) still load; `python train_encoder.py` attaches the ids to them without retraining.

- **Config hash**: any change to an `EncoderConfig` field produces a new file name, so encoder variants never overwrite each other. Variants that only change inference parameters (for example the dual-closeness ablation row) reuse the default encoder.
- **Data fingerprint**: Step 2 recomputes the split and refuses to load an encoder that was trained on different data.
- **Code changes are not detected.** If you change the encoder architecture or training loop in `encode.py` or `common.py`, bump `ENCODER_VERSION` in `encode.py` (old checkpoints are then rejected) or rerun with `--force`.

A full Step 1 with `--ablation` (3 datasets × 5 seeds × 3 regimes, 150 encoders) takes roughly an hour on CPU, about half of it for the 250-epoch Friedman-50D encoders, and about 110 MB of disk.

## Using LS-DFFE directly

```python
from encode import EncoderConfig, train_secant_encoder, save_encoder
from ls_dffe import LatentSpaceDFFE

# Inputs and targets must already be z-score standardized (paper §3.1).

# Step 1
cfg = EncoderConfig(input_dim=X_train.shape[1], latent_dim=20, epochs=45, seed=0)
encoder = train_secant_encoder(X_train, y_train, cfg)
save_encoder("my_encoder.pt", encoder, cfg, X_train, y_train)

# Step 2 (any later time, any process)
dffe = LatentSpaceDFFE.from_checkpoint("my_encoder.pt", k_neighbors=12, m_active_rules=15, normalize_latent=False)
y_hat, rho = dffe.predict(X_query)
y_hat, rho, rules = dffe.predict(X_query[:1], return_explanations=True)   # per-query rule audit trail

# Swap in a new case base with the same frozen encoder, without retraining
dffe.build_case_base(X_new, y_new, case_ids=new_record_keys)
```

### Explanations and case ids

Every stored case carries a **case id** next to its latent vector and target: pass `case_ids=` to `save_encoder`, `build_case_base` or `set_case_base` (default `0..n-1`). In the benchmark scripts the id is the row index in the curated dataset, kept through subsampling and splitting (`make_splits` returns `fit_ids`/`test_ids` per regime); `benchmark_utils.load_rows(dataset, ids)` returns the unstandardized rows and `case_info(dataset, ids)` their provenance (merged records, chemical formulas). In your own application, use the record's database key.

`predict(..., return_explanations=True)` returns, per query, its active rules strongest first:

| Field | Meaning |
|---|---|
| `anchor_id`, `direction_id` | case ids of the anchor *i* and direction case *j* |
| `anchor_y`, `direction_y` | their stored targets (case-base scale) |
| `anchor_distance`, `mu_close_query`, `mu_par`, `projection_t`, `mode` | the rule's geometry: closeness, parallelism, position along *i → j*, interpolation/extrapolation |
| `weight`, `share` | firing strength and its share of the total; the prediction is exactly `sum(share * candidate_y)` |
| `candidate_y` | the rule consequent ỹ_ij |

A query whose encoding exactly matches stored cases returns one `mode == "exact_match"` entry per matching case; the prediction is their mean target and ρ is their consensus (1 for a single match, lower when the matches disagree).

The case study in the paper (§4.5) is generated by

```bash
python explain.py                        # superconductivity, seed 0 -> results/explanation_superconductivity.md
python explain.py --query-id 6990 10158  # explain specific test rows (ids must be in that seed's test split)
```

It reports rule-concentration statistics, how ρ relates to the actual error, and worked examples with real case ids, chemical formulas, targets in kelvin and the input features in which each query differs from its strongest anchor case.

## Evaluation protocol

`make_splits()` in `main.py` builds three regimes per dataset and seed (paper §4.1):

- **A. Interpolation**: random 80/20 split; reports ID RMSE, R², AURC and per-query latency.
- **B. Extrapolation**: train on y ≤ P85, test on the top 15% of targets; reports Extrap RMSE.
- **C. OOD detection**: k-means (k = 6) on the training split, with one cluster removed from the case base. In-distribution queries are *held-out test points* from the retained clusters; OOD queries are all points in the removed cluster. Reports AUROC of the reliability score.

Inputs and targets are standardized with training-split statistics for fitting. For reporting, predictions are mapped back to original units, and ID and Extrap RMSE are divided by one reference scale per (dataset, seed): `sigma_ref`, the standard deviation of the regime-A training targets. AURC is divided by `sigma_ref²`. Because both regimes share this scale, ID and extrapolation errors are directly comparable. The same errors in original units are also reported (`... (raw)` columns). Seeds control the split, the k-means initialization and model initialization, and the results are reproducible run to run.

## Outputs

| File | Contents |
|---|---|
| `results/table1.md` | Table 1: mean ± std over seeds (normalized errors), plus a second table in original target units |
| `results/table1_raw.csv` | one row per (dataset, seed, model): normalized metrics, `... (raw)` original-unit errors, and `sigma_ref` |
| `results/ablation.md`, `results/ablation_raw.csv` | Table 2: ablation, in the same format |
| `results/explanation_superconductivity.md` | explanation case study (paper §4.5), from `explain.py` |
| `results/*.log` | console output of the last full runs |
| `results/dim_sweep_raw.csv` | ID RMSE, R², AURC and OOD AUROC per (embedding, D, seed, model), from `dim_sweep.py` (paper §4.6, Appendix D) |
| `results/epoch_sweep_raw.csv` | validation RMSE per (dataset, seed, model, epochs), from `epoch_sweep.py` (paper Appendix B) |
| `figures/*.svg`, `figures/*.png` | paper figures, from `figures.py` |

Raw CSVs are checkpointed after every (dataset, seed), so partial results survive an interrupted run.

## Project layout

```
encode.py           Step 1: SecantAutoencoder, EncoderConfig, train/save/load encoder
common.py           secant-consistency loss L_sec
ls_dffe.py          Step 2: LatentSpaceDFFE inference engine (index, fuzzy rules, reliability ρ)
train_encoder.py    Step 1 CLI (also --val-frac diagnostics: train/val loss curves)
encoder_history.py  encoder training histories: CSV I/O, under/overfitting diagnosis, plots
main.py             Step 2 CLI for Table 1; shared splits, model specs, checkpoint handling
ablation.py         Step 2 CLI for the Sec. 4.4 ablation
explain.py          Step 2 CLI for the Sec. 4.5 explanation case study
dim_sweep.py        controlled input-dimension study on a fixed Friedman #1 problem (Sec. 4.6)
epoch_sweep.py      validation-based choice of training epochs for LS-DFFE and MC-Dropout (Appendix B)
figures.py          paper figures (python figures.py all; `collect` reruns Table-1 predictions per query)
build_pdf.py        manuscript PDF from LS_DFFE_Manuscript.md (markdown + KaTeX, printed by headless Chrome)
benchmark_utils.py  dataset loading/caching, row lookup by id, MC-Dropout baseline, AURC metric
tests/              numerical checks of the rule-system properties of paper Sec. 3.6 (python tests/test_rule_properties.py)
data/               cached datasets (.npz; not in the repository, rebuilt on first run)
checkpoints/        trained encoders + .history.csv (not in the repository, rebuilt by train_encoder.py)
diagnostics/        train/val loss curves from train_encoder.py --val-frac (not in the repository)
results/            benchmark tables
figures/            paper figures (SVG for the manuscript, PNG previews)
LS_DFFE_Manuscript.md     paper source (LS_DFFE_Manuscript.pdf = rendered paper: python build_pdf.py)
LICENSE, CITATION.cff     MIT licence and citation metadata
```

## Citation and licence

If you use this code, please cite the paper (also in `CITATION.cff`):

```bibtex
@misc{sun2026lsdffe,
  author    = {Sun, Weiping},
  title     = {Latent-Space Dynamic Fuzzy Function Estimation: Interpretable, Reliability-Aware Case-Based Regression in High Dimensions},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24789298},
  url       = {https://doi.org/10.5281/zenodo.24789298},
  note      = {Preprint}
}
```

The code itself is archived on Zenodo: [10.5281/zenodo.24804704](https://doi.org/10.5281/zenodo.24804704) always resolves to the latest release, and each release also has its own DOI (v1.0: [10.5281/zenodo.24804705](https://doi.org/10.5281/zenodo.24804705)); cite the version you used.

The code is released under the MIT licence (`LICENSE`). The benchmark datasets are downloaded from the UCI Machine Learning Repository and OpenML and remain under their own licences.
