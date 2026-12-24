# Experiment environment

This environment aligns news with market data, caches article embeddings, and runs chronological training, validation, and testing. An experiment YAML defines the dataset, encoder, split dates, and model class. Use [the dataset notebook](notebooks/dataset.ipynb) to inspect the inputs.

## Setup and runs

From the repository root, use Python 3.11 or 3.12 in your preferred environment. Activate it first if needed, then install the dependencies.

```sh
python -m pip install -r requirements.txt
```

Run experiments with `python -m src.run_experiment --config path/to/experiment.yaml`. Set `experiment.model` to an importable class in `module:ClassName` format. Put model implementations in [`src/models/`](src/models/) and scoring functions in [`src/metrics/`](src/metrics/). Install `ipykernel` in the same environment to use the notebook.

Each successful run writes the resolved `config.yaml`, `sessions.csv`, `embeddings.npy`, and `summary.json` under `results/<experiment>/<run>/`. The table and matrix share the same row order. Model runs also write separate validation and test scores to `metrics.json`. Use `--prepare-only` to stop after data preparation.


## NYT and S&P 500 baseline

[`configs/baseline.yaml`](configs/baseline.yaml) uses NYT headlines and S&P 500 closing prices (`^GSPC`) for 2009–2023. The loaders reuse `data/raw/nyt_1999_2023.parquet` and `data/raw/sp500_1999_2023.parquet` if present, or fetch annual NYT files from Hugging Face and prices from Yahoo Finance.

- Each headline goes to the first XNYS session that closes at or after publication. The calendar accounts for holidays and early closes. The first news window starts at midnight in New York on the configured start date. The baseline starts in 2009 to exclude earlier years with frequent midnight timestamps.
- MiniLM encodes each headline as a normalized 384-dimensional vector. The cache under `data/embeddings/` stores uncompressed `float32` arrays. Session features average the headline vectors, with a zero vector for sessions without headlines.
- The target is `log(Close[t+1] / Close[t])`. Splits use the target date, with training through 2016, validation through 2019, and testing through 2023. The final row is unlabeled.

To check data preparation on two trading days, run the command below. Omit the date overrides to prepare the full period.

```sh
python -m src.run_experiment --config configs/baseline.yaml --prepare-only --start 2023-12-28 --end 2023-12-29
```

### Memory baseline

[`BaselineModel`](src/models/baseline.py) implements `x[t] = rho*x[t-1] + embeddings[t]` and predicts `g @ x[t]` directly in log-return units. The initial state is zero; there is no intercept, target centering, or extra target shift. Inputs have shape `(sessions, features)`, aligned targets have shape `(sessions,)`, and predictions are finite vectors of shape `(sessions,)`. The target for row `t` is already the following session's log return.

The runner creates the configured model without constructor arguments and calls its methods in order.

- `train(embeddings, targets)` fits one candidate per ridge coefficient using only training data and returns `None`.
- `validate(embeddings, targets)` selects the smallest validation MSE and returns predictions. Equal scores prefer smaller ridge coefficients. Parameters are not refitted on train + validation.
- `test(embeddings)` returns predictions using the selected parameters. The runner keeps test targets for scoring.

Each candidate carries its own final training state into validation. Test starts from the selected candidate's final validation state. Repeated calls with the same validation/test split reproduce the same predictions; these methods accept a complete split, not successive streaming chunks. Do not shuffle rows or omit intermediate trading sessions. A zero input for a session without headlines still advances and decays the memory.

The NumPy-only solver in [`rho_identity.py`](src/models/rho_identity.py) uses variable projection: solve `g` at fixed `rho`, then optimize the reduced training objective `SSE + lambda*||g||²` by scalar Gauss–Newton with its analytic residual Jacobian. The bounded scalar step is clipped to the feasible interval and checked by Armijo backtracking. Defaults are `rho_start=0.5`, `rho in [0, 0.99]`, `lambda in [0, 0.1, 1, 10, 100, 1000]`, and at most 300 iterations per candidate. This is a local optimizer; convergence does not establish a global minimum.

Throughout optimization, the entire objective, including the penalty, is divided by the fixed training quantity `||targets_train||²` (use 1 for all-zero targets). This normalized objective is used to compute the Gauss–Newton step, perform Armijo backtracking, and evaluate the stopping criterion. This leaves its minimizer unchanged and avoids sensitivity to return units. Predictions and `g` retain the original target units. The projected gradient tolerance is `1e-7`. Iteration limits and failed steps are reported as such. Validation can select finite terminal candidates even if they did not meet this tolerance; inspect the status before reporting convergence. Rank-deficient unregularized candidates are recorded as failed, while positive ridge candidates remain available.

After validation, `rho_`, `g_`, `lambda_`, `diagnostics_`, and `candidate_diagnostics_` are available on the model instance. The existing runner saves prediction metrics; it does not yet serialize fitted parameters or these diagnostics. Optional constructor settings can be used from Python; the current runner does not forward model settings from YAML.

The runner computes MAE, RMSE, and R² separately for validation and test with [`regression_metrics`](src/metrics/regression.py), and writes all three to `metrics.json`. Model runs require labeled rows in all three splits.

R² is `1 - sum((target - prediction)**2) / sum((target - mean(target))**2)`, using the mean of the evaluated split. A perfect prediction scores 1; predicting that split's mean scores 0; worse predictions can have negative scores. Computing the evaluation mean for this metric does not train or select the model. R² is reported as JSON `null` when the split has fewer than two observations or constant targets. Hyperparameter selection still uses validation MSE.

Run the full experiment once dependencies, source data, and the encoder are available.

```sh
python -m src.run_experiment --config configs/baseline.yaml
```

[NYT dataset](https://huggingface.co/datasets/bguzzo2k/nyt_100y_news_headlines) · [Yahoo Finance](https://finance.yahoo.com/quote/%5EGSPC/history/) · [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Optional PCA

Set `reduction` in any experiment YAML to compress the daily embeddings.

```yaml
reduction:
  method: pca
  n_components: 64
  whiten: false
  svd_solver: full
```

- `n_components` accepts a positive integer or a variance fraction such as `0.95`. The fraction requires the default `full` solver. For a fixed count, `randomized` is also available and uses `experiment.seed`.
- `whiten` defaults to `false`. Set it to `true` to scale the retained components to unit training variance.
- PCA fits on training sessions with headlines and applies the same transform to all splits. Sessions without headlines keep zero vectors. Runs need at least two training sessions with headlines, and the maximum component count is the smaller of the encoder dimension and the number of eligible training sessions minus one.
- `embeddings.npy` and model inputs contain the reduced vectors. `summary.json` records the resulting width and retained training variance. Encoder caches are reusable across PCA settings. Omit `reduction` or set `method: none` to disable PCA.

### Run all six experiments

The `_pca.yaml` variant of each baseline uses 64 components with the full solver and whitening disabled. Run the pairs sequentially from the repository root in PowerShell so each PCA run can reuse its baseline's encoder cache.

```powershell
foreach ($name in 'baseline', 'baseline_pca', 'fnspid_minilm', 'fnspid_minilm_pca', 'fnspid_finbert', 'fnspid_finbert_pca') {
    python -m src.run_experiment --config "configs/$name.yaml"
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed: $name" }
}
```

## FNSPID and FinBERT

Use `configs/fnspid_finbert.yaml` or `configs/fnspid_minilm.yaml` to run the
same model on financial headlines from [FNSPID](https://huggingface.co/datasets/beachside1234/FNSPID).

```sh
python -m src.run_experiment --config configs/fnspid_finbert.yaml
```

- `dataset.raw_dir` points to the existing FNSPID Parquet files
  (`All_external.parquet`, `nasdaq_exteral_data.parquet`). With
  `dataset.download: true`, missing files are downloaded from a pinned revision
  (about 8.1 GB total).
- `dataset.max_news_per_session` limits the number of randomly sampled
  headlines per trading session, reproducibly with `experiment.seed`.
  Set it to `null` to process all headlines.
- Dates without reliable publication times are conservatively assigned to the
  following midnight in New York before session alignment.
- The FinBERT encoder uses normalized 768-dimensional CLS vectors. To avoid
  storing all article embeddings, its cache stores partial session sums in
  `data/daily_cache/`. Daily means are saved in the usual `embeddings.npy`.

Dataset and encoder options may be combined independently. The original NYT
configuration is unchanged. Keep `data/` on persistent storage to reuse caches.

[FinBERT model](https://huggingface.co/yiyanghkust/finbert-pretrain)


## AdamW log-return study

### Matrix dynamics model

Let $`r_t = \log(C_t/C_{t-1})`$ be the S&P 500 log return between consecutive closes. The news vector $`z_t`$ averages headline embeddings from the previous close to the current close. The study compares three inputs $`e_t`$: returns alone ($`r_t`$), news alone ($`z_t`$), and news with returns ($`[z_t;\, c r_t]`$). The scale $`c`$ matches the return variance to the total news variance on the training split before PCA. When enabled, PCA is fitted on training news and applied only to the news coordinates.

The model forecasts the current state from the previous state, then updates it when $`e_t`$ becomes observable:

```math
\hat{s}_t = B s_{t-1}, \qquad s_t = A s_{t-1} + e_t, \qquad s_0 = 0.
```

AdamW jointly fits $`A`$ and $`B`$ by minimizing the mean squared Euclidean error $`\|s_t-\hat{s}_t\|_2^2`$ on the training sessions after a 20-session warmup. Each step constrains the spectral norm of $`A`$ to at most $`0.99`$. The model retains the matrices with the lowest training loss and carries the state across split boundaries. The grid tests all four combinations of diagonal and full matrices. [Model implementation](src/models/matrix.py)

The implied input forecast is $`\hat{e}_t = \hat{s}_t - A s_{t-1}`$. With returns as an input, the return forecast is the last coordinate of $`\hat{e}_t`$ divided by $`c`$ (with $`c=1`$ for returns alone). With news alone, the forecast is $`\hat{r}_t = g^\top \hat{s}_t + b`$, where ordinary least squares fits $`g`$ and $`b`$ on training forecasts and aligned returns after warmup.

### Run the grid

```sh
python -m src.run_log_return_grid --config configs/log_return_grid_adamw_decay.yaml
```

The [report](output/adamw_report/adamw_report.pdf) compares returns, news and their combination. Each run saves all 500 test scores in `results/adamw_*/test_results.csv`. PCA 0 means no reduction. Errors are percentages. See the [archived test scores](output/adamw_report/test_results.csv).
