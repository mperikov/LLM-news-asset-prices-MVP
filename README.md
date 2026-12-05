# NYT experiment environment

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

To check the pipeline on two trading days while the baseline is under development, run the command below. Omit the date overrides to prepare the full period.

```sh
python -m src.run_experiment --config configs/baseline.yaml --prepare-only --start 2023-12-28 --end 2023-12-29
```

### Implementing the baseline

[`BaselineModel`](src/models/baseline.py) contains the dynamics and regression stubs. The runner creates the configured model without constructor arguments and calls its methods in order.

- `train(embeddings, targets)` fits on the training split.
- `validate(embeddings, targets)` receives the validation split, can select hyperparameters, and returns one prediction per input row.
- `test(embeddings)` receives the test split and returns one prediction per input row. The runner keeps test targets for scoring.

The runner computes MAE and RMSE separately with [`regression_metrics`](src/metrics/regression.py). Model runs require labeled rows in all three splits.

Run the full experiment after implementing the class.

```sh
python -m src.run_experiment --config configs/baseline.yaml
```

[NYT dataset](https://huggingface.co/datasets/bguzzo2k/nyt_100y_news_headlines) · [Yahoo Finance](https://finance.yahoo.com/quote/%5EGSPC/history/) · [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
