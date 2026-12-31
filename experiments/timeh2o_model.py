"""
TimeH2O-v1.5 experiments for time series forecasting.
(Follows experiments/chronos3.py)

Model: https://huggingface.co/h2oai/timeh2o-v1.5, run with the `h2ofm` package. The settings are the same for
all tasks:
    - the full history goes to h2ofm, and the model reads at most its last 32768 steps;
    - the variates of a series are forecast jointly;
    - cross learning: the series of a batch inform each other. Each test window is a separate call, so a forecast
      never sees another window, and h2ofm only joins series whose forecasts start at the same time;
    - forecasts are clipped at zero for nonnegative histories and rounded for integer-valued ones;
    - float32 inference.

Usage:
    python experiments/timeh2o_model.py
    python experiments/timeh2o_model.py --dataset "current_velocity/H" --terms short medium long
    python experiments/timeh2o_model.py --dataset "SG_Weather/D" "SG_PM25/H"  # Multiple datasets
    python experiments/timeh2o_model.py --dataset all_datasets  # Run all datasets from config
"""

import argparse
import os
import sys
import traceback
from pathlib import Path

# Ensure timebench is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from gluonts.time_feature import get_seasonality
from h2ofm import TimeH2O

from timebench.evaluation.data import Dataset, get_dataset_settings, load_dataset_config
from timebench.evaluation.saver import save_window_predictions
from timebench.evaluation.utils import get_available_terms

# Load environment variables
load_dotenv()

MODEL_NAME = "TimeH2O-v1.5"
CHECKPOINT = "h2oai/timeh2o-v1.5"
REVISION = "23404db1ce59af4729600d66df23b2cc8ae29f89"
QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
FORECAST_OPTIONS = {
    "cross_learning": True,
    "clip_nonnegative": True,
    "snap_integer": True,
    "flip_equivariant": False,  # the checkpoint is flip-equivariant by design
}


def forecast_window(model: TimeH2O, entries: list[dict], prediction_length: int) -> np.ndarray:
    """Forecast one test window of all series: (num_series, num_quantiles, num_variates, prediction_length)."""
    targets = [np.atleast_2d(np.asarray(e["target"], dtype=np.float32)) for e in entries]  # (V, T)
    names = [f"target_{v}" for v in range(len(targets[0]))]
    lengths = [t.shape[-1] for t in targets]
    context = pd.DataFrame(np.concatenate(targets, axis=1).T, columns=names)
    context["item_id"] = np.repeat(np.arange(len(entries)), lengths)
    context["timestamp"] = np.concatenate(
        [
            pd.period_range(e["start"], periods=n, freq=e["start"].freq).to_timestamp().to_numpy()
            for e, n in zip(entries, lengths)
        ]
    )
    result = model.forecast_df(
        context,
        prediction_length,
        target=names,
        id_column="item_id",
        time_column="timestamp",
        quantile_levels=QUANTILE_LEVELS,
        **FORECAST_OPTIONS,
    )
    # Rows are ordered by item, target and time
    shape = (len(entries), len(names), prediction_length)
    assert (result["item_id"].to_numpy().reshape(shape) == np.arange(len(entries))[:, None, None]).all()
    assert (result["target_name"].to_numpy().reshape(shape) == np.array(names)[None, :, None]).all()
    values = result[[str(q) for q in QUANTILE_LEVELS]].to_numpy(np.float32)
    return values.reshape(*shape, len(QUANTILE_LEVELS)).transpose(0, 3, 1, 2)


def run_timeh2o_experiment(
    model: TimeH2O,
    dataset_name: str,
    terms: list[str] | None = None,
    output_dir: str | None = None,
    batch_size: int = 128,
    config_path: Path | None = None,
):
    """
    Run TimeH2O-v1.5 on the terms of one dataset.
    """
    config = load_dataset_config(config_path)
    if terms is None:
        terms = get_available_terms(dataset_name, config)
        if not terms:
            raise ValueError(f"No terms defined for dataset '{dataset_name}' in config")
    if output_dir is None:
        output_dir = f"./output/results/{MODEL_NAME}"
    os.makedirs(output_dir, exist_ok=True)

    for term in terms:
        print(f"\n--- {dataset_name}, term: {term} ---")
        settings = get_dataset_settings(dataset_name, term, config)
        dataset = Dataset(
            name=dataset_name,
            term=term,
            to_univariate=False,  # TimeH2O-v1.5 supports multivariate natively
            prediction_length=settings["prediction_length"],
            test_length=settings["test_length"],
            val_length=settings["val_length"],
        )
        num_windows = dataset.windows
        entries = list(dataset.test_data.input)  # the windows of the first series, then those of the second, ...
        assert len(entries) % num_windows == 0
        print(f"  {len(entries) // num_windows} series x {num_windows} windows, target dim {dataset.target_dim}")

        forecasts = [None] * len(entries)
        for window in range(num_windows):
            # Series in item_id order: cross learning batches them in the order given
            index = sorted(range(window, len(entries), num_windows), key=lambda i: str(entries[i]["item_id"]))
            window_forecasts = forecast_window(model, [entries[i] for i in index], dataset.prediction_length)
            for i, forecast in zip(index, window_forecasts):
                forecasts[i] = forecast

        save_window_predictions(
            dataset=dataset,
            fc_quantiles=np.stack(forecasts),
            ds_config=f"{dataset_name}/{term}",
            output_base_dir=output_dir,
            seasonality=get_seasonality(dataset.freq),
            model_hyperparams={
                "model": MODEL_NAME,
                "checkpoint": CHECKPOINT,
                "revision": REVISION,
                "dtype": "float32",
                "batch_size": batch_size,
                **FORECAST_OPTIONS,
            },
            quantile_levels=QUANTILE_LEVELS,
        )


def main():
    parser = argparse.ArgumentParser(description="Run TimeH2O-v1.5 experiments")
    parser.add_argument("--dataset", type=str, nargs="+", default=["Global_Influenza/W"],
                        help="Dataset name(s). Can be a single dataset, multiple datasets, or 'all_datasets'")
    parser.add_argument("--terms", type=str, nargs="+", default=None, choices=["short", "medium", "long"],
                        help="Terms to evaluate. If not specified, auto-detect from config.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for results")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Rows (series x variates) per model pass. With cross learning the series of a batch "
                             "inform each other, so another batch size changes the scores slightly.")
    parser.add_argument("--config", type=str, default=None, help="Path to datasets.yaml config file")
    args = parser.parse_args()

    config_path = Path(args.config) if args.config else None
    datasets = args.dataset
    if datasets == ["all_datasets"]:
        datasets = list(load_dataset_config(config_path).get("datasets", {}).keys())

    model = TimeH2O.from_pretrained(CHECKPOINT, revision=REVISION, device="cuda", batch_size=args.batch_size)

    failed = []
    for idx, dataset_name in enumerate(datasets, 1):
        print(f"\n# Dataset {idx}/{len(datasets)}: {dataset_name}")
        try:
            run_timeh2o_experiment(
                model=model,
                dataset_name=dataset_name,
                terms=args.terms,
                output_dir=args.output_dir,
                batch_size=args.batch_size,
                config_path=config_path,
            )
        except Exception:
            traceback.print_exc()
            failed.append(dataset_name)
    if failed:
        sys.exit(f"Failed datasets: {failed}")


if __name__ == "__main__":
    main()
