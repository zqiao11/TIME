"""
Chronos-3 model experiments for time series forecasting.
(Follows experiments/chronos2.py)

Usage:
    python experiments/chronos3.py
    python experiments/chronos3.py --model-size large
    python experiments/chronos3.py --dataset "TSBench_IMOS_v2/15T" --terms short medium long
    python experiments/chronos3.py --dataset "SG_Weather/D" "SG_PM25/H"  # Multiple datasets
    python experiments/chronos3.py --dataset all_datasets  # Run all datasets from config
"""

import argparse
import os
import sys
import logging
from pathlib import Path

# Ensure timebench is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from chronos import BaseChronosPipeline, Chronos3Pipeline
from gluonts.time_feature import get_seasonality

from timebench.evaluation.saver import save_window_predictions
from timebench.evaluation.utils import get_available_terms
from timebench.evaluation.data import (
    Dataset,
    get_dataset_settings,
    load_dataset_config,
)

# Load environment variables
load_dotenv()

logging.getLogger("chronos").setLevel(logging.ERROR)


def load_pipeline(model_size: str = "large") -> Chronos3Pipeline:
    hf_model_path = f"amazon/chronos-3-{model_size}"
    print(f"Initializing Chronos pipeline ({hf_model_path})...")
    pipeline = BaseChronosPipeline.from_pretrained(hf_model_path, device_map="cuda", dtype=torch.float16)
    assert isinstance(pipeline, Chronos3Pipeline)
    return pipeline.compile()


def run_chronos3_experiment(
    pipeline: Chronos3Pipeline,
    dataset_name: str,
    terms: list[str] = None,
    model_size: str = "large",
    output_dir: str | None = None,
    batch_size: int = 128,
    config_path: Path | None = None,
    quantile_levels: list[float] | None = None,
):
    """
    Run Chronos-3 model experiments.
    """

    # Load dataset configuration
    print("Loading configuration...")
    config = load_dataset_config(config_path)

    # Auto-detect available terms from config if not specified
    if terms is None:
        terms = get_available_terms(dataset_name, config)
        if not terms:
            raise ValueError(f"No terms defined for dataset '{dataset_name}' in config")

    if quantile_levels is None:
        quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    if output_dir is None:
        output_dir = f"./output/results/Chronos-3-{model_size}"

    os.makedirs(output_dir, exist_ok=True)

    hf_model_path = f"amazon/chronos-3-{model_size}"

    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"Model: {hf_model_path}")
    print(f"Terms: {terms}")
    print(f"{'='*60}")

    for term in terms:
        print(f"\n--- Term: {term} ---")

        # Get settings from config
        settings = get_dataset_settings(dataset_name, term, config)
        prediction_length = settings.get("prediction_length")
        test_length = settings.get("test_length")
        val_length = settings.get("val_length")

        print(f"  Config: prediction_length={prediction_length}, test_length={test_length}, val_length={val_length}")

        # Dataset Initialization
        dataset = Dataset(
            name=dataset_name,
            term=term,
            to_univariate=False, # Chronos-3 supports multivariate natively
            prediction_length=prediction_length,
            test_length=test_length,
            val_length=val_length,
        )

        # Determine split
        data_length = test_length
        num_windows = dataset.windows
        split_name = "Test split"
        eval_data = dataset.test_data

        print("  Dataset info:")
        print(f"    - Frequency: {dataset.freq}")
        print(f"    - Num series: {len(dataset.hf_dataset)}")
        print(f"    - Target dim: {dataset.target_dim}")
        print(f"    - Series length: min={dataset._min_series_length}, max={dataset._max_series_length}, avg={dataset._avg_series_length:.1f}")
        print(f"    - {split_name}: {data_length} steps")
        print(f"    - Prediction length: {dataset.prediction_length}")
        print(f"    - Windows: {num_windows}")

        season_length = get_seasonality(dataset.freq)

        # ---------------------------------------------------------
        # 1. Running Inference (Chronos-3 Specific Logic)
        # ---------------------------------------------------------
        # Full context; the pipeline batches internally
        contexts = [torch.tensor(np.atleast_2d(np.asarray(d["target"]))) for d in eval_data.input]
        quantiles, _ = pipeline.predict_quantiles(
            inputs=contexts,
            prediction_length=prediction_length,
            quantile_levels=quantile_levels,
            batch_size=batch_size,
            cross_learning=False,
            # As in Chronos3Pipeline.predict_df: trend differencing for daily or coarser data
            trend_differencing=pd.Timestamp("2001-01-01") + pd.tseries.frequencies.to_offset(dataset.freq)
            >= pd.Timestamp("2001-01-02"),
        )
        # (num_variates, pred_len, num_quantiles) -> (num_total_instances, num_quantiles, num_variates, prediction_length)
        fc_quantiles = torch.stack(quantiles).permute(0, 3, 1, 2).float().numpy()

        # ---------------------------------------------------------
        # 3. Saving Results
        # ---------------------------------------------------------
        ds_config = f"{dataset_name}/{term}"
        model_hyperparams = {
            "model": f"Chronos-3 ({model_size.capitalize()})",
            "checkpoint": hf_model_path,
            "dtype": "float16",
            "quantile_levels": quantile_levels,
        }

        metadata = save_window_predictions(
            dataset=dataset,
            fc_quantiles=fc_quantiles,
            ds_config=ds_config,
            output_base_dir=output_dir,
            seasonality=season_length,
            model_hyperparams=model_hyperparams,
            quantile_levels=quantile_levels,
        )

        print(f"  Completed: {metadata['num_series']} series × {metadata['num_windows']} windows")
        print(f"  Output: {metadata.get('output_dir', output_dir)}")

    print(f"\n{'='*60}")
    print("All experiments completed!")
    print(f"Results saved to: {output_dir}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Run Chronos experiments")
    parser.add_argument("--dataset", type=str, nargs="+", default=["Global_Influenza/W"],
                        help="Dataset name(s). Can be a single dataset, multiple datasets, or 'all_datasets'")
    parser.add_argument("--terms", type=str, nargs="+", default=None,
                        choices=["short", "medium", "long"],
                        help="Terms to evaluate. If not specified, auto-detect from config.")
    parser.add_argument("--model-size", type=str, default="large",
                        choices=["tiny", "mini", "small", "base", "large"],
                        help="Chronos-3 model size (amazon/chronos-3-<size>)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for results")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Batch size for prediction")
    parser.add_argument(
        "--quantiles",
        type=float,
        nargs="+",
        default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        help="Quantile levels to predict",
    )
    parser.add_argument("--config", type=str, default=None,
                        help="Path to datasets.yaml config file")

    args = parser.parse_args()

    # Handle dataset list or 'all_datasets'
    config_path = Path(args.config) if args.config else None

    if len(args.dataset) == 1 and args.dataset[0] == "all_datasets":
        # Load all datasets from config
        config = load_dataset_config(config_path)
        datasets = list(config.get("datasets", {}).keys())
        print(f"Running all {len(datasets)} datasets from config:")
        for ds in datasets:
            print(f"  - {ds}")
    else:
        datasets = args.dataset

    pipeline = load_pipeline(args.model_size)

    # Iterate over all datasets with progress logging
    total_datasets = len(datasets)
    for idx, dataset_name in enumerate(datasets, 1):
        print(f"\n{'#'*60}")
        print(f"# Dataset {idx}/{total_datasets}: {dataset_name}")
        print(f"{'#'*60}")

        try:
            run_chronos3_experiment(
                pipeline=pipeline,
                dataset_name=dataset_name,
                terms=args.terms,
                model_size=args.model_size,
                output_dir=args.output_dir,
                batch_size=args.batch_size,
                config_path=config_path,
                quantile_levels=args.quantiles,
            )
        except Exception as e:
            print(f"ERROR: Failed to run experiment for {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n{'#'*60}")
    print(f"# All {total_datasets} dataset(s) completed!")
    print(f"{'#'*60}")

if __name__ == "__main__":
    main()
