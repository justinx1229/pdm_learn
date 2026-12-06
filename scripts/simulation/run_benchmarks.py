"""Save simulation LOOCV rank recovery and supervised PR results; plotting is separate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from pdm_learn.modeling import MODEL_NAMES, evaluate_labeled_features, loocv_rank_recovery

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METHODS = ("pdm", "pearson", "spearman", "mi", "bicor")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark simulated feature representations.")
    parser.add_argument(
        "--feature-dir", type=Path, default=PROJECT_ROOT / "runs" / "simulation" / "features"
    )
    parser.add_argument(
        "--results-dir", type=Path, default=PROJECT_ROOT / "runs" / "simulation" / "results"
    )
    parser.add_argument("--model", choices=MODEL_NAMES, default="xgboost")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES,
                        help="Also compare these classifiers using PDM features.")
    parser.add_argument("--n-splits", type=int, default=5, help="CV folds for PR/AP.")
    parser.add_argument("--loocv-trials", type=int, default=25,
                        help="Balanced ranking trials per held-out positive.")
    parser.add_argument("--features-left", type=int, default=None)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def _labeled_table(positive_path: Path, negative_path: Path) -> tuple[pd.DataFrame, set[str]]:
    positive = pd.read_csv(positive_path)
    negative = pd.read_csv(negative_path)
    if not positive.columns.equals(negative.columns):
        raise ValueError(f"Positive and negative feature columns differ: {positive_path.name}.")
    positive.insert(0, "simulation_id", [f"positive_{index}" for index in range(len(positive))])
    negative.insert(0, "simulation_id", [f"negative_{index}" for index in range(len(negative))])
    return pd.concat([positive, negative], ignore_index=True), set(positive["simulation_id"])


def load_tables(feature_dir, methods):
    """Match generated rows across methods before filtering incomplete features."""
    tables, shared, labels = {}, None, None
    for method in methods:
        table, positive_ids = _labeled_table(
            feature_dir / "positive" / f"{method}.csv",
            feature_dir / "negative" / f"{method}.csv",
        )
        if labels is not None and (labels != positive_ids or len(table) != len(shared)):
            raise ValueError("Simulation methods must contain the same positive and negative rows.")
        labels = positive_ids
        values = table.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
        valid = np.isfinite(values).all(axis=1).to_numpy()
        shared = valid if shared is None else shared & valid
        values.insert(0, "simulation_id", table.simulation_id)
        tables[method] = values
    if not shared.any():
        raise ValueError("No complete simulation rows are shared by the selected methods.")
    tables = {method: table.loc[shared].reset_index(drop=True) for method, table in tables.items()}
    return tables, labels


def write_results(results, output_dir, prefix):
    """Save PR predictions and LOOCV ranks with their curves and summary metrics."""
    summaries, predictions, pr_curves, recovery_curves, held_out_ranks = [], [], [], [], []
    for summary, predicted, curve, ranks in results:
        columns = [column for column in ("method", "model", "epsilon_std", "pdm_bins")
                   if column in summary]
        metadata = summary.iloc[0][columns].to_dict()
        precision, recall, thresholds = precision_recall_curve(predicted.target, predicted.score)
        pr_curves.append(pd.DataFrame({
            "precision": precision, "recall": recall, "threshold": np.r_[thresholds, np.nan],
            "average_precision": summary.average_precision.iloc[0],
            "prevalence": predicted.target.mean(),
        }).assign(**metadata))
        recovery_curves.append(curve)
        held_out_ranks.append(ranks)
        summaries.append(summary)
        predictions.append(predicted)
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix, tables in {"benchmarks": summaries, "cv_predictions": predictions,
                           "pr_curve": pr_curves, "loocv_curve": recovery_curves,
                           "loocv_held_out_ranks": held_out_ranks}.items():
        path = output_dir / f"simulation_{prefix}{suffix}.csv"
        pd.concat(tables, ignore_index=True).to_csv(path, index=False)
        print(f"simulation: {path}", flush=True)


def main() -> None:
    args = parse_args()
    pr_features = 48 if args.features_left is None else args.features_left
    methods = list(dict.fromkeys(args.methods))
    manifest_path = args.feature_dir / "simulation_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    epsilons = manifest.get("epsilon_stds", [None])
    sizes = manifest.get("pdm_bins", [7])
    # Scalar features are shared; each PDM size is a separate representation.
    pdm_tables = {"pdm": sizes[0]} if len(sizes) == 1 else {
        f"pdm_{bins}": bins for bins in sizes
    }
    comparisons = {"": [(key, args.model) for method in methods
                        for key in (pdm_tables if method == "pdm" else [method])]}
    if args.models:
        comparisons["model_"] = [(key, model) for model in dict.fromkeys(args.models)
                                 for key in pdm_tables]
    needed = list(dict.fromkeys(key for settings in comparisons.values() for key, _ in settings))
    first_method = needed[0]
    datasets = []
    for epsilon in epsilons:
        directory = args.feature_dir
        if len(epsilons) > 1:
            directory = directory / f"epsilon_{epsilon}"
        tables, labels = load_tables(directory, needed)
        datasets.append((epsilon, tables, labels))
    # Retain identical rows and folds across methods, grid sizes, and noise levels.
    shared_ids = set.intersection(*(set(tables[first_method].simulation_id)
                                    for _, tables, _ in datasets))
    ids = [value for value in datasets[0][1][first_method].simulation_id if value in shared_ids]
    if not ids:
        raise ValueError("No complete simulation rows are shared across noise levels.")
    print(f"Shared simulation rows per noise level: {len(ids)}", flush=True)
    results = {prefix: [] for prefix in comparisons}
    for epsilon, tables, labels in datasets:
        tables = {name: table.set_index("simulation_id").loc[ids].reset_index()
                  for name, table in tables.items()}
        positives = len(set(ids) & labels)
        loocv_features = (2 * min(positives - 1, len(ids) - positives)
                          if args.features_left is None else args.features_left)
        cache = {}
        for prefix, settings in comparisons.items():
            for key, model in settings:
                if (key, model) not in cache:
                    table = tables[key]
                    bins = pdm_tables.get(key)
                    is_pdm = bins is not None
                    cells = table.shape[1] - 1
                    pr_count = min(pr_features, cells) if is_pdm else None
                    loocv_count = min(loocv_features, cells) if is_pdm else None
                    print(f"Evaluating epsilon={epsilon}: {key} / {model}", flush=True)
                    summary, predicted = evaluate_labeled_features(
                        table, labels, model=model, n_splits=args.n_splits,
                        negative_labels=set(ids) - labels,
                        feature_selection=is_pdm,
                        n_features=pr_count,
                        random_state=args.random_state, return_predictions=True,
                    )
                    curve, ranks = loocv_rank_recovery(
                        table, labels, model=model, trials=args.loocv_trials,
                        feature_selection=is_pdm,
                        n_features=loocv_count,
                        random_state=args.random_state, progress=True,
                    )
                    summary = summary.drop(columns="roc_auc").assign(
                        loocv_area=curve.loocv_area.iloc[0]
                    )
                    metadata = {"method": "PDM" if is_pdm else key.upper(),
                                "model": model, "pdm_bins": bins,
                                "random_state": args.random_state,
                                "n_splits": predicted.fold.nunique(),
                                "loocv_trials": args.loocv_trials,
                                "pr_n_features": pr_count, "n_features": loocv_count}
                    if epsilon is not None:
                        metadata["epsilon_std"] = epsilon
                    cache[key, model] = (
                        summary.assign(**metadata), predicted.assign(**metadata),
                        curve.assign(**metadata), ranks.assign(**metadata),
                    )
                results[prefix].append(cache[key, model])
    for prefix, values in results.items():
        write_results(values, args.results_dir, prefix)


if __name__ == "__main__":
    main()
