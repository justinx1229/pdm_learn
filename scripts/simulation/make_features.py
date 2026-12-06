"""Generate deterministic simulated associations and their feature tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from pdm_learn.features import bicor, compute_mutual_information
from pdm_learn.simulation import (
    build_density_dataset,
    build_metric_dataset,
    build_positive_base,
    collect_simulated_pairs,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate simulated association feature tables.")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "simulation" / "features"
    )
    parser.add_argument("--epsilon-std", type=float, nargs="+", default=[2.0],
                        help="One or more noise standard deviations.")
    parser.add_argument("--pdm-sigma", type=float, default=0.6,
                        help="PDM kernel bandwidth in standardized units (default: 0.6).")
    parser.add_argument("--pdm-bins", type=int, nargs="+", default=[7],
                        help="Grid widths, e.g. 7 10 5 for 7x7, 10x10, and 5x5 maps.")
    parser.add_argument(
        "--positive-repeats",
        type=int,
        default=25,
        help="Number of perturbed positive realizations per seed association.",
    )
    parser.add_argument("--negative-repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _scalar_features(
    seed_pairs: pd.DataFrame,
    simulated_pairs: list[tuple[np.ndarray, np.ndarray]],
    *,
    repeats: int,
    noise_scale: float,
    prefix: str,
) -> None:
    metrics = {
        "pearson": lambda x, y: float(pearsonr(x, y).statistic),
        "spearman": lambda x, y: float(spearmanr(x, y).statistic),
        "mi": compute_mutual_information,
        "bicor": bicor,
    }
    for name, metric in metrics.items():
        build_metric_dataset(
            seed_pairs,
            metric,
            repeats=repeats,
            noise_scale=noise_scale,
            column_name=name,
            simulated_pairs=simulated_pairs,
        ).to_csv(prefix / f"{name}.csv", index=False)


def make_features(args, epsilon, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_pairs = build_positive_base()
    # Only the endpoints are used for clipping, regardless of grid resolution.
    clip_bounds = (-2, 2)
    positive = collect_simulated_pairs(
        seed_pairs,
        repeats=args.positive_repeats,
        noise_scale=epsilon,
        centers=clip_bounds,
        rng=np.random.default_rng(args.seed),
    )
    negative = collect_simulated_pairs(
        seed_pairs,
        repeats=args.positive_repeats * args.negative_repeats,
        noise_scale=epsilon,
        shuffle_y=True,
        centers=clip_bounds,
        rng=np.random.default_rng(args.seed + 1),
    )

    collections = (
        ("positive", positive, args.positive_repeats),
        ("negative", negative, args.positive_repeats * args.negative_repeats),
    )
    for label, pairs, repeats in collections:
        directory = output_dir / label
        directory.mkdir(exist_ok=True)
        for bins in args.pdm_bins:
            filename = f"pdm_{bins}.csv" if len(args.pdm_bins) > 1 else "pdm.csv"
            build_density_dataset(
                seed_pairs,
                centers=np.linspace(*clip_bounds, bins),
                repeats=repeats,
                noise_scale=epsilon,
                sigma=args.pdm_sigma,
                simulated_pairs=pairs,
            ).to_csv(directory / filename, index=False)
        _scalar_features(
            seed_pairs,
            pairs,
            repeats=repeats,
            noise_scale=epsilon,
            prefix=directory,
        )
    print(f"simulation features (epsilon std={epsilon:g}): {output_dir}", flush=True)


def main() -> None:
    args = parse_args()
    if args.positive_repeats < 1 or args.negative_repeats < 1:
        raise ValueError("positive_repeats and negative_repeats must be positive integers.")
    if not np.isfinite(args.pdm_sigma) or args.pdm_sigma <= 0:
        raise ValueError("pdm-sigma must be finite and positive.")
    args.pdm_bins = sorted(set(args.pdm_bins))
    if any(bins < 2 for bins in args.pdm_bins):
        raise ValueError("pdm-bins values must be integers of at least 2.")
    epsilons = sorted(set(args.epsilon_std))
    if any(not np.isfinite(value) or value < 0 for value in epsilons):
        raise ValueError("epsilon-std values must be finite and non-negative.")
    for epsilon in epsilons:
        directory = args.output_dir / f"epsilon_{epsilon}" if len(epsilons) > 1 else args.output_dir
        # Reuse random draws and permutations across noise levels for a paired comparison.
        make_features(args, epsilon, directory)
    manifest = {"epsilon_stds": epsilons, "seed": args.seed, "pdm_sigma": args.pdm_sigma,
                "pdm_bins": args.pdm_bins,
                "positive_repeats": args.positive_repeats,
                "negative_repeats": args.negative_repeats}
    (args.output_dir / "simulation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
