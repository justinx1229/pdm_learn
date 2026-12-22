"""Reproduce the ppi benchmark results for the five features with 27 rounds of LOCO"""
import argparse
import ast
import pickle
from itertools import product
from pathlib import Path

import pandas as pd

from pdm_learn.benchmarking import (
    DownloadAndRenaming,
    LOCO_benchmark,
    TenControls,
    find_dataset_files,
)
from pdm_learn.datasets import DatasetSpec

# Import from pdm
from pdm_learn.features import FeaturePair

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmarking the performance of PDM against other statistical measurements."
    )
    parser.add_argument("--data-dir", type=Path, required=True, 
                        help = "Directory containing the five DepMap feature CSV files.")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "ppi" / "results"
    )
    parser.add_argument("--seed", type=int, default = 42)
    parser.add_argument("--pVn", type = int, default = 10)
    return parser.parse_args()

# Make only --data-dir required. And the feature data automatically searched.
def main():
    args = parse_args()

    seed = args.seed
    print("Data loading.....")
    # Built-in cancer complex dataset loading
    cancer_complexes_path = (PROJECT_ROOT / "data" / "cancer_complexes_clean.xlsx")
    cancer_complexes = pd.read_excel(cancer_complexes_path, index_col=0)
    cancer_complexes["Representative Genes (Core Members)"] = (
        cancer_complexes["Representative Genes (Core Members)"].apply(
            ast.literal_eval
            )
        )

    # Feature dataset loading
    dataset_paths = find_dataset_files(args.data_dir)

    datasets = {
        name: DownloadAndRenaming(path)
        for name, path in dataset_paths.items()
    }
    

    specs = {
        "Gene_expression": DatasetSpec(name="Gene_expression", 
                                       id_column= "Gene", 
                                       kind="continuous", 
                                       normalize="row_center"),
        "CRISPR":          DatasetSpec(name="CRISPR", 
                                       id_column= "Gene", 
                                       kind="continuous", 
                                       normalize="row_center"),
        "shRNA":           DatasetSpec(name="shRNA", 
                                       id_column= "Gene", 
                                       kind="continuous", 
                                       normalize="row_center"),
        "Gene_mutation":   DatasetSpec(name="Gene_mutation", 
                                       id_column= "Gene", 
                                       kind="binary", 
                                       levels=(0, 1), 
                                       normalize=None),
        "copy_number":     DatasetSpec(name="copy_number", 
                                       id_column= "Gene", 
                                       kind="discrete", 
                                       levels=(0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0), normalize=None),
    }

    # Pairwise feature spaces
    pairs = [
        FeaturePair(left, right)
        for left, right in product(datasets.keys(), repeat=2)
    ]

    print("Data initialized.")
    # Ten independent controls
    print("Generating ten independent positive and negative control sets.....")

    Ten_positive_controls, Ten_negative_controls = TenControls(cancer_complexes, seed = seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Save both control sets
    output_path = args.output_dir / "controls.pkl"

    with output_path.open("wb") as f:
        pickle.dump(
            {
                "positive": Ten_positive_controls,
                "negative": Ten_negative_controls,
            },
            f,
        )

    print("Ten independent control sets have been saved.")

    ## Continue with benchmarking
    print("Starting LOCO benchmarking (it will take a few hours).....")
    LOCO_benchmark(cancer_complexes = cancer_complexes, 
                   Ten_positive_controls = Ten_positive_controls,
                   Ten_negative_controls = Ten_negative_controls,
                   datasets = datasets, 
                   specs = specs, 
                   pairs = pairs, 
                   output_dir = args.output_dir,
                   pVn = args.pVn)
    
    print("The LOCO benchmark performance result has been saved.")
    print("Congrats! All PPI benchmark finished!")



if __name__ == "__main__":
    main()









