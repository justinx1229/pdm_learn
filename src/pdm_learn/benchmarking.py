### Positive and negative control generation
import json
import pickle
import random
import re
from pathlib import Path
from importlib.resources import files

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

# Modelling
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.svm import SVC
from xgboost import XGBClassifier

from pdm_learn.modeling import select_features

# Import from pdm_learn
from pdm_learn.pair_features import (
    PairFeatureConfig,
    build_pair_features,
)


# Friendly data loading
def find_dataset_files(data_dir):
    data_dir = Path(data_dir).expanduser().resolve()

    if not data_dir.is_dir():
        raise NotADirectoryError(f"Directory not found: {data_dir}")

    keywords = {
        "Gene_expression": ("expression",),
        "shRNA": ("shrna",),
        "CRISPR": ("crispr",),
        "Gene_mutation": (
            "mutation",
            "mt",
            ),
        "copy_number": (
            "copy_number", 
            "copynumber",
            "CN",
            "cn",
            ),
    }

    files = [
        path for path in data_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".csv"
    ]

    dataset_paths = {}

    for name, aliases in keywords.items():
        matches = []

        for path in files:
            # Treat spaces and hyphens like underscores
            filename = path.stem.lower().replace("-", "_").replace(" ", "_")

            if any(alias in filename for alias in aliases):
                matches.append(path)

        if len(matches) != 1:
            raise ValueError(
                f"{name}: expected one matching CSV, found {len(matches)}: "
                f"{[path.name for path in matches]}"
            )

        dataset_paths[name] = matches[0]

    if len(set(dataset_paths.values())) != len(dataset_paths):
        raise ValueError("One file matched multiple dataset types.")

    return dataset_paths

#### Positive control generation---------
# Read in the dataframes
def DownloadAndRenaming(path):
    df = pd.read_csv(path)

    if "Gene" not in df.columns:
        if "gene name" in df.columns:
            df = df.rename(columns={"gene name": "Gene"})
        elif "Unnamed: 0" in df.columns:
            df = df.rename(columns={"Unnamed: 0": "Gene"})
        elif "name" in df.columns:
            df = df.rename(columns={"name": "Gene"})
        elif "Name" in df.columns:
            df = df.rename(columns={"Name": "Gene"})
        else:
            raise ValueError(f"{path}: no recognized gene identifier column")

    return df


DATA_DIR = files("pdm_learn").joinpath("built_in_data")

allComplex_path = DATA_DIR.joinpath("allComplexes.json")

DepMap_screened_genes_path = DATA_DIR.joinpath(
    "DepMap_screened_genes.json"
)

def PositiveControlGeneration(cancer_complexes, seed=None):
    """Generate up to five gene pairs per complex, without gene reuse
    within each complex.

    The 'Representative Genes (Core Members)' column must contain
    lists of gene names.
    """
    rng = random.Random(seed)
    pairs_by_complex = {}

    for _, row in cancer_complexes.iterrows():
        complex_name = row["Complex Name"]
        subunits = row["Representative Genes (Core Members)"]

        # Remove duplicates, then sort for reproducible sampling.
        genes = sorted(set(subunits))

        if len(genes) < 2:
            print(f"Warning: {complex_name} does not have enough genes!")
            continue

        rng.shuffle(genes)
        num_pairs = min(len(genes) // 2, 5)

        pairs_by_complex[complex_name] = [
            [genes[2 * j], genes[2 * j + 1]]
            for j in range(num_pairs)
        ]

    return pairs_by_complex

### Negative control generation-------
# Preparation
def negativeCtrlPreparation(cancer_complexes):

    # Load reference data
    allComplexes = pd.read_json(allComplex_path)

    with DepMap_screened_genes_path.open(
        "r", encoding="utf-8"
    ) as f:
        DepMap_screened_genes = json.load(f)

    if not isinstance(DepMap_screened_genes, list) or not all(
        isinstance(g, str) for g in DepMap_screened_genes
    ):
        raise ValueError("Expected a JSON list of gene names.")

    # Collect cancer complex genes
    cancer_genes = cancer_complexes[
        "Representative Genes (Core Members)"
    ].tolist()

    cancer_genes_flat = {
        gene.strip()
        for genelist in cancer_genes
        for gene in genelist
        if gene.strip() # Potential error causing point.
    }

    # Collect documented human complex genes
    allHumanComplexes = allComplexes[
        allComplexes["Organism"] == "Human"
    ].copy()

    allGenes = (
        allHumanComplexes["subunits(Gene name)"]
        .dropna()
        .str.split(";")
    )

    allGenes_flatten = {
        gene.strip()
        for genelist in allGenes
        for gene in genelist
        if gene.strip()
    }

    # Prepare screened gene pool
    screened_genes = {
        gene.strip()
        for gene in DepMap_screened_genes
        if gene.strip()
    }

    # Exclude cancer genes and documented complex genes
    kept_genes = sorted(
        screened_genes
        - cancer_genes_flat
        - allGenes_flatten
    )

    if len(kept_genes) < 2:
        raise ValueError(
            "Insufficient genes for negative control generation."
        )

    print(
        f"{len(kept_genes)} genes available "
        "for negative control generation."
    )

    return kept_genes


#### Make pseudo gene pairs to generate negative control
def NegativeControlGeneration(kept_genes, seed=None):
    '''Generate pseudo-negative PPI
    pairs. DO NOT use it independently'''

    rng = random.Random(seed)

    kept_genes_copy = kept_genes.copy()
    rng.shuffle(kept_genes_copy)

    pairs = [
        (kept_genes_copy[i], kept_genes_copy[i + 1])
        for i in range(0, len(kept_genes_copy) - 1, 2)
    ]

    return pairs

### Make ten independent positive and negative controls
def TenControls(cancer_complexes, seed = None):
    '''Generate ten trials of 
    randomly selected positive and 
    pseudo-negative PPI pairs
    '''
    # Generate let's say 10 positive controls
    positive_controls = {}
    negative_controls = {}
    kept_genes = negativeCtrlPreparation(cancer_complexes)

    # TenControls(): different seeds across trials
    rng = random.Random(seed)

    for i in range(10):
        trial_seed = rng.randrange(2**32)
        pc = PositiveControlGeneration(cancer_complexes, trial_seed)
        pcn = NegativeControlGeneration(kept_genes, trial_seed)

        positive_controls[f"positive_control_{i+1}"] = pc
        negative_controls[f"negative_control_{i+1}"] = pcn

        print(f'The no.{i+1} control set has been generated.')

    return positive_controls, negative_controls


### Make the controls from dictionary to df

def convert2genePairDF(control_dict, controlType):

    if isinstance(control_dict, pd.DataFrame):
        genePairDF = control_dict.copy()

    else: 

        if controlType == "negative":
            genePairDF = pd.DataFrame(control_dict, columns=["Gene1", "Gene2"])
        else:
            rows = []

            for complex_name, gene_pairs in control_dict.items():
                for g1, g2 in gene_pairs:
                    rows.append([g1, g2, complex_name])

            genePairDF = pd.DataFrame(rows, columns=["Gene1", "Gene2", "Complex"])

    
    return genePairDF

def pair_keys(df):
    """Treat (A, B) and (B, A) as the same undirected pair."""
    if df[["Gene1", "Gene2"]].isna().any().any():
        raise ValueError("Gene identifiers cannot be missing.")

    genes = df[["Gene1", "Gene2"]].astype(str)
    genes = genes.apply(lambda column: column.str.strip())

    if genes.eq("").any().any():
        raise ValueError("Gene identifiers cannot be blank.")

    return pd.Series(
        [tuple(sorted(pair)) for pair in genes.itertuples(
            index=False, name=None
        )],
        index=df.index,
    )

def trainingAtesting_splitting(held_out_complex, pos_df):
    if pos_df["Complex"].isna().any():
        raise ValueError("Positive pairs must have a Complex assignment.")

    positive = pos_df.copy()
    positive["_pair_key"] = pair_keys(positive)

    test_pos = positive.loc[
        positive["Complex"] == held_out_complex
    ].copy()

    if test_pos.empty:
        raise ValueError(f"No positive pairs found for {held_out_complex!r}.")

    # Exclude held-out pairs even if they also belong to another complex.
    held_out_pairs = set(test_pos["_pair_key"])

    train_pos = positive.loc[
        (positive["Complex"] != held_out_complex)
        & ~positive["_pair_key"].isin(held_out_pairs)
    ].copy()

    train_pos = train_pos.drop_duplicates("_pair_key")
    test_pos = test_pos.drop_duplicates("_pair_key")

    if train_pos.empty:
        raise ValueError("No training positives remain.")

    return (
        train_pos.drop(columns="_pair_key").reset_index(drop=True),
        test_pos.drop(columns="_pair_key").reset_index(drop=True),
    )

def chooseNegativesAccordingly(
    neg_df,
    n_train_pos,
    n_test_pos,
    fold,
    *,
    pos_df,
    random_state=42,
):
    """Sample fold negatives per positive, without pair overlap."""
    if isinstance(fold, bool) or not isinstance(fold, (int, np.integer)) or fold < 1:
        raise ValueError("fold must be a positive integer.")

    negatives = neg_df.copy()
    negatives["_pair_key"] = pair_keys(negatives)

    # Exclude every known-positive pair from the negative pool.
    known_positive_pairs = set(pair_keys(pos_df))
    negatives = negatives.loc[
        ~negatives["_pair_key"].isin(known_positive_pairs)
    ].drop_duplicates("_pair_key").reset_index(drop=True)

    n_train_neg = n_train_pos * fold
    n_test_neg = n_test_pos * fold
    required = n_train_neg + n_test_neg

    if len(negatives) < required:
        raise ValueError(
            f"Need {required} unique negative pairs for ratio 1:{fold}, "
            f"but only {len(negatives)} are available."
        )

    # One shuffled pool guarantees disjoint training and testing pairs.
    shuffled = negatives.sample(
        frac=1,
        random_state=random_state,
    ).reset_index(drop=True)

    train_neg = shuffled.iloc[:n_train_neg]
    test_neg = shuffled.iloc[
        n_train_neg:n_train_neg + n_test_neg
    ]

    return (
        train_neg.drop(columns="_pair_key").reset_index(drop=True),
        test_neg.drop(columns="_pair_key").reset_index(drop=True),
    )


# Modify preparation step
def QuantificationAPreparation(held_out_complex, pos_df, neg_df, 
                               datasets, specs, pairwise_feature_space,
                               pVn):

    # Split the training and testing
    train_pos_genePairs, test_pos_genePairs = trainingAtesting_splitting(held_out_complex, pos_df)
    train_neg_genePairs, test_neg_genePairs = chooseNegativesAccordingly(neg_df, 
                                                                         len(train_pos_genePairs), 
                                                                         len(test_pos_genePairs), 
                                                                         fold = pVn, 
                                                                         pos_df = pos_df)

    training_set = pd.concat(
        [
            train_pos_genePairs.assign(label=1),
            train_neg_genePairs.assign(label=0),
        ],
        ignore_index=True,
    )
    #print("This is our training set:")
    #display(training_set.head())

    testing_set = pd.concat(
        [
            test_pos_genePairs.assign(label=1),
            test_neg_genePairs.assign(label=0),
        ],
        ignore_index=True,
    )
    #print("This is our testing set:")
    #display(testing_set)

    #print(f"There are {len(training_set)} training and there are {len(testing_set)} testing.")

    training_set = training_set[
        ["Gene1", "Gene2", "label"]
    ].copy()

    testing_set = testing_set[
        ["Gene1", "Gene2", "label"]
    ].copy()

    # Use the calculate all feature table in one function

    training_feature_table = build_pair_features(
        datasets=datasets,
        pair_table=training_set,
        left_id_column="Gene1",
        right_id_column="Gene2",
        specs=specs,
        pairs=pairwise_feature_space,
        methods=("pdm", "pearson", "spearman", "mi", "bicor"),
        config=PairFeatureConfig(
            density_bins=7,
            drop_missing=True,
        ),
        progress=True,
    )

    testing_feature_table = build_pair_features(
        datasets=datasets,
        pair_table=testing_set,
        left_id_column="Gene1",
        right_id_column="Gene2",
        specs=specs,
        pairs=pairwise_feature_space,
        methods=("pdm", "pearson", "spearman", "mi", "bicor"),
        config=PairFeatureConfig(
            density_bins=7,
            drop_missing=True,
        ),
        progress=True,
    )

    print("Finished calculating all features for both training and testing set.")


    return training_feature_table, testing_feature_table


def dataPreparationAfeatureSelection(
    pairs, training_set, testing_set, feature_type
):
    train_table = training_set[feature_type]
    test_table = testing_set[feature_type]

    if train_table.empty or test_table.empty:
        print(f"{feature_type}: skipped because training or testing is empty.")
        return None

    if feature_type == "pdm":
        prefixes = tuple(
            f"{pair.left}.{pair.right}."
            for pair in pairs
        )
        feature_columns = [
            column for column in train_table.columns
            if str(column).startswith(prefixes)
        ]
    else:
        # Scalar methods produce one column per dataset pair.
        feature_columns = [
            f"{pair.left}.{pair.right}"
            for pair in pairs
        ]

    if not feature_columns:
        raise ValueError(f"No feature columns found for {feature_type}.")

    missing_columns = [
        column for column in feature_columns
        if column not in train_table.columns
        or column not in test_table.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing feature columns: {missing_columns} " 
                         "in either training or testing.")

    X_train = train_table[feature_columns].to_numpy(dtype=float)
    X_test = test_table[feature_columns].to_numpy(dtype=float)

    y_train = train_table["label"].to_numpy(dtype=int)
    y_test = test_table["label"].to_numpy(dtype=int)

    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise ValueError(
            f"{feature_type}: features contain NaN or infinity."
        )

    if set(np.unique(y_train)) != {0, 1}:
        print(f"{feature_type}: skipped because training lacks both classes.")
        return None

    # Retain your earlier policy: require both test classes for ROC AUC.
    if set(np.unique(y_test)) != {0, 1}:
        print(f"{feature_type}: skipped because testing lacks both classes.")
        return None

    # Apply feature selection only to PDM, as you intended.
    if feature_type == "pdm":
        selected_indices = select_features(
            positive=X_train[y_train == 1],
            negative=X_train[y_train == 0],
            n_features=100,
        )

        X_train = X_train[:, selected_indices]
        X_test = X_test[:, selected_indices]

    return X_train, X_test, y_train, y_test



def modelFitting(X_train, y_train, X_test, y_test,
                 compute_roc_curve=False,
                 compute_pr_curve=False, random_state = 42):

    models = {
        'Random Forest': RandomForestClassifier(random_state=random_state),
        'Gradient Boosting': GradientBoostingClassifier(random_state=random_state),
        'XGBoosting': XGBClassifier(
            eval_metric='logloss', 
            use_label_encoder=False, 
            random_state = random_state),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=random_state),
        'Support Vector Machine': SVC(probability=True, random_state=random_state)
    }

    results = {}

    print(f"{models.keys()} will be used in this benchmarking.")

    for name, model in models.items():

        # ---- Fit model ----
        model.fit(X_train, y_train)

        # ---- Predictions ----
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        # ---- Prediction scores ----
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
        else:
            y_score = model.decision_function(X_test)

        # ---- Metrics ----
        train_acc = accuracy_score(y_train, y_pred_train)
        test_acc = accuracy_score(y_test, y_pred_test)

        precision = precision_score(y_test, y_pred_test, zero_division=0)
        recall = recall_score(y_test, y_pred_test, zero_division=0)
        f1 = f1_score(y_test, y_pred_test, zero_division=0)

        if len(np.unique(y_test)) > 1:
            auc = roc_auc_score(y_test, y_score)
        else:
            auc = np.nan

        ap = (average_precision_score(y_test, y_score) if np.any(y_test == 1) else np.nan)

        model_result = {
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": auc,

            # IMPORTANT: store raw outputs for later curves
            "y_test": y_test,
            "y_score": y_score,
            "average_precision": ap
        }

        # ---- Optional ROC curve ----
        if compute_roc_curve and len(np.unique(y_test)) > 1:
            fpr, tpr, _ = roc_curve(y_test, y_score)
            model_result["fpr"] = fpr
            model_result["tpr"] = tpr

        # ---- Optional PR curve ----
        if compute_pr_curve:
            precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_score)
            model_result["precision_curve"] = precision_curve
            model_result["recall_curve"] = recall_curve

        results[name] = model_result

        #print(f"{name} Finished.")

    return results


### The overall grand PPI benchmark function

def LOCO_benchmark(cancer_complexes, Ten_positive_controls, Ten_negative_controls,
                   datasets, specs, pairs, output_dir, pVn):
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    
    all_complexes = list(set(cancer_complexes["Complex Name"]))
    # All performance with ten fold positive and negatives
    for complex_name in all_complexes:
        print(f'It is the turn for {complex_name}')

        ten_model_performance = {}

        for i in range(10):
            trial_key = f"Trial{i + 1}"
            ten_model_performance[trial_key] = {}

            #print(f"Now, we are processing trial {i + 1}")

            pc_key = f"positive_control_{i + 1}"
            nc_key = f"negative_control_{i + 1}"

            positive_df = convert2genePairDF(
                Ten_positive_controls[pc_key], "positive"
            )
            negative_df = convert2genePairDF(
                Ten_negative_controls[nc_key], "negative"
            )

            demo_train, demo_test = QuantificationAPreparation(
                complex_name,
                positive_df,
                negative_df,
                datasets=datasets,
                specs=specs,
                pairwise_feature_space=pairs,
                pVn = pVn
            )

            for method in ["pdm", "pearson", "spearman", "mi", "bicor"]:
                prepared = dataPreparationAfeatureSelection(
                    pairs, demo_train, demo_test, method
                )

                if prepared is None:
                    ten_model_performance[trial_key][method] = None
                    continue

                X_train, X_test, y_train, y_test = prepared

                ten_model_performance[trial_key][method] = modelFitting(
                    X_train,
                    y_train,
                    X_test,
                    y_test,
                    compute_roc_curve=True,
                    compute_pr_curve=True,
                )

        safe_name = re.sub(r"[^A-Za-z0-9_-]", "", complex_name.replace(" ", "_"))
        output_path = output_dir / f"{safe_name}_allPerformance.pkl"
        with output_path.open("wb") as f:
            pickle.dump(ten_model_performance, f)

       
        print(f"Saved results for {complex_name}")


