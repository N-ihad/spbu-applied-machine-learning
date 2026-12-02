import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import pairwise_distances_argmin, silhouette_score
from threadpoolctl import threadpool_limits

from data import INTENTS, Dataset, synthetic_datasets, text_embeddings
from quantizers import Quantizer, refine, train_product

DATA_SEED = 42
TRAINING_SEEDS = (11, 29, 47)
METHODS = ("product", "additive", "tree")


def evaluate(model: Quantizer, test: np.ndarray, baseline_mse: float) -> dict:
    codes = model.encode(test)
    restored = model.decode(codes)
    mse = float(np.mean((test - restored) ** 2))
    return {
        "test_mse": mse,
        "test_nmse": mse / baseline_mse,
        "distinct_test_codes": int(np.unique(codes).size),
    }


def run_dataset(dataset: Dataset) -> dict:
    train, test = dataset.train, dataset.test
    baseline_mse = float(np.mean((test - train.mean(axis=0)) ** 2))
    result = {
        "n_train": len(train),
        "n_test": len(test),
        "dimension": train.shape[1],
        "train_mean_baseline_test_mse": baseline_mse,
    }
    if dataset.test_labels is not None:
        nearest = pairwise_distances_argmin(test, train)
        result["nearest_neighbor_same_label"] = float(
            (dataset.train_labels[nearest] == dataset.test_labels).mean()
        )
        result["test_silhouette_by_label"] = float(
            silhouette_score(test, dataset.test_labels, metric="euclidean")
        )

    runs = []
    for seed in TRAINING_SEEDS:
        product = train_product(train, seed)
        trial = {
            "seed": seed,
            "product": evaluate(product, test, baseline_mse),
        }
        trial["product"]["train_mse"] = float(
            np.mean((train - product.decode(product.encode(train))) ** 2)
        )
        for method in ("additive", "tree"):
            model, history = refine(train, product, method)
            metrics = evaluate(model, test, baseline_mse)
            metrics["training_steps"] = len(history) - 1
            metrics["train_mse"] = history[-1]
            if model.edges:
                metrics["tree_edges"] = model.edges
            trial[method] = metrics
        runs.append(trial)

    summary = {}
    for method in METHODS:
        errors = [trial[method]["test_mse"] for trial in runs]
        relative = [trial[method]["test_nmse"] for trial in runs]
        summary[method] = {
            "mean_test_mse": float(np.mean(errors)),
            "mean_test_nmse": float(np.mean(relative)),
            "sd_test_nmse": float(np.std(relative, ddof=1)),
        }
    result["summary"] = summary
    result["runs"] = runs
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare three 8-bit vector quantizers."
    )
    base = Path(__file__).resolve().parent
    parser.add_argument("--data-dir", type=Path, default=base / "data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = text_embeddings(args.data_dir)
    random, clusters = synthetic_datasets(
        len(text.train),
        len(text.test),
        text.train.shape[1],
        len(INTENTS),
        DATA_SEED,
    )
    results = {
        "bits_per_vector": 8,
        "data_seed": DATA_SEED,
        "training_seeds": TRAINING_SEEDS,
        "datasets": {},
    }
    with threadpool_limits(limits=1):
        for name, dataset in (
            ("random", random),
            ("clinc150", text),
            ("noisy_centers", clusters),
        ):
            results["datasets"][name] = run_dataset(dataset)
    serialized = json.dumps(
        results, ensure_ascii=False, indent=2, allow_nan=False
    )
    if args.output:
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
