"""Evaluate a trained model on a held-out split: python -m rafiqi.training.evaluate"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from rafiqi.classifier import load_keras_model
from rafiqi.training.data import SPLIT_NAMES, build_dataset, load_split, resolve_paths
from rafiqi.training.train import MODEL_FILE, SPLIT_FILE
from rafiqi.training.utils import load_config


def compute_metrics(y_true, y_pred, class_names):
    """Accuracy, weighted and per-class precision/recall/F1, and the confusion matrix."""
    class_ids = list(range(len(class_names)))
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, average="weighted", zero_division=0
    )
    per_class = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, average=None, zero_division=0
    )
    return {
        "num_images": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "per_class": {
            name: {
                "precision": float(per_class[0][index]),
                "recall": float(per_class[1][index]),
                "f1": float(per_class[2][index]),
                "support": int(per_class[3][index]),
            }
            for index, name in enumerate(class_names)
        },
        # Rows are true classes, columns are predicted classes.
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_ids).tolist(),
    }


def save_confusion_matrix(matrix, class_names, path):
    """Save the confusion matrix as an image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(class_names)), labels=class_names, rotation=20, ha="right")
    axis.set_yticks(range(len(class_names)), labels=class_names)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            colour = "white" if matrix[row, column] > threshold else "black"
            axis.text(column, row, int(matrix[row, column]), ha="center", va="center", color=colour)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def evaluate(config, model_path=None, split_name="test"):
    """Score the saved model on one subset of the saved split and write the metrics to disk."""
    output_dir = Path(config["training"]["output_dir"])
    model_path = Path(model_path or output_dir / MODEL_FILE)
    if not model_path.is_file():
        raise FileNotFoundError(f"model file not found: {model_path}. Train a model first.")
    split = load_split(output_dir / SPLIT_FILE)
    subset = split["splits"][split_name]
    data = config["data"]
    dataset = build_dataset(
        resolve_paths(data["root"], subset["paths"]),
        subset["labels"],
        data["image_size"],
        data["batch_size"],
    )

    model = load_keras_model(model_path)
    predictions = np.argmax(model.predict(dataset, verbose=0), axis=1)
    metrics = {
        "split": split_name,
        **compute_metrics(subset["labels"], predictions, split["class_names"]),
    }

    (output_dir / f"metrics_{split_name}.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    save_confusion_matrix(
        metrics["confusion_matrix"],
        split["class_names"],
        output_dir / f"confusion_matrix_{split_name}.png",
    )
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default=None, help="model file (default: the training output)")
    parser.add_argument("--split", default="test", choices=SPLIT_NAMES)
    arguments = parser.parse_args()
    evaluate(load_config(arguments.config), arguments.model, arguments.split)
