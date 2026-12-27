"""Draw the README figures from the raw result files under results/.

    python scripts/plot_results.py

For every folder results/<run>/ that holds history.json and metrics_test.json, this writes
assets/curves_<run>.png (training and validation accuracy and loss per epoch) and
assets/confusion_<run>.png (confusion matrix on the test split).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
SHORT_NAMES = {"Abnormal(Ulcer)": "Ulcer", "Normal(Healthy skin)": "Healthy skin"}


def plot_curves(history, title, path):
    epochs = np.arange(1, len(history["loss"]) + 1)
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    for axis, metric, label in ((left, "accuracy", "Accuracy"), (right, "loss", "Loss")):
        axis.plot(epochs, history[metric], marker="o", markersize=3, label="Training")
        axis.plot(epochs, history[f"val_{metric}"], marker="o", markersize=3, label="Validation")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
        phases = history.get("phase", [])
        if "fine_tune" in phases:
            start = phases.index("fine_tune") + 0.5
            axis.axvline(start, color="grey", linestyle="--", linewidth=1)
            axis.text(start, axis.get_ylim()[1], " fine-tuning starts", va="top", fontsize=8)
    best = int(np.argmax(history["val_accuracy"])) + 1
    left.axvline(best, color="black", linestyle=":", linewidth=1)
    left.set_ylim(top=1.02)
    left.legend(loc="lower right")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def plot_confusion(metrics, title, path):
    matrix = np.asarray(metrics["confusion_matrix"])
    names = [SHORT_NAMES.get(name, name) for name in metrics["per_class"]]
    figure, axis = plt.subplots(figsize=(4.6, 4))
    axis.imshow(matrix, cmap="Blues", vmin=0)
    axis.set_xticks(range(len(names)), labels=names)
    axis.set_yticks(range(len(names)), labels=names)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            colour = "white" if matrix[row, column] > matrix.max() / 2 else "black"
            axis.text(column, row, int(matrix[row, column]), ha="center", va="center",
                      color=colour, fontsize=13)
    axis.set_title(title, fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def main():
    ASSETS.mkdir(exist_ok=True)
    for run in sorted(path for path in RESULTS.iterdir() if path.is_dir()):
        history_file, metrics_file = run / "history.json", run / "metrics_test.json"
        if not (history_file.is_file() and metrics_file.is_file()):
            continue
        info_file = run / "run_info.json"
        label = json.loads(info_file.read_text())["label"] if info_file.is_file() else run.name
        history = json.loads(history_file.read_text())
        metrics = json.loads(metrics_file.read_text())
        plot_curves(history, label, ASSETS / f"curves_{run.name}.png")
        plot_confusion(
            metrics,
            f"{label}\ntest split, {metrics['num_images']} patches",
            ASSETS / f"confusion_{run.name}.png",
        )
        print("wrote figures for", run.name)


if __name__ == "__main__":
    main()
