"""Train the classifier: python -m rafiqi.training.train --config configs/default.yaml"""

import argparse
import json
from pathlib import Path

from rafiqi.training.data import (
    SPLIT_NAMES,
    build_dataset,
    check_class_names,
    grouped_split,
    list_image_files,
    load_groups,
    resolve_paths,
    save_split,
    stratified_split,
)
from rafiqi.training.model import build_model
from rafiqi.training.utils import (
    check_can_save_model,
    check_training_settings,
    load_config,
    set_seed,
)

MODEL_FILE = "dfu_classifier.h5"
SPLIT_FILE = "split.json"
HISTORY_FILE = "history.json"


def make_split(data, paths, labels, seed):
    """The per-image stratified split, or with `split: grouped` a split by source photo."""
    method = data.get("split", "stratified")
    if method == "stratified":
        return stratified_split(labels, data["val_size"], data["test_size"], seed)
    if method == "grouped":
        groups = load_groups(data["groups_file"], paths)
        return grouped_split(labels, groups, data["val_size"], data["test_size"], seed)
    raise ValueError(f"unknown split method: {method!r} (use 'stratified' or 'grouped')")


def build_callbacks(settings, model_path):
    """Callbacks that lower the learning rate on a plateau, stop early and keep the best model."""
    from tensorflow.keras import callbacks

    return [
        callbacks.ReduceLROnPlateau(
            monitor="val_accuracy", factor=settings["lr_factor"], patience=settings["lr_patience"]
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=settings["early_stopping_patience"],
            restore_best_weights=True,
        ),
        callbacks.ModelCheckpoint(str(model_path), monitor="val_accuracy", save_best_only=True),
    ]


def train(config):
    """Split the data, train with early stopping and save the best model, split and history."""
    import tensorflow as tf

    data, settings, seed = config["data"], config["training"], config["seed"]
    check_training_settings(settings)
    check_can_save_model(tf.__version__)

    paths, labels, class_names = list_image_files(data["root"])
    check_class_names(class_names)
    split = make_split(data, paths, labels, seed)
    output_dir = Path(settings["output_dir"])
    record = save_split(output_dir / SPLIT_FILE, paths, labels, class_names, split, seed)
    print({name: len(split[name]) for name in SPLIT_NAMES}, "images per subset")

    set_seed(seed)
    datasets = {
        name: build_dataset(
            resolve_paths(data["root"], record["splits"][name]["paths"]),
            record["splits"][name]["labels"],
            data["image_size"],
            data["batch_size"],
            training=name == "train",
            seed=seed,
        )
        for name in ("train", "val")
    }
    model = build_model(
        image_size=data["image_size"],
        num_classes=len(class_names),
        dropout=config["model"]["dropout"],
        learning_rate=settings["learning_rate"],
        weights=config["model"]["weights"],
    )
    model_path = output_dir / MODEL_FILE
    fit = model.fit(
        datasets["train"],
        validation_data=datasets["val"],
        epochs=settings["epochs"],
        callbacks=build_callbacks(settings, model_path),
        verbose=2,
    )

    history = {name: [float(value) for value in values] for name, values in fit.history.items()}
    (output_dir / HISTORY_FILE).write_text(json.dumps(history, indent=2), encoding="utf-8")
    best = max(history["val_accuracy"])
    print(f"Best validation accuracy {best:.4f}; model saved to {model_path}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    train(load_config(parser.parse_args().config))
