"""Configuration and seeding helpers for the training scripts."""

import random
from pathlib import Path

import numpy as np
import yaml


def load_config(path):
    """Read a YAML configuration file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"configuration file not found: {path}")
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed):
    """Seed Python, NumPy and TensorFlow. Call this before building datasets or the model."""
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def check_can_save_model(tensorflow_version):
    """Fail early on TensorFlow releases that cannot save a full EfficientNet model.

    In Keras 2.10 to 2.12 the EfficientNet input rescaling holds a tensor that cannot be
    written to the model file, so saving stops with "Unable to serialize ... to JSON".
    """
    major, minor = (int(part) for part in tensorflow_version.split(".")[:2])
    if (major, minor) < (2, 13):
        raise RuntimeError(
            f"TensorFlow {tensorflow_version} cannot save an EfficientNet model; "
            "use TensorFlow 2.13 to 2.15 for training"
        )


def check_training_settings(settings):
    """Reject callback settings under which the learning-rate reduction could never act."""
    lr_patience = settings["lr_patience"]
    stop_patience = settings["early_stopping_patience"]
    if lr_patience < 1 or stop_patience < 1:
        raise ValueError("lr_patience and early_stopping_patience must be at least 1")
    if lr_patience >= stop_patience:
        raise ValueError(
            f"lr_patience ({lr_patience}) must be smaller than early_stopping_patience "
            f"({stop_patience}); otherwise training stops in the same epoch in which the "
            "learning rate is first reduced"
        )
