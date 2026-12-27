"""File listing, the stratified train/validation/test split and the tf.data input pipeline."""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from rafiqi.classifier import CLASS_NAMES

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLIT_NAMES = ("train", "val", "test")


def list_image_files(root):
    """List the images under a folder that has one sub-folder per class.

    Returns (paths, labels, class_names). Paths are relative to `root` with forward slashes so
    a saved split can be reused on another machine. Classes are sorted by folder name, which
    is the label order Keras uses when it infers labels from folders.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"data folder not found: {root}. Download the dataset and set data.root in the "
            "configuration to the folder that holds one sub-folder per class."
        )
    class_names = sorted(entry.name for entry in root.iterdir() if entry.is_dir())
    if not class_names:
        raise ValueError(f"no class folders found in {root}")
    paths, labels = [], []
    for index, name in enumerate(class_names):
        files = sorted(
            entry.name
            for entry in (root / name).iterdir()
            if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ValueError(f"class folder has no images: {root / name}")
        paths.extend(f"{name}/{file_name}" for file_name in files)
        labels.extend([index] * len(files))
    return paths, labels, class_names


def check_class_names(class_names):
    """Fail when the folders would produce a label order the web app does not expect."""
    if tuple(class_names) != CLASS_NAMES:
        raise ValueError(
            f"expected the class folders {list(CLASS_NAMES)} but found {list(class_names)}. "
            "The web app reads output column 0 as the ulcer probability, so the label order "
            "must not change."
        )


def stratified_split(labels, val_size, test_size, seed):
    """Split indices into train/val/test with the class balance kept in every part.

    Returns a dict of sorted index lists. The same labels and seed always give the same split.
    """
    if not (0 < val_size < 1 and 0 < test_size < 1 and val_size + test_size < 1):
        raise ValueError("val_size and test_size must be positive and sum to less than 1")
    labels = np.asarray(labels)
    indices = np.arange(len(labels))
    train_val, test = train_test_split(
        indices, test_size=test_size, stratify=labels, random_state=seed
    )
    # val_size is a fraction of the whole dataset, so rescale it to the part that is left.
    train, val = train_test_split(
        train_val,
        test_size=val_size / (1 - test_size),
        stratify=labels[train_val],
        random_state=seed,
    )
    return {
        "train": sorted(train.tolist()),
        "val": sorted(val.tolist()),
        "test": sorted(test.tolist()),
    }


def grouped_split(labels, groups, val_size, test_size, seed):
    """Split indices into train/val/test so that no group is divided between two subsets.

    `groups` gives one group id per image, for example the source photo of each patch. Whole
    groups are assigned to the test part first and then to the validation part, with
    StratifiedGroupKFold keeping the class balance as close to the overall one as the groups
    allow. The fractions are therefore approximate: the test part is one of round(1/test_size)
    folds, and the validation part one of round((1 - test_size)/val_size) folds of the rest.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    if not (0 < val_size < 1 and 0 < test_size < 1 and val_size + test_size < 1):
        raise ValueError("val_size and test_size must be positive and sum to less than 1")
    labels, groups = np.asarray(labels), np.asarray(groups)
    if len(labels) != len(groups):
        raise ValueError("labels and groups must have the same length")
    indices = np.arange(len(labels))

    def one_fold(subset, n_splits):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        rest, held_out = next(splitter.split(subset, labels[subset], groups[subset]))
        return subset[rest], subset[held_out]

    train_val, test = one_fold(indices, max(2, round(1 / test_size)))
    train, val = one_fold(train_val, max(2, round((1 - test_size) / val_size)))
    return {
        "train": sorted(train.tolist()),
        "val": sorted(val.tolist()),
        "test": sorted(test.tolist()),
    }


def load_groups(path, paths):
    """Read a CSV with the columns `path,group` and return the group of every listed image.

    Fails when an image of the data folder has no group, so a stale file is noticed.
    """
    import csv

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"groups file not found: {path}")
    with open(path, encoding="utf-8", newline="") as file:
        mapping = {row["path"]: row["group"] for row in csv.DictReader(file)}
    missing = [image for image in paths if image not in mapping]
    if missing:
        raise ValueError(f"{len(missing)} image(s) have no group in {path}, e.g. {missing[0]}")
    return [mapping[image] for image in paths]


def save_split(path, paths, labels, class_names, split, seed):
    """Write the file list of every subset so evaluation uses exactly the held-out images."""
    record = {
        "seed": seed,
        "class_names": list(class_names),
        "splits": {
            name: {
                "paths": [paths[index] for index in split[name]],
                "labels": [int(labels[index]) for index in split[name]],
            }
            for name in SPLIT_NAMES
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def load_split(path):
    """Read a split file written by `save_split`."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"split file not found: {path}. Run the training script first; it writes the split."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_paths(root, relative_paths):
    """Turn the relative paths of a split into paths under the data folder."""
    root = Path(root)
    return [str(root / relative) for relative in relative_paths]


def build_dataset(paths, labels, image_size, batch_size, training=False, seed=0):
    """Create a batched tf.data pipeline of (image, label) with images in 0-255.

    Decoded images are cached before shuffling, so the training order changes every epoch.
    """
    import tensorflow as tf

    def load(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        return tf.image.resize(image, [image_size, image_size]), label

    dataset = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    dataset = dataset.map(load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        dataset = dataset.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
