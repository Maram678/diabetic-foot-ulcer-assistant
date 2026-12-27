"""Tests for the parts of the training code that run without TensorFlow.

Model building, the tf.data pipeline, training and the Grad-CAM gradient step need TensorFlow
and are not exercised here.
"""

import importlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rafiqi.classifier import CLASS_NAMES, ULCER_INDEX
from rafiqi.training.data import (
    check_class_names,
    grouped_split,
    list_image_files,
    load_groups,
    load_split,
    resolve_paths,
    save_split,
    stratified_split,
)
from rafiqi.training.evaluate import compute_metrics, save_confusion_matrix
from rafiqi.training.gradcam import default_test_image, draw_boxes, normalise_heatmap
from rafiqi.training.train import append_history, make_split
from rafiqi.training.utils import check_can_save_model, check_training_settings, load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def make_dataset(root, counts):
    """Create tiny images in one folder per class, plus files the listing must skip."""
    for name, count in counts.items():
        folder = root / name
        folder.mkdir(parents=True)
        for index in range(count):
            Image.new("RGB", (8, 8), (index, index, index)).save(folder / f"{index}.jpg")
    (root / CLASS_NAMES[0] / "notes.txt").write_text("not an image", encoding="utf-8")
    (root / "readme.txt").write_text("not a class folder", encoding="utf-8")
    return root


def test_training_modules_import_without_tensorflow():
    for name in ("model", "train", "evaluate", "gradcam"):
        importlib.import_module(f"rafiqi.training.{name}")
    assert "tensorflow" not in sys.modules


def test_list_image_files_sorts_classes_and_skips_other_files(tmp_path):
    root = make_dataset(tmp_path / "Patches", {CLASS_NAMES[1]: 3, CLASS_NAMES[0]: 2})
    paths, labels, class_names = list_image_files(root)
    assert tuple(class_names) == CLASS_NAMES
    assert labels == [0, 0, 1, 1, 1]
    assert paths[0] == f"{CLASS_NAMES[0]}/0.jpg"
    assert all(not path.endswith(".txt") for path in paths)
    assert all((root / path).is_file() for path in paths)


def test_label_mapping_matches_the_app(tmp_path):
    root = make_dataset(tmp_path / "Patches", {name: 2 for name in CLASS_NAMES})
    paths, labels, class_names = list_image_files(root)
    check_class_names(class_names)
    ulcer_labels = {label for path, label in zip(paths, labels) if path.startswith("Abnormal")}
    assert ulcer_labels == {ULCER_INDEX}


def test_unexpected_class_folders_are_refused(tmp_path):
    root = make_dataset(tmp_path / "Patches", {"Healthy": 2, "Ulcer": 2, CLASS_NAMES[0]: 1})
    _, _, class_names = list_image_files(root)
    with pytest.raises(ValueError, match="label order"):
        check_class_names(class_names)


def test_missing_or_empty_data_folder_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="data.root"):
        list_image_files(tmp_path / "absent")
    with pytest.raises(ValueError, match="no class folders"):
        list_image_files(tmp_path)
    (tmp_path / "EmptyClass").mkdir()
    with pytest.raises(ValueError, match="no images"):
        list_image_files(tmp_path)


def test_split_is_disjoint_complete_and_stratified():
    labels = [0] * 500 + [1] * 555  # arbitrary class sizes
    split = stratified_split(labels, val_size=0.15, test_size=0.15, seed=0)
    train, val, test = (set(split[name]) for name in ("train", "val", "test"))
    assert not (train & val) and not (train & test) and not (val & test)
    assert train | val | test == set(range(len(labels)))
    assert len(test) == pytest.approx(0.15 * len(labels), abs=1)
    assert len(val) == pytest.approx(0.15 * len(labels), abs=1)

    overall = 500 / len(labels)
    for name in ("train", "val", "test"):
        counts = Counter(labels[index] for index in split[name])
        assert counts[0] / len(split[name]) == pytest.approx(overall, abs=0.01)


def test_split_is_reproducible_and_depends_on_the_seed():
    labels = [0] * 60 + [1] * 40
    first = stratified_split(labels, 0.15, 0.15, seed=0)
    assert first == stratified_split(labels, 0.15, 0.15, seed=0)
    assert first != stratified_split(labels, 0.15, 0.15, seed=1)


@pytest.mark.parametrize(("val_size", "test_size"), [(0.0, 0.2), (0.6, 0.5), (0.2, 1.0)])
def test_split_rejects_impossible_fractions(val_size, test_size):
    with pytest.raises(ValueError):
        stratified_split([0, 1] * 20, val_size, test_size, seed=0)


def test_split_file_round_trip(tmp_path):
    root = make_dataset(tmp_path / "Patches", {CLASS_NAMES[0]: 10, CLASS_NAMES[1]: 10})
    paths, labels, class_names = list_image_files(root)
    split = stratified_split(labels, 0.2, 0.2, seed=0)
    save_split(tmp_path / "out" / "split.json", paths, labels, class_names, split, seed=0)

    record = load_split(tmp_path / "out" / "split.json")
    assert record["class_names"] == list(CLASS_NAMES) and record["seed"] == 0
    all_paths = [
        path for name in ("train", "val", "test") for path in record["splits"][name]["paths"]
    ]
    assert sorted(all_paths) == sorted(paths)
    test_part = record["splits"]["test"]
    assert all(
        labels[paths.index(path)] == label
        for path, label in zip(test_part["paths"], test_part["labels"])
    )
    assert all(Path(path).is_file() for path in resolve_paths(root, test_part["paths"]))


def test_missing_split_file_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="training script"):
        load_split(tmp_path / "split.json")


def test_default_config_keeps_the_original_hyperparameters():
    config = load_config(CONFIG_PATH)
    assert config["seed"] == 0
    assert (config["data"]["image_size"], config["data"]["batch_size"]) == (224, 32)
    assert config["training"]["learning_rate"] == 0.001
    assert config["training"]["epochs"] == 200
    assert config["training"]["early_stopping_patience"] == 8
    assert config["model"] == {"weights": "imagenet", "dropout": 0.4}
    check_training_settings(config["training"])


def test_missing_config_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="configuration"):
        load_config(tmp_path / "absent.yaml")


def test_equal_patience_values_are_refused():
    # The original notebook used 8 for both, so the learning rate could never drop in time.
    with pytest.raises(ValueError, match="smaller"):
        check_training_settings({"lr_patience": 8, "early_stopping_patience": 8})
    with pytest.raises(ValueError):
        check_training_settings({"lr_patience": 0, "early_stopping_patience": 8})


@pytest.mark.parametrize("version", ["2.10.0", "2.12.0", "2.12.1"])
def test_tensorflow_versions_that_cannot_save_efficientnet_are_refused(version):
    with pytest.raises(RuntimeError, match="2.13"):
        check_can_save_model(version)


@pytest.mark.parametrize("version", ["2.13.0", "2.15.1", "2.16.0-rc0"])
def test_newer_tensorflow_versions_are_accepted(version):
    check_can_save_model(version)


def test_compute_metrics_on_known_predictions():
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 1, 1, 1, 1, 1, 0]
    metrics = compute_metrics(y_true, y_pred, list(CLASS_NAMES))
    assert metrics["num_images"] == 10
    assert metrics["accuracy"] == pytest.approx(0.8)
    assert metrics["confusion_matrix"] == [[3, 1], [1, 5]]
    ulcer = metrics["per_class"]["Abnormal(Ulcer)"]
    assert ulcer["recall"] == pytest.approx(0.75) and ulcer["support"] == 4
    assert metrics["weighted_recall"] == pytest.approx(0.8)
    json.dumps(metrics)


def test_compute_metrics_when_a_class_is_never_predicted():
    metrics = compute_metrics([0, 1, 1], [1, 1, 1], list(CLASS_NAMES))
    assert metrics["per_class"]["Abnormal(Ulcer)"]["precision"] == 0.0
    assert metrics["confusion_matrix"] == [[0, 1], [0, 2]]


def test_confusion_matrix_image_is_written(tmp_path):
    path = tmp_path / "matrix.png"
    save_confusion_matrix([[3, 1], [1, 5]], list(CLASS_NAMES), path)
    assert Image.open(path).format == "PNG"


def test_normalise_heatmap():
    heatmap = normalise_heatmap(np.array([[-2.0, 1.0], [4.0, 0.0]]))
    np.testing.assert_allclose(heatmap, [[0.0, 0.25], [1.0, 0.0]])
    flat = normalise_heatmap(np.zeros((7, 7)))
    assert not np.isnan(flat).any() and flat.max() == 0.0
    assert normalise_heatmap(-np.ones((3, 3))).max() == 0.0


def test_draw_boxes_marks_the_outline_and_keeps_the_original():
    image = Image.new("RGB", (20, 20), (0, 0, 0))
    boxed = draw_boxes(image, [(5, 5, 8, 8)], line_width=1)
    assert boxed.getpixel((5, 5)) == (255, 0, 0)
    assert boxed.getpixel((9, 9)) == (0, 0, 0)
    assert image.getpixel((5, 5)) == (0, 0, 0)


def test_gradcam_defaults_to_an_ulcer_image_from_the_test_split(tmp_path):
    root = make_dataset(tmp_path / "Patches", {CLASS_NAMES[0]: 10, CLASS_NAMES[1]: 10})
    paths, labels, class_names = list_image_files(root)
    split = stratified_split(labels, 0.2, 0.2, seed=0)
    record = save_split(tmp_path / "out" / "split.json", paths, labels, class_names, split, 0)
    config = {"data": {"root": str(root)}, "training": {"output_dir": str(tmp_path / "out")}}

    chosen = Path(default_test_image(config))
    relative = chosen.relative_to(root).as_posix()
    assert relative in record["splits"]["test"]["paths"]
    assert relative not in record["splits"]["train"]["paths"]
    assert relative.startswith(CLASS_NAMES[ULCER_INDEX])


def test_grouped_split_keeps_every_group_in_one_subset():
    rng = np.random.default_rng(0)
    groups = [f"photo{index // 7}" for index in range(700)]  # 100 photos, 7 patches each
    labels = [int(rng.random() < 0.5) for _ in groups]
    split = grouped_split(labels, groups, val_size=0.15, test_size=0.15, seed=0)
    train, val, test = (set(split[name]) for name in ("train", "val", "test"))
    assert not (train & val) and not (train & test) and not (val & test)
    assert train | val | test == set(range(len(labels)))
    owners = {}
    for name in ("train", "val", "test"):
        for index in split[name]:
            assert owners.setdefault(groups[index], name) == name
    assert 0.10 < len(test) / len(labels) < 0.20
    assert 0.10 < len(val) / len(labels) < 0.20
    assert split == grouped_split(labels, groups, 0.15, 0.15, seed=0)


def test_groups_file_must_cover_every_image(tmp_path):
    path = tmp_path / "groups.csv"
    path.write_text("path,group\na/1.jpg,p1\na/2.jpg,p1\nb/1.jpg,p2\n", encoding="utf-8")
    assert load_groups(path, ["a/2.jpg", "b/1.jpg"]) == ["p1", "p2"]
    with pytest.raises(ValueError, match="no group"):
        load_groups(path, ["a/1.jpg", "b/9.jpg"])
    with pytest.raises(FileNotFoundError):
        load_groups(tmp_path / "absent.csv", [])


def test_unknown_split_method_is_refused():
    with pytest.raises(ValueError, match="unknown split"):
        make_split({"split": "random", "val_size": 0.15, "test_size": 0.15}, [], [], 0)


def test_history_of_two_phases_is_joined_with_phase_and_learning_rate():
    history = {}
    append_history(history, {"loss": [1.0, 0.8], "val_accuracy": [0.5, 0.6]}, "head", 1e-3)
    append_history(
        history,
        {"loss": [0.5], "val_accuracy": [0.9], "learning_rate": [1e-5]},
        "fine_tune",
        1e-4,
    )
    assert history["loss"] == [1.0, 0.8, 0.5]
    assert history["phase"] == ["head", "head", "fine_tune"]
    assert history["learning_rate"] == [1e-3, 1e-3, 1e-5]
    json.dumps(history)


@pytest.mark.parametrize("name", ["grouped.yaml", "grouped_head_first.yaml"])
def test_extra_configs_keep_the_model_and_use_the_committed_groups(name):
    config = load_config(CONFIG_PATH.parent / name)
    default = load_config(CONFIG_PATH)
    assert config["model"] == default["model"]
    assert config["data"]["split"] == "grouped"
    groups_file = CONFIG_PATH.parents[1] / config["data"]["groups_file"]
    assert groups_file.is_file()
    check_training_settings(config["training"])
