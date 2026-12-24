"""Grad-CAM boxes around the regions that drive a prediction.

    python -m rafiqi.training.gradcam --config configs/default.yaml

Without --image, the first ulcer image of the held-out test split is used.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rafiqi.classifier import CLASS_NAMES, ULCER_INDEX, load_keras_model, preprocess_image
from rafiqi.training.data import load_split, resolve_paths
from rafiqi.training.train import MODEL_FILE, SPLIT_FILE
from rafiqi.training.utils import load_config


def normalise_heatmap(heatmap):
    """Keep positive activations and scale them to 0-1. An all-zero map stays all zero."""
    heatmap = np.maximum(np.asarray(heatmap, dtype=np.float32), 0.0)
    peak = float(heatmap.max()) if heatmap.size else 0.0
    return heatmap / peak if peak > 0 else heatmap


def compute_heatmap(model, image_batch, last_conv_layer="top_conv", class_index=None):
    """Grad-CAM heatmap of one image for a class (default: the predicted class).

    Returns (heatmap, class_index); the heatmap has the spatial size of the chosen layer.
    """
    import tensorflow as tf

    grad_model = tf.keras.Model(
        model.inputs, [model.get_layer(last_conv_layer).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(image_batch, training=False)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        class_score = predictions[:, class_index]
    gradients = tape.gradient(class_score, conv_output)
    channel_weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_output[0] @ channel_weights[..., tf.newaxis])
    return normalise_heatmap(heatmap.numpy()), class_index


def heatmap_boxes(heatmap, width, height, threshold=0.3):
    """Bounding boxes (x, y, w, h) of the heatmap regions above a threshold, in image pixels."""
    import cv2

    resized = cv2.resize(np.asarray(heatmap, dtype=np.float32), (width, height))
    mask = (resized > threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [tuple(int(value) for value in cv2.boundingRect(contour)) for contour in contours]


def draw_boxes(image, boxes, colour=(255, 0, 0), line_width=2):
    """Return a copy of the image with the boxes drawn on it."""
    result = image.convert("RGB").copy()
    canvas = ImageDraw.Draw(result)
    for x, y, w, h in boxes:
        canvas.rectangle([x, y, x + w, y + h], outline=colour, width=line_width)
    return result


def default_test_image(config):
    """Path of the first ulcer image in the saved test split."""
    output_dir = Path(config["training"]["output_dir"])
    subset = load_split(output_dir / SPLIT_FILE)["splits"]["test"]
    ulcer_paths = [
        path for path, label in zip(subset["paths"], subset["labels"]) if label == ULCER_INDEX
    ]
    if not ulcer_paths:
        raise ValueError("the test split has no ulcer images")
    return resolve_paths(config["data"]["root"], ulcer_paths[:1])[0]


def explain(config, image_path=None, model_path=None, output_path=None):
    """Save a copy of one image with Grad-CAM boxes and return the predicted class name."""
    output_dir = Path(config["training"]["output_dir"])
    model_path = Path(model_path or output_dir / MODEL_FILE)
    if not model_path.is_file():
        raise FileNotFoundError(f"model file not found: {model_path}. Train a model first.")
    image_path = Path(image_path or default_test_image(config))
    if not image_path.is_file():
        raise FileNotFoundError(f"image not found: {image_path}")
    size = config["data"]["image_size"]
    settings = config["gradcam"]

    image = Image.open(image_path).convert("RGB").resize((size, size))
    model = load_keras_model(model_path)
    heatmap, class_index = compute_heatmap(
        model, preprocess_image(image, size), settings["last_conv_layer"]
    )
    boxes = heatmap_boxes(heatmap, size, size, settings["threshold"])
    output_path = Path(output_path or output_dir / "gradcam.png")
    draw_boxes(image, boxes).save(output_path)
    print(f"{image_path}: predicted {CLASS_NAMES[class_index]}, {len(boxes)} region(s)")
    print(f"Saved {output_path}")
    return CLASS_NAMES[class_index]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--image", default=None, help="image to explain (default: a test image)")
    parser.add_argument("--model", default=None, help="model file (default: the training output)")
    parser.add_argument("--output", default=None, help="where to save the annotated image")
    arguments = parser.parse_args()
    explain(load_config(arguments.config), arguments.image, arguments.model, arguments.output)
