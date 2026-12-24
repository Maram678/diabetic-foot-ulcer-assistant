"""Classify one image from the command line: python -m rafiqi.predict foot.jpg

Uses the same image checks, preprocessing and label mapping as the web app.
"""

import argparse
from pathlib import Path

from rafiqi.classifier import UlcerClassifier, label_for, open_uploaded_image
from rafiqi.config import Settings, load_env_file


def predict_file(image_path, model_path, image_size=224, classifier=None):
    """Return (label, ulcer_probability) for an image file."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"image not found: {image_path}")
    classifier = classifier or UlcerClassifier(model_path, image_size)
    probability = classifier.predict(open_uploaded_image(image_path.read_bytes()))
    return label_for(probability), probability


if __name__ == "__main__":
    load_env_file()
    defaults = Settings.from_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--model", default=defaults.model_path, help="Keras model file")
    arguments = parser.parse_args()
    label, probability = predict_file(arguments.image, arguments.model, defaults.image_size)
    print(f"{label} (ulcer probability {probability:.4f})")
