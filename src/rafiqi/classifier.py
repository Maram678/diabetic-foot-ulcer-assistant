"""Image checks, preprocessing and the ulcer classifier wrapper used by the web app.

TensorFlow is imported only when the model is first needed, so the app starts (and the tests
run) without it.
"""

import io
import logging
import threading
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Class folders of the dataset in alphabetical order, which is the index order Keras assigns
# when labels are inferred from folder names. The app reads output column ULCER_INDEX as the
# ulcer probability, so the training code refuses any other order.
CLASS_NAMES = ("Abnormal(Ulcer)", "Normal(Healthy skin)")
ULCER_INDEX = 0
LABELS = ("ulcer", "healthy")

# The page treats a probability above this as "possible ulcer".
ULCER_THRESHOLD = 0.5

# Upper bounds of the bands behind the `severity` field of /predict, as in the delivered app.
SEVERITY_BANDS = ((0.3, "none"), (0.6, "possible"), (0.8, "moderate"))

ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "BMP"}


class InvalidImageError(ValueError):
    """The uploaded bytes are not an image this app accepts."""


class ModelUnavailableError(RuntimeError):
    """The classifier could not be loaded (missing file or missing TensorFlow)."""


def open_uploaded_image(data: bytes, max_pixels: int = 40_000_000) -> Image.Image:
    """Decode uploaded bytes in memory and return an RGB image.

    Only the file content is trusted: the client's file name and content type are ignored,
    and nothing is written to disk.
    """
    if not data:
        raise InvalidImageError("empty upload")
    try:
        image = Image.open(io.BytesIO(data))
        if image.format not in ALLOWED_FORMATS:
            raise InvalidImageError(f"unsupported image format: {image.format}")
        if image.width * image.height > max_pixels:
            raise InvalidImageError(f"image too large: {image.width}x{image.height}")
        return image.convert("RGB")
    except InvalidImageError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise InvalidImageError(f"not a readable image: {error}") from error


def preprocess_image(image: Image.Image, image_size: int = 224) -> np.ndarray:
    """Turn an image into a float32 batch of shape (1, size, size, 3) with values in 0-255.

    The values are deliberately not rescaled: Keras EfficientNet models normalise their input
    inside the network.
    """
    resized = image.convert("RGB").resize((image_size, image_size))
    return np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)


def encode_jpeg(image: Image.Image) -> bytes:
    """Re-encode an image as JPEG. Re-encoding also drops EXIF metadata such as GPS position."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG")
    return buffer.getvalue()


def ulcer_probability(prediction) -> float:
    """Read the ulcer probability from a model output of shape (1, 2)."""
    scores = np.asarray(prediction, dtype=np.float64)
    if scores.shape != (1, len(CLASS_NAMES)):
        raise ValueError(
            f"expected a model output of shape (1, {len(CLASS_NAMES)}) ordered as {CLASS_NAMES}, "
            f"got shape {scores.shape}"
        )
    return float(scores[0, ULCER_INDEX])


def label_for(probability: float) -> str:
    """Map an ulcer probability to 'ulcer' or 'healthy'."""
    return LABELS[0] if probability > ULCER_THRESHOLD else LABELS[1]


def severity_band(probability: float) -> str:
    """Name the band of an ulcer probability: none, possible, moderate or severe.

    The bands grade the classifier's confidence that an ulcer is present. They are not a
    clinical severity scale.
    """
    for upper_bound, name in SEVERITY_BANDS:
        if probability < upper_bound:
            return name
    return "severe"


def load_keras_model(path):
    """Load a saved Keras model. Imports TensorFlow on first use."""
    try:
        from tensorflow.keras.models import load_model
    except ImportError as error:
        raise ModelUnavailableError(
            "TensorFlow is not installed; install it to classify images"
        ) from error
    # The model is only used for inference, so the saved optimizer state is not needed.
    return load_model(str(path), compile=False)


class UlcerClassifier:
    """Loads the classifier on first use and returns ulcer probabilities for images."""

    def __init__(self, model_path, image_size: int = 224, loader=load_keras_model):
        self.model_path = Path(model_path)
        self.image_size = image_size
        self._loader = loader
        self._model = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """True once the model has been read from disk."""
        return self._model is not None

    def load(self):
        """Load the model once, with an explicit error when the file is missing."""
        with self._lock:
            if self._model is None:
                if not self.model_path.is_file():
                    raise ModelUnavailableError(
                        f"model file not found: {self.model_path}. The trained model is not part "
                        "of the repository; set MODEL_PATH to a Keras model file."
                    )
                logger.info("Loading classifier from %s", self.model_path)
                self._model = self._loader(self.model_path)
        return self._model

    def predict(self, image: Image.Image) -> float:
        """Return the probability that the image shows an ulcer."""
        model = self.load()
        batch = preprocess_image(image, self.image_size)
        return ulcer_probability(model.predict(batch, verbose=0))
