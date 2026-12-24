import io

import numpy as np
import pytest
from fakes import FakeClassifier, FakeModel, make_image_bytes
from PIL import Image

from rafiqi.classifier import (
    CLASS_NAMES,
    ULCER_INDEX,
    InvalidImageError,
    ModelUnavailableError,
    UlcerClassifier,
    encode_jpeg,
    label_for,
    open_uploaded_image,
    preprocess_image,
    severity_band,
    ulcer_probability,
)
from rafiqi.predict import predict_file


def test_class_order_puts_ulcer_first():
    assert CLASS_NAMES == ("Abnormal(Ulcer)", "Normal(Healthy skin)")
    assert list(CLASS_NAMES) == sorted(CLASS_NAMES)
    assert CLASS_NAMES[ULCER_INDEX] == "Abnormal(Ulcer)"


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
def test_preprocess_shape_and_type(mode):
    batch = preprocess_image(Image.new(mode, (640, 360)), image_size=224)
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32


def test_preprocess_keeps_pixel_values_unscaled():
    white = preprocess_image(Image.new("RGB", (50, 80), (255, 255, 255)))
    assert white.min() == 255.0 and white.max() == 255.0
    colour = preprocess_image(Image.new("RGB", (50, 80), (10, 20, 30)), image_size=32)
    assert colour.shape == (1, 32, 32, 3)
    np.testing.assert_array_equal(colour[0, 0, 0], [10.0, 20.0, 30.0])


def test_ulcer_probability_reads_column_zero():
    assert ulcer_probability(np.array([[0.8, 0.2]])) == pytest.approx(0.8)
    assert ulcer_probability([[0.1, 0.9]]) == pytest.approx(0.1)


@pytest.mark.parametrize("bad", [[[0.7]], [0.7, 0.3], [[0.2, 0.3, 0.5]], [[0.6, 0.4], [0.1, 0.9]]])
def test_ulcer_probability_rejects_other_shapes(bad):
    with pytest.raises(ValueError, match="shape"):
        ulcer_probability(np.array(bad))


def test_label_mapping():
    assert label_for(0.51) == "ulcer"
    assert label_for(0.99) == "ulcer"
    assert label_for(0.5) == "healthy"
    assert label_for(0.02) == "healthy"


@pytest.mark.parametrize(
    ("probability", "band"),
    [
        (0.0, "none"),
        (0.29, "none"),
        (0.3, "possible"),
        (0.59, "possible"),
        (0.6, "moderate"),
        (0.79, "moderate"),
        (0.8, "severe"),
        (1.0, "severe"),
    ],
)
def test_severity_bands(probability, band):
    assert severity_band(probability) == band


def test_classifier_loads_lazily_and_once(tmp_path):
    model_file = tmp_path / "model.h5"
    model_file.write_bytes(b"not a real model")
    model = FakeModel(ulcer_probability=0.75)
    loads = []

    def loader(path):
        loads.append(path)
        return model

    classifier = UlcerClassifier(model_file, image_size=224, loader=loader)
    assert loads == [] and not classifier.is_loaded

    image = Image.new("RGB", (500, 400), (120, 60, 30))
    assert classifier.predict(image) == pytest.approx(0.75)
    assert classifier.predict(image) == pytest.approx(0.75)
    assert loads == [model_file]
    assert model.batches[0].shape == (1, 224, 224, 3)
    assert model.batches[0].dtype == np.float32


def test_fake_model_prediction_maps_to_labels(tmp_path):
    model_file = tmp_path / "model.h5"
    model_file.write_bytes(b"x")
    image = Image.new("RGB", (64, 64))
    for probability, expected in [(0.93, "ulcer"), (0.07, "healthy")]:
        classifier = UlcerClassifier(model_file, loader=lambda _path, p=probability: FakeModel(p))
        assert label_for(classifier.predict(image)) == expected


def test_missing_model_file_gives_a_clear_error(tmp_path):
    classifier = UlcerClassifier(tmp_path / "absent.h5", loader=lambda _path: FakeModel())
    with pytest.raises(ModelUnavailableError, match="MODEL_PATH"):
        classifier.predict(Image.new("RGB", (32, 32)))


@pytest.mark.parametrize("image_format", ["JPEG", "PNG", "BMP"])
def test_open_uploaded_image_accepts_common_formats(image_format):
    image = open_uploaded_image(make_image_bytes(image_format))
    assert image.mode == "RGB" and image.size == (320, 240)


def test_open_uploaded_image_converts_transparency():
    assert open_uploaded_image(make_image_bytes("PNG", mode="RGBA")).mode == "RGB"


@pytest.mark.parametrize(
    "data", [b"", b"just some text", b"%PDF-1.4 fake", make_image_bytes()[:40]]
)
def test_open_uploaded_image_rejects_non_images(data):
    with pytest.raises(InvalidImageError):
        open_uploaded_image(data)


def test_open_uploaded_image_rejects_unlisted_formats_and_huge_images():
    with pytest.raises(InvalidImageError, match="format"):
        open_uploaded_image(make_image_bytes("GIF", mode="P", colour=3))
    with pytest.raises(InvalidImageError, match="large"):
        open_uploaded_image(make_image_bytes("PNG", size=(300, 300)), max_pixels=10_000)


def test_encode_jpeg_drops_metadata():
    source = Image.new("RGB", (40, 40), (5, 5, 5))
    exif = Image.Exif()
    exif[0x010E] = "patient name"
    with_metadata = io.BytesIO()
    source.save(with_metadata, format="JPEG", exif=exif)
    reopened = Image.open(io.BytesIO(with_metadata.getvalue()))
    assert reopened.getexif().get(0x010E) == "patient name"

    encoded = Image.open(io.BytesIO(encode_jpeg(reopened)))
    assert encoded.format == "JPEG"
    assert encoded.getexif().get(0x010E) is None


def test_predict_file_uses_the_app_pipeline(tmp_path):
    image_file = tmp_path / "foot.png"
    image_file.write_bytes(make_image_bytes("PNG", mode="RGBA"))
    classifier = FakeClassifier(0.8)
    assert predict_file(image_file, "unused.h5", classifier=classifier) == ("ulcer", 0.8)
    assert classifier.images[0].mode == "RGB"
    with pytest.raises(FileNotFoundError, match="image not found"):
        predict_file(tmp_path / "absent.jpg", "unused.h5", classifier=classifier)
