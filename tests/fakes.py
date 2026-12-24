"""Fakes for the model and the language-model client: no test loads TensorFlow or the network."""

import io

import numpy as np
from PIL import Image


class FakeModel:
    """Stands in for a Keras model: returns a fixed (1, 2) output and records its inputs."""

    def __init__(self, ulcer_probability=0.9):
        self.output = np.array([[ulcer_probability, 1.0 - ulcer_probability]], dtype=np.float32)
        self.batches = []

    def predict(self, batch, verbose=0):
        self.batches.append(batch)
        return self.output


class FakeClassifier:
    """Stands in for UlcerClassifier in route tests."""

    def __init__(self, probability=0.9, error=None):
        self.probability = probability
        self.error = error
        self.images = []

    def predict(self, image):
        if self.error is not None:
            raise self.error
        self.images.append(image)
        return self.probability


class FakeLLM:
    """Stands in for OpenRouterClient in route tests."""

    def __init__(self, configured=True, reply="chat reply", analysis="photo analysis", error=None):
        self.is_configured = configured
        self.reply = reply
        self.analysis = analysis
        self.error = error
        self.chat_calls = []
        self.image_calls = []

    def chat(self, message, context=None):
        self.chat_calls.append((message, context))
        if self.error is not None:
            raise self.error
        return self.reply

    def describe_image(self, jpeg_bytes):
        self.image_calls.append(jpeg_bytes)
        if self.error is not None:
            raise self.error
        return self.analysis


def make_image_bytes(image_format="JPEG", size=(320, 240), mode="RGB", colour=None):
    """Encode a generated single-colour image in memory."""
    if colour is None:
        colour = (200, 120, 90, 255)[: len(mode)] if mode != "L" else 128
    buffer = io.BytesIO()
    Image.new(mode, size, colour).save(buffer, format=image_format)
    return buffer.getvalue()
