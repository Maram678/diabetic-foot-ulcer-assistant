"""Shared fixtures."""

import pytest

from rafiqi.config import Settings


@pytest.fixture
def settings():
    return Settings(openrouter_api_key="test-key", model_path="does/not/exist.h5")
