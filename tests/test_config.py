import pytest

from rafiqi.config import PLACEHOLDER_API_KEY, Settings


def test_defaults_match_the_delivered_app():
    settings = Settings.from_env({})
    assert settings.chat_model == "google/gemini-2.0-flash-exp:free"
    assert settings.vision_model == "google/gemini-pro-vision"
    assert (settings.max_tokens, settings.temperature, settings.top_p) == (800, 0.7, 0.9)
    assert settings.request_timeout == 30
    assert settings.model_path == "models/dfu_classifier.h5"
    assert settings.image_size == 224
    assert settings.vision_analysis is True
    assert settings.openrouter_api_key is None


def test_environment_overrides_defaults():
    settings = Settings.from_env(
        {
            "OPENROUTER_API_KEY": " abc123 ",
            "CHAT_MODEL": "vendor/chat-model",
            "VISION_MODEL": "vendor/vision-model",
            "MAX_TOKENS": "256",
            "TEMPERATURE": "0.2",
            "TOP_P": "0.5",
            "MODEL_PATH": "weights/custom.h5",
            "VISION_ANALYSIS": "false",
            "LOG_LEVEL": "debug",
        }
    )
    assert settings.openrouter_api_key == "abc123"
    assert settings.chat_model == "vendor/chat-model"
    assert settings.vision_model == "vendor/vision-model"
    assert (settings.max_tokens, settings.temperature, settings.top_p) == (256, 0.2, 0.5)
    assert settings.model_path == "weights/custom.h5"
    assert settings.vision_analysis is False
    assert settings.log_level == "DEBUG"


def test_blank_values_fall_back_to_defaults():
    settings = Settings.from_env({"MAX_TOKENS": "", "CHAT_MODEL": "  "})
    assert settings.max_tokens == 800
    assert settings.chat_model == "google/gemini-2.0-flash-exp:free"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("MAX_TOKENS", "many"),
        ("TEMPERATURE", "warm"),
        ("MAX_TOKENS", "-5"),
        ("VISION_ANALYSIS", "x"),
    ],
)
def test_invalid_values_name_the_variable(name, value):
    with pytest.raises(ValueError, match=name):
        Settings.from_env({name: value})


@pytest.mark.parametrize("key", [None, "", "   ", PLACEHOLDER_API_KEY])
def test_missing_or_placeholder_key_is_not_configured(key):
    assert Settings(openrouter_api_key=key).api_key_configured is False


def test_real_key_is_configured():
    assert Settings(openrouter_api_key="sk-test").api_key_configured is True
