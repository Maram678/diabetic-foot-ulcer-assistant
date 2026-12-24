"""Application settings, read from environment variables."""

import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# The value shipped in .env.example. A key that still equals it counts as missing.
PLACEHOLDER_API_KEY = "your_api_key_here"

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}


@dataclass(frozen=True)
class Settings:
    """Everything the app can be configured with. Defaults match the delivered app."""

    openrouter_api_key: str | None = None
    openrouter_url: str = "https://openrouter.ai/api/v1/chat/completions"
    chat_model: str = "google/gemini-2.0-flash-exp:free"
    vision_model: str = "google/gemini-pro-vision"
    max_tokens: int = 800
    temperature: float = 0.7
    top_p: float = 0.9
    request_timeout: float = 30.0
    app_url: str = "http://localhost:5000"
    app_title: str = "Diabetic Foot Assistant"
    model_path: str = "models/dfu_classifier.h5"
    image_size: int = 224
    max_upload_mb: int = 8
    max_image_pixels: int = 40_000_000
    max_context_messages: int = 20
    max_message_chars: int = 4000
    vision_analysis: bool = True
    log_level: str = "INFO"

    @property
    def api_key_configured(self) -> bool:
        """True when a real API key (not empty, not the placeholder) is set."""
        key = (self.openrouter_api_key or "").strip()
        return bool(key) and key != PLACEHOLDER_API_KEY

    @classmethod
    def from_env(cls, env=None) -> "Settings":
        """Build settings from a mapping of environment variables (default: os.environ)."""
        env = os.environ if env is None else env
        defaults = cls()
        return cls(
            openrouter_api_key=_text(env, "OPENROUTER_API_KEY", None),
            openrouter_url=_text(env, "OPENROUTER_URL", defaults.openrouter_url),
            chat_model=_text(env, "CHAT_MODEL", defaults.chat_model),
            vision_model=_text(env, "VISION_MODEL", defaults.vision_model),
            max_tokens=_number(env, "MAX_TOKENS", defaults.max_tokens, int),
            temperature=_number(env, "TEMPERATURE", defaults.temperature, float),
            top_p=_number(env, "TOP_P", defaults.top_p, float),
            request_timeout=_number(env, "OPENROUTER_TIMEOUT", defaults.request_timeout, float),
            app_url=_text(env, "APP_URL", defaults.app_url),
            app_title=_text(env, "APP_TITLE", defaults.app_title),
            model_path=_text(env, "MODEL_PATH", defaults.model_path),
            image_size=_number(env, "IMAGE_SIZE", defaults.image_size, int),
            max_upload_mb=_number(env, "MAX_UPLOAD_MB", defaults.max_upload_mb, int),
            max_image_pixels=_number(env, "MAX_IMAGE_PIXELS", defaults.max_image_pixels, int),
            max_context_messages=_number(
                env, "MAX_CONTEXT_MESSAGES", defaults.max_context_messages, int
            ),
            max_message_chars=_number(env, "MAX_MESSAGE_CHARS", defaults.max_message_chars, int),
            vision_analysis=_flag(env, "VISION_ANALYSIS", defaults.vision_analysis),
            log_level=_text(env, "LOG_LEVEL", defaults.log_level).upper(),
        )


def load_env_file(path=".env") -> bool:
    """Load variables from a .env file when python-dotenv is installed. Returns True if loaded."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        logger.debug("python-dotenv is not installed; using the process environment only")
        return False
    return bool(load_dotenv(path))


def _text(env, name, default):
    value = env.get(name)
    if value is None or not value.strip():
        return default
    return value.strip()


def _number(env, name, default, cast):
    value = env.get(name)
    if value is None or not value.strip():
        return default
    try:
        number = cast(value)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if number < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return number


def _flag(env, name, default):
    value = env.get(name)
    if value is None or not value.strip():
        return default
    lowered = value.strip().lower()
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be true or false, got {value!r}")
