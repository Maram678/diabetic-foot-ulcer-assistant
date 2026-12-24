"""Flask application: the chat page, the chat endpoint and the photo endpoint.

Run locally with `python -m rafiqi.app`, or in production with gunicorn (see Procfile).
"""

import logging
import os

from flask import Flask, jsonify, render_template, request

from rafiqi import messages_ar as text
from rafiqi.chat import chat_reply
from rafiqi.classifier import (
    InvalidImageError,
    ModelUnavailableError,
    UlcerClassifier,
    encode_jpeg,
    label_for,
    open_uploaded_image,
    severity_band,
)
from rafiqi.config import Settings, load_env_file
from rafiqi.llm import LLMError, OpenRouterClient

logger = logging.getLogger(__name__)


def create_app(settings=None, classifier=None, llm=None) -> Flask:
    """Build the app. Tests pass fakes for the classifier and the language-model client."""
    if settings is None:
        load_env_file()
        settings = Settings.from_env()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # The classifier is created here but the model file is only read on the first upload, so
    # the chat keeps working when the model is absent.
    classifier = classifier or UlcerClassifier(settings.model_path, settings.image_size)
    llm = llm or OpenRouterClient(settings)
    if not settings.api_key_configured:
        logger.warning("OPENROUTER_API_KEY is not set; chat and photo analysis will not work")

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024

    def error(message, status):
        return jsonify({"error": message}), status

    @app.get("/")
    def home():
        """Serve the chat page."""
        return render_template("index.html")

    @app.post("/predict")
    def predict():
        """Classify an uploaded foot photo and, unless disabled, add a written description."""
        upload = request.files.get("image")
        data = upload.read() if upload is not None else b""
        if not data:
            return error(text.ERROR_NO_IMAGE, 400)
        try:
            image = open_uploaded_image(data, settings.max_image_pixels)
        except InvalidImageError as problem:
            logger.info("Rejected upload: %s", problem)
            return error(text.ERROR_IMAGE_PROCESSING, 400)
        if settings.vision_analysis and not llm.is_configured:
            return error(text.CHAT_ERROR_REPLIES["not_configured"], 503)

        try:
            probability = classifier.predict(image)
        except ModelUnavailableError as problem:
            logger.error("Classifier unavailable: %s", problem)
            return error(text.ERROR_PREDICT_FAILED, 503)
        except Exception:
            logger.exception("Classification failed")
            return error(text.ERROR_PREDICT_FAILED, 500)

        analysis = ""
        if settings.vision_analysis:
            try:
                analysis = llm.describe_image(encode_jpeg(image))
            except LLMError as problem:
                logger.warning("Photo description failed: %s", problem)
                return error(text.ERROR_IMAGE_ANALYSIS, 502)
            except Exception:
                logger.exception("Photo description failed")
                return error(text.ERROR_PREDICT_FAILED, 500)

        return jsonify(
            {
                "severity": text.SEVERITY_LABELS[severity_band(probability)],
                "confidence": probability,
                "label": label_for(probability),
                "detailed_analysis": analysis,
            }
        )

    @app.post("/chat")
    def chat():
        """Answer one chat message, given the conversation so far."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error(text.ERROR_BAD_REQUEST, 400)
        message = data.get("message")
        if message is None or message == "":
            return error(text.ERROR_EMPTY_MESSAGE, 400)
        if not isinstance(message, str) or len(message) > settings.max_message_chars:
            return error(text.ERROR_BAD_REQUEST, 400)
        if not message.strip():
            return error(text.ERROR_EMPTY_MESSAGE, 400)
        return jsonify({"response": chat_reply(message, data.get("context", []), llm)})

    @app.errorhandler(413)
    def request_too_large(_error):
        """Answer oversized requests with JSON, which is what the page expects."""
        is_upload = request.path == "/predict"
        return error(text.ERROR_IMAGE_PROCESSING if is_upload else text.ERROR_BAD_REQUEST, 413)

    return app


def main():
    """Start Flask's built-in server for local use. Debug mode stays off."""
    app = create_app()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "10000"))
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
