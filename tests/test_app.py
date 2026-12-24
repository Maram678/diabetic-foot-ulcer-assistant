"""Route tests with the Flask test client and fakes for the classifier and the language model."""

import io
import sys
from dataclasses import replace

import pytest
from fakes import FakeClassifier, FakeLLM, FakeModel, make_image_bytes
from PIL import Image

from rafiqi import messages_ar as text
from rafiqi.app import create_app
from rafiqi.classifier import UlcerClassifier
from rafiqi.llm import LLMError, OpenRouterClient


def make_client(settings, classifier=None, llm=None):
    classifier = classifier or FakeClassifier()
    llm = llm or FakeLLM()
    app = create_app(settings, classifier=classifier, llm=llm)
    app.config["TESTING"] = True
    return app.test_client(), classifier, llm


def upload(client, data, filename="foot.jpg"):
    return client.post(
        "/predict", data={"image": (io.BytesIO(data), filename)}, content_type="multipart/form-data"
    )


def test_importing_the_app_does_not_load_tensorflow(settings):
    create_app(settings)
    assert "tensorflow" not in sys.modules


def test_home_page_renders(settings):
    client, _, _ = make_client(settings)
    response = client.get("/")
    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert 'id="chatForm"' in page
    assert "fetch('/chat'" in page and "fetch('/predict'" in page


def test_chat_returns_the_model_reply(settings):
    client, _, llm = make_client(settings, llm=FakeLLM(reply="take care of your feet"))
    context = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    response = client.post("/chat", json={"message": "any advice?", "context": context})
    assert response.status_code == 200
    assert response.get_json() == {"response": "take care of your feet"}
    assert llm.chat_calls == [("any advice?", context)]


@pytest.mark.parametrize("payload", [{}, {"message": ""}, {"message": "   "}, {"context": []}])
def test_chat_without_a_message_is_rejected(settings, payload):
    client, _, llm = make_client(settings)
    response = client.post("/chat", json=payload)
    assert response.status_code == 400
    assert response.get_json() == {"error": text.ERROR_EMPTY_MESSAGE}
    assert llm.chat_calls == []


def test_chat_rejects_bodies_that_are_not_json_objects(settings):
    client, _, _ = make_client(settings)
    for response in (
        client.post("/chat", data="plain text", content_type="text/plain"),
        client.post("/chat", json=["a", "list"]),
        client.post("/chat", json={"message": 123}),
    ):
        assert response.status_code == 400
        assert response.get_json() == {"error": text.ERROR_BAD_REQUEST}


def test_chat_rejects_overlong_messages(settings):
    client, _, llm = make_client(replace(settings, max_message_chars=10))
    response = client.post("/chat", json={"message": "x" * 11})
    assert response.status_code == 400
    assert llm.chat_calls == []


def test_chat_without_api_key_returns_a_handled_reply(settings):
    client, _, llm = make_client(settings, llm=FakeLLM(configured=False))
    response = client.post("/chat", json={"message": "hello"})
    assert response.status_code == 200
    assert response.get_json() == {"response": text.CHAT_ERROR_REPLIES["not_configured"]}
    assert llm.chat_calls == []


def test_predict_without_a_file_is_rejected(settings):
    client, classifier, _ = make_client(settings)
    for response in (
        client.post("/predict"),
        client.post("/predict", data={"other": "field"}),
        upload(client, b""),
    ):
        assert response.status_code == 400
        assert response.get_json() == {"error": text.ERROR_NO_IMAGE}
    assert classifier.images == []


@pytest.mark.parametrize("data", [b"this is a text file, not an image", b"%PDF-1.4\n%fake"])
def test_predict_rejects_files_that_are_not_images(settings, data):
    client, classifier, llm = make_client(settings)
    # The misleading file name must not matter: only the content is checked.
    response = upload(client, data, filename="foot.jpg")
    assert response.status_code == 400
    assert response.get_json() == {"error": text.ERROR_IMAGE_PROCESSING}
    assert classifier.images == [] and llm.image_calls == []


def test_predict_on_a_generated_image(settings):
    client, classifier, llm = make_client(
        settings, classifier=FakeClassifier(0.9), llm=FakeLLM(analysis="written analysis")
    )
    response = upload(client, make_image_bytes("JPEG", size=(640, 480)))
    assert response.status_code == 200
    body = response.get_json()
    assert body == {
        "severity": text.SEVERITY_LABELS["severe"],
        "confidence": pytest.approx(0.9),
        "label": "ulcer",
        "detailed_analysis": "written analysis",
    }
    assert classifier.images[0].mode == "RGB" and classifier.images[0].size == (640, 480)
    sent = Image.open(io.BytesIO(llm.image_calls[0]))
    assert sent.format == "JPEG" and sent.size == (640, 480)


def test_predict_healthy_result(settings):
    client, _, _ = make_client(settings, classifier=FakeClassifier(0.05))
    body = upload(client, make_image_bytes("PNG")).get_json()
    assert body["label"] == "healthy"
    assert body["severity"] == text.SEVERITY_LABELS["none"]
    assert body["confidence"] == pytest.approx(0.05)


def test_predict_accepts_png_with_transparency(settings):
    client, _, llm = make_client(settings)
    response = upload(client, make_image_bytes("PNG", mode="RGBA"), filename="foot.png")
    assert response.status_code == 200
    assert Image.open(io.BytesIO(llm.image_calls[0])).mode == "RGB"


def test_predict_without_api_key_returns_a_handled_error(settings):
    client, classifier, llm = make_client(settings, llm=FakeLLM(configured=False))
    response = upload(client, make_image_bytes())
    assert response.status_code == 503
    assert response.get_json() == {"error": text.CHAT_ERROR_REPLIES["not_configured"]}
    assert classifier.images == [] and llm.image_calls == []


def test_predict_with_vision_analysis_disabled_keeps_the_photo_local(settings):
    client, classifier, llm = make_client(
        replace(settings, vision_analysis=False), llm=FakeLLM(configured=False)
    )
    response = upload(client, make_image_bytes())
    assert response.status_code == 200
    assert response.get_json()["detailed_analysis"] == ""
    assert len(classifier.images) == 1 and llm.image_calls == []


def test_predict_reports_a_failed_vision_call(settings):
    client, _, _ = make_client(settings, llm=FakeLLM(error=LLMError("timeout")))
    response = upload(client, make_image_bytes())
    assert response.status_code == 502
    assert response.get_json() == {"error": text.ERROR_IMAGE_ANALYSIS}


def test_predict_with_a_missing_model_file_is_handled(settings, tmp_path):
    classifier = UlcerClassifier(tmp_path / "absent.h5")
    client, _, llm = make_client(settings, classifier=classifier)
    response = upload(client, make_image_bytes())
    assert response.status_code == 503
    assert response.get_json() == {"error": text.ERROR_PREDICT_FAILED}
    assert llm.image_calls == []


def test_predict_contains_unexpected_classifier_errors(settings):
    client, _, _ = make_client(settings, classifier=FakeClassifier(error=RuntimeError("boom")))
    response = upload(client, make_image_bytes())
    assert response.status_code == 500
    assert response.get_json() == {"error": text.ERROR_PREDICT_FAILED}


def test_oversized_upload_is_rejected(settings):
    client, classifier, _ = make_client(settings)
    client.application.config["MAX_CONTENT_LENGTH"] = 100
    response = upload(client, make_image_bytes())
    assert response.status_code == 413
    assert response.get_json() == {"error": text.ERROR_IMAGE_PROCESSING}
    assert classifier.images == []


def test_predict_end_to_end_with_the_real_wrappers(settings, tmp_path):
    """Real UlcerClassifier and OpenRouterClient; only the model and the HTTP call are faked."""
    model_file = tmp_path / "model.h5"
    model_file.write_bytes(b"placeholder")
    model = FakeModel(ulcer_probability=0.7)
    requests_sent = []

    class Reply:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "description"}}]}

    def fake_post(url, headers=None, json=None, timeout=None):
        requests_sent.append(json)
        return Reply()

    app = create_app(
        settings,
        classifier=UlcerClassifier(model_file, loader=lambda _path: model),
        llm=OpenRouterClient(settings, post=fake_post),
    )
    response = upload(app.test_client(), make_image_bytes("JPEG", size=(800, 600)))
    assert response.status_code == 200
    body = response.get_json()
    assert body["confidence"] == pytest.approx(0.7)
    assert (body["label"], body["severity"]) == ("ulcer", text.SEVERITY_LABELS["moderate"])
    assert body["detailed_analysis"] == "description"
    assert model.batches[0].shape == (1, 224, 224, 3)
    assert requests_sent[0]["model"] == settings.vision_model
