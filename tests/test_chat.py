"""The example messages are Arabic because the detector's keyword lists are Arabic."""

import pytest
from fakes import FakeLLM

from rafiqi.chat import chat_reply, is_image_request
from rafiqi.llm import LLMError
from rafiqi.messages_ar import CHAT_ERROR_REPLIES, IMAGE_REQUEST_REPLY


@pytest.mark.parametrize(
    "message",
    [
        "أريد أن أرسل صورة قدمي",  # I want to send a picture of my foot
        "سأرفق صورة الجرح",  # I will attach a picture of the wound
        "أريد تصوير الإصابة",  # I want to photograph the injury
        "ممكن تشوف رجلي",  # can you look at my leg
        "انظر إلى القرحة",  # look at the ulcer
    ],
)
def test_arabic_photo_requests_are_detected(message):
    assert is_image_request(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "صورة",  # "picture" alone: no mention of the foot
        "قدمي تؤلمني منذ أسبوع",  # my foot has hurt for a week: no picture or look word
        "ما هي أعراض سكر القدم؟",  # what are the symptoms of diabetic foot?
        "أرسل لي نصائح للعناية",  # send me care tips
        "",
    ],
)
def test_other_arabic_messages_are_not_detected(message):
    assert is_image_request(message) is False


@pytest.mark.parametrize(
    "message",
    ["I want to send a photo of my foot", "Please look at my wound", "Can I upload a picture?"],
)
def test_english_messages_are_not_detected(message):
    # The keyword lists contain no English words, so English requests go to the language model.
    assert is_image_request(message) is False


def test_photo_request_gets_the_fixed_reply_without_calling_the_model():
    llm = FakeLLM()
    assert chat_reply("أريد أن أرسل صورة قدمي", [], llm) == IMAGE_REQUEST_REPLY
    assert llm.chat_calls == []


def test_other_messages_go_to_the_model_with_their_context():
    llm = FakeLLM(reply="model answer")
    context = [{"role": "user", "content": "hello"}]
    assert chat_reply("How should I wash my feet?", context, llm) == "model answer"
    assert llm.chat_calls == [("How should I wash my feet?", context)]


def test_missing_api_key_gives_a_handled_reply():
    llm = FakeLLM(configured=False)
    assert chat_reply("hello", [], llm) == CHAT_ERROR_REPLIES["not_configured"]
    assert llm.chat_calls == []


@pytest.mark.parametrize("kind", ["timeout", "connection", "bad_response", "no_choices"])
def test_model_failures_become_readable_replies(kind):
    assert chat_reply("hello", [], FakeLLM(error=LLMError(kind))) == CHAT_ERROR_REPLIES[kind]


def test_api_error_message_is_included_in_the_reply():
    reply = chat_reply("hello", [], FakeLLM(error=LLMError("http", "Rate limit exceeded")))
    assert reply.endswith("Rate limit exceeded")


def test_unexpected_exception_is_contained():
    reply = chat_reply("hello", [], FakeLLM(error=RuntimeError("boom")))
    assert reply == CHAT_ERROR_REPLIES["unexpected"]
