"""Chat logic: detect requests to send a photo and turn model failures into patient replies."""

import logging

from rafiqi.llm import LLMError
from rafiqi.messages_ar import (
    CHAT_ERROR_REPLIES,
    CHAT_HTTP_ERROR_TEMPLATE,
    FOOT_KEYWORDS,
    IMAGE_KEYWORDS,
    IMAGE_REQUEST_REPLY,
    VIEW_KEYWORDS,
)

logger = logging.getLogger(__name__)


def is_image_request(message: str) -> bool:
    """True when a message shows a clear intent to send or show a photo of the foot.

    The message must mention the foot or wound together with either a picture/sending word or
    a request to look. The keyword lists are Arabic only, so messages in other languages never
    match and go to the language model instead.
    """
    text = message.lower()
    mentions_foot = any(keyword in text for keyword in FOOT_KEYWORDS)
    mentions_image = any(keyword in text for keyword in IMAGE_KEYWORDS)
    asks_to_look = any(keyword in text for keyword in VIEW_KEYWORDS)
    return mentions_foot and (mentions_image or asks_to_look)


def error_reply(error: LLMError) -> str:
    """The Arabic chat reply shown to the patient for a failed model call."""
    if error.kind == "http":
        return CHAT_HTTP_ERROR_TEMPLATE.format(detail=error.detail)
    return CHAT_ERROR_REPLIES.get(error.kind, CHAT_ERROR_REPLIES["unexpected"])


def chat_reply(message: str, context, llm) -> str:
    """Produce the assistant's reply to one patient message.

    Photo requests get a fixed reply that points to the upload button; everything else goes to
    the language model. Failures come back as a readable reply, not as an exception, because
    the page shows whatever text it receives in the conversation.
    """
    if not llm.is_configured:
        return CHAT_ERROR_REPLIES["not_configured"]
    if is_image_request(message):
        return IMAGE_REQUEST_REPLY
    try:
        return llm.chat(message, context)
    except LLMError as error:
        return error_reply(error)
    except Exception:
        logger.exception("Unexpected error while answering a chat message")
        return CHAT_ERROR_REPLIES["unexpected"]
