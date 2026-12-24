"""Client for the OpenRouter chat-completions API (text chat and photo description)."""

import base64
import logging

import requests

from rafiqi.config import Settings
from rafiqi.messages_ar import IMAGE_ANALYSIS_PROMPT, SYSTEM_PROMPT

logger = logging.getLogger(__name__)

# Roles a browser may supply as conversation history. A client-supplied "system" message
# would let any visitor replace the assistant's instructions.
CONTEXT_ROLES = ("user", "assistant")


class LLMError(Exception):
    """A failed language-model call.

    `kind` is one of: not_configured, timeout, connection, http, bad_response, no_choices.
    """

    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind
        self.detail = detail


def clean_context(context, limit: int) -> list[dict]:
    """Keep the last `limit` well-formed user/assistant messages of a client-supplied history."""
    if not isinstance(context, list) or limit <= 0:
        return []
    messages = [
        {"role": item["role"], "content": item["content"]}
        for item in context
        if isinstance(item, dict)
        and item.get("role") in CONTEXT_ROLES
        and isinstance(item.get("content"), str)
        and item["content"].strip()
    ]
    return messages[-limit:]


class OpenRouterClient:
    """Sends chat and image requests to OpenRouter with the configured models and settings."""

    def __init__(self, settings: Settings, post=None):
        self.settings = settings
        # Injectable so tests can replace the network call.
        self._post = post or requests.post

    @property
    def is_configured(self) -> bool:
        """True when an API key is available."""
        return self.settings.api_key_configured

    def chat(self, message: str, context=None) -> str:
        """Answer a patient message, given the earlier turns of the conversation."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += clean_context(context, self.settings.max_context_messages)
        messages.append({"role": "user", "content": message})
        payload = {
            "model": self.settings.chat_model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
            "top_p": self.settings.top_p,
            "frequency_penalty": 0,
            "presence_penalty": 0,
        }
        return self._complete(payload)

    def describe_image(self, jpeg_bytes: bytes) -> str:
        """Ask the vision model for a written description of a foot photo."""
        encoded = base64.b64encode(jpeg_bytes).decode("ascii")
        payload = {
            "model": self.settings.vision_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": IMAGE_ANALYSIS_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                        },
                    ],
                }
            ],
        }
        return self._complete(payload)

    def _complete(self, payload: dict) -> str:
        if not self.is_configured:
            raise LLMError("not_configured")
        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.settings.app_url,
            "X-Title": self.settings.app_title,
        }
        # Message text and photos are never logged: they are patient data.
        logger.info(
            "OpenRouter request: model=%s messages=%d", payload["model"], len(payload["messages"])
        )
        try:
            response = self._post(
                self.settings.openrouter_url,
                headers=headers,
                json=payload,
                timeout=self.settings.request_timeout,
            )
        except requests.exceptions.Timeout as error:
            logger.warning("OpenRouter timed out after %ss", self.settings.request_timeout)
            raise LLMError("timeout") from error
        except requests.exceptions.RequestException as error:
            logger.warning("OpenRouter connection error: %s", type(error).__name__)
            raise LLMError("connection", type(error).__name__) from error

        if response.status_code != 200:
            detail = _error_detail(response)
            logger.warning("OpenRouter returned status %s: %s", response.status_code, detail)
            raise LLMError("http", detail)
        try:
            body = response.json()
        except ValueError as error:
            logger.warning("OpenRouter returned a body that is not JSON")
            raise LLMError("bad_response") from error
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            logger.warning("OpenRouter reply has no choices")
            raise LLMError("no_choices") from error
        if not isinstance(content, str) or not content.strip():
            raise LLMError("no_choices")
        return content


def _error_detail(response) -> str:
    """Use the API's own error message when it sends one, else the status code."""
    detail = f"OpenRouter API Error: Status {response.status_code}"
    try:
        body = response.json()
    except ValueError:
        return detail
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        message = body["error"].get("message")
        if isinstance(message, str) and message:
            return message
    return detail
