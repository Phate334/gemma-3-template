from __future__ import annotations

import base64
import json
import os
import socket
from collections.abc import Iterator
from types import SimpleNamespace
from typing import cast
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

import pytest
from openai import OpenAI


def _is_service_reachable(base_url: str, timeout: float = 1.5) -> bool:
    parsed = urlparse(base_url)
    host = parsed.hostname or "localhost"

    if parsed.port is not None:
        port = parsed.port
    elif parsed.scheme == "https":
        port = 443
    else:
        port = 80

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@pytest.fixture(scope="session")
def llm_base_url() -> str:
    return os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")


@pytest.fixture(scope="session")
def llm_model() -> str:
    return os.getenv("LLM_MODEL", "gemma-3-1b")


def _load_image_bytes(image_url: str) -> bytes:
    if image_url.startswith("data:"):
        _, encoded = image_url.split(",", 1)
        return base64.b64decode(encoded)

    with urlopen(image_url, timeout=30) as response:
        return cast(bytes, response.read())


def _convert_multimodal_request(kwargs: dict) -> dict:
    messages = kwargs.get("messages")
    if not isinstance(messages, list):
        return kwargs

    next_image_id = 10
    image_data: list[dict[str, object]] = []
    converted_messages: list[dict[str, object]] = []
    has_image = False

    for message in messages:
        if not isinstance(message, dict):
            converted_messages.append(message)
            continue

        content = message.get("content")
        if not isinstance(content, list):
            converted_messages.append(message)
            continue

        text_parts: list[str] = []
        image_markers: list[str] = []
        local_has_image = False
        can_convert = True

        for item in content:
            if not isinstance(item, dict):
                can_convert = False
                break

            item_type = item.get("type")
            if item_type == "text":
                text = item.get("text")
                if not isinstance(text, str):
                    can_convert = False
                    break
                text_parts.append(text)
                continue

            if item_type == "image_url":
                image_url_obj = item.get("image_url")
                if not isinstance(image_url_obj, dict):
                    can_convert = False
                    break

                image_url = image_url_obj.get("url")
                if not isinstance(image_url, str):
                    can_convert = False
                    break

                image_bytes = _load_image_bytes(image_url)
                image_data.append(
                    {
                        "id": next_image_id,
                        "data": base64.b64encode(image_bytes).decode("ascii"),
                    }
                )
                image_markers.append(f"[img-{next_image_id}]")
                next_image_id += 1
                local_has_image = True
                has_image = True
                continue

            can_convert = False
            break

        if not can_convert or not local_has_image:
            converted_messages.append(message)
            continue

        converted_message = dict(message)
        converted_message["content"] = "\n".join(
            part for part in [*image_markers, *text_parts] if part
        )
        converted_messages.append(converted_message)

    if not has_image:
        return kwargs

    converted_kwargs = dict(kwargs)
    converted_kwargs["messages"] = converted_messages
    converted_kwargs["image_data"] = image_data
    return converted_kwargs


def _to_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(
            **{key: _to_namespace(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return [_to_namespace(item) for item in value]
    return value


def _stream_response_generator(stream_obj):
    """Handle streaming responses and accumulate chunks."""
    yield from stream_obj


class _ChatCompletionsProxy:
    def __init__(self, client: OpenAI, completions) -> None:
        self._client = client
        self._completions = completions

    def create(self, *args, **kwargs):
        converted_kwargs = _convert_multimodal_request(kwargs)

        # Handle non-streaming requests with image data
        if "image_data" not in converted_kwargs:
            if kwargs.get("stream", False):
                # For streaming without images, use the SDK directly
                return _stream_response_generator(
                    self._completions.create(*args, **converted_kwargs)
                )
            return self._completions.create(*args, **converted_kwargs)

        # Handle image data requests (with or without streaming)
        endpoint = urljoin(str(self._client.base_url), "chat/completions")

        if kwargs.get("stream", False):
            # Streaming with images using raw HTTP
            request = Request(
                endpoint,
                data=json.dumps(converted_kwargs).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=120) as response:
                # Stream the raw response as-is
                return _stream_response_generator(response)
        else:
            # Non-streaming with images using raw HTTP
            request = Request(
                endpoint,
                data=json.dumps(converted_kwargs).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return _to_namespace(payload)


class _ChatProxy:
    def __init__(self, chat) -> None:
        self.completions = _ChatCompletionsProxy(chat._client, chat.completions)


class _ResponsesCompletionsProxy:
    def __init__(self, client: OpenAI, responses) -> None:
        self._client = client
        self._responses = responses

    def create(self, *args, **kwargs):
        converted_kwargs = _convert_multimodal_request(kwargs)

        # Handle non-streaming requests with image data
        if "image_data" not in converted_kwargs:
            if kwargs.get("stream", False):
                # For streaming without images, use the SDK directly
                return _stream_response_generator(
                    self._responses.create(*args, **converted_kwargs)
                )
            return self._responses.create(*args, **converted_kwargs)

        # Handle image data requests (with or without streaming)
        endpoint = urljoin(str(self._client.base_url), "responses/completions")

        if kwargs.get("stream", False):
            # Streaming with images using raw HTTP
            request = Request(
                endpoint,
                data=json.dumps(converted_kwargs).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=120) as response:
                # Stream the raw response as-is
                return _stream_response_generator(response)
        else:
            # Non-streaming with images using raw HTTP
            request = Request(
                endpoint,
                data=json.dumps(converted_kwargs).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return _to_namespace(payload)


class _ResponsesProxy:
    def __init__(self, responses) -> None:
        self.completions = _ResponsesCompletionsProxy(
            responses._client, responses.completions
        )


class OpenAICompatClient:
    def __init__(self, client: OpenAI) -> None:
        self._client = client
        self.chat = _ChatProxy(client.chat)
        self.responses = _ResponsesProxy(client.responses)

    def close(self) -> None:
        self._client.close()

    def __getattr__(self, name: str):
        return getattr(self._client, name)


@pytest.fixture(scope="session")
def openai_client(llm_base_url: str) -> Iterator[OpenAI]:
    api_key = os.getenv("OPENAI_API_KEY", "dummy")
    client = OpenAICompatClient(OpenAI(base_url=llm_base_url, api_key=api_key))
    try:
        yield client
    finally:
        client.close()


@pytest.fixture(scope="session")
def require_llm_service(llm_base_url: str) -> None:
    if not _is_service_reachable(llm_base_url):
        pytest.skip(f"LLM service is not reachable at {llm_base_url}")


def extract_message_text(content: object) -> str:
    """Extracts plain text from the API response message content.

    The OpenAI Python client may return either a string or a list of structured
    blocks (e.g. text + image parts). We treat any "text" blocks as output.
    """

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return " ".join(parts).strip()

    return str(content)


def assert_finish_reason_not_length(finish_reason: str | None) -> None:
    assert finish_reason is not None, "Expected finish_reason to be set"
    assert finish_reason != "length", (
        f"Expected finish_reason != 'length', got {finish_reason!r}"
    )


def assert_nonempty_concise_text(text: str, max_chars: int = 200) -> None:
    stripped = text.strip()
    assert stripped, "Expected non-empty text"
    assert len(stripped) <= max_chars, (
        f"Expected text <= {max_chars} chars, got {len(stripped)}"
    )
