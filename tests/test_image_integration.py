from __future__ import annotations

import base64
from pathlib import Path

import pytest

from .conftest import (
    assert_finish_reason_not_length,
    assert_nonempty_concise_text,
    extract_message_text,
)

TEST_IMAGE_PATH = Path(__file__).resolve().parent / "test.jpg"
IMAGE_JPG_BASE64 = base64.b64encode(TEST_IMAGE_PATH.read_bytes()).decode("ascii")
IMAGE_DATA_URL = f"data:image/jpeg;base64,{IMAGE_JPG_BASE64}"


# ==================== Chat Completions API Tests ====================


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_chat_completions_identify_main_subject(openai_client, llm_model: str) -> None:
    response = openai_client.chat.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Identify the main animal in this picture. Answer with one English word.",
                    },
                    {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
                ],
            }
        ],
        max_tokens=32,
        temperature=0,
    )

    choice = response.choices[0]
    assert_finish_reason_not_length(choice.finish_reason)

    text = extract_message_text(choice.message.content)
    assert_nonempty_concise_text(text, max_chars=40)

    assert "dog" in text.lower() or "canine" in text.lower()


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_chat_completions_simple_visual_question(openai_client, llm_model: str) -> None:
    response = openai_client.chat.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Based on the photo, choose one word only: "
                            "indoor, outdoor, or unsure."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
                ],
            }
        ],
        max_tokens=16,
        temperature=0,
    )

    choice = response.choices[0]
    assert_finish_reason_not_length(choice.finish_reason)

    text = extract_message_text(choice.message.content)
    assert_nonempty_concise_text(text, max_chars=20)

    normalized = text.strip().lower().strip(".!?")
    assert any(word in normalized for word in ("indoor", "outdoor", "unsure"))


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_chat_completions_streaming(openai_client, llm_model: str) -> None:
    stream = openai_client.chat.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Identify the main animal in this picture. Answer with one English word.",
                    },
                    {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
                ],
            }
        ],
        max_tokens=32,
        temperature=0,
        stream=True,
    )

    accumulated_text = ""
    finish_reason = None
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            accumulated_text += chunk.choices[0].delta.content
        if chunk.choices and chunk.choices[0].finish_reason:
            finish_reason = chunk.choices[0].finish_reason

    assert_finish_reason_not_length(finish_reason)
    assert_nonempty_concise_text(accumulated_text, max_chars=40)
    assert "dog" in accumulated_text.lower() or "canine" in accumulated_text.lower()


# ==================== Responses API Tests ====================


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_responses_identify_main_subject(openai_client, llm_model: str) -> None:
    response = openai_client.responses.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Identify the main animal in this picture. Answer with one English word.",
                    },
                    {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
                ],
            }
        ],
        max_tokens=32,
        temperature=0,
    )

    choice = response.choices[0]
    assert_finish_reason_not_length(choice.finish_reason)

    text = extract_message_text(choice.message.content)
    assert_nonempty_concise_text(text, max_chars=40)

    assert "dog" in text.lower() or "canine" in text.lower()


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_responses_simple_visual_question(openai_client, llm_model: str) -> None:
    response = openai_client.responses.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Based on the photo, choose one word only: "
                            "indoor, outdoor, or unsure."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
                ],
            }
        ],
        max_tokens=16,
        temperature=0,
    )

    choice = response.choices[0]
    assert_finish_reason_not_length(choice.finish_reason)

    text = extract_message_text(choice.message.content)
    assert_nonempty_concise_text(text, max_chars=20)

    normalized = text.strip().lower().strip(".!?")
    assert any(word in normalized for word in ("indoor", "outdoor", "unsure"))


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_responses_streaming(openai_client, llm_model: str) -> None:
    stream = openai_client.responses.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Identify the main animal in this picture. Answer with one English word.",
                    },
                    {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
                ],
            }
        ],
        max_tokens=32,
        temperature=0,
        stream=True,
    )

    accumulated_text = ""
    finish_reason = None
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            accumulated_text += chunk.choices[0].delta.content
        if chunk.choices and chunk.choices[0].finish_reason:
            finish_reason = chunk.choices[0].finish_reason

    assert_finish_reason_not_length(finish_reason)
    assert_nonempty_concise_text(accumulated_text, max_chars=40)
    assert "dog" in accumulated_text.lower() or "canine" in accumulated_text.lower()
