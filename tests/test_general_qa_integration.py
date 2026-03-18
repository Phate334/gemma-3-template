from __future__ import annotations

import pytest

from .conftest import (
    assert_finish_reason_not_length,
    assert_nonempty_concise_text,
    extract_message_text,
)

# ==================== Chat Completions API Tests ====================


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_chat_completions_short_factual_answer(openai_client, llm_model: str) -> None:
    response = openai_client.chat.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": "What is the capital of France? Answer with one word.",
            }
        ],
        max_tokens=16,
        temperature=0,
    )

    choice = response.choices[0]
    assert_finish_reason_not_length(choice.finish_reason)

    text = extract_message_text(choice.message.content)
    assert_nonempty_concise_text(text, max_chars=32)
    assert "paris" in text.lower()


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_chat_completions_rewrite_to_positive(openai_client, llm_model: str) -> None:
    original = "I am not sure if this will work."
    response = openai_client.chat.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant who rewrites sentences to be more positive. "
                    "Reply with only one short sentence."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Rewrite this sentence to sound more positive in one short sentence only: "
                    f"'{original}'"
                ),
            },
        ],
        max_tokens=64,
        temperature=0,
    )

    choice = response.choices[0]
    assert_finish_reason_not_length(choice.finish_reason)

    text = extract_message_text(choice.message.content)
    assert_nonempty_concise_text(text, max_chars=120)
    assert text.strip() != original


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_chat_completions_streaming(openai_client, llm_model: str) -> None:
    stream = openai_client.chat.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": "What is the capital of France? Answer with one word.",
            }
        ],
        max_tokens=16,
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
    assert_nonempty_concise_text(accumulated_text, max_chars=32)
    assert "paris" in accumulated_text.lower()


# ==================== Responses API Tests ====================


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_responses_short_factual_answer(openai_client, llm_model: str) -> None:
    response = openai_client.responses.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": "What is the capital of France? Answer with one word.",
            }
        ],
        max_tokens=16,
        temperature=0,
    )

    choice = response.choices[0]
    assert_finish_reason_not_length(choice.finish_reason)

    text = extract_message_text(choice.message.content)
    assert_nonempty_concise_text(text, max_chars=32)
    assert "paris" in text.lower()


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_responses_rewrite_to_positive(openai_client, llm_model: str) -> None:
    original = "I am not sure if this will work."
    response = openai_client.responses.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant who rewrites sentences to be more positive. "
                    "Reply with only one short sentence."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Rewrite this sentence to sound more positive in one short sentence only: "
                    f"'{original}'"
                ),
            },
        ],
        max_tokens=64,
        temperature=0,
    )

    choice = response.choices[0]
    assert_finish_reason_not_length(choice.finish_reason)

    text = extract_message_text(choice.message.content)
    assert_nonempty_concise_text(text, max_chars=120)
    assert text.strip() != original


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_responses_streaming(openai_client, llm_model: str) -> None:
    stream = openai_client.responses.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": "What is the capital of France? Answer with one word.",
            }
        ],
        max_tokens=16,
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
    assert_nonempty_concise_text(accumulated_text, max_chars=32)
    assert "paris" in accumulated_text.lower()
