from __future__ import annotations

import json
import logging

import pytest

from .conftest import (
    assert_finish_reason_not_length,
    assert_nonempty_concise_text,
    extract_message_text,
)

LOGGER = logging.getLogger("tests.integration.function_calling")


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_function_calling_add_numbers(openai_client, llm_model: str) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "add_numbers",
                "description": "Add two integers and return the result.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "integer"},
                        "b": {"type": "integer"},
                    },
                    "required": ["a", "b"],
                },
            },
        }
    ]

    response = openai_client.chat.completions.create(
        model=llm_model,
        messages=[{"role": "user", "content": "Add 2 and 3."}],
        tools=tools,
        tool_choice="auto",
        max_tokens=128,
        temperature=0,
    )

    choice = response.choices[0]
    assert_finish_reason_not_length(choice.finish_reason)

    tool_calls = choice.message.tool_calls
    assert tool_calls is not None and len(tool_calls) > 0
    tool_call = tool_calls[0]
    assert tool_call.function.name == "add_numbers"

    arguments = json.loads(tool_call.function.arguments)
    LOGGER.info("add_numbers tool call arguments=%r", arguments)
    assert arguments.get("a") == 2
    assert arguments.get("b") == 3

    # Simulate tool execution and provide the result back to the model.
    # Gemma's basic template requires strict user/assistant alternation,
    # so the tool result is wrapped in a user message.
    tool_result = arguments["a"] + arguments["b"]
    followup = openai_client.chat.completions.create(
        model=llm_model,
        messages=[
            {"role": "user", "content": "Add 2 and 3."},
            {"role": "assistant", "content": "I'll add those numbers for you."},
            {
                "role": "user",
                "content": (
                    f"The add_numbers function was called and returned {tool_result}. "
                    "State the final answer as a single number."
                ),
            },
        ],
        max_tokens=16,
        temperature=0,
    )

    choice2 = followup.choices[0]
    assert_finish_reason_not_length(choice2.finish_reason)

    text = extract_message_text(choice2.message.content)
    LOGGER.info("add_numbers followup response text=%r", text)
    assert_nonempty_concise_text(text, max_chars=64)
    assert "5" in text


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_function_calling_check_even_odd(openai_client, llm_model: str) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "is_even",
                "description": "Return whether the provided integer is even.",
                "parameters": {
                    "type": "object",
                    "properties": {"n": {"type": "integer"}},
                    "required": ["n"],
                },
            },
        }
    ]

    response = openai_client.chat.completions.create(
        model=llm_model,
        messages=[{"role": "user", "content": "Is 7 an even number?"}],
        tools=tools,
        tool_choice="auto",
        max_tokens=128,
        temperature=0,
    )

    choice = response.choices[0]
    assert_finish_reason_not_length(choice.finish_reason)

    tool_calls = choice.message.tool_calls
    assert tool_calls is not None and len(tool_calls) > 0
    tool_call = tool_calls[0]
    assert tool_call.function.name == "is_even"

    arguments = json.loads(tool_call.function.arguments)
    LOGGER.info("is_even tool call arguments=%r", arguments)
    assert arguments.get("n") == 7

    tool_result = "false" if arguments["n"] % 2 else "true"

    # Simulate tool execution and provide the result back to the model.
    # Gemma's basic template requires strict user/assistant alternation,
    # so the tool result is wrapped in a user message.
    followup = openai_client.chat.completions.create(
        model=llm_model,
        messages=[
            {"role": "user", "content": "Is 7 an even number?"},
            {"role": "assistant", "content": "Let me check that."},
            {
                "role": "user",
                "content": (
                    f"The is_even function was called with n=7 and returned {tool_result}. "
                    "Answer with one word: yes or no, is 7 even?"
                ),
            },
        ],
        max_tokens=16,
        temperature=0,
    )

    choice2 = followup.choices[0]
    assert_finish_reason_not_length(choice2.finish_reason)

    text = extract_message_text(choice2.message.content)
    LOGGER.info("is_even followup response text=%r", text)
    assert_nonempty_concise_text(text, max_chars=64)
    assert "no" in text.lower() or "false" in text.lower() or "not" in text.lower()


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_chat_completions_streaming(openai_client, llm_model: str) -> None:
    """Test chat completions with streaming and function calling."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "add_numbers",
                "description": "Add two integers and return the result.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "integer"},
                        "b": {"type": "integer"},
                    },
                    "required": ["a", "b"],
                },
            },
        }
    ]

    stream = openai_client.chat.completions.create(
        model=llm_model,
        messages=[{"role": "user", "content": "Add 2 and 3."}],
        tools=tools,
        tool_choice="auto",
        max_tokens=128,
        temperature=0,
        stream=True,
    )

    # Collect streaming chunks
    tool_call_name = ""
    tool_call_arguments = ""
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.tool_calls:
            for tool_call in chunk.choices[0].delta.tool_calls:
                if tool_call.function.name:
                    tool_call_name += tool_call.function.name
                if tool_call.function.arguments:
                    tool_call_arguments += tool_call.function.arguments

    assert tool_call_name == "add_numbers"
    arguments = json.loads(tool_call_arguments)
    LOGGER.info(
        "chat streaming tool call name=%r arguments=%r", tool_call_name, arguments
    )
    assert arguments.get("a") == 2
    assert arguments.get("b") == 3


# ==================== Responses API Tests ====================


def _find_function_call_item(response):
    for item in getattr(response, "output", []):
        if getattr(item, "type", "") == "function_call":
            return item
    return None


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_responses_add_numbers(openai_client, llm_model: str) -> None:
    tools = [
        {
            "type": "function",
            "name": "add_numbers",
            "description": "Add two integers and return the result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
            "strict": True,
        }
    ]

    response = openai_client.responses.create(
        model=llm_model,
        input=[{"role": "user", "content": "Add 2 and 3."}],
        tools=tools,
        tool_choice="auto",
        max_output_tokens=128,
        temperature=0,
    )

    assert response.status in ("completed", "incomplete")
    tool_call = _find_function_call_item(response)
    assert tool_call is not None
    assert tool_call.name == "add_numbers"

    arguments = json.loads(tool_call.arguments)
    LOGGER.info("responses add_numbers tool call arguments=%r", arguments)
    assert arguments.get("a") == 2
    assert arguments.get("b") == 3

    # Simulate tool execution and ask for final textual answer.
    tool_result = arguments["a"] + arguments["b"]
    followup = openai_client.responses.create(
        model=llm_model,
        input=(
            f"The add_numbers function was called with a=2 and b=3 and returned {tool_result}. "
            "State the final answer as a single number."
        ),
        max_output_tokens=16,
        temperature=0,
    )

    text = (followup.output_text or "").strip()
    LOGGER.info("responses add_numbers followup text=%r", text)
    assert_nonempty_concise_text(text, max_chars=64)
    assert "5" in text


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_responses_check_even_odd(openai_client, llm_model: str) -> None:
    tools = [
        {
            "type": "function",
            "name": "is_even",
            "description": "Return whether the provided integer is even.",
            "parameters": {
                "type": "object",
                "properties": {"n": {"type": "integer"}},
                "required": ["n"],
            },
            "strict": True,
        }
    ]

    response = openai_client.responses.create(
        model=llm_model,
        input=[{"role": "user", "content": "Is 7 an even number?"}],
        tools=tools,
        tool_choice="auto",
        max_output_tokens=128,
        temperature=0,
    )

    assert response.status in ("completed", "incomplete")
    tool_call = _find_function_call_item(response)
    assert tool_call is not None
    assert tool_call.name == "is_even"

    arguments = json.loads(tool_call.arguments)
    LOGGER.info("responses is_even tool call arguments=%r", arguments)
    assert arguments.get("n") == 7

    tool_result = "false" if arguments["n"] % 2 else "true"

    followup = openai_client.responses.create(
        model=llm_model,
        input=(
            f"The is_even function was called with n=7 and returned {tool_result}. "
            "Answer with one word: yes or no, is 7 even?"
        ),
        max_output_tokens=16,
        temperature=0,
    )

    text = (followup.output_text or "").strip()
    LOGGER.info("responses is_even followup text=%r", text)
    assert_nonempty_concise_text(text, max_chars=64)
    assert "no" in text.lower() or "false" in text.lower() or "not" in text.lower()


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_responses_streaming(openai_client, llm_model: str) -> None:
    """Test responses API with streaming and function calling."""
    tools = [
        {
            "type": "function",
            "name": "add_numbers",
            "description": "Add two integers and return the result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
            "strict": True,
        }
    ]

    stream = openai_client.responses.create(
        model=llm_model,
        input=[{"role": "user", "content": "Add 2 and 3."}],
        tools=tools,
        tool_choice="auto",
        max_output_tokens=128,
        temperature=0,
        stream=True,
    )

    tool_call_name = ""
    tool_call_arguments = ""
    for event in stream:
        if getattr(event, "type", "") == "response.output_item.done":
            item = getattr(event, "item", None)
            if item is not None and getattr(item, "type", "") == "function_call":
                tool_call_name = getattr(item, "name", "")
                tool_call_arguments = getattr(item, "arguments", "")

    assert tool_call_name == "add_numbers"
    arguments = json.loads(tool_call_arguments)
    LOGGER.info(
        "responses streaming tool call name=%r arguments=%r", tool_call_name, arguments
    )
    assert arguments.get("a") == 2
    assert arguments.get("b") == 3
