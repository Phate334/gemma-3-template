from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from .conftest import (
    assert_finish_reason_not_length,
)

TEST_IMAGE_PATH = Path(__file__).resolve().parent / "test.jpg"
IMAGE_JPG_BASE64 = base64.b64encode(TEST_IMAGE_PATH.read_bytes()).decode("ascii")
IMAGE_DATA_URL = f"data:image/jpeg;base64,{IMAGE_JPG_BASE64}"


# ==================== Chat Completions API Tests ====================


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_chat_completions_image_classification_then_call_tool(
    openai_client, llm_model: str
) -> None:
    """Test image recognition combined with function calling for classification."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "classify_animal",
                "description": "Classify the type of animal (domestic or wild)",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "animal_name": {"type": "string"},
                        "classification": {
                            "type": "string",
                            "enum": ["domestic", "wild"],
                        },
                    },
                    "required": ["animal_name", "classification"],
                },
            },
        }
    ]

    response = openai_client.chat.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Look at this image and identify the main animal, then classify it as domestic or wild using the provided tool.",
                    },
                    {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
                ],
            }
        ],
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
    assert tool_call.function.name == "classify_animal"

    arguments = json.loads(tool_call.function.arguments)
    assert "animal_name" in arguments
    assert "classification" in arguments
    assert arguments["classification"] in ("domestic", "wild")


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_chat_completions_image_counting_then_call_tool(
    openai_client, llm_model: str
) -> None:
    """Test image analysis combined with function calling for counting."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "count_animals",
                "description": "Count the number of animals in the image",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "count": {"type": "integer"},
                        "animal_type": {"type": "string"},
                    },
                    "required": ["count", "animal_type"],
                },
            },
        }
    ]

    response = openai_client.chat.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Count the animals in this image and use the count_animals tool to report the result.",
                    },
                    {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
                ],
            }
        ],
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
    assert tool_call.function.name == "count_animals"

    arguments = json.loads(tool_call.function.arguments)
    assert "count" in arguments
    assert "animal_type" in arguments
    assert isinstance(arguments["count"], int)
    assert arguments["count"] >= 1


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_chat_completions_streaming(openai_client, llm_model: str) -> None:
    """Test streaming with image and function calling."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "classify_animal",
                "description": "Classify the type of animal (domestic or wild)",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "animal_name": {"type": "string"},
                        "classification": {
                            "type": "string",
                            "enum": ["domestic", "wild"],
                        },
                    },
                    "required": ["animal_name", "classification"],
                },
            },
        }
    ]

    stream = openai_client.chat.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Look at this image and identify the main animal, then classify it as domestic or wild using the provided tool.",
                    },
                    {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
                ],
            }
        ],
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

    assert tool_call_name == "classify_animal"
    arguments = json.loads(tool_call_arguments)
    assert "animal_name" in arguments
    assert "classification" in arguments


# ==================== Responses API Tests ====================


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_responses_image_classification_then_call_tool(
    openai_client, llm_model: str
) -> None:
    """Test image recognition combined with function calling using responses API."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "classify_animal",
                "description": "Classify the type of animal (domestic or wild)",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "animal_name": {"type": "string"},
                        "classification": {
                            "type": "string",
                            "enum": ["domestic", "wild"],
                        },
                    },
                    "required": ["animal_name", "classification"],
                },
            },
        }
    ]

    response = openai_client.responses.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Look at this image and identify the main animal, then classify it as domestic or wild using the provided tool.",
                    },
                    {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
                ],
            }
        ],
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
    assert tool_call.function.name == "classify_animal"

    arguments = json.loads(tool_call.function.arguments)
    assert "animal_name" in arguments
    assert "classification" in arguments
    assert arguments["classification"] in ("domestic", "wild")


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_responses_image_counting_then_call_tool(openai_client, llm_model: str) -> None:
    """Test image analysis combined with function calling using responses API."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "count_animals",
                "description": "Count the number of animals in the image",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "count": {"type": "integer"},
                        "animal_type": {"type": "string"},
                    },
                    "required": ["count", "animal_type"],
                },
            },
        }
    ]

    response = openai_client.responses.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Count the animals in this image and use the count_animals tool to report the result.",
                    },
                    {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
                ],
            }
        ],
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
    assert tool_call.function.name == "count_animals"

    arguments = json.loads(tool_call.function.arguments)
    assert "count" in arguments
    assert "animal_type" in arguments
    assert isinstance(arguments["count"], int)
    assert arguments["count"] >= 1


@pytest.mark.integration
@pytest.mark.usefixtures("require_llm_service")
def test_responses_streaming(openai_client, llm_model: str) -> None:
    """Test streaming with image and function calling using responses API."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "classify_animal",
                "description": "Classify the type of animal (domestic or wild)",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "animal_name": {"type": "string"},
                        "classification": {
                            "type": "string",
                            "enum": ["domestic", "wild"],
                        },
                    },
                    "required": ["animal_name", "classification"],
                },
            },
        }
    ]

    stream = openai_client.responses.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Look at this image and identify the main animal, then classify it as domestic or wild using the provided tool.",
                    },
                    {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
                ],
            }
        ],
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

    assert tool_call_name == "classify_animal"
    arguments = json.loads(tool_call_arguments)
    assert "animal_name" in arguments
    assert "classification" in arguments
