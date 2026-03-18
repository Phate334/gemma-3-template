from __future__ import annotations

import logging
import os
import socket
from collections.abc import Iterator
from urllib.parse import urlparse

import pytest
from openai import OpenAI

LOGGER = logging.getLogger("tests.integration")


def pytest_configure(config: pytest.Config) -> None:
    # When running with -v, enable live logging so debug info is visible.
    if config.getoption("verbose") > 0:
        if not getattr(config.option, "log_cli", False):
            config.option.log_cli = True
        if not getattr(config.option, "log_cli_level", None):
            config.option.log_cli_level = "INFO"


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


@pytest.fixture(scope="session")
def openai_client(llm_base_url: str) -> Iterator[OpenAI]:
    api_key = os.getenv("OPENAI_API_KEY", "dummy")
    client = OpenAI(base_url=llm_base_url, api_key=api_key)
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
