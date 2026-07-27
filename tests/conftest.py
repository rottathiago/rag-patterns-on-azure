"""
Shared pytest fixtures.

Design rule for this test suite: **no test may require Azure or PostgreSQL.**

That is not laziness, it is what makes the tests useful. A suite that needs live
credentials does not run in CI, does not run on a new joiner's laptop, and does
not run when the network is flaky — so it stops being a safety net exactly when
you need one. Everything that talks to a network here is faked.

What we can still test properly without any service:
  - chunking behaviour
  - the RRF fusion maths
  - the calculator's security boundary
  - tool schema generation
  - tool dispatch, validation and error containment
  - the whole agent loop, against a scripted fake model
  - configuration validation
"""

from __future__ import annotations

import os
from typing import Any

import pytest


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every test a clean, predictable configuration."""
    for key in list(os.environ):
        if key.startswith(("AZURE_", "PG_", "APPLICATIONINSIGHTS", "RETRIEVAL_", "AGENT_")):
            monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://unit-test.services.ai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "test-chat")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "test-embed")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "1536")
    monkeypatch.setenv("PG_TARGET", "local")
    monkeypatch.setenv("PG_PASSWORD", "test")
    monkeypatch.setenv("ENABLE_EMBEDDING_CACHE", "false")
    monkeypatch.setenv("AGENT_MAX_ITERATIONS", "4")

    from arag.config import reset_settings_cache

    reset_settings_cache()
    yield
    reset_settings_cache()


# ═══════════════════════════════════════════════════════════════════════════
#  A fake language model
# ═══════════════════════════════════════════════════════════════════════════


class FakeToolCall:
    def __init__(self, call_id: str, name: str, arguments: str) -> None:
        self.call_id = call_id
        self.type = "function"
        self.name = name
        self.arguments = arguments

    def model_dump(self, exclude_none: bool = False) -> dict[str, Any]:
        return {
            "type": "function_call",
            "call_id": self.call_id,
            "name": self.name,
            "arguments": self.arguments,
        }


class FakeMessage:
    def __init__(self, content: str | None = None, tool_calls: list[Any] | None = None) -> None:
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls

class ScriptedLLM:
    """
    Replays a fixed list of replies, so an agent run is fully deterministic.

    This is the key to testing an agent at all: the loop's control flow is what
    we care about, and it must not depend on what a real model feels like doing
    today.
    """

    def __init__(self, script: list[FakeMessage]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, messages, **kwargs) -> Any:
        from arag.azure_clients import ChatResult
        from arag.telemetry import Usage

        self.calls.append({"messages": list(messages), "kwargs": kwargs})
        message = self.script.pop(0) if self.script else FakeMessage(content="done")

        usage = Usage(input_tokens=100, output_tokens=20, llm_calls=1)
        output_items = [call.model_dump(exclude_none=True) for call in message.tool_calls or []]
        if message.content is not None:
            output_items.append(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": message.content}],
                }
            )
        return ChatResult(
            content=message.content or "",
            tool_calls=list(message.tool_calls or []),
            output_items=output_items,
            status="completed",
            usage=usage,
        )


@pytest.fixture
def fake_message() -> type[FakeMessage]:
    return FakeMessage


@pytest.fixture
def fake_tool_call() -> type[FakeToolCall]:
    return FakeToolCall


@pytest.fixture
def scripted_llm() -> type[ScriptedLLM]:
    return ScriptedLLM
