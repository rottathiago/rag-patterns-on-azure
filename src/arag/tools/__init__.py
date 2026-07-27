"""
Tool execution: dispatch, validation, timeouts.

This module is the security boundary between "the model asked for something"
and "something happened". Everything the model requests passes through
`dispatch`, which:

  - refuses tools that are not registered (a model can hallucinate a tool name),
  - refuses malformed JSON arguments,
  - refuses unexpected arguments,
  - enforces a wall-clock timeout,
  - converts any exception into a message the model can read and recover from.

The last point deserves emphasis. In ordinary code an exception should
propagate. In an agent loop, a tool exception is usually the model's *mistake*
— a bad date format, a product code it invented — and the right response is to
tell it so and let it try again. Reserve hard failures for genuine bugs.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Any

from arag.config import get_settings
from arag.telemetry import GEN_AI_TOOL_NAME, span

# Importing the definitions module is what registers the tools.
from arag.tools import definitions  # noqa: F401
from arag.tools.definitions import LAST_SOURCES, TOOL_USAGE, reset_tool_state
from arag.tools.registry import REGISTRY, Tool, ToolError, ToolRegistry, tool

__all__ = [
    "REGISTRY",
    "Tool",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "dispatch",
    "tool",
    "LAST_SOURCES",
    "TOOL_USAGE",
    "reset_tool_state",
]

# A dedicated pool so a slow tool cannot block the interpreter's main thread and
# so timeouts are enforceable. Small on purpose: these tools hit one database.
_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="arag-tool")


@dataclass
class ToolResult:
    name: str
    arguments: dict[str, Any]
    output: str
    ok: bool = True
    duration_seconds: float = 0.0

    def preview(self, width: int = 130) -> str:
        flat = " ".join(self.output.split())
        return flat[:width] + ("…" if len(flat) > width else "")


def parse_arguments(raw: str) -> dict[str, Any]:
    """Parse the JSON argument string from a tool call.

    Even with strict schemas this can fail — a truncated response, or a model
    that ignores the schema. Handle it rather than letting json.JSONDecodeError
    escape into the agent loop.
    """
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ToolError(f"Arguments were not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ToolError("Arguments must be a JSON object.")
    return parsed


def dispatch(
    name: str,
    arguments: dict[str, Any],
    *,
    registry: ToolRegistry | None = None,
    timeout: float | None = None,
) -> ToolResult:
    """Run one tool call safely. Never raises for model-caused problems."""
    import time

    registry = registry or REGISTRY
    timeout = timeout if timeout is not None else get_settings().agent_tool_timeout_seconds

    target = registry.get(name)
    if target is None:
        return ToolResult(
            name=name,
            arguments=arguments,
            output=(
                f"There is no tool called {name!r}. Available tools: {', '.join(registry.names())}."
            ),
            ok=False,
        )

    allowed = set(target.parameters.get("properties", {}))
    unexpected = set(arguments) - allowed
    if unexpected:
        return ToolResult(
            name=name,
            arguments=arguments,
            output=(
                f"Unexpected argument(s) for {name}: {', '.join(sorted(unexpected))}. "
                f"Accepted arguments: {', '.join(sorted(allowed))}."
            ),
            ok=False,
        )

    started = time.perf_counter()
    with span(f"tool {name}", **{GEN_AI_TOOL_NAME: name}) as sp:
        try:
            future = _EXECUTOR.submit(target.func, **arguments)
            output = future.result(timeout=timeout)
            ok = True
        except FutureTimeout:
            output = f"Tool {name} timed out after {timeout:.0f}s. Try a narrower query."
            ok = False
        except TypeError as exc:
            output = f"Wrong arguments for {name}: {exc}"
            ok = False
        except ToolError as exc:
            output = str(exc)
            ok = False
        except Exception as exc:  # noqa: BLE001
            # Do not leak internals (connection strings, file paths) to the
            # model — its context may end up in front of a user.
            output = f"Tool {name} failed: {type(exc).__name__}. Try a different approach."
            ok = False
            sp.set_attribute("arag.tool_exception", repr(exc)[:500])

        duration = time.perf_counter() - started
        sp.set_attribute("arag.tool_ok", ok)
        sp.set_attribute("arag.tool_duration_s", duration)

    return ToolResult(
        name=name, arguments=arguments, output=str(output), ok=ok, duration_seconds=duration
    )
