"""
The tool registry: turning Python functions into things an LLM can call.

What "tool calling" actually is
-------------------------------
It is easy to imagine the model reaching out and running your code. It does not.
The mechanics are much simpler, and understanding them removes most of the
mystery from agents:

  1. You send the model a JSON Schema description of each available function.
  2. The model replies — instead of prose — with a structured request:
     `{"name": "get_product", "arguments": "{\\"code\\": \\"PLAT-RW-24\\"}"}`.
  3. **Your code** decides whether to honour that, runs the function, and sends
     the result back as a new message.
  4. The model continues with that result in its context.

The model never executes anything. It only ever *asks*. Every actual side effect
happens in your process, under your control — which is exactly where the
security boundary belongs.

Why a registry
--------------
Hand-writing those JSON Schemas is tedious and, worse, they drift: someone
renames a parameter in Python and the schema still advertises the old name. The
model then sends arguments your function rejects.

So we generate the schema from the function's own type hints. One source of
truth, and it cannot go stale.

`strict: true`
--------------
We mark every tool schema strict. That makes the service *constrain decoding* to
your schema rather than merely encouraging the model to follow it — the model
becomes structurally incapable of inventing a parameter or omitting a required
one. It turns a whole category of runtime errors into an impossibility.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, get_args, get_origin, get_type_hints

_PYTHON_TO_JSON = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


class ToolError(RuntimeError):
    """A tool failed in a way the *model* should see and can recover from.

    This distinction matters. If `get_product("FOO")` finds nothing, crashing
    the agent is wrong — the model should be told "no such product, here are the
    valid codes" so it can retry with a good one. Recoverable failures are
    returned as text; genuine bugs are allowed to raise.
    """


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., str]
    parameters: dict[str, Any]
    #: Read-only tools are safe to retry and to run in parallel. A tool that
    #: writes anything should set this False and be treated far more carefully.
    read_only: bool = True

    def schema(self) -> dict[str, Any]:
        """The OpenAI function-calling schema for this tool."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
                "strict": True,
            },
        }


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self.tools.values()]

    def get(self, name: str) -> Tool | None:
        return self.tools.get(name)

    def names(self) -> list[str]:
        return list(self.tools)


def _json_type(annotation: Any) -> dict[str, Any]:
    """Map a Python type hint to a JSON Schema fragment."""
    if annotation in _PYTHON_TO_JSON:
        return {"type": _PYTHON_TO_JSON[annotation]}

    origin = get_origin(annotation)

    if origin is Literal:
        # A Literal becomes an enum, which under strict decoding means the model
        # *cannot* pass an invalid value. Far better than validating after the
        # fact and hoping it retries sensibly.
        return {"type": "string", "enum": [str(v) for v in get_args(annotation)]}

    if origin is list:
        (inner,) = get_args(annotation) or (str,)
        return {"type": "array", "items": _json_type(inner)}

    # Optional[X] is Union[X, None].
    args = [a for a in get_args(annotation) if a is not type(None)]
    if len(args) == 1:
        return _json_type(args[0])

    return {"type": "string"}


def build_parameters(func: Callable[..., Any], descriptions: dict[str, str]) -> dict[str, Any]:
    """Derive a JSON Schema object from a function signature."""
    signature = inspect.signature(func)

    # Resolve annotations properly. Under `from __future__ import annotations`
    # — which every module in this repo uses — `inspect.signature` hands back
    # the *strings* "int" and "Literal['a','b']" rather than the types. Without
    # this call every parameter would silently be typed as a string, and the
    # model would lose the enum constraints it relies on. A quiet, nasty bug.
    try:
        hints = get_type_hints(func)
    except Exception:  # noqa: BLE001 - forward refs we cannot resolve
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, param in signature.parameters.items():
        if name == "self":
            continue
        annotation = hints.get(name, param.annotation)
        if annotation is inspect.Parameter.empty:
            annotation = str
        schema = _json_type(annotation)
        if name in descriptions:
            schema["description"] = descriptions[name]
        properties[name] = schema

        # Strict mode requires every property to be listed in `required`.
        # Genuinely optional parameters are expressed by allowing null.
        required.append(name)
        if param.default is not inspect.Parameter.empty and param.default is None:
            existing = schema.get("type", "string")
            schema["type"] = [existing, "null"] if isinstance(existing, str) else existing

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        # Strict mode also requires this. It stops the model from smuggling in
        # extra keys your function never expected.
        "additionalProperties": False,
    }


#: The registry every tool decorates into.
REGISTRY = ToolRegistry()


def tool(
    *,
    description: str,
    params: dict[str, str] | None = None,
    read_only: bool = True,
    registry: ToolRegistry | None = None,
) -> Callable[[Callable[..., str]], Callable[..., str]]:
    """
    Decorator that registers a function as an LLM-callable tool.

    The `description` is not documentation — it is a **prompt**. It is the only
    thing the model reads when choosing between tools, and vague descriptions
    are the number one cause of an agent picking the wrong one. Say what the
    tool does, when to use it, and when *not* to.
    """

    def decorator(func: Callable[..., str]) -> Callable[..., str]:
        target = registry or REGISTRY
        target.register(
            Tool(
                name=func.__name__,
                description=description,
                func=func,
                parameters=build_parameters(func, params or {}),
                read_only=read_only,
            )
        )
        return func

    return decorator
