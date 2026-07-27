"""
Tests for the tool layer: schema generation, dispatch, and error containment.

The dispatch tests matter because `dispatch` is the security boundary between
"the model asked" and "something happened". Its contract is unusual and worth
stating: **it must not raise for anything the model did wrong.** A hallucinated
tool name, malformed arguments, an unknown parameter — all of these must come
back as readable text so the model can correct itself. Only genuine bugs escape.
"""

from __future__ import annotations

from typing import Literal

import pytest

from arag import tools
from arag.tools.registry import ToolError, ToolRegistry, build_parameters, tool


class TestSchemaGeneration:
    def test_maps_python_types_to_json_schema(self) -> None:
        def sample(name: str, count: int, ratio: float, flag: bool) -> str:
            return ""

        schema = build_parameters(sample, {"name": "A name"})
        props = schema["properties"]

        assert props["name"] == {"type": "string", "description": "A name"}
        assert props["count"]["type"] == "integer"
        assert props["ratio"]["type"] == "number"
        assert props["flag"]["type"] == "boolean"

    def test_literal_becomes_enum(self) -> None:
        def sample(mode: Literal["fast", "slow"]) -> str:
            return ""

        schema = build_parameters(sample, {})
        assert schema["properties"]["mode"]["enum"] == ["fast", "slow"]

    def test_optional_allows_null(self) -> None:
        def sample(filter_by: str | None = None) -> str:
            return ""

        assert schema_type(build_parameters(sample, {}), "filter_by") == ["string", "null"]

    def test_strict_mode_requirements(self) -> None:
        """Strict decoding needs every property required and no extras allowed."""

        def sample(a: str, b: int = 1) -> str:
            return ""

        schema = build_parameters(sample, {})
        assert set(schema["required"]) == {"a", "b"}
        assert schema["additionalProperties"] is False

    def test_registered_tools_emit_valid_schemas(self) -> None:
        for schema in tools.REGISTRY.schemas():
            assert schema["type"] == "function"
            function = schema["function"]
            assert function["name"]
            # A weak description is the top cause of wrong-tool selection.
            assert len(function["description"]) > 60
            assert function["strict"] is True
            assert function["parameters"]["additionalProperties"] is False

    def test_every_expected_tool_is_registered(self) -> None:
        assert set(tools.REGISTRY.names()) == {
            "search_policies",
            "get_product",
            "query_rates",
            "query_fees",
            "query_transactions",
            "compare_products",
            "calculate",
        }

    def test_no_free_form_sql_tool_exists(self) -> None:
        """A deliberate absence, asserted so nobody 'helpfully' adds one."""
        for name in tools.REGISTRY.names():
            assert "run_sql" not in name
            assert "execute_query" not in name


def schema_type(schema: dict, field: str):
    return schema["properties"][field]["type"]


class TestArgumentParsing:
    def test_parses_json(self) -> None:
        assert tools.parse_arguments('{"query": "fees"}') == {"query": "fees"}

    def test_empty_is_no_arguments(self) -> None:
        assert tools.parse_arguments("") == {}

    def test_invalid_json_raises_tool_error(self) -> None:
        with pytest.raises(ToolError, match="not valid JSON"):
            tools.parse_arguments("{not json")

    def test_non_object_raises(self) -> None:
        with pytest.raises(ToolError, match="must be a JSON object"):
            tools.parse_arguments('["a"]')


class TestDispatch:
    @pytest.fixture
    def registry(self) -> ToolRegistry:
        registry = ToolRegistry()

        @tool(description="Echo the input back. " + "x" * 60, registry=registry)
        def echo(text: str) -> str:
            return f"echo: {text}"

        @tool(description="Always raises, to test containment. " + "x" * 60, registry=registry)
        def explode(text: str) -> str:
            raise RuntimeError("secret connection string leaked here")

        @tool(description="Sleeps forever, to test the timeout. " + "x" * 60, registry=registry)
        def hang(text: str) -> str:
            import time

            time.sleep(30)
            return "never"

        return registry

    def test_happy_path(self, registry: ToolRegistry) -> None:
        result = tools.dispatch("echo", {"text": "hi"}, registry=registry)
        assert result.ok
        assert result.output == "echo: hi"

    def test_unknown_tool_lists_alternatives(self, registry: ToolRegistry) -> None:
        result = tools.dispatch("imaginary", {}, registry=registry)
        assert not result.ok
        assert "no tool called" in result.output
        assert "echo" in result.output  # tells the model what it can use

    def test_unexpected_argument_is_reported(self, registry: ToolRegistry) -> None:
        result = tools.dispatch("echo", {"text": "hi", "bogus": 1}, registry=registry)
        assert not result.ok
        assert "bogus" in result.output

    def test_missing_argument_is_reported(self, registry: ToolRegistry) -> None:
        result = tools.dispatch("echo", {}, registry=registry)
        assert not result.ok
        assert "Wrong arguments" in result.output

    def test_exception_is_contained(self, registry: ToolRegistry) -> None:
        result = tools.dispatch("explode", {"text": "x"}, registry=registry)
        assert not result.ok
        assert "RuntimeError" in result.output

    def test_exception_details_are_not_leaked_to_the_model(self, registry: ToolRegistry) -> None:
        """The model's context may be shown to a user. Do not put secrets in it."""
        result = tools.dispatch("explode", {"text": "x"}, registry=registry)
        assert "secret connection string" not in result.output

    def test_timeout(self, registry: ToolRegistry) -> None:
        result = tools.dispatch("hang", {"text": "x"}, registry=registry, timeout=0.3)
        assert not result.ok
        assert "timed out" in result.output

    def test_dispatch_never_raises(self, registry: ToolRegistry) -> None:
        for name, args in [
            ("nope", {}),
            ("echo", {"wrong": 1}),
            ("explode", {"text": "x"}),
            ("echo", {}),
        ]:
            tools.dispatch(name, args, registry=registry)  # must not raise
