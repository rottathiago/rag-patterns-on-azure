"""
Tests for the safe calculator.

The security tests here are the most important in the repository. The calculator
evaluates strings produced by a language model, and that model's input can come
from a retrieved document, which an attacker may control. If `safe_eval` can be
made to execute anything, the whole chain becomes remote code execution.

So we do not merely test that arithmetic works. We test that a representative
set of real escape techniques all fail.
"""

from __future__ import annotations

import pytest

from arag.tools.calculator import CalculationError, format_result, safe_eval


class TestArithmetic:
    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("2 + 2", 4),
            ("35 * 3", 105),
            ("25000 * 0.0415 * 5", 5187.5),
            ("(1 + 2) * 3", 9),
            ("10 / 4", 2.5),
            ("-5 + 10", 5),
            ("2 ** 10", 1024),
            ("17 % 5", 2),
            ("1,000 * 3", 3000),  # thousands separators are stripped
            ("2 ^ 8", 256),  # ^ is normalised to **
        ],
    )
    def test_evaluates(self, expression: str, expected: float) -> None:
        assert safe_eval(expression) == pytest.approx(expected)

    def test_compound_interest(self) -> None:
        # The Q4 calculation the agent is expected to make.
        assert safe_eval("25000 * (1 + 0.0415) ** 5 - 25000") == pytest.approx(5636.30, abs=0.01)


class TestSecurity:
    """Every one of these must raise. None may evaluate."""

    @pytest.mark.parametrize(
        "expression",
        [
            "__import__('os').system('echo pwned')",
            "().__class__.__bases__[0].__subclasses__()",
            "open('/etc/passwd').read()",
            "eval('1+1')",
            "exec('x=1')",
            "globals()",
            "lambda: 1",
            "[x for x in range(10)]",
            "print(1)",
            "1 if True else 2",
            "os.environ",
            "1; import os",
            "__builtins__",
            "(1).__class__",
            "{'a': 1}",
            "'string'",
            "f'{1+1}'",
            "x := 5",
        ],
    )
    def test_rejects_code_execution(self, expression: str) -> None:
        with pytest.raises(CalculationError):
            safe_eval(expression)

    def test_rejects_bare_names(self) -> None:
        # No variables exist, so any name is either an attack or a mistake.
        with pytest.raises(CalculationError):
            safe_eval("x + 1")

    def test_rejects_function_calls(self) -> None:
        with pytest.raises(CalculationError):
            safe_eval("abs(-1)")


class TestDenialOfService:
    """A compact expression must not be able to pin a CPU or exhaust memory."""

    def test_rejects_huge_exponent(self) -> None:
        with pytest.raises(CalculationError, match="Exponent too large"):
            safe_eval("9 ** 999999")

    def test_rejects_nested_exponent_bomb(self) -> None:
        with pytest.raises(CalculationError):
            safe_eval("9 ** 9 ** 9")

    def test_rejects_overlong_input(self) -> None:
        with pytest.raises(CalculationError, match="too long"):
            safe_eval("1+" * 300 + "1")

    def test_rejects_out_of_range_result(self) -> None:
        with pytest.raises(CalculationError, match="out of range"):
            safe_eval("10 ** 30")


class TestErrorHandling:
    def test_division_by_zero(self) -> None:
        with pytest.raises(CalculationError, match="Division by zero"):
            safe_eval("1 / 0")

    def test_empty(self) -> None:
        with pytest.raises(CalculationError, match="Empty"):
            safe_eval("   ")

    def test_syntax_error(self) -> None:
        with pytest.raises(CalculationError, match="Could not parse"):
            safe_eval("2 +")


class TestFormatting:
    def test_whole_numbers_have_no_decimals(self) -> None:
        assert format_result("35 * 3", 105.0) == "35 * 3 = 105"

    def test_thousands_separators(self) -> None:
        assert "5,187.5" in format_result("x", 5187.5)

    def test_keeps_cents(self) -> None:
        assert "0.05" in format_result("x", 0.05)


class TestCalculateTool:
    """The tool wrapper must return errors to the model, not raise."""

    def test_returns_error_text(self) -> None:
        from arag.tools.definitions import calculate

        result = calculate("__import__('os')")
        assert "Could not calculate" in result

    def test_returns_result(self) -> None:
        from arag.tools.definitions import calculate

        assert calculate("35 * 3") == "35 * 3 = 105"
