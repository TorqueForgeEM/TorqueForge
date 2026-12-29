"""Magnetisation formulas ("theta+180", the Halbach formula of the rotor builders) as numbers.

The formulas are part of stored results, so they may come from a project file someone else made: they are read as
arithmetic – numbers, the names given, ``+ - * / % **`` and the functions of :data:`FUNCTIONS` – and never run as
Python code.
"""

from __future__ import annotations

import ast
import operator

import numpy as np

FUNCTIONS = {"sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
             "atan2": np.arctan2, "sqrt": np.sqrt, "abs": np.abs, "floor": np.floor, "ceil": np.ceil,
             "radians": np.radians, "degrees": np.degrees}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MAX_LENGTH = 2000  # (the builders' formulas are far shorter; bounds the nesting as well)


def evaluate(formula, names: dict, functions: dict | None = None):
    """The value of ``formula`` (a number, or arithmetic in ``names``: numbers or arrays, and ``functions``,
    default :data:`FUNCTIONS`). Raises ValueError for anything else."""
    if isinstance(formula, int | float):
        return float(formula)
    text = str(formula).strip()
    if len(text) > _MAX_LENGTH:
        raise ValueError("Magnetisation direction: the formula is too long.")
    try:
        return _value(ast.parse(text, mode="eval").body, names, FUNCTIONS if functions is None else functions)
    except (SyntaxError, RecursionError, OverflowError, ZeroDivisionError, TypeError) as e:
        raise ValueError(f"Magnetisation direction {text[:80]!r} cannot be evaluated: {e}") from None


def _value(node: ast.expr, names: dict, functions: dict):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)  # (floats: a power of large integers overflows instead of taking for ever)
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](_value(node.left, names, functions), _value(node.right, names, functions))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_value(node.operand, names, functions))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions and not node.keywords:
        return functions[node.func.id](*(_value(a, names, functions) for a in node.args))
    raise ValueError(f"Magnetisation direction: {ast.unparse(node)[:80]!r} is not allowed in a formula.")
