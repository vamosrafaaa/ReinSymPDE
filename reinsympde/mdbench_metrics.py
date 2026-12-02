# Metrics and equation parsing adapted from MDBench (MIT License,
# Copyright (c) 2025 Jonathan Gryak); see NOTICE in the repository root.

import re
from typing import List, Optional

import numpy as np
import sympy as sp


def nmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Normalized mean squared error."""
    assert isinstance(y_true, np.ndarray), f"y_true is not a numpy array: {type(y_true)}"
    assert isinstance(y_pred, np.ndarray), f"y_pred is not a numpy array: {type(y_pred)}"
    assert y_true.shape == y_pred.shape, f"y_true.shape: {y_true.shape}, y_pred.shape: {y_pred.shape}"
    epsilon = 1e-10
    return np.sum((y_true - y_pred) ** 2) / (np.sum(y_true ** 2) + epsilon)


def fitness(nmse: float, complexity: int) -> float:
    """MDBench fitness: 1 / (1 + NMSE) + exp(-complexity / 200)."""
    lam = 1.0
    L = 200
    return 1 / (1 + nmse) + lam * np.exp(-complexity / L)


def format_equation(expr: str) -> str:
    expr = re.sub(r"(\d+\.?\d*) (1)", repl=r"\1 * \2", string=expr)
    expr = re.sub(r"(\d+\.?\d*) (\w+)", repl=r"\1 * \2", string=expr)
    expr = re.sub(r"(x_\d+) (x_\d+)", repl=r"\1 * \2", string=expr)
    expr = re.sub(r"(\w+)\^(\d+)(\w+)", repl=r"\1**\2 * \3", string=expr)
    expr = expr.replace("^", "**")
    expr = re.sub(r"(?<=[0-9a-zA-Z\)])u", "*u", expr)
    return expr


def str_to_sympy(expressions: str) -> List[sp.Expr]:
    expressions = expressions.split("\n")
    equations = []
    for expr in expressions:
        expr = format_equation(expr)
        if "=" not in expr:
            equation = sp.sympify(expr)
        else:
            lhs, rhs = expr.split("=")
            lhs = sp.sympify(lhs.strip())
            try:
                rhs = sp.sympify(rhs.strip())
            except Exception as e:
                print("Warning: Failed to convert the equation to sympy: ", expr)
                print(e)
                rhs = None
            equation = sp.Eq(lhs, rhs)
        equations.append(equation)
    return equations


