"""Clean-field oracle for equations discovered on the practical simulation.

The ground-truth time derivative is the finite difference of the hidden noiseless field, the
discovered right-hand side is evaluated on that same field for every run of a split, and the
split is summarised by the median NMSE, the expression complexity and the MDBench fitness
``1 / (1 + NMSE) + exp(-complexity / 200)``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import sympy as sp

from experiments.simulation.dataset import run_path, time_window
from reinsympde.finite_difference import FiniteDifference
from reinsympde.mdbench_metrics import fitness, nmse

_ALIASES = (
    ("u0_xxxx", "uxxxx"),
    ("u0_xxx", "uxxx"),
    ("u0_xx", "uxx"),
    ("u0_x", "ux"),
    ("u0", "u"),
)


def rhs_text(expression: str) -> str:
    text = str(expression).strip()
    if "=" in text:
        text = text.split("=", 1)[1].strip()
    for src, dst in _ALIASES:
        text = re.sub(rf"\b{src}\b", dst, text)
    return text


def expression_complexity(expression: str) -> float:
    """Number of nodes of the expression tree."""
    rhs = rhs_text(expression)
    if not rhs:
        return float("inf")
    try:
        return float(sum(1 for _ in sp.preorder_traversal(sp.sympify(rhs))))
    except Exception:
        return float("inf")


def field_derivatives(u: np.ndarray, dx: float, dt: float) -> Dict[str, np.ndarray]:
    """Finite-difference derivatives of a field ``u[Nx, T]``."""

    def diff(order: int, axis: int, step: float) -> np.ndarray:
        return FiniteDifference(d=order, axis=axis, drop_endpoints=False)._differentiate(u, step)

    return {
        "u": u,
        "ux": diff(1, 0, dx),
        "uxx": diff(2, 0, dx),
        "uxxx": diff(3, 0, dx),
        "uxxxx": diff(4, 0, dx),
        "ut": diff(1, 1, dt),
    }


def evaluate_rhs(expression: str, derivatives: Dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Evaluate a discovered right-hand side on a grid."""
    x_grid = np.tile(np.asarray(x).reshape(-1, 1), (1, derivatives["u"].shape[1]))
    names = {
        "pi": np.pi,
        "e": np.e,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "arctan": np.arctan,
        "exp": np.exp,
        "log": np.log,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "Abs": np.abs,
        "x": x_grid,
    }
    names.update({k: v for k, v in derivatives.items() if k != "ut"})
    return np.asarray(eval(rhs_text(expression), {"__builtins__": {}}, names), dtype=float)


def score_run(npz_path: Path, expression: str, t_min: float, t_max: float) -> Dict[str, float]:
    with np.load(npz_path, allow_pickle=False) as data:
        n_clean = np.asarray(data["n_clean"], dtype=np.float64)
        x = np.asarray(data["x"], dtype=np.float64)
        t_full = np.asarray(data["t"], dtype=np.float64)
    keep = time_window(t_full, t_min, t_max)
    t = t_full[keep]
    u = n_clean[keep].T
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    derivatives = field_derivatives(u, dx, dt)
    y_true = derivatives["ut"]
    try:
        y_pred = evaluate_rhs(expression, derivatives, x)
        if y_pred.shape != y_true.shape:
            y_pred = np.broadcast_to(y_pred, y_true.shape)
    except Exception:
        y_pred = np.full(y_true.shape, np.nan)
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    error = float(nmse(y_true[finite].reshape(-1, 1), y_pred[finite].reshape(-1, 1))) if np.any(finite) else float("inf")
    complexity = expression_complexity(expression)
    score = float(fitness(error, int(complexity))) if np.isfinite(error) and np.isfinite(complexity) else float("inf")
    return {"nmse": error, "complexity": complexity, "fitness": score}


def _median(values: List[float]) -> float:
    finite = [float(v) for v in values if np.isfinite(v)]
    return float(np.median(finite)) if finite else float("inf")


def score_expression(dataset_dir: Path, expression: str, t_min: float, t_max: float) -> Dict[str, Dict[str, float]]:
    """Score one discovered equation on the training, validation and test runs."""
    dataset_dir = Path(dataset_dir)
    index = json.loads((dataset_dir / "index.json").read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, float]] = {}
    for split in ("train", "val", "test"):
        rows = [score_run(run_path(dataset_dir, rid), expression, t_min, t_max) for rid in index[split]]
        out[split] = {
            "median_nmse": _median([r["nmse"] for r in rows]),
            "complexity": _median([r["complexity"] for r in rows]),
            "median_fitness": _median([r["fitness"] for r in rows]),
        }
    return out
