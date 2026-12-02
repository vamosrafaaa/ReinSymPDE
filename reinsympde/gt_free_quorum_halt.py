from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Iterable, Sequence

import re

LAST_QUORUM_STATS: dict = {}


@dataclass
class QuorumHaltConfig:
    enabled: bool = False
    k: int = 3
    coeff_rel_tol: float = 0.15
    max_cascade_fires: int = 3
    prefer_cascade: bool = True
    aic_halt_ceiling: float | None = None
    max_combo_pool: int = 24


def extract_additive_coeffs_gt_free(expression: str) -> dict[str, float]:
    if expression is None:
        return {}
    try:
        import sympy as sp

        rhs = str(expression)
        if "=" in rhs:
            rhs = rhs.split("=", 1)[-1].strip()
        else:
            rhs = rhs.strip()
        if not rhs:
            return {}
        sympy_expr = sp.expand(sp.sympify(rhs))
        term_args = sp.Add.make_args(sympy_expr)
        out: dict[str, float] = {}
        for term in term_args:
            c, rest = term.as_coeff_Mul()
            basis = sp.Integer(1) if rest == 1 else rest
            key = str(basis)
            out[key] = float(c) + float(out.get(key, 0.0))
        return out
    except Exception:
        return {}


