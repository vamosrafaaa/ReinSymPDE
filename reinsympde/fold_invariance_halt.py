from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np


LAST_FIH_STATS: dict = {}

_MANDATORY_STAT_KEYS = (
    "fold_gate_passes",
    "fold_gate_fails",
    "fold_gate_attempts",
    "micro_quorum_halts",
    "diversity_boost_soft_pushes",
    "diversity_boost_hard_pushes",
    "rl_residual_bonus_applied",
    "rl_residual_bonus_sum",
    "sufficiency_probe_attempts",
    "sufficiency_probe_vetoes",
    "sufficiency_probe_best_improvement",
    "library_ceiling_attempts",
    "library_ceiling_rejects",
    "residual_orthogonality_attempts",
    "residual_orthogonality_vetoes",
    "rl_ceiling",
    "shadow_support_updates",
    "shadow_support_size",
    "shadow_rl_credit_penalties",
    "shadow_rl_credit_bonuses",
    "shadow_rl_credit_penalty_sum",
    "shadow_rl_credit_bonus_sum",
    "shadow_diversity_boost_pushes_capped",
    "shadow_sr_proposals_scanned",
    "shadow_sr_downweights_applied",
    "n_folds",
    "coeff_spread_rel_tol",
    "fold_quality_collapse_factor",
    "micro_quorum_k",
)


_SYMPY_FUNC_ALIASES = {
    "atan": "arctan",
    "asin": "arcsin",
    "acos": "arccos",
    "Abs": "abs",
    "log": "log",
    "exp": "exp",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "sqrt": "sqrt",
}

_LIBRARY_SUPPORT_OK_SYMBOLS = frozenset({"pi", "E", "I", "oo"})


def is_ade_research_veto_reason(reason: str | None) -> bool:
    r = str(reason or "")
    if r == "fold_insufficiency_veto":
        return True
    if r == "ade_library_too_narrow":
        return True
    if r == "library_support_reject":
        return True
    if r.startswith("library_ceiling") and not r.endswith("_ok"):
        return True
    if r in ("residual_orthogonality_ok", "residual_orthogonality_no_unused"):
        return False
    if r.startswith("residual_orthogonality"):
        return True
    return False


