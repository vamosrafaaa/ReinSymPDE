from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence


LAST_CRA_STATS: dict = {}

_MANDATORY_STAT_KEYS = (
    "cra_rounds_run",
    "cra_families_seen",
    "cra_bans_inserted",
    "cra_bans_capped",
    "cra_anywhere_bans_inserted",
    "cra_anywhere_bans_capped",
    "cra_stagnant_rounds",
    "cra_agree_pairs_checked",
    "cra_accepted",
    "cra_no_confident_halt",
    "cra_native_width_ok",
    "cra_nonlibraryable_gated",
    "cra_fit_quality_rejects",
    "cra_fit_quality_rejects_nonfinite",
    "cra_fit_quality_rejects_rel",
    "cra_rel_resid_rejects",
    "cra_perturb_rejects",
    "cra_junk_families_banned",
    "halt_reason",
    "halt",
)

_ARITH_CONNECTIVES = frozenset(
    {
        "add",
        "sub",
        "mul",
        "div",
        "pow",
        "+",
        "-",
        "*",
        "/",
        "^",
        "**",
    }
)
_TERM_TOKEN_RE = re.compile(r"^(x_\d+|u_?x{0,4}|CONSTANT(?:_\d+)?)$", re.IGNORECASE)

_NONLIB_OP_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])"
    r"(arctan|arcsin|arccos|sinh|cosh|tanh|sin|cos|tan|exp|log|ln)"
    r"(?![A-Za-z0-9_])"
)

_TRANSCENDENTAL_UNARY_NAMES = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "arcsin",
        "arccos",
        "arctan",
        "exp",
        "log",
        "ln",
        "sinh",
        "cosh",
        "tanh",
    }
)
_PROACTIVE_ANYWHERE_SCOPES = frozenset({"transcendental", "all_nonimplied"})

_NUM_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"([+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)"
    r"(?![A-Za-z0-9_])"
)
_CONSTANT_IDX_RE = re.compile(r"\bCONSTANT_\d+\b", re.IGNORECASE)
_X_FEATURE_RE = re.compile(r"\bx_(\d+)\b", re.IGNORECASE)


def unary_ops_from_family(
    fam: str | None,
    expr: str | None,
    unary_ops: Sequence[str] | None,
) -> set[str]:
    if not unary_ops:
        return set()
    text = " ".join(
        s for s in (str(fam) if fam else "", str(expr) if expr else "") if s
    )
    if not text:
        return set()
    out: set[str] = set()
    for raw in unary_ops:
        op = str(raw).strip()
        if not op:
            continue
        op_l = op.lower()
        if op_l in _ARITH_CONNECTIVES or op in _ARITH_CONNECTIVES:
            continue
        if _TERM_TOKEN_RE.match(op):
            continue
        try:
            pat = re.compile(
                rf"(?<![A-Za-z0-9_]){re.escape(op)}(?![A-Za-z0-9_])",
                re.IGNORECASE,
            )
        except re.error:
            continue
        if pat.search(text):
            out.add(op_l)
    return out


