from __future__ import annotations

import copy
import re
from typing import Any, Mapping, Optional, Sequence

import numpy as np


RP_STATS: dict[str, Any] = {}

_RP_STAT_DEFAULTS: dict[str, Any] = {
    "rp_fires": 0,
    "rp_bags_run": 0,
    "rp_stages_run": 0,
    "rp_stages_accepted": 0,
    "rp_round1_accepts": 0,
    "rp_nonlib_kept": 0,
    "rp_expand_truncates": 0,
    "rp_junk_guard_halts": 0,
    "rp_motif_diversity_boost_inserts": 0,
    "rp_motif_diversity_boost_evictions": 0,
    "rp_refit_ok": 0,
    "rp_refit_fail": 0,
    "rp_pool_size": 0,
}


def reset_rp_state() -> None:
    global RP_STATS
    RP_STATS = dict(_RP_STAT_DEFAULTS)


def rp_active(cfg: Any) -> bool:
    if cfg is None:
        return False
    return bool(getattr(cfg, "mfh_residual_peel", False))


_TRANSCENDENTAL_RE = re.compile(
    r"\b(sin|cos|tan|exp|log|ln|sqrt|arcsin|arccos|arctan|sinh|cosh|tanh|inv)\b",
    re.IGNORECASE,
)


reset_rp_state()
