from __future__ import annotations

import ast
import hashlib
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Mapping, MutableMapping, Optional, Sequence

import numpy as np


VP_STATS: dict[str, Any] = {}
_VP_TEMP_STATE: dict[str, Any] = {}

_VP_STAT_DEFAULTS: dict[str, Any] = {
    "vp_fires": 0,
    "vp_views_run": 0,
    "vp_pool_unique_skels": 0,
    "vp_pool_nonlib_kept": 0,
    "vp_sterile_pools": 0,
    "vp_sterile_events": 0,
    "vp_temp_rungs_used": 0,
    "vp_refit_ok": 0,
    "vp_refit_success": 0,
    "vp_refit_fail": 0,
    "vp_motif_bans": 0,
    "vp_motif_diversity_boost_inserts": 0,
    "vp_motif_diversity_boost_evictions": 0,
    "vp_pool_size": 0,
}


def reset_vp_state() -> None:
    global VP_STATS, _VP_TEMP_STATE
    VP_STATS = dict(_VP_STAT_DEFAULTS)
    _VP_TEMP_STATE = {}


def vp_active(cfg: Any) -> bool:
    if cfg is None:
        return False
    return bool(getattr(cfg, "mfh_view_portfolio", False))


reset_vp_state()
