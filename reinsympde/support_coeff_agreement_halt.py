from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from reinsympde.gt_free_quorum_halt import extract_additive_coeffs_gt_free


LAST_SCAH_STATS: dict = {}

_MANDATORY_STAT_KEYS = (
    "fire_gate_attempts",
    "fire_gate_passes",
    "fire_gate_fails",
    "term_sets_seen",
    "cache_hits",
    "cache_misses",
    "sr_retries_scheduled",
    "sr_retries_completed",
    "sr_outcomes_stored",
    "confirm_holdout_outcomes",
    "library_lsq_rescues",
    "agreed_support_coeff_refits",
    "agreement_checks",
    "agreement_passes",
    "agreement_fails",
    "dominance_checks",
    "dominance_passes",
    "dominance_fails",
    "scah_halts",
    "njh_bypassed",
    "absolute_aic_floors_bypassed",
    "canonicalization_fails",
    "ineligible_refunds",
    "collapsed_support_diversity_boosts",
    "collapse_refunds_capped",
    "scah_max_sr_retries",
    "scah_agree_k",
    "scah_coeff_rel_tol",
    "scah_fire_aic_rel_tol",
    "scah_min_agree_terms",
    "scah_support_coeff_atol",
    "scah_dominance_rel_margin",
    "scah_holdout_frac",
    "scah_fixed_term_rearm_budget",
    "term_sets_exhausted",
    "halt_reason",
)

_EPS = 1e-12

_NONCANON_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])"
    r"(arctan|arcsin|arccos|sinh|cosh|tanh|sin|cos|tan|exp|log|ln)"
    r"(?![A-Za-z0-9_])"
)


def _finite(x: Any) -> bool:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return v == v and v not in (float("inf"), float("-inf"))


@dataclass
class ScahConfig:
    enabled: bool = False
    scah_max_sr_retries: int = 3
    scah_agree_k: int = 2
    scah_coeff_rel_tol: float = 0.15
    scah_fire_aic_rel_tol: float = 0.15
    scah_min_agree_terms: int = 2
    scah_support_coeff_atol: float = 1e-6
    scah_dominance_rel_margin: float = 0.10
    scah_holdout_frac: float = 0.25
    scah_retry_seed_stride: int = 17
    scah_max_schedule_mult: int = 2
    scah_max_collapse_refunds: int | None = None

    def __post_init__(self) -> None:
        if self.scah_max_collapse_refunds is None:
            self.scah_max_collapse_refunds = int(self.scah_max_sr_retries)
        if not self.enabled:
            return
        if int(self.scah_max_sr_retries) not in (1, 2, 3):
            raise ValueError(
                f"scah_max_sr_retries must be in {{1,2,3}} (got {self.scah_max_sr_retries})"
            )
        if int(self.scah_agree_k) != 2:
            raise ValueError(f"scah_agree_k must be 2 (got {self.scah_agree_k})")
        if float(self.scah_coeff_rel_tol) <= 0.0:
            raise ValueError("scah_coeff_rel_tol must be > 0")
        if float(self.scah_fire_aic_rel_tol) <= 0.0:
            raise ValueError("scah_fire_aic_rel_tol must be > 0")
        if int(self.scah_min_agree_terms) < 1:
            raise ValueError("scah_min_agree_terms must be >= 1")
        if float(self.scah_support_coeff_atol) < 0.0:
            raise ValueError("scah_support_coeff_atol must be >= 0")
        if float(self.scah_dominance_rel_margin) <= 0.0:
            raise ValueError("scah_dominance_rel_margin must be > 0")
        if not (0.0 < float(self.scah_holdout_frac) <= 0.5):
            raise ValueError("scah_holdout_frac must be in (0, 0.5]")
        if int(self.scah_retry_seed_stride) < 1:
            raise ValueError("scah_retry_seed_stride must be >= 1")
        if int(self.scah_max_schedule_mult) < 1:
            raise ValueError("scah_max_schedule_mult must be >= 1")
        if int(self.scah_max_collapse_refunds) < 0:
            raise ValueError("scah_max_collapse_refunds must be >= 0")


def scah_eligible_pool_size(entry: "ScahTermSetCacheEntry | None") -> int:
    if entry is None:
        return 0
    return len(list(entry.outcomes or []))


def scah_best_multi_term_outcome(
    entry: "ScahTermSetCacheEntry | None",
    *,
    min_agree_terms: int = 2,
) -> ScahSrOutcome | None:
    if entry is None:
        return None
    min_terms = max(1, int(min_agree_terms))
    best: ScahSrOutcome | None = None
    best_key: tuple | None = None
    for o in list(entry.outcomes or []):
        if o is None:
            continue
        support = getattr(o, "support", None)
        n_terms = len(support) if isinstance(support, frozenset) else 0
        if n_terms < min_terms:
            continue
        mse = getattr(o, "holdout_mse", None)
        mse_v = float(mse) if mse is not None and _finite(mse) else float("inf")
        aic = getattr(o, "aic", None)
        aic_v = float(aic) if aic is not None and _finite(aic) else float("inf")
        key = (mse_v, aic_v, -n_terms, int(getattr(o, "attempt_idx", 0) or 0))
        if best is None or best_key is None or key < best_key:
            best = o
            best_key = key
    return best


def scah_needs_confirm_holdout(
    entry: "ScahTermSetCacheEntry | None",
    *,
    agree_k: int,
    min_agree_terms: int = 2,
) -> bool:
    pool = scah_eligible_pool_size(entry)
    if pool < 1 or pool >= max(1, int(agree_k)):
        return False
    return scah_best_multi_term_outcome(
        entry, min_agree_terms=int(min_agree_terms)
    ) is not None


def scah_fixed_term_rearm_budget(
    cfg: ScahConfig | None,
    entry: "ScahTermSetCacheEntry | None" = None,
) -> int:
    if cfg is None or not cfg.enabled:
        return 0
    wall = int(cfg.scah_max_sr_retries) * max(1, int(cfg.scah_max_schedule_mult))
    refund_cap = int(
        cfg.scah_max_collapse_refunds
        if cfg.scah_max_collapse_refunds is not None
        else cfg.scah_max_sr_retries
    )
    base = int(min(wall, int(cfg.scah_max_sr_retries) + max(0, refund_cap)))
    if entry is not None and scah_needs_confirm_holdout(
        entry,
        agree_k=int(cfg.scah_agree_k),
        min_agree_terms=int(cfg.scah_min_agree_terms),
    ):
        tight = int(entry.fire_count) + 1
        return int(min(base, max(tight, int(cfg.scah_agree_k) + 1)))
    return base


def _normalize_basis_key(key: str) -> str:
    s = str(key).strip()
    s = s.replace("**", "^")
    s = s.replace(" ", "")
    s = s.replace("u_ux", "u*ux")
    return s


def _library_aliases(valid_term_names: Sequence[str] | None) -> set[str]:
    out: set[str] = set()
    for raw in valid_term_names or []:
        t = str(raw).strip()
        if not t:
            continue
        out.add(t)
        out.add(_normalize_basis_key(t))
        out.add(t.replace("*", "_"))
        out.add(_normalize_basis_key(t.replace("_", "*")))
    return out


def prune_negligible_support_coeffs(
    coeffs: Mapping[str, float] | None,
    *,
    rel_margin: float,
    atol: float = 0.0,
) -> dict[str, float]:
    if not coeffs:
        return {}
    clean: dict[str, float] = {}
    for k, v in dict(coeffs).items():
        if not _finite(v):
            continue
        fv = float(v)
        if abs(fv) < float(atol):
            continue
        clean[str(k)] = fv
    if not clean:
        return {}
    max_c = max(abs(v) for v in clean.values())
    if max_c <= _EPS:
        return {}
    thr = float(rel_margin) * max_c
    return {
        k: v
        for k, v in clean.items()
        if abs(v) + _EPS >= thr
    }


def canonicalize_expression_to_support_coeffs(
    expression: str | None, valid_term_names: Sequence[str] | None, *, coeff_atol: float
) -> tuple[frozenset[str], dict[str, float]] | None:
    if expression is None or not str(expression).strip():
        return None
    expr = str(expression).strip()
    if _NONCANON_RE.search(expr) is not None:
        return None
    raw = extract_additive_coeffs_gt_free(expr)
    if not raw:
        return None
    lib = _library_aliases(valid_term_names)
    coeffs: dict[str, float] = {}
    for k, v in raw.items():
        if not _finite(v):
            return None
        if abs(float(v)) < float(coeff_atol):
            continue
        nk = _normalize_basis_key(str(k))
        if lib and nk not in lib and str(k).strip() not in lib:
            if _NONCANON_RE.search(nk) is not None:
                return None
            if re.search(r"[^A-Za-z0-9_\*\^]", nk):
                return None
            if lib and not any(
                part in lib for part in nk.replace("^", "*").split("*") if part
            ):
                if nk not in lib:
                    return None
        coeffs[nk] = float(v) + float(coeffs.get(nk, 0.0))
    coeffs = {k: v for k, v in coeffs.items() if abs(v) >= float(coeff_atol)}
    if not coeffs:
        return None
    return frozenset(coeffs.keys()), coeffs


@dataclass
class ScahSrOutcome:
    term_set_key: tuple[str, ...]
    attempt_idx: int
    expression: str | None
    support: frozenset
    coeffs: dict[str, float]
    aic: float | None = None
    episode: int | None = None
    seq_id: int | None = None
    from_cascade: bool = False
    source: str = ""
    holdout_mse: float | None = None


@dataclass
class ScahTermSetCacheEntry:
    term_set_key: tuple[str, ...]
    fire_count: int = 0
    schedule_count: int = 0
    outcomes: list = field(default_factory=list)
    halted: bool = False
    exhausted: bool = False
    halt_expression: str | None = None
    agreeing_support: frozenset | None = None
    collapsed_expressions: list = field(default_factory=list)
    collapsed_supports: list = field(default_factory=list)
    collapse_refunds: int = 0
    agreement_ladder_refunds: int = 0
    confirm_budget_forced: bool = False


