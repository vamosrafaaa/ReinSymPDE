from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import re
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Iterator

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MDBENCH_ROOT = _REPO_ROOT / "mdbench-main"
if _MDBENCH_ROOT.is_dir() and str(_MDBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_MDBENCH_ROOT))

import reinsympde.discovery_core as discovery_core
from reinsympde.benchmark_data import (
    DEFAULT_NPZ,
    MDBENCH_TRAIN_RATIO,
    discovery_workspace as fixed_discovery_workspace,
    get_fixed_terms,
    load_mdbench_train,
    resolve_npz,
    resolve_stem_and_pde,
)
from reinsympde.mdbench_bridge import (
    MDBENCH_EASY_1D,
    MDBENCH_EASY_2D,
    MDBENCH_EASY_3D,
    PDE_DISCOVERY_BENCHMARK_KWARGS_2D,
    PDE_DISCOVERY_BENCHMARK_KWARGS_3D,
    PDE_DISCOVERY_BENCHMARK_KWARGS_MULTIVAR,
    expression_complexity,
    predict_discovered_ut,
)
from reinsympde.mdbench_metrics import nmse as mdbench_nmse
import reinsympde.term_selection as tsn
from reinsympde.term_selection import (
    BFGS_REFINEMENT_MODES,
    _COEFF_NUM_OPT,
    _extract_dsg_sin_u_sin_2u_amps,
    _extract_linear_primitive_coefficients,
    calculate_derivatives_finite_difference,
    main as term_selection_main,
    validate_expression_coefficients,
    validate_expression_terms,
)
from reinsympde.pde_configs import get_pde_equation_config

SUPPORTED_STEMS = tuple(sorted(MDBENCH_EASY_1D))
_BASE_SUPPORTED_STEMS = SUPPORTED_STEMS
SUPPORTED_2D_STEMS = tuple(sorted(MDBENCH_EASY_2D))
SUPPORTED_3D_STEMS = tuple(sorted(MDBENCH_EASY_3D))
NLS_STEM = "nls"
RD_STEM = "reaction_diffusion_2d"
SG_STEM = "sine_gordon_sys"
MULTIVAR_TARGETS = ("ut", "vt")
NLS_TARGETS = MULTIVAR_TARGETS
DEFAULT_OUTPUT = Path("outputs/summary.json")
DEFAULT_REJECTION_TIERS = "0.3:0.999,0.5:0.8,1:0"
DEFAULT_SEED = 1
DEFAULT_BFGS_MODE = "top3_sample_eval_top1_simplify"
FD_MODE = "our_fd"

GRID3D_DIVERSITY_BOOST_SEED_ANYWHERE_OPS = (
    "arctan,tan,sin,cos,exp,log,arcsin,arccos,sinh,cosh,tanh,inv"
)
GRID3D_DIVERSITY_BOOST_ANYWHERE_PENALTY = 12.0
GRID3D_DIVERSITY_BOOST_FIRST_TOKEN_PENALTY = 10.0
GRID3D_DIVERSITY_BOOST_FAMILY_BAN_TOP_M = 8
GRID3D_DIVERSITY_BOOST_FAMILY_MODE = "affine"

GRID3D_SPATIAL_XY_MARGIN = 1
GRID3D_SPATIAL_Z_MARGIN = 1
GRID3D_SPATIAL_T_MARGIN = 0

SPATIAL_XY_MARGIN = 2
SPATIAL_T_MARGIN = 0
MECH_INTERIOR_MARGIN_DEFAULT = "off"
MECH_INTERIOR_MARGIN_CHOICES = ("off", "auto")
MECH_INTERIOR_XY_DEFAULT = 1
MECH_INTERIOR_SCOPE_DEFAULT = "both"
MECH_INTERIOR_SCOPE_CHOICES = ("eval", "both")
MECH_SIMPLIFY_REL_DEFAULT = "legacy"
MECH_SIMPLIFY_REL_CHOICES = ("legacy", "data")
MECH_SIMPLIFY_ANISO_DEFAULT = 10.0
MECH_SIMPLIFY_REL_SCOPE_DEFAULT = "any"
MECH_SIMPLIFY_REL_SCOPE_CHOICES = ("any", "n_dim2")
MECH_SIMPLIFY_ANISO_COLS_DEFAULT = "all"
MECH_SIMPLIFY_ANISO_COLS_CHOICES = ("all", "nonconst")
MECH_ANISO_TIME_DERIV_SKIP = frozenset({"utt", "vtt", "wtt"})

SOURCEFREE_CHANNEL = "navier_stokes_channel"
SOURCEFREE_CYLINDER = "navier_stokes_cylinder"
SOURCEFREE_LASER = "heat_laser"
SOURCEFREE_RD_CYL = "reaction_diffusion_cylinder"
SOURCEFREE_STEMS = frozenset(
    {
        SOURCEFREE_CHANNEL,
        SOURCEFREE_CYLINDER,
        SOURCEFREE_LASER,
        SOURCEFREE_RD_CYL,
    }
)
SOURCEFREE_3D_STEMS = frozenset({SOURCEFREE_LASER})
SOURCEFREE_MULTIVAR_STEMS = frozenset(
    {SOURCEFREE_CHANNEL, SOURCEFREE_CYLINDER, SOURCEFREE_RD_CYL}
)
SOURCEFREE_NS_TARGETS = ("ut", "vt")
SOURCEFREE_CYLINDER_TARGETS = ("ut", "vt", "pt")
SOURCEFREE_RD_TARGETS = ("ut", "vt", "pt", "at", "bt", "ct")
SOURCEFREE_DEFAULT_NPZ = {
    stem: Path(f"mdbench-main/processed/data/pde/{stem}/{stem}.npz")
    for stem in SOURCEFREE_STEMS
}
SOURCEFREE_OUTPUT = Path(
    "outputs/sourcefree_summary.json"
)
SOURCEFREE_3D_Z_MARGIN = 0
MARGIN_STEMS = frozenset({RD_STEM, SOURCEFREE_RD_CYL})
SOURCEFREE_TARGET_CHOICES = (
    list(dict.fromkeys(list(MULTIVAR_TARGETS) + ["pt"] + list(SOURCEFREE_RD_TARGETS)))
)


MECH_BAN_UNARY_ANYWHERE_OPS = GRID3D_DIVERSITY_BOOST_SEED_ANYWHERE_OPS
MECH_BAN_TAN_ANYWHERE_PENALTY = 12.0

MECH_FD_ACC4_ORDER = 4

MECH_HALT_SPARSE_AIC_SLACK = 10.0

MECH_MREFIT_TAU = 0.01
MECH_MREFIT_MAX_EXP = 4
MECH_MREFIT_MAX_COLS = 256
MECH_CENSUS_MAXDEG_DEFAULT = 3
MECH_CENSUS_HARVEST_CHOICES = ("off", "pool", "all")
MECH_CENSUS_CAPTURE_TIER_DEFAULT = "shape"
MECH_CENSUS_CAPTURE_TIER_CHOICES = ("shape", "n_state")
MECH_CENSUS_CONST_DEFAULT = "one"
MECH_CENSUS_CONST_CHOICES = ("one", "span")
MECH_HARVEST_STATE_CLOSURE_DEFAULT = "off"
MECH_HARVEST_STATE_CLOSURE_CHOICES = ("off", "poly")
MECH_SR_STRUCTURE_REFIT_DEFAULT = "off"
MECH_SR_STRUCTURE_REFIT_CHOICES = ("off", "on")
MECH_SR_STRUCTURE_SCORE_DEFAULT = "aic_disc"
MECH_SR_STRUCTURE_SCORE_CHOICES = ("aic_disc", "aic_plain")
MECH_SR_STRUCTURE_K_UNARY_DEFAULT = 1.0
MECH_SR_STRUCTURE_MAX_BASES_DEFAULT = 24
MECH_SR_STRUCTURE_MAX_ATOMS_DEFAULT = 16
MECH_SR_STRUCTURE_BUDGET_S_DEFAULT = 240.0
MECH_SR_STRUCTURE_ATOM_BUDGET_S_DEFAULT = 1.5
MECH_CENSUS_SEED_MODE_DEFAULT = "legacy"
MECH_CENSUS_SEED_MODE_CHOICES = ("legacy", "sr_only")
MECH_SR_MIN_EPISODE_SUPPORT_DEFAULT = 1
MECH_SR_HARVEST_RECURSE_DEFAULT = "recurse"
MECH_SR_HARVEST_RECURSE_CHOICES = ("recurse", "additive")
MECH_HARVEST_CROSS_TARGET_DEFAULT = "off"
MECH_HARVEST_CROSS_TARGET_CHOICES = ("off", "union", "union_state", "union_grow")
MECH_SR_STRUCTURE_UNARY_REL_FACTOR = 2.0
_MECH_CAND_PATTERNS = (
    re.compile(r"simplified=(?P<e>.+?) aic="),
    re.compile(r"banned final family \((?P<e>.+)\) ps="),
    re.compile(r"sibling-refit\s+AIC=[-+\d.enan]+:\s+(?P<e>.+)$"),
    re.compile(r"adopt [^:]*: (?P<e>.+?) \| from"),
)

CORE_RUN_KWARGS = dict(
    sr_beam_type="search",
    sr_beam_size=1,
    sr_beam1_diversity_boost_cascade=True,
    sr_cascade_early_stop_aic_floor=-18.0,
    sr_cascade_distraction_aic_floor=-14.0,
    sr_cascade_buffer_min_gap=0.0001,
    sr_cascade_re_bfgs_aic_floor=-10.0,
    sr_cascade_sample_top_k=4,
    sr_cascade_resimplify_after_re_bfgs=True,
    sr_cascade_min_episode_gap=5,
    sr_cascade_mse_pick_factor=2.0,
    sr_cascade_mse_pick_aic_ceiling=0.0,
    sr_aic_ut_quantile=0.3,
    sr_cascade_seed_first_token_bans=True,
    sr_diversity_boost_rounds=2,
    sr_diversity_boost_first_token_penalty=5.0,
    sr_diversity_boost_protect_mul_mode="binary_only",
    sr_diversity_boost_family_ban_top_m=4,
    sr_diversity_boost_pool_target=10,
    sr_diversity_boost_stagnation_exit_patience=3,
    sr_diversity_boost_max_per_skeleton=0,
    num_point_samples=20,
    global_tier_sampler=True,
    sampler_rejection_tiers=DEFAULT_REJECTION_TIERS,
    sr_diversity_boost_candidate_census=True,
    sr_diversity_boost_census_top_k=32,
    sr_census_sibling_refit=True,
    sr_census_sibling_trigger="armed_any",
    sr_census_sibling_harvest_binary_mode="mul_direct",
    sr_census_refit_adopt_aic_mode="strict_pre",
    sr_census_sibling_strip_variants=True,
    sr_census_sibling_strip_variant_set="v1,v2,v3",
    sr_census_sibling_strip_max_variants=3,
    sr_cascade_fire_diversity_boost_rounds=2,
    sr_cascade_fire_pool_target=10,
    sr_cascade_fire_family_ban_top_m=4,
    sr_cascade_fire_protect_mul_mode="binary_only",
    sr_cascade_fire_sample_top_k=4,
    sr_cascade_fire_sample_top_k_per_payload=True,
    skip_cmp_b="lt",
    skip_confirm_mode="guard",
    skip_confirm_max=4,
    adopt_propagate="off",
    adopt_floor_mode="null_aic",
    adopt_margin_k=6.0,
    adopt_score_gate="beats_post",
    fire_redraw_retry_b=True,
    fire_redraw_ladder_b="canonical_next,substream",
    fire_redraw_max_per_fire_b=2,
    fire_redraw_whiff_b="no_aic_floor",
    sr_cascade_fire_confirm_halt=True,
    g8cr_fire_budget=6,
    fire_admit_mode="null_plus",
    admit_margin_k=30.0,
    aic_floor_mode="null_aic",
    floor_margin_k=5.0,
    simplify_abs_floor_mode="data_ystd",
    simplify_abs_ystd_k=0.001,
    refit_prune_mode="greedy_backward",
    prune_max_drops=4,
    prune_min_keep=2,
    prune_improve_eps=0.0,
    prefire_composed_trigger="min",
    atom_source_b="episode",
    trigger_score_scope="full_grid",
)
CORE_LIVE_RL_EPISODES = 100
CORE_LIVE_RL_FIRST_PASS_FLOOR = "strict_both"

CLEAN_MDBENCH_RECORD = Path(__file__).resolve().parent / "clean_mdbench_live_rl.json"
CLEAN_MDBENCH_CARRY_EXPR = "confirm_row"
CLEAN_MDBENCH_SIMPLIFY_REL_SCOPE = "n_dim2"
CLEAN_MDBENCH_LIVE_REDRAW_RUN_SEED = "seed"
CLEAN_MDBENCH_LIVE_FIRE_SLOT = "parity_cap"
CLEAN_MDBENCH_LIVE_FIRE_PAYLOAD_CAP = 1
CLEAN_MDBENCH_LIVE_DIM2_FLOOR_K = "2"
NOISY_MDBENCH_RECORD = (
    Path(__file__).resolve().parent / "noisy_mdbench_fixed_term.json"
)


def _apply_live_rl_loop(
    run_kwargs: dict,
    *,
    rl_episodes: int | None,
    live_redraw_run_seed: str = "off",
    live_fire_slot: str = "off",
    live_fire_payload_cap: int = 2,
    seed: int = 1,
    n_state_on: bool = False,
    live_dim2_floor_k="off",
    live_multidim_reject_fallback_compose="off",
    live_multidim_compose_interior_margin="1",
    live_multidim_compose_aic_scale="off",
    live_multidim_compose_alphabet="episode",
    live_multidim_compose_sr_window="run",
    live_multidim_compose_sr_closure="bases",
    live_multidim_compose_consult="off",
    live_multidim_compose_score="post_score",
    live_multidim_consult_scope="full",
    live_multidim_compose_margin="0",
    live_multidim_reject_skip_scope="stale_only",
    compose_refit_guard_b: str = "off",
    full_grid_score_stream: str = "off",
    full_grid_score_chunk: int = 1,
    compose_budget_scope_b: str = "target",
    compose_tiny_drop_b: str = "raw",
    compose_tiny_tau_b: float = 0.01,
    rl_coord_mode: str = "absorb",
    md_effective_terms: str = "off",
    md_effective_tau: float = 0.01,
    drop1_score: str = "aic",
    drop1_margin: float = 0.0,
    md_fire_confirm_reject: str = "off",
    md_compose_min_keep: str = "off",
    md_compose_improve_eps: float = 0.0,
    aic_expand_guard: str = "off",
    aic_expand_cap: int = 20000,
    bound_k_b: str = "unexpanded",
    expand_scope_b: str = "aic",
    parse_fallback_b: str = "skip",
    n_dim_ge2: bool = False,
) -> None:
    run_kwargs.pop("sr_diversity_boost_census_term_names", None)
    run_kwargs["n_episodes"] = int(
        rl_episodes if rl_episodes is not None else CORE_LIVE_RL_EPISODES
    )
    _kne = _coerce_live_nstate_episodes("off")
    if bool(n_state_on) and _kne is not None:
        run_kwargs["n_episodes"] = int(_kne)
        run_kwargs["live_nstate_episodes"] = int(_kne)
    run_kwargs["early_stopping_aic_only"] = True
    run_kwargs["rl_first_pass_floor_policy"] = CORE_LIVE_RL_FIRST_PASS_FLOOR
    _los = "off"
    if _los not in ("off", "on"):
        _los = "off"
    run_kwargs["live_overlay_skip"] = _los
    if _los == "on":
        run_kwargs["score_skip_threshold"] = -29.9
        run_kwargs["score_skip_agg"] = "topk_margin_k2"
        run_kwargs["retain_mode"] = "both"
        run_kwargs["slot_top_k_b"] = 2
        run_kwargs["carryover_cap"] = 4
        run_kwargs["carryover_age"] = 2
    _lrs = str(live_redraw_run_seed or "off").strip().lower()
    if _lrs not in ("off", "seed"):
        _lrs = "off"
    run_kwargs["live_redraw_run_seed"] = _lrs
    if _lrs == "seed":
        run_kwargs["redraw_run_seed"] = int(seed)
    _lfs = str(live_fire_slot or "off").strip().lower()
    if _lfs not in ("off", "parity_cap"):
        _lfs = "off"
    try:
        _cap = int(live_fire_payload_cap)
    except (TypeError, ValueError):
        _cap = 2
    if _cap < 1:
        _cap = 2
    run_kwargs["live_fire_slot"] = _lfs
    run_kwargs["live_fire_payload_cap"] = _cap
    if _lfs == "parity_cap":
        run_kwargs["sr_cascade_parity_legacy_mode"] = True
        run_kwargs["g8cr_fire_payload_cap"] = _cap
    _lnb = "off"
    if _lnb not in ("off", "ceiling", "ceiling_floor"):
        _lnb = "off"
    _k2d = _coerce_live_dim2_floor_k(live_dim2_floor_k)
    run_kwargs["live_dim2_floor_k"] = (
        float(_k2d) if _k2d is not None else "off"
    )
    run_kwargs["n_dim_ge2"] = bool(n_dim_ge2)
    if _k2d is not None and bool(n_dim_ge2):
        run_kwargs["rl_first_pass_floor_policy"] = "off"
        run_kwargs["floor_margin_k"] = float(_k2d)
    _dff = _coerce_live_dim2_fire_floor("off")
    run_kwargs["live_dim2_fire_floor"] = _dff
    if _dff == "null_min" and bool(n_dim_ge2):
        run_kwargs["dim2_fire_floor"] = "null_min"
    _g21ff = "off"
    if _g21ff != "null_min":
        _g21ff = "off"
    run_kwargs["nrob_noisy_fire_floor"] = _g21ff
    _lmrc = _coerce_live_multidim_reject_consistent("off")
    run_kwargs["live_multidim_reject_consistent"] = _lmrc
    if _lmrc == "on":
        run_kwargs["multidim_reject_consistent"] = "on"
    _lmrfs = _coerce_live_multidim_reject_fallback_slack("off")
    run_kwargs["live_multidim_reject_fallback_slack"] = (
        float(_lmrfs) if _lmrfs is not None else "off"
    )
    if _lmrfs is not None:
        run_kwargs["multidim_reject_fallback_slack"] = float(_lmrfs)
    _lmrfc = _coerce_live_multidim_reject_fallback_compose(
        live_multidim_reject_fallback_compose
    )
    run_kwargs["live_multidim_reject_fallback_compose"] = (
        _lmrfc if _lmrfc is not None else "off"
    )
    if _lmrfc is not None:
        run_kwargs["multidim_reject_fallback_compose"] = str(_lmrfc)
    _lmrcm = _coerce_live_multidim_compose_interior_margin(
        live_multidim_compose_interior_margin
    )
    run_kwargs["live_multidim_compose_interior_margin"] = int(_lmrcm)
    if _lmrfc == "lstsq_episode_interior":
        run_kwargs["compose_interior_margin"] = int(_lmrcm)
    _lscale = _coerce_live_multidim_compose_aic_scale(
        live_multidim_compose_aic_scale
    )
    run_kwargs["live_multidim_compose_aic_scale"] = _lscale
    if _lscale == "ystd":
        run_kwargs["compose_aic_scale"] = "ystd"
    _lalph = _coerce_live_multidim_compose_alphabet(
        live_multidim_compose_alphabet
    )
    run_kwargs["live_multidim_compose_alphabet"] = _lalph
    _lwin = _coerce_live_multidim_compose_sr_window(
        live_multidim_compose_sr_window
    )
    _lclo = _coerce_live_multidim_compose_sr_closure(
        live_multidim_compose_sr_closure
    )
    run_kwargs["live_multidim_compose_sr_window"] = _lwin
    run_kwargs["live_multidim_compose_sr_closure"] = _lclo
    if _lalph == "sr_finals":
        run_kwargs["compose_alphabet"] = "sr_finals"
        run_kwargs["sr_finals_window"] = _lwin
        run_kwargs["sr_finals_closure"] = _lclo
    _lcons = _coerce_live_multidim_compose_consult(
        live_multidim_compose_consult
    )
    run_kwargs["live_multidim_compose_consult"] = _lcons
    if _lcons == "n_dyn_any":
        run_kwargs["compose_consult"] = "n_dyn_any"
    _lscore = _coerce_live_multidim_compose_score(
        live_multidim_compose_score
    )
    run_kwargs["live_multidim_compose_score"] = _lscore
    if _lscore == "relative_ystd":
        run_kwargs["compose_score"] = "relative_ystd"
    _lscope = _coerce_live_multidim_consult_scope(
        live_multidim_consult_scope
    )
    run_kwargs["live_multidim_consult_scope"] = _lscope
    run_kwargs["consult_scope"] = _lscope
    _lmarg = _coerce_live_multidim_compose_margin(
        live_multidim_compose_margin
    )
    run_kwargs["live_multidim_compose_margin"] = float(_lmarg)
    if _lcons == "n_dyn_any" and float(_lmarg) != 0.0:
        run_kwargs["compose_margin"] = float(_lmarg)
    _lmrp = _coerce_live_multidim_reject_promote("off")
    run_kwargs["live_multidim_reject_promote"] = _lmrp
    if _lmrp == "pre_gate":
        run_kwargs["multidim_reject_promote"] = "pre_gate"
    _lmrps = _coerce_live_multidim_reject_fallback_slack("off")
    run_kwargs["live_multidim_reject_promote_slack"] = (
        float(_lmrps) if _lmrps is not None else "off"
    )
    if _lmrps is not None:
        run_kwargs["multidim_reject_promote_slack"] = float(_lmrps)
    _lmrss = _coerce_live_multidim_reject_skip_scope(
        live_multidim_reject_skip_scope
    )
    run_kwargs["live_multidim_reject_skip_scope"] = _lmrss
    if _lmrss == "all_rejected":
        run_kwargs["multidim_reject_skip_scope"] = "all_rejected"
    _lnfp = _coerce_live_newbest_require_finite_post("off")
    run_kwargs["live_newbest_require_finite_post"] = _lnfp
    if _lnfp == "on":
        run_kwargs["newbest_require_finite_post"] = "on"
    _g18g = str(compose_refit_guard_b or "off").strip().lower()
    if _g18g != "on":
        _g18g = "off"
    _g18s = str(compose_budget_scope_b or "target").strip().lower()
    if _g18s != "call":
        _g18s = "target"
    if _g18g == "on":
        run_kwargs["compose_refit_guard_b"] = "on"
        run_kwargs["compose_budget_scope_b"] = _g18s
    _m160 = str(full_grid_score_stream or "off").strip().lower()
    if _m160 not in ("off", "on", "parity"):
        _m160 = "off"
    try:
        _c160 = int(full_grid_score_chunk)
    except (TypeError, ValueError):
        _c160 = 1
    if _c160 not in (1, 10):
        _c160 = 1
    _p160 = ""
    if _m160 != "off":
        run_kwargs["full_grid_score_stream"] = _m160
        run_kwargs["full_grid_score_chunk"] = _c160
        if _p160:
            run_kwargs["parity_log"] = _p160
    _pre_rank_opt = "off"
    if _pre_rank_opt == "on":
        run_kwargs["compose_pre_rank"] = "on"
    _g52m = str(compose_tiny_drop_b or "raw").strip().lower()
    if _g52m != "contrib":
        _g52m = "raw"
    try:
        _g52t = float(compose_tiny_tau_b)
    except (TypeError, ValueError):
        _g52t = 0.01
    if _g52t != _g52t or _g52t < 0.0 or _g52t == float("inf"):
        _g52t = 0.01
    run_kwargs["compose_tiny_drop_b"] = _g52m
    run_kwargs["compose_tiny_tau_b"] = float(_g52t)
    run_kwargs["compose_ratio_log_b"] = ""
    _g90m = str(md_effective_terms or "off").strip().lower()
    if _g90m not in {"contrib", "aic_drop1"}:
        _g90m = "off"
    try:
        _g90t = float(md_effective_tau)
    except (TypeError, ValueError):
        _g90t = 0.01
    if _g90t != _g90t or _g90t < 0.0 or _g90t == float("inf"):
        _g90t = 0.01
    run_kwargs["md_effective_terms"] = _g90m
    run_kwargs["md_effective_tau"] = float(_g90t)
    _g91s = str(drop1_score or "aic").strip().lower()
    if _g91s != "aic_rel":
        _g91s = "aic"
    try:
        _g91m = float(drop1_margin)
    except (TypeError, ValueError):
        _g91m = 0.0
    if _g91m != _g91m or _g91m < 0.0 or _g91m == float("inf"):
        _g91m = 0.0
    _g91f = str(md_fire_confirm_reject or "off").strip().lower()
    if _g91f != "on":
        _g91f = "off"
    run_kwargs["drop1_score"] = _g91s
    run_kwargs["drop1_margin"] = float(_g91m)
    run_kwargs["md_fire_confirm_reject"] = _g91f
    _exempt_order = "off"
    if _exempt_order not in ("off", "spare", "spare_noraise"):
        raise ValueError(
            f"rl_state_exempt_order must be off, spare, or spare_noraise, got {'off'!r}"
        )
    run_kwargs["rl_state_exempt_order"] = _exempt_order
    _coord_mode_opt = tsn._coerce_coord_mode(rl_coord_mode)
    _g98n = tsn._coerce_sample_min(None)
    run_kwargs["rl_coord_mode"] = _coord_mode_opt
    if _g98n is not None:
        run_kwargs["rl_min_terms_nstate"] = int(_g98n)
    _g53k = str(md_compose_min_keep or "off").strip().lower()
    if _g53k not in {"1", "1.0"}:
        _g53k = "off"
    else:
        _g53k = "1"
    try:
        _g53e = float(md_compose_improve_eps)
    except (TypeError, ValueError):
        _g53e = 0.0
    if _g53e != _g53e or _g53e == float("inf") or _g53e == float("-inf"):
        _g53e = 0.0
    run_kwargs["md_compose_min_keep"] = _g53k
    run_kwargs["md_compose_improve_eps"] = float(_g53e)
    run_kwargs["compose_context_dump_b"] = ""
    try:
        _g18rss = 0.0
    except Exception:
        _g18rss = 0.0
    if _g18rss > 0.0:
        run_kwargs["rss_watchdog_gb"] = _g18rss
    _g18e = str(aic_expand_guard or "off").strip().lower()
    if _g18e == "on":
        try:
            _g18ec = int(aic_expand_cap)
        except Exception:
            _g18ec = 20000
        if _g18ec < 1:
            _g18ec = 20000
        run_kwargs["aic_expand_guard"] = "on"
        run_kwargs["aic_expand_cap"] = _g18ec
        _g18bk = str(bound_k_b or "unexpanded").strip().lower()
        if _g18bk != "cap_plus_1":
            _g18bk = "unexpanded"
        run_kwargs["bound_k_b"] = _g18bk
        _g18bl = ""
        if _g18bl:
            run_kwargs["bound_log_b"] = _g18bl
        _g18sc = str(expand_scope_b or "aic").strip().lower()
        if _g18sc not in ("aic_parse", "all"):
            _g18sc = "aic"
        run_kwargs["expand_scope_b"] = _g18sc
        _g18fb = str(parse_fallback_b or "skip").strip().lower()
        if _g18fb != "unexpanded_args":
            _g18fb = "skip"
        run_kwargs["parse_fallback_b"] = _g18fb
        _g18pl = ""
        if _g18pl:
            run_kwargs["parse_log_b"] = _g18pl


def _coerce_live_nstate_episodes(raw):
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in ("", "off", "none"):
        return None


def _coerce_live_dim2_floor_k(raw):
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in ("", "off", "none"):
        return None
    try:
        k = float(raw)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(k):
        return None
    return float(k)


def _coerce_live_dim2_fire_floor(raw):
    s = str(raw or "off").strip().lower()
    if s == "null_min":
        return "null_min"
    return "off"


def _coerce_live_multidim_reject_consistent(raw):
    s = str(raw or "off").strip().lower()
    return "on" if s == "on" else "off"


def _coerce_live_multidim_reject_fallback_compose(raw):
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in ("", "off", "none"):
        return None
    if s in ("lstsq_episode", "lstsq_episode_interior"):
        return s
    return None


def _coerce_live_multidim_compose_aic_scale(raw):
    s = str(raw or "off").strip().lower()
    return "ystd" if s == "ystd" else "off"


def _coerce_live_multidim_compose_alphabet(raw):
    s = str(raw or "episode").strip().lower()
    if s == "library_spatial":
        return "library_spatial"
    if s == "sr_finals":
        return "sr_finals"
    return "episode"


def _coerce_live_multidim_compose_sr_window(raw):
    s = str(raw or "run").strip().lower()
    return "episode" if s == "episode" else "run"


def _coerce_live_multidim_compose_sr_closure(raw):
    s = str(raw or "bases").strip().lower()
    return "bases_divisor" if s == "bases_divisor" else "bases"


def _coerce_live_multidim_compose_consult(raw):
    s = str(raw or "off").strip().lower()
    if s in ("one_term", "n_dyn_any"):
        return s
    return "off"


def _coerce_live_multidim_compose_score(raw):
    s = str(raw or "post_score").strip().lower()
    if s == "relative_ystd":
        return "relative_ystd"


def _coerce_live_multidim_consult_scope(raw):
    s = str(raw or "full").strip().lower()
    return "interior" if s == "interior" else "full"


def _coerce_live_multidim_compose_margin(raw):
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(v):
        return 0.0
    return float(v)


def _coerce_live_multidim_compose_interior_margin(raw):
    if raw is None:
        return 1
    if isinstance(raw, str) and not str(raw).strip():
        return 1
    try:
        m = int(str(raw).strip())
    except (TypeError, ValueError):
        return 1
    if m < 0:
        return 1
    return int(m)


def _coerce_live_multidim_reject_fallback_slack(raw):
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in ("", "off", "none", "false"):
        return None


def _coerce_live_multidim_reject_promote(raw):
    s = str(raw or "off").strip().lower()
    return "pre_gate" if s == "pre_gate" else "off"


def _coerce_live_multidim_reject_skip_scope(raw):
    s = str(raw or "stale_only").strip().lower()
    return "all_rejected" if s == "all_rejected" else "stale_only"


def _coerce_live_newbest_require_finite_post(raw):
    s = str(raw or "off").strip().lower()
    return "on" if s == "on" else "off"


def _nrob_uhat_refine_hf_guard_rho_value(raw):
    if raw is None:
        return None


def _nrob_uhat_refine_hf_guard_fallback_value(raw) -> str:
    s = str("wiener" if raw is None else raw).strip().lower()
    return "upstream" if s == "upstream" else "wiener"


def _nrob_n2_spec_admit_token(raw) -> str:
    s = str("off" if raw is None else raw).strip().lower()
    if s in ("r_edge", "twin", "none_only"):
        return s
    return "off"


def _nrob_uhat_refine_wrap_field_value(raw) -> str:
    s = str("cropped" if raw is None else raw).strip().lower()
    if s == "raw":
        return "raw"


def _filter_tsn_main_kwargs(run_kwargs: dict) -> dict:
    import inspect

    allowed = set(inspect.signature(term_selection_main).parameters)
    out = {k: v for k, v in (run_kwargs or {}).items() if k in allowed}
    out.pop("pde_name", None)
    return out


def _apply_warmup(run_kwargs, epochs, cache_dir):
    if epochs is None:
        return run_kwargs


def _multivar_data_gates(u, mech_shape_gate: bool) -> dict:
    arr = np.asarray(u)
    ndim = int(arr.ndim)
    n_state = int(arr.shape[-1]) if ndim >= 1 else 0
    shape_gate = bool(ndim == 4 and n_state >= 2)
    n_state_gate = bool(n_state >= 2 and ndim in (3, 4))
    requested = bool(mech_shape_gate)
    return {
        "ndim": ndim,
        "n_state": n_state,
        "shape_gate": shape_gate,
        "n_state_gate": n_state_gate,
        "fused_on": requested and shape_gate,
        "n_state_on": requested and n_state_gate,
    }


def _mech_audit_u_stack(u, state_names: list[str]) -> tuple:
    arr = np.asarray(u)
    names = [str(name) for name in state_names]
    if int(arr.ndim) != 2:
        return arr, names
    if len(names) != 1:
        names = ["u"]
    return arr[..., None], names


def _checkpoint_stem_harvest(
    *,
    args,
    audit_stem: str,
    audit_pde: str,
    census_slice: dict,
    mech_captured: list,
    rows: list,
    out_path,
    use_acc4: bool,
    sr_records: list | None = None,
    capture_wall_s: float | None = None,
) -> list:
    harvest = str(getattr(args, "mech_census_harvest", "off") or "off").strip().lower()
    if harvest not in ("pool", "all") or out_path is None:
        return []
    captured_for_audit = _mech_captured_for_audit(
        harvest=harvest,
        regex_captured=mech_captured,
        census_by_target=census_slice,
        pde_name=audit_pde,
        key_mode="family",
        const_mode="one",
    )
    const_mode = str(
        getattr(args, "mech_census_const", MECH_CENSUS_CONST_DEFAULT)
        or MECH_CENSUS_CONST_DEFAULT
    ).strip().lower()
    if const_mode not in MECH_CENSUS_CONST_CHOICES:
        const_mode = MECH_CENSUS_CONST_DEFAULT
    struct_refit = str(getattr(args, "mech_sr_structure_refit", "off") or "off").strip().lower()
    on_ckpt = str(getattr(args, "mech_sr_structure_on_checkpoint", "off") or "off").strip().lower()
    if on_ckpt != "on":
        struct_refit = "off"
    structure_captured = None
    n_rows, n_fams = _mech_census_stats(census_slice, harvest)
    _t_audit = time.perf_counter()
    stem_rows = mech_multinomial_refit_audit(
        stem=audit_stem,
        pde_name=audit_pde,
        mdbench_npz=args.mdbench_npz,
        captured=captured_for_audit,
        use_acc4=bool(use_acc4),
        tau=float(args.mech_refit_tau),
        harvest_maxdeg=_coerce_mech_census_maxdeg(
            getattr(args, "mech_census_maxdeg", MECH_CENSUS_MAXDEG_DEFAULT)
        ),
        state_closure=str(getattr(args, "mech_harvest_state_closure", "off") or "off"),
        closure_maxdeg=getattr(args, "mech_harvest_closure_maxdeg", None),
        structure_refit=struct_refit,
        structure_score=str(
            getattr(args, "mech_sr_structure_score", MECH_SR_STRUCTURE_SCORE_DEFAULT)
            or MECH_SR_STRUCTURE_SCORE_DEFAULT
        ),
        k_unary=float(
            getattr(args, "mech_sr_structure_k_unary", MECH_SR_STRUCTURE_K_UNARY_DEFAULT)
        ),
        structure_budget_s=float(
            getattr(args, "mech_sr_structure_budget_s", MECH_SR_STRUCTURE_BUDGET_S_DEFAULT)
        ),
        structure_max_bases=int(
            getattr(args, "mech_sr_structure_max_bases", MECH_SR_STRUCTURE_MAX_BASES_DEFAULT)
        ),
        structure_max_atoms=int(
            getattr(args, "mech_sr_structure_max_atoms", MECH_SR_STRUCTURE_MAX_ATOMS_DEFAULT)
        ),
        structure_atom_budget_s=float(
            getattr(
                args, "mech_sr_structure_atom_budget_s", MECH_SR_STRUCTURE_ATOM_BUDGET_S_DEFAULT
            )
        ),
        structure_captured=structure_captured,
        finder_by_target={
            j.get("target_key"): j.get("expression")
            for j in rows
            if j.get("stem") == audit_stem and j.get("expression")
        },
        admit_pos_frac_pow=str(getattr(args, "structure_admit_pos_frac_pow", "off") or "off")
        .strip()
        .lower()
        == "on",
        **_prune_kwargs(args),
        **_stlsq_kwargs(args),
        **_mech_stlsq_readmit_kwargs(args),
        **_mech_live_seed_kwargs(args, sr_records)
    )
    _audit_s = float(time.perf_counter() - _t_audit)
    ck_rows = []
    for mr in stem_rows or []:
        if isinstance(mr, dict):
            mr = dict(mr)
            mr["stem"] = audit_stem
            mr["soups_captured"] = len(captured_for_audit)
            mr["n_census_rows"] = n_rows
            mr["n_families"] = n_fams
            mr["checkpoint"] = True
            if _mech_census_seed_mode(args) == "sr_only":
                mr["audit_wall_s"] = _audit_s
                if capture_wall_s is not None:
                    mr["capture_wall_s"] = float(capture_wall_s)
            ck_rows.append(mr)
    payload = {
        "checkpoint": True,
        "stem": audit_stem,
        "n_jobs": len(rows),
        "jobs": rows,
        "mech_multinomial_refit_rows": ck_rows,
        "soups_captured": len(captured_for_audit),
        "n_census_rows": n_rows,
        "mech_census_seed_mode": _mech_census_seed_mode(args),
    }
    if _mech_census_seed_mode(args) == "sr_only":
        payload["sr_episode_records"] = list(sr_records or [])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return ck_rows


CORE_MECH_SHAPE_GATE = True


def _overlay_last_cascade_stats(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return payload
    live = getattr(tsn, "LAST_CASCADE_STATS", None)
    if not isinstance(live, dict) or not live:
        return payload
    _floor_keys = tuple(getattr(tsn, "_NROB_SR_REFIT_FLOOR_META_KEYS", ())) + (
        "nrob_sr_refit_min_keep",
        "nrob_sr_refit_min_keep_gate_stat",
        "nrob_sr_refit_min_keep_gate_fired",
        "nrob_sr_refit_min_keep_gate_multidim",
        "nrob_sr_refit_min_keep_gate_trigger",
    )
    if any(_fk in live for _fk in _floor_keys):
        cas = payload.get("cascade_stats")
        if not isinstance(cas, dict):
            cas = {}
            payload["cascade_stats"] = cas
        for _fk in _floor_keys:
            if _fk in live:
                cas[_fk] = live[_fk]
    _block_cv_keys = tuple(getattr(tsn, "_NROB_BLOCK_CV_META_KEYS", ()))
    if any(_bk in live for _bk in _block_cv_keys):
        cas = payload.get("cascade_stats")
        if not isinstance(cas, dict):
            cas = {}
            payload["cascade_stats"] = cas
        for _bk in _block_cv_keys:
            if _bk in live:
                cas[_bk] = live[_bk]
    keys = getattr(tsn, "_PUBLISH_CASCADE_KEYS", ()) or (
        "sibling_seed_source",
        "wrap_atom_tokens",
        "sibling_refit_expr",
        "sibling_refit_used",
        "sibling_fail_reason",
        "sibling_refit_usable",
        "sibling_refit_attempted",
        "sibling_seed_expr",
        "sibling_seed_monomials",
        "row_source",
    )
    if not any(key in live for key in keys):
        return payload
    cas = payload.get("cascade_stats")
    if not isinstance(cas, dict):
        cas = {}
        payload["cascade_stats"] = cas
    for key in keys:
        if key in live and key not in cas:
            cas[key] = live[key]
    try:
        pass
    except Exception:
        pass
    return payload


def _normalize_tsn_result(result) -> dict:
    if isinstance(result, dict):
        return _overlay_last_cascade_stats(dict(result))
    if isinstance(result, tuple) and len(result) >= 4:
        success = bool(result[0])
        elapsed = result[2]
        expr = result[3]
        return {
            "success": success,
            "expression": expr,
            "terms_ok": success,
            "coeffs_ok": success,
            "elapsed_seconds": float(elapsed) if elapsed is not None else 0.0,
        }
    return {
        "success": False,
        "expression": None,
        "terms_ok": False,
        "coeffs_ok": False,
        "elapsed_seconds": 0.0,
    }


def build_run_kwargs(
    *,
    force_refit: bool = False,
    optional_settings: dict | None = None,
) -> dict:
    kwargs = copy.deepcopy(CORE_RUN_KWARGS)
    kwargs["return_on_success"] = False
    if force_refit:
        kwargs["sr_cascade_re_bfgs_aic_floor"] = 1.0e9
    options_b = optional_settings or {}
    if options_b.get("episode_bfgs_refine_top_k") is not None:
        kwargs["episode_bfgs_refine_top_k"] = int(
            options_b["episode_bfgs_refine_top_k"]
        )
    skip_cmp = options_b.get("skip_cmp_b")
    if skip_cmp is not None and str(skip_cmp).strip():
        kwargs["skip_cmp_b"] = str(skip_cmp).strip()
    skip_mode = options_b.get("skip_confirm_mode")
    if skip_mode is not None and str(skip_mode).strip():
        kwargs["skip_confirm_mode"] = str(skip_mode).strip()
    carry_expr = options_b.get("carry_expr_b")
    if carry_expr is not None and str(carry_expr).strip():
        kwargs["carry_expr_b"] = str(carry_expr).strip()
    skip_max = options_b.get("skip_confirm_max")
    if skip_max is not None:
        kwargs["skip_confirm_max"] = int(skip_max)
    adopt = options_b.get("adopt_propagate")
    if adopt is not None and str(adopt).strip():
        kwargs["adopt_propagate"] = str(adopt).strip()
    floor_mode = options_b.get("adopt_floor_mode")
    if floor_mode is not None and str(floor_mode).strip():
        kwargs["adopt_floor_mode"] = str(floor_mode).strip()
    margin_k = options_b.get("adopt_margin_k")
    if margin_k is not None:
        kwargs["adopt_margin_k"] = float(margin_k)
    score_gate = options_b.get("adopt_score_gate")
    if score_gate is not None and str(score_gate).strip():
        kwargs["adopt_score_gate"] = str(score_gate).strip()
    relstsq_mode = options_b.get("sr_cascade_fire_relstsq_mode")
    if relstsq_mode is not None and str(relstsq_mode).strip():
        kwargs["sr_cascade_fire_relstsq_mode"] = str(relstsq_mode).strip()
    fire_admit = options_b.get("fire_admit_mode")
    if fire_admit is not None and str(fire_admit).strip():
        kwargs["fire_admit_mode"] = str(fire_admit).strip()
    admit_k = options_b.get("admit_margin_k")
    if admit_k is not None:
        kwargs["admit_margin_k"] = float(admit_k)
    mse_ceil = options_b.get("mse_ceiling_mode")
    if mse_ceil is not None and str(mse_ceil).strip():
        kwargs["mse_ceiling_mode"] = str(mse_ceil).strip()
    rebfgs_mode = options_b.get("rebfgs_floor_mode")
    if rebfgs_mode is not None and str(rebfgs_mode).strip():
        kwargs["rebfgs_floor_mode"] = str(rebfgs_mode).strip()
    gap_mode = options_b.get("gap_mode_b")
    if gap_mode is not None and str(gap_mode).strip():
        kwargs["gap_mode_b"] = str(gap_mode).strip()
    if options_b.get("sr_cascade_mse_pick_aic_ceiling") is not None:
        kwargs["sr_cascade_mse_pick_aic_ceiling"] = float(
            options_b["sr_cascade_mse_pick_aic_ceiling"]
        )
    if options_b.get("sr_cascade_distraction_aic_floor") is not None:
        kwargs["sr_cascade_distraction_aic_floor"] = float(
            options_b["sr_cascade_distraction_aic_floor"]
        )
    anywhere = options_b.get("sr_diversity_boost_seed_anywhere_ops")
    if anywhere is not None and str(anywhere).strip():
        kwargs["sr_diversity_boost_seed_anywhere_ops"] = str(anywhere).strip()
    if options_b.get("sr_diversity_boost_anywhere_penalty") is not None:
        kwargs["sr_diversity_boost_anywhere_penalty"] = float(
            options_b["sr_diversity_boost_anywhere_penalty"]
        )
    if options_b.get("episode_sample_size") is not None:
        kwargs["episode_sample_size"] = int(options_b["episode_sample_size"])
    harvest = options_b.get("sr_census_sibling_harvest")
    if harvest is not None and str(harvest).strip():
        kwargs["sr_census_sibling_harvest"] = str(harvest).strip()
    rank_mode = options_b.get("sr_aic_rank_mode")
    if rank_mode is not None and str(rank_mode).strip():
        kwargs["sr_aic_rank_mode"] = str(rank_mode).strip().lower()
    if options_b.get("sr_mech_final_holdout_cmp"):
        kwargs["sr_mech_final_holdout_cmp"] = True
    if options_b.get("sr_mech_cmp_holdout_margin") is not None:
        kwargs["sr_mech_cmp_holdout_margin"] = float(
            options_b["sr_mech_cmp_holdout_margin"]
        )
    if options_b.get("sr_mech_guard_scope") is not None:
        kwargs["sr_mech_guard_scope"] = str(
            options_b["sr_mech_guard_scope"]
        ).strip()
    if "sr_cascade_min_episode_gap" in options_b:
        kwargs["sr_cascade_min_episode_gap"] = int(
            options_b["sr_cascade_min_episode_gap"]
        )
    if "sr_cascade_buffer_min_gap" in options_b:
        kwargs["sr_cascade_buffer_min_gap"] = options_b["sr_cascade_buffer_min_gap"]
    if options_b.get("sr_cascade_fire_sample_top_k") is not None:
        kwargs["sr_cascade_fire_sample_top_k"] = int(
            options_b["sr_cascade_fire_sample_top_k"]
        )
    if options_b.get("sr_cascade_fire_diversity_boost_rounds") is not None:
        kwargs["sr_cascade_fire_diversity_boost_rounds"] = int(
            options_b["sr_cascade_fire_diversity_boost_rounds"]
        )
    if options_b.get("fire_redraw_max_per_fire_b") is not None:
        kwargs["fire_redraw_max_per_fire_b"] = int(
            options_b["fire_redraw_max_per_fire_b"]
        )
    if options_b.get("fire_redraw_adopt_mode_b") is not None:
        kwargs["fire_redraw_adopt_mode_b"] = str(
            options_b["fire_redraw_adopt_mode_b"]
        ).strip()
    if options_b.get("fire_redraw_adopt_margin_b") is not None:
        kwargs["fire_redraw_adopt_margin_b"] = float(
            options_b["fire_redraw_adopt_margin_b"]
        )
    if options_b.get("noisy_redraw_adopt_floor") is not None:
        kwargs["noisy_redraw_adopt_floor"] = str(
            options_b["noisy_redraw_adopt_floor"]
        ).strip()
    if options_b.get("noisy_redraw_adopt_floor_k") is not None:
        kwargs["noisy_redraw_adopt_floor_k"] = float(
            options_b["noisy_redraw_adopt_floor_k"]
        )
    if options_b.get("final_pick_b") is not None:
        kwargs["final_pick_b"] = str(
            options_b["final_pick_b"]
        ).strip()
    if options_b.get("final_pick_margin") is not None:
        kwargs["final_pick_margin"] = float(
            options_b["final_pick_margin"]
        )
    if options_b.get("noisy_final_pick_trigger") is not None:
        kwargs["noisy_final_pick_trigger"] = str(
            options_b["noisy_final_pick_trigger"]
        ).strip()
    if options_b.get("sibling_seed_mode") is not None:
        kwargs["sibling_seed_mode"] = str(
            options_b["sibling_seed_mode"]
        ).strip()
    if options_b.get("seed_max_degree") is not None:
        kwargs["seed_max_degree"] = int(
            options_b["seed_max_degree"]
        )
    if options_b.get("seed_scope_b") is not None:
        kwargs["seed_scope_b"] = str(
            options_b["seed_scope_b"]
        ).strip()
    if options_b.get("noisy_wrap_atom_poly_trigger") is not None:
        kwargs["noisy_wrap_atom_poly_trigger"] = str(
            options_b["noisy_wrap_atom_poly_trigger"]
        ).strip()
    if options_b.get("noisy_wrap_atom_poly_degree") is not None:
        kwargs["noisy_wrap_atom_poly_degree"] = int(
            options_b["noisy_wrap_atom_poly_degree"]
        )
    if options_b.get("noisy_wrap_atom_poly_scope") is not None:
        kwargs["noisy_wrap_atom_poly_scope"] = str(
            options_b["noisy_wrap_atom_poly_scope"]
        ).strip()
    if options_b.get("noisy_reconcile_wrap_free") is not None:
        kwargs["noisy_reconcile_wrap_free"] = str(
            options_b["noisy_reconcile_wrap_free"]
        ).strip()
    if options_b.get("noisy_reconcile_wrap_free_lstsq") is not None:
        kwargs["noisy_reconcile_wrap_free_lstsq"] = str(
            options_b["noisy_reconcile_wrap_free_lstsq"]
        ).strip()
    if options_b.get("noisy_reconcile_wrap_free_prune") is not None:
        kwargs["noisy_reconcile_wrap_free_prune"] = str(
            options_b["noisy_reconcile_wrap_free_prune"]
        ).strip()
    if options_b.get("noisy_reconcile_wrap_free_prune_max_drops") is not None:
        kwargs["noisy_reconcile_wrap_free_prune_max_drops"] = int(
            options_b["noisy_reconcile_wrap_free_prune_max_drops"]
        )
    if options_b.get("noisy_reconcile_wrap_free_prune_min_keep") is not None:
        kwargs["noisy_reconcile_wrap_free_prune_min_keep"] = int(
            options_b["noisy_reconcile_wrap_free_prune_min_keep"]
        )
    if options_b.get("noisy_reconcile_wrap_free_prune_improve_eps") is not None:
        kwargs["noisy_reconcile_wrap_free_prune_improve_eps"] = float(
            options_b["noisy_reconcile_wrap_free_prune_improve_eps"]
        )
    if options_b.get("noisy_reconcile_wrap_free_source") is not None:
        kwargs["noisy_reconcile_wrap_free_source"] = str(
            options_b["noisy_reconcile_wrap_free_source"]
        ).strip()
    if options_b.get("noisy_reconcile_wrap_free_alphabet_clamp") is not None:
        kwargs["noisy_reconcile_wrap_free_alphabet_clamp"] = str(
            options_b["noisy_reconcile_wrap_free_alphabet_clamp"]
        ).strip()
    if options_b.get("noisy_sibling_star_seed_mode") is not None:
        kwargs["noisy_sibling_star_seed_mode"] = str(
            options_b["noisy_sibling_star_seed_mode"]
        )
    if options_b.get("noisy_sibling_aic_floor_mode") is not None:
        kwargs["noisy_sibling_aic_floor_mode"] = str(
            options_b["noisy_sibling_aic_floor_mode"]
        )
    if options_b.get("noisy_sibling_aic_floor_rho") is not None:
        kwargs["noisy_sibling_aic_floor_rho"] = float(
            options_b["noisy_sibling_aic_floor_rho"]
        )
    if options_b.get("sibling_stray_floor_tau") is not None:
        kwargs["sibling_stray_floor_tau"] = float(
            options_b["sibling_stray_floor_tau"]
        )
    if options_b.get("face_fit_mask_m") is not None:
        kwargs["face_fit_mask_m"] = int(
            options_b["face_fit_mask_m"]
        )
    if options_b.get("face_fit_trigger_tau") is not None:
        kwargs["face_fit_trigger_tau"] = float(
            options_b["face_fit_trigger_tau"]
        )
    if options_b.get("face_fit_estimator") is not None:
        kwargs["face_fit_estimator"] = str(
            options_b["face_fit_estimator"]
        ).strip()
    if options_b.get("noisy_refit_estimator") is not None:
        _nre = str(options_b["noisy_refit_estimator"]).strip().lower()
        if _nre in ("ols", "geo", "resid_gtls"):
            kwargs["noisy_refit_estimator"] = _nre
    if options_b.get("noisy_refit_c_mode") is not None:
        _ncm = str(options_b["noisy_refit_c_mode"]).strip().lower()
        if _ncm in ("diag", "regressor_only"):
            kwargs["noisy_refit_c_mode"] = _ncm
    if options_b.get("noisy_refit_one_basis_policy") is not None:
        _nob = str(options_b["noisy_refit_one_basis_policy"]).strip().lower()
        if _nob in ("gtls", "geo"):
            kwargs["noisy_refit_one_basis_policy"] = _nob
    if options_b.get("bandproj_score_band_project") is not None:
        kwargs["bandproj_score_band_project"] = float(
            options_b["bandproj_score_band_project"]
        )
    if options_b.get("bandproj_score_band_min_kc") is not None:
        kwargs["bandproj_score_band_min_kc"] = int(
            options_b["bandproj_score_band_min_kc"]
        )
    if options_b.get("noisy_column_band_project") is not None:
        kwargs["noisy_column_band_project"] = float(
            options_b["noisy_column_band_project"]
        )
    if options_b.get("bandproj_alphabet_poly_prune_max_drops") is not None:
        kwargs["bandproj_alphabet_poly_prune_max_drops"] = int(
            options_b["bandproj_alphabet_poly_prune_max_drops"]
        )
    if options_b.get("bandproj_alphabet_poly_prune_min_keep") is not None:
        kwargs["bandproj_alphabet_poly_prune_min_keep"] = int(
            options_b["bandproj_alphabet_poly_prune_min_keep"]
        )
    _p27 = str(options_b.get("sr_cascade_fire_residual_deflate") or "").strip().lower()
    if _p27 == "on":
        kwargs["sr_cascade_fire_residual_deflate"] = True
    if options_b.get("sr_cascade_fire_residual_deflate_max_peels") is not None:
        kwargs["sr_cascade_fire_residual_deflate_max_peels"] = int(
            options_b["sr_cascade_fire_residual_deflate_max_peels"]
        )
    _p27_base = options_b.get("sr_cascade_fire_residual_deflate_base")
    if _p27_base is not None and str(_p27_base).strip():
        kwargs["sr_cascade_fire_residual_deflate_base"] = str(_p27_base).strip()
    if str(options_b.get("peel_residual_grid") or "").strip().lower() == "full":
        kwargs["peel_residual_grid"] = "full"
    if str(options_b.get("peel_compose") or "").strip().lower() == "on":
        kwargs["peel_compose"] = "on"
    return kwargs


def _nrob_apply_noisy_carry_off(run_kwargs, flag, *, full_rl, noisy) -> str:
    if (
        str(flag or "off").strip().lower() == "on"
        and bool(full_rl)
        and bool(noisy)
    ):
        run_kwargs["prefire_composed_trigger"] = "off"
        run_kwargs["carry_expr_b"] = "off"
        return "on"
    return "off"


_CLEAN_LEAK_KEEP = {
    "nrob_full_grid_estimator_stamp": "off",
    "nrob_full_grid_lowpass_stamp": "off",
    "nrob_multiterm_oob_gate": "label",
    "nrob_noisy_hf_pool_gap_relax": "off",
    "nrob_noisy_hf_sr_multiterm_emitted_offer": "off",
    "nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq": "off",
    "nrob_noisy_sr_final_c_mode": "inherit",
    "nrob_noisy_sr_refit_min_keep_floor": "off",
    "episode_keep_sr_support_stamp": "off",
    "noisy_refit_estimator": "ols",
}
_CLEAN_LEAK_OMIT = (
    "bandproj_score_band_min_kc",
    "bandproj_score_band_project",
    "noisy_final_pick_trigger",
    "noisy_reconcile_wrap_free_lstsq",
)


def _restore_clean_leak_keys(kwargs: dict) -> None:
    for key, value in _CLEAN_LEAK_KEEP.items():
        kwargs[key] = value
    for key in _CLEAN_LEAK_OMIT:
        kwargs.pop(key, None)


def _noisy_entry_b(clean_inert_gate, profile, use_clean_data) -> bool:
    gate = str(clean_inert_gate or "entry").strip().lower()
    if gate not in ("entry", "use_clean", "off"):
        gate = "entry"
    if gate == "off":
        return True
    if gate == "use_clean":
        return use_clean_data is False
    text = str(profile).strip() if profile is not None else None
    if text == "":
        text = None
    return text is not None


def optional_settings_from_args(args) -> dict:
    out: dict = {}
    ep_k = getattr(args, "episode_bfgs_refine_top_k", None)
    if ep_k is not None:
        out["episode_bfgs_refine_top_k"] = int(ep_k)
    skip_cmp = getattr(args, "skip_cmp_b", None)
    if skip_cmp is not None and str(skip_cmp).strip():
        out["skip_cmp_b"] = str(skip_cmp).strip()
    skip_mode = getattr(args, "skip_confirm_mode", None)
    if skip_mode is not None and str(skip_mode).strip():
        out["skip_confirm_mode"] = str(skip_mode).strip()
    carry_expr = getattr(args, "carry_expr_b", None)
    if carry_expr is not None and str(carry_expr).strip():
        out["carry_expr_b"] = str(carry_expr).strip()
    los = getattr(args, "live_overlay_skip", None)
    if los is not None and str(los).strip():
        out["live_overlay_skip"] = str(los).strip().lower()
    lrs = getattr(args, "live_redraw_run_seed", None)
    if lrs is not None and str(lrs).strip():
        out["live_redraw_run_seed"] = str(lrs).strip().lower()
    lfs = getattr(args, "live_fire_slot", None)
    if lfs is not None and str(lfs).strip():
        out["live_fire_slot"] = str(lfs).strip().lower()
    lcap = getattr(args, "live_fire_payload_cap", None)
    if lcap is not None:
        out["live_fire_payload_cap"] = int(lcap)
    lnb = getattr(args, "live_nstate_band", None)
    if lnb is not None and str(lnb).strip():
        out["live_nstate_band"] = str(lnb).strip().lower()
    lne = getattr(args, "live_nstate_episodes", None)
    if lne is not None and str(lne).strip():
        out["live_nstate_episodes"] = str(lne).strip()
    ld2 = getattr(args, "live_dim2_floor_k", None)
    if ld2 is not None and str(ld2).strip():
        out["live_dim2_floor_k"] = str(ld2).strip()
    ld2ff = getattr(args, "live_dim2_fire_floor", None)
    if ld2ff is not None and str(ld2ff).strip():
        out["live_dim2_fire_floor"] = str(ld2ff).strip().lower()
    g21ff = getattr(args, "nrob_noisy_fire_floor", None)
    if g21ff is not None and str(g21ff).strip():
        out["nrob_noisy_fire_floor"] = str(g21ff).strip().lower()
    g21k = getattr(args, "nrob_noisy_fire_floor_k", None)
    if g21k is not None and str(g21k).strip():
        out["nrob_noisy_fire_floor_k"] = g21k
    lmrc = getattr(args, "live_multidim_reject_consistent", None)
    if lmrc is not None and str(lmrc).strip():
        out["live_multidim_reject_consistent"] = str(lmrc).strip().lower()
    lmrfs = getattr(args, "live_multidim_reject_fallback_slack", None)
    if lmrfs is not None and str(lmrfs).strip():
        out["live_multidim_reject_fallback_slack"] = str(lmrfs).strip()
    lmrfc = getattr(args, "live_multidim_reject_fallback_compose", None)
    if lmrfc is not None and str(lmrfc).strip():
        out["live_multidim_reject_fallback_compose"] = str(lmrfc).strip()
    lmrcm = getattr(args, "live_multidim_compose_interior_margin", None)
    if lmrcm is not None and str(lmrcm).strip():
        out["live_multidim_compose_interior_margin"] = str(lmrcm).strip()
    lscale = getattr(args, "live_multidim_compose_aic_scale", None)
    if lscale is not None and str(lscale).strip():
        out["live_multidim_compose_aic_scale"] = str(lscale).strip().lower()
    lalph = getattr(args, "live_multidim_compose_alphabet", None)
    if lalph is not None and str(lalph).strip():
        out["live_multidim_compose_alphabet"] = str(lalph).strip().lower()
    lwin = getattr(args, "live_multidim_compose_sr_window", None)
    if lwin is not None and str(lwin).strip():
        out["live_multidim_compose_sr_window"] = str(lwin).strip().lower()
    lclo = getattr(args, "live_multidim_compose_sr_closure", None)
    if lclo is not None and str(lclo).strip():
        out["live_multidim_compose_sr_closure"] = str(lclo).strip().lower()
    lcons = getattr(args, "live_multidim_compose_consult", None)
    if lcons is not None and str(lcons).strip():
        out["live_multidim_compose_consult"] = str(lcons).strip().lower()
    lscore = getattr(args, "live_multidim_compose_score", None)
    if lscore is not None and str(lscore).strip():
        out["live_multidim_compose_score"] = str(lscore).strip().lower()
    lscope = getattr(args, "live_multidim_consult_scope", None)
    if lscope is not None and str(lscope).strip():
        out["live_multidim_consult_scope"] = str(lscope).strip().lower()
    lmarg = getattr(args, "live_multidim_compose_margin", None)
    if lmarg is not None and str(lmarg).strip():
        out["live_multidim_compose_margin"] = str(lmarg).strip()
    lmrp = getattr(args, "live_multidim_reject_promote", None)
    if lmrp is not None and str(lmrp).strip():
        out["live_multidim_reject_promote"] = str(lmrp).strip().lower()
    lmrps = getattr(args, "live_multidim_reject_promote_slack", None)
    if lmrps is not None and str(lmrps).strip():
        out["live_multidim_reject_promote_slack"] = str(lmrps).strip()
    lmrss = getattr(args, "live_multidim_reject_skip_scope", None)
    if lmrss is not None and str(lmrss).strip():
        out["live_multidim_reject_skip_scope"] = str(lmrss).strip().lower()
    lnfp = getattr(args, "live_newbest_require_finite_post", None)
    if lnfp is not None and str(lnfp).strip():
        out["live_newbest_require_finite_post"] = str(lnfp).strip().lower()
    g18g = getattr(args, "compose_refit_guard_b", None)
    if g18g is not None and str(g18g).strip():
        out["compose_refit_guard_b"] = str(g18g).strip().lower()
    stream_opt = getattr(args, "full_grid_score_stream", None)
    if stream_opt is not None and str(stream_opt).strip():
        out["full_grid_score_stream"] = str(stream_opt).strip().lower()
    g160c = getattr(args, "full_grid_score_chunk", None)
    if g160c is not None and str(g160c).strip():
        out["full_grid_score_chunk"] = int(g160c)
    g160p = getattr(args, "parity_log", None)
    if g160p is not None and str(g160p).strip():
        out["parity_log"] = str(g160p).strip()
    pre_rank_opt = getattr(args, "compose_pre_rank", None)
    if pre_rank_opt is not None and str(pre_rank_opt).strip():
        out["compose_pre_rank"] = str(pre_rank_opt).strip().lower()
    g18s = getattr(args, "compose_budget_scope_b", None)
    if g18s is not None and str(g18s).strip():
        out["compose_budget_scope_b"] = str(g18s).strip().lower()
    g52m = getattr(args, "compose_tiny_drop_b", None)
    if g52m is not None and str(g52m).strip():
        out["compose_tiny_drop_b"] = str(g52m).strip().lower()
    g52t = getattr(args, "compose_tiny_tau_b", None)
    if g52t is not None and str(g52t).strip():
        out["compose_tiny_tau_b"] = float(g52t)
    g52p = getattr(args, "compose_ratio_log_b", None)
    if g52p is not None:
        out["compose_ratio_log_b"] = str(g52p)
    g90m = getattr(args, "md_effective_terms", None)
    if g90m is not None and str(g90m).strip():
        _g90s = str(g90m).strip().lower()
        out["md_effective_terms"] = (
            _g90s if _g90s in {"contrib", "aic_drop1"} else "off"
        )
    g91s = getattr(args, "drop1_score", None)
    if g91s is not None and str(g91s).strip():
        out["drop1_score"] = (
            "aic_rel" if str(g91s).strip().lower() == "aic_rel" else "aic"
        )
    g91m = getattr(args, "drop1_margin", None)
    if g91m is not None and str(g91m).strip():
        try:
            _g91mv = float(g91m)
        except (TypeError, ValueError):
            _g91mv = 0.0
        if _g91mv != _g91mv or _g91mv < 0.0 or _g91mv == float("inf"):
            _g91mv = 0.0
        out["drop1_margin"] = float(_g91mv)
    g91f = getattr(args, "md_fire_confirm_reject", None)
    if g91f is not None and str(g91f).strip():
        out["md_fire_confirm_reject"] = (
            "on" if str(g91f).strip().lower() == "on" else "off"
        )
    g90t = getattr(args, "md_effective_tau", None)
    if g90t is not None and str(g90t).strip():
        try:
            out["md_effective_tau"] = float(g90t)
        except (TypeError, ValueError):
            out["md_effective_tau"] = 0.01
    exempt_order_opt = getattr(args, "rl_state_exempt_order", None)
    if exempt_order_opt is None or not str(exempt_order_opt).strip():
        out["rl_state_exempt_order"] = "off"
    else:
        out["rl_state_exempt_order"] = str(exempt_order_opt).strip().lower()
    coord_mode_opt = getattr(args, "rl_coord_mode", None)
    if coord_mode_opt is None or not str(coord_mode_opt).strip():
        out["rl_coord_mode"] = "absorb"
    else:
        out["rl_coord_mode"] = str(coord_mode_opt).strip().lower()
    g98n = getattr(args, "rl_min_terms_nstate", None)
    if g98n is None or str(g98n).strip() == "":
        out["rl_min_terms_nstate"] = None
    else:
        out["rl_min_terms_nstate"] = int(g98n)
    g53k = getattr(args, "md_compose_min_keep", None)
    if g53k is not None and str(g53k).strip():
        _g53k = str(g53k).strip().lower()
        out["md_compose_min_keep"] = "1" if _g53k in {"1", "1.0"} else "off"
    g53e = getattr(args, "md_compose_improve_eps", None)
    if g53e is not None and str(g53e).strip():
        try:
            _g53e = float(g53e)
        except (TypeError, ValueError):
            _g53e = 0.0
        if _g53e != _g53e or _g53e == float("inf") or _g53e == float("-inf"):
            _g53e = 0.0
        out["md_compose_improve_eps"] = float(_g53e)
    g53d = getattr(args, "compose_context_dump_b", None)
    if g53d is not None:
        out["compose_context_dump_b"] = str(g53d)
    p27 = getattr(args, "sr_cascade_fire_residual_deflate", None)
    if p27 is not None and str(p27).strip().lower() == "on":
        out["sr_cascade_fire_residual_deflate"] = "on"
    p27n = getattr(args, "sr_cascade_fire_residual_deflate_max_peels", None)
    if p27n is not None:
        out["sr_cascade_fire_residual_deflate_max_peels"] = int(p27n)
    p27b = getattr(args, "sr_cascade_fire_residual_deflate_base", None)
    if p27b is not None and str(p27b).strip():
        out["sr_cascade_fire_residual_deflate_base"] = str(p27b).strip()
    peel_grid_opt = getattr(args, "peel_residual_grid", None)
    if peel_grid_opt is not None and str(peel_grid_opt).strip().lower() == "full":
        out["peel_residual_grid"] = "full"
    g33c = getattr(args, "peel_compose", None)
    if g33c is not None and str(g33c).strip().lower() == "on":
        out["peel_compose"] = "on"
    g18rss = getattr(args, "rss_watchdog_gb", None)
    g18e = getattr(args, "aic_expand_guard", None)
    if g18e is not None and str(g18e).strip():
        out["aic_expand_guard"] = str(g18e).strip().lower()
    g18ec = getattr(args, "aic_expand_cap", None)
    if g18ec is not None:
        try:
            out["aic_expand_cap"] = int(g18ec)
        except Exception:
            out["aic_expand_cap"] = 20000
    g18bk = getattr(args, "bound_k_b", None)
    if g18bk is not None and str(g18bk).strip():
        _bk = str(g18bk).strip().lower()
        out["bound_k_b"] = (
            "cap_plus_1" if _bk == "cap_plus_1" else "unexpanded"
        )
    g18bl = getattr(args, "bound_log_b", None)
    if g18bl is not None and str(g18bl).strip():
        out["bound_log_b"] = str(g18bl).strip()
    g18sc = getattr(args, "expand_scope_b", None)
    if g18sc is not None and str(g18sc).strip():
        _sc = str(g18sc).strip().lower()
        if _sc == "aic_parse":
            out["expand_scope_b"] = "aic_parse"
        elif _sc == "all":
            out["expand_scope_b"] = "all"
        else:
            out["expand_scope_b"] = "aic"
    g18fb = getattr(args, "parse_fallback_b", None)
    if g18fb is not None and str(g18fb).strip():
        _fb = str(g18fb).strip().lower()
        out["parse_fallback_b"] = (
            "unexpanded_args" if _fb == "unexpanded_args" else "skip"
        )
    g18pl = getattr(args, "parse_log_b", None)
    if g18pl is not None and str(g18pl).strip():
        out["parse_log_b"] = str(g18pl).strip()
    skip_max = getattr(args, "skip_confirm_max", None)
    if skip_max is not None:
        out["skip_confirm_max"] = int(skip_max)
    adopt = getattr(args, "adopt_propagate", None)
    if adopt is not None and str(adopt).strip():
        out["adopt_propagate"] = str(adopt).strip()
    floor_mode = getattr(args, "adopt_floor_mode", None)
    if floor_mode is not None and str(floor_mode).strip():
        out["adopt_floor_mode"] = str(floor_mode).strip()
    margin_k = getattr(args, "adopt_margin_k", None)
    if margin_k is not None:
        out["adopt_margin_k"] = float(margin_k)
    score_gate = getattr(args, "adopt_score_gate", None)
    if score_gate is not None and str(score_gate).strip():
        out["adopt_score_gate"] = str(score_gate).strip()
    relstsq_mode = getattr(args, "fire_relstsq_mode", None)
    if relstsq_mode is not None and str(relstsq_mode).strip():
        out["sr_cascade_fire_relstsq_mode"] = str(relstsq_mode).strip()
    fire_admit = getattr(args, "fire_admit_mode", None)
    if fire_admit is not None and str(fire_admit).strip():
        out["fire_admit_mode"] = str(fire_admit).strip()
    admit_k = getattr(args, "admit_margin_k", None)
    if admit_k is not None:
        out["admit_margin_k"] = float(admit_k)
    mse_ceil = getattr(args, "mse_ceiling_mode", None)
    if mse_ceil is not None and str(mse_ceil).strip():
        out["mse_ceiling_mode"] = str(mse_ceil).strip()
    rebfgs_mode = getattr(args, "rebfgs_floor_mode", None)
    if rebfgs_mode is not None and str(rebfgs_mode).strip():
        out["rebfgs_floor_mode"] = str(rebfgs_mode).strip()
    gap_mode = getattr(args, "gap_mode_b", None)
    if gap_mode is not None and str(gap_mode).strip():
        out["gap_mode_b"] = str(gap_mode).strip()
    ceil = getattr(args, "sr_cascade_mse_pick_aic_ceiling", None)
    if ceil is not None:
        out["sr_cascade_mse_pick_aic_ceiling"] = float(ceil)
    dist = getattr(args, "sr_cascade_distraction_aic_floor", None)
    if dist is not None:
        out["sr_cascade_distraction_aic_floor"] = float(dist)
    anywhere = getattr(args, "sr_diversity_boost_seed_anywhere_ops", None)
    if anywhere is not None and str(anywhere).strip():
        out["sr_diversity_boost_seed_anywhere_ops"] = str(anywhere).strip()
    apen = getattr(args, "sr_diversity_boost_anywhere_penalty", None)
    if apen is not None:
        out["sr_diversity_boost_anywhere_penalty"] = float(apen)
    ess = getattr(args, "episode_sample_size", None)
    if ess is not None:
        out["episode_sample_size"] = int(ess)
    harvest = getattr(args, "sr_census_sibling_harvest", None)
    if harvest is not None and str(harvest).strip():
        out["sr_census_sibling_harvest"] = str(harvest).strip()
    if getattr(args, "mech_ban_unary", False):
        pass
    rank_mode = getattr(args, "sr_aic_rank_mode", None)
    if rank_mode is not None and str(rank_mode).strip():
        out["sr_aic_rank_mode"] = str(rank_mode).strip().lower()
    frac = getattr(args, "mech_cmp_holdout_frac", None)
    if getattr(args, "mech_final_holdout_cmp", False):
        out["sr_mech_final_holdout_cmp"] = True
    margin = getattr(args, "mech_cmp_holdout_margin", None)
    if margin is not None:
        out["sr_mech_cmp_holdout_margin"] = float(margin)
    scope = getattr(args, "mech_guard_scope", None)
    if scope is not None and str(scope).strip():
        out["sr_mech_guard_scope"] = str(scope).strip()
    admission = getattr(args, "fire_admission", None)
    if admission is not None and str(admission).strip().lower() == "gap1":
        out["sr_cascade_min_episode_gap"] = 1
        out["sr_cascade_buffer_min_gap"] = None
    top_k = getattr(args, "sr_cascade_fire_sample_top_k", None)
    if top_k is not None:
        out["sr_cascade_fire_sample_top_k"] = int(top_k)
    rounds = getattr(args, "sr_cascade_fire_diversity_boost_rounds", None)
    if rounds is not None:
        out["sr_cascade_fire_diversity_boost_rounds"] = int(rounds)
    redraw = getattr(args, "fire_redraw_max_per_fire_b", None)
    if redraw is not None:
        out["fire_redraw_max_per_fire_b"] = int(redraw)
    adopt_mode = getattr(args, "redraw_adopt_mode", None)
    if adopt_mode is not None and str(adopt_mode).strip():
        out["fire_redraw_adopt_mode_b"] = str(adopt_mode).strip()
    adopt_margin = getattr(args, "redraw_adopt_margin", None)
    if adopt_margin is not None:
        out["fire_redraw_adopt_margin_b"] = float(adopt_margin)
    redraw_floor = getattr(args, "noisy_redraw_adopt_floor", None)
    if redraw_floor is not None and str(redraw_floor).strip():
        out["noisy_redraw_adopt_floor"] = str(redraw_floor).strip()
    redraw_floor_k = getattr(args, "noisy_redraw_adopt_floor_k", None)
    if redraw_floor_k is not None:
        out["noisy_redraw_adopt_floor_k"] = float(redraw_floor_k)
    final_pick = getattr(args, "final_pick_b", None)
    if final_pick is not None and str(final_pick).strip():
        out["final_pick_b"] = str(final_pick).strip()
    pick_margin = getattr(args, "final_pick_margin", None)
    if pick_margin is not None:
        out["final_pick_margin"] = float(pick_margin)
    nfp_trig = getattr(args, "noisy_final_pick_trigger", None)
    if nfp_trig is not None and str(nfp_trig).strip():
        out["noisy_final_pick_trigger"] = str(nfp_trig).strip()
    seed_mode = getattr(args, "sibling_seed_mode", None)
    if seed_mode is not None and str(seed_mode).strip():
        out["sibling_seed_mode"] = str(seed_mode).strip()
    seed_deg = getattr(args, "seed_max_degree", None)
    if seed_deg is not None:
        out["seed_max_degree"] = int(seed_deg)
    seed_scope = getattr(args, "seed_scope_b", None)
    if seed_scope is not None and str(seed_scope).strip():
        out["seed_scope_b"] = str(seed_scope).strip()
    wap_trig = getattr(args, "noisy_wrap_atom_poly_trigger", None)
    if wap_trig is not None and str(wap_trig).strip():
        out["noisy_wrap_atom_poly_trigger"] = str(wap_trig).strip()
    wap_deg = getattr(args, "noisy_wrap_atom_poly_degree", None)
    if wap_deg is not None:
        out["noisy_wrap_atom_poly_degree"] = int(wap_deg)
    wap_scope = getattr(args, "noisy_wrap_atom_poly_scope", None)
    if wap_scope is not None and str(wap_scope).strip():
        out["noisy_wrap_atom_poly_scope"] = str(wap_scope).strip()
    wf_flag = getattr(args, "noisy_reconcile_wrap_free", None)
    if wf_flag is not None and str(wf_flag).strip():
        out["noisy_reconcile_wrap_free"] = str(wf_flag).strip()
    wf_lstsq = getattr(args, "noisy_reconcile_wrap_free_lstsq", None)
    if wf_lstsq is not None and str(wf_lstsq).strip():
        out["noisy_reconcile_wrap_free_lstsq"] = str(wf_lstsq).strip()
    wf_prune = getattr(args, "noisy_reconcile_wrap_free_prune", None)
    if wf_prune is not None and str(wf_prune).strip():
        out["noisy_reconcile_wrap_free_prune"] = str(wf_prune).strip()
    wf_pmax = getattr(args, "noisy_reconcile_wrap_free_prune_max_drops", None)
    if wf_pmax is not None:
        out["noisy_reconcile_wrap_free_prune_max_drops"] = int(wf_pmax)
    wf_pmin = getattr(args, "noisy_reconcile_wrap_free_prune_min_keep", None)
    if wf_pmin is not None:
        out["noisy_reconcile_wrap_free_prune_min_keep"] = int(wf_pmin)
    wf_peps = getattr(args, "noisy_reconcile_wrap_free_prune_improve_eps", None)
    if wf_peps is not None:
        out["noisy_reconcile_wrap_free_prune_improve_eps"] = float(wf_peps)
    wf_src = getattr(args, "noisy_reconcile_wrap_free_source", None)
    if wf_src is not None and str(wf_src).strip():
        out["noisy_reconcile_wrap_free_source"] = str(wf_src).strip()
    wf_clamp = getattr(args, "noisy_reconcile_wrap_free_alphabet_clamp", None)
    if wf_clamp is not None and str(wf_clamp).strip():
        out["noisy_reconcile_wrap_free_alphabet_clamp"] = str(wf_clamp).strip()
    star_mode = getattr(args, "noisy_sibling_star_seed_mode", None)
    if star_mode is not None and str(star_mode).strip():
        out["noisy_sibling_star_seed_mode"] = str(star_mode).strip()
    floor_mode = getattr(args, "noisy_sibling_aic_floor_mode", None)
    if floor_mode is not None and str(floor_mode).strip():
        out["noisy_sibling_aic_floor_mode"] = str(floor_mode).strip()
    floor_rho = getattr(args, "noisy_sibling_aic_floor_rho", None)
    if floor_rho is not None:
        out["noisy_sibling_aic_floor_rho"] = float(floor_rho)
    stray_tau = getattr(args, "sibling_stray_floor_tau", None)
    if stray_tau is not None:
        out["sibling_stray_floor_tau"] = float(stray_tau)
    mask_m = getattr(args, "face_fit_mask_m", None)
    if mask_m is not None:
        out["face_fit_mask_m"] = int(mask_m)
    face_tau = getattr(args, "face_fit_trigger_tau", None)
    if face_tau is not None:
        out["face_fit_trigger_tau"] = float(face_tau)
    face_est = getattr(args, "face_fit_estimator", None)
    if face_est is not None and str(face_est).strip():
        out["face_fit_estimator"] = str(face_est).strip()
    nre = getattr(args, "noisy_refit_estimator", None)
    if nre is not None and str(nre).strip():
        out["noisy_refit_estimator"] = str(nre).strip().lower()
    ncm = getattr(args, "noisy_refit_c_mode", None)
    if ncm is not None and str(ncm).strip():
        out["noisy_refit_c_mode"] = str(ncm).strip().lower()
    nob = getattr(args, "noisy_refit_one_basis_policy", None)
    if nob is not None and str(nob).strip():
        out["noisy_refit_one_basis_policy"] = str(nob).strip().lower()
    band_f = getattr(args, "bandproj_score_band_project", None)
    if band_f is not None:
        out["bandproj_score_band_project"] = float(band_f)
    band_min_kc = getattr(args, "bandproj_score_band_min_kc", None)
    if band_min_kc is not None:
        out["bandproj_score_band_min_kc"] = int(band_min_kc)
    col_f = getattr(args, "noisy_column_band_project", None)
    if col_f is not None:
        out["noisy_column_band_project"] = float(col_f)
    poly_drops = getattr(args, "bandproj_alphabet_poly_prune_max_drops", None)
    if poly_drops is not None:
        out["bandproj_alphabet_poly_prune_max_drops"] = int(poly_drops)
    poly_keep = getattr(args, "bandproj_alphabet_poly_prune_min_keep", None)
    if poly_keep is not None:
        out["bandproj_alphabet_poly_prune_min_keep"] = int(poly_keep)
    nfg = getattr(args, "noisy_fire_gate", None)
    if nfg is not None and str(nfg).strip() and str(nfg).strip().lower() != "off":
        out["noisy_fire_gate"] = str(nfg).strip().lower()
    return out


def _sidecar_product_key_coeff(expr_lower: str, key: str):
    if not expr_lower or str(key).count("_") != 1:
        return None
    left, right = str(key).split("_", 1)
    if not left or not right:
        return None
    pairs = ((left, right), (right, left))
    for a, b in pairs:
        pat = rf"{_COEFF_NUM_OPT}\s*\*\s*{re.escape(a)}\s*\*\s*{re.escape(b)}\b"
        m = re.search(pat, expr_lower)
        if m:
            return float(m.group(1).strip().replace(" ", ""))
    for a, b in pairs:
        if re.search(rf"-\s*{re.escape(a)}\s*\*\s*{re.escape(b)}\b", expr_lower):
            return -1.0
        if re.search(rf"\+\s*{re.escape(a)}\s*\*\s*{re.escape(b)}\b", expr_lower):
            return 1.0
        if re.search(rf"^\s*{re.escape(a)}\s*\*\s*{re.escape(b)}\b", expr_lower):
            return 1.0
    return None


_HONEST_FUNCTION_HEADS = frozenset({"exp", "sin", "cos", "tan", "log"})


def _honest_key_is_function_head(key: str) -> bool:
    text = str(key)
    if text.count("_") != 1:
        return False
    left, right = text.split("_", 1)
    return bool(left) and bool(right) and left in _HONEST_FUNCTION_HEADS


def _honest_function_head_amplitude(expr_lower: str, head: str):
    if not expr_lower or not head:
        return None
    name = re.escape(str(head))
    num = re.search(
        rf"{_COEFF_NUM_OPT}\s*\*?\s*{name}\s*\(\s*[^)]*u[^)]*\)",
        expr_lower,
    )
    if num:
        text = num.group(1).strip().replace(" ", "")
        if any(ch.isdigit() for ch in text):
            return float(text)


def _honest_exp_inner_slope(expr: str):
    match = re.search(
        r"exp\(\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*\*\s*u\b",
        str(expr or ""),
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    return float(match.group(1))


def _honest_extra_unary_products(expr_lower: str) -> list:
    if not expr_lower:
        return []
    heads: dict = {}
    head_pat = rf"{_COEFF_NUM_OPT}\s*\*\s*(exp|sin|cos|tan|log)\s*\("
    for match in re.finditer(head_pat, expr_lower):
        head = match.group(2)
        if head in heads:
            continue
        text = match.group(1).strip().replace(" ", "")
        if any(ch.isdigit() for ch in text):
            heads[head] = float(text)
    extras = []
    prod_pat = rf"{_COEFF_NUM_OPT}\s*\*\s*u\s*\*\s*(exp|sin|cos|tan|log)\s*\("
    for match in re.finditer(prod_pat, expr_lower):
        head = match.group(2)
        if head not in heads:
            continue
        text = match.group(1).strip().replace(" ", "")
        if not any(ch.isdigit() for ch in text):
            continue
        coef = float(text)
        head_coef = float(heads[head])
        extras.append(
            {
                "head": head,
                "coef": coef,
                "rel_amp": abs(coef) / max(abs(head_coef), 1e-12),
            }
        )
    return extras


def _honest_coeff_rel_report(extracted: dict, coeffs: dict, tol: float):
    rels: dict = {}
    max_rel = None
    raw_ok = True
    for key, gt in coeffs.items():
        got = extracted.get(key)
        if got is None:
            rels[key] = None
            raw_ok = False
            continue
        gt_f = float(gt)
        if abs(gt_f) > 1e-10:
            rel = abs(float(got) - gt_f) / abs(gt_f)
        else:
            rel = 0.0 if abs(float(got)) <= 0.1 else float("inf")
        rels[key] = rel
        if max_rel is None or rel > max_rel:
            max_rel = rel
        if rel > tol:
            raw_ok = False
    return rels, max_rel, raw_ok


def _honest_extracted_coeffs(
    expr_lower: str,
    coeffs: dict,
    legacy_product_fallback: bool = False,
) -> dict:
    extracted = dict(_extract_linear_primitive_coefficients(expr_lower, coeffs))
    if ("sin_u" in coeffs) or ("sin_2u" in coeffs):
        try:
            dsg = _extract_dsg_sin_u_sin_2u_amps(expr_lower, max_relative_error=0.05)
        except Exception:
            dsg = {}
        for key, val in (dsg or {}).items():
            if key in coeffs and extracted.get(key) is None and val is not None:
                extracted[key] = float(val)
    for key in coeffs:
        if extracted.get(key) is None:
            if (not legacy_product_fallback) and _honest_key_is_function_head(key):
                continue
            got = _sidecar_product_key_coeff(expr_lower, key)
            if got is not None:
                extracted[key] = got
    for key in coeffs:
        if extracted.get(key) is not None or not _honest_key_is_function_head(key):
            continue
        head = str(key).split("_", 1)[0]
        amp = _honest_function_head_amplitude(expr_lower, head)
        if amp is not None:
            extracted[key] = float(amp)
    return extracted


def audit_expression_005(expr, pde_name: str, target_key: str) -> dict:
    cfg = get_pde_equation_config(pde_name, target_key)
    coeffs = dict(cfg.get("coefficients") or {})
    required = [str(t) for t in (cfg.get("required_terms") or [])]
    out = {
        "target_key": target_key,
        "expression": expr,
        "coeffs_ok_005": False,
        "per_coeff_rel_err": {},
        "max_rel_err": None,
        "pass_005": False,
        "pass_005_honest": False,
        "pass_005_honest_legacy": False,
        "per_coeff_rel_err_legacy": {},
        "exp_inner_slope": None,
        "extra_terms": [],
        "terms_ok_exact": False,
        "atoms_subset_ok": False,
    }
    if not expr:
        return out
    expr_s = str(expr)
    try:
        out["coeffs_ok_005"] = bool(
            validate_expression_coefficients(
                expr_s, pde_name, 0.05, target_key=target_key
            )
        )
    except Exception:
        out["coeffs_ok_005"] = False
    try:
        out["terms_ok_exact"] = bool(validate_expression_terms(expr_s, required))
    except Exception:
        out["terms_ok_exact"] = False
    expr_l = expr_s.lower()
    out["atoms_subset_ok"] = all(
        re.search(rf"\b{re.escape(str(t).lower())}\b", expr_l) for t in required
    )
    extracted = _honest_extracted_coeffs(expr_l, coeffs)
    rels, max_rel, raw_ok = _honest_coeff_rel_report(extracted, coeffs, 0.05)
    legacy = _honest_extracted_coeffs(
        expr_l, coeffs, legacy_product_fallback=True
    )
    legacy_rels, legacy_max, legacy_raw = _honest_coeff_rel_report(
        legacy, coeffs, 0.05
    )
    out["per_coeff_rel_err"] = rels
    out["per_coeff_rel_err_legacy"] = legacy_rels
    out["max_rel_err"] = max_rel
    out["pass_005"] = bool(
        out["coeffs_ok_005"]
        and raw_ok
        and max_rel is not None
        and max_rel <= 0.05
    )
    out["pass_005_honest"] = bool(out["pass_005"])
    out["pass_005_honest_legacy"] = bool(
        out["coeffs_ok_005"]
        and legacy_raw
        and legacy_max is not None
        and legacy_max <= 0.05
    )
    out["exp_inner_slope"] = _honest_exp_inner_slope(expr_s)
    out["extra_terms"] = _honest_extra_unary_products(expr_l)
    return out


def attach_audit_005(row: dict) -> dict:
    row["audit_005"] = audit_expression_005(
        row.get("expression"),
        str(row.get("pde_name") or ""),
        str(row.get("target_key") or "ut"),
    )
    return row


_AUDIT015_COEFF_TERM_MAP = {
    "u_ux": "u_ux",
    "uxx": "uxx",
    "uxxx": "uxxx",
    "uxxxx": "uxxxx",
    "u_cubed": "u_cubed",
    "u_squared": "u_squared",
    "u": "u",
    "v": "v",
    "vxx": "vxx",
    "vyy": "vyy",
    "v_cubed": "v_cubed",
    "v_squared": "v_squared",
    "u2v": "u2v",
    "uv2": "uv2",
    "ux_squared": "ux_squared",
    "u_uxx": "u_uxx",
    "ux_div_x": "ux_div_x",
    "u_div_x2": "u_div_x2",
    "sin_u": "sin_u",
    "exp_u": "exp_u",
}
_AUDIT015_BASE_OVERRIDES = {
    "u_ux": "u*ux",
    "u_uxx": "u*uxx",
    "ux_squared": "ux**2",
    "u_squared": "u**2",
    "u_cubed": "u**3",
    "v_squared": "v**2",
    "v_cubed": "v**3",
    "u2v": "u**2*v",
    "uv2": "u*v**2",
    "ux_div_x": "ux/x",
    "u_div_x2": "u/x**2",
    "sin_u": "sin(u)",
    "exp_u": "exp(u)",
}
_AUDIT015_SYMBOL_NAMES = (
    "u", "ux", "uxx", "uxxx", "uxxxx",
    "uy", "uyy", "uyyy", "uyyyy",
    "uz", "uzz",
    "v", "vx", "vxx", "vyy",
    "x", "y", "z",
)


def _audit015_rhs(expr) -> str:
    text = str(expr).strip()
    if "=" in text:
        text = text.split("=", 1)[1].strip()
    return text


def _audit015_syms():
    from sympy import Symbol

    return {name: Symbol(name) for name in _AUDIT015_SYMBOL_NAMES}


def _additive_bases(expr):
    from sympy import Add, Mul, Number, expand, sstr, sympify

    unsupported = []
    try:
        expanded = expand(sympify(_audit015_rhs(expr), locals=_audit015_syms()))
    except Exception as exc:
        return set(), [f"parse:{exc}"]
    found = set()
    for term in Add.make_args(expanded):
        coeff, rest = term.as_coeff_mul(rational=False)
        if not isinstance(coeff, Number):
            unsupported.append("non_numeric_coeff")
            continue
        if coeff == 0:
            continue
        basis = Mul(*rest) if rest else sympify(1)
        found.add(sstr(basis, order="lex"))
    return found, unsupported


def _key_monomials(coeff_keys):
    found = set()
    unsupported = []
    for key in coeff_keys:
        if key in _AUDIT015_BASE_OVERRIDES:
            text = _AUDIT015_BASE_OVERRIDES[key]
        elif key in _AUDIT015_SYMBOL_NAMES:
            text = key
        else:
            unsupported.append(key)
            continue
        bases, extra = _additive_bases(text)
        unsupported.extend(extra)
        if len(bases) != 1:
            unsupported.append(key)
            continue
        found.add(next(iter(bases)))
    return found, unsupported


def _audit015_term_fields(expr_s, required, coeffs) -> dict:
    expected = {str(term).lower() for term in required}
    for key in coeffs:
        expected.add(str(_AUDIT015_COEFF_TERM_MAP.get(key, key)).lower())
    try:
        tsn_ok = bool(validate_expression_terms(str(expr_s), sorted(expected)))
    except Exception:
        tsn_ok = False
    found, found_bad = _additive_bases(expr_s)
    wanted, key_bad = _key_monomials(list(coeffs.keys()))
    unsupported = sorted(set(found_bad + key_bad))
    bases_ok = (not unsupported) and found == wanted
    return {
        "terms_ok_tsn": tsn_ok,
        "terms_ok_bases": bases_ok,
        "terms_ok_strict": bool(tsn_ok and bases_ok),
        "bases_found": sorted(found),
        "bases_expected": sorted(wanted),
        "bases_rule_unsupported": unsupported,
    }


def audit_expression_015(expr, pde_name: str, target_key: str) -> dict:
    cfg = get_pde_equation_config(pde_name, target_key)
    coeffs = dict(cfg.get("coefficients") or {})
    required = [str(t) for t in (cfg.get("required_terms") or [])]
    out = {
        "target_key": target_key,
        "expression": expr,
        "coeffs_ok_015": False,
        "per_coeff_rel_err": {},
        "max_rel_err": None,
        "pass_015": False,
        "pass_015_honest": False,
        "terms_ok_exact": False,
        "atoms_subset_ok": False,
        "terms_ok_tsn": False,
        "terms_ok_bases": False,
        "terms_ok_strict": False,
        "bases_found": [],
        "bases_expected": [],
        "bases_rule_unsupported": [],
        "credit_015_strict": False,
    }
    if not expr:
        return out
    expr_s = str(expr)
    try:
        out["coeffs_ok_015"] = bool(
            validate_expression_coefficients(
                expr_s, pde_name, 0.15, target_key=target_key
            )
        )
    except Exception:
        out["coeffs_ok_015"] = False
    try:
        out["terms_ok_exact"] = bool(validate_expression_terms(expr_s, required))
    except Exception:
        out["terms_ok_exact"] = False
    expr_l = expr_s.lower()
    out["atoms_subset_ok"] = all(
        re.search(rf"\b{re.escape(str(t).lower())}\b", expr_l) for t in required
    )
    extracted = _honest_extracted_coeffs(expr_l, coeffs)
    rels: dict = {}
    max_rel = None
    raw_ok = True
    for key, gt in coeffs.items():
        got = extracted.get(key)
        if got is None:
            rels[key] = None
            raw_ok = False
            continue
        gt_f = float(gt)
        if abs(gt_f) > 1e-10:
            rel = abs(float(got) - gt_f) / abs(gt_f)
        else:
            rel = 0.0 if abs(float(got)) <= 0.1 else float("inf")
        rels[key] = rel
        if max_rel is None or rel > max_rel:
            max_rel = rel
        if rel > 0.15:
            raw_ok = False
    out["per_coeff_rel_err"] = rels
    out["max_rel_err"] = max_rel
    out["pass_015"] = bool(
        out["coeffs_ok_015"]
        and raw_ok
        and max_rel is not None
        and max_rel <= 0.15
    )
    out["pass_015_honest"] = bool(out["pass_015"])
    try:
        out.update(_audit015_term_fields(expr_s, required, coeffs))
    except Exception as exc:
        out["terms_ok_tsn"] = False
        out["terms_ok_bases"] = False
        out["terms_ok_strict"] = False
        out["bases_found"] = []
        out["bases_expected"] = []
        out["bases_rule_unsupported"] = [f"parse:{exc}"]
    out["credit_015_strict"] = bool(out["terms_ok_strict"] and out["pass_015"])
    return out


def attach_audit_015(row: dict) -> dict:
    row["audit_015"] = audit_expression_015(
        row.get("expression"),
        str(row.get("pde_name") or ""),
        str(row.get("target_key") or "ut"),
    )
    return row


_NROB_LEDGER_PROVENANCE_EXTRA_BANNED = frozenset(
    {
        "wrap_atom_poly",
        "alphabet_poly",
        "wrap_expr_atoms",
    }
)


def build_multivar_discovery_kwargs(
    *,
    target_key: str,
    quiet: bool,
    bfgs_refinement_mode: str,
    force_cascade_fire: bool,
    force_refit: bool,
    fixed_terms: list[str],
    ban_tan_family: bool = False,
    ban_unary_family: bool = False,
    mech_halt_multiterm: bool = False,
    mech_sparse_aic_slack: float = MECH_HALT_SPARSE_AIC_SLACK,
    optional_settings: dict | None = None,
) -> dict:
    kwargs = copy.deepcopy(PDE_DISCOVERY_BENCHMARK_KWARGS_MULTIVAR)
    kwargs["quiet"] = quiet
    kwargs["target_time_derivative"] = target_key
    kwargs["bfgs_refinement_mode"] = bfgs_refinement_mode
    kwargs["min_terms"] = min(int(kwargs.get("min_terms", 2)), max(1, len(fixed_terms)))
    keep = build_run_kwargs(
        force_refit=force_refit,
        optional_settings=optional_settings,
    )
    keep.pop("global_tier_sampler", None)
    keep.pop("sampler_rejection_tiers", None)
    kwargs.update(keep)
    kwargs["sr_diversity_boost_census_term_names"] = [
        str(t).strip() for t in fixed_terms if str(t).strip()
    ]
    if ban_unary_family:
        kwargs["sr_diversity_boost_seed_anywhere_ops"] = MECH_BAN_UNARY_ANYWHERE_OPS
        kwargs["sr_diversity_boost_anywhere_penalty"] = float(MECH_BAN_TAN_ANYWHERE_PENALTY)
    if mech_halt_multiterm:
        kwargs["mfh_sparse_escape"] = True
        kwargs["mfh_sparse_aic_slack"] = float(mech_sparse_aic_slack)
        kwargs["sr_census_sibling_refit"] = False
        kwargs["sr_census_sibling_strip_variants"] = False
    return kwargs


build_nls_discovery_kwargs = build_multivar_discovery_kwargs


def build_2d_discovery_kwargs(
    *,
    bfgs_refinement_mode: str,
    force_refit: bool,
    fixed_terms: list[str],
    optional_settings: dict | None = None,
) -> dict:
    kwargs = copy.deepcopy(PDE_DISCOVERY_BENCHMARK_KWARGS_2D)
    kwargs["quiet"] = False
    kwargs["bfgs_refinement_mode"] = bfgs_refinement_mode
    kwargs["min_terms"] = min(int(kwargs.get("min_terms", 2)), max(1, len(fixed_terms)))
    keep = build_run_kwargs(
        force_refit=force_refit,
        optional_settings=optional_settings,
    )
    keep.pop("global_tier_sampler", None)
    keep.pop("sampler_rejection_tiers", None)
    kwargs.update(keep)
    kwargs["sr_diversity_boost_census_term_names"] = [
        str(t).strip() for t in fixed_terms if str(t).strip()
    ]
    return kwargs


def build_3d_discovery_kwargs(
    *,
    quiet: bool,
    bfgs_refinement_mode: str,
    force_cascade_fire: bool,
    force_refit: bool,
    fixed_terms: list[str],
    optional_settings: dict | None = None,
    grid3d_diversity_boost: bool = True,
) -> dict:
    kwargs = copy.deepcopy(PDE_DISCOVERY_BENCHMARK_KWARGS_3D)
    kwargs["quiet"] = quiet
    kwargs["bfgs_refinement_mode"] = bfgs_refinement_mode
    kwargs["min_terms"] = min(int(kwargs.get("min_terms", 2)), max(1, len(fixed_terms)))
    keep = build_run_kwargs(
        force_refit=force_refit,
        optional_settings=optional_settings,
    )
    keep.pop("global_tier_sampler", None)
    keep.pop("sampler_rejection_tiers", None)
    kwargs.update(keep)
    kwargs["sr_diversity_boost_census_term_names"] = [
        str(t).strip() for t in fixed_terms if str(t).strip()
    ]
    if grid3d_diversity_boost:
        kwargs["sr_diversity_boost_family_mode"] = GRID3D_DIVERSITY_BOOST_FAMILY_MODE
        kwargs["sr_diversity_boost_family_ban_top_m"] = int(GRID3D_DIVERSITY_BOOST_FAMILY_BAN_TOP_M)
        kwargs["sr_cascade_fire_family_ban_top_m"] = int(GRID3D_DIVERSITY_BOOST_FAMILY_BAN_TOP_M)
        kwargs["sr_diversity_boost_first_token_penalty"] = float(GRID3D_DIVERSITY_BOOST_FIRST_TOKEN_PENALTY)
        kwargs["sr_diversity_boost_seed_anywhere_ops"] = GRID3D_DIVERSITY_BOOST_SEED_ANYWHERE_OPS
        kwargs["sr_diversity_boost_anywhere_penalty"] = float(GRID3D_DIVERSITY_BOOST_ANYWHERE_PENALTY)
    return kwargs


def _mech_alphabet_column_stds(u, x, y, t, alphabet, *, xy_margin):
    arr = np.asarray(u)
    if arr.ndim == 4:
        return {}, True
    is_2d = _n_dim_ge2_from_y(y)
    derivs = calculate_derivatives_finite_difference(arr, x, y, t, is_2d=is_2d, quiet=True)
    keep = None
    if is_2d and int(xy_margin) > 0:
        field_shape = _interior_field_shape(arr)
        mask = discovery_core._spatial_interior_flat_mask(
            field_shape, xy_margin=int(xy_margin), t_margin=0
        )
        if mask is not None:
            keep = np.asarray(mask, dtype=bool).reshape(-1)
    out = {}
    for name in alphabet:
        key = str(name)
        if key not in derivs:
            continue
        col = np.asarray(derivs[key], dtype=np.float64).reshape(-1)
        if keep is not None:
            if keep.size != col.size:
                continue
            col = col[keep]
        if col.size == 0 or not np.all(np.isfinite(col)):
            continue
        out[key] = float(np.std(col))
    return out, False


_COORD_SKIP_ATOMS = frozenset({"x", "y", "t", "z", "ut", "vt", "wt"})


def _mech_fd_atom_names(u, x, y, t) -> list:
    arr = np.asarray(u)
    is_2d = _n_dim_ge2_from_y(y)
    derivs = calculate_derivatives_finite_difference(arr, x, y, t, is_2d=is_2d, quiet=True)
    return [str(k) for k in derivs if str(k) not in _COORD_SKIP_ATOMS]


def _printed_expr_deriv_atoms(expr, deriv_keys) -> list:
    keyset = {str(k) for k in (deriv_keys or [])}
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(expr or ""))
    out = []
    seen = set()
    for tok in toks:
        if tok in _COORD_SKIP_ATOMS:
            continue
        if tok in keyset and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _mech_aniso_filter_stds(col_stds, aniso_cols: str = MECH_SIMPLIFY_ANISO_COLS_DEFAULT):
    mode = str(aniso_cols or MECH_SIMPLIFY_ANISO_COLS_DEFAULT).strip().lower()
    if mode not in MECH_SIMPLIFY_ANISO_COLS_CHOICES:
        mode = MECH_SIMPLIFY_ANISO_COLS_DEFAULT
    skip = _COORD_SKIP_ATOMS | MECH_ANISO_TIME_DERIV_SKIP
    used = {}
    dropped = []
    for key, raw in (col_stds or {}).items():
        name = str(key)
        try:
            val = float(raw)
        except (TypeError, ValueError):
            dropped.append(name)
            continue
        if not np.isfinite(val):
            dropped.append(name)
            continue
        if mode == "nonconst" and (name in skip or val <= 0.0):
            dropped.append(name)
            continue
        used[name] = val
    if mode != "nonconst":
        dropped = []
    return used, dropped


def _mech_aniso_from_stds(
    col_stds, aniso_cols: str = MECH_SIMPLIFY_ANISO_COLS_DEFAULT
) -> float:
    used, _ = _mech_aniso_filter_stds(col_stds, aniso_cols)
    vals = list(used.values())
    if len(vals) < 2:
        return 1.0
    mn = min(vals)
    if mn <= 0.0:
        return 1.0
    return float(max(vals) / mn)


def _mech_simplify_stamp(
    *,
    rel_mode: str,
    aniso: float,
    col_stds: dict,
    observe_only: bool,
    rel_used: float,
    abs_used: str,
    simplify_scope: str = MECH_SIMPLIFY_REL_SCOPE_DEFAULT,
    n_dim_ge2: bool = False,
    aniso_cols: str = MECH_SIMPLIFY_ANISO_COLS_DEFAULT,
    simplify_A_used: float | None = None,
    aniso_cols_dropped: list | None = None,
) -> dict:
    cols_mode = str(aniso_cols or MECH_SIMPLIFY_ANISO_COLS_DEFAULT).strip().lower()
    if cols_mode not in MECH_SIMPLIFY_ANISO_COLS_CHOICES:
        cols_mode = MECH_SIMPLIFY_ANISO_COLS_DEFAULT
    a_legacy = _mech_aniso_from_stds(col_stds, aniso_cols="all")
    if simplify_A_used is None:
        simplify_A_used = _mech_aniso_from_stds(col_stds, aniso_cols=cols_mode)
    if aniso_cols_dropped is None:
        _, aniso_cols_dropped = _mech_aniso_filter_stds(col_stds, cols_mode)
    return {
        "simplify_rel_mode": rel_mode,
        "simplify_aniso": float(aniso),
        "simplify_A": a_legacy,
        "simplify_A_used": float(simplify_A_used),
        "simplify_aniso_cols": cols_mode,
        "aniso_cols_dropped": list(aniso_cols_dropped or []),
        "col_stds": dict(col_stds or {}),
        "rel_used": float(rel_used),
        "abs_used": abs_used,
        "aniso_observe_only": bool(observe_only),
        "simplify_scope": str(simplify_scope),
        "n_dim_ge2": bool(n_dim_ge2),
    }


@contextmanager
def optional_simplify_thresholds(
    stem: str,
    *,
    rel_mode: str = MECH_SIMPLIFY_REL_DEFAULT,
    aniso: float = MECH_SIMPLIFY_ANISO_DEFAULT,
    col_stds=None,
    rel_scope: str = MECH_SIMPLIFY_REL_SCOPE_DEFAULT,
    n_dim_ge2: bool = False,
    aniso_cols: str = MECH_SIMPLIFY_ANISO_COLS_DEFAULT,
) -> Iterator[dict]:
    mode = str(rel_mode or MECH_SIMPLIFY_REL_DEFAULT).strip().lower()
    aniso_f = float(aniso if aniso is not None else MECH_SIMPLIFY_ANISO_DEFAULT)
    scope = str(rel_scope or MECH_SIMPLIFY_REL_SCOPE_DEFAULT).strip().lower()
    if scope not in MECH_SIMPLIFY_REL_SCOPE_CHOICES:
        scope = MECH_SIMPLIFY_REL_SCOPE_DEFAULT
    cols_mode = str(aniso_cols or MECH_SIMPLIFY_ANISO_COLS_DEFAULT).strip().lower()
    if cols_mode not in MECH_SIMPLIFY_ANISO_COLS_CHOICES:
        cols_mode = MECH_SIMPLIFY_ANISO_COLS_DEFAULT
    ndim2 = bool(n_dim_ge2)
    stds = dict(col_stds or {})
    observe_only = not stds
    _, dropped = _mech_aniso_filter_stds(stds, cols_mode)
    a_val = _mech_aniso_from_stds(stds, aniso_cols=cols_mode)
    if mode == "data":
        fire = (not observe_only) and a_val >= aniso_f
        if scope == "n_dim2":
            fire = fire and ndim2
        stamp = _mech_simplify_stamp(
            rel_mode="data",
            aniso=aniso_f,
            col_stds=stds,
            observe_only=observe_only,
            rel_used=0.0 if fire else 0.05,
            abs_used="data_ystd",
            simplify_scope=scope,
            n_dim_ge2=ndim2,
            aniso_cols=cols_mode,
            simplify_A_used=a_val,
            aniso_cols_dropped=dropped,
        )
        yield stamp
        return


def _mech_apply_findiff_acc4(out: dict, x_coords, y_coords, state_names) -> None:
    try:
        from findiff import FinDiff as _Diff
    except ImportError:
        from findiff import Diff as _Diff

    dx = float(np.asarray(x_coords)[1] - np.asarray(x_coords)[0])
    dy = float(np.asarray(y_coords)[1] - np.asarray(y_coords)[0])
    d2x = _Diff(0, dx, 2, acc=MECH_FD_ACC4_ORDER)
    d2y = _Diff(1, dy, 2, acc=MECH_FD_ACC4_ORDER)
    for name in state_names:
        field = np.asarray(out[name], dtype=np.float64)
        out[f"{name}xx"] = np.asarray(d2x(field))
        out[f"{name}yy"] = np.asarray(d2y(field))
    first = state_names[0]
    out["uxx"] = out[f"{first}xx"]
    out["uyy"] = out[f"{first}yy"]


@contextmanager
def optional_mech_findiff_acc4(stem: str, enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return
    import reinsympde.term_selection as tsn

    orig = tsn.compute_multivar_derivatives

    def _acc4_wrapper(
        u_stack, x_coords, y_coords, t_coords, state_names, *, is_2d, quiet=False
    ):
        out = orig(
            u_stack, x_coords, y_coords, t_coords, state_names,
            is_2d=is_2d, quiet=quiet,
        )
        if not is_2d:
            return out
        _mech_apply_findiff_acc4(out, x_coords, y_coords, state_names)
        print(
            f"[mech-fd-acc4] findiff acc={MECH_FD_ACC4_ORDER} overwrote "
            "2nd-order spatial derivs: "
            + ", ".join(f"{n}xx/{n}yy" for n in state_names)
        )
        return out

    tsn.compute_multivar_derivatives = _acc4_wrapper
    try:
        yield
    finally:
        tsn.compute_multivar_derivatives = orig


_MECH_CENSUS_XI_RE = re.compile(r"x_(\d+)")
_SR_DIVERSITY_BOOST_DIAG_PREFIX = "[sr-diversity_boost-diag] "


def _mech_census_skel_to_named_expr(skel, names):
    s = str(skel or "").strip()
    names = [str(n) for n in (names or []) if n is not None and str(n)]
    if not s or not names:
        return None

    def _xi_sub(match):
        idx = int(match.group(1))
        if 0 <= idx < len(names):
            return names[idx]
        return match.group(0)

    s = _MECH_CENSUS_XI_RE.sub(_xi_sub, s)
    s = s.replace("CONSTANT", "1")
    s = re.sub(r"\babs\b", "Abs", s)
    s = re.sub(r"\bmul\b", "*", s)
    s = re.sub(r"\badd\b", "+", s)
    s = re.sub(r"\bsub\b", "-", s)
    s = s.strip()
    return s or None


def _mech_census_skel_to_named_expr_span(skel, names):
    s = str(skel or "").strip()
    names = [str(n) for n in (names or []) if n is not None and str(n)]
    if not s or not names:
        return None

    def _xi_sub(match):
        idx = int(match.group(1))
        if 0 <= idx < len(names):
            return names[idx]
        return match.group(0)

    s = _MECH_CENSUS_XI_RE.sub(_xi_sub, s)
    n_const = [0]

    def _const_sub(_match):
        tok = f"_c{n_const[0]}"
        n_const[0] += 1
        return tok

    s = re.sub(r"CONSTANT", _const_sub, s)
    s = re.sub(r"\babs\b", "Abs", s)
    s = re.sub(r"\bmul\b", "*", s)
    s = re.sub(r"\badd\b", "+", s)
    s = re.sub(r"\bsub\b", "-", s)
    s = s.strip()
    return s or None


def _mech_parse_sr_diversity_boost_diag_line(line: str) -> list:
    raw = str(line or "")
    if _SR_DIVERSITY_BOOST_DIAG_PREFIX not in raw:
        return []
    payload = raw.split(_SR_DIVERSITY_BOOST_DIAG_PREFIX, 1)[1].strip()
    try:
        data = json.loads(payload)
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    rows = []
    for rnd in data:
        if not isinstance(rnd, dict):
            continue
        names = rnd.get("census_term_names")
        if names is not None:
            try:
                names = [str(t) for t in list(names)]
            except Exception:
                names = None
        for crow in rnd.get("candidate_census") or []:
            if isinstance(crow, dict):
                if names:
                    stamped = dict(crow)
                    stamped["_term_names"] = list(names)
                    rows.append(stamped)
                else:
                    rows.append(crow)
    return rows


def _mech_filter_census_rows(rows, source: str) -> list:
    src = str(source or "all").strip().lower()
    out = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        if row.get("invalid"):
            continue
        if src == "pool" and not row.get("entered_pool"):
            continue
        out.append(row)
    return out


def _mech_census_rows_to_named(
    rows, names, key_mode: str = "family", const_mode: str = "one"
) -> list:
    mode = str(key_mode or "family").strip().lower()
    mapper = (
        _mech_census_skel_to_named_expr_span
        if str(const_mode or "one").strip().lower() == "span"
        else _mech_census_skel_to_named_expr
    )
    out = []
    seen = set()
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        if mode == "skeleton":
            key = row.get("skeleton_key")
            if key is None:
                key = row.get("family_key")
        else:
            key = row.get("family_key")
            if key is None:
                key = row.get("skeleton_key")
        named = mapper(key, names)
        if named and named not in seen:
            seen.add(named)
            out.append(named)
    return out


def _mech_census_stats(census_by_target: dict, source: str) -> tuple:
    n_rows = 0
    families = set()
    for rows in (census_by_target or {}).values():
        filtered = _mech_filter_census_rows(rows, source)
        n_rows += len(filtered)
        for row in filtered:
            fam = row.get("family_key")
            if fam is not None:
                families.add(fam)
    return n_rows, len(families)


def _mech_captured_for_audit(
    *,
    harvest: str,
    regex_captured: list,
    census_by_target: dict,
    pde_name: str,
    key_mode: str = "family",
    const_mode: str = "one",
) -> list:
    mode = str(harvest or "off").strip().lower()
    if mode in ("", "off"):
        return list(regex_captured)
    source = mode if mode in ("pool", "all") else "pool"
    out = []
    seen = set()
    decode_source = "fixed"
    n_rows = 0
    for target_key, rows in (census_by_target or {}).items():
        names = None
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            tn = row.get("_term_names")
            if tn:
                try:
                    names = [str(t) for t in list(tn) if str(t).strip()]
                except Exception:
                    names = None
                if names:
                    break
        if names:
            decode_source = "live"
        else:
            names = get_fixed_terms(pde_name, target_key)
        filtered = _mech_filter_census_rows(rows, source)
        n_rows += len(filtered)
        for named in _mech_census_rows_to_named(
            filtered, names, key_mode, const_mode=const_mode
        ):
            if named not in seen:
                seen.add(named)
                out.append(named)
    if mode in ("pool", "all"):
        print(
            f"[mech-census-decode] source={decode_source} n_rows={n_rows}",
            flush=True,
        )
    return out


_SR_EP_RE = re.compile(r"^Episode\s+(\d+)/")
_SR_FINAL_RE = re.compile(
    r"^FINAL SIMPLIFIED EXPRESSION:\s*(\S+)\s*=\s*(.+?)\s*$"
)


def _mech_census_seed_mode(args) -> str:
    mode = str(
        getattr(args, "mech_census_seed_mode", MECH_CENSUS_SEED_MODE_DEFAULT)
        or MECH_CENSUS_SEED_MODE_DEFAULT
    ).strip().lower()
    if mode not in MECH_CENSUS_SEED_MODE_CHOICES:
        mode = MECH_CENSUS_SEED_MODE_DEFAULT
    return mode


CENSUS_RECORDS_MERGE_CHOICES = ("off", "on")
PRUNE_ORDER_DEFAULT = "aic"
PRUNE_ORDER_CHOICES = ("aic", "complexity_degree", "complexity_cx")
PRUNE_DELTA_DEFAULT = 0.0
PRUNE_SWAP_ROUNDS_DEFAULT = 0
PRUNE_LOG_MULT_DEFAULT = 2.0
SWAP_TRIAL_CAP = 2000
MAX_TERMS_MENU_CHOICES = ("off", "on")
SR_COL_KEEP_CHOICES = ("off", "own_prefix")
PER_SET_HARVEST_CHOICES = ("off", "on")
REJECT_DEFAULT = "basic"
REJECT_CHOICES = ("basic", "contrib", "basic_null", "resid_null")
NULL_MARGIN_K_DEFAULT = 0.0
RESID_MARGIN_DEFAULT = 0.0
GROUP_CAP = 12
GROUP_WALL_S = 120.0
FLAT_MAX_DEG = 16
FLAT_EXPAND_LIMIT = 256
CHILD_TIMEOUT_S_DEFAULT = 0.0
GROUP_FALLBACK_DEFAULT = "always"
GROUP_FALLBACK_CHOICES = ("always", "on_reject")
HARVEST_UNIFY_DEFAULT = "off"
HARVEST_UNIFY_CHOICES = ("off", "on")
DUAL_POOL_DEFAULT = "off"
DUAL_POOL_CHOICES = (
    "off",
    "lowest",
    "stash_on_reject",
    "stash_first",
    "stash_once",
)
HARVEST_CHILD_THREADS_DEFAULT = 0
ISOLATE_ACCEPTED_STOP_DEFAULT = "off"
ISOLATE_ACCEPTED_STOP_CHOICES = ("off", "on")
CHILD_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _apply_max_terms(run_kwargs, fixed_terms, *, stem) -> dict:
    flag = "off"
    if flag not in MAX_TERMS_MENU_CHOICES:
        flag = "off"
    if fixed_terms and (
        stem in SOURCEFREE_MULTIVAR_STEMS or flag == "on"
    ):
        run_kwargs["max_terms"] = max(
            int(run_kwargs.get("max_terms", 7)), len(fixed_terms)
        )
    return run_kwargs


def _prune_kwargs(args) -> dict:
    order = str(
        getattr(args, "prune_order_b", PRUNE_ORDER_DEFAULT)
        or PRUNE_ORDER_DEFAULT
    ).strip().lower()
    if order not in PRUNE_ORDER_CHOICES:
        order = PRUNE_ORDER_DEFAULT
    try:
        delta = float(
            getattr(args, "prune_delta_b", PRUNE_DELTA_DEFAULT)
        )
    except (TypeError, ValueError):
        delta = float(PRUNE_DELTA_DEFAULT)
    try:
        rounds = int(
            getattr(
                args,
                "prune_swap_rounds_b",
                PRUNE_SWAP_ROUNDS_DEFAULT,
            )
        )
    except (TypeError, ValueError):
        rounds = int(PRUNE_SWAP_ROUNDS_DEFAULT)
    if rounds < 0:
        rounds = 0
    try:
        log_mult = float(
            getattr(
                args,
                "prune_log_mult_b",
                PRUNE_LOG_MULT_DEFAULT,
            )
        )
    except (TypeError, ValueError):
        log_mult = float(PRUNE_LOG_MULT_DEFAULT)
    return {
        "prune_order": order,
        "prune_delta": float(delta),
        "prune_swap_rounds": int(rounds),
        "prune_log_mult": float(log_mult),
    }


def _free_symbols(expr: str) -> set:
    import sympy as sp

    text = str(expr or "").strip()
    if not text:
        return set()
    try:
        return {str(sym) for sym in sp.sympify(text).free_symbols}
    except Exception:
        return set()


def _coerce_group_order(raw) -> str:
    m = str(raw or "alpha").strip().lower()
    if m not in ("alpha", "reward"):
        raise ValueError(
            "group_order_b must be alpha or reward, "
            f"got {raw!r}"
        )
    return m


def _load_reward_rows(path) -> list:
    text = str(path or "").strip()
    if not text:
        return []


def _reward_index(rows) -> dict:
    best = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        target = str(row.get("target") or "")
        raw_names = row.get("term_set")
        if not target or not isinstance(raw_names, (list, tuple)):
            continue
        names = tuple(sorted(str(name) for name in raw_names if str(name)))
        if not names:
            continue
        try:
            reward = float(row.get("reward"))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(reward):
            continue
        try:
            episode = int(row.get("episode"))
        except (TypeError, ValueError):
            episode = 10**9
        try:
            seq_id = int(row.get("seq_id"))
        except (TypeError, ValueError):
            seq_id = 10**9
        key = (target, names)
        cand = (reward, episode, seq_id)
        prev = best.get(key)
        if prev is None or cand[0] > prev[0] or (
            cand[0] == prev[0] and (cand[1], cand[2]) < (prev[1], prev[2])
        ):
            best[key] = cand
    return best


def _reward_sort_key(group, reward_index):
    alpha = tuple(str(name) for name in (group.get("term_names") or []))
    names = tuple(sorted(alpha))
    hit = reward_index.get((str(group.get("target") or ""), names))
    if hit is None:
        return (1, alpha)
    reward, episode, seq_id = hit
    return (0, -float(reward), int(episode), int(seq_id), alpha)


def _coerce_cap_borrow(raw) -> str:
    text = str(raw or "off").strip().lower()
    if text in ("other", "other_same", "same_merge"):
        return text
    return "off"


def _same_merge_records(own, borrowed, target) -> list:
    merged = []
    for rec in own or []:
        merged.append(dict(rec) if isinstance(rec, dict) else rec)
    want = str(target or "")
    for rec in borrowed or []:
        if not isinstance(rec, dict):
            continue
        if str(rec.get("target") or "") != want:
            continue
        merged.append(dict(rec))
    return merged


def _groups_b(
    census_by_target,
    finals,
    harvest: str,
    group_order: str = "alpha",
    reward_rows=None,
    cap_borrow: str = "off",
):
    mode = str(harvest or "pool").strip().lower()
    if mode not in ("pool", "all"):
        mode = "pool"
    grouped: dict = {}
    for target, rows in (census_by_target or {}).items():
        filtered = _mech_filter_census_rows(rows, mode)
        by_names: dict = {}
        for row in filtered:
            names = tuple(str(n) for n in (row.get("_term_names") or []) if str(n))
            if not names:
                return [], "NAMES_MISSING", []
            by_names.setdefault(names, []).append(row)
        target_groups = []
        for names, brows in by_names.items():
            named = _mech_census_rows_to_named(
                brows,
                list(names),
                key_mode="skeleton",
                const_mode="one",
            )
            records = [
                {
                    "target": target,
                    "expr": expr,
                    "source": "census",
                    "episode": None,
                }
                for expr in named
            ]
            target_groups.append(
                {
                    "target": str(target),
                    "term_names": list(names),
                    "records": records,
                    "reason": None,
                }
            )
        grouped[str(target)] = target_groups
    unmatched = []
    finals_by_target: dict = {}
    for rec in finals or []:
        if not isinstance(rec, dict):
            continue
        target = str(rec.get("target") or "")
        finals_by_target.setdefault(target, []).append(rec)
    for target, recs in finals_by_target.items():
        groups = grouped.setdefault(target, [])
        if not groups:
            grouped[target] = [
                {
                    "target": target,
                    "term_names": [],
                    "records": [dict(rec) for rec in recs],
                    "reason": None,
                }
            ]
            continue
        for rec in recs:
            symbols = _free_symbols(rec.get("expr"))
            hosts = [
                group
                for group in groups
                if symbols and symbols <= set(group["term_names"])
            ]
            if not hosts:
                unmatched.append(dict(rec))
                continue
            for group in hosts:
                group["records"].append(dict(rec))
    order = _coerce_group_order(group_order)
    cap = GROUP_CAP
    cap_mode = _coerce_cap_borrow(cap_borrow)
    reward_index = (
        _reward_index(reward_rows) if order == "reward" else {}
    )
    out = []
    for target in sorted(grouped):
        groups = list(grouped[target])
        if order == "reward":
            groups = sorted(
                groups,
                key=lambda group: _reward_sort_key(
                    group, reward_index
                ),
            )
        else:
            groups = sorted(
                groups, key=lambda group: tuple(group["term_names"])
            )
        for index, group in enumerate(groups):
            if order == "reward":
                alpha = tuple(
                    str(name) for name in (group.get("term_names") or [])
                )
                hit = reward_index.get(
                    (str(group.get("target") or ""), tuple(sorted(alpha)))
                )
                group["group_rank"] = int(index)
                group["group_reward"] = None if hit is None else float(hit[0])
                group["cap_bound"] = bool(index >= cap)
            if index >= cap:
                if cap_mode in ("other", "other_same", "same_merge"):
                    group["borrow_only_records"] = [
                        dict(rec) if isinstance(rec, dict) else rec
                        for rec in (group.get("records") or [])
                    ]
                group["reason"] = "cap"
                group["records"] = []
            out.append(group)
    return out, "ok", unmatched


def _stamp_score_reject(
    active,
    col_data,
    yv,
    ystd,
    state_names,
    y_coords,
    z_coords,
    expr_s,
    coef,
    mse,
    log_mult,
    reject_mode,
) -> dict:
    if reject_mode is None:
        return {}
    mode = str(reject_mode or "").strip().lower()
    if mode not in REJECT_CHOICES:
        mode = REJECT_DEFAULT
    reason = None
    score = None
    ln_mse = None
    k_disc = None
    blank = not active or not str(expr_s or "").strip() or coef is None
    if blank:
        reason = "empty"
    else:
        coef_a = np.asarray(coef, dtype=float)
        try:
            mse_f = float(mse)
        except (TypeError, ValueError):
            mse_f = float("nan")
        if (not np.all(np.isfinite(coef_a))) or (not np.isfinite(mse_f)):
            reason = "nonfinite"
        else:
            state_set = set(state_names)
            _coef, mse_fit, score = _fit_aic(
                list(active),
                col_data,
                yv,
                state_set,
                log_mult=float(log_mult),
            )
            k_disc = sum(
                0.5 if all(name in state_set for name, _exp in mn) else 1.0
                for mn in active
            )
            ln_mse = float(np.log(max(float(mse_fit), 1e-12)))
            rejected = tsn._multidim_one_term_rejected(
                expr_s,
                y_coords,
                z_coords,
                eval_context=None,
                mode="off",
            )
            if rejected:
                reason = "one_term"
    return {
        "select_score": score,
        "reject_reason": reason,
        "ln_mse": ln_mse,
        "k_disc": k_disc,
    }


def _choose(
    group_rows: list,
    reject_mode=None,
    null_margin_k: float = NULL_MARGIN_K_DEFAULT,
    resid_margin: float = RESID_MARGIN_DEFAULT,
) -> dict:
    rows = [dict(row) for row in (group_rows or []) if isinstance(row, dict)]
    mode = str(reject_mode or "").strip().lower()
    if mode == "resid_null":
        one_ln = []
        for row in rows:
            if str(row.get("reject_reason") or "") != "one_term":
                continue
            try:
                ln = float(row.get("ln_mse"))
            except (TypeError, ValueError):
                continue
            if np.isfinite(ln):
                one_ln.append(ln)
        if one_ln:
            floor = min(one_ln) - float(resid_margin or 0.0)
            for row in rows:
                if row.get("reject_reason"):
                    continue
                if not str(row.get("expression") or "").strip():
                    continue
                try:
                    ln = float(row.get("ln_mse"))
                except (TypeError, ValueError):
                    continue
                if np.isfinite(ln) and not (ln < floor):
                    row["reject_reason"] = "resid_null_worse"
    accepted = [
        row
        for row in rows
        if not row.get("reject_reason") and str(row.get("expression") or "").strip()
    ]

    def _key(row):
        return (
            float(row.get("select_score")),
            tuple(row.get("group_term_names") or []),
        )

    if accepted:
        chosen = dict(min(accepted, key=_key))
    else:
        chosen = dict(rows[0]) if rows else {
            "expression": None,
            "pass_005": False,
            "provenance_complete": False,
        }
        chosen["expression"] = None
        chosen["pass_005"] = False
        audit = chosen.get("audit_005_eval_only")
        if isinstance(audit, dict):
            audit = dict(audit)
            audit["pass_005"] = False
            chosen["audit_005_eval_only"] = audit
        chosen["group_term_names"] = None
    audit = chosen.get("audit_005_eval_only")
    if isinstance(audit, dict) and "pass_005" in audit:
        chosen["pass_005"] = bool(audit.get("pass_005"))
    chosen["groups"] = [
        {
            "term_names": (
                row.get("group_term_names")
                if row.get("group_term_names") is not None
                else row.get("term_names")
            ),
            "n_records": row.get("n_records"),
            "expression": row.get("expression"),
            "n_terms": row.get("n_terms"),
            "reject_reason": row.get("reject_reason"),
            "select_score": row.get("select_score"),
            "ln_mse": row.get("ln_mse"),
            "k_disc": row.get("k_disc"),
            "wall_s": row.get("wall_s"),
            "pass_005": row.get("pass_005"),
            "provenance_complete": row.get("provenance_complete"),
            "n_harvested": row.get("n_harvested"),
            "n_borrowed": row.get("n_borrowed"),
            "n_expand_bounded": row.get("n_expand_bounded"),
            "n_borrow_rejected_symbol": row.get("n_borrow_rejected_symbol"),
            "fhn_in_columns": row.get("fhn_in_columns"),
            "rss_mb": row.get("rss_mb"),
        }
        for row in rows
    ]
    for row, slim in zip(rows, chosen["groups"]):
        if "pool_c" in row:
            slim["pool_c"] = row.get("pool_c")
    return chosen


def _cap_harvest(harvested, prov):
    cap = int(MECH_MREFIT_MAX_COLS)
    monos = set(harvested or ())
    if len(monos) <= cap:
        return monos, prov, False
    ordered = sorted(
        monos,
        key=lambda m: (sum(int(e) for _, e in m), len(m), m),
    )
    kept = set(ordered[:cap])
    prov_k = prov
    if isinstance(prov, dict):
        prov_k = {m: prov[m] for m in kept if m in prov}
    return kept, prov_k, True


_SLIM_KEYS = (
    "target_key",
    "expression",
    "n_terms",
    "reject_reason",
    "select_score",
    "ln_mse",
    "k_disc",
    "pass_005",
    "provenance_complete",
)


def _slim_kept_row(item: dict) -> dict:
    kept = {key: item.get(key) for key in _SLIM_KEYS if key in item}
    audit = item.get("audit_005_eval_only")
    if isinstance(audit, dict):
        kept["audit_005_eval_only"] = {
            "pass_005": bool(audit.get("pass_005")),
            "max_rel_err": audit.get("max_rel_err"),
        }
    if "stlsq_drop_iter" in item:
        kept["stlsq_drop"] = item.get("stlsq_drop")
        kept["stlsq_drop_iter"] = item.get("stlsq_drop_iter")
    prov = item.get("term_provenance")
    if isinstance(prov, dict):
        slim_prov = {}
        for name, src in prov.items():
            if isinstance(src, dict):
                slim_prov[str(name)] = {
                    "expr": str(src.get("expr") or ""),
                    "borrowed_from": str(src.get("borrowed_from") or ""),
                    "source": src.get("source"),
                    "episode": src.get("episode"),
                    "parent": str(src.get("parent") or ""),
                }
            else:
                slim_prov[str(name)] = src
            if isinstance(src, dict) and "group_rank" in src:
                if isinstance(slim_prov.get(str(name)), dict):
                    slim_prov[str(name)]["group_rank"] = src.get("group_rank")
        kept["term_provenance"] = slim_prov
    if "harvested_monomials" in item:
        names = item.get("harvested_monomials") or []
        kept["harvested_monomials"] = [str(name) for name in names]
    if "n_same_merged" in item:
        kept["n_same_merged"] = int(item.get("n_same_merged") or 0)
    if "same_merge_prov" in item:
        kept["same_merge_prov"] = list(item.get("same_merge_prov") or [])
    for key in (
        "stlsq_readmit_candidates",
        "readmitted",
        "readmit_divisor_of",
        "readmit_wall_s",
    ):
        if key in item:
            kept[key] = item.get(key)
    return kept


def _release_audit_heap() -> None:
    import gc

    try:
        from sympy.core.cache import clear_cache

        clear_cache()
    except Exception:
        pass
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        return


def _uses_isolate(record_groups) -> bool:
    import os

    if not record_groups:
        return False
    return os.environ.get("GROUP_ISOLATE", "1").strip() != "0"


def _rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        return -1.0
    return -1.0


def _row_to_json(row) -> str:
    def conv(obj):
        if isinstance(obj, dict):
            return {str(key): conv(val) for key, val in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [conv(val) for val in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        if isinstance(obj, (str, int, float, bool)) or obj is None:
            return obj
        return str(obj)

    return json.dumps(conv(row))


def _coerce_borrow(raw) -> str:
    if str(raw or "off").strip().lower() == "sibling_all":
        return "sibling_all"
    return "off"


def _coerce_expand_bound(raw) -> str:
    if str(raw or "cap").strip().lower() == "off":
        return "off"
    return "cap"


_FHN_MONOS = ("u**3", "v**3", "u*v**2", "u**2*v")


def _stamp_slim(row: dict, item: dict) -> dict:
    harvested = item.get("harvested_monomials") or []
    if isinstance(harvested, (list, tuple, set)):
        names = {str(name) for name in harvested}
    else:
        names = set()
    row["n_harvested"] = item.get("n_harvested")
    row["n_borrowed"] = item.get("n_borrowed")
    row["n_expand_bounded"] = item.get("n_expand_bounded")
    row["n_borrow_rejected_symbol"] = item.get("n_borrow_rejected_symbol")
    row["fhn_in_columns"] = {
        key: key in names for key in _FHN_MONOS
    }
    return row


def _kwargs_for_group(audit_kwargs, group, by_target) -> dict:
    kw = dict(audit_kwargs or {})
    if _coerce_borrow(kw.get("per_set_borrow")) != "sibling_all":
        kw.pop("borrow_records", None)
        return kw
    target = str((group or {}).get("target") or "")
    cap_mode = _coerce_cap_borrow(kw.get("cap_borrow_b"))
    borrowed = []
    for other, items in (by_target or {}).items():
        same = str(other) == target
        if same and cap_mode not in ("other_same", "same_merge"):
            continue
        for item in items or []:
            if not isinstance(item, dict):
                continue
            if same:
                if item is group:
                    continue
                stash = list(item.get("borrow_only_records") or [])
                if cap_mode == "same_merge":
                    stamped = []
                    for rec in stash:
                        if isinstance(rec, dict):
                            copied = dict(rec)
                            if "group_rank" not in copied:
                                copied["group_rank"] = item.get("group_rank")
                            stamped.append(copied)
                        else:
                            stamped.append(rec)
                    borrowed.extend(stamped)
                else:
                    borrowed.extend(stash)
                continue
            borrowed.extend(list(item.get("records") or []))
            if cap_mode in ("other", "other_same", "same_merge"):
                borrowed.extend(list(item.get("borrow_only_records") or []))
    kw["borrow_records"] = borrowed
    return kw


def _sp_b():
    import sympy as sp

    return sp


def _coerce_flatten(raw) -> str:
    if str(raw or "off").strip().lower() == "deg16":
        return "deg16"
    return "off"


def _coerce_timeout(raw) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if value != value or value <= 0.0:
        return 0.0
    return value


def _num_c(expr):
    sp = _sp_b()
    if expr.is_Integer:
        return int(expr)


def _key_c(parts):
    merged = {}
    for name, exp in parts:
        if exp:
            merged[name] = merged.get(name, 0) + exp
    return tuple(sorted((name, exp) for name, exp in merged.items() if exp > 0))


def _deg_b(key):
    return sum(exp for _name, exp in key)


def _add_c(left, right):
    out = dict(left)
    for key, coeff in right.items():
        out[key] = out.get(key, 0) + coeff
        if out[key] == 0:
            del out[key]
    return out


def _mul(left, right):
    out = {}
    for ka, ca in left.items():
        da = _deg_b(ka)
        for kb, cb in right.items():
            if da + _deg_b(kb) > FLAT_MAX_DEG:
                continue
            key = _key_c(ka + kb)
            out[key] = out.get(key, 0) + (ca * cb)
            if out[key] == 0:
                del out[key]
    return out


def _pow(base, exp):
    if exp == 0:
        return {(): 1}
    if not base:
        return {}
    result = {(): 1}
    factor = base
    remaining = exp
    while remaining:
        if remaining & 1:
            result = _mul(result, factor)
        remaining >>= 1
        if remaining:
            factor = _mul(factor, factor)
    return result


def _poly_b(expr):
    sp = _sp_b()
    if expr is None:
        return {}
    if getattr(expr, "is_number", False):
        return {(): _num_c(expr)}
    if getattr(expr, "is_symbol", False):
        return {_key_c(((str(expr), 1),)): 1}
    func = expr.func
    if func is sp.Add:
        acc = {}
        for arg in expr.args:
            acc = _add_c(acc, _poly_b(arg))
        return acc
    if func is sp.Mul:
        acc = {(): 1}
        for arg in expr.args:
            acc = _mul(acc, _poly_b(arg))
            if not acc:
                return {}
        return acc
    if func is sp.Pow:
        base, exp = expr.args
        if getattr(exp, "is_integer", False) and 0 <= int(exp) <= 64:
            return _pow(_poly_b(base), int(exp))
        return {}
    return {}


def _zero_funcs(expr):
    sp = _sp_b()
    if getattr(expr, "is_Function", False):
        return sp.Integer(0)
    if expr.func is sp.Pow:
        base, exp = expr.args
        if not (getattr(exp, "is_integer", False) and int(exp) >= 0):
            return sp.Integer(0)
        return _zero_funcs(base) ** exp
    if expr.is_Atom:
        return expr
    return expr.func(*[_zero_funcs(arg) for arg in expr.args])


def _mono_str_b(key):
    bits = []
    for name, exp in key:
        bits.append(name if exp == 1 else f"{name}**{exp}")
    return "*".join(bits)


def _render(poly, keep_const):
    items = []
    for key, coeff in sorted(poly.items(), key=lambda kv: (_deg_b(kv[0]), kv[0])):
        if coeff == 0:
            continue
        if not key and not keep_const:
            continue
        if not key:
            items.append(str(coeff))
            continue
        base = _mono_str_b(key)
        if coeff == 1:
            items.append(base)
        elif coeff == -1:
            items.append(f"-({base})")
        else:
            items.append(f"({coeff})*({base})")
    return " + ".join(items)


def _term_count(node, depth=0):
    if node is None or depth > 128:
        return None
    if getattr(node, "is_Function", False):
        for arg in node.args:
            if _term_count(arg, depth + 1) is None:
                return None
        return 1
    if getattr(node, "is_Number", False) or getattr(node, "is_Symbol", False):
        return 1
    if getattr(node, "is_Add", False):
        total = 0
        for arg in node.args:
            part = _term_count(arg, depth + 1)
            if part is None:
                return None
            total += part
            if total > FLAT_EXPAND_LIMIT:
                return None
        return total
    if getattr(node, "is_Mul", False):
        total = 1
        for arg in node.args:
            part = _term_count(arg, depth + 1)
            if part is None:
                return None
            total *= part
            if total > FLAT_EXPAND_LIMIT:
                return None
        return total
    if getattr(node, "is_Pow", False):
        base, exp = node.as_base_exp()
        if not (getattr(exp, "is_Integer", False) and int(exp) >= 0):
            return _term_count(base, depth + 1)
        e = int(exp)
        if e <= 1:
            return _term_count(base, depth + 1)
        if getattr(base, "is_Symbol", False) or getattr(base, "is_Number", False):
            return 1
        nbase = _term_count(base, depth + 1)
        if nbase is None or nbase > FLAT_EXPAND_LIMIT:
            return None
        if nbase <= 1:
            return 1
        k = min(nbase - 1, e)
        nn = e + nbase - 1
        acc = 1
        for i in range(1, k + 1):
            acc = acc * (nn - k + i) // i
            if acc > FLAT_EXPAND_LIMIT:
                return None
        return acc
    return 1


def _funcs(expr, out):
    if getattr(expr, "is_Function", False):
        args = []
        for arg in expr.args:
            _funcs(arg, out)
            args.append(_render(_poly_b(_zero_funcs(arg)), True) or "0")
        out.append(f"{expr.func.__name__}({', '.join(args)})")
        return
    for arg in expr.args:
        _funcs(arg, out)


def _flat_text(text):
    sp = _sp_b()
    expr = sp.sympify(text)
    if _term_count(expr) is not None:
        return text, False, []
    poly = _poly_b(_zero_funcs(expr))
    funcs = []
    _funcs(expr, funcs)
    parts = []
    rendered = _render(poly, False)
    if rendered:
        parts.append(rendered)
    parts.extend(funcs)
    if not parts:
        return "0", True, list(funcs)
    return " + ".join(parts), True, list(funcs)


def _flatten_one_record(rec) -> tuple[int, int]:
    if not isinstance(rec, dict):
        return 0, 0
    text = str(rec.get("expr") or "").strip()
    if not text:
        return 0, 0
    try:
        flat, rewritten, funcs = _flat_text(text)
    except Exception:
        return 1, 0
    if not rewritten:
        return 1, 0
    if not str(rec.get("expr_original") or "").strip():
        rec["expr_original"] = text
    rec["expr"] = flat
    rec["rewritten"] = True
    rec["rewritten_func_terms"] = list(funcs)
    return 1, 1


def _flatten_groups(groups):
    n_rewrite = 0
    n_expr = 0
    for group in groups or []:
        if not isinstance(group, dict):
            continue
        bags = [group.get("records") or []]
        if "borrow_only_records" in group:
            bags.append(group.get("borrow_only_records") or [])
        for recs in bags:
            for rec in recs:
                n_one, n_rewritten = _flatten_one_record(rec)
                n_expr += n_one
                n_rewrite += n_rewritten
    return n_expr, n_rewrite


def _record_marks(record_exprs):
    original_by_expr = {}
    wrappers = set()
    for rec in record_exprs or []:
        if not isinstance(rec, dict):
            continue
        flat = str(rec.get("expr") or "").strip()
        original = str(rec.get("expr_original") or "").strip()
        if flat and original:
            original_by_expr[flat] = original
            original_by_expr[flat.replace(" ", "")] = original
        for token in rec.get("rewritten_func_terms") or []:
            text = str(token or "").strip()
            if not text:
                continue
            wrappers.add(text)
            wrappers.add(text.replace(" ", ""))
    return original_by_expr, wrappers


def _cite_original(text, original_by_expr) -> str:
    raw = str(text or "").strip()
    if not raw:
        return raw
    return original_by_expr.get(raw) or original_by_expr.get(raw.replace(" ", "")) or raw


def _wrapper_hit(atom, wrappers) -> bool:
    text = str(atom or "").strip()
    if not text or not wrappers:
        return False
    return text in wrappers or text.replace(" ", "") in wrappers


def _finish_provenance(row, record_exprs) -> dict:
    original_by_expr, wrappers = _record_marks(record_exprs)
    if not original_by_expr and not wrappers:
        return row
    prov = row.get("term_provenance")
    if isinstance(prov, dict):
        for key, src in prov.items():
            if isinstance(src, dict) and "expr" in src:
                src["expr"] = _cite_original(src.get("expr"), original_by_expr)
            if _wrapper_hit(key, wrappers):
                row["provenance_complete"] = False
    for atom in []:
        if _wrapper_hit(atom, wrappers):
            row["provenance_complete"] = False
    return row


def _stamp_counters(rows, n_rewrite, n_child_timeout) -> None:
    for row in rows or []:
        if isinstance(row, dict):
            row["n_rewrite"] = int(n_rewrite)
            row["n_child_timeout"] = int(n_child_timeout)
    print(
        f"n_rewrite={int(n_rewrite)} "
        f"n_child_timeout={int(n_child_timeout)}",
        flush=True,
    )


def _group_child(in_path: str, out_path: str) -> None:
    import os

    os.environ["GROUP_ISOLATE"] = "0"
    payload = json.loads(Path(in_path).read_text())
    n_threads = _coerce_child_threads(payload.get("harvest_child_threads"))
    if n_threads > 0:
        import torch

        torch.set_num_threads(n_threads)
    group = payload.get("group") or {}
    prepared = pickle.loads(Path(payload["prepared_path"]).read_bytes())
    target = str(group.get("target") or "")
    names = list(group.get("term_names") or [])
    t0 = time.perf_counter()
    sub = mech_multinomial_refit_audit(
        **(payload.get("audit_kwargs") or {}),
        sr_episode_records=list(group.get("records") or []),
        record_groups=None,
        reject_b=payload.get("reject_b"),
        _prepared=prepared,
    )
    wall = float(time.perf_counter() - t0)
    del prepared
    row = None
    for item in sub or []:
        if str(item.get("target_key") or "") == target:
            row = _slim_kept_row(item)
            _stamp_slim(row, item)
            break
    del sub
    _release_audit_heap()
    if row is None:
        row = {
            "target_key": target,
            "expression": None,
            "reject_reason": "empty",
            "select_score": None,
            "pass_005": False,
            "provenance_complete": False,
        }
    row["group_term_names"] = names
    row["n_records"] = len(group.get("records") or [])
    row["wall_s"] = wall
    row["child_pid"] = os.getpid()
    row["rss_mb"] = _rss_mb()
    if wall > GROUP_WALL_S:
        row["reject_reason"] = "wall"
        row["expression"] = None
        row["pass_005"] = False
    if n_threads > 0:
        obs = _child_thread_obs()
        row["child_omp"] = obs["omp_num_threads"]
        row["child_torch_threads"] = obs["torch_num_threads"]
    Path(out_path).write_text(_row_to_json(row))


def _spawn_payload(
    payload: dict, timeout_s: float = 0, child_threads: int = 0
) -> dict:
    import os
    import subprocess
    import tempfile

    group = payload.get("group") or {}
    target = str(group.get("target") or "")
    n_threads = _coerce_child_threads(child_threads)
    body = dict(payload or {})
    env = os.environ.copy()
    env["GROUP_ISOLATE"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    body.pop("harvest_child_threads", None)
    timeout = _coerce_timeout(timeout_s)
    with tempfile.TemporaryDirectory(prefix="group_") as td:
        in_path = str(Path(td) / "in.json")
        out_path = str(Path(td) / "out.json")
        Path(in_path).write_text(_row_to_json(body))
        run_kwargs = {
            "cwd": os.getcwd(),
            "env": env,
            "check": False,
        }
        if timeout > 0.0:
            run_kwargs["timeout"] = timeout
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-c",
                    "import sys; from reinsympde.pipeline import "
                    "_group_child; "
                    "_group_child(sys.argv[1], sys.argv[2])",
                    in_path,
                    out_path,
                ],
                **run_kwargs,
            )
        except subprocess.TimeoutExpired:
            return {
                "target_key": target,
                "expression": None,
                "reject_reason": "wall",
                "select_score": None,
                "pass_005": False,
                "provenance_complete": False,
                "group_term_names": list(group.get("term_names") or []),
                "n_records": len(group.get("records") or []),
                "child_timeout": True,
                "wall_s": timeout,
            }
        if proc.returncode != 0 or not Path(out_path).is_file():
            if payload.get("probe") == "alloc":
                return {
                    "probe": True,
                    "ok": False,
                    "exit_code": int(proc.returncode),
                    "pid": None,
                }
            return {
                "target_key": target,
                "expression": None,
                "reject_reason": "child_exit",
                "select_score": None,
                "pass_005": False,
                "provenance_complete": False,
                "group_term_names": list(group.get("term_names") or []),
                "n_records": len(group.get("records") or []),
                "exit_code": int(proc.returncode),
            }
        return json.loads(Path(out_path).read_text())


def _fit_groups_isolated(
    record_groups,
    *,
    prepared,
    reject_b,
    audit_kwargs,
    null_margin_k_b: float = NULL_MARGIN_K_DEFAULT,
    resid_margin_b: float = RESID_MARGIN_DEFAULT,
    child_timeout_s: float = CHILD_TIMEOUT_S_DEFAULT,
    n_rewrite_b: int = 0,
    harvest_child_threads: int = HARVEST_CHILD_THREADS_DEFAULT,
    isolate_accepted_stop: str = ISOLATE_ACCEPTED_STOP_DEFAULT,
) -> list:
    import tempfile

    by_target = {str(tk): [] for tk in MULTIVAR_TARGETS}
    for group in record_groups or []:
        if not isinstance(group, dict):
            continue
        target = str(group.get("target") or "")
        if target in by_target:
            by_target[target].append(group)
    rows = []
    with tempfile.TemporaryDirectory(prefix="prep_") as td:
        prep_path = str(Path(td) / "prepared.pkl")
        Path(prep_path).write_bytes(
            pickle.dumps(prepared, protocol=pickle.HIGHEST_PROTOCOL)
        )
        prep_mb = round(Path(prep_path).stat().st_size / 1e6, 2)
        n_groups = sum(len(items) for items in by_target.values())
        print(
            f"group_isolate n_groups={n_groups} "
            f"prepared_mb={prep_mb}",
            flush=True,
        )
        n_child_timeout = 0
        timeout_s = _coerce_timeout(child_timeout_s)
        child_threads = _coerce_child_threads(harvest_child_threads)
        effective, gate_reason = _dual_pool_gate(
            "off",
            "off",
            (audit_kwargs or {}).get("per_set_borrow"),
            (audit_kwargs or {}).get("cap_borrow_b"),
        )
        for target in _targets_to_fit(None):
            fitted = []
            tally = {"saw_stash": False, "saw_uncapped": False}

            def _spawn(group, pool_kwargs, child_threads=child_threads):
                nonlocal n_child_timeout
                spawned = _spawn_payload(
                    {
                        "group": group,
                        "reject_b": reject_b,
                        "null_margin_k_b": null_margin_k_b,
                        "resid_margin_b": resid_margin_b,
                        "audit_kwargs": pool_kwargs,
                        "prepared_path": prep_path,
                    },
                    timeout_s=timeout_s,
                    child_threads=child_threads,
                )
                if spawned.get("child_timeout"):
                    n_child_timeout += 1
                return spawned

            fitted = _fit_pool_groups(
                by_target[str(target)],
                target=target,
                fit_configured=lambda group: _spawn(
                    group,
                    _kwargs_for_group(
                        audit_kwargs, group, by_target
                    ),
                ),
                fit_own=lambda group: _spawn(
                    group,
                    _kwargs_for_pool(
                        audit_kwargs, group, by_target, "own"
                    ),
                ),
                fit_stash=lambda group: _spawn(
                    group,
                    _kwargs_for_pool(
                        audit_kwargs, group, by_target, "stash"
                    ),
                ),
                reject_mode=reject_b,
                null_margin_k=null_margin_k_b,
                resid_margin=resid_margin_b,
                tally=tally,
                isolate_accepted_stop=isolate_accepted_stop,
            )
            chosen = _choose(
                fitted,
                reject_mode=reject_b,
                null_margin_k=null_margin_k_b,
                resid_margin=resid_margin_b,
            )
            chosen["target_key"] = target
            _stamp_dual_choice(chosen, "off", effective, gate_reason, tally)
            rows.append(chosen)
        _stamp_counters(rows, n_rewrite_b, n_child_timeout)
    return rows


def _fit_groups(
    record_groups,
    *,
    prepared,
    reject_b,
    audit_kwargs,
    null_margin_k_b: float = NULL_MARGIN_K_DEFAULT,
    resid_margin_b: float = RESID_MARGIN_DEFAULT,
    child_timeout_s: float = CHILD_TIMEOUT_S_DEFAULT,
    n_rewrite_b: int = 0,
    fit_targets_b=None,
    dual_pool_b: str = DUAL_POOL_DEFAULT,
    harvest_unify: str = HARVEST_UNIFY_DEFAULT,
    harvest_child_threads: int = HARVEST_CHILD_THREADS_DEFAULT,
    isolate_accepted_stop: str = ISOLATE_ACCEPTED_STOP_DEFAULT,
) -> list:
    if _uses_isolate(record_groups):
        return _fit_groups_isolated(
            record_groups,
            prepared=prepared,
            reject_b=reject_b,
            audit_kwargs=audit_kwargs,
            null_margin_k_b=null_margin_k_b,
            resid_margin_b=resid_margin_b,
            child_timeout_s=child_timeout_s,
            n_rewrite_b=n_rewrite_b,
            harvest_child_threads=harvest_child_threads,
            isolate_accepted_stop=isolate_accepted_stop,
        )


def _census_merge_records(census_by_target, harvest: str) -> tuple:
    mode = str(harvest or "off").strip().lower()
    if mode not in ("pool", "all"):
        return [], "off"
    records = []
    for target, rows in (census_by_target or {}).items():
        filtered = _mech_filter_census_rows(rows, mode)
        by_names: dict = {}
        for row in filtered:
            names = tuple(str(n) for n in (row.get("_term_names") or []) if str(n))
            if not names:
                return [], "NAMES_MISSING"
            by_names.setdefault(names, []).append(row)
        for names, brows in by_names.items():
            named = _mech_census_rows_to_named(
                brows,
                list(names),
                key_mode="skeleton",
                const_mode="one",
            )
            for expr in named:
                records.append(
                    {
                        "target": target,
                        "expr": expr,
                        "source": "census",
                        "episode": None,
                    }
                )
    return records, "ok"


def _seed_records(args, finals, census_by_target, harvest: str):
    flag = str(getattr(args, "census_records_merge", "off") or "off").strip().lower()
    if flag != "on":
        return finals
    extra, status = _census_merge_records(census_by_target, harvest)
    if status == "NAMES_MISSING":
        print("[census-records-merge] NAMES_MISSING", flush=True)
        extra = []
    else:
        print(
            f"[census-records-merge] n_appended={len(extra)}",
            flush=True,
        )
    return list(finals or []) + list(extra)


def _mech_live_seed_kwargs(args, records) -> dict:
    if _mech_census_seed_mode(args) != "sr_only":
        return {
            "seed_mode": "all_atoms" if getattr(args, "full_rl", False) else "fixed_terms",
            "harvest_cross_target": _coerce_mech_harvest_cross_target(
                getattr(args, "mech_harvest_cross_target", "off")
            ),
        }
    support = getattr(
        args,
        "mech_sr_min_episode_support",
        MECH_SR_MIN_EPISODE_SUPPORT_DEFAULT,
    )
    try:
        support_i = int(support)
    except (TypeError, ValueError):
        support_i = MECH_SR_MIN_EPISODE_SUPPORT_DEFAULT
    recurse_flag = str(
        getattr(
            args,
            "mech_sr_harvest_recurse",
            MECH_SR_HARVEST_RECURSE_DEFAULT,
        )
        or MECH_SR_HARVEST_RECURSE_DEFAULT
    ).strip().lower()
    if recurse_flag not in MECH_SR_HARVEST_RECURSE_CHOICES:
        recurse_flag = MECH_SR_HARVEST_RECURSE_DEFAULT
    return {
        "seed_mode": "sr_only",
        "sr_episode_records": list(records or []),
        "min_episode_support": support_i,
        "harvest_recurse": recurse_flag == "recurse",
        "harvest_cross_target": _coerce_mech_harvest_cross_target(
            getattr(args, "mech_harvest_cross_target", "off")
        ),
    }


def _mech_parse_sr_final_records(text: str, job_target: str | None) -> list:
    records = []
    episode = None
    for line in str(text or "").splitlines():
        raw = line.strip()
        ep_m = _SR_EP_RE.match(raw)
        if ep_m:
            episode = int(ep_m.group(1))
            continue
        fin_m = _SR_FINAL_RE.match(raw)
        if not fin_m or episode is None:
            continue
        records.append(
            {
                "episode": episode,
                "target": fin_m.group(1),
                "expr": fin_m.group(2).strip(),
                "source": "final",
                "job": job_target,
            }
        )
    return records


def _mech_attach_sr_only_selected_provenance(
    row: dict,
    *,
    seed_mode: str,
    allowed_names: list,
    structure_captured: list | None,
    record_exprs: list | None,
    finder_expr: str | None,
) -> dict:
    if str(seed_mode or "") != "sr_only":
        return row
    if row.get("row_status") == "miss_empty_records":
        return row
    src = row.get("selected_source")
    if src in (None, "harvest") or row.get("structure_skipped"):
        return _finish_provenance(row, record_exprs)


def _mech_stamp_sr_only_refit(
    row: dict,
    *,
    seed_mode: str,
    allowed_names: list,
    structure_captured: list | None,
    record_exprs: list | None,
    finder_expr: str | None,
    refit_s: float,
) -> dict:
    if str(seed_mode or "") != "sr_only":
        return row
    row["structure_refit_s"] = float(refit_s)
    row["n_records"] = len(list(record_exprs or []))
    return _mech_attach_sr_only_selected_provenance(
        row,
        seed_mode=seed_mode,
        allowed_names=allowed_names,
        structure_captured=structure_captured,
        record_exprs=record_exprs,
        finder_expr=finder_expr,
    )


@contextmanager
def mech_candidate_capture(
    store: list,
    enabled: bool,
    census_store: list | None = None,
    census_source: str = "off",
    sr_record_store: list | None = None,
    job_target: str | None = None,
) -> Iterator[None]:
    if not enabled:
        yield
        return
    import reinsympde.term_selection as tsn

    orig = tsn._cascade_announce

    def _wrap(text, log_append=None):
        try:
            s = str(text)
            for rx in _MECH_CAND_PATTERNS:
                m = rx.search(s)
                if m:
                    expr = m.group("e").strip()
                    store.append(expr)
                    tsn._EXPRS.append(expr)
                    break
        except Exception:
            pass
        return orig(text, log_append=log_append)

    tsn._cascade_announce = _wrap
    src = str(census_source or "off").strip().lower()
    census_tee = src in ("pool", "all") and census_store is not None
    tee_on = census_tee or sr_record_store is not None
    orig_stdout = sys.stdout
    buf_parts: list = []

    class _Tee:
        def write(self, data):
            orig_stdout.write(data)
            buf_parts.append(data)
            return len(data) if data is not None else 0

        def flush(self):
            orig_stdout.flush()

        def __getattr__(self, name):
            return getattr(orig_stdout, name)

    try:
        if tee_on:
            sys.stdout = _Tee()
        yield
    finally:
        tsn._cascade_announce = orig
        if tee_on:
            sys.stdout = orig_stdout
            text = "".join(str(part) for part in buf_parts)
            if census_store is not None:
                for line in text.splitlines():
                    if _SR_DIVERSITY_BOOST_DIAG_PREFIX in line:
                        census_store.extend(
                            _mech_parse_sr_diversity_boost_diag_line(line)
                        )
            if sr_record_store is not None:
                finals = _mech_parse_sr_final_records(text, job_target)
                sr_record_store.extend(finals)
                for rec in finals:
                    expr = rec.get("expr")
                    if expr:
                        tsn._EXPRS.append(str(expr))


def _mech_harvest_monomials(
    expr_strs: list,
    allowed_names: list,
    *,
    bound_stats: dict | None = None,
) -> set:
    import sympy as sp

    syms = {name: sp.Symbol(name) for name in allowed_names}
    locals_map = dict(syms)
    locals_map["inv"] = lambda a: 1 / a
    allowed = set(syms.values())
    out: set = set()
    n_bounded = 0

    def _visit(ex, depth=0):
        nonlocal n_bounded
        if depth > 6:
            return
        try:
            if tsn._guard_site(ex, "harvest_visit", text=str(ex)):
                return
            ex = sp.expand(ex)
        except Exception:
            return
        terms = ex.as_ordered_terms() if ex.is_Add else [ex]
        for t in terms:
            _coeff, mono = t.as_coeff_Mul()
            if mono.is_number:
                continue
            powers = mono.as_powers_dict()
            expo = {}
            ok = True
            for base, p in powers.items():
                if (
                    base.is_Symbol
                    and base in allowed
                    and getattr(p, "is_Integer", False)
                    and int(p) >= 1
                ):
                    expo[str(base)] = int(p)
                else:
                    ok = False
                    break
            if ok and expo:
                out.add(tuple(sorted(expo.items())))

    for s in expr_strs:
        try:
            _visit(sp.sympify(s, locals=locals_map))
        except Exception:
            continue
    if bound_stats is not None:
        bound_stats["n_expand_bounded"] = int(
            bound_stats.get("n_expand_bounded") or 0
        ) + int(n_bounded)
    return out


def _mech_divisor_closure(
    monos: set,
    max_cols: int = MECH_MREFIT_MAX_COLS,
    *,
    stats: dict | None = None,
) -> list:
    import itertools

    closed: set = set()
    n_exp_clamped = 0
    for mono in monos:
        for _, raw_exp in mono:
            if int(raw_exp) > int(MECH_MREFIT_MAX_EXP):
                n_exp_clamped += 1
        keys = [k for k, _ in mono]
        exps = [min(int(e), MECH_MREFIT_MAX_EXP) for _, e in mono]
        for combo in itertools.product(*[range(0, e + 1) for e in exps]):
            if sum(combo) == 0:
                continue
            closed.add(
                tuple(
                    (k, c) for k, c in zip(keys, combo) if c > 0
                )
            )
    ordered = sorted(
        closed, key=lambda m: (sum(e for _, e in m), len(m), m)
    )
    if stats is not None:
        stats["n_before"] = len(ordered)
        stats["truncated"] = len(ordered) > int(max_cols)
        stats["n_exp_clamped"] = n_exp_clamped
    return ordered[:max_cols]


def _mech_resolve_seed_monos(
    seed_mode: str,
    allowed_names: list,
    fixed_terms: list,
    added_state_monos: set,
) -> set:
    mode = str(seed_mode or "fixed_terms").strip().lower()
    if mode == "sr_only":
        return set()
    return {((str(tname), 1),) for tname in fixed_terms}


def _mech_mono_divides(child: tuple, parent: tuple) -> bool:
    parent_map = {str(name): int(exp) for name, exp in parent}
    if not child:
        return False
    for name, exp in child:
        if int(parent_map.get(str(name), 0)) < int(exp):
            return False
    return True


def _mech_column_provenance(col: tuple, harvested: set, prov_by_mono: dict):
    if col in prov_by_mono:
        parent = col
    src = prov_by_mono.get(parent)
    if not src:
        return None
    out = dict(src)
    out["parent"] = _mech_mono_str(parent)
    return out


def _mech_harvest_from_sr_records(
    records: list, allowed_names: list, *, min_episode_support: int, stats: dict | None = None
) -> tuple:
    episodes: dict = {}
    final_exemplar: dict = {}
    census_exemplar: dict = {}
    floor = int(min_episode_support)
    over_cap: set = set()
    shadow_episodes: dict = {}
    shadow_final: dict = {}
    shadow_census: dict = {}
    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        expr = str(rec.get("expr") or "").strip()
        if not expr:
            continue
        source = str(rec.get("source") or "final").strip().lower()
        bound_one: dict = {}
        monos = _mech_harvest_monomials(
            [expr],
            allowed_names,
            bound_stats=bound_one,
        )
        if stats is not None and bound_one.get("n_expand_bounded"):
            stats["n_expand_bounded"] = int(stats.get("n_expand_bounded") or 0) + int(
                bound_one["n_expand_bounded"]
            )
        deg_cap = None
        for mono in monos:
            over = (
                deg_cap is not None
                and sum(int(exp) for _, exp in mono) > deg_cap
            )
            if source == "census":
                census_exemplar.setdefault(mono, expr)
                continue
            try:
                ep_i = int(rec.get("episode"))
            except (TypeError, ValueError):
                ep_i = None
            if ep_i is not None:
                episodes.setdefault(mono, set()).add(ep_i)
            prev = final_exemplar.get(mono)
            if prev is None or (
                ep_i is not None and (prev[0] is None or ep_i < prev[0])
            ):
                final_exemplar[mono] = (ep_i, expr)
    kept: set = set()
    prov: dict = {}
    seen = set(episodes) | set(final_exemplar) | set(census_exemplar)
    for mono in seen:
        n_ep = len(episodes.get(mono, ()))
        has_final = mono in final_exemplar
        has_census = mono in census_exemplar
        if not (has_final and n_ep >= floor) and not has_census:
            continue
        kept.add(mono)
        if has_final:
            ep_i, expr = final_exemplar[mono]
            prov[mono] = {
                "episode": ep_i,
                "expr": expr,
                "source": "final",
                "n_episodes": n_ep,
            }
        else:
            prov[mono] = {
                "episode": None,
                "expr": census_exemplar[mono],
                "source": "census",
                "n_episodes": n_ep,
            }
    n_post = 0
    for mono in over_cap:
        n_ep = len(shadow_episodes.get(mono, ()))
        has_final = mono in shadow_final
        has_census = mono in shadow_census
        if (has_final and n_ep >= floor) or has_census:
            n_post += 1
    if stats is not None:
        stats["n_mono_dropped_pre_floor"] = len(over_cap)
        stats["n_mono_dropped_post_floor"] = n_post
    return kept, prov


def _coerce_mech_harvest_cross_target(raw) -> str:
    s = str(raw or "off").strip().lower()
    if s not in MECH_HARVEST_CROSS_TARGET_CHOICES:
        return "off"
    return s


def _mech_apply_cross_target_share(
    pass_a: dict,
    *,
    mode: str,
    n_state_gate: bool,
    state_names: list,
) -> None:
    mode_s = _coerce_mech_harvest_cross_target(mode)
    for bundle in pass_a.values():
        if not isinstance(bundle, dict):
            continue
        bundle["borrowed"] = []
        bundle["n_borrow_rejected_symbol"] = 0
        bundle["borrow_reject"] = []
    if mode_s == "off" or not bool(n_state_gate):
        return
    state_set = {str(name) for name in state_names}
    own: dict = {}
    own_names: dict = {}
    own_prov: dict = {}
    for key, bundle in pass_a.items():
        if not isinstance(bundle, dict) or bundle.get("empty"):
            continue
        harvested = set(bundle.get("harvested") or ())
        own[key] = harvested
        names: set = set()
        for mono in harvested:
            for name, exp in mono:
                if int(exp) > 0:
                    names.add(str(name))
        own_names[key] = names
        own_prov[key] = dict(bundle.get("prov") or {})
    for key, bundle in pass_a.items():
        if not isinstance(bundle, dict) or bundle.get("empty"):
            continue
        borrowed: list = []
        rejected = 0
        reject_rows: list = []
        for sib_key, sib_set in own.items():
            if sib_key == key:
                continue
            ordered = sorted(
                sib_set, key=lambda mm: (sum(int(e) for _, e in mm), mm)
            )
            for mono in ordered:
                if mono in own[key] or mono in bundle["harvested"]:
                    continue
                factors = {
                    str(name) for name, exp in mono if int(exp) > 0
                }
                degree = sum(int(exp) for _, exp in mono)
                is_deg1 = degree == 1 and len(factors) == 1
                if mode_s == "union_grow" and is_deg1:
                    passed_factors = bool(factors)
                else:
                    passed_factors = bool(factors) and factors <= own_names[key]
                ok = passed_factors
                if ok and mode_s == "union_state" and not factors <= state_set:
                    ok = False
                if not ok:
                    rejected += 1
                    if (
                        passed_factors
                        and mode_s == "union_state"
                        and not factors <= state_set
                    ):
                        reason = "not_state"
                    else:
                        reason = "not_in_own_names"
                    reject_rows.append(
                        {
                            "mono": _mech_mono_str(mono),
                            "sibling": str(sib_key),
                            "reason": reason,
                        }
                    )
                    continue
                src = own_prov[sib_key].get(mono)
                if not src:
                    rejected += 1
                    reject_rows.append(
                        {
                            "mono": _mech_mono_str(mono),
                            "sibling": str(sib_key),
                            "reason": "no_prov",
                        }
                    )
                    continue
                copied = dict(src)
                copied["borrowed_from"] = str(sib_key)
                bundle["harvested"].add(mono)
                bundle["prov"][mono] = copied
                borrowed.append(_mech_mono_str(mono))
                if mode_s == "union_grow":
                    own_names[key].update(factors)
        bundle["borrowed"] = borrowed
        bundle["n_borrow_rejected_symbol"] = rejected
        bundle["borrow_reject"] = reject_rows


def _mech_sr_only_row_fields(
    *,
    seed_mode: str,
    active: list,
    harvested: set,
    prov_by_mono: dict,
    closure_stats: dict | None,
    input_exprs: set,
    harvested_list: list,
    drop_stats: dict | None = None,
    sibling_exprs_by_target: dict | None = None,
) -> dict:
    if str(seed_mode or "") != "sr_only":
        return {}
    stats = closure_stats or {}
    term_provenance = {}
    complete = True
    sib_map = sibling_exprs_by_target or {}
    for mn in active:
        prov = _mech_column_provenance(mn, harvested, prov_by_mono)
        expr = "" if prov is None else str(prov.get("expr") or "")
        borrowed_from = (
            "" if prov is None else str(prov.get("borrowed_from") or "")
        )
        if prov is None:
            complete = False
            continue
        if expr not in input_exprs:
            complete = False
            continue
        term_provenance[_mech_mono_str(mn)] = prov
    if not active:
        complete = True
    return {
        "seed_mode": "sr_only",
        "n_harvested": len(harvested),
        "closure_truncated": bool(stats.get("truncated", False)),
        "n_closure_before_cap": int(stats.get("n_before", 0)),
        "provenance_complete": bool(complete),
        "provenance_vacuous": not bool(active),
        "term_provenance": term_provenance,
        "harvested_monomials": list(harvested_list),
        "n_mono_dropped_pre_floor": int(
            (drop_stats or {}).get("n_mono_dropped_pre_floor", 0)
        ),
        "n_mono_dropped_post_floor": int(
            (drop_stats or {}).get("n_mono_dropped_post_floor", 0)
        ),
        "n_exp_clamped": int(stats.get("n_exp_clamped", 0)),
    }


def _mech_mono_str(mono: tuple) -> str:
    parts = [
        (name if e == 1 else f"{name}**{e}") for name, e in mono
    ]
    return "*".join(parts)


def _mech_structure_locals(allowed_names: list):
    import sympy as sp

    locals_map = {name: sp.Symbol(name) for name in allowed_names}
    locals_map.update(
        {
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "exp": sp.exp,
            "Abs": sp.Abs,
            "abs": sp.Abs,
            "inv": lambda a: 1 / a,
        }
    )
    return locals_map


def _mech_structure_atom_key(atom) -> str:
    import sympy as sp

    if tsn._guard_site(atom, "atom_key", text=str(atom)):
        return sp.srepr(atom)
    return sp.srepr(sp.expand(atom))


def _mech_structure_atom_complexity(atom) -> tuple:
    import sympy as sp

    try:
        n_fn = len(atom.atoms(sp.Function))
        n_pow = len(atom.atoms(sp.Pow))
        n_sym = len(atom.free_symbols)
        n_ops = sp.count_ops(atom)
    except Exception:
        return (99, 99, 99, 99)
    return (int(n_ops), int(n_fn) + int(n_pow), int(n_sym), len(str(atom)))


def _mech_structure_col_k(atom, state_set: set, k_unary: float) -> float:
    import sympy as sp

    has_fn = bool(atom.atoms(sp.Function))
    pows = list(atom.atoms(sp.Pow))
    if atom.is_Pow:
        pows.append(atom)
    has_neg_pow = False
    for p in pows:
        try:
            if p.is_Pow and p.exp.is_number and float(p.exp) < 0:
                has_neg_pow = True
                break
        except Exception:
            continue
    if has_fn or has_neg_pow:
        return float(k_unary)
    syms = {str(s) for s in atom.free_symbols}
    if syms and syms <= set(state_set) and not has_fn:
        return 0.5
    return 1.0


def _mech_candidate_has_unary(
    cand: dict,
    allowed_names: list | None = None,
    admit_pos_frac_pow: bool = False,
) -> bool:
    import sympy as sp

    names = [str(n) for n in (allowed_names or []) if n]
    if not names:
        names = ["u", "v", "ux", "uy", "uxx", "uyy", "uxxx", "uxxxx"]
    locals_map = _mech_structure_locals(names)
    pieces = []
    if cand.get("expression"):
        pieces.append(str(cand["expression"]))
    for item in cand.get("basis") or []:
        pieces.append(str(item))
    for s in pieces:
        try:
            ex = sp.sympify(s, locals=locals_map)
        except Exception:
            sl = str(s).lower()
            if any(tok in sl for tok in ("sin", "cos", "tan", "exp", "inv")):
                return True
            continue
        if ex.atoms(sp.Function):
            return True
        pows = list(ex.atoms(sp.Pow))
        if ex.is_Pow:
            pows.append(ex)
        for p in pows:
            try:
                if not (p.is_Pow and p.exp.is_number):
                    continue
                if float(p.exp) < 0:
                    return True
                if (
                    admit_pos_frac_pow
                    and float(p.exp) > 0
                    and not bool(p.exp.is_integer)
                ):
                    return True
            except Exception:
                continue
    return False


def _mech_captured_has_unary(captured: list, allowed_names: list) -> bool:
    for s in captured or []:
        if _mech_candidate_has_unary({"expression": s}, allowed_names, admit_pos_frac_pow=False):
            return True
    return False


def _mech_atoms_have_unary(
    atoms: list,
    allowed_names: list | None = None,
    admit_pos_frac_pow: bool = False,
) -> bool:
    return _mech_candidate_has_unary(
        {"basis": [str(a) for a in (atoms or []) if a is not None]},
        allowed_names,
        admit_pos_frac_pow=admit_pos_frac_pow,
    )


def _mech_select_structure_candidate(
    candidates: list,
    score_key: str,
    allowed_names: list | None = None,
    unary_rel_factor: float = MECH_SR_STRUCTURE_UNARY_REL_FACTOR,
):
    if not candidates:
        return None

    def _rel(c):
        val = c.get("rel_rmse")
        if val is None:
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    def _score(c):
        val = c.get(score_key)
        ntm = c.get("n_terms")
        src = c.get("source")
        has_u = _mech_candidate_has_unary(c, allowed_names, admit_pos_frac_pow=False)
        return (
            float("inf") if val is None else float(val),
            float("inf") if ntm is None else int(ntm),
            0 if (src in ("structure", "sr") and has_u) else (1 if src == "harvest" else 2),
        )

    harvest_c = next((c for c in candidates if c.get("source") == "harvest"), None)
    h_rel = _rel(harvest_c) if harvest_c else None
    factor = float(unary_rel_factor)

    def _unary_residual_ok(c):
        if c.get("source") not in ("structure", "sr"):
            return False
        if not _mech_candidate_has_unary(c, allowed_names, admit_pos_frac_pow=False):
            return False
        s_rel = _rel(c)
        if s_rel is None:
            return False
        if h_rel is None:
            return True
        return s_rel <= h_rel * factor + 1e-15

    unary_ok = [c for c in candidates if _unary_residual_ok(c)]
    if unary_ok:
        return min(unary_ok, key=_score)
    return harvest_c


_MECH_PLACEHOLDER_RE = re.compile(r"^_c\d+$")
_MECH_PLACEHOLDER_SCAN_RE = re.compile(r"_c\d+")


def _mech_is_placeholder_symbol(sym) -> bool:
    return bool(
        getattr(sym, "is_Symbol", False) and _MECH_PLACEHOLDER_RE.match(str(sym))
    )


def _mech_collect_placeholders(expr) -> list:
    try:
        return [s for s in expr.free_symbols if _mech_is_placeholder_symbol(s)]
    except Exception:
        return []


def _mech_placeholder_only(expr) -> bool:
    if expr is None:
        return False
    if getattr(expr, "is_number", False):
        return True
    try:
        free = expr.free_symbols
    except Exception:
        return False
    if not free:
        return bool(getattr(expr, "is_number", False))
    return all(_mech_is_placeholder_symbol(s) for s in free)


def _mech_split_placeholder_coeff(term):
    import sympy as sp

    if _mech_placeholder_only(term):
        return term, None
    _coeff, mono = term.as_coeff_Mul()
    if mono.is_number or _mech_placeholder_only(mono):
        return term, None
    if mono.is_Mul:
        rest = []
        for fac in mono.args:
            if not _mech_placeholder_only(fac):
                rest.append(fac)
        if not rest:
            return term, None
        atom = rest[0] if len(rest) == 1 else sp.Mul(*rest)
        return _coeff, atom
    return _coeff, mono


def _mech_span_expand_atom(atom) -> list:
    import sympy as sp
    from itertools import product

    if atom is None or getattr(atom, "is_number", False):
        return []
    ph = _mech_collect_placeholders(atom)
    if not ph:
        return [atom]

    if atom.is_Mul:
        fn_parts = []
        other = []
        for fac in atom.args:
            if _mech_placeholder_only(fac):
                continue
            if _mech_collect_placeholders(fac):
                expanded = _mech_span_expand_atom(fac)
                if not expanded:
                    return []
                fn_parts.append(expanded)
            else:
                other.append(fac)
        other_mul = sp.Mul(*other) if other else sp.Integer(1)
        out = []
        seen = set()
        for combo in product(*fn_parts):
            ex0 = sp.Mul(other_mul, *combo)
            if tsn._guard_site(ex0, "span", text=str(ex0)):
                continue
            ex = sp.expand(ex0)
            if ex.is_number or _mech_collect_placeholders(ex):
                continue
            key = _mech_structure_atom_key(ex)
            if key in seen:
                continue
            seen.add(key)
            out.append(ex)
        return out

    if isinstance(atom, sp.Function):
        arg = atom.args[0] if atom.args else None
        if arg is None:
            return []
        if tsn._guard_site(arg, "span", text=str(arg)):
            return []
        arg_exp = sp.expand(arg)
        terms = arg_exp.as_ordered_terms() if arg_exp.is_Add else [arg_exp]
        if atom.func in (sp.sin, sp.cos) and any(
            _mech_placeholder_only(t) for t in terms
        ):
            g = arg_exp
            for c in ph:
                g = g.subs(c, 0)
            if tsn._guard_site(g, "span", text=str(g)):
                return [sp.sin(g), sp.cos(g)]
            g = sp.expand(g)
            return [sp.sin(g), sp.cos(g)]
        if atom.func in (sp.sin, sp.cos):
            sub = arg
            for c in ph:
                sub = sub.subs(c, 1)
            if not tsn._guard_site(sub, "span", text=str(sub)):
                sub = sp.expand(sub)
            sub_terms = sub.as_ordered_terms() if sub.is_Add else [sub]
            result = atom.func(sub)
            if _mech_collect_placeholders(result) or result.is_number:
                return []
            return [result]
        sub = atom
        for c in ph:
            sub = sub.subs(c, 0)
        if not tsn._guard_site(sub, "span", text=str(sub)):
            sub = sp.expand(sub)
        if _mech_collect_placeholders(sub) or sub.is_number:
            return []
        return [sub]

    sub = atom
    for c in ph:
        sub = sub.subs(c, 0)
    if not tsn._guard_site(sub, "span", text=str(sub)):
        sub = sp.expand(sub)
    if _mech_collect_placeholders(sub) or getattr(sub, "is_number", False):
        return []
    return [sub]


def _mech_structure_bases_from_captured(
    captured: list,
    allowed_names: list,
    max_atoms: int | None = None,
    max_bases: int | None = None,
    stats: dict | None = None,
) -> list:
    import sympy as sp

    atom_cap = (
        int(MECH_SR_STRUCTURE_MAX_ATOMS_DEFAULT)
        if max_atoms is None
        else max(1, int(max_atoms))
    )
    base_cap = (
        int(MECH_SR_STRUCTURE_MAX_BASES_DEFAULT)
        if max_bases is None
        else max(1, int(max_bases))
    )
    locals_map = _mech_structure_locals(allowed_names)
    for s in captured or []:
        for tok in _MECH_PLACEHOLDER_SCAN_RE.findall(str(s)):
            if tok not in locals_map:
                locals_map[tok] = sp.Symbol(tok)
    groups: dict = {}
    n_atom_trunc_bases = 0
    span_atom_strs_dropped: list = []
    for s in captured or []:
        if not _mech_candidate_has_unary(
            {"expression": s}, allowed_names, admit_pos_frac_pow=False
        ):
            continue
        try:
            expr0 = sp.sympify(str(s), locals=locals_map)
            if tsn._guard_site(expr0, "structure_bases", text=str(s)):
                continue
            ex = sp.expand(expr0)
        except Exception:
            continue
        terms = ex.as_ordered_terms() if ex.is_Add else [ex]
        atoms = []
        keys = []
        seen_keys = set()
        skip_s = False
        for t in terms:
            _coeff, atom0 = _mech_split_placeholder_coeff(t)
            if atom0 is None:
                continue
            for atom in _mech_span_expand_atom(atom0):
                if atom is None or getattr(atom, "is_number", False):
                    continue
                if _mech_collect_placeholders(atom):
                    continue
                if tsn._guard_site(atom, "structure_bases", text=str(s)):
                    skip_s = True
                    break
                atom = sp.expand(atom)
                key = _mech_structure_atom_key(atom)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                atoms.append(atom)
                keys.append(key)
                if len(atoms) >= MECH_MREFIT_MAX_COLS:
                    break
            if skip_s or len(atoms) >= MECH_MREFIT_MAX_COLS:
                break
        if skip_s or not atoms:
            continue
        if not _mech_atoms_have_unary(atoms, allowed_names, admit_pos_frac_pow=False):
            continue
        if len(atoms) > atom_cap:
            n_atom_trunc_bases += 1
            ranked = sorted(
                zip(atoms, keys),
                key=lambda ak: _mech_structure_atom_complexity(ak[0]),
            )
            atoms = [a for a, _k in ranked[:atom_cap]]
            keys = [k for _a, k in ranked[:atom_cap]]
            span_atom_strs_dropped.extend(str(a) for a, _k in ranked[atom_cap:])
        fk = frozenset(keys)
        if fk not in groups:
            groups[fk] = atoms
    ranked_groups = sorted(
        groups.values(),
        key=lambda ats: (
            len(ats),
            sum(_mech_structure_atom_complexity(a)[0] for a in ats),
        ),
    )
    kept_groups = ranked_groups[:base_cap]
    for dropped_group in ranked_groups[base_cap:]:
        span_atom_strs_dropped.extend(
            str(a) for a in dropped_group if a is not None
        )
    if stats is not None:
        stats["n_groups_pre"] = len(groups)
        stats["n_atom_trunc_bases"] = n_atom_trunc_bases
        stats["span_atom_strs_dropped"] = list(span_atom_strs_dropped)
    return kept_groups


def _mech_audit_005_expr(expr_s, gt_str, allowed_names: list) -> dict:
    import sympy as sp

    empty = {
        "pass_005": False,
        "max_rel_err": None,
        "per_term_rel_err": {},
        "missing": ["<empty>"],
        "extras": [],
    }
    if not expr_s or not gt_str:
        return empty
    locals_map = _mech_structure_locals(allowed_names)
    gt_rhs = str(gt_str).split("=", 1)[1] if "=" in str(gt_str) else str(gt_str)
    try:
        gt_e = sp.expand(sp.sympify(gt_rhs, locals=locals_map))
        fit_e = sp.expand(sp.sympify(str(expr_s), locals=locals_map))
    except Exception:
        return {
            "pass_005": False,
            "max_rel_err": None,
            "per_term_rel_err": {},
            "missing": ["<parse>"],
            "extras": [],
        }

    def _term_map(ex):
        out = {}
        pretty = {}
        terms = ex.as_ordered_terms() if ex.is_Add else [ex]
        for t in terms:
            c0, mono = t.as_coeff_Mul()
            if mono.is_number:
                key = "1"
                label = "1"
            else:
                key = _mech_structure_atom_key(mono)
                label = str(mono)
            out[key] = out.get(key, 0.0) + float(c0)
            pretty[key] = label
        return out, pretty

    gt_map, gt_pretty = _term_map(gt_e)
    fit_map, fit_pretty = _term_map(fit_e)
    per_term = {}
    max_rel = None
    missing = []
    for key, gt_c in gt_map.items():
        got = fit_map.get(key)
        rel = abs(got - gt_c) / abs(gt_c) if got is not None and gt_c != 0 else None
        if got is None:
            missing.append(gt_pretty.get(key, key))
        per_term[gt_pretty.get(key, key)] = rel
        if rel is not None and (max_rel is None or rel > max_rel):
            max_rel = rel
    extras = [
        fit_pretty.get(key, key) for key in fit_map if key not in gt_map
    ]
    pass_005 = bool(
        not missing
        and max_rel is not None
        and max_rel <= 0.05
        and all(r is not None for r in per_term.values())
    )
    return {
        "pass_005": pass_005,
        "max_rel_err": max_rel,
        "per_term_rel_err": per_term,
        "missing": missing,
        "extras": extras,
    }


def _mech_refit_structure_basis(
    atoms: list,
    *,
    allowed_names: list,
    derivs: dict,
    mask,
    yv,
    ystd: float,
    tau: float,
    state_set: set,
    k_unary: float,
    max_atoms: int | None = None,
    atom_budget_s: float | None = None,
    col_cache: dict | None = None,
    deadline: float | None = None,
    stats: dict | None = None,
) -> dict | None:
    import time as _time
    import sympy as sp

    atom_cap = (
        int(MECH_SR_STRUCTURE_MAX_ATOMS_DEFAULT)
        if max_atoms is None
        else max(1, int(max_atoms))
    )
    per_atom_s = (
        float(MECH_SR_STRUCTURE_ATOM_BUDGET_S_DEFAULT)
        if atom_budget_s is None
        else float(atom_budget_s)
    )
    col_data = {}
    atom_by_key = {}
    n_per_atom_drop = 0
    n_atom_cap_break = 0
    n_oov_drop = 0
    n_nonfinite_drop = 0
    oov_by_symbol: dict = {}
    ls_atom_strs: list = []
    atom_drop_class: dict = {}
    allowed_name_set = {str(n) for n in allowed_names}

    def _mark_drop(atom, cls: str) -> None:
        text = str(atom)
        if text not in atom_drop_class:
            atom_drop_class[text] = str(cls)

    def _store_refit_stats():
        if stats is not None:
            stats["n_per_atom_drop"] = int(n_per_atom_drop)
            stats["n_atom_cap_break"] = int(n_atom_cap_break)
            stats["n_oov_drop"] = int(n_oov_drop)
            stats["n_nonfinite_drop"] = int(n_nonfinite_drop)
            stats["oov_by_symbol"] = dict(oov_by_symbol)
            stats["ls_atom_strs"] = list(ls_atom_strs)
            stats["atom_drop_class"] = dict(atom_drop_class)

    ranked_atoms = sorted(
        [a for a in atoms if a is not None],
        key=_mech_structure_atom_complexity,
    )
    for idx, atom in enumerate(ranked_atoms):
        if deadline is not None and _time.monotonic() >= float(deadline):
            break
        key = _mech_structure_atom_key(atom)
        if col_cache is not None and key in col_cache:
            cached = col_cache[key]
            if cached is None:
                continue
            col_data[key] = cached
            atom_by_key[key] = atom
            _mark_drop(atom, "SCORED")
            continue
        t_atom = _time.monotonic()
        try:
            missing = sorted(
                {
                    str(sym)
                    for sym in getattr(atom, "free_symbols", ())
                    if str(sym) not in allowed_name_set
                }
            )
            if missing:
                n_oov_drop += 1
                for name in missing:
                    oov_by_symbol[name] = int(oov_by_symbol.get(name, 0)) + 1
                if col_cache is not None:
                    col_cache[key] = None
                coord = any(str(name) in ("x", "y") for name in missing)
                _mark_drop(atom, "COORD_OOV" if coord else "OOV_OTHER")
                continue
            fn = sp.lambdify(allowed_names, atom, modules=["numpy"])
            arr = np.asarray(
                fn(*[np.asarray(derivs[n], dtype=np.float64)[mask] for n in allowed_names]),
                dtype=np.float64,
            )
        except Exception:
            if col_cache is not None:
                col_cache[key] = None
            _mark_drop(atom, "EVAL_FAIL")
            continue
        if arr.shape != yv.shape or not np.all(np.isfinite(arr)):
            if col_cache is not None:
                col_cache[key] = None
            n_nonfinite_drop += 1
            _mark_drop(atom, "NONFINITE")
            continue
        if col_cache is not None:
            col_cache[key] = arr
        col_data[key] = arr
        atom_by_key[key] = atom
        _mark_drop(atom, "SCORED")
        if len(col_data) >= atom_cap:
            n_atom_cap_break = len(ranked_atoms) - (idx + 1)
            for leftover in ranked_atoms[idx + 1 :]:
                _mark_drop(leftover, "ATOM_CAP")
            break
    active = list(col_data.keys())
    ls_atom_strs = [str(atom_by_key[k]) for k in active]
    _store_refit_stats()
    if not active:
        return None
    coef = None
    while active:
        A = np.stack([col_data[k] for k in active], axis=1)
        coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
        contrib = [
            abs(float(c)) * float(np.std(col_data[k]))
            for c, k in zip(coef, active)
        ]
        floor = float(tau) * ystd
        keep = [i for i, cb in enumerate(contrib) if cb >= floor]
        if len(keep) == len(active):
            break
        active = [active[i] for i in keep]
    if not active or coef is None:
        _store_refit_stats()
        return None

    def _fit_aic_disc_struct(cols_active):
        A_ = np.stack([col_data[k] for k in cols_active], axis=1)
        c_, *_rest = np.linalg.lstsq(A_, yv, rcond=None)
        mse_ = float(np.mean((yv - A_ @ c_) ** 2))
        k_ = sum(
            _mech_structure_col_k(atom_by_key[k], state_set, k_unary)
            for k in cols_active
        )
        return c_, mse_, 2.0 * k_ + 2.0 * float(np.log(max(mse_, 1e-12)))

    coef, mse, cur_aic = _fit_aic_disc_struct(active)
    while len(active) > 1:
        best = None
        for i in range(len(active)):
            trial = active[:i] + active[i + 1:]
            _c, _m, _a = _fit_aic_disc_struct(trial)
            if _a < cur_aic - 1e-9 and (best is None or _a < best[2]):
                best = (i, trial, _a)
        if best is None:
            break
        active = best[1]
        coef, mse, cur_aic = _fit_aic_disc_struct(active)
    A = np.stack([col_data[k] for k in active], axis=1)
    coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
    resid = yv - A @ coef
    mse = float(np.mean(resid ** 2))
    rel_rmse = float(np.sqrt(mse)) / ystd if ystd > 0 else None
    k_full = len(active)
    k_disc = sum(
        _mech_structure_col_k(atom_by_key[k], state_set, k_unary)
        for k in active
    )
    aic = 2.0 * k_full + 2.0 * float(np.log(max(mse, 1e-12)))
    aic_disc = 2.0 * k_disc + 2.0 * float(np.log(max(mse, 1e-12)))
    pairs = sorted(zip(coef, active), key=lambda p: -abs(float(p[0])))
    expr_s = " + ".join(
        f"{float(c):.6g}*{atom_by_key[k]}" for c, k in pairs
    ).replace("+ -", "- ")
    return {
        "source": "structure",
        "basis": [str(atom_by_key[k]) for k in active],
        "expression": expr_s,
        "n_terms": k_full,
        "n_cols": len(col_data),
        "aic": aic,
        "aic_kdisc": aic_disc,
        "mse": mse,
        "rel_rmse": rel_rmse,
    }


def _mech_refit_inner_constants(
    expr_s,
    *,
    allowed_names: list,
    derivs: dict,
    mask,
    yv,
    ystd: float,
    tau: float,
    state_names: list,
    k_unary: float,
):
    import sympy as sp

    meta = {
        "called": True,
        "changed": False,
        "skip": None,
        "n_params": 0,
        "p0": [],
        "p_hat": [],
        "aic_before": None,
        "aic_after": None,
        "dropped": [],
        "expression_before": None if expr_s is None else str(expr_s),
        "expression": None,
    }

    def _done(new_expr):
        print(
            "[inner-constant-refit] changed=%s skip=%s n_params=%s "
            "aic_before=%s aic_after=%s dropped=%s expr=%s"
            % (
                meta["changed"],
                meta["skip"],
                meta["n_params"],
                meta["aic_before"],
                meta["aic_after"],
                meta["dropped"],
                new_expr if new_expr is not None else meta["expression_before"],
            ),
            flush=True,
        )
        return new_expr, meta

    try:
        from scipy.optimize import least_squares

        names = [str(n) for n in allowed_names]
        y = np.asarray(yv, dtype=np.float64).reshape(-1)
        expr = sp.sympify(str(expr_s), locals=_mech_structure_locals(names))
        atoms = []
        for term in sp.Add.make_args(expr):
            if getattr(term, "is_number", False):
                meta["skip"] = "constant_term"
                return _done(None)
            _coeff, atom = term.as_coeff_Mul()
            if getattr(atom, "is_number", False):
                meta["skip"] = "constant_term"
                return _done(None)
            atoms.append(atom)
        if not atoms:
            meta["skip"] = "no_terms"
            return _done(None)

        values = []
        float_nodes = []
        for atom in atoms:
            for fnode in sorted(atom.atoms(sp.Function), key=str):
                for num in sorted(fnode.atoms(sp.Float), key=float):
                    float_nodes.append(num)
                    if float(num) not in values:
                        values.append(float(num))
        n_par = len(values)
        meta["n_params"] = int(n_par)
        meta["p0"] = [float(v) for v in values]
        if n_par == 0:
            meta["skip"] = "no_inner_constant"
            return _done(None)
        if n_par > 8:
            meta["skip"] = "too_many_inner_constants"
            return _done(None)
        syms = [sp.Symbol("_k%d" % i) for i in range(n_par)]
        float_map = {num: syms[values.index(float(num))] for num in float_nodes}

        def _parametrise(atom):
            func_map = {
                fnode: fnode.xreplace(float_map)
                for fnode in atom.atoms(sp.Function)
            }
            return atom.xreplace(func_map)

        p_atoms = [_parametrise(atom) for atom in atoms]
        arg_syms = [sp.Symbol(n) for n in names] + syms
        fns = [sp.lambdify(arg_syms, atom, modules=["numpy"]) for atom in p_atoms]
        env = [np.asarray(derivs[n], dtype=np.float64)[mask].reshape(-1) for n in names]
        state_set = set(str(s) for s in state_names)
        col_k = [
            _mech_structure_col_k(atom, state_set, float(k_unary)) for atom in atoms
        ]
        p0 = np.asarray(values, dtype=np.float64)
        span = 0.5 * np.maximum(1.0, np.abs(p0))
        penalty = 1e6 * max(float(ystd), 1.0)

        def _linear(active, p):
            cols = []
            for j in active:
                arr = np.asarray(
                    fns[j](*env, *[float(v) for v in p]), dtype=np.float64
                )
                arr = np.broadcast_to(arr, y.shape).astype(np.float64)
                if not np.all(np.isfinite(arr)):
                    return None
                cols.append(arr)
            A = np.stack(cols, axis=1)
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            resid = y - A @ coef
            if not np.all(np.isfinite(coef)) or not np.all(np.isfinite(resid)):
                return None
            mse = float(np.mean(resid ** 2))
            k_disc = sum(col_k[j] for j in active)
            aic = 2.0 * float(k_disc) + 2.0 * float(np.log(max(mse, 1e-12)))
            return coef, cols, resid, mse, aic

        def _optimise(active, p):
            used = [
                i
                for i in range(n_par)
                if any(syms[i] in p_atoms[j].free_symbols for j in active)
            ]
            if not used:
                return p

            def _resid(q):
                trial = p.copy()
                trial[used] = q
                fit = _linear(active, trial)
                if fit is None:
                    return np.full(y.shape, penalty)
                return fit[2]

            lo = p0[used] - span[used]
            hi = p0[used] + span[used]
            res = least_squares(
                _resid,
                np.clip(p[used], lo, hi),
                bounds=(lo, hi),
                method="trf",
                xtol=1e-12,
                ftol=1e-12,
                gtol=1e-12,
                max_nfev=200,
            )
            out = p.copy()
            out[used] = np.asarray(res.x, dtype=np.float64)
            return out

        active = list(range(len(atoms)))
        before = _linear(active, p0)
        if before is None:
            meta["skip"] = "before_fit_failed"
            return _done(None)
        meta["aic_before"] = float(before[4])
        p = _optimise(active, p0.copy())
        floor = float(tau) * float(ystd)
        while True:
            fit = _linear(active, p)
            if fit is None:
                meta["skip"] = "fit_failed"
                return _done(None)
            keep = [
                j
                for j, c, col in zip(active, fit[0], fit[1])
                if abs(float(c)) * float(np.std(col)) >= floor
            ]
            if len(keep) == len(active):
                break
        cur = _linear(active, p)
        while cur is not None and len(active) > 1:
            best = None
            for i in range(len(active)):
                trial = active[:i] + active[i + 1:]
                trial_p = _optimise(trial, p)
                tfit = _linear(trial, trial_p)
                if tfit is None:
                    continue
                if tfit[4] < cur[4] - 1e-9 and (best is None or tfit[4] < best[1]):
                    best = (trial, tfit[4], active[i], trial_p, tfit)
            if best is None:
                break
            meta["dropped"].append(str(atoms[best[2]]))
            active = best[0]
            p = best[3]
            cur = best[4]
        if cur is None:
            meta["skip"] = "fit_failed"
            return _done(None)
        meta["aic_after"] = float(cur[4])
        meta["p_hat"] = [float(v) for v in p]
        if not np.all(np.isfinite(p)) or not (
            float(cur[4]) < float(before[4]) - 1e-9
        ):
            meta["skip"] = "aic_not_improved"
            return _done(None)
        subs = {syms[i]: sp.Float(float(p[i])) for i in range(n_par)}
        final_atoms = [p_atoms[j].xreplace(subs) for j in active]
        pairs = sorted(zip(cur[0], final_atoms), key=lambda t: -abs(float(t[0])))
        new_expr = " + ".join(
            f"{float(c):.6g}*{atom}" for c, atom in pairs
        ).replace("+ -", "- ")
        meta["changed"] = True
        meta["expression"] = new_expr
        return _done(new_expr)
    except Exception as exc:
        meta["skip"] = "error:" + type(exc).__name__ + ":" + str(exc)
        return _done(None)


def _mech_score_named_expr(
    expr_s,
    *,
    source: str,
    allowed_names: list,
    derivs: dict,
    mask,
    yv,
    ystd: float,
    state_set: set,
    k_unary: float,
    stats: dict | None = None,
) -> dict | None:
    import sympy as sp

    if expr_s is None or not str(expr_s).strip():
        return None
    locals_map = _mech_structure_locals(allowed_names)
    try:
        expr0 = sp.sympify(str(expr_s), locals=locals_map)
        if tsn._guard_site(expr0, "score_named", text=str(expr_s)):
            return None
        allowed_name_set = {str(n) for n in allowed_names}
        missing = sorted(
            {
                str(sym)
                for sym in getattr(expr0, "free_symbols", ())
                if str(sym) not in allowed_name_set
            }
        )
        if missing:
            if isinstance(stats, dict):
                stats["n_score_named_oov"] = int(stats.get("n_score_named_oov") or 0) + 1
            return None
        ex = sp.expand(expr0)
        fn = sp.lambdify(allowed_names, ex, modules=["numpy"])
        pred = np.asarray(
            fn(*[np.asarray(derivs[n], dtype=np.float64)[mask] for n in allowed_names]),
            dtype=np.float64,
        )
    except Exception:
        return None
    if pred.shape != yv.shape or not np.all(np.isfinite(pred)):
        return None
    resid = yv - pred
    mse = float(np.mean(resid ** 2))
    rel_rmse = float(np.sqrt(mse)) / ystd if ystd > 0 else None
    terms = ex.as_ordered_terms() if getattr(ex, "is_Add", False) else [ex]
    atoms = []
    for t in terms:
        _coeff, atom0 = _mech_split_placeholder_coeff(t)
        atom = atom0 if atom0 is not None else t
        if atom is None or getattr(atom, "is_number", False):
            continue
        atoms.append(atom)
    if not atoms:
        return None
    k_full = len(atoms)
    k_disc = sum(
        _mech_structure_col_k(a, state_set, k_unary) for a in atoms
    )
    return {
        "source": source,
        "basis": [str(a) for a in atoms],
        "expression": str(expr_s),
        "n_terms": k_full,
        "n_cols": k_full,
        "aic": 2.0 * k_full + 2.0 * float(np.log(max(mse, 1e-12))),
        "aic_kdisc": 2.0 * float(k_disc) + 2.0 * float(np.log(max(mse, 1e-12))),
        "mse": mse,
        "rel_rmse": rel_rmse,
    }


def _mech_apply_structure_refit(
    *,
    harvest_row: dict,
    structure_refit: str,
    structure_score: str,
    k_unary: float,
    captured: list,
    allowed_names: list,
    derivs: dict,
    mask,
    yv,
    ystd: float,
    tau: float,
    state_names: list,
    pde_name: str,
    target_key: str,
    structure_captured: list | None = None,
    finder_expr: str | None = None,
    structure_budget_s: float | None = None,
    structure_max_bases: int | None = None,
    structure_max_atoms: int | None = None,
    structure_atom_budget_s: float | None = None,
    extra_atom_groups: list | None = None,
) -> dict:
    if str(structure_refit or "off").strip().lower() != "on":
        return harvest_row
    struct_src = captured if structure_captured is None else structure_captured
    extra_unary = False
    if extra_atom_groups:
        extra_flat = [
            atom
            for group in extra_atom_groups
            for atom in (group or [])
            if atom is not None
        ]
        extra_unary = _mech_atoms_have_unary(extra_flat, allowed_names, admit_pos_frac_pow=False)
    if not extra_unary and (not _mech_captured_has_unary(struct_src, allowed_names)):
        out = dict(harvest_row)
        out["selected_source"] = "harvest"
        out["structure_skipped"] = "no_unary"
        print(
            f"[mech-structure-refit] {target_key}: skipped no unary "
            f"in captured n={len(list(struct_src or []))}"
        )
        out["allowed_names"] = [str(n) for n in allowed_names]
        out["atom_drop_class"] = {}
        out["admit_only_missing"] = []
        return out
    score_key = (
        "aic_kdisc"
        if str(structure_score or MECH_SR_STRUCTURE_SCORE_DEFAULT).strip().lower()
        == "aic_disc"
        else "aic"
    )
    candidates = []
    harvest_expr = harvest_row.get("expression")
    if harvest_expr is not None:
        candidates.append(
            {
                "source": "harvest",
                "basis": list(harvest_row.get("harvested_monomials") or []),
                "expression": harvest_expr,
                "n_terms": harvest_row.get("n_terms"),
                "n_cols": harvest_row.get("n_cols"),
                "aic": harvest_row.get("aic"),
                "aic_kdisc": harvest_row.get("aic_kdisc"),
                "mse": harvest_row.get("mse"),
                "rel_rmse": harvest_row.get("rel_rmse"),
            }
        )
    state_set = set(state_names)
    score_stats: dict = {}
    if finder_expr is not None and _mech_candidate_has_unary(
        {"expression": finder_expr}, allowed_names, admit_pos_frac_pow=False
    ):
        sr_row = _mech_score_named_expr(
            finder_expr,
            source="sr",
            allowed_names=allowed_names,
            derivs=derivs,
            mask=mask,
            yv=yv,
            ystd=ystd,
            state_set=state_set,
            k_unary=float(k_unary),
            stats=score_stats,
        )
        if sr_row is not None:
            candidates.append(sr_row)
    n_score_named_oov = int(score_stats.get("n_score_named_oov") or 0)
    import time as _time

    t0 = _time.monotonic()
    budget_s = (
        float(MECH_SR_STRUCTURE_BUDGET_S_DEFAULT)
        if structure_budget_s is None
        else float(structure_budget_s)
    )
    deadline = (t0 + budget_s) if budget_s > 0 else None
    max_bases = (
        int(MECH_SR_STRUCTURE_MAX_BASES_DEFAULT)
        if structure_max_bases is None
        else max(1, int(structure_max_bases))
    )
    max_atoms = (
        int(MECH_SR_STRUCTURE_MAX_ATOMS_DEFAULT)
        if structure_max_atoms is None
        else max(1, int(structure_max_atoms))
    )
    atom_budget_s = (
        float(MECH_SR_STRUCTURE_ATOM_BUDGET_S_DEFAULT)
        if structure_atom_budget_s is None
        else float(structure_atom_budget_s)
    )
    n_unary_bases = 0
    n_poly_skipped = 0
    n_bases_scored = 0
    n_budget_stop = 0
    for s in struct_src or []:
        if _mech_candidate_has_unary({"expression": s}, allowed_names, admit_pos_frac_pow=False):
            n_unary_bases += 1
        else:
            n_poly_skipped += 1
    col_cache: dict = {}
    stats_bases: dict = {}
    n_per_atom_drop = 0
    n_atom_cap_break = 0
    n_oov_drop = 0
    n_nonfinite_drop = 0
    oov_by_symbol: dict = {}
    ls_atom_strs: list = []
    atom_drop_class: dict = {}
    _DROP_RANK = {
        "POLY_SKIPPED": 0,
        "ATOM_CAP": 1,
        "COORD_OOV": 2,
        "OOV_OTHER": 2,
        "EVAL_FAIL": 2,
        "NONFINITE": 2,
        "PER_ATOM_TIMEOUT": 2,
        "SCORED": 3,
    }

    def _merge_drop(src: dict) -> None:
        for key, cls in dict(src or {}).items():
            text = str(key)
            prev = atom_drop_class.get(text)
            if prev is None or _DROP_RANK.get(str(cls), 0) >= _DROP_RANK.get(str(prev), 0):
                atom_drop_class[text] = str(cls)

    capped_groups = _mech_structure_bases_from_captured(
        struct_src,
        allowed_names,
        max_atoms=max_atoms,
        max_bases=max_bases,
        stats=stats_bases,
    )
    score_groups = list(capped_groups)
    if extra_atom_groups is not None:
        for extra_group in extra_atom_groups:
            score_groups.append(list(extra_group or []))
    n_admitted_groups_kept = 0
    for atoms in score_groups:
        admit_on = _mech_atoms_have_unary(
            atoms, allowed_names, admit_pos_frac_pow=True
        )
        admit_off = _mech_atoms_have_unary(
            atoms, allowed_names, admit_pos_frac_pow=False
        )
        if admit_on and not admit_off:
            n_admitted_groups_kept += 1
    for atoms in score_groups:
        if deadline is not None and _time.monotonic() >= deadline:
            n_budget_stop += 1
            break
        refit_stats: dict = {}
        row = _mech_refit_structure_basis(
            atoms,
            allowed_names=allowed_names,
            derivs=derivs,
            mask=mask,
            yv=yv,
            ystd=ystd,
            tau=tau,
            state_set=state_set,
            k_unary=float(k_unary),
            max_atoms=max_atoms,
            atom_budget_s=atom_budget_s,
            col_cache=col_cache,
            deadline=deadline,
            stats=refit_stats,
        )
        n_per_atom_drop += int(refit_stats.get("n_per_atom_drop") or 0)
        n_atom_cap_break += int(refit_stats.get("n_atom_cap_break") or 0)
        n_oov_drop += int(refit_stats.get("n_oov_drop") or 0)
        n_nonfinite_drop += int(refit_stats.get("n_nonfinite_drop") or 0)
        for sym, cnt in dict(refit_stats.get("oov_by_symbol") or {}).items():
            oov_by_symbol[str(sym)] = int(oov_by_symbol.get(str(sym), 0)) + int(cnt)
        for atom_s in list(refit_stats.get("ls_atom_strs") or []):
            ls_atom_strs.append(str(atom_s))
        _merge_drop(refit_stats.get("atom_drop_class") or {})
        n_bases_scored += 1
        if row is not None and _mech_candidate_has_unary(
            row, allowed_names, admit_pos_frac_pow=False
        ):
            candidates.append(row)
        elif row is not None:
            n_poly_skipped += 1
    wall_s = _time.monotonic() - t0
    n_groups_pre = int(stats_bases.get("n_groups_pre") or 0)
    n_atom_trunc_bases = int(stats_bases.get("n_atom_trunc_bases") or 0)
    print(
        f"[mech-structure-refit] {target_key}: "
        f"unary_soups={n_unary_bases} bases_scored={n_bases_scored} "
        f"poly_soups_skipped={n_poly_skipped} "
        f"budget_stop={n_budget_stop} wall_s={wall_s:.3f} "
        f"n_groups_pre={n_groups_pre} "
        f"n_atom_trunc_bases={n_atom_trunc_bases} "
        f"n_per_atom_drop={n_per_atom_drop} "
        f"n_atom_cap_break={n_atom_cap_break} "
        f"n_score_named_oov={n_score_named_oov}"
    )

    selected = _mech_select_structure_candidate(
        candidates,
        score_key,
        allowed_names=allowed_names,
    )
    out = dict(harvest_row)
    out["n_groups_pre"] = n_groups_pre
    out["n_atom_trunc_bases"] = n_atom_trunc_bases
    out["n_per_atom_drop"] = n_per_atom_drop
    out["n_atom_cap_break"] = n_atom_cap_break
    out["unary_soups"] = n_unary_bases
    out["bases_scored"] = n_bases_scored
    out["budget_stop"] = n_budget_stop
    out["poly_soups_skipped"] = n_poly_skipped
    out["wall_s"] = wall_s
    out["candidates"] = candidates
    out["n_oov_drop"] = int(n_oov_drop)
    out["n_score_named_oov"] = int(n_score_named_oov)
    out["n_nonfinite_drop"] = int(n_nonfinite_drop)
    out["oov_by_symbol"] = dict(oov_by_symbol)
    out["ls_atom_strs"] = list(ls_atom_strs)
    out["n_admitted_groups_kept"] = int(n_admitted_groups_kept)
    out["atom_drop_class"] = dict(atom_drop_class)
    out["allowed_names"] = [str(n) for n in allowed_names]
    admit_only_missing = []
    seen_missing = set()

    def _note_missing(text: str) -> None:
        if text in seen_missing or text in atom_drop_class:
            return
        on = _mech_candidate_has_unary(
            {"expression": text}, allowed_names, admit_pos_frac_pow=True
        )
        off = _mech_candidate_has_unary(
            {"expression": text}, allowed_names, admit_pos_frac_pow=False
        )
        if on and not off:
            seen_missing.add(text)
            admit_only_missing.append(text)

    for atoms in score_groups:
        for atom in atoms or []:
            if atom is not None:
                _note_missing(str(atom))
    for text in list(stats_bases.get("span_atom_strs_dropped") or []):
        _note_missing(str(text))
    out["admit_only_missing"] = admit_only_missing
    if selected is None:
        out["selected_source"] = None
        gt_str = get_pde_equation_config(pde_name, target_key)["ground_truth"]
        out["audit_005_expr"] = _mech_audit_005_expr(
            out.get("expression"), gt_str, allowed_names
        )
        return out
    out["selected_source"] = selected["source"]
    if selected["source"] in ("structure", "sr"):
        out["expression"] = selected["expression"]
        out["n_terms"] = selected["n_terms"]
        out["rel_rmse"] = selected["rel_rmse"]
        out["mse"] = selected["mse"]
        out["aic"] = selected["aic"]
        out["aic_kdisc"] = selected["aic_kdisc"]
        out["n_cols"] = selected["n_cols"]
    gt_str = get_pde_equation_config(pde_name, target_key)["ground_truth"]
    out["audit_005_expr"] = _mech_audit_005_expr(
        out.get("expression"), gt_str, allowed_names
    )
    print(
        f"[mech-structure-refit] {target_key}: selected_source="
        f"{out['selected_source']} n_cand={len(candidates)} "
        f"expr={out.get('expression')}"
    )
    return out


def _mech_audit_allowed_names(
    derivs: dict,
    field_shape,
    *,
    is_2d: bool,
) -> list:
    allowed = []
    for name in derivs:
        if not isinstance(derivs[name], np.ndarray):
            continue
        if np.asarray(derivs[name]).shape != field_shape:
            continue
        if str(name).endswith("t"):
            continue
        if name in ("x", "y"):
            continue
        allowed.append(name)
    return allowed


def _fit_aic(
    active, col_data, yv, state_set, *, log_mult=PRUNE_LOG_MULT_DEFAULT
):
    matrix = np.stack([col_data[mn] for mn in active], axis=1)
    coef, *_rest = np.linalg.lstsq(matrix, yv, rcond=None)
    mse = float(np.mean((yv - matrix @ coef) ** 2))
    k_disc = sum(
        0.5 if all(name in state_set for name, _exp in mn) else 1.0
        for mn in active
    )
    aic = 2.0 * k_disc + float(log_mult) * float(np.log(max(mse, 1e-12)))
    return coef, mse, aic


def backward_prune(
    active,
    col_data,
    yv,
    state_names,
    *,
    order: str = PRUNE_ORDER_DEFAULT,
    delta: float = PRUNE_DELTA_DEFAULT,
    swap_rounds: int = PRUNE_SWAP_ROUNDS_DEFAULT,
    log_mult: float = PRUNE_LOG_MULT_DEFAULT,
) -> dict:
    order_s = str(order or PRUNE_ORDER_DEFAULT).strip().lower()
    if order_s not in PRUNE_ORDER_CHOICES:
        order_s = PRUNE_ORDER_DEFAULT
    delta_f = float(delta)
    rounds = int(swap_rounds)
    if rounds < 0:
        rounds = 0
    state_set = set(state_names)
    active = list(active)
    pool = list(col_data.keys())
    yv = np.asarray(yv, dtype=np.float64)
    vyy_r2 = None

    def _cond_of(cols):
        if not cols:
            return None
        matrix = np.stack([col_data[mn] for mn in cols], axis=1)
        try:
            value = float(np.linalg.cond(matrix))
        except Exception:
            return None
        if not np.isfinite(value):
            return None
        return value

    cond0 = _cond_of(active)

    def _note_vyy(cols, index, trial):
        nonlocal vyy_r2
        if vyy_r2 is not None:
            return
        if _mech_mono_str(cols[index]) != "vyy":
            return
        if not trial:
            return
        ycol = np.asarray(col_data[cols[index]], dtype=np.float64)
        others = np.stack([col_data[mn] for mn in trial], axis=1)
        coef, *_rest = np.linalg.lstsq(others, ycol, rcond=None)
        resid = ycol - others @ coef
        ss_res = float(np.sum(resid ** 2))
        centered = ycol - float(np.mean(ycol))
        ss_tot = float(np.sum(centered ** 2))
        if ss_tot <= 0.0:
            return
        vyy_r2 = 1.0 - ss_res / ss_tot

    def _one_pass(cols):
        cols = list(cols)
        _coef, _mse, cur = _fit_aic(cols, col_data, yv, state_set, log_mult=log_mult)
        trace = []
        while len(cols) > 1:
            chosen = None
            if order_s == "complexity_degree":
                ranked = sorted(
                    range(len(cols)),
                    key=lambda i: (
                        -sum(int(exp) for _name, exp in cols[i]),
                        -len(cols[i]),
                        tuple(-ord(ch) for ch in _mech_mono_str(cols[i])),
                    ),
                )
                for i in ranked:
                    trial = cols[:i] + cols[i + 1 :]
                    _c, _m, _a = _fit_aic(
                        trial, col_data, yv, state_set, log_mult=log_mult
                    )
                    if _a < cur + delta_f - 1e-9:
                        chosen = (i, trial, _a, _m)
                        break
            if chosen is None:
                break
            _note_vyy(cols, chosen[0], chosen[1])
            trace.append(
                {
                    "dropped": _mech_mono_str(cols[chosen[0]]),
                    "aic_disc": float(chosen[2]),
                    "mse_before": float(_mse),
                    "mse_after": float(chosen[3]),
                }
            )
            cols = list(chosen[1])
            _coef, _mse, cur = _fit_aic(cols, col_data, yv, state_set, log_mult=log_mult)
        return cols, trace, float(cur)

    active, trace, cur = _one_pass(active)
    swap = {
        "swap_improved": False,
        "swap_capped": False,
        "swap_from": None,
        "swap_to": None,
        "n_swap_trials": 0,
    }
    for _round_i in range(rounds):
        active_set = set(active)
        outside = [cand for cand in pool if cand not in active_set]
        n_trials = len(active) * len(outside)
        swap["n_swap_trials"] = int(swap["n_swap_trials"]) + int(n_trials)
        if n_trials > int(SWAP_TRIAL_CAP):
            swap["swap_capped"] = True
            break
        best = None
        for i in range(len(active)):
            for cand in outside:
                trial = active[:i] + [cand] + active[i + 1 :]
                _c, _m, _a = _fit_aic(trial, col_data, yv, state_set, log_mult=log_mult)
                if _a < cur - 1e-9 and (best is None or _a < best[0]):
                    best = (float(_a), i, cand, trial)
        if best is None:
            break
        _aic, index, cand, trial = best
        swap["swap_improved"] = True
        swap["swap_from"] = _mech_mono_str(active[index])
        swap["swap_to"] = _mech_mono_str(cand)
        active, trace2, cur = _one_pass(trial)
        trace = list(trace) + list(trace2)
    u_aic = None
    for mono in pool:
        if _mech_mono_str(mono) == "u":
            _c, _m, u_aic = _fit_aic([mono], col_data, yv, state_set, log_mult=log_mult)
            u_aic = float(u_aic)
            break
    return {
        "active": active,
        "prune_trace": trace,
        "aic_disc": float(cur),
        "cond": cond0,
        "vyy_r2": vyy_r2,
        "u_aic": u_aic,
        **swap,
    }


def _swap_log_line(
    pruned,
    *,
    order: str,
    delta: float,
    swap_rounds: int,
) -> str | None:
    order_s = str(order or PRUNE_ORDER_DEFAULT).strip().lower()
    if (
        order_s == PRUNE_ORDER_DEFAULT
        and float(delta) == float(PRUNE_DELTA_DEFAULT)
        and int(swap_rounds) == int(PRUNE_SWAP_ROUNDS_DEFAULT)
    ):
        return None
    return (
        "swap: "
        f"capped={bool(pruned.get('swap_capped'))} "
        f"from={pruned.get('swap_from')} "
        f"to={pruned.get('swap_to')}"
    )


STLSQ_DROP_DEFAULT = "all"


def _coerce_stlsq_drop(raw) -> str:
    text = str(
        STLSQ_DROP_DEFAULT if raw is None else raw
    ).strip().lower()
    if text in ("all", "one"):
        return text


def _iter_fields(mode: str, iters: list) -> dict:
    if mode == "all":
        return {}
    return {"stlsq_drop": mode, "stlsq_drop_iter": list(iters)}


def _stlsq_kwargs(args) -> dict:
    return {
        "stlsq_drop": _coerce_stlsq_drop(
            getattr(args, "stlsq_drop_b", STLSQ_DROP_DEFAULT)
        )
    }


MECH_STLSQ_DIVISOR_READMIT_DEFAULT = "off"
MECH_STLSQ_DIVISOR_READMIT_CHOICES = (
    "off",
    "survivor",
    "survivor_or_dropped",
)
MECH_STLSQ_READMIT_ACCEPT_DEFAULT = "prune_only"
MECH_STLSQ_READMIT_ACCEPT_CHOICES = ("joint_floor", "prune_only")
MECH_STLSQ_READMIT_CAP_DEFAULT = "4"
MECH_STLSQ_READMIT_CAP_CHOICES = ("4", "all")


def _mech_coerce_stlsq_readmit_mode(raw) -> str:
    text = str("off" if raw is None else raw).strip().lower()
    if text not in MECH_STLSQ_DIVISOR_READMIT_CHOICES:
        raise ValueError(
            "mech_stlsq_divisor_readmit must be off, survivor, or "
            f"survivor_or_dropped, got {raw!r}"
        )
    return text


def _mech_coerce_stlsq_readmit_accept(raw) -> str:
    text = str(
        MECH_STLSQ_READMIT_ACCEPT_DEFAULT if raw is None else raw
    ).strip().lower()
    if text not in MECH_STLSQ_READMIT_ACCEPT_CHOICES:
        raise ValueError(
            "mech_stlsq_readmit_accept must be joint_floor or "
            f"prune_only, got {raw!r}"
        )
    return text


def _mech_coerce_stlsq_readmit_cap(raw) -> str:
    text = str(
        MECH_STLSQ_READMIT_CAP_DEFAULT if raw is None else raw
    ).strip().lower()
    if text not in MECH_STLSQ_READMIT_CAP_CHOICES:
        raise ValueError(
            f"mech_stlsq_readmit_cap must be 4 or all, got {raw!r}"
        )
    return text


def _mech_mono_degree(mono) -> int:
    return sum(int(exp) for _name, exp in mono)


def _mech_stlsq_readmit_parent(child, parents):
    hits = [
        parent
        for parent in parents
        if parent != child and _mech_mono_divides(child, parent)
    ]
    if not hits:
        return None
    hits.sort(
        key=lambda mono: (
            _mech_mono_degree(mono),
            len(mono),
            _mech_mono_str(mono),
        )
    )
    return hits[0]


def _mech_stlsq_divisor_readmit(
    active,
    col_data,
    yv,
    ystd,
    tau,
    *,
    mode: str = MECH_STLSQ_DIVISOR_READMIT_DEFAULT,
    accept: str = MECH_STLSQ_READMIT_ACCEPT_DEFAULT,
    cap: str = MECH_STLSQ_READMIT_CAP_DEFAULT,
):
    mode_s = _mech_coerce_stlsq_readmit_mode(mode)
    if mode_s == "off":
        return active, {}
    accept_s = _mech_coerce_stlsq_readmit_accept(accept)
    cap_s = _mech_coerce_stlsq_readmit_cap(cap)
    t0 = time.perf_counter()
    survivors = list(active)
    survivor_set = set(survivors)
    dropped = [mono for mono in col_data if mono not in survivor_set]
    parents = list(survivors)
    if mode_s == "survivor_or_dropped":
        parents.extend(dropped)
    eligible = []
    divisor_of = {}
    for mono in dropped:
        parent = _mech_stlsq_readmit_parent(mono, parents)
        if parent is None:
            continue
        eligible.append(mono)
        divisor_of[_mech_mono_str(mono)] = _mech_mono_str(parent)
    eligible.sort(
        key=lambda mono: (_mech_mono_degree(mono), len(mono), mono)
    )
    if cap_s == "4":
        eligible = eligible[:4]
    offered = [_mech_mono_str(mono) for mono in eligible]
    divisor_of = {
        name: divisor_of[name] for name in offered if name in divisor_of
    }
    readmitted = list(eligible)
    fields = {
        "stlsq_readmit_candidates": offered,
        "readmitted": [_mech_mono_str(mono) for mono in readmitted],
        "readmit_divisor_of": divisor_of,
        "readmit_wall_s": float(time.perf_counter() - t0),
    }
    print(
        f"[mech-stlsq-readmit] mode={mode_s} accept={accept_s} cap={cap_s} "
        f"n_cand={len(offered)} n_readmit={len(readmitted)} "
        f"readmitted={','.join(fields['readmitted'])}",
        flush=True,
    )
    return survivors + readmitted, fields


def _mech_stlsq_readmit_kwargs(args) -> dict:
    return {
        "stlsq_divisor_readmit": _mech_coerce_stlsq_readmit_mode(
            getattr(args, "mech_stlsq_divisor_readmit", "off")
        ),
        "stlsq_readmit_accept": _mech_coerce_stlsq_readmit_accept(
            getattr(args, "mech_stlsq_readmit_accept", MECH_STLSQ_READMIT_ACCEPT_DEFAULT)
        ),
        "stlsq_readmit_cap": _mech_coerce_stlsq_readmit_cap(
            getattr(args, "mech_stlsq_readmit_cap", MECH_STLSQ_READMIT_CAP_DEFAULT)
        ),
    }


def _coerce_fallback(raw) -> str:
    s = str(raw or GROUP_FALLBACK_DEFAULT).strip().lower()
    if s in GROUP_FALLBACK_CHOICES:
        return s
    return GROUP_FALLBACK_DEFAULT


def _axis_n(coords) -> int:
    if coords is None:
        return 0
    try:
        return int(np.asarray(coords).ravel().size)
    except Exception:
        return 0


def _expression_gate(expression, y_coords, z_coords, mse=None):
    if expression is None or not str(expression).strip():
        return "empty"
    if mse is not None:
        try:
            mse_f = float(mse)
        except (TypeError, ValueError):
            return "nonfinite"
        if not np.isfinite(mse_f):
            return "nonfinite"
    coeffs = tsn.extract_additive_coeffs_gt_free(str(expression))
    if coeffs:
        for val in coeffs.values():
            try:
                coeff = float(val)
            except (TypeError, ValueError):
                return "nonfinite"
            if not np.isfinite(coeff):
                return "nonfinite"
    rejected = tsn._multidim_one_term_rejected(
        str(expression),
        y_coords,
        z_coords,
        eval_context=None,
        mode="off",
    )
    if rejected:
        return "one_term"
    return None


def _final_keep(row, y_coords, z_coords) -> bool:
    item = row if isinstance(row, dict) else {}
    reason = _expression_gate(
        item.get("expression"),
        y_coords,
        z_coords,
        mse=item.get("mse"),
    )
    source = item.get("selected_source")
    return reason is None and isinstance(source, str) and bool(source.strip())


def _dual_pool_mode(raw) -> str:
    text = str(raw or "").strip().lower()
    if text in DUAL_POOL_CHOICES:
        return text
    return "off"


def _coerce_child_threads(raw) -> int:
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return 0
    if n < 1:
        return 0
    return n


def _child_thread_obs() -> dict:
    import os

    import torch

    return {
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "numexpr_num_threads": os.environ.get("NUMEXPR_NUM_THREADS"),
        "torch_num_threads": int(torch.get_num_threads()),
    }


def _dual_pool_gate(mode, unify, borrow, cap_borrow):
    resolved = _dual_pool_mode(mode)
    if resolved == "off":
        return "off", None


def _kwargs_for_pool(audit_kwargs, group, by_target, which: str) -> dict:
    kw = dict(audit_kwargs or {})
    if which == "own":
        kw["cap_borrow_b"] = "off"
    return _kwargs_for_group(kw, group, by_target)


def _append_pools(
    fitted,
    *,
    fit_configured,
    fit_own,
    fit_stash,
    reject_mode,
    null_margin_k,
    resid_margin,
    tally,
) -> None:
    fitted.append(fit_configured())
    return


def _cap_fit_row(target, group) -> dict:
    return {
        "target_key": target,
        "expression": None,
        "reject_reason": "cap",
        "select_score": None,
        "group_term_names": list(group.get("term_names") or []),
        "n_records": 0,
        "pass_005": False,
        "provenance_complete": False,
        "wall_s": 0.0,
    }


def _isolate_stop_on(raw) -> bool:
    return str(raw or "").strip().lower() == "on"


def _fit_pool_groups(
    groups,
    *,
    target,
    fit_configured,
    fit_own,
    fit_stash,
    reject_mode,
    null_margin_k,
    resid_margin,
    tally,
    isolate_accepted_stop: str = ISOLATE_ACCEPTED_STOP_DEFAULT,
) -> list:
    fitted = []
    stop_accepted = _isolate_stop_on(isolate_accepted_stop)
    for group in groups or []:
        if not isinstance(group, dict):
            continue
        if group.get("reason") == "cap":
            fitted.append(_cap_fit_row(target, group))
            continue
        _append_pools(
            fitted,
            fit_configured=lambda group=group: fit_configured(group),
            fit_own=lambda group=group: fit_own(group),
            fit_stash=lambda group=group: fit_stash(group),
            reject_mode=reject_mode,
            null_margin_k=null_margin_k,
            resid_margin=resid_margin,
            tally=tally,
        )
        if stop_accepted:
            chosen = _choose(
                fitted,
                reject_mode=reject_mode,
                null_margin_k=null_margin_k,
                resid_margin=resid_margin,
            )
            if str(chosen.get("expression") or "").strip():
                break
    return fitted


def _stamp_dual_choice(chosen, dual_pool, effective, gate_reason, tally):
    if effective == "off" or not isinstance(chosen, dict):
        return chosen


def _targets_to_fit(fit_targets):
    if fit_targets is None:
        return tuple(MULTIVAR_TARGETS)
    wanted = {str(name) for name in fit_targets}
    return tuple(name for name in MULTIVAR_TARGETS if name in wanted)


def _row_for(rows, target):
    for row in rows or []:
        if isinstance(row, dict) and str(row.get("target_key") or "") == str(target):
            return row
    return None


def _final_only_records(records):
    kept = []
    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        source = str(rec.get("source") or "").strip().lower()
        if source == "final":
            kept.append(rec)
    return kept


def _call_onebag(base, prepared, sr_episode_records, structure_refit):
    kwargs = dict(base)
    kwargs["record_groups"] = None
    kwargs["structure_refit"] = structure_refit
    kwargs["group_fallback"] = "always"
    kwargs["cap_borrow_b"] = "off"
    kwargs["borrow_records"] = None
    kwargs["sr_episode_records"] = _final_only_records(sr_episode_records)
    kwargs["_prepared"] = prepared
    _release_audit_heap()
    return mech_multinomial_refit_audit(**kwargs)


def _on_reject_rows(
    record_groups,
    prepared,
    fit_kwargs,
    onebag_base,
    sr_episode_records,
) -> list:
    y_coords = prepared["y"]
    z_coords = prepared["z"]
    y_n = _axis_n(y_coords)
    z_n = _axis_n(z_coords)
    t0 = time.perf_counter()
    pre_rows = _call_onebag(
        onebag_base,
        prepared,
        sr_episode_records,
        "off",
    )
    pre_wall = float(time.perf_counter() - t0)
    pre_reason = {}
    for target in MULTIVAR_TARGETS:
        row = _row_for(pre_rows, target)
        if row is None:
            pre_reason[target] = "empty"
        else:
            pre_reason[target] = _expression_gate(
                row.get("expression"),
                y_coords,
                z_coords,
                mse=row.get("mse"),
            )
    accepted = [target for target in MULTIVAR_TARGETS if pre_reason[target] is None]
    second_rows = []
    second_wall = 0.0
    if accepted:
        t1 = time.perf_counter()
        second_rows = _call_onebag(
            onebag_base,
            prepared,
            sr_episode_records,
            "on",
        )
        second_wall = float(time.perf_counter() - t1)
    n_pre = len(MULTIVAR_TARGETS)
    pre_share = pre_wall / float(n_pre) if n_pre else 0.0
    n_second = len(accepted)
    second_share = second_wall / float(n_second) if n_second else 0.0
    entered = set(accepted)
    final_reason = {}
    keep_row = {}
    for target in accepted:
        row = _row_for(second_rows, target)
        if row is None:
            row = {"target_key": target, "expression": None, "mse": None}
        final_reason[target] = _expression_gate(
            row.get("expression"),
            y_coords,
            z_coords,
            mse=row.get("mse"),
        )
        if _final_keep(row, y_coords, z_coords):
            keep_row[target] = row
    rejected = [target for target in MULTIVAR_TARGETS if target not in keep_row]
    group_by = {}
    groups_wall = 0.0
    if rejected:
        wanted = set(rejected)
        subset = [
            group
            for group in (record_groups or [])
            if isinstance(group, dict) and str(group.get("target") or "") in wanted
        ]
        t_g = time.perf_counter()
        group_rows = _fit_groups(subset, **fit_kwargs)
        groups_wall = float(time.perf_counter() - t_g)
        for target in rejected:
            found = _row_for(group_rows, target)
            group_by[target] = found or {
                "target_key": target,
                "expression": None,
            }
    out = []
    for target in MULTIVAR_TARGETS:
        if target in keep_row:
            item = dict(keep_row[target])
            item["source_b"] = "onebag"
            item["gate_reason_b"] = None
            item["second_bag"] = True
            item["final_gate_reason"] = final_reason.get(target)
            item["groups_wall_s"] = 0.0
            onebag_wall = pre_share + second_share
        else:
            item = dict(group_by.get(target) or {"target_key": target, "expression": None})
            item["source_b"] = "groups"
            if pre_reason[target] is not None:
                item["gate_reason_b"] = pre_reason[target]
            else:
                item["gate_reason_b"] = "no_selected_source"
            item["second_bag"] = target in entered
            if target in entered:
                item["final_gate_reason"] = final_reason.get(target)
            item["groups_wall_s"] = float(groups_wall)
            onebag_wall = pre_share + (second_share if target in entered else 0.0)
        item["target_key"] = target
        item["pre_gate_reason"] = pre_reason[target]
        item["gated_expr"] = item.get("expression")
        item["y_n_b"] = int(y_n)
        item["z_n_b"] = int(z_n)
        item["gate_coords"] = "prepared"
        item["onebag_wall_s"] = float(onebag_wall)
        out.append(item)
    return out


def mech_multinomial_refit_audit(
    *,
    stem: str,
    pde_name: str,
    mdbench_npz: Path | None,
    captured: list,
    use_acc4: bool,
    tau: float = MECH_MREFIT_TAU,
    seed_mode: str = "fixed_terms",
    harvest_maxdeg: int | None = None,
    state_closure: str = MECH_HARVEST_STATE_CLOSURE_DEFAULT,
    closure_maxdeg: int | None = None,
    structure_refit: str = MECH_SR_STRUCTURE_REFIT_DEFAULT,
    structure_score: str = MECH_SR_STRUCTURE_SCORE_DEFAULT,
    k_unary: float = MECH_SR_STRUCTURE_K_UNARY_DEFAULT,
    structure_budget_s: float | None = None,
    structure_max_bases: int | None = None,
    structure_max_atoms: int | None = None,
    structure_atom_budget_s: float | None = None,
    structure_captured: list | None = None,
    finder_by_target: dict | None = None,
    sr_episode_records: list | None = None,
    min_episode_support: int = 1,
    harvest_recurse: bool = True,
    harvest_cross_target: str = MECH_HARVEST_CROSS_TARGET_DEFAULT,
    admit_pos_frac_pow: bool = False,
    allow_coord_names: bool = False,
    prune_order: str = PRUNE_ORDER_DEFAULT,
    prune_delta: float = PRUNE_DELTA_DEFAULT,
    prune_swap_rounds: int = PRUNE_SWAP_ROUNDS_DEFAULT,
    prune_log_mult: float = PRUNE_LOG_MULT_DEFAULT,
    stlsq_drop: str = STLSQ_DROP_DEFAULT,
    stlsq_divisor_readmit: str = MECH_STLSQ_DIVISOR_READMIT_DEFAULT,
    stlsq_readmit_accept: str = MECH_STLSQ_READMIT_ACCEPT_DEFAULT,
    stlsq_readmit_cap: str = MECH_STLSQ_READMIT_CAP_DEFAULT,
    record_groups: list | None = None,
    reject_b: str | None = None,
    null_margin_k_b: float = NULL_MARGIN_K_DEFAULT,
    resid_margin_b: float = RESID_MARGIN_DEFAULT,
    per_set_borrow: str = "off",
    expand_bound: str = "cap",
    borrow_records: list | None = None,
    cap_borrow_b: str = "off",
    child_timeout_s: float = CHILD_TIMEOUT_S_DEFAULT,
    n_rewrite_b: int = 0,
    group_fallback: str = GROUP_FALLBACK_DEFAULT,
    harvest_unify: str = HARVEST_UNIFY_DEFAULT,
    dual_pool_b: str = DUAL_POOL_DEFAULT,
    fit_targets_b=None,
    harvest_child_threads: int = HARVEST_CHILD_THREADS_DEFAULT,
    isolate_accepted_stop: str = ISOLATE_ACCEPTED_STOP_DEFAULT,
    _prepared: dict | None = None,
) -> list:
    stlsq_drop = _coerce_stlsq_drop(stlsq_drop)
    stlsq_divisor_readmit = _mech_coerce_stlsq_readmit_mode(
        stlsq_divisor_readmit
    )
    stlsq_readmit_accept = _mech_coerce_stlsq_readmit_accept(
        stlsq_readmit_accept
    )
    stlsq_readmit_cap = _mech_coerce_stlsq_readmit_cap(stlsq_readmit_cap)
    import sympy as sp

    from reinsympde.multivariable import compute_multivar_derivatives

    from reinsympde.pde_configs import PDE_CONFIGS

    if _prepared is None:
        npz_path = resolve_npz(stem, mdbench_npz)
        u, x, y, _z, t = load_mdbench_train(npz_path, pde_name=pde_name)
        cfg = PDE_CONFIGS.get(pde_name) or {}
        state_names = list(cfg.get("state_names", ["u", "v"]))
        u, state_names = _mech_audit_u_stack(u, state_names)
        is_2d = y is not None and np.asarray(u).ndim == 4
        derivs = compute_multivar_derivatives(
            u, x, y, t, state_names, is_2d=is_2d, quiet=True
        )
        if use_acc4 and is_2d:
            _mech_apply_findiff_acc4(derivs, x, y, state_names)

        field_shape = np.asarray(derivs[state_names[0]]).shape
        interior = np.ones(field_shape, dtype=bool)
        m = SPATIAL_XY_MARGIN
        interior[:m] = False
        interior[-m:] = False
        if is_2d:
            interior[:, :m] = False
            interior[:, -m:] = False

        allowed_names = _mech_audit_allowed_names(
            derivs,
            field_shape,
            is_2d=bool(is_2d),
        )
    else:
        u = _prepared["u"]
        x = _prepared["x"]
        y = _prepared["y"]
        _z = _prepared["z"]
        t = _prepared["t"]
        derivs = _prepared["derivs"]
        is_2d = _prepared["is_2d"]
        state_names = list(_prepared["state_names"])
        interior = _prepared["interior"]
        allowed_names = list(_prepared["allowed_names"])
        field_shape = _prepared["field_shape"]
    if record_groups is not None:
        prepared_payload = {
            "u": u,
            "x": x,
            "y": y,
            "z": _z,
            "t": t,
            "derivs": derivs,
            "is_2d": is_2d,
            "state_names": list(state_names),
            "interior": interior,
            "allowed_names": list(allowed_names),
            "field_shape": field_shape,
        }
        audit_kwargs = {
            "stem": stem,
            "pde_name": pde_name,
            "mdbench_npz": mdbench_npz,
            "captured": captured,
            "use_acc4": use_acc4,
            "tau": tau,
            "seed_mode": seed_mode,
            "harvest_maxdeg": harvest_maxdeg,
            "state_closure": state_closure,
            "closure_maxdeg": closure_maxdeg,
            "structure_refit": structure_refit,
            "structure_score": structure_score,
            "k_unary": k_unary,
            "structure_budget_s": structure_budget_s,
            "structure_max_bases": structure_max_bases,
            "structure_max_atoms": structure_max_atoms,
            "structure_atom_budget_s": structure_atom_budget_s,
            "structure_captured": structure_captured,
            "finder_by_target": finder_by_target,
            "min_episode_support": min_episode_support,
            "harvest_recurse": harvest_recurse,
            "harvest_cross_target": harvest_cross_target,
            "admit_pos_frac_pow": admit_pos_frac_pow,
            "allow_coord_names": allow_coord_names,
            "prune_order": prune_order,
            "prune_delta": prune_delta,
            "prune_swap_rounds": prune_swap_rounds,
            "prune_log_mult": prune_log_mult,
            "stlsq_drop": stlsq_drop,
            "stlsq_divisor_readmit": stlsq_divisor_readmit,
            "stlsq_readmit_accept": stlsq_readmit_accept,
            "stlsq_readmit_cap": stlsq_readmit_cap,
            "per_set_borrow": per_set_borrow,
            "expand_bound": expand_bound,
            "borrow_records": borrow_records,
            "cap_borrow_b": _coerce_cap_borrow(
                cap_borrow_b
            ),
        }
        fit_kwargs = {
            "prepared": prepared_payload,
            "reject_b": reject_b,
            "null_margin_k_b": null_margin_k_b,
            "resid_margin_b": resid_margin_b,
            "child_timeout_s": child_timeout_s,
            "n_rewrite_b": n_rewrite_b,
            "audit_kwargs": audit_kwargs,
            "fit_targets_b": fit_targets_b,
            "dual_pool_b": _dual_pool_mode(dual_pool_b),
            "harvest_unify": str(harvest_unify or "off"),
            "harvest_child_threads": _coerce_child_threads(harvest_child_threads),
            "isolate_accepted_stop": "on" if _isolate_stop_on(isolate_accepted_stop) else "off",
        }
        onebag_base = dict(audit_kwargs)
        onebag_base["reject_b"] = reject_b
        onebag_base["null_margin_k_b"] = null_margin_k_b
        onebag_base["resid_margin_b"] = resid_margin_b
        return _on_reject_rows(
            record_groups,
            prepared_payload,
            fit_kwargs,
            onebag_base,
            sr_episode_records,
        )
    prov_by_mono: dict = {}
    shared_drop = {
        "n_mono_dropped_pre_floor": 0,
        "n_mono_dropped_post_floor": 0,
    }
    use_target_records = sr_episode_records is not None
    if use_target_records:
        harvested = set()
        input_exprs = set()
    harvested_list = [
        _mech_mono_str(mono)
        for mono in sorted(
            harvested, key=lambda mm: (sum(e for _, e in mm), mm)
        )
    ]
    rows: list = []
    _sc = str(state_closure or "off").strip().lower()
    if _sc not in MECH_HARVEST_STATE_CLOSURE_CHOICES:
        _sc = "off"
    _cdeg = closure_maxdeg if closure_maxdeg is not None else harvest_maxdeg
    _gates = _multivar_data_gates(u, True)
    n_state_gate = bool(_gates["n_state_gate"])
    n_state = int(_gates["n_state"])
    ndim = int(_gates["ndim"])
    cross_mode = _coerce_mech_harvest_cross_target(harvest_cross_target)
    added_state_monos: set = set()
    seeded_state_list = [
        _mech_mono_str(mono)
        for mono in sorted(
            added_state_monos, key=lambda mm: (sum(e for _, e in mm), mm)
        )
    ]
    closure_meta = {
        "state_closure": _sc,
        "closure_maxdeg": _cdeg,
        "n_state_gate": n_state_gate,
        "n_seeded_state_monos": len(seeded_state_list),
        "seeded_state_monos": list(seeded_state_list),
    }
    print(
        f"\n[mech-multinomial-refit] captured_exprs={len(captured)} "
        f"harvested_monomials={len(harvested)} acc4={use_acc4} tau={tau:g} "
        f"seed_mode={seed_mode} harvest_maxdeg={harvest_maxdeg} "
        f"state_closure={_sc} closure_maxdeg={_cdeg} "
        f"n_state_gate={n_state_gate} "
        f"n_seeded_state_monos={len(seeded_state_list)}"
    )
    for name in seeded_state_list:
        print(f"  state-closure-seed: {name}")

    pass_a: dict = {}
    sibling_exprs_by_target: dict = {}
    _borrow = _coerce_borrow(per_set_borrow)
    _bound = _coerce_expand_bound(expand_bound)
    _bound_expand = (
        False if _bound == "off" else (reject_b is not None)
    )
    if use_target_records:
        for _tk in MULTIVAR_TARGETS:
            _recs = [
                rec
                for rec in sr_episode_records
                if isinstance(rec, dict)
                and str(rec.get("target") or "") == str(_tk)
            ]
            if str(seed_mode) == "sr_only" and not _recs:
                pass_a[_tk] = {
                    "empty": True,
                    "recs_t": _recs,
                    "harvested": set(),
                    "prov": {},
                    "input_exprs": set(),
                    "drop": {
                        "n_mono_dropped_pre_floor": 0,
                        "n_mono_dropped_post_floor": 0,
                    },
                    "borrowed": [],
                    "n_borrow_rejected_symbol": 0,
                }
                continue
            _stats: dict = {}
            _kept, _prov = _mech_harvest_from_sr_records(
                list(_recs),
                allowed_names,
                min_episode_support=int(min_episode_support),
                stats=_stats,
            )
            if reject_b is not None and int(_stats.get("n_expand_bounded") or 0):
                print(
                    f"expand_bounded {_stats.get('n_expand_bounded')}",
                    flush=True,
                )
            _exprs = {
                str(rec.get("expr")).strip()
                for rec in _recs
                if isinstance(rec, dict) and str(rec.get("expr") or "").strip()
            }
            pass_a[_tk] = {
                "empty": False,
                "recs_t": _recs,
                "harvested": _kept,
                "prov": _prov,
                "input_exprs": _exprs,
                "drop": _stats,
                "borrowed": [],
                "n_borrow_rejected_symbol": 0,
            }
        if _borrow == "sibling_all" and borrow_records:
            for _tk in MULTIVAR_TARGETS:
                _bundle = pass_a.get(_tk)
                if not isinstance(_bundle, dict) or not _bundle.get("empty"):
                    continue
                _brecs = [
                    rec
                    for rec in borrow_records
                    if isinstance(rec, dict)
                    and str(rec.get("target") or "") == str(_tk)
                ]
                if not _brecs:
                    continue
                _bstats: dict = {}
                _bkept, _bprov = _mech_harvest_from_sr_records(
                    list(_brecs),
                    allowed_names,
                    min_episode_support=int(min_episode_support),
                    stats=_bstats,
                )
                if not _bkept:
                    continue
                _bexprs = {
                    str(rec.get("expr")).strip()
                    for rec in _brecs
                    if isinstance(rec, dict) and str(rec.get("expr") or "").strip()
                }
                pass_a[_tk] = {
                    "empty": False,
                    "borrow_only": True,
                    "recs_t": _brecs,
                    "harvested": _bkept,
                    "prov": _bprov,
                    "input_exprs": _bexprs,
                    "drop": _bstats,
                    "borrowed": [],
                    "n_borrow_rejected_symbol": 0,
                    "n_same_merged": 0,
                    "same_merge_prov": [],
                }
        if (
            _coerce_cap_borrow(cap_borrow_b) == "same_merge"
            and borrow_records
        ):
            for _tk in MULTIVAR_TARGETS:
                _bundle = pass_a.get(_tk)
                if (
                    not isinstance(_bundle, dict)
                    or _bundle.get("empty")
                    or _bundle.get("borrow_only")
                ):
                    continue
                _own = list(_bundle.get("recs_t") or [])
                _merged = _same_merge_records(
                    _own, borrow_records, _tk
                )
                _n_added = len(_merged) - len(_own)
                _added = [
                    rec for rec in _merged[len(_own) :] if isinstance(rec, dict)
                ]
                _bundle["n_same_merged"] = int(_n_added)
                _bundle["same_merge_prov"] = [
                    {
                        "expr": str(rec.get("expr") or ""),
                        "group_rank": rec.get("group_rank"),
                        "source": rec.get("source"),
                        "target": str(rec.get("target") or ""),
                    }
                    for rec in _added
                ]
                if _n_added <= 0:
                    continue
                _mstats: dict = {}
                _mkept, _mprov = _mech_harvest_from_sr_records(
                    list(_merged),
                    allowed_names,
                    min_episode_support=int(min_episode_support),
                    stats=_mstats,
                )
                _stash_by_expr = {}
                for rec in _added:
                    _expr = str(rec.get("expr") or "").strip()
                    if _expr and _expr not in _stash_by_expr:
                        _stash_by_expr[_expr] = rec
                for _src in _mprov.values():
                    if not isinstance(_src, dict):
                        continue
                    _hit = _stash_by_expr.get(str(_src.get("expr") or "").strip())
                    if _hit is None:
                        continue
                    _src["group_rank"] = _hit.get("group_rank")
                _mexprs = {
                    str(rec.get("expr")).strip()
                    for rec in _merged
                    if isinstance(rec, dict) and str(rec.get("expr") or "").strip()
                }
                _bundle["recs_t"] = _merged
                _bundle["harvested"] = _mkept
                _bundle["prov"] = _mprov
                _bundle["input_exprs"] = _mexprs
                _bundle["drop"] = _mstats
        _mech_apply_cross_target_share(
            pass_a,
            mode=cross_mode,
            n_state_gate=n_state_gate,
            state_names=state_names,
        )
        sibling_exprs_by_target = {
            _tk: set(_b.get("input_exprs") or ())
            for _tk, _b in pass_a.items()
            if not _b.get("empty")
        }

    for target_key in MULTIVAR_TARGETS:
        target_drop = shared_drop
        recs_t = None
        share_stamp = {
            "cross_target_mode": cross_mode,
            "n_state": int(n_state),
            "ndim": int(ndim),
            "n_borrowed": 0,
            "borrowed": [],
            "borrowed_provenance": {},
            "n_borrow_rejected_symbol": 0,
            "n_same_merged": 0,
            "same_merge_prov": [],
        }
        if use_target_records:
            bundle = pass_a[target_key]
            if bundle.get("borrow_only"):
                continue
            recs_t = bundle["recs_t"]
            share_stamp["borrowed"] = list(bundle.get("borrowed") or [])
            share_stamp["n_borrowed"] = len(share_stamp["borrowed"])
            share_stamp["n_borrow_rejected_symbol"] = int(
                bundle.get("n_borrow_rejected_symbol") or 0
            )
            borrowed_prov = {}
            for mono, src in (bundle.get("prov") or {}).items():
                if not isinstance(src, dict) or not src.get("borrowed_from"):
                    continue
                borrowed_prov[_mech_mono_str(mono)] = {
                    "borrowed_from": str(src.get("borrowed_from") or ""),
                    "expr": str(src.get("expr") or ""),
                    "source": src.get("source"),
                    "episode": src.get("episode"),
                }
            share_stamp["borrowed_provenance"] = borrowed_prov
            share_stamp["n_same_merged"] = int(bundle.get("n_same_merged") or 0)
            share_stamp["same_merge_prov"] = list(bundle.get("same_merge_prov") or [])
            if bundle.get("empty"):
                rows.append(
                    {
                        **closure_meta,
                        **share_stamp,
                        "target_key": target_key,
                        "expression": None,
                        "row_status": "miss_empty_records",
                        "pass_005": False,
                        "selected_source": None,
                        "n_records": 0,
                        "seed_mode": "sr_only",
                        "provenance_complete": False,
                        "term_provenance": {},
                        "structure_refit_s": 0.0,
                        "n_seeded_state_monos": 0,
                        "n_mono_dropped_pre_floor": 0,
                        "n_mono_dropped_post_floor": 0,
                        "n_exp_clamped": 0,
                    }
                )
                continue
            harvested = bundle["harvested"]
            prov_by_mono = bundle["prov"]
            target_drop = bundle["drop"]
            input_exprs = set(bundle["input_exprs"])
            harvested_list = [
                _mech_mono_str(mono)
                for mono in sorted(
                    harvested, key=lambda mm: (sum(e for _, e in mm), mm)
                )
            ]
            if reject_b is not None:
                n_harvest_before = len(harvested)
                harvested, prov_by_mono, _capped = _cap_harvest(
                    harvested, prov_by_mono
                )
                if _capped:
                    harvested_list = [
                        _mech_mono_str(mono)
                        for mono in sorted(
                            harvested,
                            key=lambda mm: (
                                sum(e for _, e in mm),
                                len(mm),
                                mm,
                            ),
                        )
                    ]
                    print(
                        f"harvest_capped {n_harvest_before} "
                        f"-> {len(harvested)}"
                    )
            print(
                f"[mech-multinomial-refit] {target_key}: "
                f"n_records={len(recs_t)} harvested_monomials={len(harvested)} "
                f"cross_target={cross_mode} n_state_gate={n_state_gate} "
                f"n_borrowed={share_stamp['n_borrowed']} "
                f"n_same_merged={share_stamp['n_same_merged']}"
            )
            for mono in sorted(
                harvested, key=lambda mm: (sum(e for _, e in mm), mm)
            ):
                print(f"  harvested: {_mech_mono_str(mono)}")
            if reject_b is not None:
                _release_audit_heap()
        if seed_mode == "all_atoms":
            fixed_terms: list = []
        elif seed_mode == "sr_only":
            fixed_terms = []
        else:
            fixed_terms = get_fixed_terms(pde_name, target_key)
        seed_monos = _mech_resolve_seed_monos(
            seed_mode, allowed_names, fixed_terms, added_state_monos
        )
        closure_stats = {} if seed_mode == "sr_only" else None
        cols = _mech_divisor_closure(
            set(harvested) | seed_monos,
            stats=closure_stats,
        )
        yfull = np.asarray(derivs[target_key], dtype=np.float64)
        q = float(np.quantile(np.abs(yfull[interior]), 0.3))
        mask = interior & (np.abs(yfull) >= q)
        yv = yfull[mask]
        ystd = float(np.std(yv))
        col_data = {}
        for mono in cols:
            arr = np.ones_like(yv)
            for name, e in mono:
                arr = arr * np.asarray(derivs[name], dtype=np.float64)[mask] ** e
            if np.all(np.isfinite(arr)):
                col_data[mono] = arr
        active = list(col_data.keys())
        dropped_trace = []
        stlsq_iters = []
        coef = None
        while active:
            A = np.stack([col_data[mn] for mn in active], axis=1)
            coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
            contrib = [
                abs(float(c)) * float(np.std(col_data[mn]))
                for c, mn in zip(coef, active)
            ]
            floor = float(tau) * ystd
            if stlsq_drop == "all":
                keep = [i for i, cb in enumerate(contrib) if cb >= floor]
                if len(keep) == len(active):
                    break
                dropped = [
                    _mech_mono_str(active[i])
                    for i in range(len(active))
                    if i not in keep
                ]
                dropped_trace.append(dropped)
                active = [active[i] for i in keep]
                continue
        active, readmit_fields = _mech_stlsq_divisor_readmit(
            active,
            col_data,
            yv,
            ystd,
            tau,
            mode=stlsq_divisor_readmit,
            accept=stlsq_readmit_accept,
            cap=stlsq_readmit_cap,
        )

        state_set = set(state_names)

        pruned = backward_prune(
            list(active),
            col_data,
            yv,
            state_names,
            order=prune_order,
            delta=float(prune_delta),
            swap_rounds=int(prune_swap_rounds),
            log_mult=float(prune_log_mult),
        )
        active = pruned["active"]
        prune_trace = pruned["prune_trace"]
        _swap_line = _swap_log_line(
            pruned,
            order=prune_order,
            delta=float(prune_delta),
            swap_rounds=int(prune_swap_rounds),
        )
        if _swap_line:
            print(_swap_line)
        if prune_trace:
            print(
                f"  backward-AIC prune dropped: "
                + ", ".join(p["dropped"] for p in prune_trace)
            )

        A = np.stack([col_data[mn] for mn in active], axis=1)
        coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
        resid = yv - A @ coef
        mse = float(np.mean(resid**2))
        rel_rmse = float(np.sqrt(mse)) / ystd if ystd > 0 else None
        k_full = len(active)
        k_disc = sum(
            0.5 if all(name in state_set for name, _ in mn) else 1.0
            for mn in active
        )
        aic = 2.0 * k_full + 2.0 * float(np.log(max(mse, 1e-12)))
        aic_disc = 2.0 * k_disc + 2.0 * float(np.log(max(mse, 1e-12)))
        expr_s = " + ".join(
            f"{float(c):.6g}*{_mech_mono_str(mn)}"
            for c, mn in sorted(
                zip(coef, active), key=lambda p: -abs(float(p[0]))
            )
        ).replace("+ -", "- ")
        _fields = _stamp_score_reject(
            active,
            col_data,
            yv,
            ystd,
            state_names,
            y,
            _z,
            expr_s,
            coef,
            mse,
            float(prune_log_mult),
            reject_b,
        )

        gt_str = get_pde_equation_config(pde_name, target_key)["ground_truth"]
        gt_rhs = gt_str.split("=", 1)[1]
        syms = {name: sp.Symbol(name) for name in allowed_names}
        gt_map = {}
        try:
            gt_expr = sp.expand(sp.sympify(gt_rhs, locals=dict(syms)))
            for term in gt_expr.as_ordered_terms():
                c0, mono0 = term.as_coeff_Mul()
                powers = mono0.as_powers_dict()
                key = tuple(
                    sorted((str(b), int(p)) for b, p in powers.items())
                )
                gt_map[key] = gt_map.get(key, 0.0) + float(c0)
        except Exception:
            gt_map = {}
        fit_map = {mn: float(c) for mn, c in zip(active, coef)}
        per_term = {}
        max_rel = None
        for key, gt_c in gt_map.items():
            got = fit_map.get(key)
            rel = (
                abs(got - gt_c) / abs(gt_c) if got is not None else None
            )
            per_term[_mech_mono_str(key)] = rel
            if rel is not None and (max_rel is None or rel > max_rel):
                max_rel = rel
        extras = [
            _mech_mono_str(mn) for mn in active if mn not in gt_map
        ]
        missing = [
            _mech_mono_str(key) for key in gt_map if key not in fit_map
        ]
        pass_005 = bool(
            not missing
            and max_rel is not None
            and max_rel <= 0.05
            and all(r is not None for r in per_term.values())
        )
        print(
            f"[mech-multinomial-refit] {target_key}: k={k_full} "
            f"rel_rmse={rel_rmse:.4f} aic={aic:.2f} aic_kdisc={aic_disc:.2f}"
        )
        print(
            f"  refit: {target_key} = {expr_s} "
            f"n_same_merged={share_stamp['n_same_merged']}"
        )
        print(f"  GT:    {gt_str}")
        print(
            f"  audit_005(eval-only): pass={pass_005} max_rel={max_rel} "
            f"missing={missing} extras={extras}"
        )
        print(f"  per_term_rel_err: {per_term}")
        sr_fields = _mech_sr_only_row_fields(
            seed_mode=seed_mode,
            active=active,
            harvested=harvested,
            prov_by_mono=prov_by_mono,
            closure_stats=closure_stats,
            input_exprs=input_exprs,
            harvested_list=harvested_list,
            drop_stats=target_drop,
            sibling_exprs_by_target=sibling_exprs_by_target,
        )
        _t_refit = time.perf_counter()
        _refit_row = _mech_apply_structure_refit(
                harvest_row={
                    "target_key": target_key,
                    "expression": expr_s,
                    "n_terms": k_full,
                    "rel_rmse": rel_rmse,
                    "mse": mse,
                    "aic": aic,
                    "aic_kdisc": aic_disc,
                    "n_cols": len(col_data),
                    "dropped_trace": dropped_trace,
                    **_iter_fields(stlsq_drop, stlsq_iters),
                    **readmit_fields,
                    "backward_aic_prune_trace": prune_trace,
                    "gt": gt_str,
                    "harvested_monomials": list(harvested_list),
                    **closure_meta,
                    **share_stamp,
                    **sr_fields,
                    "n_expand_bounded": int(
                        (target_drop or {}).get("n_expand_bounded") or 0
                    ),
                    "audit_005_eval_only": {
                        "pass_005": pass_005,
                        "max_rel_err": max_rel,
                        "per_term_rel_err": per_term,
                        "missing": missing,
                        "extras": extras,
                    },
                },
                structure_refit=structure_refit,
                structure_score=structure_score,
                k_unary=k_unary,
                structure_budget_s=structure_budget_s,
                structure_max_bases=structure_max_bases,
                structure_max_atoms=structure_max_atoms,
                structure_atom_budget_s=structure_atom_budget_s,
                captured=captured,
                allowed_names=allowed_names,
                derivs=derivs,
                mask=mask,
                yv=yv,
                ystd=ystd,
                tau=tau,
                state_names=state_names,
                pde_name=pde_name,
                target_key=target_key,
                structure_captured=structure_captured,
                finder_expr=(
                    None
                    if not finder_by_target
                    else finder_by_target.get(target_key)
                ),
            )
        _fitted_row = _mech_stamp_sr_only_refit(
            _refit_row,
            seed_mode=seed_mode,
            allowed_names=allowed_names,
            structure_captured=structure_captured,
            record_exprs=recs_t,
            finder_expr=(
                None
                if not finder_by_target
                else finder_by_target.get(target_key)
            ),
            refit_s=time.perf_counter() - _t_refit,
        )
        if _fields:
            _fitted_row.update(_fields)
        if readmit_fields:
            _fitted_row.update(readmit_fields)
        rows.append(_fitted_row)
    return rows


@contextmanager
def optional_stem_boundary_filter(stem: str, u_stack) -> Iterator[None]:
    if stem not in MARGIN_STEMS:
        yield
        return


def _interior_field_shape(u) -> tuple[int, ...]:
    arr = np.asarray(u)
    if arr.ndim == 3:
        return tuple(int(s) for s in arr.shape)
    if arr.ndim == 4:
        return tuple(int(s) for s in arr.shape[:3])
    raise ValueError(f"unsupported u shape for interior field: {arr.shape}")


def _n_dim_ge2_from_y(y) -> bool:
    return y is not None and int(np.asarray(y).size) >= 2


def _n_spatial_dims_from_uy(u, y) -> int:
    if int(np.asarray(u).ndim) == 4:
        return 2
    if _n_dim_ge2_from_y(y):
        return 2
    return 1


GRID_RESOLVE_2D_FREQ_BUNDLE = {
    "noisy_loss_profile": "freq_lowfit",
    "freq_hf_spectral_weight": 0.3,
    "freq_hf_cutoff_ratio": 1.0,
    "freq_lowfit_axes": "both",
    "freq_dcfair_mode": "err_adapt",
    "freq_erradapt_floor": "tail",
    "freq_erradapt_wmax": 4.0,
    "freq_erradapt_gamma": 1.0,
    "freq_patch_vectorize_columns": True,
    "freq_patch_vectorize_2d": True,
}


def _apply_noisy_loss_profile_grid_resolve(
    flag, u, y, profile, kwargs, noisy_grid_resolve_axes="both"
):
    on = str(flag or "off").strip().lower() == "on"
    n_spatial = _n_spatial_dims_from_uy(u, y)
    if (not on) or n_spatial < 2:
        return profile, kwargs
    out = dict(kwargs or {})
    out.update(GRID_RESOLVE_2D_FREQ_BUNDLE)
    axes = str(noisy_grid_resolve_axes or "both").strip().lower()
    if axes == "spatial":
        out["freq_lowfit_axes"] = "spatial"
    return "freq_lowfit", out


def _nrob_interior_mask_ctx_shape_mode(raw) -> str:
    token = str(raw or "off").strip().lower()
    if token in ("own", "skip_if_cropped"):
        return token
    return "off"


@contextmanager
def optional_interior_filter(
    field_shape,
    xy_margin: int,
    t_margin: int = 0,
    mask_ctx_shape: str = "off",
    crop_stamp=None,
):
    import reinsympde.term_selection as tsn

    mode = _nrob_interior_mask_ctx_shape_mode(mask_ctx_shape)
    xy_m = int(xy_margin)
    t_m = int(t_margin)
    spat = discovery_core._spatial_interior_flat_mask(
        field_shape,
        xy_margin=xy_m,
        t_margin=t_m,
    )
    if spat is None and mode == "off":
        yield
        return
    orig_build = tsn._build_ut_quantile_eval_context


    def _indices(ctx):
        use_wrapped = True
        if not use_wrapped or spat is None:
            return None
        return np.flatnonzero(spat)

    def _build_with_interior(eval_context, ut_quantile: float = 0.3):
        ctx = eval_context
        if ctx is not None:
            idx = _indices(ctx)
            if idx is not None:
                ctx = tsn._subset_eval_context_by_indices(ctx, idx)
        return orig_build(ctx, ut_quantile=ut_quantile)

    tsn._build_ut_quantile_eval_context = _build_with_interior
    try:
        yield
    finally:
        tsn._build_ut_quantile_eval_context = orig_build


def attach_interior_lstsq_audit(
    row: dict,
    u,
    x,
    y,
    t,
    *,
    xy_margin: int,
    pde_name: str,
    target_key: str,
    alphabet: list,
) -> dict:
    if not _n_dim_ge2_from_y(y):
        return row
    xy = max(0, int(xy_margin))
    try:
        field_shape = _interior_field_shape(u)
        mask = discovery_core._spatial_interior_flat_mask(
            field_shape, xy_margin=xy, t_margin=0
        )
        derivs = calculate_derivatives_finite_difference(
            np.asarray(u), x, y, t, is_2d=True, quiet=True
        )
        ut = np.asarray(derivs["ut"], dtype=np.float64).reshape(-1)
        if mask is None:
            keep = np.ones(ut.shape[0], dtype=bool)
        else:
            keep = np.asarray(mask, dtype=bool).reshape(-1)
            if keep.size != ut.size:
                raise ValueError(
                    f"interior mask size {keep.size} != ut {ut.size}"
                )
        q = float(np.quantile(np.abs(ut[keep]), 0.3))
        keep = keep & (np.abs(ut) >= q)
        yv = ut[keep]
        names = [str(n) for n in alphabet if n in derivs]
        cols = []
        used = []
        for name in names:
            arr = np.asarray(derivs[name], dtype=np.float64).reshape(-1)[keep]
            if arr.size == yv.size and np.all(np.isfinite(arr)):
                cols.append(arr)
                used.append(name)
        if not cols or yv.size == 0:
            raise ValueError("no interior columns")
        A = np.stack(cols, axis=1)
        coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
        cfg = get_pde_equation_config(pde_name, target_key)
        gt_map = {
            str(k): float(v)
            for k, v in (cfg.get("coefficients") or {}).items()
        }
        rels = {}
        max_rel = None
        for name, c in zip(used, coef):
            gt = gt_map.get(name)
            if gt is None or abs(gt) <= 1e-20:
                continue
            rel = abs(float(c) - gt) / abs(gt)
            rels[name] = rel
            if max_rel is None or rel > max_rel:
                max_rel = rel
        needed = [n for n in (cfg.get("required_terms") or []) if n in used]
        pass_005 = bool(
            needed
            and all(n in rels and rels[n] <= 0.05 for n in needed)
            and max_rel is not None
            and max_rel <= 0.05
        )
        row["interior_lstsq_rel"] = rels
        row["interior_lstsq_pass_005"] = pass_005
        row["interior_xy"] = xy
        row["n_interior"] = int(keep.sum())
        row["interior_lstsq_coef"] = {
            n: float(c) for n, c in zip(used, coef)
        }
        print(
            f"[interior-lstsq] xy={xy} n={int(keep.sum())} "
            f"pass_005={pass_005} rel={rels}"
        )
    except Exception as exc:
        row["interior_lstsq_pass_005"] = False
        row["interior_lstsq_error"] = str(exc)
        print(f"[interior-lstsq] audit failed: {exc}")
    return row


def iter_nls_jobs(target: str | None = None) -> list[tuple[str, str, str]]:
    if target is None:
        targets = MULTIVAR_TARGETS
    else:
        targets = (target,)
    return [(NLS_STEM, "nls", t) for t in targets]


def iter_rd_jobs(target: str | None = None) -> list[tuple[str, str, str]]:
    if target is None:
        targets = MULTIVAR_TARGETS
    else:
        targets = (target,)
    return [(RD_STEM, "reaction_diffusion_2d", t) for t in targets]


def resolve_sourcefree_npz(stem: str, explicit: Path | None) -> Path:
    npz_path = explicit or SOURCEFREE_DEFAULT_NPZ[stem]
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing NPZ: {npz_path}")
    return npz_path


def _primitive_in_expr(term: str, expr_l: str) -> bool:
    t = str(term).lower()
    if t in {"u", "v", "a", "b", "c", "p"}:
        return bool(re.search(rf"\b{re.escape(t)}\b(?!x|y|z)", expr_l))
    return bool(re.search(rf"\b{re.escape(t)}\b", expr_l))


def sourcefree_primitive_coverage(expr, bag: list[str]) -> dict:
    bag_set = {str(t).strip() for t in bag if str(t).strip()}
    expr_s = str(expr or "")
    expr_l = expr_s.lower()
    found = {
        t for t in bag_set if expr_s and _primitive_in_expr(t, expr_l)
    }
    extra_vocab = set(bag_set) | {
        "u", "ux", "uxx", "uy", "uyy", "uz", "uzz",
        "v", "vx", "vxx", "vy", "vyy",
        "p", "px", "py", "pxx", "pyy",
        "a", "ax", "axx", "ay", "ayy",
        "b", "bx", "bxx", "by", "byy",
        "c", "cx", "cxx", "cy", "cyy",
        "x", "y", "z", "t",
    }
    extra = {
        t
        for t in extra_vocab
        if t not in bag_set and expr_s and _primitive_in_expr(t, expr_l)
    }
    return {
        "found": sorted(found),
        "missing": sorted(bag_set - found),
        "extra": sorted(extra),
    }


def _seed_everything(seed: int) -> None:
    np.random.seed(int(seed))
    discovery_core.reset_point_sample_rng()
    try:
        import torch

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
    except Exception:
        pass


def _cascade_fired_observe(result: dict):
    stats = result.get("cascade_stats")
    if isinstance(stats, dict) and "cascade_fired" in stats:
        return stats.get("cascade_fired")
    live = getattr(tsn, "LAST_CASCADE_STATS", None)
    if isinstance(live, dict) and "cascade_fired" in live:
        return live.get("cascade_fired")
    return None


def _result_row(
    *,
    stem: str,
    pde_name: str,
    target_key: str,
    npz_path: Path,
    fixed_terms: list[str],
    seed: int,
    bfgs_refinement_mode: str,
    force_refit: bool,
    run_kwargs: dict,
    result: dict,
    outer_wall: float,
    fd: str | None = None,
) -> dict:
    eq_cfg = get_pde_equation_config(pde_name, target_key)
    row = {
        "stem": stem,
        "pde_name": pde_name,
        "target_key": target_key,
        "npz": str(npz_path),
        "ground_truth": eq_cfg["ground_truth"],
        "fixed_terms": list(fixed_terms),
        "seed": int(seed),
        "bfgs_refinement_mode": bfgs_refinement_mode,
        "force_cascade_fire": False,
        "force_refit": bool(force_refit),
        "sr_cascade_fire_residual_deflate": run_kwargs.get("sr_cascade_fire_residual_deflate"),
        "sr_cascade_fire_residual_deflate_max_peels": run_kwargs.get(
            "sr_cascade_fire_residual_deflate_max_peels"
        ),
        "sr_cascade_fire_residual_deflate_base": run_kwargs.get(
            "sr_cascade_fire_residual_deflate_base"
        ),
        "peel_residual_grid": run_kwargs.get("peel_residual_grid"),
        "peel_compose": run_kwargs.get("peel_compose"),
        "fd": fd or FD_MODE,
        "core_b": {
            "skip_cmp_b": run_kwargs.get("skip_cmp_b"),
            "skip_confirm_mode": run_kwargs.get("skip_confirm_mode"),
            "carry_expr_b": run_kwargs.get("carry_expr_b"),
            "live_overlay_skip": run_kwargs.get("live_overlay_skip"),
            "live_redraw_run_seed": run_kwargs.get("live_redraw_run_seed"),
            "live_fire_slot": run_kwargs.get("live_fire_slot"),
            "live_fire_payload_cap": run_kwargs.get("live_fire_payload_cap"),
            "redraw_run_seed": run_kwargs.get("redraw_run_seed"),
            "sr_cascade_parity_legacy_mode": run_kwargs.get("sr_cascade_parity_legacy_mode"),
            "g8cr_fire_payload_cap": run_kwargs.get("g8cr_fire_payload_cap"),
            "adopt_propagate": run_kwargs.get("adopt_propagate"),
            "adopt_floor_mode": run_kwargs.get("adopt_floor_mode"),
            "sr_census_sibling_trigger": run_kwargs.get("sr_census_sibling_trigger"),
            "simplify_abs_floor_mode": run_kwargs.get("simplify_abs_floor_mode"),
            "sr_diversity_boost_rounds": run_kwargs.get("sr_diversity_boost_rounds"),
            "sr_diversity_boost_pool_target": run_kwargs.get("sr_diversity_boost_pool_target"),
            "num_point_samples": run_kwargs.get("num_point_samples"),
            "episode_sample_size": run_kwargs.get("episode_sample_size"),
            "sr_cascade_seed_first_token_bans": True,
            "sr_diversity_boost_protect_mul_mode": "binary_only",
            "sr_diversity_boost_family_ban_top_m": 4,
            "sr_diversity_boost_stagnation_exit_patience": 3,
            "sr_cascade_distraction_aic_floor": run_kwargs.get("sr_cascade_distraction_aic_floor"),
            "sr_cascade_mse_pick_aic_ceiling": run_kwargs.get("sr_cascade_mse_pick_aic_ceiling"),
            "sr_cascade_buffer_min_gap": run_kwargs.get("sr_cascade_buffer_min_gap"),
            "sr_cascade_re_bfgs_aic_floor": run_kwargs.get("sr_cascade_re_bfgs_aic_floor"),
            "global_tier_sampler": True,
            "sr_diversity_boost_candidate_census": run_kwargs.get(
                "sr_diversity_boost_candidate_census"
            ),
            "sr_census_sibling_refit": run_kwargs.get("sr_census_sibling_refit"),
            "sr_census_sibling_strip_variants": run_kwargs.get("sr_census_sibling_strip_variants"),
            "sr_census_sibling_strip_variant_set": run_kwargs.get(
                "sr_census_sibling_strip_variant_set"
            ),
            "sr_diversity_boost_seed_anywhere_ops": run_kwargs.get(
                "sr_diversity_boost_seed_anywhere_ops"
            ),
            "sr_diversity_boost_anywhere_penalty": run_kwargs.get(
                "sr_diversity_boost_anywhere_penalty"
            ),
            "mfh_sparse_escape": run_kwargs.get("mfh_sparse_escape"),
            "mfh_sparse_aic_slack": run_kwargs.get("mfh_sparse_aic_slack"),
            "fire_redraw_retry_b": run_kwargs.get("fire_redraw_retry_b"),
            "fire_redraw_ladder_b": run_kwargs.get("fire_redraw_ladder_b"),
            "fire_redraw_max_per_fire_b": run_kwargs.get("fire_redraw_max_per_fire_b"),
            "fire_redraw_whiff_b": run_kwargs.get("fire_redraw_whiff_b"),
            "fire_redraw_adopt_mode_b": run_kwargs.get("fire_redraw_adopt_mode_b"),
            "fire_redraw_adopt_margin_b": run_kwargs.get("fire_redraw_adopt_margin_b"),
            "noisy_redraw_adopt_floor": run_kwargs.get("noisy_redraw_adopt_floor"),
            "noisy_redraw_adopt_floor_k": run_kwargs.get("noisy_redraw_adopt_floor_k"),
            "noisy_final_pick_trigger": run_kwargs.get("noisy_final_pick_trigger"),
            "noisy_wrap_atom_poly_trigger": run_kwargs.get("noisy_wrap_atom_poly_trigger"),
            "noisy_wrap_atom_poly_degree": run_kwargs.get("noisy_wrap_atom_poly_degree"),
            "noisy_wrap_atom_poly_scope": run_kwargs.get("noisy_wrap_atom_poly_scope"),
            "noisy_reconcile_wrap_free": run_kwargs.get("noisy_reconcile_wrap_free"),
            "noisy_reconcile_wrap_free_lstsq": run_kwargs.get("noisy_reconcile_wrap_free_lstsq"),
            "noisy_reconcile_wrap_free_prune": run_kwargs.get("noisy_reconcile_wrap_free_prune"),
            "noisy_reconcile_wrap_free_prune_max_drops": run_kwargs.get(
                "noisy_reconcile_wrap_free_prune_max_drops"
            ),
            "noisy_reconcile_wrap_free_prune_min_keep": run_kwargs.get(
                "noisy_reconcile_wrap_free_prune_min_keep"
            ),
            "noisy_reconcile_wrap_free_prune_improve_eps": run_kwargs.get(
                "noisy_reconcile_wrap_free_prune_improve_eps"
            ),
            "noisy_reconcile_wrap_free_source": run_kwargs.get("noisy_reconcile_wrap_free_source"),
            "noisy_reconcile_wrap_free_alphabet_clamp": run_kwargs.get(
                "noisy_reconcile_wrap_free_alphabet_clamp"
            ),
            "bandproj_score_band_project": run_kwargs.get("bandproj_score_band_project"),
            "bandproj_score_band_min_kc": run_kwargs.get("bandproj_score_band_min_kc"),
            "sr_cascade_fire_confirm_halt": run_kwargs.get("sr_cascade_fire_confirm_halt"),
            "g8cr_fire_budget": run_kwargs.get("g8cr_fire_budget"),
            "fire_admit_mode": run_kwargs.get("fire_admit_mode"),
            "admit_margin_k": run_kwargs.get("admit_margin_k"),
            "aic_floor_mode": run_kwargs.get("aic_floor_mode"),
            "floor_margin_k": run_kwargs.get("floor_margin_k"),
            "live_dim2_floor_k": run_kwargs.get("live_dim2_floor_k"),
            "live_dim2_fire_floor": run_kwargs.get("live_dim2_fire_floor"),
            "nrob_noisy_fire_floor": run_kwargs.get("nrob_noisy_fire_floor", "off"),
            "nrob_noisy_fire_floor_k": run_kwargs.get("nrob_noisy_fire_floor_k"),
            "live_multidim_reject_consistent": run_kwargs.get("live_multidim_reject_consistent"),
            "live_multidim_reject_fallback_slack": run_kwargs.get(
                "live_multidim_reject_fallback_slack"
            ),
            "live_multidim_reject_fallback_compose": run_kwargs.get(
                "live_multidim_reject_fallback_compose"
            ),
            "live_multidim_reject_promote": run_kwargs.get("live_multidim_reject_promote"),
            "live_multidim_reject_promote_slack": run_kwargs.get(
                "live_multidim_reject_promote_slack"
            ),
            "live_multidim_reject_skip_scope": run_kwargs.get("live_multidim_reject_skip_scope"),
            "live_newbest_require_finite_post": run_kwargs.get("live_newbest_require_finite_post"),
            "compose_refit_guard_b": run_kwargs.get("compose_refit_guard_b"),
            "compose_pre_rank": run_kwargs.get("compose_pre_rank"),
            "compose_budget_scope_b": run_kwargs.get("compose_budget_scope_b"),
            "compose_tiny_drop_b": run_kwargs.get("compose_tiny_drop_b"),
            "compose_tiny_tau_b": run_kwargs.get("compose_tiny_tau_b"),
            "compose_ratio_log_b": run_kwargs.get("compose_ratio_log_b"),
            "md_effective_terms": run_kwargs.get("md_effective_terms"),
            "md_effective_tau": run_kwargs.get("md_effective_tau"),
            "drop1_score": run_kwargs.get("drop1_score"),
            "drop1_margin": run_kwargs.get("drop1_margin"),
            "md_fire_confirm_reject": run_kwargs.get("md_fire_confirm_reject"),
            "md_compose_min_keep": run_kwargs.get("md_compose_min_keep"),
            "md_compose_improve_eps": run_kwargs.get("md_compose_improve_eps"),
            "compose_context_dump_b": run_kwargs.get("compose_context_dump_b"),
            "rss_watchdog_gb": run_kwargs.get("rss_watchdog_gb"),
            "aic_expand_guard": run_kwargs.get("aic_expand_guard"),
            "aic_expand_cap": run_kwargs.get("aic_expand_cap"),
            "bound_k_b": run_kwargs.get("bound_k_b"),
            "bound_log_b": run_kwargs.get("bound_log_b"),
            "expand_scope_b": run_kwargs.get("expand_scope_b"),
            "parse_fallback_b": run_kwargs.get("parse_fallback_b"),
            "parse_log_b": run_kwargs.get("parse_log_b"),
            "n_dim_ge2": run_kwargs.get("n_dim_ge2"),
            "adopt_score_gate": run_kwargs.get("adopt_score_gate"),
            "sr_cascade_min_episode_gap": run_kwargs.get("sr_cascade_min_episode_gap"),
            "sr_census_sibling_harvest": run_kwargs.get("sr_census_sibling_harvest"),
            "sr_census_sibling_harvest_binary_mode": run_kwargs.get(
                "sr_census_sibling_harvest_binary_mode"
            ),
            "gap_mode_b": run_kwargs.get("gap_mode_b"),
        },
        "success": bool(result.get("success")),
        "terms_ok": bool(result.get("terms_ok")),
        "coeffs_ok": bool(result.get("coeffs_ok")),
        "expression": result.get("expression"),
        "elapsed_seconds": float(result.get("elapsed_seconds") or 0.0),
        "outer_wall_s": outer_wall,
        "halt_reason": result.get("halt_reason"),
        "sr_beam1_diversity_boost_cascade": result.get("sr_beam1_diversity_boost_cascade"),
        "cascade_fired": _cascade_fired_observe(result),
        "nrob_census_names_source": result.get("nrob_census_names_source"),
        "census_names": result.get("census_names"),
        "payload_terms": result.get("payload_terms"),
        "nrob_census_fires": result.get("nrob_census_fires"),
    }
    _hold_frac = run_kwargs.get("sr_mech_cmp_holdout_frac")
    if run_kwargs.get("sr_mech_final_holdout_cmp"):
        row["mech_final_holdout_cmp"] = True
        row["core_b"]["sr_mech_final_holdout_cmp"] = True
    _hold_margin = run_kwargs.get("sr_mech_cmp_holdout_margin")
    if _hold_margin is not None:
        row["mech_cmp_holdout_margin"] = float(_hold_margin)
        row["core_b"]["sr_mech_cmp_holdout_margin"] = float(_hold_margin)
    _scope_d = run_kwargs.get("sr_mech_guard_scope")
    if _scope_d is not None and str(_scope_d).strip():
        row["mech_guard_scope"] = str(_scope_d).strip()
        row["core_b"]["sr_mech_guard_scope"] = str(_scope_d).strip()
    for _sk in (
        "sibling_refit_used",
        "sibling_refit_usable",
        "sibling_fail_reason",
        "sibling_refit_expr",
        "gate_full_sib_aic",
        "gate_holdout_sib_aic",
        "gate_holdout_opp_aic",
        "gate_flip",
        "mech_cmp_holdout_n",
        "adopt_full_sib_aic",
        "adopt_holdout_sib_aic",
        "adopt_holdout_opp_aic",
        "adopt_flip",
        "mech_cmp_holdout_apply",
        "final_holdout_cmp_ran",
        "final_adopt_fail_reason",
        "final_adopt_rejected",
        "mech_guard_scope",
        "adopt_holdout_sib_mse",
        "adopt_holdout_opp_mse",
        "wrap_pre_expr",
        "row_source",
        "sibling_pool_n",
        "census_sibling_trigger",
        "sibling_seed_source",
        "sibling_seed_monomials",
        "wrap_atom_tokens",
        "noisy_wrap_atom_poly_trigger",
        "noisy_wrap_atom_poly_degree",
        "noisy_wrap_atom_poly_scope",
        "noisy_wrap_atom_poly_fired",
        "noisy_wrap_atom_poly_stat",
        "wrap_free_in_pair",
        "wrap_free_source",
        "wrap_free_lstsq",
        "wrap_free_seed_expr",
        "wrap_free_window_expr",
        "wrap_free_prune",
        "wrap_free_n_drops",
        "wrap_free_bases_before",
        "wrap_free_bases_after",
        "wrap_free_window_expr_pre_prune",
        "wrap_free_alphabet_clamp",
        "wrap_free_alphabet_n_atoms",
        "sibling_seed_dropped_nonpoly_n",
        "sibling_refit_prune_mode",
        "sibling_refit_prune_n_drops",
        "sibling_refit_aic_before_prune",
        "sibling_refit_aic_raw",
        "sibling_refit_aic_floor",
        "sibling_mse_sat",
        "noisy_sibling_aic_floor_mode",
        "noisy_sibling_aic_floor_rho",
        "sibling_md_one_term_guard_fired",
        "sibling_refit_prune_trace",
        "sibling_additive_bases_before",
        "sibling_additive_bases_after",
        "seed_scope_b",
        "sibling_seed_expr",
        "sibling_harvest_terms",
        "sibling_star_row_used",
        "sibling_mul_row_present",
        "holdout_nmse_sib",
        "holdout_nmse_opp",
    ):
        if _sk in result:
            row[_sk] = result[_sk]
        elif _hold_frac is not None and _sk not in row:
            row[_sk] = result.get(_sk)
    _cas = result.get("cascade_stats")
    if isinstance(_cas, dict):
        for _ck in (
            "best_known_expr",
            "final_pick_source",
            "window_expr",
            "window_aic",
            "episode_aic",
            "final_pick_md_reject",
            "nrob_carry_md_reject_mode",
            "nrob_carry_md_reject_n",
            "nrob_carry_md_reject_exprs",
            "final_pick_holdout_window_aic",
            "final_pick_holdout_episode_aic",
            "final_pick_holdout_window_mse",
            "final_pick_holdout_episode_mse",
            "final_pick_holdout_n",
            "redraw_adopt_floor_mode",
            "redraw_adopt_floor_eff",
            "redraw_adopt_null_aic",
            "redraw_adopt_floor_k",
            "retry_adopted",
            "redraws_used",
            "noisy_final_pick_trigger",
            "noisy_final_pick_stat",
            "noisy_final_pick_fired",
            "noisy_final_pick_eff_mode",
            "noisy_wrap_atom_poly_trigger",
            "noisy_wrap_atom_poly_stat",
            "noisy_wrap_atom_poly_fired",
            "noisy_wrap_atom_poly_degree",
            "noisy_wrap_atom_poly_scope",
            "wrap_free_in_pair",
            "wrap_free_source",
            "wrap_free_lstsq",
            "wrap_free_seed_expr",
            "wrap_free_window_expr",
            "wrap_free_prune",
            "wrap_free_n_drops",
            "wrap_free_bases_before",
            "wrap_free_bases_after",
            "wrap_free_window_expr_pre_prune",
            "wrap_free_alphabet_clamp",
            "wrap_free_alphabet_n_atoms",
            "wrap_atom_tokens",
            "sibling_seed_source",
            "sibling_seed_monomials",
            "sibling_refit_expr",
            "sibling_refit_used",
            "sibling_refit_usable",
            "sibling_fail_reason",
            "sibling_refit_attempted",
            "sibling_seed_expr",
            "sibling_refit_aic_raw",
            "sibling_refit_aic_floor",
            "sibling_mse_sat",
            "noisy_sibling_aic_floor_mode",
            "noisy_sibling_aic_floor_rho",
            "sibling_md_one_term_guard_fired",
            "bandproj_f",
            "bandproj_k_edge",
            "bandproj_kc",
            "bandproj_band_gate_fired",
        ):
            if _ck in _cas:
                row[_ck] = _cas.get(_ck)
        row["cascade_stats"] = dict(_cas)
    _stamps = getattr(tsn, "_BANDPROJ_LAST_STAMPS", None) or {}
    if isinstance(_stamps, dict):
        _cas_out = row.get("cascade_stats")
        if not isinstance(_cas_out, dict):
            _cas_out = {}
            row["cascade_stats"] = _cas_out
        for _sk in (
            "bandproj_f",
            "bandproj_k_edge",
            "bandproj_kc",
            "bandproj_band_gate_fired",
        ):
            if _sk in _stamps:
                if row.get(_sk) is None:
                    row[_sk] = _stamps[_sk]
                _cas_out.setdefault(_sk, _stamps[_sk])
        _p3 = getattr(tsn, "_PASS3_EMIT_REWARD_RETURN", None)
        if _p3 is not None and row.get("pass3_emit_reward_return") is None:
            row["pass3_emit_reward_return"] = _p3
            _cas_out.setdefault("pass3_emit_reward_return", _p3)
    _overlay_last_cascade_stats(row)
    _live_cas = row.get("cascade_stats")
    if isinstance(_live_cas, dict):
        for _ck in (
            "wrap_atom_tokens",
            "sibling_seed_source",
            "sibling_seed_monomials",
            "sibling_refit_expr",
            "sibling_refit_used",
            "sibling_refit_usable",
            "sibling_fail_reason",
            "sibling_refit_attempted",
            "sibling_seed_expr",
            "sibling_refit_aic_raw",
            "sibling_refit_aic_floor",
            "sibling_mse_sat",
            "noisy_sibling_aic_floor_mode",
            "noisy_sibling_aic_floor_rho",
            "sibling_md_one_term_guard_fired",
            "row_source",
        ):
            if _ck in _live_cas:
                row[_ck] = _live_cas.get(_ck)
    return row


def _rel_rmse(pred, ref, eps: float = 1e-12) -> float:
    pred_a = np.asarray(pred, dtype=np.float64).reshape(-1)
    ref_a = np.asarray(ref, dtype=np.float64).reshape(-1)
    return float(
        np.sqrt(np.mean((pred_a - ref_a) ** 2))
        / (np.sqrt(np.mean(ref_a ** 2)) + eps)
    )


def _squeeze_trailing_one(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr)
    if out.ndim >= 1 and out.shape[-1] == 1:
        return np.squeeze(out, axis=-1)
    return out


def _finite_mdbench_nmse(y_true, y_pred) -> tuple[float, bool]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    sanitized = bool(not np.all(np.isfinite(yp)))
    if sanitized:
        finite_ref = yt[np.isfinite(yt)]
        scale = float(np.nanmax(np.abs(finite_ref))) if finite_ref.size else 1.0
        fill = max(1.0, scale) * 1.0e6
        yp = np.nan_to_num(yp, nan=fill, posinf=fill, neginf=-fill)
    score = float(mdbench_nmse(yt, yp))
    if not np.isfinite(score):
        denom = float(np.sum(np.square(np.nan_to_num(yt, nan=0.0)))) + 1e-10
        score = float(np.sum(np.square(yp - np.nan_to_num(yt, nan=0.0))) / denom)
    if not np.isfinite(score):
        score = 1.0e12
    return score, sanitized


def _attach_noisy_scores(
    row: dict,
    *,
    stem: str,
    pde_name: str,
    fixed_terms: list[str],
) -> dict:
    digest = getattr(tsn, "_LAST_PREPARED_DERIV_DIGEST", None) or {}
    row["use_clean_data"] = digest.get("use_clean_data")
    row["noise_level"] = digest.get("noise_level")
    row["noisy_loss_profile"] = digest.get("noisy_loss_profile")
    row["cache_key"] = digest.get("cache_key")
    row["switches"] = digest.get("switches")
    row["collapse_guard"] = digest.get("collapse_guard")
    row["spectral_data_fit_value"] = digest.get("spectral_data_fit_value")
    clean_npz = DEFAULT_NPZ[stem]
    row["clean_npz"] = str(clean_npz)
    fields = digest.get("fields") or {}
    try:
        u_c, x_c, y_c, _z, t_c = load_mdbench_train(clean_npz, pde_name=pde_name)
        y_arr = None if y_c is None else np.asarray(y_c)
        is_2d = y_arr is not None and int(np.size(y_arr)) > 1
        fd = calculate_derivatives_finite_difference(
            u_c, x_c, y_arr if is_2d else None, t_c, bool(is_2d), quiet=True
        )
        deriv_rel_errs = {}
        deriv_norm_ratios = {}
        for term in list(fixed_terms) + ["ut"]:
            if term in fields and term in fd:
                pred_a = np.asarray(fields[term], dtype=np.float64).reshape(-1)
                ref_a = np.asarray(fd[term], dtype=np.float64).reshape(-1)
                deriv_rel_errs[term] = _rel_rmse(pred_a, ref_a)
                deriv_norm_ratios[term] = float(
                    np.sqrt(np.mean(pred_a ** 2))
                    / (np.sqrt(np.mean(ref_a ** 2)) + 1e-12)
                )
            else:
                deriv_rel_errs[term] = None
                deriv_norm_ratios[term] = None
        row["deriv_rel_errs"] = deriv_rel_errs
        row["deriv_norm_ratios"] = deriv_norm_ratios
        fields_raw = digest.get("fields_raw") or {}
        for _sk in (
            "bandproj_f",
            "bandproj_k_edge",
            "bandproj_kc",
            "bandproj_band_gate_fired",
        ):
            if _sk in digest:
                row[_sk] = digest[_sk]
        if "u" in fields:
            row["u_recon_rel_rmse"] = _rel_rmse(fields["u"], u_c)
        else:
            row["u_recon_rel_rmse"] = None
    except Exception as exc:
        row["deriv_rel_errs"] = None
        row["deriv_norm_ratios"] = None
        row["u_recon_rel_rmse"] = None
        row["deriv_quality_error"] = str(exc)

    expr = row.get("expression")
    if not expr:
        row["nmse"] = None
        row["expression_complexity"] = None
        return row
    try:
        row["expression_complexity"] = int(expression_complexity(expr))
    except Exception:
        row["expression_complexity"] = None
    try:
        data = np.load(clean_npz)
        t_all = np.asarray(data["t"], dtype=np.float64).reshape(-1)
        n_train = int(len(t_all) * MDBENCH_TRAIN_RATIO)
        x_all = np.asarray(data["x"], dtype=np.float64).reshape(-1)
        u_all = _squeeze_trailing_one(np.asarray(data["u"], dtype=np.float64))
        du_all = _squeeze_trailing_one(np.asarray(data["du"], dtype=np.float64))
        u_test = u_all[..., n_train:]
        du_test = du_all[..., n_train:]
        t_test = t_all[n_train:]
        y_pred_kwargs = {"pde_name": pde_name}
        if "y" in data:
            y_all = np.asarray(data["y"], dtype=np.float64).reshape(-1)
            if int(y_all.size) > 1:
                y_pred_kwargs["y"] = y_all
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            y_pred = predict_discovered_ut(
                expr, u_test, x_all, t_test, **y_pred_kwargs
            )
        y_pred = _squeeze_trailing_one(np.asarray(y_pred, dtype=np.float64))
        du_test = np.asarray(du_test, dtype=np.float64)
        nmse_val, sanitized = _finite_mdbench_nmse(du_test, y_pred)
        row["nmse"] = nmse_val
        row["nmse_nan"] = False
        row["nmse_overflow_sanitized"] = bool(sanitized)
    except Exception as exc:
        row["nmse"] = None
        row["nmse_error"] = str(exc)
    return row


def _should_load_denoiser_cache(
    pkl: Path | None, skip_load: bool = False
) -> bool:
    if skip_load or pkl is None:
        return False
    return Path(pkl).is_file()


def _nrob_cache_isolate_on(raw) -> bool:
    return str(raw or "off").strip().lower() == "on"


def _load_denoiser_cache(pkl, skip_load, isolate, *, log: bool):
    isolate_on = _nrob_cache_isolate_on(isolate)
    snapshot = {} if isolate_on else None
    if _should_load_denoiser_cache(pkl, bool(skip_load)):
        with Path(pkl).open("rb") as fh:
            loaded = pickle.load(fh)
        if isinstance(loaded, dict):
            tsn._denoiser_cache.update(loaded)
            if log:
                print(f"[cache] loaded {len(loaded)} key(s) from {pkl}")
            if isolate_on:
                snapshot = {
                    k: (dict(v) if isinstance(v, dict) else v)
                    for k, v in loaded.items()
                }
    elif pkl is not None and bool(skip_load) and log:
        print(f"[cache] skip-load; not reading {pkl}")
    return snapshot


def _dump_denoiser_cache(pkl, snapshot) -> None:
    if pkl is None:
        return
    pkl = Path(pkl)
    pkl.parent.mkdir(parents=True, exist_ok=True)
    if snapshot is None:
        payload = dict(tsn._denoiser_cache)
    with pkl.open("wb") as fh:
        pickle.dump(payload, fh)
    print(f"[cache] wrote {len(payload)} key(s) to {pkl}")


def _nrob_expr_deriv_atoms(expr) -> list:
    if expr is None:
        return []
    text = str(expr).strip()
    if not text or text.lower() == "none":
        return []
    out: list[str] = []
    seen: set[str] = set()
    for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        keep = tok == "u" or (
            len(tok) > 1 and tok[0] == "u" and set(tok[1:]) <= {"x"}
        )
        if keep and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _nrob_expr_scoped_activate(flag, full_rl, use_clean_data) -> bool:
    return bool(
        str(flag or "off").strip().lower() == "on" and bool(full_rl) and use_clean_data is False
    )


def _nrob_expr_scoped_rerun(expr, stamp=None) -> bool:
    atoms = _nrob_expr_deriv_atoms(expr)
    max_order = int(tsn._max_spatial_order(atoms))
    if max_order < 4:
        if isinstance(stamp, dict):
            stamp["order4_pass2_exception_active"] = False
            stamp.setdefault("order4_pass2_ran", False)
        return True
    allows = False
    try:
        allows = bool(tsn._nrob_sr_order4_pass2_exception_allows(stamp))
    except Exception:
        allows = False
        if isinstance(stamp, dict):
            stamp["order4_pass2_exception_active"] = False
            stamp["order4_pass2_gate_ok"] = False
    return bool(allows)


def _nrob_expr_scoped_should_rerun(expr, stamp, *, scope, u, pde_name, y_coords=None) -> bool:
    return _nrob_expr_scoped_rerun(expr, stamp)


def _nrob_atom_spatial_order(atom: str) -> int | None:
    s = str(atom or "").strip()
    if s == "u":
        return 0
    if len(s) > 1 and s[0] == "u" and set(s[1:]) <= {"x"}:
        return len(s) - 1
    return None


def _nrob_pass2_consistent(pass1_expr, pass2_expr) -> bool:
    p1 = _nrob_expr_deriv_atoms(pass1_expr)
    if not p1:
        return False
    orders = []
    for atom in p1:
        order = _nrob_atom_spatial_order(atom)
        if order is not None:
            orders.append((order, atom))
    if not orders:
        return False
    mx = max(order for order, _atom in orders)
    need = [atom for order, atom in orders if order == mx]
    have = set(_nrob_expr_deriv_atoms(pass2_expr))
    return all(atom in have for atom in need)


_NROB_EXPR_SCOPED_SELECTS = (
    "pass2",
    "consistent_else_pass1",
    "shared_aic_p2",
    "shared_aic_both",
)
_NROB_SHARED_AIC_CTX = ("crop", "live_full_grid")
_NROB_SHARED_AIC_TIE = ("pass1", "consistent")
_NROB_EDGE_CROP_CHOICES = ("off", "resid", "deriv")
_NROB_EDGE_CROP_SCOPES = ("pass2", "both")
_NROB_EDGE_CROP_LEVELS = ("off", "data")
_NROB_EDGE_CROP_RULES = ("kmed", "chi", "mad", "zmax")
_NROB_EDGE_CAP_FRAC = 0.1
_NROB_EDGE_MAD_SCALE = 1.4826
_NROB_EDGE_DERIV_SKIP = ("u", "x", "t", "dx", "dt")


def _nrob_edge_crop_on(activated, edge) -> bool:
    return bool(activated) and str(edge or "off").strip().lower() == "resid"


def _nrob_edge_data_stat(activated, edge, level):
    if str(level or "off").strip().lower() != "data":
        return None
    token = str(edge or "off").strip().lower()
    if _nrob_edge_crop_on(activated, token):
        return "resid"
    if bool(activated) and token == "deriv":
        return "deriv"
    return None


def _nrob_edge_flat_mask(nx: int, nt: int, m_left: int, m_right: int):
    nx_i = int(nx)
    nt_i = int(nt)
    left = int(m_left)
    right = int(m_right)
    if nx_i <= 0 or nt_i <= 0 or left < 0 or right < 0:
        return None
    if left == 0 and right == 0:
        return None
    if left + right >= nx_i:
        return None
    kept = nx_i - left - right
    if kept < 0.8 * nx_i:
        return None
    xs = np.arange(nx_i * nt_i, dtype=np.int64) // nt_i
    return (xs >= left) & (xs < nx_i - right)


def _nrob_on_off(raw) -> str:
    return "on" if str(raw or "off").strip().lower() == "on" else "off"


def _nrob_crop_2d_on(raw) -> bool:
    return _nrob_on_off(raw) == "on"


def _nrob_coerce_edge_cap_frac(raw):
    if raw is None:
        return float(_NROB_EDGE_CAP_FRAC)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float(_NROB_EDGE_CAP_FRAC)
    if not np.isfinite(val) or val <= 0.0 or val >= 0.5:
        return float(_NROB_EDGE_CAP_FRAC)
    return float(val)


def _nrob_edge_margin(
    denoised, noisy, k: float, rule: str = "kmed", z: float = 3.0, cap_frac=None
) -> dict:
    out = {
        "m": 0,
        "m_left": 0,
        "m_right": 0,
        "cap": 0,
        "median_r": None,
        "nx": 0,
        "nt": 0,
        "margin_nx": 0,
        "clean_used_to_choose": False,
        "scaled_noisy": False,
        "scaled_both": False,
        "rule": "kmed",
        "z": None,
        "cap_frac": float(_NROB_EDGE_CAP_FRAC),
        "clipped": False,
        "m_raw": 0,
        "s_chi": None,
        "s_mad": None,
        "s": None,
        "thr": None,
    }
    rule_s = str(rule or "kmed").strip().lower()
    if rule_s not in _NROB_EDGE_CROP_RULES:
        rule_s = "kmed"
    out["rule"] = rule_s
    try:
        z_f = float(z)
    except (TypeError, ValueError):
        z_f = float("nan")
    out["z"] = None if not np.isfinite(z_f) else float(z_f)
    den = np.asarray(denoised, dtype=np.float64)
    noisy_arr = np.asarray(noisy, dtype=np.float64)
    if den.ndim != 2 or noisy_arr.ndim != 2:
        return out
    nx, nt = int(den.shape[0]), int(den.shape[1])
    out["nx"] = nx
    out["nt"] = nt
    out["margin_nx"] = nx
    if nx <= 0 or nt <= 0 or int(noisy_arr.shape[0]) != nx:
        out["m"] = 0
        return out
    if int(noisy_arr.shape[1]) < nt:
        out["m"] = 0
        return out
    noisy_prefix = noisy_arr[:, :nt]
    std_d = float(np.std(den))
    std_n = float(np.std(noisy_prefix))
    if std_d > 0.0 and std_n > 0.0:
        noisy_prefix = (noisy_prefix - float(np.mean(noisy_prefix))) / std_n
        den = (den - float(np.mean(den))) / std_d
        out["scaled_noisy"] = True
        out["scaled_both"] = True
    resid = noisy_prefix - den
    r = np.sqrt(np.mean(resid * resid, axis=1))
    cap = int(np.floor(float(_NROB_EDGE_CAP_FRAC) * nx))
    out["cap_frac"] = float(_NROB_EDGE_CAP_FRAC)
    if cap_frac is not None:
        frac = _nrob_coerce_edge_cap_frac(cap_frac)
        cap = int(np.floor(float(frac) * int(nx)))
        out["cap_frac"] = float(frac)
    out["cap"] = cap
    if cap <= 0 or (nx - 2 * cap) <= 0:
        return out
    interior = r[cap : nx - cap]
    if interior.size == 0 or not np.any(np.isfinite(interior)):
        return out
    finite_interior = interior[np.isfinite(interior)]
    median_r = float(np.median(finite_interior))
    out["median_r"] = median_r
    if not np.isfinite(median_r):
        return out
    dev = np.abs(finite_interior - median_r)
    mad = float(np.median(dev)) if dev.size else float("nan")
    s_mad = float(_NROB_EDGE_MAD_SCALE) * mad
    s_chi = (
        float(median_r) / float(np.sqrt(2.0 * float(nt)))
        if nt > 0
        else float("nan")
    )
    out["s_chi"] = None if not np.isfinite(s_chi) else float(s_chi)
    out["s_mad"] = None if not np.isfinite(s_mad) else float(s_mad)
    if rule_s == "kmed":
        s_store = None
        thr = float(k) * float(median_r)
    else:
        if rule_s == "chi":
            s_used = s_chi
        elif rule_s == "mad":
            s_used = s_mad
        elif np.isfinite(s_chi) and np.isfinite(s_mad):
            s_used = max(float(s_chi), float(s_mad))
        else:
            s_used = float("nan")
        s_store = None if not np.isfinite(s_used) else float(s_used)
        if s_store is None or not np.isfinite(z_f) or float(z_f) <= 0.0:
            out["s"] = s_store
            return out
        thr = float(median_r) + float(z_f) * float(s_store)
    out["s"] = s_store
    if not np.isfinite(thr):
        return out
    out["thr"] = float(thr)
    thr = float(out["thr"])

    def _run(indices) -> int:
        count = 0
        for j in indices:
            val = float(r[j])
            if np.isfinite(val) and val > thr:
                count += 1
            else:
                break
        return count

    m_left = _run(range(cap))
    m_right = _run(range(nx - 1, nx - cap - 1, -1))
    m = int(min(cap, max(m_left, m_right)))
    out["m_left"] = int(m_left)
    out["m_right"] = int(m_right)
    out["m"] = m
    out["m_raw"] = int(m)
    out["clipped"] = bool(
        int(cap) > 0 and (int(m_left) == int(cap) or int(m_right) == int(cap))
    )
    return out


def _nrob_kept_floor(m, n, cap_frac) -> int:
    width = int(m)
    length = int(n)
    if width <= 0 or length <= 0:
        return 0


def _nrob_as_volume(val, nx: int, ny: int, nt: int):
    if not isinstance(val, np.ndarray):
        return None
    arr = np.asarray(val, dtype=np.float64)
    if arr.shape == (int(nx), int(ny), int(nt)):
        return arr
    n_flat = int(nx) * int(ny) * int(nt)
    if n_flat > 0 and int(arr.size) == n_flat:
        return arr.reshape(int(nx), int(ny), int(nt))
    return None


def _nrob_volume_shape(derivatives_dict, noisy):
    shape = None
    if isinstance(derivatives_dict, dict):
        raw = derivatives_dict.get("bandproj_u_shape")
    noisy_arr = np.asarray(noisy)
    noisy_shape = tuple(int(v) for v in noisy_arr.shape)
    if len(noisy_shape) == 3:
        return noisy_shape
    return None


def _nrob_deriv_edge_margin_ndim3(columns, nx, ny, nt, k, rule, z, cap_frac):
    frac = _nrob_coerce_edge_cap_frac(cap_frac)
    skip = set(_NROB_EDGE_DERIV_SKIP) | {"y", "z", "dy"}
    acc = {
        "x": {"m_left": 0, "m_right": 0, "cap": int(np.floor(frac * int(nx)))},
        "y": {"m_left": 0, "m_right": 0, "cap": int(np.floor(frac * int(ny)))},
    }
    n_columns = 0
    items = columns.items() if isinstance(columns, dict) else ()
    for name, val in items:
        key = str(name)
        if key in skip or key.startswith("bandproj_"):
            continue
        grid = _nrob_as_volume(val, int(nx), int(ny), int(nt))
        if grid is None:
            continue
        n_columns += 1
        x_2d = np.ascontiguousarray(grid.reshape(int(nx), int(ny) * int(nt)))
        y_2d = np.ascontiguousarray(
            np.transpose(grid, (1, 0, 2)).reshape(int(ny), int(nx) * int(nt))
        )
        info_x = _nrob_edge_margin(
            np.zeros_like(x_2d), x_2d, k, rule=rule, z=z, cap_frac=frac
        )
        info_y = _nrob_edge_margin(
            np.zeros_like(y_2d), y_2d, k, rule=rule, z=z, cap_frac=frac
        )
        acc["x"]["m_left"] = max(acc["x"]["m_left"], int(info_x.get("m_left") or 0))
        acc["x"]["m_right"] = max(acc["x"]["m_right"], int(info_x.get("m_right") or 0))
        acc["x"]["cap"] = int(info_x.get("cap") or acc["x"]["cap"])
        acc["y"]["m_left"] = max(acc["y"]["m_left"], int(info_y.get("m_left") or 0))
        acc["y"]["m_right"] = max(acc["y"]["m_right"], int(info_y.get("m_right") or 0))
        acc["y"]["cap"] = int(info_y.get("cap") or acc["y"]["cap"])

    def _finish(axis, length):
        cap_i = int(acc[axis]["cap"])
        left = int(acc[axis]["m_left"])
        right = int(acc[axis]["m_right"])
        m_raw = int(min(cap_i, max(left, right)))
        clipped = bool(cap_i > 0 and (left == cap_i or right == cap_i))
        applied = _nrob_kept_floor(m_raw, int(length), frac)
        if applied == 0:
            clipped = False
        return applied, m_raw, clipped, cap_i, left, right

    m_x, raw_x, clip_x, cap_x, left_x, right_x = _finish("x", nx)
    m_y, raw_y, clip_y, cap_y, left_y, right_y = _finish("y", ny)
    return {
        "m": int(max(m_x, m_y)),
        "m_x": int(m_x),
        "m_y": int(m_y),
        "m_x_raw": int(raw_x),
        "m_y_raw": int(raw_y),
        "m_left": int(left_x),
        "m_right": int(right_x),
        "m_y_left": int(left_y),
        "m_y_right": int(right_y),
        "clipped_x": bool(clip_x),
        "clipped_y": bool(clip_y),
        "cap": int(max(cap_x, cap_y)),
        "cap_x": int(cap_x),
        "cap_y": int(cap_y),
        "cap_frac": float(frac),
        "kept_frac_min": float(1.0 - 2.0 * float(frac)),
        "nx": int(nx),
        "ny": int(ny),
        "nt": int(nt),
        "n_columns": int(n_columns),
        "rule": str(rule or "kmed"),
        "z": _nrob_json_num(z),
        "clean_used_to_choose": False,
        "median_r": None,
    }


def _nrob_deriv_edge_margin(
    columns, nx: int, nt: int, k: float, rule: str, z: float, ny=None, cap_frac=None
) -> dict:
    if ny is not None:
        return _nrob_deriv_edge_margin_ndim3(
            columns, int(nx), int(ny), int(nt), k, rule, z, cap_frac
        )
    n_flat = int(nx) * int(nt)
    cap = int(np.floor(float(_NROB_EDGE_CAP_FRAC) * int(nx)))
    zeros = np.zeros((int(nx), int(nt)), dtype=np.float64)
    best = None
    applied = 0
    max_left = 0
    max_right = 0
    n_columns = 0
    items = columns.items() if isinstance(columns, dict) else ()
    for name, val in items:
        key = str(name)
        if key in _NROB_EDGE_DERIV_SKIP or key.startswith("bandproj_"):
            continue
        if not isinstance(val, np.ndarray):
            continue
        flat = np.asarray(val, dtype=np.float64).reshape(-1)
        if int(flat.shape[0]) != n_flat:
            continue
        info = _nrob_edge_margin(
            zeros, flat.reshape(int(nx), int(nt)), k, rule=rule, z=z
        )
        n_columns += 1
        m_i = int(info.get("m") or 0)
        max_left = max(max_left, int(info.get("m_left") or 0))
        max_right = max(max_right, int(info.get("m_right") or 0))
        if info.get("cap") is not None:
            cap = int(info.get("cap") or 0)
        if best is None or m_i >= applied:
            applied = m_i
            best = info
    if best is None:
        empty = _nrob_edge_margin(
            np.zeros((0, 0)), np.zeros((0, 0)), k, rule=rule, z=z
        )
        empty["nx"] = int(nx)
        empty["nt"] = int(nt)
        empty["cap"] = int(cap)
        empty["m"] = 0
        empty["n_columns"] = 0
        return empty
    out = dict(best)
    out["m"] = int(applied)
    out["m_left"] = int(max_left)
    out["m_right"] = int(max_right)
    out["cap"] = int(cap)
    out["n_columns"] = int(n_columns)
    return out


def _nrob_json_num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return float(number)


def _nrob_slice_field_array(arr, m: int, nx: int, nt: int):
    if m <= 0 or not isinstance(arr, np.ndarray):
        return None
    if arr.ndim == 2 and int(arr.shape[0]) == int(nx) and int(arr.shape[1]) == int(nt):
        return np.ascontiguousarray(arr[int(m) : int(nx) - int(m), :])


def _nrob_slice_x_coords(x_coords, m: int, nx: int):
    if x_coords is None or m <= 0:
        return None
    arr = np.asarray(x_coords)
    if arr.ndim >= 1 and int(arr.shape[0]) == int(nx):
        return np.ascontiguousarray(arr[int(m) : int(nx) - int(m)])
    return None


def _nrob_slice_episode_1d(derivatives_dict, u_original, x_coords, m: int, nx: int, nt: int, pde_name: str):
    if int(m) <= 0:
        return {
            "applied": False,
            "derivatives_dict": derivatives_dict,
            "u_original": u_original,
            "x_coords": x_coords,
            "field_shape": tuple(int(v) for v in np.asarray(u_original).shape),
            "unchanged_keys": [],
        }
    new_deriv = dict(derivatives_dict)
    unchanged = []
    u_was_sliced = False
    for key, val in derivatives_dict.items():
        if str(key).startswith("bandproj_"):
            continue
        sliced = _nrob_slice_field_array(val, int(m), int(nx), int(nt))
        new_deriv[key] = sliced
        if str(key) == "u":
            u_was_sliced = True
    u_sliced = _nrob_slice_field_array(
        np.asarray(u_original), int(m), int(nx), int(nt)
    )
    x_sliced = _nrob_slice_x_coords(x_coords, int(m), int(nx))
    if u_sliced is None or not u_was_sliced:
        return {
            "applied": False,
            "derivatives_dict": derivatives_dict,
            "u_original": u_original,
            "x_coords": x_coords,
            "field_shape": tuple(int(v) for v in np.asarray(u_original).shape),
            "unchanged_keys": unchanged,
        }
    if x_sliced is None:
        unchanged.append("x_coords")
        x_out = x_coords
    else:
        x_out = x_sliced
    field_shape = tsn._field_shape_for_pde(u_sliced, pde_name)
    return {
        "applied": True,
        "derivatives_dict": new_deriv,
        "u_original": u_sliced,
        "x_coords": x_out,
        "field_shape": tuple(int(v) for v in field_shape),
        "unchanged_keys": unchanged,
    }


def _nrob_data_edge_stamp(info: dict, extra: dict) -> dict:
    shape_before = extra.get("field_shape_before")
    shape_after = extra.get("field_shape_after")
    return {
        "m": int(info.get("m") or 0),
        "m_left": info.get("m_left"),
        "m_right": info.get("m_right"),
        "cap": info.get("cap"),
        "cap_frac": float(_NROB_EDGE_CAP_FRAC),
        "median_r": _nrob_json_num(info.get("median_r")),
        "s_chi": _nrob_json_num(info.get("s_chi")),
        "s_mad": _nrob_json_num(info.get("s_mad")),
        "s": _nrob_json_num(info.get("s")),
        "thr": _nrob_json_num(info.get("thr")),
        "z": _nrob_json_num(info.get("z")),
        "rule": info.get("rule"),
        "nx": int(info.get("nx") or 0),
        "nt": int(info.get("nt") or 0),
        "field_shape_before": None
        if shape_before is None
        else [int(v) for v in shape_before],
        "field_shape_after": None
        if shape_after is None
        else [int(v) for v in shape_after],
        "wrap_stat_full": _nrob_json_num(extra.get("wrap_stat_full")),
        "wrap_stat_cropped": _nrob_json_num(extra.get("wrap_stat_cropped")),
        "wrap_fired_full": extra.get("wrap_fired_full"),
        "wrap_fired_cropped": extra.get("wrap_fired_cropped"),
        "clean_used_to_choose": False,
        "unchanged_keys": list(extra.get("unchanged_keys") or []),
        "applied": bool(extra.get("applied")),
    }


def _nrob_apply_ndim3_deriv_crop(
    *,
    derivatives_dict,
    u_original,
    x_coords,
    y_coords,
    field_shape,
    est,
    rule: str,
    z: float,
    k: float,
    cap_frac,
):
    shape_before = tuple(int(v) for v in field_shape)
    noisy = np.asarray(u_original)
    shape = _nrob_volume_shape(derivatives_dict, noisy)
    frac = _nrob_coerce_edge_cap_frac(cap_frac)

    def _finish_idle(margins):
        info = {
            "m": 0,
            "m_left": 0 if not isinstance(margins, dict) else int(margins.get("m_left") or 0),
            "m_right": 0 if not isinstance(margins, dict) else int(margins.get("m_right") or 0),
            "cap": 0 if not isinstance(margins, dict) else int(margins.get("cap") or 0),
            "median_r": None,
            "nx": 0 if not isinstance(margins, dict) else int(margins.get("nx") or 0),
            "nt": 0 if not isinstance(margins, dict) else int(margins.get("nt") or 0),
            "rule": rule,
            "z": z,
        }
        stamp = _nrob_data_edge_stamp(
            info,
            {
                "field_shape_before": shape_before,
                "field_shape_after": shape_before,
                "applied": False,
                "unchanged_keys": [],
            },
        )
        stamp["m"] = 0
        stamp["m_x"] = 0
        stamp["m_y"] = 0
        stamp["cap_frac"] = float(frac)
        stamp["kept_frac_min"] = float(1.0 - 2.0 * float(frac))
        stamp["clean_used_to_choose"] = False
        stamp["statistic"] = "deriv"
        if isinstance(margins, dict):
            stamp["m_x_raw"] = int(margins.get("m_x_raw") or 0)
            stamp["m_y_raw"] = int(margins.get("m_y_raw") or 0)
            stamp["clipped_x"] = False
            stamp["clipped_y"] = False
            stamp["ny"] = margins.get("ny")
            stamp["n_columns"] = int(margins.get("n_columns") or 0)
            stamp["cap_x"] = margins.get("cap_x")
            stamp["cap_y"] = margins.get("cap_y")
        tsn._NROB_DATA_EDGE_CROP_LAST = stamp
        return {
            "applied": False,
            "derivatives_dict": derivatives_dict,
            "u_original": u_original,
            "x_coords": x_coords,
            "field_shape": field_shape,
        }

    if shape is None:
        return _finish_idle(None)
    nx, ny, nt = (int(shape[0]), int(shape[1]), int(shape[2]))
    margins = _nrob_deriv_edge_margin(
        derivatives_dict, nx, nt, k, rule, z, ny=ny, cap_frac=frac
    )
    m_x = int(margins.get("m_x") or 0)
    m_y = int(margins.get("m_y") or 0)
    if m_x == 0 and m_y == 0:
        return _finish_idle(margins)


def _nrob_crop_full_grid_context(ctx, *, k=2.0, rule="zmax", z=3.0, cap_frac=None):
    if not isinstance(ctx, dict):
        return ctx, {"applied": False, "m_x": 0, "m_y": 0, "clean_used_to_choose": False}
    try:
        shape = tuple(int(v) for v in list(ctx.get("bandproj_u_shape")))
    except (TypeError, ValueError):
        shape = None
    if not shape or len(shape) != 3:
        return ctx, {
            "applied": False,
            "m_x": 0,
            "m_y": 0,
            "reason": "ndim",
            "clean_used_to_choose": False,
        }
    nx, ny, nt = (int(shape[0]), int(shape[1]), int(shape[2]))
    locals_in = ctx.get("safe_locals") if isinstance(ctx.get("safe_locals"), dict) else {}
    margins = _nrob_deriv_edge_margin(
        locals_in, nx, nt, k, rule, z, ny=ny, cap_frac=cap_frac
    )
    m_x = int(margins.get("m_x") or 0)
    m_y = int(margins.get("m_y") or 0)
    stamp = dict(margins)
    stamp["clean_used_to_choose"] = False
    stamp["statistic"] = "deriv"
    stamp["field_shape_before"] = [nx, ny, nt]
    if m_x == 0 and m_y == 0:
        stamp["applied"] = False
        stamp["field_shape_after"] = [nx, ny, nt]
        return ctx, stamp


def _nrob_apply_data_edge_crop(
    *,
    derivatives_dict,
    u_original,
    x_coords,
    field_shape,
    pde_name,
    est,
    rule: str,
    z: float,
    k: float,
    statistic: str = "resid",
    crop_2d="off",
    cap_frac=None,
    y_coords=None,
):
    if (
        _nrob_crop_2d_on(crop_2d)
        and str(statistic or "resid").strip().lower() == "deriv"
        and isinstance(derivatives_dict, dict)
        and np.asarray(u_original).ndim == 3
    ):
        return _nrob_apply_ndim3_deriv_crop(
            derivatives_dict=derivatives_dict,
            u_original=u_original,
            x_coords=x_coords,
            y_coords=y_coords,
            field_shape=field_shape,
            est=est,
            rule=rule,
            z=z,
            k=k,
            cap_frac=cap_frac,
        )
    shape_before = tuple(int(v) for v in field_shape)
    noisy = np.asarray(u_original)
    empty = _nrob_edge_margin(
        np.zeros((0, 0)), np.zeros((0, 0)), k, rule=rule, z=z
    )
    nx, nt = int(noisy.shape[0]), int(noisy.shape[1])
    den = derivatives_dict.get("u")
    den_arr = None if den is None else np.asarray(den, dtype=np.float64)
    if den_arr is not None and int(den_arr.size) == nx * nt:
        den_arr = den_arr.reshape(nx, nt)
    else:
        den_arr = np.zeros((0, 0), dtype=np.float64)
    stat = str(statistic or "resid").strip().lower()
    if stat not in ("resid", "deriv"):
        stat = "resid"
    info = _nrob_edge_margin(den_arr, noisy, k, rule=rule, z=z)
    if stat == "deriv":
        info = _nrob_deriv_edge_margin(derivatives_dict, nx, nt, k, rule, z)
    model = getattr(est, "model", None)
    trigger = getattr(model, "noisy_wrap_atom_poly_trigger", "off")
    wrap_full = tsn._noisy_wrap_atom_poly_resolve(trigger, noisy)
    stat_full = wrap_full.get("noisy_wrap_atom_poly_stat")
    if stat_full is None:
        stat_full = tsn._noisy_final_pick_stat(noisy)
    m = int(info.get("m") or 0)
    mask = None if m <= 0 else _nrob_edge_flat_mask(nx, nt, m, m)
    if mask is None:
        m = 0
    sliced = _nrob_slice_episode_1d(
        derivatives_dict, u_original, x_coords, m, nx, nt, pde_name
    )
    applied = bool(sliced.get("applied"))
    if applied:
        stat_cropped = tsn._noisy_final_pick_stat(sliced["u_original"])
        wrap_cropped = tsn._noisy_wrap_atom_poly_resolve(trigger, sliced["u_original"])
        if model is not None:
            model._u_field = sliced["u_original"]
            model.noisy_wrap_atom_poly_fired = bool(
                wrap_cropped.get("noisy_wrap_atom_poly_fired")
            )
        fired_cropped = bool(wrap_cropped.get("noisy_wrap_atom_poly_fired"))
        shape_after = sliced["field_shape"]
    else:
        stat_cropped = stat_full
        fired_cropped = bool(wrap_full.get("noisy_wrap_atom_poly_fired"))
        shape_after = shape_before
        sliced = {
            "applied": False,
            "derivatives_dict": derivatives_dict,
            "u_original": u_original,
            "x_coords": x_coords,
            "field_shape": field_shape,
            "unchanged_keys": sliced.get("unchanged_keys") or [],
        }
    stamp = _nrob_data_edge_stamp(
        info,
        {
            "field_shape_before": shape_before,
            "field_shape_after": shape_after,
            "wrap_stat_full": stat_full,
            "wrap_stat_cropped": stat_cropped,
            "wrap_fired_full": bool(wrap_full.get("noisy_wrap_atom_poly_fired")),
            "wrap_fired_cropped": fired_cropped,
            "applied": applied,
            "unchanged_keys": sliced.get("unchanged_keys") or [],
        },
    )
    if not applied:
        stamp["m"] = 0
    if stat == "deriv":
        stamp["statistic"] = "deriv"
        stamp["n_columns"] = int(info.get("n_columns") or 0)
    tsn._NROB_DATA_EDGE_CROP_LAST = stamp
    return sliced


def _nrob_edge_crop_position_token(raw) -> str:
    token = str(raw or "pre_refresh").strip().lower()
    return "post_refresh" if token == "post_refresh" else "pre_refresh"


@contextmanager
def _nrob_data_edge_crop_arm(
    rule: str,
    z: float,
    k: float,
    statistic: str = "resid",
    position: str = "pre_refresh",
    crop_2d="off",
    cap_frac=None,
):

    def _fn(
        *,
        derivatives_dict,
        u_original,
        x_coords,
        field_shape,
        pde_name,
        est,
        y_coords=None,
    ):
        return _nrob_apply_data_edge_crop(
            derivatives_dict=derivatives_dict,
            u_original=u_original,
            x_coords=x_coords,
            field_shape=field_shape,
            pde_name=pde_name,
            est=est,
            rule=rule,
            z=z,
            k=k,
            statistic=statistic,
            crop_2d=crop_2d,
            cap_frac=cap_frac,
            y_coords=y_coords,
        )

    tsn.set_nrob_edge_crop_position(position)
    tsn.set_nrob_data_edge_crop_fn(_fn)
    try:
        yield
    finally:
        tsn.set_nrob_data_edge_crop_fn(None)
        tsn.set_nrob_edge_crop_position("pre_refresh")


def _nrob_take_data_edge_stamp():
    stamp = getattr(tsn, "_NROB_DATA_EDGE_CROP_LAST", None)
    tsn._NROB_DATA_EDGE_CROP_LAST = None
    if not isinstance(stamp, dict):
        return None
    return dict(stamp)


def _nrob_fill_edge_obs(stamp: dict, obs) -> None:
    if stamp.get("edge_m") is not None:
        return
    if not isinstance(obs, dict) or obs.get("m") is None:
        return
    stamp["edge_m"] = obs.get("m")
    stamp["edge_m_left"] = obs.get("m_left")
    stamp["edge_m_right"] = obs.get("m_right")
    stamp["edge_cap"] = obs.get("cap")
    stamp["edge_median_r"] = obs.get("median_r")
    stamp["edge_margin_nx"] = obs.get("nx")


def _nrob_shared_aic_ctx_mode(flag) -> str:
    mode = str(flag or "crop").strip().lower()
    if mode not in _NROB_SHARED_AIC_CTX:
        return "crop"
    return mode


def _nrob_shared_aic_tie_mode(flag) -> str:
    mode = str(flag or "pass1").strip().lower()
    if mode not in _NROB_SHARED_AIC_TIE:
        return "pass1"
    return mode


def _nrob_snap_full_ctx(snap):
    if not isinstance(snap, dict):
        return None
    ctx = snap.get("full_ctx")
    return ctx if isinstance(ctx, dict) else None


def _nrob_note_identity(rec) -> tuple:
    if not isinstance(rec, dict):
        return (None, None, None)
    kc = rec.get("kc")
    if isinstance(kc, list):
        kc_key = tuple(kc)
    else:
        kc_key = kc
    return (rec.get("n_points"), kc_key, rec.get("ut_quantile"))


def _nrob_live_snap_digest(snap) -> tuple:
    notes = []
    if isinstance(snap, dict) and isinstance(snap.get("notes"), list):
        notes = [rec for rec in snap["notes"] if isinstance(rec, dict)]
    n_distinct = len({_nrob_note_identity(rec) for rec in notes})
    ctx = _nrob_snap_full_ctx(snap)
    if ctx is None or not notes:
        return None, n_distinct
    last = notes[-1]
    kc = last.get("kc")
    fp = {
        "n_points": last.get("n_points"),
        "kc": list(kc) if isinstance(kc, list) else kc,
        "ut_quantile": last.get("ut_quantile"),
    }
    return fp, n_distinct


def _nrob_log_live_snap(stamp: dict, prefix: str, snap) -> None:
    fp, n_distinct = _nrob_live_snap_digest(snap)
    stamp[f"{prefix}_ctx_fingerprint"] = fp
    stamp[f"{prefix}_ctx_n_distinct"] = n_distinct


def _nrob_expr_scoped_blank(
    flag: str,
    select: str,
    edge: str = "off",
    edge_k: float = 2.0,
    edge_scope: str = "pass2",
    edge_level: str = "off",
    edge_rule: str = "kmed",
    edge_z: float = 3.0,
    shared_aic_ctx: str = "crop",
    shared_aic_tie: str = "pass1",
) -> dict:
    return {
        "flag": flag,
        "select": select,
        "activated": False,
        "pass1_expression": None,
        "pass1_cache_key": None,
        "pass1_terms_ok": None,
        "trigger_atoms": [],
        "trigger_max_order": None,
        "rerun": False,
        "pass2_expression": None,
        "pass2_cache_key": None,
        "pass2_terms_ok": None,
        "pass2_atoms": [],
        "pass2_max_order": None,
        "pass1_nrob_census_names_source": None,
        "pass1_census_names": None,
        "pass1_payload_terms": None,
        "pass1_nrob_census_fires": None,
        "pass2_nrob_census_names_source": None,
        "pass2_census_names": None,
        "pass2_payload_terms": None,
        "pass2_nrob_census_fires": None,
        "selected": "pass1",
        "edge_crop": edge,
        "edge_crop_k": float(edge_k),
        "edge_crop_scope": edge_scope,
        "edge_level": edge_level,
        "edge_rule": edge_rule,
        "edge_z": float(edge_z),
        "edge_pass1": None,
        "edge_pass2": None,
        "edge_m": None,
        "edge_m_left": None,
        "edge_m_right": None,
        "edge_cap": None,
        "edge_median_r": None,
        "edge_margin_nx": None,
        "clean_used_to_choose": False,
        "shared_aic": None,
        "shared_aic_ctx": _nrob_shared_aic_ctx_mode(shared_aic_ctx),
        "shared_aic_tie": _nrob_shared_aic_tie_mode(shared_aic_tie),
        "pass1_ctx_fingerprint": None,
        "pass2_ctx_fingerprint": None,
        "pass1_ctx_n_distinct": None,
        "pass2_ctx_n_distinct": None,
        "nrob_noisy_hf_sr_order4_pass2_when_multiterm": "off",
        "order4_pass2_exception_active": False,
        "order4_pass2_hf_fired": False,
        "order4_pass2_ran": False,
        "order4_pass2_gate_multiterm_n": 0,
        "order4_pass2_gate_product_n": 0,
        "order4_pass2_gate_atom_n": 0,
        "order4_pass2_gate_ok": False,
        "nrob_noisy_hf_sr_clear_product_prune_protect": "off",
        "nrob_noisy_hf_sr_residual_dual_hypothesis_protect": "off",
        "nrob_dual_hyp": "off",
        "nrob_dual_hyp_active": False,
        "nrob_dual_hyp_winner": None,
        "nrob_dual_hyp_offered_both": False,
        "nrob_dual_hyp_coord_leaf_skipped_n": 0,
        "nrob_noisy_hf_sr_dual_hyp_atoms_pick_pressure": "off",
        "nrob_dual_hyp_atoms_prepick_protect": "all",
        "nrob_dual_hyp_same_scorer": "off",
        "nrob_dual_hyp_h_atoms_prepick_ranked0": None,
        "nrob_dual_hyp_h_atoms_aic_context": None,
        "nrob_dual_hyp_h_prod_aic_context": None,
        "nrob_pick_pressure": "off",
        "nrob_pick_pressure_active": False,
        "nrob_pick_pressure_margin_prefer_h_atoms": False,
        "nrob_pick_pressure_h_prod_ret_built": False,
        "nrob_pick_pressure_restored_clear_atoms_n": 0,
        "nrob_noisy_hf_sr_dual_hyp_winner_apply_commit": "off",
        "nrob_winner_apply": "off",
        "nrob_winner_apply_committed": False,
        "nrob_winner_apply_role": None,
        "nrob_winner_apply_pre_expr": None,
        "nrob_winner_apply_post_expr": None,
        "nrob_noisy_hf_sr_eiv_uhat_target_aic_pick": "off",
        "nrob_noisy_hf_sr_committed_atoms_hygiene": "off",
        "nrob_noisy_hf_sr_eiv_lambda_unit_scale_pick": "off",
        "nrob_noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene": "off",
        "nrob_noisy_hf_sr_organic_product_ledger_merge": "off",
        "nrob_noisy_hf_sr_clear_product_prefer_state_order1": "off",
        "nrob_noisy_hf_sr_product_protect_residual_clear_order2_coprod": "off",
        "nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic": "off",
        "nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit": "off",
        "nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer": "off",
        "nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer": "off",
        "nrob_noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic": "off",

        "nrob_eiv_uhat_target_armed": False,
        "nrob_eiv_uhat_target_fired": False,
        "nrob_eiv_uhat_target_chose": False,
        "nrob_eiv_uhat_target_lambda_min": None,
        "nrob_eiv_noisy_ut_lambda_min": None,
        "nrob_eiv_lambda_pathological": False,
        "nrob_eiv_committed_support_refit": False,
        "nrob_eiv_committed_role": None,
        "nrob_band_final_honored_dual_winner": False,
        "nrob_noisy_hf_sr_force_drop_nonprotected_clear_products": "off",
        "nrob_noisy_hf_sr_force_drop_nonprotected_clear_atoms": "off",
        "nrob_noisy_hf_sr_post_drop_fullgrid_relstsq": "off",
        "nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq": "off",
        "nrob_force_drop_nonprotected_clear": "off",
        "nrob_force_drop_nonprotected_clear_fired": False,
        "nrob_force_drop_nonprotected_clear_n": 0,
        "nrob_force_drop_nonprotected_clear_atoms": "off",
        "nrob_force_drop_nonprotected_clear_atoms_fired": False,
        "nrob_force_drop_nonprotected_clear_atoms_n": 0,
        "nrob_post_drop_fullgrid_relstsq": "off",
        "nrob_post_drop_fullgrid_relstsq_fired": False,
        "nrob_audit_relstsq_fired": False,
        "nrob_post_drop_resid_gtls_relstsq": "off",
        "nrob_post_drop_resid_gtls_relstsq_fired": False,
        "nrob_eiv_relstsq_fired": False,
        "nrob_eiv_relstsq_armed": False,
        "nrob_clear_prune_protect_hf_fired": False,
        "nrob_clear_prune_protect_active": False,
        "nrob_clear_prune_protect_protected_n": 0,
        "nrob_clear_prune_protect_offered": False,
    }


def _nrob_snapshot_pass(raw) -> dict:
    expr = None
    terms_ok = None
    if isinstance(raw, dict):
        expr = raw.get("expression")
        if "terms_ok" in raw:
            terms_ok = bool(raw.get("terms_ok"))
    digest = getattr(tsn, "_LAST_PREPARED_DERIV_DIGEST", None) or {}
    cache = digest.get("cache_key") if isinstance(digest, dict) else None
    switches = {}
    if isinstance(digest, dict) and isinstance(digest.get("switches"), dict):
        switches = digest["switches"]
    atoms = _nrob_expr_deriv_atoms(expr)
    order = None
    if atoms:
        order = int(tsn._max_spatial_order(atoms))
    return {
        "expression": None if expr is None else str(expr),
        "terms_ok": terms_ok,
        "cache_key": None if cache is None else str(cache),
        "atoms": atoms,
        "max_order": order,
        "denoise": {
            "spectral_weight": switches.get("spectral_weight"),
            "full_spectral_every_n_steps": switches.get(
                "full_spectral_every_n_steps"
            ),
            "noisy_denoise_fast_loader": switches.get(
                "noisy_denoise_fast_loader"
            ),
            "noisy_denoiser_cache_hit": switches.get(
                "noisy_denoiser_cache_hit"
            ),
        },
    }


def _nrob_halt_func_table():
    return {
        "np": np,
        "pi": np.pi,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "arctan": np.arctan,
        "exp": np.exp,
        "log": np.log,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "Abs": np.abs,
        "e": np.e,
    }


def _nrob_halt_coords_from_shape(shape):
    dims = tuple(int(item) for item in shape)
    n_spatial = len(dims) - 1
    if n_spatial <= 1:
        return None, None
    y_coords = np.arange(int(dims[1]), dtype=np.float64)
    z_coords = None
    if n_spatial >= 3:
        z_coords = np.arange(int(dims[2]), dtype=np.float64)
    return y_coords, z_coords


def _nrob_halt_plain_copy(value, depth=0):
    if depth > 6:
        return None
    if value is None or isinstance(value, (bool, str, int, float)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return None
        return np.array(value, copy=True)
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if callable(item):
                continue
            copied = _nrob_halt_plain_copy(item, depth + 1)
            if copied is None and item is not None:
                continue
            out[key] = copied
        return out
    if isinstance(value, (list, tuple)):
        items = []
        for item in value:
            if callable(item):
                continue
            copied = _nrob_halt_plain_copy(item, depth + 1)
            if copied is None and item is not None:
                return None
            items.append(copied)
        return tuple(items) if isinstance(value, tuple) else items
    return None


def _nrob_halt_prepare_context(record):
    if not isinstance(record, dict):
        raise RuntimeError("halt_context_missing")
    if record.get("bandproj_u_shape") is None:
        raise RuntimeError("halt_shape_missing")
    ctx = {}
    for key, val in record.items():
        if callable(val):
            continue
        copied = _nrob_halt_plain_copy(val)
        if copied is None and val is not None:
            continue
        ctx[key] = copied
    if not isinstance(ctx.get("safe_globals"), dict):
        ctx["safe_globals"] = {"__builtins__": {}}
    elif "__builtins__" not in ctx["safe_globals"]:
        ctx["safe_globals"]["__builtins__"] = {}
    locs = ctx.get("safe_locals")
    if not isinstance(locs, dict):
        raise RuntimeError("halt_safe_locals_missing")
    for name, value in _nrob_halt_func_table().items():
        if name not in locs:
            locs[name] = value
    y_coords, z_coords = _nrob_halt_coords_from_shape(ctx["bandproj_u_shape"])
    return ctx, y_coords, z_coords


def _episode_sr_support_stamp(stamp, flag) -> None:
    if str(flag or "off").strip().lower() != "subset":
        return
    if not isinstance(stamp, dict):
        return
    if not stamp.get("halt_final_pick_called_reconcile"):
        stamp["episode_sr_support_skip"] = "no_reconcile"
        return
    if stamp.get("final_pick_source") != "episode":
        stamp["episode_sr_support_skip"] = "not_episode"
        return
    cand = stamp.get("nrob_sr_emitted_bases_candidate")
    if not isinstance(cand, dict):
        stamp["episode_sr_support_skip"] = "candidate_missing"
        return
    if cand.get("pool_kind") != "sr_emitted_bases":
        stamp["episode_sr_support_skip"] = "candidate_pool"
        return
    existing = stamp.get("pool_kind")
    if existing not in (None, ""):
        stamp["episode_sr_support_skip"] = "pool_already_set"
        return
    bases_raw = cand.get("nrob_final_cmode_bases_after")
    if not isinstance(bases_raw, list) or not bases_raw:
        bases_raw = stamp.get("nrob_final_cmode_bases_after")
    if not isinstance(bases_raw, list) or not bases_raw:
        stamp["episode_sr_support_skip"] = "bases_missing"
        return
    try:
        parsed = tsn._parse_add_bases(stamp.get("episode_expr"))
    except Exception:
        stamp["episode_sr_support_skip"] = "parse_empty"
        return
    keys = []
    failed = False
    for basis in parsed or []:
        key = tsn._nrob_sr_norm_basis_key(str(basis))
        if (not key) or key == "1":
            failed = True
            continue
        keys.append(key)
    uniq = sorted(set(keys))
    if failed or not uniq:
        stamp["episode_sr_support_skip"] = "parse_empty"
        return
    allowed = set()
    for name in bases_raw:
        allowed_key = tsn._nrob_sr_norm_basis_key(str(name))
        if allowed_key:
            allowed.add(allowed_key)
    if not set(uniq) <= allowed:
        stamp["episode_sr_support_skip"] = "basis_outside"
        return
    stamp["pool_kind"] = "sr_emitted_bases"
    stamp["pool_kind_source"] = "episode_sr_support"
    stamp["episode_sr_support_bases"] = uniq


def _nrob_halt_final_pick(
    result,
    stamp,
    *,
    flag="off",
    trigger=None,
    u_field=None,
    full_ctx=None,
    aic_ctx=None,
    use_live_holder=False,
    episode_sr_support_stamp="off",
):
    if str(flag or "off").strip().lower() != "on":
        return result
    if not isinstance(stamp, dict):
        return result
    key = ""
    if not key:
        key = "aic_eval"
    if key not in ("full_grid", "aic_eval"):
        stamp["halt_final_pick_skip"] = "context_key_missing"
        return result
    stamp["halt_final_pick_context"] = key
    mode, nfp = tsn._noisy_final_pick_resolve(trigger, u_field, None)
    stamp["halt_final_pick_eff_mode"] = mode
    if isinstance(nfp, dict):
        stamp["halt_final_pick_fired"] = bool(nfp.get("noisy_final_pick_fired"))
    if str(mode) != "window_aic":
        return result
    if use_live_holder:
        snap = tsn.nrob_live_full_grid_snapshot()
        full_ctx = snap.get("full_ctx")
        aic_ctx = snap.get("aic_eval_context")
    raw = full_ctx if key == "full_grid" else aic_ctx
    shape_source = None
    try:
        ctx, y_coords, z_coords = _nrob_halt_prepare_context(raw)
    except Exception as exc:
        stamp["halt_final_pick_skip"] = str(exc)
        return result
    if shape_source is not None:
        stamp["halt_shape_source"] = shape_source
    cand = stamp.get("nrob_sr_emitted_bases_candidate")
    window_expr = cand.get("expr") if isinstance(cand, dict) else None
    episode_expr = _nrob_snapshot_pass(result).get("expression")
    margin_value = 0.0
    try:
        chosen, rec = tsn._reconcile_final_pick(
            "window_aic",
            margin_value,
            window_expr,
            episode_expr,
            ctx,
            selectable_term_names=None,
            y_coords=y_coords,
        )
    except Exception as exc:
        stamp["halt_final_pick_skip"] = str(exc)
        if isinstance(episode_expr, str) and episode_expr.strip():
            stamp["episode_expr"] = episode_expr
        return result
    if isinstance(rec, dict):
        stamp["episode_expr"] = rec.get("episode_expr")
        stamp["window_expr"] = rec.get("window_expr")
        stamp["window_aic"] = rec.get("window_aic")
        stamp["episode_aic"] = rec.get("episode_aic")
        stamp["final_pick_source"] = rec.get("final_pick_source")
        stamp["final_pick_md_reject"] = bool(rec.get("final_pick_md_reject"))
    stamp["halt_final_pick_context"] = key
    stamp["halt_final_pick_called_reconcile"] = True
    if (
        isinstance(rec, dict)
        and rec.get("final_pick_source") == "window_aic"
        and chosen is not None
    ):
        stamp["pool_kind"] = "sr_emitted_bases"
        return _nrob_result_with_expression(result, str(chosen))
    if tsn._nrob_full_win_keeps_pruned_arm(
        stamp.get("nrob_multiterm_oob_gate"),
        stamp.get("nrob_multiterm_compete_winner"),
        window_expr,
        bool(stamp.get("final_pick_md_reject")),
    ):
        stamp["final_pick_source"] = "full_win"
        stamp["pool_kind"] = "sr_emitted_bases"
        return _nrob_result_with_expression(result, str(window_expr).strip())
    if str(episode_sr_support_stamp or "off").strip().lower() == "subset":
        _episode_sr_support_stamp(stamp, episode_sr_support_stamp)
    return result


_NROB_CENSUS_STAMP_KEYS = (
    "nrob_census_names_source",
    "census_names",
    "payload_terms",
    "nrob_census_fires",
)


def _nrob_copy_census_fields(stamp: dict, raw, prefix: str) -> None:
    for key in _NROB_CENSUS_STAMP_KEYS:
        val = raw.get(key)
        if isinstance(val, list):
            val = list(val)
        stamp[f"{prefix}_{key}"] = val


def _nrob_hf_sibling_divisor_closure_mode(raw) -> str:
    s = str(raw or "off").strip().lower()
    return s if s in ("atoms", "full") else "off"


def _nrob_sr_seed_divisor_closure_mode(raw) -> str:
    s = str(raw or "off").strip().lower()
    return s if s in ("atoms", "full") else "off"


def _nrob_sr_seed_divisor_scope_mode(raw) -> str:
    s = str(raw or "full_arm").strip().lower()
    return s if s == "pre_clear" else "full_arm"


def _nrob_hf_sibling_breadth_mode(raw) -> str:
    s = str(raw or "2").strip().lower()
    return s if s in ("2", "4", "8", "all") else "2"


def _nrob_hf_sibling_gate_ref_mode(raw) -> str:
    s = str(raw or "carry_stamp").strip().lower()
    return s if s in ("carry_stamp", "sr_self") else "carry_stamp"


def _nrob_hf_pool_gap_relax_mode(raw) -> str:
    s = str(raw or "off").strip().lower()
    return "on" if s == "on" else "off"


def _nrob_carry_band_final_mode(mode) -> str:
    s = str(mode or "off").strip().lower()
    return "band_first" if s == "band_first" else "off"


def _nrob_carry_band_final_pool(mode) -> str:
    s = str(mode or "pass2").strip().lower()
    return s if s in ("pass2", "both", "both_md") else "pass2"


def _nrob_compose_band_stash(mode) -> str:
    s = str(mode or "off").strip().lower()
    return "on" if s == "on" else "off"


def _nrob_carry_band_final_rule(mode) -> str:
    s = str(mode or "fit_gap").strip().lower()
    return s if s in ("fit_gap", "mse_over_null", "aic") else "fit_gap"


def _nrob_offer_sr_emitted_bases_and_band_final(
    stamp: dict, result, snap, mode, pool, rule
):
    _nrob_inject_sr_emitted_bases_candidate(stamp, snap)
    return _nrob_apply_band_final(stamp, result, mode, pool, rule)


def _nrob_refit_capture_root():
    directory = getattr(tsn, "_NROB_CTX_CAPTURE_DIR", None)
    if not directory:
        return None


_NROB_REFIT_CAPTURE_OMIT = object()


def _nrob_write_refit_capture(ctx):
    root = _nrob_refit_capture_root()
    if root is None or not isinstance(ctx, dict):
        return None


def _nrob_note_inject_crop(stamp, payload):
    if isinstance(stamp, dict):
        stamp.update(payload)
    live = getattr(tsn, "LAST_CASCADE_STATS", None)
    if isinstance(live, dict):
        live.update(payload)


def _nrob_inject_crop_rule(stamp) -> str:
    token = str((stamp or {}).get("edge_rule") or "zmax").strip().lower()
    if token not in _NROB_EDGE_CROP_RULES:
        return "zmax"
    return token


def _nrob_crop_inject_full_ctx(stamp, ctx):
    off = {
        "nrob_inject_full_ctx_crop_applied": False,
        "nrob_inject_full_ctx_m_x": 0,
        "nrob_inject_full_ctx_m_y": 0,
        "nrob_inject_full_ctx_clean_used_to_choose": False,
    }
    if not isinstance(stamp, dict) or not isinstance(ctx, dict):
        return ctx
    stat = _nrob_edge_data_stat(
        stamp.get("activated"), stamp.get("edge_crop"), stamp.get("edge_level")
    )
    if stat != "deriv" or not _nrob_crop_2d_on(stamp.get("edge_crop_2d")):
        _nrob_note_inject_crop(stamp, off)
        return ctx
    try:
        shape = tuple(int(v) for v in list(ctx.get("bandproj_u_shape")))
    except (TypeError, ValueError):
        shape = ()
    if len(shape) != 3:
        _nrob_note_inject_crop(stamp, off)
        return ctx
    try:
        k = float(stamp.get("edge_crop_k"))
    except (TypeError, ValueError):
        k = 2.0
    if not np.isfinite(k):
        k = 2.0
    try:
        z = float(stamp.get("edge_z"))
    except (TypeError, ValueError):
        z = 3.0
    if not np.isfinite(z) or z <= 0.0:
        z = 3.0
    try:
        n_before = int(np.asarray(ctx.get("target_full_flat")).size)
    except (TypeError, ValueError):
        n_before = None
    cropped, info = _nrob_crop_full_grid_context(
        ctx,
        k=k,
        rule=_nrob_inject_crop_rule(stamp),
        z=z,
        cap_frac=stamp.get("edge_crop_cap_frac"),
    )
    info = info if isinstance(info, dict) else {}
    applied = bool(info.get("applied"))
    out_ctx = cropped if applied and isinstance(cropped, dict) else ctx
    try:
        n_after = int(np.asarray(out_ctx.get("target_full_flat")).size)
    except (TypeError, ValueError):
        n_after = n_before
    _nrob_note_inject_crop(
        stamp,
        {
            "nrob_inject_full_ctx_crop_applied": applied,
            "nrob_inject_full_ctx_m_x": int(info.get("m_x") or 0),
            "nrob_inject_full_ctx_m_y": int(info.get("m_y") or 0),
            "nrob_inject_full_ctx_n_before": n_before,
            "nrob_inject_full_ctx_n_after": n_after,
            "nrob_inject_full_ctx_shape_after": info.get("field_shape_after"),
            "nrob_inject_full_ctx_rule": _nrob_inject_crop_rule(stamp),
            "nrob_inject_full_ctx_clean_used_to_choose": False,
        },
    )
    return out_ctx


def _nrob_apply_refit_quantile(stamp, ctx):
    if not isinstance(stamp, dict) or not isinstance(ctx, dict):
        return ctx
    if _nrob_on_off(stamp.get("edge_crop_refit_quantile")) != "on":
        return ctx


def _nrob_inject_sr_emitted_bases_candidate(stamp: dict, snap=None):
    try:
        if not tsn._nrob_sr_emitted_bases_offer_eligible():
            return None
    except Exception:
        return None
    if not isinstance(stamp, dict):
        return None
    ctx = None
    if isinstance(snap, dict):
        ctx = snap.get("full_ctx")
    if not isinstance(ctx, dict) or ctx.get("target_full_flat") is None:
        return None

    candidates = []
    try:
        _nrob_write_refit_capture(ctx)
    except Exception as exc:
        print(f"[refit-capture] write failed: {exc}", flush=True)
    ctx = _nrob_crop_inject_full_ctx(stamp, ctx)
    ctx = _nrob_apply_refit_quantile(stamp, ctx)
    if (
        tsn._nrob_band_final_rescore_normalize() == "shared_ctx"
        and isinstance(ctx, dict)
    ):
        stamp["nrob_band_final_shared_ctx"] = ctx
    try:
        refit = tsn._nrob_sr_emitted_bases_refit(ctx)
    except Exception:
        refit = None
    if isinstance(refit, dict) and refit.get("in_band"):
        candidates.append(refit)

    _relabel_sources = []
    for _prefix in ("pass1", "pass2"):
        _band = stamp.get(f"{_prefix}_nrob_carry_band")
        _inband = _band.get("inband") if isinstance(_band, dict) else None
        if isinstance(_inband, list):
            _relabel_sources.extend(
                _row for _row in _inband if isinstance(_row, dict)
            )
    _carry_keys = tsn._nrob_carry_relabel_carry_keys(_relabel_sources)


    for prefix in ("pass1", "pass2"):
        band = stamp.get(f"{prefix}_nrob_carry_band")
        inband = band.get("inband") if isinstance(band, dict) else None
        if not isinstance(inband, list):
            continue

    if not candidates:
        stamp["nrob_sr_emitted_bases_offered"] = False
        try:
            live = getattr(tsn, "LAST_CASCADE_STATS", None)
            if isinstance(live, dict):
                live["nrob_sr_emitted_bases_offered"] = False
                for _k in (
                    "nrob_multiterm_offer",
                    "nrob_multiterm_offer_hf_fired",
                    "nrob_multiterm_offer_active",
                    "nrob_multiterm_offer_seed_n",
                    "nrob_multiterm_offer_clear_n",
                    "nrob_multiterm_offer_cleared",
                    "nrob_multiterm_offer_k",
                    "nrob_multiterm_offer_offered",
                    "nrob_multiterm_offer_oob",
                    "nrob_multiterm_offer_used_clear_subset",
                    "nrob_multiterm_compete_active",
                    "nrob_multiterm_compete_full_aic",
                    "nrob_multiterm_compete_clear_aic",
                    "nrob_multiterm_compete_winner",
                    "nrob_multiterm_compete_margin",
                    "nrob_multiterm_compete_full_bases",
                    "nrob_multiterm_compete_clear_bases",
                    "nrob_multiterm_compete_tie",
                    "nrob_multiterm_compete_tie_mode",
                    "nrob_multiterm_compete_full_expr",
                    "nrob_multiterm_compete_clear_expr",
                    "nrob_multiterm_oob_gate",
                    "nrob_multiterm_oob_support",
                    "nrob_multiterm_oob_support_in_clear",
                    "nrob_multiterm_offer_mse_over_null",
                    "nrob_multiterm_offer_eiv_mse_bypass",
                    "nrob_multiterm_offer_skipped_expr",
                    "nrob_multiterm_offer_skipped_k",
                    "nrob_multiterm_offer_skipped_in_band",
                    "nrob_multiterm_offer_skipped_fit_gap",
                    "nrob_multiterm_offer_skipped_eiv_armed",
                    "nrob_final_cmode_mse_over_null",
                    "nrob_multiterm_offer_expr",
                    "nrob_multiterm_offer_clear_mode",
                    "nrob_multiterm_offer_oneshot_clear_n",
                    "nrob_multiterm_offer_sequential_n",
                "nrob_multiterm_offer_sequential",
                    "nrob_multiterm_offer_ranked",
                "nrob_noisy_hf_sr_residual_dual_hypothesis_protect",
                "nrob_dual_hyp",
                "nrob_dual_hyp_active",
                "nrob_dual_hyp_winner",
                "nrob_dual_hyp_offered_both",
                "nrob_dual_hyp_coord_leaf_skipped",
                "nrob_dual_hyp_coord_leaf_skipped_n",
                "nrob_dual_hyp_h_prod_protected_product",
                "nrob_dual_hyp_h_prod_expr",
                "nrob_dual_hyp_h_prod_aic",
                "nrob_dual_hyp_h_atoms_expr",
                "nrob_dual_hyp_h_atoms_aic",
                "nrob_dual_hyp_h_atoms_protected",
                "nrob_dual_hyp_protected_product_or_none",
                "nrob_noisy_hf_sr_dual_hyp_atoms_pick_pressure",
                "nrob_dual_hyp_atoms_prepick_protect",
                "nrob_dual_hyp_same_scorer",
                "nrob_dual_hyp_h_atoms_prepick_ranked0",
                "nrob_dual_hyp_h_atoms_aic_context",
                "nrob_dual_hyp_h_prod_aic_context",
                "nrob_pick_pressure",
                "nrob_pick_pressure_active",
                "nrob_pick_pressure_aic_margin_delta",
                "nrob_pick_pressure_margin_prefer_h_atoms",
                "nrob_pick_pressure_h_prod_ret_built",
                "nrob_pick_pressure_h_prod_ret_aic",
                "nrob_pick_pressure_h_prod_ret_expr",
                "nrob_pick_pressure_restored_clear_atoms",
                "nrob_pick_pressure_restored_clear_atoms_n",
                "nrob_pick_pressure_aic_gap_atoms_minus_prod",
                "nrob_noisy_hf_sr_dual_hyp_winner_apply_commit",
                "nrob_noisy_hf_sr_eiv_uhat_target_aic_pick",
                "nrob_noisy_hf_sr_committed_atoms_hygiene",
                "nrob_noisy_hf_sr_eiv_lambda_unit_scale_pick",
                "nrob_noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene",
                "nrob_noisy_hf_sr_organic_product_ledger_merge",
                "nrob_noisy_hf_sr_clear_product_prefer_state_order1",
                "nrob_noisy_hf_sr_product_protect_residual_clear_order2_coprod",
                "nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic",
                "nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit",
                "nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer",
                "nrob_eiv_lambda_unit_scale_co_hygiene",
                "nrob_eiv_lambda_unit_scale_co_hygiene_skipped",
                "nrob_organic_product_ledger_merge_active",
                "nrob_organic_product_ledger_merge_n",
                "nrob_organic_product_ledger_merge_added",
                "nrob_clear_product_prefer_state_order1",
                "nrob_clear_product_prefer_pre_top1",
                "nrob_clear_product_prefer_post_top1",
                "nrob_residual_clear_order2_coprod_active",
                "nrob_residual_clear_order2_coprod_atom",
                "nrob_residual_clear_order2_coprod_ord",
                "nrob_residual_clear_order2_coprod_n_order2",
                "nrob_residual_clear_order2_coprod_pre_protect",
                "nrob_residual_clear_order2_coprod_post_protect",
                "nrob_residual_clear_order2_coprod_spare_skipped",
                "nrob_residual_clear_order2_coprod_spare_fired",
                "nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic",
                "nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit",
                "nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer",
                "nrob_post_unit_scale_beta_recover_armed",
                "nrob_post_unit_scale_beta_recover_fired",
                "nrob_post_unit_scale_beta_recover_chose",
                "nrob_post_unit_scale_beta_recover_skip",
                "nrob_post_unit_scale_beta_recover_rho",
                "nrob_post_unit_scale_beta_recover_atten_ratio",
                "nrob_post_unit_scale_beta_recover_metric",
                "nrob_post_unit_scale_beta_recover_winner_method",
                "nrob_post_unit_scale_beta_recover_winner_beta",
                "nrob_post_unit_scale_beta_recover_winner_aic",
                "nrob_post_unit_scale_beta_recover_winner_expr",
                "nrob_post_unit_scale_beta_recover_winner_product_abs_beta",
                "nrob_post_unit_scale_beta_recover_refit_beta",
                "nrob_post_unit_scale_beta_recover_refit_aic",
                "nrob_post_unit_scale_beta_recover_refit_expr",
                "nrob_post_unit_scale_beta_recover_refit_product_abs_beta",
                "nrob_post_unit_scale_beta_recover_pick_method",
                "nrob_post_unit_scale_beta_recover_pick_product_abs_beta",
                "nrob_post_unit_scale_beta_recover_nonclear_dropped",
                "nrob_post_unit_scale_beta_recover_nonclear_fired",
                "nrob_post_unit_scale_beta_recover_lambda_kept",
                "nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit",
                "nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer",
                "nrob_post_product_order2_column_whiten_armed",
                "nrob_post_product_order2_column_whiten_fired",
                "nrob_post_product_order2_column_whiten_chose",
                "nrob_post_product_order2_column_whiten_skip",
                "nrob_post_product_order2_column_whiten_rho_prod",
                "nrob_post_product_order2_column_whiten_tau_clear",
                "nrob_post_product_order2_column_whiten_product_abs_beta_pre",
                "nrob_post_product_order2_column_whiten_clear_order2_median_abs_beta_pre",
                "nrob_post_product_order2_column_whiten_pre_beta",
                "nrob_post_product_order2_column_whiten_pre_expr",
                "nrob_post_product_order2_column_whiten_column_rms",
                "nrob_post_product_order2_column_whiten_refit_beta",
                "nrob_post_product_order2_column_whiten_refit_aic",
                "nrob_post_product_order2_column_whiten_refit_expr",
                "nrob_post_product_order2_column_whiten_refit_product_abs_beta",
                "nrob_post_product_order2_column_whiten_refit_clear_order2_median_abs_beta",
                "nrob_post_product_order2_column_whiten_pick_method",
                "nrob_post_product_order2_column_whiten_pick_product_abs_beta",
                "nrob_post_product_order2_column_whiten_pick_clear_order2_median_abs_beta",
                "nrob_post_product_order2_column_whiten_pick_aic",
                "nrob_post_product_order2_column_whiten_post_beta",
                "nrob_post_product_order2_column_whiten_post_expr",
                "nrob_post_product_order2_column_whiten_product_abs_beta_post",
                "nrob_post_product_order2_column_whiten_clear_order2_median_abs_beta_post",
                "nrob_post_product_order2_column_whiten_freeze_product_fired",
                "nrob_post_product_order2_column_whiten_freeze_product_beta",
                "nrob_post_product_order2_column_whiten_freeze_clear_o2",
                "nrob_post_product_order2_column_whiten_lambda_kept",
                "nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer",
                "nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer",
                "nrob_post_product_order2_whiten_adopt_freeze_prefer_armed",
                "nrob_post_product_order2_whiten_adopt_freeze_prefer_fired",
                "nrob_post_product_order2_whiten_adopt_freeze_prefer_chose",
                "nrob_post_product_order2_whiten_adopt_freeze_prefer_skip",
                "nrob_post_product_order2_whiten_adopt_freeze_prefer_applied",
                "nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer",
                "nrob_post_product_order2_whiten_aic_rank_no_freeze_prefer_armed",
                "nrob_post_product_order2_whiten_aic_rank_no_freeze_prefer_fired",
                "nrob_post_product_order2_whiten_aic_rank_no_freeze_prefer_chose",
                "nrob_post_product_order2_whiten_aic_rank_no_freeze_prefer_skip",
                "nrob_post_product_order2_whiten_aic_rank_no_freeze_prefer_applied",
                "nrob_post_product_order2_whiten_aic_rank_no_freeze_prefer_pick_method",
                "nrob_post_product_order2_whiten_aic_rank_no_freeze_prefer_pick_aic",
                "nrob_noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_armed",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_fired",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_chose",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_skip",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_applied",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_pick_method",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_pick_aic",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_current_print_aic",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_eps",

                "nrob_eiv_lambda_unit_scale_armed",
                "nrob_eiv_lambda_unit_scale_fired",
                "nrob_eiv_lambda_unit_scale_chose",
                "nrob_eiv_lambda_unit_scale_method",
                "nrob_eiv_lambda_unit_scale_lambda_min",
                "nrob_eiv_lambda_unit_scale_hyps",
                "nrob_eiv_lambda_unit_scale_co_hygiene_dropped",
                "nrob_eiv_uhat_target_armed",
                "nrob_eiv_uhat_target_fired",
                "nrob_eiv_uhat_target_chose",
                "nrob_eiv_uhat_target_lambda_min",
                "nrob_eiv_noisy_ut_lambda_min",
                "nrob_eiv_committed_support_refit",
                "nrob_eiv_committed_role",
                "nrob_committed_atoms_hygiene_armed",
                "nrob_committed_atoms_hygiene_fired",
                "nrob_committed_atoms_hygiene_role",
                "nrob_committed_atoms_hygiene_pre_bases",
                "nrob_committed_atoms_hygiene_post_bases",
                "nrob_committed_atoms_hygiene_pre_expr",
                "nrob_committed_atoms_hygiene_post_expr",
                "nrob_committed_atoms_hygiene_dropped",
                "nrob_committed_atoms_hygiene_protect_mode",
                "nrob_committed_atoms_hygiene_skip",
                "committed_atoms_hygiene_skip",
                "nrob_committed_atoms_hygiene_aic_pre",
                "nrob_committed_atoms_hygiene_aic_post",
                "nrob_winner_apply",
                "nrob_winner_apply_committed",
                "nrob_winner_apply_role",
                "nrob_winner_apply_pre_expr",
                "nrob_winner_apply_post_expr",
                "nrob_band_final_honored_dual_winner",
                    "nrob_multiterm_offer_skipped_oob",
                ):
                    if _k in live:
                        stamp[_k] = live.get(_k)
        except Exception:
            pass
        return None

    def _aic_key(row):
        try:
            val = float(row.get("aic"))
        except (TypeError, ValueError):
            return float("inf")
        if not np.isfinite(val):
            return float("inf")
        return val

    best = sorted(candidates, key=_aic_key)[0]
    best = dict(best)
    best["pool_kind"] = "sr_emitted_bases"
    best["episode"] = 0
    best["in_band"] = True
    if not str(best.get("source") or "").startswith("srlabel_multiterm"):
        best["source"] = "srlabel_sr_emitted_bases"

    try:
        _ac_on = (
            tsn._nrob_noisy_hf_sr_dual_hyp_winner_apply_commit_normalize() == "on"
        )
    except Exception:
        _ac_on = False

    extra_rows = []
    try:
        _guided = bool(tsn._nrob_sr_residual_guided_select_active())
    except Exception:
        _guided = False

    try:
        live = getattr(tsn, "LAST_CASCADE_STATS", None)
    except Exception:
        pass

    attached = False
    for prefix in ("pass1", "pass2"):
        band = stamp.get(f"{prefix}_nrob_carry_band")
        if not isinstance(band, dict):
            continue
    if not attached:
        _init_rows = [dict(best)] + [dict(er) for er in extra_rows]
        stamp["pass2_nrob_carry_band"] = {
            "mode": "null_fit",
            "inband": _init_rows,
        }
    stamp["nrob_sr_emitted_bases_offered"] = True
    stamp["nrob_sr_emitted_bases_candidate"] = {
        "expr": best.get("expr"),
        "aic": best.get("aic"),
        "fit_gap": best.get("fit_gap"),
        "pool_kind": "sr_emitted_bases",
        "n_candidates": len(candidates),
    }
    _cmode_live = getattr(tsn, "LAST_CASCADE_STATS", None)
    for _ck in (
        "nrob_final_cmode_applied",
        "nrob_final_cmode_skip_reason",
        "nrob_final_cmode_bases_before",
        "nrob_final_cmode_bases_after",
        "nrob_final_cmode_aic_before",
        "nrob_final_cmode_aic_after",
        "nrob_final_cmode_coeff_before",
        "nrob_final_cmode_coeff_after",
        "nrob_final_cmode_mse_over_null",
    ):
        if isinstance(best, dict) and _ck in best:
            stamp["nrob_sr_emitted_bases_candidate"][_ck] = best.get(_ck)
    try:
        live = getattr(tsn, "LAST_CASCADE_STATS", None)
        if isinstance(live, dict):
            live["nrob_sr_emitted_bases_offered"] = True
            live["nrob_sr_emitted_bases_expr"] = best.get("expr")
            live["nrob_sr_emitted_bases_aic"] = best.get("aic")
            for _k in (
                "nrob_multiterm_offer",
                "nrob_multiterm_offer_hf_fired",
                "nrob_multiterm_offer_active",
                "nrob_multiterm_offer_seed_n",
                "nrob_multiterm_offer_clear_n",
                "nrob_multiterm_offer_cleared",
                "nrob_multiterm_offer_k",
                "nrob_multiterm_offer_offered",
                "nrob_multiterm_offer_oob",
                "nrob_multiterm_offer_used_clear_subset",
                "nrob_multiterm_compete_active",
                "nrob_multiterm_compete_full_aic",
                "nrob_multiterm_compete_clear_aic",
                "nrob_multiterm_compete_winner",
                "nrob_multiterm_compete_margin",
                "nrob_multiterm_compete_full_bases",
                "nrob_multiterm_compete_clear_bases",
                "nrob_multiterm_compete_tie",
                "nrob_multiterm_compete_tie_mode",
                "nrob_multiterm_compete_full_expr",
                "nrob_multiterm_compete_clear_expr",
                "nrob_multiterm_oob_gate",
                "nrob_multiterm_oob_support",
                "nrob_multiterm_oob_support_in_clear",
                "nrob_multiterm_offer_mse_over_null",
                "nrob_multiterm_offer_eiv_mse_bypass",
                "nrob_multiterm_offer_skipped_expr",
                "nrob_multiterm_offer_skipped_k",
                "nrob_multiterm_offer_skipped_in_band",
                "nrob_multiterm_offer_skipped_fit_gap",
                "nrob_multiterm_offer_skipped_eiv_armed",
                "nrob_multiterm_offer_expr",
                "nrob_multiterm_offer_clear_mode",
                "nrob_multiterm_offer_oneshot_clear_n",
                "nrob_multiterm_offer_sequential_n",
                "nrob_multiterm_offer_sequential",
                "nrob_multiterm_offer_ranked",
                "nrob_noisy_hf_sr_residual_dual_hypothesis_protect",
                "nrob_dual_hyp",
                "nrob_dual_hyp_active",
                "nrob_dual_hyp_winner",
                "nrob_dual_hyp_offered_both",
                "nrob_dual_hyp_coord_leaf_skipped",
                "nrob_dual_hyp_coord_leaf_skipped_n",
                "nrob_dual_hyp_h_prod_protected_product",
                "nrob_dual_hyp_h_prod_expr",
                "nrob_dual_hyp_h_prod_aic",
                "nrob_dual_hyp_h_atoms_expr",
                "nrob_dual_hyp_h_atoms_aic",
                "nrob_dual_hyp_h_atoms_protected",
                "nrob_dual_hyp_protected_product_or_none",
                "nrob_noisy_hf_sr_dual_hyp_atoms_pick_pressure",
                "nrob_dual_hyp_atoms_prepick_protect",
                "nrob_dual_hyp_same_scorer",
                "nrob_dual_hyp_h_atoms_prepick_ranked0",
                "nrob_dual_hyp_h_atoms_aic_context",
                "nrob_dual_hyp_h_prod_aic_context",
                "nrob_pick_pressure",
                "nrob_pick_pressure_active",
                "nrob_pick_pressure_aic_margin_delta",
                "nrob_pick_pressure_margin_prefer_h_atoms",
                "nrob_pick_pressure_h_prod_ret_built",
                "nrob_pick_pressure_h_prod_ret_aic",
                "nrob_pick_pressure_h_prod_ret_expr",
                "nrob_pick_pressure_restored_clear_atoms",
                "nrob_pick_pressure_restored_clear_atoms_n",
                "nrob_pick_pressure_aic_gap_atoms_minus_prod",
                "nrob_noisy_hf_sr_dual_hyp_winner_apply_commit",
                "nrob_noisy_hf_sr_eiv_uhat_target_aic_pick",
                "nrob_noisy_hf_sr_committed_atoms_hygiene",
                "nrob_noisy_hf_sr_eiv_lambda_unit_scale_pick",
                "nrob_noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene",
                "nrob_noisy_hf_sr_organic_product_ledger_merge",
                "nrob_noisy_hf_sr_clear_product_prefer_state_order1",
                "nrob_noisy_hf_sr_product_protect_residual_clear_order2_coprod",
                "nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic",
                "nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit",
                "nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer",
                "nrob_eiv_lambda_unit_scale_co_hygiene",
                "nrob_eiv_lambda_unit_scale_co_hygiene_skipped",
                "nrob_organic_product_ledger_merge_active",
                "nrob_organic_product_ledger_merge_n",
                "nrob_organic_product_ledger_merge_added",
                "nrob_clear_product_prefer_state_order1",
                "nrob_clear_product_prefer_pre_top1",
                "nrob_clear_product_prefer_post_top1",
                "nrob_residual_clear_order2_coprod_active",
                "nrob_residual_clear_order2_coprod_atom",
                "nrob_residual_clear_order2_coprod_ord",
                "nrob_residual_clear_order2_coprod_n_order2",
                "nrob_residual_clear_order2_coprod_pre_protect",
                "nrob_residual_clear_order2_coprod_post_protect",
                "nrob_residual_clear_order2_coprod_spare_skipped",
                "nrob_residual_clear_order2_coprod_spare_fired",
                "nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic",
                "nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit",
                "nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer",
                "nrob_post_unit_scale_beta_recover_armed",
                "nrob_post_unit_scale_beta_recover_fired",
                "nrob_post_unit_scale_beta_recover_chose",
                "nrob_post_unit_scale_beta_recover_skip",
                "nrob_post_unit_scale_beta_recover_rho",
                "nrob_post_unit_scale_beta_recover_atten_ratio",
                "nrob_post_unit_scale_beta_recover_metric",
                "nrob_post_unit_scale_beta_recover_winner_method",
                "nrob_post_unit_scale_beta_recover_winner_beta",
                "nrob_post_unit_scale_beta_recover_winner_aic",
                "nrob_post_unit_scale_beta_recover_winner_expr",
                "nrob_post_unit_scale_beta_recover_winner_product_abs_beta",
                "nrob_post_unit_scale_beta_recover_refit_beta",
                "nrob_post_unit_scale_beta_recover_refit_aic",
                "nrob_post_unit_scale_beta_recover_refit_expr",
                "nrob_post_unit_scale_beta_recover_refit_product_abs_beta",
                "nrob_post_unit_scale_beta_recover_pick_method",
                "nrob_post_unit_scale_beta_recover_pick_product_abs_beta",
                "nrob_post_unit_scale_beta_recover_nonclear_dropped",
                "nrob_post_unit_scale_beta_recover_nonclear_fired",
                "nrob_post_unit_scale_beta_recover_lambda_kept",
                "nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit",
                "nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer",
                "nrob_post_product_order2_column_whiten_armed",
                "nrob_post_product_order2_column_whiten_fired",
                "nrob_post_product_order2_column_whiten_chose",
                "nrob_post_product_order2_column_whiten_skip",
                "nrob_post_product_order2_column_whiten_rho_prod",
                "nrob_post_product_order2_column_whiten_tau_clear",
                "nrob_post_product_order2_column_whiten_product_abs_beta_pre",
                "nrob_post_product_order2_column_whiten_clear_order2_median_abs_beta_pre",
                "nrob_post_product_order2_column_whiten_pre_beta",
                "nrob_post_product_order2_column_whiten_pre_expr",
                "nrob_post_product_order2_column_whiten_column_rms",
                "nrob_post_product_order2_column_whiten_refit_beta",
                "nrob_post_product_order2_column_whiten_refit_aic",
                "nrob_post_product_order2_column_whiten_refit_expr",
                "nrob_post_product_order2_column_whiten_refit_product_abs_beta",
                "nrob_post_product_order2_column_whiten_refit_clear_order2_median_abs_beta",
                "nrob_post_product_order2_column_whiten_pick_method",
                "nrob_post_product_order2_column_whiten_pick_product_abs_beta",
                "nrob_post_product_order2_column_whiten_pick_clear_order2_median_abs_beta",
                "nrob_post_product_order2_column_whiten_pick_aic",
                "nrob_post_product_order2_column_whiten_post_beta",
                "nrob_post_product_order2_column_whiten_post_expr",
                "nrob_post_product_order2_column_whiten_product_abs_beta_post",
                "nrob_post_product_order2_column_whiten_clear_order2_median_abs_beta_post",
                "nrob_post_product_order2_column_whiten_freeze_product_fired",
                "nrob_post_product_order2_column_whiten_freeze_product_beta",
                "nrob_post_product_order2_column_whiten_freeze_clear_o2",
                "nrob_post_product_order2_column_whiten_lambda_kept",
                "nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer",
                "nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer",
                "nrob_post_product_order2_whiten_adopt_freeze_prefer_armed",
                "nrob_post_product_order2_whiten_adopt_freeze_prefer_fired",
                "nrob_post_product_order2_whiten_adopt_freeze_prefer_chose",
                "nrob_post_product_order2_whiten_adopt_freeze_prefer_skip",
                "nrob_post_product_order2_whiten_adopt_freeze_prefer_applied",
                "nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer",
                "nrob_post_product_order2_whiten_aic_rank_no_freeze_prefer_armed",
                "nrob_post_product_order2_whiten_aic_rank_no_freeze_prefer_fired",
                "nrob_post_product_order2_whiten_aic_rank_no_freeze_prefer_chose",
                "nrob_post_product_order2_whiten_aic_rank_no_freeze_prefer_skip",
                "nrob_post_product_order2_whiten_aic_rank_no_freeze_prefer_applied",
                "nrob_post_product_order2_whiten_aic_rank_no_freeze_prefer_pick_method",
                "nrob_post_product_order2_whiten_aic_rank_no_freeze_prefer_pick_aic",
                "nrob_noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_armed",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_fired",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_chose",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_skip",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_applied",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_pick_method",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_pick_aic",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_current_print_aic",
                "nrob_post_product_order2_whiten_order2_rank_soft_aic_eps",

                "nrob_eiv_lambda_unit_scale_armed",
                "nrob_eiv_lambda_unit_scale_fired",
                "nrob_eiv_lambda_unit_scale_chose",
                "nrob_eiv_lambda_unit_scale_method",
                "nrob_eiv_lambda_unit_scale_lambda_min",
                "nrob_eiv_lambda_unit_scale_hyps",
                "nrob_eiv_lambda_unit_scale_co_hygiene_dropped",
                "nrob_eiv_uhat_target_armed",
                "nrob_eiv_uhat_target_fired",
                "nrob_eiv_uhat_target_chose",
                "nrob_eiv_uhat_target_lambda_min",
                "nrob_eiv_noisy_ut_lambda_min",
                "nrob_eiv_committed_support_refit",
                "nrob_eiv_committed_role",
                "nrob_committed_atoms_hygiene_armed",
                "nrob_committed_atoms_hygiene_fired",
                "nrob_committed_atoms_hygiene_role",
                "nrob_committed_atoms_hygiene_pre_bases",
                "nrob_committed_atoms_hygiene_post_bases",
                "nrob_committed_atoms_hygiene_pre_expr",
                "nrob_committed_atoms_hygiene_post_expr",
                "nrob_committed_atoms_hygiene_dropped",
                "nrob_committed_atoms_hygiene_protect_mode",
                "nrob_committed_atoms_hygiene_skip",
                "committed_atoms_hygiene_skip",
                "nrob_committed_atoms_hygiene_aic_pre",
                "nrob_committed_atoms_hygiene_aic_post",
                "nrob_winner_apply",
                "nrob_winner_apply_committed",
                "nrob_winner_apply_role",
                "nrob_winner_apply_pre_expr",
                "nrob_winner_apply_post_expr",
                "nrob_band_final_honored_dual_winner",
                "nrob_final_cmode_applied",
                "nrob_final_cmode_skip_reason",
                "nrob_final_cmode_bases_before",
                "nrob_final_cmode_bases_after",
                "nrob_final_cmode_aic_before",
                "nrob_final_cmode_aic_after",
                "nrob_final_cmode_coeff_before",
                "nrob_final_cmode_coeff_after",
                "nrob_final_cmode_mse_over_null",
            ):
                if _k in live:
                    stamp[_k] = live.get(_k)
    except Exception:
        pass
    return best


def _nrob_band_final_pick(stamp: dict, mode, pool, rule):
    if _nrob_carry_band_final_mode(mode) != "band_first":
        return None


def _nrob_result_with_expression(result, expression: str):
    expr = str(expression)
    if isinstance(result, dict):
        out = dict(result)
        out["expression"] = expr
        return out


def _nrob_apply_band_final(stamp: dict, result, mode, pool, rule):
    credit_on = False
    try:
        credit_on = tsn._nrob_sr_core_credit_normalize() == "on"
    except Exception:
        credit_on = False

    raw_picked = _nrob_band_final_pick(stamp, mode, pool, rule)
    picked = raw_picked


    if picked is None:
        return result


def _nrob_copy_carry_band(stamp: dict, prefix: str, final_mode: str = "off") -> None:
    live = getattr(tsn, "LAST_CASCADE_STATS", None)
    if isinstance(live, dict) and "nrob_full_grid_estimator_geo_n" in live:
        try:
            stamp[f"{prefix}_nrob_full_grid_estimator_geo_n"] = int(
                live["nrob_full_grid_estimator_geo_n"]
            )
        except (TypeError, ValueError):
            stamp[f"{prefix}_nrob_full_grid_estimator_geo_n"] = 0
    if isinstance(live, dict):
        for key in (
            "nrob_lp_stamp",
            "nrob_lp_stamp_applied",
            "nrob_lp_stamp_skip",
            "nrob_lp_stamp_kc",
            "nrob_lp_stamp_ut_quantile",
        ):
            if key not in live:
                continue
            val = live[key]
            if isinstance(val, list):
                val = list(val)
            stamp[f"{prefix}_{key}"] = val
    if not isinstance(live, dict):
        return
    compose = live.get("nrob_compose_rows")
    if isinstance(compose, list):
        stamp[f"{prefix}_nrob_compose_rows"] = [
            dict(row) if isinstance(row, dict) else row for row in compose
        ]
    band = live.get("nrob_carry_band")
    if not isinstance(band, dict):
        stamp[f"{prefix}_nrob_carry_band_skip"] = "missing"
        return


def _nrob_copy_carry_md_reject(stamp: dict, prefix: str) -> None:
    live = getattr(tsn, "LAST_CASCADE_STATS", None)
    if not isinstance(live, dict):
        return
    if "nrob_carry_md_reject_mode" in live:
        stamp[f"{prefix}_nrob_carry_md_reject_mode"] = live.get(
            "nrob_carry_md_reject_mode"
        )
    if "nrob_carry_md_reject_n" in live:
        try:
            stamp[f"{prefix}_nrob_carry_md_reject_n"] = int(
                live.get("nrob_carry_md_reject_n") or 0
            )
        except (TypeError, ValueError):
            stamp[f"{prefix}_nrob_carry_md_reject_n"] = 0
    exprs = live.get("nrob_carry_md_reject_exprs")
    if isinstance(exprs, list):
        stamp[f"{prefix}_nrob_carry_md_reject_exprs"] = [str(x) for x in exprs]


def _nrob_copy_sibling_refit(stamp: dict, prefix: str) -> None:
    live = getattr(tsn, "LAST_CASCADE_STATS", None)
    if not isinstance(live, dict):
        return
    sib = live.get("sibling_refit_expr")
    if sib and str(sib).strip():
        stamp[f"{prefix}_sibling_refit_expr"] = str(sib)


def _nrob_fill_pass1(stamp: dict, raw, final_mode: str = "off") -> dict:
    snap = _nrob_snapshot_pass(raw)
    stamp["pass1_expression"] = snap["expression"]
    stamp["pass1_cache_key"] = snap["cache_key"]
    stamp["pass1_denoise"] = dict(snap["denoise"])
    stamp["pass1_terms_ok"] = snap["terms_ok"]
    stamp["trigger_atoms"] = list(snap["atoms"])
    stamp["trigger_max_order"] = snap["max_order"]
    _nrob_copy_census_fields(stamp, raw, "pass1")
    _nrob_copy_carry_band(stamp, "pass1", final_mode)
    _nrob_copy_carry_md_reject(stamp, "pass1")
    _nrob_copy_sibling_refit(stamp, "pass1")
    return snap


def run_core_once(
    *,
    stem: str,
    pde_name: str,
    mdbench_npz: Path | None,
    seed: int,
    bfgs_refinement_mode: str,
    force_refit: bool = False,
    fd_degree_mode: str = FD_MODE,
    fd_degree_offset: int = 3,
    optional_settings: dict | None = None,
    full_rl: bool = False,
    rl_episodes: int | None = None,
    mech_simplify_rel: str = MECH_SIMPLIFY_REL_DEFAULT,
    mech_simplify_aniso: float = MECH_SIMPLIFY_ANISO_DEFAULT,
    mech_simplify_rel_scope: str = MECH_SIMPLIFY_REL_SCOPE_DEFAULT,
    mech_simplify_aniso_cols: str = MECH_SIMPLIFY_ANISO_COLS_DEFAULT,
    use_clean_data: bool | None = None,
    noise_level: float | None = None,
    noisy_loss_profile: str | None = None,
    freq_hf_spectral_weight: float | None = None,
    freq_hf_deriv_hf_weight: float | None = None,
    freq_hf_cutoff_ratio: float | None = None,
    freq_hf_full_every_n: int | None = None,
    freq_hf_full_every_n_ref_bs: int | None = None,
    freq_hf_full_cadence_scope: str | None = None,
    freq_hf_full_spectral_weight_scope: str | None = None,
    freq_hf_full_spectral_weight_mult: float | None = None,
    freq_hf_norm_scale: str | None = None,
    freq_hf_full_fade: str | None = None,
    freq_hf_full_fade_warmup_frac: float | None = None,
    freq_hf_cutoff_mode: str | None = None,
    freq_hf_floor_k: float | None = None,
    freq_hf_cutoff_source: str | None = None,
    freq_hf_edge_margin: float | None = None,
    denoiser_cache_pkl: Path | None = None,
    term_select_mode: str = "policy",
    noisy_denoise_norm_strategy: str | None = None,
    noisy_denoise_norm_auto_ratio: float | None = None,
    noisy_denoise_batch_trigger: str | None = None,
    noisy_denoise_batch_tau: float | None = None,
    noisy_denoise_fast_loader: bool = False,
    noisy_denoise_fast_loader_scope: str | None = None,
    noisy_loss_profile_grid_resolve: str = "off",
    noisy_grid_resolve_axes: str = "both",
    nrob_expr_scoped_denoise: str = "off",
    nrob_expr_scoped_select: str = "consistent_else_pass1",
    nrob_shared_aic_ctx: str = "crop",
    nrob_shared_aic_tie: str = "pass1",
    nrob_edge_crop: str = "off",
    nrob_edge_crop_k: float = 2.0,
    nrob_edge_crop_scope: str = "pass2",
    nrob_census_names: str = "fixed",
    nrob_carry_band: str = "literal",
    nrob_carry_band_w_lo: float = 0.0,
    nrob_carry_band_w_hi: float = 4.0,
    nrob_carry_band_q: float = 0.25,
    nrob_carry_band_final_pool: str = "pass2",
    nrob_carry_band_final_rule: str = "fit_gap",
    nrob_carry_seed: str = "all_pairs",
    nrob_carry_sr_window: str = "run",
    nrob_carry_sr_closure: str = "bases",
    nrob_carry_sr_nonpoly: str = "keep",
    nrob_noisy_sr_seed_divisor_scope: str = "full_arm",
    nrob_noisy_hf_sibling_breadth: str = "2",
    nrob_noisy_hf_sibling_gate_ref: str = "carry_stamp",
    nrob_noisy_hf_pool_gap_relax: str = "off",
    nrob_noisy_hf_sr_denoise_column_cleanup: str = "off",
    nrob_noisy_hf_sr_uhat_denoise_refine: str = "off",
    nrob_uhat_refine_wrap_gate: str = "off",
    nrob_uhat_refine_wrap_z_tau: float = 3.0,
    nrob_uhat_refine_wrap_r_tau: float = 0.5,
    nrob_uhat_refine_wrap_field: str = "cropped",
    nrob_uhat_refine_wrap_skip: str = "keep_upstream",
    nrob_uhat_refine_surface: str = "spectral_wiener",
    nrob_n2_pad_follow_wrap: str = "off",
    nrob_n2_pad_width_frac: float = 0.5,
    nrob_n2_spec_admit_z: float = 3.0,
    nrob_uhat_refine_hf_guard_fallback: str = "wiener",
    nrob_band_final_resid_weight: str = "shaped",
    nrob_dual_hyp_atoms_prepick_protect: str = "all",
    nrob_noisy_hf_sr_multiterm_emitted_offer: str = "off",
    nrob_multiterm_compete_tie: str = "full",
    nrob_multiterm_oob_gate: str = "label",
    nrob_noisy_sr_refit_min_keep_floor: str = "off",
    nrob_sr_refit_floor_ref: str = "rmin",
    nrob_sr_refit_floor_mad_k: int = 2,
    nrob_noisy_sr_final_c_mode: str = "inherit",
    nrob_noisy_sr_refit_floor_rmin: float = 0.1,
    nrob_noisy_carry_off: str = "off",
    nrob_noisy_halt_final_pick: str = "off",
    episode_keep_sr_support_stamp: str = "off",
    nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq: str = "off",
    nrob_full_grid_estimator_stamp: str = "off",
    nrob_full_grid_lowpass_stamp: str = "off",
    nrob_edge_crop_level: str = "off",
    nrob_edge_crop_rule: str = "kmed",
    nrob_edge_crop_z: float = 3.0,
    nrob_edge_crop_position: str = "pre_refresh",
    nrob_edge_crop_2d: str = "off",
    nrob_edge_crop_cap_frac: float | None = None,
    clean_inert_gate: str = "entry",
) -> dict:
    _noisy_entry = _noisy_entry_b(
        clean_inert_gate, noisy_loss_profile, use_clean_data
    )
    npz_path = resolve_npz(stem, mdbench_npz)
    _nrob_array_on = False
    with tsn.nrob_array_dims_scope(npz_path if _nrob_array_on else None):
        u, x, _y, _z, t = load_mdbench_train(npz_path, pde_name=pde_name)
        score_terms = get_fixed_terms(pde_name, "ut")
        fixed_terms = [] if full_rl else list(score_terms)
        denoise_terms = get_fixed_terms(pde_name, "ut")
        _cadence_pin = _nrob_cadence_override_names("")
        tsn.arm_nrob_pool_stats_stamp("off")
        _term_select = str(term_select_mode or "policy").strip().lower()
        if _term_select not in ("policy", "random"):
            _term_select = "policy"
        tsn.set_term_select_mode(_term_select)
        _nrob_ctx_dir = None
        if _nrob_ctx_dir is None:
            tsn.set_nrob_ctx_capture(None, None)
        _nrob_sib_dir = None
        if _nrob_sib_dir is None:
            tsn.set_nrob_sibling_call_capture(None)
        tsn.set_nrob_replay_ctx_pkl(None)
        tsn.set_nrob_replay_force_sr_fire("off")
        eq_cfg = get_pde_equation_config(pde_name, "ut")
        run_kwargs = build_run_kwargs(
            force_refit=force_refit,
            optional_settings=optional_settings,
        )
        if not _noisy_entry:
            _restore_clean_leak_keys(run_kwargs)
        _nrob_carry_off_token = _nrob_apply_noisy_carry_off(
            run_kwargs,
            nrob_noisy_carry_off,
            full_rl=full_rl,
            noisy=(use_clean_data is False),
        )
        if full_rl:
            _los = "off"
            _lrs = "off"
            _lfs = "off"
            _lcap = 2
            if optional_settings:
                _los = str(optional_settings.get("live_overlay_skip") or "off").strip().lower()
                if _los not in ("off", "on"):
                    _los = "off"
                _lrs = str(
                    optional_settings.get("live_redraw_run_seed") or "off"
                ).strip().lower()
                if _lrs not in ("off", "seed"):
                    _lrs = "off"
                _lfs = str(optional_settings.get("live_fire_slot") or "off").strip().lower()
                if _lfs not in ("off", "parity_cap"):
                    _lfs = "off"
                try:
                    _lcap = int(optional_settings.get("live_fire_payload_cap") or 2)
                except (TypeError, ValueError):
                    _lcap = 2
                if _lcap < 1:
                    _lcap = 2
                _ld2 = optional_settings.get("live_dim2_floor_k", "off")
                _ld2ff = optional_settings.get("live_dim2_fire_floor", "off")
                _lmrc = optional_settings.get("live_multidim_reject_consistent", "off")
                _lmrfs = optional_settings.get("live_multidim_reject_fallback_slack", "off")
                _lmrfc = optional_settings.get("live_multidim_reject_fallback_compose", "off")
                _lmrcm = optional_settings.get("live_multidim_compose_interior_margin", "1")
                _lscale = optional_settings.get("live_multidim_compose_aic_scale", "off")
                _lalph = optional_settings.get("live_multidim_compose_alphabet", "episode")
                _lwin = optional_settings.get("live_multidim_compose_sr_window", "run")
                _lclo = optional_settings.get("live_multidim_compose_sr_closure", "bases")
                _lcons = optional_settings.get("live_multidim_compose_consult", "off")
                _lscore = optional_settings.get("live_multidim_compose_score", "post_score")
                _lscope = optional_settings.get("live_multidim_consult_scope", "full")
                _lmarg = optional_settings.get("live_multidim_compose_margin", "0")
                _lmrp = optional_settings.get("live_multidim_reject_promote", "off")
                _lmrps = optional_settings.get("live_multidim_reject_promote_slack", "off")
                _lmrss = optional_settings.get("live_multidim_reject_skip_scope", "stale_only")
                _lnfp = optional_settings.get("live_newbest_require_finite_post", "off")
                _g18g = optional_settings.get("compose_refit_guard_b", "off")
                _stream_opt = optional_settings.get("full_grid_score_stream", "off")
                _g160c = optional_settings.get("full_grid_score_chunk", 1)
                _g160p = optional_settings.get("parity_log", "")
                _g18s = optional_settings.get("compose_budget_scope_b", "target")
                _pre_rank_opt = optional_settings.get("compose_pre_rank", "off")
                _g52m = optional_settings.get("compose_tiny_drop_b", "raw")
                _g52t = optional_settings.get("compose_tiny_tau_b", 0.01)
                _g52p = optional_settings.get("compose_ratio_log_b", "")
                _g90m = optional_settings.get("md_effective_terms", "off")
                _g90t = optional_settings.get("md_effective_tau", 0.01)
                _g91s = optional_settings.get("drop1_score", "aic")
                _g91m = optional_settings.get("drop1_margin", 0.0)
                _g91f = optional_settings.get("md_fire_confirm_reject", "off")
                _g53k = optional_settings.get("md_compose_min_keep", "off")
                _g53e = optional_settings.get("md_compose_improve_eps", 0.0)
                _g53d = optional_settings.get("compose_context_dump_b", "")
                _g18rss = optional_settings.get("rss_watchdog_gb", None)
                _g18e = optional_settings.get("aic_expand_guard", "off")
                _g18ec = optional_settings.get("aic_expand_cap", 20000)
                _g18bk = optional_settings.get("bound_k_b", "unexpanded")
                _g18bl = optional_settings.get("bound_log_b", "")
                _g18sc = optional_settings.get("expand_scope_b", "aic")
                _g18fb = optional_settings.get("parse_fallback_b", "skip")
                _g18pl = optional_settings.get("parse_log_b", "")
            _g21ff = "off"
            _g21k = None
            if optional_settings:
                _g21ff = optional_settings.get("nrob_noisy_fire_floor", "off")
                _g21k = optional_settings.get("nrob_noisy_fire_floor_k", None)
            _apply_live_rl_loop(
                run_kwargs,
                rl_episodes=rl_episodes,
                live_redraw_run_seed=_lrs,
                live_fire_slot=_lfs,
                live_fire_payload_cap=_lcap,
                seed=seed,
                live_dim2_floor_k=_ld2,
                live_multidim_reject_fallback_compose=_lmrfc,
                live_multidim_compose_interior_margin=_lmrcm,
                live_multidim_compose_aic_scale=_lscale,
                live_multidim_compose_alphabet=_lalph,
                live_multidim_compose_sr_window=_lwin,
                live_multidim_compose_sr_closure=_lclo,
                live_multidim_compose_consult=_lcons,
                live_multidim_compose_score=_lscore,
                live_multidim_consult_scope=_lscope,
                live_multidim_compose_margin=_lmarg,
                live_multidim_reject_skip_scope=_lmrss,
                compose_refit_guard_b=_g18g,
                full_grid_score_stream=_stream_opt,
                full_grid_score_chunk=_g160c,
                compose_budget_scope_b=_g18s,
                compose_tiny_drop_b=_g52m,
                compose_tiny_tau_b=_g52t,
                md_effective_terms=_g90m,
                md_effective_tau=_g90t,
                drop1_score=_g91s,
                drop1_margin=_g91m,
                md_fire_confirm_reject=_g91f,
                md_compose_min_keep=_g53k,
                md_compose_improve_eps=_g53e,
                aic_expand_guard=_g18e,
                aic_expand_cap=_g18ec,
                bound_k_b=_g18bk,
                expand_scope_b=_g18sc,
                parse_fallback_b=_g18fb,
                n_dim_ge2=False,
            )

        print("=" * 80)
        mode_tag = "full-RL" if full_rl else "fixed-term"
        print(f"CORE {mode_tag}: {stem} -> {pde_name}")
        print(f"NPZ: {npz_path}")
        print(f"u shape (train): {u.shape}")
        if full_rl:
            print(
                f"full-RL: n_episodes={run_kwargs.get('n_episodes')} "
                f"term_select={_term_select} "
                "(no fixed_term_names)"
            )
            print(
                f"live RL: gap={run_kwargs.get('sr_cascade_min_episode_gap')} aic_only={run_kwargs.get('early_stopping_aic_only')} fire_confirm_halt={run_kwargs.get('sr_cascade_fire_confirm_halt')} first_pass_floor={run_kwargs.get('rl_first_pass_floor_policy')} live_dim2_floor_k={run_kwargs.get('live_dim2_floor_k')} n_dim_ge2={run_kwargs.get('n_dim_ge2')} floor_margin_k={run_kwargs.get('floor_margin_k')} force_cascade_fire={False}"
            )
        print(f"Ground truth: {eq_cfg['ground_truth']}")
        print(f"Fixed terms: {fixed_terms if fixed_terms else '(none: full RL)'}")
        print(f"Seed: {seed}")
        print(f"BFGS: {bfgs_refinement_mode}")
        print(f"force_cascade_fire: {False}")
        print(f"force_refit: {force_refit}")
        print(f"fd: {FD_MODE} (TSN FiniteDifference; leftover local-poly off)")
        print("=" * 80)

        _seed_everything(seed)
        prev_terms = list(discovery_core.FIXED_TERMS)
        if not full_rl:
            discovery_core.FIXED_TERMS[:] = list(fixed_terms)
        use_our_fd = str(fd_degree_mode or FD_MODE).strip().lower() == "our_fd"
        _cap_store: list = []
        _cap_entered = False
        _cap_closed = False
        _ungate = _unary_capture_ungate_on()
        _sr_final_store = _sr_final_capture_store()
        _install_finder_func_diversity_boost(
            list(fixed_terms or ["u", "ux", "uxx", "uxxx", "uxxxx"])
        )
        _cap_cm = mech_candidate_capture(
            _cap_store,
            _ungate,
            census_store=None,
            census_source="off",
            sr_record_store=_sr_final_store,
            job_target=None,
        )
        try:
            _cap_cm.__enter__()
            _cap_entered = True
            wall0 = time.perf_counter()
            _pkl = Path(denoiser_cache_pkl) if denoiser_cache_pkl else None
            _cache_snap = _load_denoiser_cache(_pkl, False, "off", log=True)
            _col_stds, _ = _mech_alphabet_column_stds(
                u,
                x,
                _y,
                t,
                list(fixed_terms or ["u", "ux", "uxx", "uxxx", "uxxxx"]),
                xy_margin=0,
            )
            _simp_stamp: dict = {}
            _nrob_flag = str(nrob_expr_scoped_denoise or "off").strip().lower()
            if _nrob_flag not in ("off", "on"):
                _nrob_flag = "off"
            _nrob_select = str(
                nrob_expr_scoped_select or "consistent_else_pass1"
            ).strip().lower()
            if _nrob_select not in _NROB_EXPR_SCOPED_SELECTS:
                _nrob_select = "consistent_else_pass1"
            _nrob_shared_ctx = _nrob_shared_aic_ctx_mode(nrob_shared_aic_ctx)
            _nrob_tie = _nrob_shared_aic_tie_mode(nrob_shared_aic_tie)
            _nrob_edge = str(nrob_edge_crop or "off").strip().lower()
            if _nrob_edge not in _NROB_EDGE_CROP_CHOICES:
                _nrob_edge = "off"
            _nrob_scope = str(nrob_edge_crop_scope or "pass2").strip().lower()
            if _nrob_scope not in _NROB_EDGE_CROP_SCOPES:
                _nrob_scope = "pass2"
            try:
                _nrob_k = float(nrob_edge_crop_k)
            except (TypeError, ValueError):
                _nrob_k = 2.0
            if not np.isfinite(_nrob_k):
                _nrob_k = 2.0
            _nrob_level = str(nrob_edge_crop_level or "off").strip().lower()
            if _nrob_level not in _NROB_EDGE_CROP_LEVELS:
                _nrob_level = "off"
            _nrob_rule = str(nrob_edge_crop_rule or "kmed").strip().lower()
            if _nrob_rule not in _NROB_EDGE_CROP_RULES:
                _nrob_rule = "kmed"
            try:
                _nrob_z = float(nrob_edge_crop_z)
            except (TypeError, ValueError):
                _nrob_z = 3.0
            if not np.isfinite(_nrob_z) or _nrob_z <= 0.0:
                _nrob_z = 3.0
            _nrob_edge_position = _nrob_edge_crop_position_token(nrob_edge_crop_position)
            _nrob_stamp = _nrob_expr_scoped_blank(
                _nrob_flag,
                _nrob_select,
                _nrob_edge,
                _nrob_k,
                _nrob_scope,
                _nrob_level,
                _nrob_rule,
                _nrob_z,
                _nrob_shared_ctx,
                _nrob_tie,
            )
            _nrob_stamp["activated"] = _nrob_expr_scoped_activate(
                _nrob_flag, full_rl, use_clean_data
            )
            _nrob_stamp["nrob_noisy_carry_off"] = _nrob_carry_off_token
            if _nrob_carry_off_token == "on":
                print("[noisy-carry-off] on", flush=True)
            _nrob_stamp["edge_crop_position"] = _nrob_edge_position
            _nrob_stamp["edge_crop_wrap_sees_full"] = bool(
                _nrob_edge_position == "post_refresh"
            )
            _nrob_crop_2d = _nrob_on_off(nrob_edge_crop_2d)
            _nrob_cap_frac = (
                None
                if nrob_edge_crop_cap_frac is None
                else _nrob_coerce_edge_cap_frac(nrob_edge_crop_cap_frac)
            )
            _nrob_stamp["edge_crop_2d"] = _nrob_crop_2d
            _nrob_stamp["edge_crop_cap_frac"] = _nrob_cap_frac
            _nrob_stamp["edge_crop_refit_quantile"] = _nrob_on_off("off")
            try:
                with discovery_core.optional_derivative_mode(
                    mdbench_fd=False, local_poly_fd=not use_our_fd
                ):
                    with optional_simplify_thresholds(
                        stem,
                        rel_mode=mech_simplify_rel,
                        aniso=mech_simplify_aniso,
                        col_stds=_col_stds,
                        rel_scope=mech_simplify_rel_scope,
                        aniso_cols=mech_simplify_aniso_cols,
                        n_dim_ge2=_n_dim_ge2_from_y(_y),
                    ) as _simp_stamp:
                        _apply_warmup(run_kwargs, None, None)
                        _once_kwargs = dict(run_kwargs)
                        _once_kwargs["nrob_census_names"] = discovery_core._nrob_census_names_mode(
                            nrob_census_names
                        )
                        _once_kwargs["nrob_carry_band"] = str(nrob_carry_band or "literal")
                        _once_kwargs["nrob_carry_band_w_lo"] = float(nrob_carry_band_w_lo)
                        _once_kwargs["nrob_carry_band_w_hi"] = float(nrob_carry_band_w_hi)
                        _once_kwargs["nrob_carry_band_q"] = float(nrob_carry_band_q)
                        _once_kwargs["nrob_carry_band_final"] = _nrob_carry_band_final_mode("off")
                        _once_kwargs["nrob_carry_band_final_pool"] = (
                            _nrob_carry_band_final_pool(nrob_carry_band_final_pool)
                        )
                        _once_kwargs["nrob_carry_band_final_rule"] = (
                            _nrob_carry_band_final_rule(nrob_carry_band_final_rule)
                        )
                        _once_kwargs["nrob_carry_seed"] = str(nrob_carry_seed or "all_pairs")
                        _once_kwargs["nrob_carry_sr_window"] = str(
                            nrob_carry_sr_window or "run"
                        )
                        _once_kwargs["nrob_carry_sr_closure"] = str(
                            nrob_carry_sr_closure or "bases"
                        )
                        _once_kwargs["nrob_carry_sr_nonpoly"] = str(
                            nrob_carry_sr_nonpoly or "keep"
                        )
                        _guard_in = "off"
                        _once_kwargs["nrob_carry_sr_guard"] = (
                            "on" if _guard_in == "on" else "off"
                        )
                        _cred_in = "off"
                        _once_kwargs["nrob_sr_core_credit"] = (
                            "on" if _cred_in == "on" else "off"
                        )
                        _emit_in = "off"
                        _once_kwargs["nrob_sr_emit_route"] = (
                            "on" if _emit_in == "on" else "off"
                        )
                        _res_in = "off"
                        _once_kwargs["nrob_noisy_residual_product_notes"] = (
                            "on" if _res_in == "on" else "off"
                        )
                        _rs_in = "off"
                        _once_kwargs["nrob_noisy_hf_sr_residual_score"] = (
                            "on" if _rs_in == "on" else "off"
                        )
                        _once_kwargs["nrob_noisy_hf_sibling_divisor_closure"] = (
                            _nrob_hf_sibling_divisor_closure_mode("off")
                        )
                        _once_kwargs["nrob_noisy_sr_seed_divisor_closure"] = (
                            _nrob_sr_seed_divisor_closure_mode("off")
                        )
                        _once_kwargs["nrob_noisy_sr_seed_divisor_scope"] = (
                            _nrob_sr_seed_divisor_scope_mode(
                                nrob_noisy_sr_seed_divisor_scope
                            )
                        )
                        _once_kwargs["nrob_noisy_hf_sibling_breadth"] = (
                            _nrob_hf_sibling_breadth_mode(nrob_noisy_hf_sibling_breadth)
                        )
                        _once_kwargs["nrob_noisy_hf_sibling_gate_ref"] = (
                            _nrob_hf_sibling_gate_ref_mode(nrob_noisy_hf_sibling_gate_ref)
                        )
                        _once_kwargs["nrob_noisy_hf_pool_gap_relax"] = (
                            _nrob_hf_pool_gap_relax_mode(nrob_noisy_hf_pool_gap_relax)
                        )
                        _cs_in = "off"
                        _once_kwargs["nrob_noisy_hf_sr_coord_suppress"] = (
                            "on" if _cs_in == "on" else "off"
                        )
                        _ceil_in = "off"
                        _once_kwargs["nrob_noisy_hf_mse_ceiling"] = (
                            "hf_floor" if _ceil_in == "hf_floor" else "off"
                        )
                        _once_kwargs["nrob_noisy_hf_sr_mul_mutation_bias"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_search_volume"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_denoise_column_cleanup"] = (
                            "on"
                            if str(
                                nrob_noisy_hf_sr_denoise_column_cleanup or "off"
                            ).strip().lower()
                            == "on"
                            else "off"
                        )
                        _once_kwargs["nrob_noisy_hf_sr_decode_temperature"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_uhat_denoise_refine"] = (
                            "on"
                            if str(
                                nrob_noisy_hf_sr_uhat_denoise_refine or "off"
                            ).strip().lower()
                            == "on"
                            else "off"
                        )
                        _once_kwargs["nrob_denoiser_cache_isolate"] = "off"
                        _once_kwargs["nrob_uhat_refine_wrap_gate"] = (
                            "on"
                            if str(nrob_uhat_refine_wrap_gate or "off").strip().lower() == "on"
                            else "off"
                        )
                        try:
                            _wrap_z = float(nrob_uhat_refine_wrap_z_tau)
                        except (TypeError, ValueError):
                            _wrap_z = 3.0
                        if _wrap_z != _wrap_z or _wrap_z in (float("inf"), float("-inf")):
                            _wrap_z = 3.0
                        try:
                            _wrap_r = float(nrob_uhat_refine_wrap_r_tau)
                        except (TypeError, ValueError):
                            _wrap_r = 0.5
                        if _wrap_r != _wrap_r or _wrap_r in (float("inf"), float("-inf")):
                            _wrap_r = 0.5
                        _once_kwargs["nrob_uhat_refine_wrap_z_tau"] = float(_wrap_z)
                        _once_kwargs["nrob_uhat_refine_wrap_r_tau"] = float(_wrap_r)
                        _once_kwargs["nrob_uhat_refine_wrap_field"] = (
                            _nrob_uhat_refine_wrap_field_value(nrob_uhat_refine_wrap_field)
                        )
                        _wrap_skip = str(nrob_uhat_refine_wrap_skip or "keep_upstream").strip().lower()
                        _once_kwargs["nrob_uhat_refine_wrap_skip"] = (
                            "refd_unrefined" if _wrap_skip == "refd_unrefined" else "keep_upstream"
                        )
                        _surf = str(nrob_uhat_refine_surface or "spectral_wiener").strip().lower()
                        _once_kwargs["nrob_uhat_refine_surface"] = (
                            "n2_raw_whiteness" if _surf == "n2_raw_whiteness" else "spectral_wiener"
                        )
                        _pad_mode = str(nrob_n2_pad_follow_wrap or "off").strip().lower()
                        _once_kwargs["nrob_n2_pad_follow_wrap"] = (
                            "t_reflect" if _pad_mode == "t_reflect" else "off"
                        )
                        try:
                            _pad_w = float(nrob_n2_pad_width_frac)
                        except (TypeError, ValueError):
                            _pad_w = 0.5
                        if (
                            _pad_w != _pad_w
                            or _pad_w in (float("inf"), float("-inf"))
                            or _pad_w <= 0.0
                        ):
                            _pad_w = 0.5
                        _once_kwargs["nrob_n2_pad_width_frac"] = float(_pad_w)
                        _once_kwargs["nrob_n2_spec_admit"] = _nrob_n2_spec_admit_token("off")
                        try:
                            _admit_z = float(nrob_n2_spec_admit_z)
                        except (TypeError, ValueError):
                            _admit_z = 3.0
                        if (
                            _admit_z != _admit_z
                            or _admit_z in (float("inf"), float("-inf"))
                            or _admit_z <= 0.0
                        ):
                            _admit_z = 3.0
                        _once_kwargs["nrob_n2_spec_admit_z"] = float(_admit_z)
                        _once_kwargs["nrob_uhat_refine_hf_guard_rho"] = (
                            _nrob_uhat_refine_hf_guard_rho_value(None)
                        )
                        _once_kwargs["nrob_uhat_refine_hf_guard_fallback"] = (
                            _nrob_uhat_refine_hf_guard_fallback_value(
                                nrob_uhat_refine_hf_guard_fallback
                            )
                        )
                        _once_kwargs["nrob_noisy_hf_sr_uhat_ws_hybrid"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_uhat_midband_diffusivity"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_uhat_axis_anisotropy"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_denoise_train_deriv_midband"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_denoise_train_deriv_midband_warmup"] = "off"
                        _once_kwargs[
                            "nrob_noisy_hf_sr_denoise_train_deriv_midband_field_clamp_lambda"
                        ] = None
                        _once_kwargs["nrob_noisy_hf_sr_residual_guided_select"] = "off"
                        _once_kwargs["nrob_band_final_resid_weight"] = (
                            "uniform"
                            if str(nrob_band_final_resid_weight or "shaped").strip().lower()
                            == "uniform"
                            else "shaped"
                        )
                        _once_kwargs["nrob_noisy_hf_sr_residual_dual_hypothesis_protect"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_dual_hyp_atoms_pick_pressure"] = "off"
                        _prepick = str(
                            nrob_dual_hyp_atoms_prepick_protect or "all"
                        ).strip().lower()
                        if _prepick not in ("all", "top1", "none"):
                            _prepick = "all"
                        _once_kwargs["nrob_dual_hyp_atoms_prepick_protect"] = _prepick
                        _once_kwargs["nrob_dual_hyp_same_scorer"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_dual_hyp_winner_apply_commit"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_eiv_uhat_target_aic_pick"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_committed_atoms_hygiene"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_eiv_lambda_unit_scale_pick"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_organic_product_ledger_merge"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_clear_product_prefer_state_order1"] = "off"
                        _once_kwargs[
                            "nrob_noisy_hf_sr_product_protect_residual_clear_order2_coprod"
                        ] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic"] = "off"

                        _once_kwargs[
                            "nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit"
                        ] = "off"
                        _once_kwargs[
                            "nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer"
                        ] = "off"
                        _once_kwargs[
                            "nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer"
                        ] = "off"
                        _once_kwargs[
                            "nrob_noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic"
                        ] = "off"
                        _nrob_multiterm_offer_tok = str(
                            nrob_noisy_hf_sr_multiterm_emitted_offer or "off"
                        ).strip().lower()
                        _once_kwargs["nrob_noisy_hf_sr_multiterm_emitted_offer"] = (
                            _nrob_multiterm_offer_tok
                            if _nrob_multiterm_offer_tok in ("on", "compete")
                            else "off"
                        )
                        _nrob_compete_tie_tok = str(
                            nrob_multiterm_compete_tie or ""
                        ).strip().lower()
                        _once_kwargs["nrob_multiterm_compete_tie"] = (
                            "clear" if _nrob_compete_tie_tok == "clear" else "full"
                        )
                        _nrob_oob_gate_raw = nrob_multiterm_oob_gate
                        if _nrob_oob_gate_raw is None or str(_nrob_oob_gate_raw).strip() == "":
                            _once_kwargs["nrob_multiterm_oob_gate"] = (
                                tsn._nrob_multiterm_oob_gate_normalize("label")
                            )
                        else:
                            _once_kwargs["nrob_multiterm_oob_gate"] = (
                                tsn._nrob_multiterm_oob_gate_normalize(_nrob_oob_gate_raw)
                            )
                        _once_kwargs["nrob_noisy_holdout_prune"] = "off"
                        _once_kwargs["nrob_noisy_block_cv_drop"] = (
                            tsn._nrob_noisy_block_cv_drop_normalize("off")
                        )
                        _once_kwargs["nrob_noisy_sr_refit_min_keep_1"] = (
                            tsn._nrob_noisy_sr_refit_min_keep_1_normalize("off")
                        )
                        _once_kwargs["nrob_noisy_sr_refit_min_keep_floor"] = (
                            nrob_noisy_sr_refit_min_keep_floor
                        )
                        _once_kwargs["nrob_sr_refit_floor_ref"] = (
                            nrob_sr_refit_floor_ref
                        )
                        _once_kwargs["nrob_sr_refit_floor_mad_k"] = (
                            nrob_sr_refit_floor_mad_k
                        )
                        _once_kwargs["nrob_noisy_sr_final_c_mode"] = (
                            nrob_noisy_sr_final_c_mode
                        )
                        _once_kwargs["nrob_noisy_field_gates"] = "off"
                        _once_kwargs["nrob_noisy_sr_refit_floor_rmin"] = (
                            nrob_noisy_sr_refit_floor_rmin
                        )
                        _once_kwargs["nrob_band_final_rescore"] = (
                            tsn._nrob_band_final_rescore_normalize("off")
                        )
                        _once_kwargs["nrob_noisy_carry_relabel_ineligible"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_order4_pass2_when_multiterm"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_clear_product_prune_protect"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_force_drop_nonprotected_clear_products"] = (
                            "off"
                        )
                        _once_kwargs["nrob_noisy_hf_sr_force_drop_nonprotected_clear_atoms"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_post_drop_fullgrid_relstsq"] = "off"
                        _once_kwargs["nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq"] = (
                            "on"
                            if str(
                                nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq or "off"
                            ).strip().lower()
                            == "on"
                            else "off"
                        )
                        _once_kwargs["nrob_compose_band_stash"] = _nrob_compose_band_stash("off")
                        _md_reject = "off"
                        if _md_reject not in ("off", "count", "aic_drop1"):
                            _md_reject = "off"
                        _once_kwargs["nrob_carry_md_reject"] = _md_reject
                        _once_kwargs["nrob_full_grid_estimator_stamp"] = str(
                            nrob_full_grid_estimator_stamp or "off"
                        )
                        _once_kwargs["nrob_full_grid_lowpass_stamp"] = str(
                            nrob_full_grid_lowpass_stamp or "off"
                        )
                        if full_rl:
                            _once_kwargs.pop("return_on_success", None)
                        if use_clean_data is not None:
                            _once_kwargs["use_clean_data"] = bool(use_clean_data)
                        if noise_level is not None:
                            _once_kwargs["noise_level"] = float(noise_level)
                        if noisy_loss_profile is not None:
                            _once_kwargs["noisy_loss_profile"] = str(noisy_loss_profile)
                        if freq_hf_spectral_weight is not None:
                            _once_kwargs["freq_hf_spectral_weight"] = float(
                                freq_hf_spectral_weight
                            )
                        if freq_hf_deriv_hf_weight is not None:
                            _once_kwargs["freq_hf_deriv_hf_weight"] = float(
                                freq_hf_deriv_hf_weight
                            )
                        if freq_hf_cutoff_ratio is not None:
                            _once_kwargs["freq_hf_cutoff_ratio"] = float(
                                freq_hf_cutoff_ratio
                            )
                        if freq_hf_cutoff_source is not None:
                            _once_kwargs["freq_hf_cutoff_source"] = str(
                                freq_hf_cutoff_source
                            )
                        if freq_hf_edge_margin is not None:
                            _once_kwargs["freq_hf_edge_margin"] = float(
                                freq_hf_edge_margin
                            )
                        _bdr_once = "off"
                        if _bdr_once not in ("", "off"):
                            _once_kwargs["noisy_freq_hf_boundary"] = _bdr_once
                        if freq_hf_full_every_n is not None:
                            _once_kwargs["freq_hf_full_every_n"] = int(
                                freq_hf_full_every_n
                            )
                        if freq_hf_full_every_n_ref_bs is not None:
                            _once_kwargs["freq_hf_full_every_n_ref_bs"] = int(
                                freq_hf_full_every_n_ref_bs
                            )
                        if freq_hf_full_cadence_scope is not None:
                            _once_kwargs["freq_hf_full_cadence_scope"] = str(
                                freq_hf_full_cadence_scope
                            ).strip().lower()
                        if freq_hf_full_spectral_weight_scope is not None:
                            _once_kwargs["freq_hf_full_spectral_weight_scope"] = str(
                                freq_hf_full_spectral_weight_scope
                            ).strip().lower()
                        if freq_hf_full_spectral_weight_mult is not None:
                            _once_kwargs["freq_hf_full_spectral_weight_mult"] = float(
                                freq_hf_full_spectral_weight_mult
                            )
                        if freq_hf_norm_scale is not None:
                            _once_kwargs["freq_hf_norm_scale"] = str(freq_hf_norm_scale)
                        if freq_hf_full_fade is not None:
                            _once_kwargs["freq_hf_full_fade"] = str(freq_hf_full_fade)
                        if freq_hf_full_fade_warmup_frac is not None:
                            _once_kwargs["freq_hf_full_fade_warmup_frac"] = float(
                                freq_hf_full_fade_warmup_frac
                            )
                        if freq_hf_cutoff_mode is not None:
                            _once_kwargs["freq_hf_cutoff_mode"] = str(
                                freq_hf_cutoff_mode
                            )
                        if freq_hf_floor_k is not None:
                            _once_kwargs["freq_hf_floor_k"] = float(freq_hf_floor_k)
                        if noisy_denoise_norm_strategy is not None:
                            _once_kwargs["noisy_denoise_norm_strategy"] = str(
                                noisy_denoise_norm_strategy
                            )
                        try:
                            _nb_once = 0
                        except (TypeError, ValueError):
                            _nb_once = 0
                        if noisy_denoise_norm_auto_ratio is not None:
                            _once_kwargs["noisy_denoise_norm_auto_ratio"] = float(
                                noisy_denoise_norm_auto_ratio
                            )
                        if noisy_denoise_batch_trigger is not None:
                            _once_kwargs["noisy_denoise_batch_trigger"] = str(
                                noisy_denoise_batch_trigger
                            )
                        if noisy_denoise_batch_tau is not None:
                            _once_kwargs["noisy_denoise_batch_tau"] = float(
                                noisy_denoise_batch_tau
                            )
                        if noisy_denoise_fast_loader:
                            _once_kwargs["noisy_denoise_fast_loader"] = True
                        if noisy_denoise_fast_loader_scope is not None:
                            _once_kwargs["noisy_denoise_fast_loader_scope"] = str(
                                noisy_denoise_fast_loader_scope
                            ).strip().lower()
                        _cli_prof = _once_kwargs.get("noisy_loss_profile")
                        if _cli_prof is None:
                            _cli_prof = noisy_loss_profile
                        _res_prof, _once_kwargs = (
                            _apply_noisy_loss_profile_grid_resolve(
                                noisy_loss_profile_grid_resolve,
                                u,
                                _y,
                                _cli_prof,
                                _once_kwargs,
                                noisy_grid_resolve_axes=noisy_grid_resolve_axes,
                            )
                        )
                        if _res_prof is not None:
                            _once_kwargs["noisy_loss_profile"] = str(_res_prof)
                        print(
                            "[grid-resolve] "
                            f"flag={str(noisy_loss_profile_grid_resolve or 'off')} "
                            f"n_spatial={_n_spatial_dims_from_uy(u, _y)} "
                            f"profile={_once_kwargs.get('noisy_loss_profile')}",
                            flush=True,
                        )
                        _once_kwargs.pop("freq_dc_anchor_weight", None)
                        if full_rl:
                            import inspect

                            if not _noisy_entry:
                                _restore_clean_leak_keys(_once_kwargs)
                            _rl_allowed = set(
                                inspect.signature(discovery_core.run_rl_once).parameters
                            )
                            _rl_kw = {
                                k: v for k, v in _once_kwargs.items() if k in _rl_allowed
                            }
                            _rl_dropped = sorted(
                                k for k in _once_kwargs if k not in _rl_allowed
                            )
                            if _rl_dropped:
                                print(
                                    "[full-rl] run_rl_once owns these (benchmark "
                                    f"defaults): {_rl_dropped}"
                                )
                            _nrob_ctx_pass_i = [0]
                            _nrob_live_snaps = []

                            def _nrob_rl_call():
                                tsn.nrob_reset_live_full_grid_holder()
                                if _nrob_ctx_dir is None:
                                    tsn.set_nrob_ctx_capture(None, None)
                                else:
                                    _nrob_ctx_pass_i[0] += 1
                                    tsn.set_nrob_ctx_capture(
                                        _nrob_ctx_dir,
                                        "pass1" if _nrob_ctx_pass_i[0] == 1 else "pass2",
                                    )
                                if _nrob_sib_dir is None:
                                    tsn.set_nrob_sibling_call_capture(None)
                                else:
                                    tsn.set_nrob_sibling_call_capture(_nrob_sib_dir)
                                _out = discovery_core.run_rl_once(
                                    u,
                                    x,
                                    t,
                                    pde_name,
                                    bfgs_refinement_mode=bfgs_refinement_mode,
                                    quiet=False,
                                    **_rl_kw
                                )
                                _nrob_live_snaps.append(tsn.nrob_live_full_grid_snapshot())
                                return _out

                            _edge_on = _nrob_edge_crop_on(
                                _nrob_stamp["activated"], _nrob_edge
                            )
                            _edge_stat = _nrob_edge_data_stat(
                                _nrob_stamp["activated"], _nrob_edge, _nrob_level
                            )
                            _data_on = _edge_stat is not None
                            _st1 = None
                            if _data_on and _nrob_scope == "both":
                                with _nrob_data_edge_crop_arm(
                                    _nrob_rule,
                                    _nrob_z,
                                    _nrob_k,
                                    _edge_stat,
                                    _nrob_edge_position,
                                    _nrob_crop_2d,
                                    _nrob_cap_frac,
                                ):
                                    result = _nrob_rl_call()
                                _nrob_stamp["edge_pass1"] = _nrob_take_data_edge_stamp()
                            else:
                                result = _nrob_rl_call()
                            if _nrob_live_snaps:
                                _nrob_log_live_snap(_nrob_stamp, "pass1", _nrob_live_snaps[0])
                            _p1 = _nrob_fill_pass1(_nrob_stamp, result, "off")
                            if _nrob_stamp["activated"] and _nrob_expr_scoped_should_rerun(
                                _p1["expression"],
                                _nrob_stamp,
                                scope=freq_hf_full_cadence_scope,
                                u=u,
                                pde_name=pde_name,
                                y_coords=None,
                            ):
                                _nrob_stamp["rerun"] = True
                                tsn.set_freq_hf_full_cadence_names_override(
                                    _p1["atoms"]
                                )
                                _st2 = None
                                if _data_on:
                                    with _nrob_data_edge_crop_arm(
                                        _nrob_rule,
                                        _nrob_z,
                                        _nrob_k,
                                        _edge_stat,
                                        _nrob_edge_position,
                                        _nrob_crop_2d,
                                        _nrob_cap_frac,
                                    ):
                                        _result2 = _nrob_rl_call()
                                    _nrob_stamp["edge_pass2"] = _nrob_take_data_edge_stamp()
                                else:
                                    _result2 = _nrob_rl_call()
                                if len(_nrob_live_snaps) >= 2:
                                    _nrob_log_live_snap(
                                        _nrob_stamp, "pass2", _nrob_live_snaps[1]
                                    )
                                _p2 = _nrob_snapshot_pass(_result2)
                                _nrob_stamp["pass2_expression"] = _p2["expression"]
                                _nrob_stamp["pass2_cache_key"] = _p2["cache_key"]
                                _nrob_stamp["pass2_denoise"] = dict(_p2["denoise"])
                                _nrob_stamp["pass2_terms_ok"] = _p2["terms_ok"]
                                _nrob_stamp["pass2_atoms"] = list(_p2["atoms"])
                                _nrob_stamp["pass2_max_order"] = _p2["max_order"]
                                _nrob_copy_census_fields(_nrob_stamp, _result2, "pass2")
                                _nrob_copy_carry_band(_nrob_stamp, "pass2", "off")
                                _nrob_copy_carry_md_reject(_nrob_stamp, "pass2")
                                _nrob_copy_sibling_refit(_nrob_stamp, "pass2")
                                if _st2 is not None and _st2.get("m") is not None:
                                    _nrob_stamp["edge_m"] = _st2.get("m")
                                    _nrob_stamp["edge_m_left"] = _st2.get("m_left")
                                    _nrob_stamp["edge_m_right"] = _st2.get("m_right")
                                    _nrob_stamp["edge_cap"] = _st2.get("cap")
                                    _nrob_stamp["edge_median_r"] = _st2.get("median_r")
                                    _nrob_stamp["edge_margin_nx"] = _st2.get("margin_nx")
                                _keep2 = _nrob_select == "pass2" or (
                                    _nrob_select == "consistent_else_pass1"
                                    and _nrob_pass2_consistent(
                                        _p1["expression"], _p2["expression"]
                                    )
                                )
                                if _keep2:
                                    result = _result2
                                    _nrob_stamp["selected"] = "pass2"
                                result = _nrob_offer_sr_emitted_bases_and_band_final(
                                    _nrob_stamp,
                                    result,
                                    _nrob_live_snaps[-1] if _nrob_live_snaps else None,
                                    "off",
                                    nrob_carry_band_final_pool,
                                    nrob_carry_band_final_rule,
                                )
                            elif _nrob_stamp["activated"]:
                                try:
                                    _offer_ok = tsn._nrob_sr_emitted_bases_offer_eligible()
                                except Exception:
                                    _offer_ok = False
                                if _offer_ok:
                                    result = _nrob_offer_sr_emitted_bases_and_band_final(
                                        _nrob_stamp,
                                        result,
                                        _nrob_live_snaps[-1] if _nrob_live_snaps else None,
                                        "off",
                                        nrob_carry_band_final_pool,
                                        nrob_carry_band_final_rule,
                                    )
                            if (
                                _nrob_stamp.get("edge_m") is None
                                and _st1 is not None
                                and _st1.get("m") is not None
                            ):
                                _nrob_stamp["edge_m"] = _st1.get("m")
                                _nrob_stamp["edge_m_left"] = _st1.get("m_left")
                                _nrob_stamp["edge_m_right"] = _st1.get("m_right")
                                _nrob_stamp["edge_cap"] = _st1.get("cap")
                                _nrob_stamp["edge_median_r"] = _st1.get("median_r")
                                _nrob_stamp["edge_margin_nx"] = _st1.get("margin_nx")
                            _nrob_fill_edge_obs(_nrob_stamp, _nrob_stamp.get("edge_pass2"))
                            _nrob_fill_edge_obs(_nrob_stamp, _nrob_stamp.get("edge_pass1"))
                            result = _nrob_halt_final_pick(
                                result,
                                _nrob_stamp,
                                flag=nrob_noisy_halt_final_pick,
                                trigger=run_kwargs.get("noisy_final_pick_trigger"),
                                u_field=u,
                                use_live_holder=True,
                                episode_sr_support_stamp=episode_keep_sr_support_stamp,
                            )
            finally:
                if _cap_entered and not _cap_closed:
                    try:
                        _cap_cm.__exit__(None, None, None)
                    except Exception:
                        pass
                    _cap_closed = True
                discovery_core.FIXED_TERMS[:] = prev_terms
                tsn.set_freq_hf_full_cadence_names_override(None)
                tsn.arm_nrob_pool_stats_stamp("off")
                tsn.set_nrob_data_edge_crop_fn(None)
                tsn.set_term_select_mode("policy")
                tsn.set_nrob_ctx_capture(None, None)
                tsn.set_nrob_sibling_call_capture(None)
                tsn.set_nrob_replay_ctx_pkl(None)
                tsn.set_nrob_replay_force_sr_fire("off")

            outer_wall = float(time.perf_counter() - wall0)
            result = _normalize_tsn_result(result)
            _expr_before_hooks = (
                result.get("expression") if isinstance(result, dict) else None
            )
            if isinstance(result, dict):
                result["return_hook"] = {
                    "skip": "compose_on",
                    "changed": False,
                    "wrapper_called": False,
                }
            _expr_before_chain = (
                result.get("expression") if isinstance(result, dict) else None
            )
            row = _result_row(
                stem=stem,
                pde_name=pde_name,
                target_key="ut",
                npz_path=npz_path,
                fixed_terms=score_terms,
                seed=seed,
                bfgs_refinement_mode=bfgs_refinement_mode,
                force_refit=force_refit,
                run_kwargs=run_kwargs,
                result=result,
                outer_wall=outer_wall,
            )
            if isinstance(result, dict) and "return_hook" in result:
                row["return_hook"] = result["return_hook"]
            row["full_rl"] = bool(full_rl)
            row["rl_episodes"] = run_kwargs.get("n_episodes") if full_rl else None
            row["nrob_expr_scoped"] = _nrob_stamp
            if noisy_loss_profile is not None:
                _attach_noisy_scores(
                    row, stem=stem, pde_name=pde_name, fixed_terms=score_terms
                )
            _dump_denoiser_cache(_pkl, _cache_snap)
            row.update(_simp_stamp)
            if _nrob_array_on:
                _nrob_dim_stamp = tsn.LAST_NROB_PREPROCESS_DIM_STAMP
                row["nrob_array_dims"] = (
                    dict(_nrob_dim_stamp) if isinstance(_nrob_dim_stamp, dict) else None
                )
            _captured_snap = list(_cap_store)
            _maybe_apply(row, u, x, None, t)
            _feed_diversity_pool_into_captured(_cap_store)
            _append_shared_sr_finals(_cap_store, _sr_final_store)
            _maybe_unary_structure_refit(
                row,
                u,
                x,
                None,
                t,
                captured=_cap_store,
                pde_name=pde_name,
                sr_final_records=_sr_final_store,
            )
            _maybe_residual_sr_compose(
                row, u, x, None, t, captured=_cap_store, pde_name=pde_name
            )
            _finalize_finder_func_diversity_boost(row)
            row["install_term_names"] = list(
                _FFD_STATE.get("install_term_names") or []
            )
            _maybe_diversity_pool_joint_refit(
                row, u, x, None, t, pde_name=pde_name
            )
            import os as _os_b

            _cap_d = _os_b.environ.get("CAPTURE_PKL", "").strip()
            return row
        finally:
            _uninstall_finder_func_diversity_boost()


_FIXED_TERMS_1D_ALLOWED = frozenset(
    {"u", "ux", "uxx", "uxxx", "uxxxx", "x"}
)


def _nrob_cadence_override_names(raw) -> list[str]:
    text = str(raw or "").strip()
    if not text or text.lower() == "off":
        return []


def run_multivar_core_once(
    *,
    stem: str,
    pde_name: str,
    target_key: str,
    seed: int,
    bfgs_refinement_mode: str,
    force_cascade_fire: bool = False,
    force_refit: bool = False,
    mech_sparse_aic_slack: float = MECH_HALT_SPARSE_AIC_SLACK,
    optional_settings: dict | None = None,
    full_rl: bool = False,
    rl_episodes: int | None = None,
    mech_shape_gate: bool = CORE_MECH_SHAPE_GATE,
    mech_interior_margin: str = MECH_INTERIOR_MARGIN_DEFAULT,
    mech_interior_xy: int = MECH_INTERIOR_XY_DEFAULT,
    mech_interior_scope: str = MECH_INTERIOR_SCOPE_DEFAULT,
    mech_simplify_rel: str = MECH_SIMPLIFY_REL_DEFAULT,
    mech_simplify_aniso: float = MECH_SIMPLIFY_ANISO_DEFAULT,
    mech_simplify_rel_scope: str = MECH_SIMPLIFY_REL_SCOPE_DEFAULT,
    mech_simplify_aniso_cols: str = MECH_SIMPLIFY_ANISO_COLS_DEFAULT,
    parent_k: int = 1,
    parent_degree: str = "sr",
    parent_seed=None,
    parent0_b: str = "uniform",
    cover_b: str = "overlap",
    rl_refit_reward: str = "off",
    rl_refit_reward_k: int = 3,
    rl_refit_reward_budget_s: float = 30.0,
    state_closure_b: str = "off",
    clean_inert_gate: str = "entry",
) -> dict:
    _noisy_entry = _noisy_entry_b(clean_inert_gate, None, None)
    _allowed_multivar = {NLS_STEM, RD_STEM, SG_STEM} | set(
        SOURCEFREE_MULTIVAR_STEMS
    )
    if stem not in _allowed_multivar:
        raise ValueError(f"{stem!r} is not a supported multivar stem")
    if target_key not in MULTIVAR_TARGETS:
        raise ValueError(f"Multivar target must be ut|vt, got {target_key!r}")
    npz_path = resolve_npz(stem, None)
    u, x, y, _z, t = load_mdbench_train(npz_path, pde_name=pde_name)
    shape_gate = bool(
        np.asarray(u).ndim == 4 and int(np.asarray(u).shape[-1]) >= 2
    )
    gate_on = bool(mech_shape_gate) and shape_gate
    _gates = _multivar_data_gates(u, mech_shape_gate)
    n_state_on = bool(_gates["n_state_on"])
    if gate_on:
        if not full_rl:
            force_cascade_fire = True
        force_refit = True
    _exit_b = tsn._exit_n(None)
    if _exit_b is not None and not full_rl:
        force_cascade_fire = False
        force_refit = False
    if full_rl:
        fixed_terms = []
    eq_cfg = get_pde_equation_config(pde_name, target_key)
    use_mech_fd_acc4 = gate_on
    use_mech_halt_multiterm = n_state_on
    use_ban_unary = n_state_on
    run_kwargs = build_multivar_discovery_kwargs(
        target_key=target_key,
        quiet=False,
        bfgs_refinement_mode=bfgs_refinement_mode,
        force_cascade_fire=force_cascade_fire,
        force_refit=force_refit,
        fixed_terms=fixed_terms,
        ban_tan_family=False,
        ban_unary_family=use_ban_unary,
        mech_halt_multiterm=use_mech_halt_multiterm,
        mech_sparse_aic_slack=float(mech_sparse_aic_slack),
        optional_settings=optional_settings,
    )
    if not _noisy_entry:
        _restore_clean_leak_keys(run_kwargs)
    _draw_b = "off"
    if _draw_b not in ("off", "greedy_sigma"):
        raise ValueError(f"parent_draw must be off or greedy_sigma, got {'off'!r}")
    try:
        _k_d = int(1 if parent_k is None else parent_k)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"parent_k must be an int >= 1, got {parent_k!r}"
        ) from exc
    if _k_d < 1:
        raise ValueError(
            f"parent_k must be >= 1, got {parent_k!r}"
        )
    _deg_d = str(parent_degree or "sr").strip().lower()
    if _deg_d not in ("sr", "2", "3", "plus1"):
        raise ValueError(
            "parent_degree must be sr, 2, 3, or plus1, "
            f"got {parent_degree!r}"
        )
    _frozen_b = "off"
    _parent0 = str(parent0_b or "uniform").strip().lower()
    _cover = str(cover_b or "overlap").strip().lower()
    if _frozen_b not in ("off", "p0", "p1"):
        raise ValueError(f"frozen_bags must be off, p0, or p1, got {'off'!r}")
    if _parent0 not in ("uniform", "greedy"):
        raise ValueError(
            "parent0_b must be uniform or greedy, "
            f"got {parent0_b!r}"
        )
    if _cover not in ("overlap", "disjoint"):
        raise ValueError(
            "cover_b must be overlap or disjoint, "
            f"got {cover_b!r}"
        )
    _seed_b = parent_seed
    if _seed_b is not None:
        try:
            _seed_b = int(_seed_b)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "parent_seed must be an int, "
                f"got {parent_seed!r}"
            ) from exc
    if _seed_b is None and (
        (_draw_b == "greedy_sigma" and _k_d > 1)
        or _parent0 == "greedy"
    ):
        raise ValueError(
            "parent_seed is required when parent draw is "
            "greedy_sigma and K>1, or when parent0 is greedy"
        )
    run_kwargs["parent_draw"] = _draw_b
    run_kwargs["parent_k"] = _k_d
    run_kwargs["parent_degree"] = _deg_d
    run_kwargs["parent_seed"] = _seed_b
    run_kwargs["frozen_bags"] = _frozen_b
    run_kwargs["parent0_b"] = _parent0
    run_kwargs["cover_b"] = _cover
    run_kwargs["reward_dump"] = ""
    run_kwargs["reward_dump_exit_episodes"] = _exit_b
    run_kwargs["reward_dump_seed"] = int(seed)
    _diag = "off"
    if _diag not in ("on", "off"):
        raise ValueError(f"dump_diag must be on or off, got {'off'!r}")
    run_kwargs["dump_diag"] = _diag
    _refit = "off"
    if _refit not in ("on", "off"):
        raise ValueError(f"diag_refit must be on or off, got {'off'!r}")
    run_kwargs["diag_refit"] = _refit
    _mode_q = str(rl_refit_reward or "off").strip().lower()
    if _mode_q not in ("off", "raw", "neglog"):
        raise ValueError(
            "rl_refit_reward must be off, raw, or neglog, "
            f"got {rl_refit_reward!r}"
        )
    try:
        _k_e = int(rl_refit_reward_k)
    except (TypeError, ValueError):
        _k_e = 3
    try:
        _budget = float(rl_refit_reward_budget_s)
    except (TypeError, ValueError):
        _budget = 30.0
    run_kwargs["rl_refit_reward"] = _mode_q
    run_kwargs["rl_refit_reward_k"] = _k_e
    run_kwargs["rl_refit_reward_budget_s"] = _budget
    _keep_b = "off"
    if _keep_b not in SR_COL_KEEP_CHOICES:
        _keep_b = "off"
    run_kwargs["sr_col_keep"] = _keep_b
    _mode_b = str(state_closure_b or "off").strip().lower()
    if _mode_b not in ("off", "n_state"):
        raise ValueError(
            "state_closure_b must be off or n_state, "
            f"got {state_closure_b!r}"
        )
    run_kwargs["state_closure_b"] = _mode_b
    run_kwargs["closure_json"] = ""
    if full_rl:
        _los = "off"
        _lrs = "off"
        _lfs = "off"
        _lcap = 2
        _lnb = "off"
        _lne = "off"
        if optional_settings:
            _los = str(optional_settings.get("live_overlay_skip") or "off").strip().lower()
            if _los not in ("off", "on"):
                _los = "off"
            _lrs = str(
                optional_settings.get("live_redraw_run_seed") or "off"
            ).strip().lower()
            if _lrs not in ("off", "seed"):
                _lrs = "off"
            _lfs = str(optional_settings.get("live_fire_slot") or "off").strip().lower()
            if _lfs not in ("off", "parity_cap"):
                _lfs = "off"
            try:
                _lcap = int(optional_settings.get("live_fire_payload_cap") or 2)
            except (TypeError, ValueError):
                _lcap = 2
            if _lcap < 1:
                _lcap = 2
            _lnb = str(
                optional_settings.get("live_nstate_band") or "off"
            ).strip().lower()
            if _lnb not in ("off", "ceiling", "ceiling_floor"):
                _lnb = "off"
            _kne = _coerce_live_nstate_episodes(
                optional_settings.get("live_nstate_episodes")
            )
            _lne = "off" if _kne is None else str(_kne)
            _ld2 = optional_settings.get("live_dim2_floor_k", "off")
            _ld2ff = optional_settings.get("live_dim2_fire_floor", "off")
            _lmrc = optional_settings.get("live_multidim_reject_consistent", "off")
            _lmrfs = optional_settings.get("live_multidim_reject_fallback_slack", "off")
            _lmrfc = optional_settings.get("live_multidim_reject_fallback_compose", "off")
            _lmrcm = optional_settings.get("live_multidim_compose_interior_margin", "1")
            _lscale = optional_settings.get("live_multidim_compose_aic_scale", "off")
            _lalph = optional_settings.get("live_multidim_compose_alphabet", "episode")
            _lwin = optional_settings.get("live_multidim_compose_sr_window", "run")
            _lclo = optional_settings.get("live_multidim_compose_sr_closure", "bases")
            _lcons = optional_settings.get("live_multidim_compose_consult", "off")
            _lscore = optional_settings.get("live_multidim_compose_score", "post_score")
            _lscope = optional_settings.get("live_multidim_consult_scope", "full")
            _lmarg = optional_settings.get("live_multidim_compose_margin", "0")
            _lmrp = optional_settings.get("live_multidim_reject_promote", "off")
            _lmrps = optional_settings.get("live_multidim_reject_promote_slack", "off")
            _lmrss = optional_settings.get("live_multidim_reject_skip_scope", "stale_only")
            _lnfp = optional_settings.get("live_newbest_require_finite_post", "off")
            _g18g = optional_settings.get("compose_refit_guard_b", "off")
            _stream_opt = optional_settings.get("full_grid_score_stream", "off")
            _g160c = optional_settings.get("full_grid_score_chunk", 1)
            _g160p = optional_settings.get("parity_log", "")
            _g18s = optional_settings.get("compose_budget_scope_b", "target")
            _pre_rank_opt = optional_settings.get("compose_pre_rank", "off")
            _g52m = optional_settings.get("compose_tiny_drop_b", "raw")
            _g52t = optional_settings.get("compose_tiny_tau_b", 0.01)
            _g52p = optional_settings.get("compose_ratio_log_b", "")
            _g90m = optional_settings.get("md_effective_terms", "off")
            _g90t = optional_settings.get("md_effective_tau", 0.01)
            _g91s = optional_settings.get("drop1_score", "aic")
            _g91m = optional_settings.get("drop1_margin", 0.0)
            _g91f = optional_settings.get("md_fire_confirm_reject", "off")
            _exempt_order = optional_settings.get("rl_state_exempt_order", "off")
            _coord_mode_opt = optional_settings.get("rl_coord_mode", "absorb")
            _g98n = optional_settings.get("rl_min_terms_nstate", None)
            _g53k = optional_settings.get("md_compose_min_keep", "off")
            _g53e = optional_settings.get("md_compose_improve_eps", 0.0)
            _g53d = optional_settings.get("compose_context_dump_b", "")
            _g18rss = optional_settings.get("rss_watchdog_gb", None)
            _g18e = optional_settings.get("aic_expand_guard", "off")
            _g18ec = optional_settings.get("aic_expand_cap", 20000)
            _g18bk = optional_settings.get("bound_k_b", "unexpanded")
            _g18bl = optional_settings.get("bound_log_b", "")
            _g18sc = optional_settings.get("expand_scope_b", "aic")
            _g18fb = optional_settings.get("parse_fallback_b", "skip")
            _g18pl = optional_settings.get("parse_log_b", "")
        _g21ff = "off"
        _g21k = None
        if optional_settings:
            _g21ff = optional_settings.get("nrob_noisy_fire_floor", "off")
            _g21k = optional_settings.get("nrob_noisy_fire_floor_k", None)
        _apply_live_rl_loop(
            run_kwargs,
            rl_episodes=rl_episodes,
            live_redraw_run_seed=_lrs,
            live_fire_slot=_lfs,
            live_fire_payload_cap=_lcap,
            seed=seed,
            n_state_on=n_state_on,
            live_dim2_floor_k=_ld2,
            live_multidim_reject_fallback_compose=_lmrfc,
            live_multidim_compose_interior_margin=_lmrcm,
            live_multidim_compose_aic_scale=_lscale,
            live_multidim_compose_alphabet=_lalph,
            live_multidim_compose_sr_window=_lwin,
            live_multidim_compose_sr_closure=_lclo,
            live_multidim_compose_consult=_lcons,
            live_multidim_compose_score=_lscore,
            live_multidim_consult_scope=_lscope,
            live_multidim_compose_margin=_lmarg,
            live_multidim_reject_skip_scope=_lmrss,
            compose_refit_guard_b=_g18g,
            full_grid_score_stream=_stream_opt,
            full_grid_score_chunk=_g160c,
            compose_budget_scope_b=_g18s,
            compose_tiny_drop_b=_g52m,
            compose_tiny_tau_b=_g52t,
            md_effective_terms=_g90m,
            md_effective_tau=_g90t,
            drop1_score=_g91s,
            drop1_margin=_g91m,
            md_fire_confirm_reject=_g91f,
            rl_coord_mode=_coord_mode_opt,
            md_compose_min_keep=_g53k,
            md_compose_improve_eps=_g53e,
            aic_expand_guard=_g18e,
            aic_expand_cap=_g18ec,
            bound_k_b=_g18bk,
            expand_scope_b=_g18sc,
            parse_fallback_b=_g18fb,
            n_dim_ge2=_n_dim_ge2_from_y(y),
        )
        run_kwargs["min_terms"] = int(
            PDE_DISCOVERY_BENCHMARK_KWARGS_MULTIVAR.get("min_terms", 2)
        )
        run_kwargs["return_on_success"] = True
    _apply_max_terms(
        run_kwargs,
        fixed_terms,
        stem=stem,
    )

    print("=" * 80)
    mode_tag = "full-RL" if full_rl else "fixed-term"
    print(f"CORE {mode_tag}: {stem} -> {pde_name} / {target_key}")
    print(f"NPZ: {npz_path}")
    print(f"u stack shape (train): {u.shape}")
    print(
        f"mech shape gate: requested={bool(mech_shape_gate)} "
        f"data(n_state>=2 & 2D)={shape_gate} -> active={gate_on} "
        f"n_state_on={n_state_on}"
    )
    if full_rl:
        print(
            f"full-RL: n_episodes={run_kwargs.get('n_episodes')} "
            "(RL selects atom sets; no fixed_term_names)"
        )
        print(
            "live RL: "
            f"gap={run_kwargs.get('sr_cascade_min_episode_gap')} "
            f"aic_only={run_kwargs.get('early_stopping_aic_only')} "
            f"fire_confirm_halt="
            f"{run_kwargs.get('sr_cascade_fire_confirm_halt')} "
            f"first_pass_floor={run_kwargs.get('rl_first_pass_floor_policy')} "
            f"live_dim2_floor_k={run_kwargs.get('live_dim2_floor_k')} "
            f"n_dim_ge2={run_kwargs.get('n_dim_ge2')} "
            f"floor_margin_k={run_kwargs.get('floor_margin_k')} "
            f"force_cascade_fire={force_cascade_fire}"
        )
    print(f"Ground truth: {eq_cfg['ground_truth']}")
    print(f"Fixed terms: {fixed_terms if fixed_terms else '(none: full RL)'}")
    print(f"Seed: {seed}")
    print(f"BFGS: {bfgs_refinement_mode}")
    print(f"force_cascade_fire: {force_cascade_fire}")
    print(f"force_refit: {force_refit}")
    print(f"fd: {FD_MODE} (TSN FiniteDifference; leftover local-poly off)")
    if run_kwargs.get("sr_diversity_boost_seed_anywhere_ops"):
        print(
            "mech unary anywhere-ban: "
            f"ops={run_kwargs.get('sr_diversity_boost_seed_anywhere_ops')} "
            f"penalty={run_kwargs.get('sr_diversity_boost_anywhere_penalty')}"
        )
    if stem in MARGIN_STEMS:
        print(
            f"boundary filter: xy_margin={SPATIAL_XY_MARGIN} "
            f"t_margin={SPATIAL_T_MARGIN} (sampler + AIC/re-lstsq)"
        )
    if use_mech_fd_acc4:
        print(
            f"mech fd-acc4: findiff acc={MECH_FD_ACC4_ORDER} on 2nd-order "
            "spatial derivs (2D grids only); time derivs stay our_fd"
        )
    if use_mech_halt_multiterm:
        print(
            "mech halt-multiterm: mfh_sparse_escape=on "
            f"slack={float(mech_sparse_aic_slack):g}; "
            "sr_census_sibling_refit=off (1-term strip disabled)"
        )
    print(
        "strip: census="
        f"{run_kwargs.get('sr_diversity_boost_candidate_census')} "
        f"sibling_refit={run_kwargs.get('sr_census_sibling_refit')} "
        f"strip={run_kwargs.get('sr_census_sibling_strip_variants')} "
        f"set={run_kwargs.get('sr_census_sibling_strip_variant_set')}"
    )
    print("=" * 80)

    _seed_everything(seed)
    wall0 = time.perf_counter()
    _im = str(mech_interior_margin or "off").strip().lower()
    _scope = str(mech_interior_scope or MECH_INTERIOR_SCOPE_DEFAULT).strip().lower()
    _auto_int = _im == "auto" and _n_dim_ge2_from_y(y)
    if _auto_int:
        _eval_xy = int(mech_interior_xy)
        sampler_xy = _eval_xy if _scope == "both" else 0
        sampler_t = 0
        _int_cm = optional_interior_filter(
            _interior_field_shape(u), _eval_xy, 0, mask_ctx_shape="off"
        )
    else:
        sampler_xy = SPATIAL_XY_MARGIN if stem in MARGIN_STEMS else 0
        sampler_t = SPATIAL_T_MARGIN if stem in MARGIN_STEMS else 0
        _int_cm = optional_stem_boundary_filter(stem, u)
    _mv_xy = int(mech_interior_xy) if _auto_int else 0
    _col_stds, _ = _mech_alphabet_column_stds(
        u, x, y, t, list(fixed_terms or []), xy_margin=_mv_xy
    )
    _simp_stamp: dict = {}
    with fixed_discovery_workspace(u, x, y, _z, t, pde_name):
        with optional_simplify_thresholds(
            stem,
            rel_mode=mech_simplify_rel,
            aniso=mech_simplify_aniso,
            col_stds=_col_stds,
            rel_scope=mech_simplify_rel_scope,
            aniso_cols=mech_simplify_aniso_cols,
            n_dim_ge2=_n_dim_ge2_from_y(y),
        ) as _simp_stamp:
            with optional_mech_findiff_acc4(stem, use_mech_fd_acc4):
                with _int_cm:
                    with discovery_core.audit_sampler_context(
                        signal_sampler=False,
                        accumulative_sampler=False,
                        min_std_frac=0.05,
                        max_std_ratio=50.0,
                        max_attempts_per_sample=25,
                        ut_min_quantile=0.5,
                        max_subgrid_rounds=100,
                        global_tier_sampler=True,
                        selected_term_names=(
                            None if full_rl else list(fixed_terms)
                        ),
                        rejection_tiers=DEFAULT_REJECTION_TIERS,
                        spatial_xy_margin=sampler_xy,
                        spatial_t_margin=sampler_t,
                    ):
                        _apply_warmup(run_kwargs, None, None)
                        if not _noisy_entry:
                            _restore_clean_leak_keys(run_kwargs)
                        _tsn_kw = _filter_tsn_main_kwargs(run_kwargs)
                        if full_rl:
                            result = term_selection_main(
                                pde_name=pde_name,
                                **_tsn_kw,
                            )
                        else:
                            result = term_selection_main(
                                pde_name=pde_name,
                                fixed_term_names=list(fixed_terms),
                                **_tsn_kw,
                            )
    outer_wall = float(time.perf_counter() - wall0)
    result = _normalize_tsn_result(result)
    row = _result_row(
        stem=stem,
        pde_name=pde_name,
        target_key=target_key,
        npz_path=npz_path,
        fixed_terms=fixed_terms,
        seed=seed,
        bfgs_refinement_mode=bfgs_refinement_mode,
        force_refit=force_refit,
        run_kwargs=run_kwargs,
        result=result,
        outer_wall=outer_wall,
        fd=("our_fd+findiff_acc4" if use_mech_fd_acc4 else None),
    )
    row["full_rl"] = bool(full_rl)
    row["rl_episodes"] = run_kwargs.get("n_episodes") if full_rl else None
    row["mech_shape_gate"] = bool(gate_on)
    row["mech_n_state_gate"] = bool(n_state_on)
    row["n_state_b"] = int(_gates["n_state"])
    _applied_b = run_kwargs.get("rl_min_terms_nstate")
    row["sample_min_applied_b"] = (
        None if _applied_b is None else int(_applied_b)
    )
    row["mech_halt_multiterm"] = bool(use_mech_halt_multiterm)
    row["mech_ban_unary"] = bool(use_ban_unary)
    _audit_xy = int(mech_interior_xy) if _auto_int else 1
    attach_interior_lstsq_audit(
        row, u, x, y, t,
        xy_margin=_audit_xy,
        pde_name=pde_name,
        target_key=target_key,
        alphabet=list(fixed_terms),
    )
    row.update(_simp_stamp)
    return row


def _nrob_scoped_live_flags(
    *,
    nrob_expr_scoped_denoise: str = "off",
    nrob_expr_scoped_select: str = "consistent_else_pass1",
    nrob_shared_aic_ctx: str = "crop",
    nrob_shared_aic_tie: str = "pass1",
    nrob_edge_crop: str = "off",
    nrob_edge_crop_k: float = 2.0,
    nrob_edge_crop_scope: str = "pass2",
    nrob_edge_crop_level: str = "off",
    nrob_edge_crop_rule: str = "kmed",
    nrob_edge_crop_z: float = 3.0,
    nrob_edge_crop_position: str = "pre_refresh",
    nrob_edge_crop_2d: str = "off",
    nrob_edge_crop_cap_frac: float | None = None,
    nrob_census_names: str = "fixed",
    nrob_carry_band: str = "literal",
    nrob_carry_band_w_lo: float = 0.0,
    nrob_carry_band_w_hi: float = 4.0,
    nrob_carry_band_q: float = 0.25,
    nrob_carry_band_final_pool: str = "pass2",
    nrob_carry_band_final_rule: str = "fit_gap",
    nrob_carry_seed: str = "all_pairs",
    nrob_carry_sr_window: str = "run",
    nrob_carry_sr_closure: str = "bases",
    nrob_carry_sr_nonpoly: str = "keep",
    nrob_noisy_sr_seed_divisor_scope: str = "full_arm",
    nrob_noisy_hf_sibling_breadth: str = "2",
    nrob_noisy_hf_sibling_gate_ref: str = "carry_stamp",
    nrob_noisy_hf_pool_gap_relax: str = "off",
    nrob_noisy_hf_sr_denoise_column_cleanup: str = "off",
    nrob_noisy_hf_sr_uhat_denoise_refine: str = "off",
    nrob_uhat_refine_wrap_gate: str = "off",
    nrob_uhat_refine_wrap_z_tau: float = 3.0,
    nrob_uhat_refine_wrap_r_tau: float = 0.5,
    nrob_uhat_refine_wrap_field: str = "cropped",
    nrob_uhat_refine_wrap_skip: str = "keep_upstream",
    nrob_uhat_refine_surface: str = "spectral_wiener",
    nrob_n2_pad_follow_wrap: str = "off",
    nrob_n2_pad_width_frac: float = 0.5,
    nrob_n2_spec_admit_z: float = 3.0,
    nrob_uhat_refine_hf_guard_fallback: str = "wiener",
    nrob_band_final_resid_weight: str = "shaped",
    nrob_dual_hyp_atoms_prepick_protect: str = "all",
    nrob_noisy_hf_sr_multiterm_emitted_offer: str = "off",
    nrob_multiterm_compete_tie: str = "full",
    nrob_multiterm_oob_gate: str = "label",
    nrob_noisy_sr_refit_min_keep_floor: str = "off",
    nrob_sr_refit_floor_ref: str = "rmin",
    nrob_sr_refit_floor_mad_k: int = 2,
    nrob_noisy_sr_final_c_mode: str = "inherit",
    nrob_noisy_sr_refit_floor_rmin: float = 0.1,
    nrob_noisy_halt_final_pick: str = "off",
    episode_keep_sr_support_stamp: str = "off",
    nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq: str = "off",
    nrob_full_grid_estimator_stamp: str = "off",
    nrob_full_grid_lowpass_stamp: str = "off"
) -> dict:
    flag = str(nrob_expr_scoped_denoise or "off").strip().lower()
    if flag not in ("off", "on"):
        flag = "off"
    select = str(nrob_expr_scoped_select or "consistent_else_pass1").strip().lower()
    if select not in _NROB_EXPR_SCOPED_SELECTS:
        select = "consistent_else_pass1"
    edge = str(nrob_edge_crop or "off").strip().lower()
    if edge not in _NROB_EDGE_CROP_CHOICES:
        edge = "off"
    scope = str(nrob_edge_crop_scope or "pass2").strip().lower()
    if scope not in _NROB_EDGE_CROP_SCOPES:
        scope = "pass2"
    try:
        k = float(nrob_edge_crop_k)
    except (TypeError, ValueError):
        k = 2.0
    if not np.isfinite(k):
        k = 2.0
    level = str(nrob_edge_crop_level or "off").strip().lower()
    if level not in _NROB_EDGE_CROP_LEVELS:
        level = "off"
    rule = str(nrob_edge_crop_rule or "kmed").strip().lower()
    if rule not in _NROB_EDGE_CROP_RULES:
        rule = "kmed"
    try:
        z = float(nrob_edge_crop_z)
    except (TypeError, ValueError):
        z = 3.0
    if not np.isfinite(z) or z <= 0.0:
        z = 3.0
    edge_position = _nrob_edge_crop_position_token(nrob_edge_crop_position)
    try:
        w_lo = float(nrob_carry_band_w_lo)
    except (TypeError, ValueError):
        w_lo = 0.0
    try:
        w_hi = float(nrob_carry_band_w_hi)
    except (TypeError, ValueError):
        w_hi = 4.0
    try:
        band_q = float(nrob_carry_band_q)
    except (TypeError, ValueError):
        band_q = 0.25
    ctx = None
    if ctx is not None:
        ctx = str(ctx).strip() or None
    sib = None
    if sib is not None:
        sib = str(sib).strip() or None
    return {
        "flag": flag,
        "select": select,
        "shared_ctx": _nrob_shared_aic_ctx_mode(nrob_shared_aic_ctx),
        "tie": _nrob_shared_aic_tie_mode(nrob_shared_aic_tie),
        "edge": edge,
        "k": k,
        "scope": scope,
        "level": level,
        "edge_rule": rule,
        "rule": rule,
        "z": z,
        "edge_position": edge_position,
        "crop_2d": _nrob_on_off(nrob_edge_crop_2d),
        "cap_frac": (
            None
            if nrob_edge_crop_cap_frac is None
            else _nrob_coerce_edge_cap_frac(nrob_edge_crop_cap_frac)
        ),
        "refit_quantile": _nrob_on_off("off"),
        "census": discovery_core._nrob_census_names_mode(nrob_census_names),
        "carry": str(nrob_carry_band or "literal"),
        "w_lo": w_lo,
        "w_hi": w_hi,
        "q": band_q,
        "final": _nrob_carry_band_final_mode("off"),
        "pool": _nrob_carry_band_final_pool(nrob_carry_band_final_pool),
        "rule": _nrob_carry_band_final_rule(nrob_carry_band_final_rule),
        "carry_seed": str(nrob_carry_seed or "all_pairs"),
        "carry_sr_window": str(nrob_carry_sr_window or "run"),
        "carry_sr_closure": str(nrob_carry_sr_closure or "bases"),
        "carry_sr_nonpoly": str(nrob_carry_sr_nonpoly or "keep"),
        "carry_sr_guard": "off",
        "sr_core_credit": "off",
        "sr_emit_route": "off",
        "noisy_residual_product_notes": "off",
        "noisy_hf_sr_residual_score": "off",
        "noisy_hf_sibling_divisor_closure": _nrob_hf_sibling_divisor_closure_mode("off"),
        "noisy_sr_seed_divisor_closure": _nrob_sr_seed_divisor_closure_mode("off"),
        "noisy_sr_seed_divisor_scope": _nrob_sr_seed_divisor_scope_mode(
            nrob_noisy_sr_seed_divisor_scope
        ),
        "noisy_hf_sibling_breadth": _nrob_hf_sibling_breadth_mode(nrob_noisy_hf_sibling_breadth),
        "noisy_hf_sibling_gate_ref": _nrob_hf_sibling_gate_ref_mode(nrob_noisy_hf_sibling_gate_ref),
        "noisy_hf_pool_gap_relax": _nrob_hf_pool_gap_relax_mode(nrob_noisy_hf_pool_gap_relax),
        "noisy_hf_sr_coord_suppress": "off",
        "noisy_hf_mse_ceiling": "off",
        "noisy_hf_sr_mul_mutation_bias": "off",
        "noisy_hf_sr_search_volume": "off",
        "noisy_hf_sr_denoise_column_cleanup": (
            "on"
            if str(nrob_noisy_hf_sr_denoise_column_cleanup or "off").strip().lower() == "on"
            else "off"
        ),
        "noisy_hf_sr_decode_temperature": "off",
        "noisy_hf_sr_uhat_denoise_refine": (
            "on"
            if str(nrob_noisy_hf_sr_uhat_denoise_refine or "off").strip().lower() == "on"
            else "off"
        ),
        "denoiser_cache_isolate": "off",
        "uhat_refine_wrap_gate": (
            "on" if str(nrob_uhat_refine_wrap_gate or "off").strip().lower() == "on" else "off"
        ),
        "uhat_refine_wrap_z_tau": nrob_uhat_refine_wrap_z_tau,
        "uhat_refine_wrap_r_tau": nrob_uhat_refine_wrap_r_tau,
        "uhat_refine_wrap_field": nrob_uhat_refine_wrap_field,
        "uhat_refine_wrap_skip": nrob_uhat_refine_wrap_skip,
        "uhat_refine_surface": (
            "n2_raw_whiteness"
            if str(nrob_uhat_refine_surface or "spectral_wiener").strip().lower()
            == "n2_raw_whiteness"
            else "spectral_wiener"
        ),
        "n2_pad_follow_wrap": (
            "t_reflect"
            if str(nrob_n2_pad_follow_wrap or "off").strip().lower() == "t_reflect"
            else "off"
        ),
        "n2_pad_width_frac": float(nrob_n2_pad_width_frac),
        "n2_spec_admit": _nrob_n2_spec_admit_token("off"),
        "n2_spec_admit_z": float(nrob_n2_spec_admit_z),
        "uhat_refine_hf_guard_rho": _nrob_uhat_refine_hf_guard_rho_value(None),
        "uhat_refine_hf_guard_fallback": _nrob_uhat_refine_hf_guard_fallback_value(
            nrob_uhat_refine_hf_guard_fallback
        ),
        "noisy_hf_sr_uhat_ws_hybrid": "off",
        "noisy_hf_sr_uhat_midband_diffusivity": "off",
        "noisy_hf_sr_uhat_axis_anisotropy": "off",
        "noisy_hf_sr_denoise_train_deriv_midband": "off",
        "noisy_hf_sr_denoise_train_deriv_midband_warmup": "off",
        "noisy_hf_sr_denoise_train_deriv_midband_field_clamp_lambda": None,
        "noisy_hf_sr_residual_guided_select": "off",
        "band_final_resid_weight": (
            "uniform"
            if str(nrob_band_final_resid_weight or "shaped").strip().lower() == "uniform"
            else "shaped"
        ),
        "noisy_hf_sr_residual_dual_hypothesis_protect": "off",
        "noisy_hf_sr_dual_hyp_atoms_pick_pressure": "off",
        "dual_hyp_atoms_prepick_protect": (
            str(nrob_dual_hyp_atoms_prepick_protect or "all").strip().lower()
            if str(nrob_dual_hyp_atoms_prepick_protect or "all").strip().lower()
            in ("all", "top1", "none")
            else "all"
        ),
        "dual_hyp_same_scorer": "off",
        "noisy_hf_sr_eiv_uhat_target_aic_pick": "off",
        "noisy_hf_sr_committed_atoms_hygiene": "off",
        "noisy_hf_sr_eiv_lambda_unit_scale_pick": "off",
        "noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene": "off",
        "noisy_hf_sr_organic_product_ledger_merge": "off",
        "noisy_hf_sr_clear_product_prefer_state_order1": "off",
        "noisy_hf_sr_product_protect_residual_clear_order2_coprod": "off",
        "noisy_hf_sr_post_unit_scale_beta_recover_aic": "off",
        "noisy_hf_sr_post_product_recover_order2_column_whiten_refit": "off",
        "noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer": "off",
        "noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer": "off",
        "noisy_hf_sr_dual_hyp_winner_apply_commit": "off",
        "noisy_hf_sr_multiterm_emitted_offer": (
            str(nrob_noisy_hf_sr_multiterm_emitted_offer or "off").strip().lower()
            if str(nrob_noisy_hf_sr_multiterm_emitted_offer or "off").strip().lower()
            in ("on", "compete")
            else "off"
        ),
        "multiterm_compete_tie": (
            "clear" if str(nrob_multiterm_compete_tie or "").strip().lower() == "clear" else "full"
        ),
        "multiterm_oob_gate": tsn._nrob_multiterm_oob_gate_normalize(
            "label"
            if nrob_multiterm_oob_gate is None or str(nrob_multiterm_oob_gate).strip() == ""
            else nrob_multiterm_oob_gate
        ),
        "noisy_holdout_prune": "off",
        "noisy_block_cv_drop": tsn._nrob_noisy_block_cv_drop_normalize("off"),
        "noisy_sr_refit_min_keep_1": tsn._nrob_noisy_sr_refit_min_keep_1_normalize("off"),
        "noisy_sr_refit_min_keep_floor": nrob_noisy_sr_refit_min_keep_floor,
        "sr_refit_floor_ref": nrob_sr_refit_floor_ref,
        "sr_refit_floor_mad_k": nrob_sr_refit_floor_mad_k,
        "noisy_sr_final_c_mode": nrob_noisy_sr_final_c_mode,
        "noisy_field_gates": "off",
        "noisy_sr_refit_floor_rmin": nrob_noisy_sr_refit_floor_rmin,
        "band_final_rescore": tsn._nrob_band_final_rescore_normalize("off"),
        "noisy_carry_relabel_ineligible": "off",
        "halt_final_pick": (
            "on" if str(nrob_noisy_halt_final_pick or "off").strip().lower() == "on" else "off"
        ),
        "halt_final_pick_context": None,
        "episode_sr_support_stamp": (
            "subset"
            if str(episode_keep_sr_support_stamp or "off").strip().lower() == "subset"
            else "off"
        ),
        "noisy_hf_sr_order4_pass2_when_multiterm": "off",
        "noisy_hf_sr_clear_product_prune_protect": "off",
        "noisy_hf_sr_force_drop_nonprotected_clear_products": "off",
        "noisy_hf_sr_force_drop_nonprotected_clear_atoms": "off",
        "noisy_hf_sr_post_drop_fullgrid_relstsq": "off",
        "noisy_hf_sr_post_drop_resid_gtls_relstsq": (
            "on"
            if str(nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq or "off").strip().lower() == "on"
            else "off"
        ),
        "compose_stash": _nrob_compose_band_stash("off"),
        "estimator": str(nrob_full_grid_estimator_stamp or "off"),
        "lowpass": str(nrob_full_grid_lowpass_stamp or "off"),
        "ctx_dir": ctx,
        "sib_dir": sib,
        "carry_md_reject": "off",
    }


def _nrob_put_scoped_run_kwargs(dst: dict, flags: dict) -> None:
    dst["nrob_census_names"] = flags["census"]
    dst["nrob_carry_band"] = flags["carry"]
    dst["nrob_carry_band_w_lo"] = float(flags["w_lo"])
    dst["nrob_carry_band_w_hi"] = float(flags["w_hi"])
    dst["nrob_carry_band_q"] = float(flags.get("q", 0.25))
    dst["nrob_carry_band_final"] = _nrob_carry_band_final_mode(
        flags.get("final", "off")
    )
    dst["nrob_carry_band_final_pool"] = _nrob_carry_band_final_pool(
        flags.get("pool", "pass2")
    )
    dst["nrob_carry_band_final_rule"] = _nrob_carry_band_final_rule(
        flags.get("rule", "fit_gap")
    )
    dst["nrob_carry_seed"] = str(flags.get("carry_seed", "all_pairs"))
    dst["nrob_carry_sr_window"] = str(flags.get("carry_sr_window", "run"))
    dst["nrob_carry_sr_closure"] = str(flags.get("carry_sr_closure", "bases"))
    dst["nrob_carry_sr_nonpoly"] = str(flags.get("carry_sr_nonpoly", "keep"))
    dst["nrob_carry_sr_guard"] = (
        "on"
        if str(flags.get("carry_sr_guard", "off") or "off").strip().lower() == "on"
        else "off"
    )
    dst["nrob_sr_core_credit"] = (
        "on"
        if str(flags.get("sr_core_credit", "off") or "off").strip().lower() == "on"
        else "off"
    )
    dst["nrob_sr_emit_route"] = (
        "on"
        if str(flags.get("sr_emit_route", "off") or "off").strip().lower() == "on"
        else "off"
    )
    dst["nrob_noisy_residual_product_notes"] = (
        "on"
        if str(
            flags.get("noisy_residual_product_notes", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_residual_score"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_residual_score", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sibling_divisor_closure"] = (
        _nrob_hf_sibling_divisor_closure_mode(
            flags.get("noisy_hf_sibling_divisor_closure", "off")
        )
    )
    dst["nrob_noisy_sr_seed_divisor_closure"] = (
        _nrob_sr_seed_divisor_closure_mode(
            flags.get("noisy_sr_seed_divisor_closure", "off")
        )
    )
    dst["nrob_noisy_sr_seed_divisor_scope"] = (
        _nrob_sr_seed_divisor_scope_mode(
            flags.get("noisy_sr_seed_divisor_scope", "full_arm")
        )
    )
    dst["nrob_noisy_hf_sibling_breadth"] = _nrob_hf_sibling_breadth_mode(
        flags.get("noisy_hf_sibling_breadth", "2")
    )
    dst["nrob_noisy_hf_sibling_gate_ref"] = _nrob_hf_sibling_gate_ref_mode(
        flags.get("noisy_hf_sibling_gate_ref", "carry_stamp")
    )
    dst["nrob_noisy_hf_pool_gap_relax"] = _nrob_hf_pool_gap_relax_mode(
        flags.get("noisy_hf_pool_gap_relax", "off")
    )
    dst["nrob_noisy_hf_sr_coord_suppress"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_coord_suppress", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_mse_ceiling"] = (
        "hf_floor"
        if str(flags.get("noisy_hf_mse_ceiling", "off") or "off").strip().lower()
        == "hf_floor"
        else "off"
    )
    dst["nrob_noisy_hf_sr_mul_mutation_bias"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_mul_mutation_bias", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_search_volume"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_search_volume", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_denoise_column_cleanup"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_denoise_column_cleanup", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_decode_temperature"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_decode_temperature", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_uhat_denoise_refine"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_uhat_denoise_refine", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_denoiser_cache_isolate"] = (
        "on"
        if str(flags.get("denoiser_cache_isolate", "off") or "off").strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_uhat_refine_wrap_gate"] = (
        "on"
        if str(flags.get("uhat_refine_wrap_gate", "off") or "off").strip().lower() == "on"
        else "off"
    )
    try:
        _dst_wrap_z = float(flags.get("uhat_refine_wrap_z_tau", 3.0))
    except (TypeError, ValueError):
        _dst_wrap_z = 3.0
    if _dst_wrap_z != _dst_wrap_z or _dst_wrap_z in (float("inf"), float("-inf")):
        _dst_wrap_z = 3.0
    try:
        _dst_wrap_r = float(flags.get("uhat_refine_wrap_r_tau", 0.5))
    except (TypeError, ValueError):
        _dst_wrap_r = 0.5
    if _dst_wrap_r != _dst_wrap_r or _dst_wrap_r in (float("inf"), float("-inf")):
        _dst_wrap_r = 0.5
    dst["nrob_uhat_refine_wrap_z_tau"] = float(_dst_wrap_z)
    dst["nrob_uhat_refine_wrap_r_tau"] = float(_dst_wrap_r)
    dst["nrob_uhat_refine_wrap_field"] = _nrob_uhat_refine_wrap_field_value(
        flags.get("uhat_refine_wrap_field", "cropped")
    )
    _dst_wrap_skip = str(
        flags.get("uhat_refine_wrap_skip", "keep_upstream") or "keep_upstream"
    ).strip().lower()
    dst["nrob_uhat_refine_wrap_skip"] = (
        "refd_unrefined" if _dst_wrap_skip == "refd_unrefined" else "keep_upstream"
    )
    _dst_surf = str(
        flags.get("uhat_refine_surface", "spectral_wiener") or "spectral_wiener"
    ).strip().lower()
    dst["nrob_uhat_refine_surface"] = (
        "n2_raw_whiteness" if _dst_surf == "n2_raw_whiteness" else "spectral_wiener"
    )
    _dst_pad = str(flags.get("n2_pad_follow_wrap", "off") or "off").strip().lower()
    dst["nrob_n2_pad_follow_wrap"] = (
        "t_reflect" if _dst_pad == "t_reflect" else "off"
    )
    try:
        _dst_pad_w = float(flags.get("n2_pad_width_frac", 0.5))
    except (TypeError, ValueError):
        _dst_pad_w = 0.5
    if (
        _dst_pad_w != _dst_pad_w
        or _dst_pad_w in (float("inf"), float("-inf"))
        or _dst_pad_w <= 0.0
    ):
        _dst_pad_w = 0.5
    dst["nrob_n2_pad_width_frac"] = float(_dst_pad_w)
    dst["nrob_n2_spec_admit"] = _nrob_n2_spec_admit_token(
        flags.get("n2_spec_admit", "off")
    )
    try:
        _dst_admit_z = float(flags.get("n2_spec_admit_z", 3.0))
    except (TypeError, ValueError):
        _dst_admit_z = 3.0
    if (
        _dst_admit_z != _dst_admit_z
        or _dst_admit_z in (float("inf"), float("-inf"))
        or _dst_admit_z <= 0.0
    ):
        _dst_admit_z = 3.0
    dst["nrob_n2_spec_admit_z"] = float(_dst_admit_z)
    dst["nrob_uhat_refine_hf_guard_rho"] = _nrob_uhat_refine_hf_guard_rho_value(
        flags.get("uhat_refine_hf_guard_rho", None)
    )
    dst["nrob_uhat_refine_hf_guard_fallback"] = (
        _nrob_uhat_refine_hf_guard_fallback_value(
            flags.get("uhat_refine_hf_guard_fallback", "wiener")
        )
    )
    dst["nrob_noisy_hf_sr_uhat_ws_hybrid"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_uhat_ws_hybrid", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_uhat_midband_diffusivity"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_uhat_midband_diffusivity", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_uhat_axis_anisotropy"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_uhat_axis_anisotropy", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_denoise_train_deriv_midband"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_denoise_train_deriv_midband", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_denoise_train_deriv_midband_warmup"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_denoise_train_deriv_midband_warmup", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_denoise_train_deriv_midband_field_clamp_lambda"] = flags.get(
        "noisy_hf_sr_denoise_train_deriv_midband_field_clamp_lambda", None
    )
    dst["nrob_noisy_hf_sr_residual_guided_select"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_residual_guided_select", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_band_final_resid_weight"] = (
        "uniform"
        if str(
            flags.get("band_final_resid_weight", "shaped") or "shaped"
        ).strip().lower()
        == "uniform"
        else "shaped"
    )
    dst["nrob_noisy_hf_sr_residual_dual_hypothesis_protect"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_residual_dual_hypothesis_protect", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_dual_hyp_atoms_pick_pressure"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_dual_hyp_atoms_pick_pressure", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    _prepick_flag = str(
        flags.get("dual_hyp_atoms_prepick_protect", "all") or "all"
    ).strip().lower()
    dst["nrob_dual_hyp_atoms_prepick_protect"] = (
        _prepick_flag if _prepick_flag in ("all", "top1", "none") else "all"
    )
    dst["nrob_dual_hyp_same_scorer"] = (
        "on"
        if str(flags.get("dual_hyp_same_scorer", "off") or "off").strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_eiv_uhat_target_aic_pick"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_eiv_uhat_target_aic_pick", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_committed_atoms_hygiene"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_committed_atoms_hygiene", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_eiv_lambda_unit_scale_pick"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_eiv_lambda_unit_scale_pick", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_organic_product_ledger_merge"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_organic_product_ledger_merge", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_clear_product_prefer_state_order1"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_clear_product_prefer_state_order1", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_product_protect_residual_clear_order2_coprod"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_product_protect_residual_clear_order2_coprod", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_post_unit_scale_beta_recover_aic", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_post_product_recover_order2_column_whiten_refit", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_dual_hyp_winner_apply_commit"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_dual_hyp_winner_apply_commit", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    _nrob_multiterm_offer_tok = str(
        flags.get("noisy_hf_sr_multiterm_emitted_offer", "off") or "off"
    ).strip().lower()
    dst["nrob_noisy_hf_sr_multiterm_emitted_offer"] = (
        _nrob_multiterm_offer_tok
        if _nrob_multiterm_offer_tok in ("on", "compete")
        else "off"
    )
    _nrob_compete_tie_tok = str(
        flags.get("multiterm_compete_tie", "full") or ""
    ).strip().lower()
    dst["nrob_multiterm_compete_tie"] = (
        "clear" if _nrob_compete_tie_tok == "clear" else "full"
    )
    _nrob_oob_gate_raw = flags.get("multiterm_oob_gate", "label")
    if _nrob_oob_gate_raw is None or str(_nrob_oob_gate_raw).strip() == "":
        dst["nrob_multiterm_oob_gate"] = tsn._nrob_multiterm_oob_gate_normalize("label")
    else:
        dst["nrob_multiterm_oob_gate"] = tsn._nrob_multiterm_oob_gate_normalize(
            _nrob_oob_gate_raw
        )
    dst["nrob_noisy_holdout_prune"] = (
        "on"
        if str(flags.get("noisy_holdout_prune", "off") or "off").strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_block_cv_drop"] = tsn._nrob_noisy_block_cv_drop_normalize(
        flags.get("noisy_block_cv_drop", "off")
    )
    dst["nrob_noisy_sr_refit_min_keep_1"] = (
        tsn._nrob_noisy_sr_refit_min_keep_1_normalize(
            flags.get("noisy_sr_refit_min_keep_1", "off")
        )
    )
    dst["nrob_noisy_sr_refit_min_keep_floor"] = flags.get(
        "noisy_sr_refit_min_keep_floor", "off"
    )
    dst["nrob_sr_refit_floor_ref"] = tsn._nrob_sr_refit_floor_ref_normalize(
        flags.get("sr_refit_floor_ref", "rmin")
    )
    dst["nrob_sr_refit_floor_mad_k"] = tsn._nrob_sr_refit_floor_mad_k_normalize(
        flags.get("sr_refit_floor_mad_k", 2)
    )
    dst["nrob_noisy_sr_final_c_mode"] = flags.get(
        "noisy_sr_final_c_mode", "inherit"
    )
    dst["nrob_noisy_field_gates"] = (
        "on"
        if str(flags.get("noisy_field_gates", "off") or "off").strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_sr_refit_floor_rmin"] = flags.get(
        "noisy_sr_refit_floor_rmin", 0.1
    )
    dst["nrob_band_final_rescore"] = tsn._nrob_band_final_rescore_normalize(
        flags.get("band_final_rescore", "off")
    )
    dst["nrob_noisy_carry_relabel_ineligible"] = (
        "on"
        if str(
            flags.get("noisy_carry_relabel_ineligible", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_order4_pass2_when_multiterm"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_order4_pass2_when_multiterm", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_clear_product_prune_protect"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_clear_product_prune_protect", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_force_drop_nonprotected_clear_products"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_force_drop_nonprotected_clear_products", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_force_drop_nonprotected_clear_atoms"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_force_drop_nonprotected_clear_atoms", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_post_drop_fullgrid_relstsq"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_post_drop_fullgrid_relstsq", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_post_drop_resid_gtls_relstsq", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    dst["nrob_compose_band_stash"] = _nrob_compose_band_stash(
        flags.get("compose_stash", "off")
    )
    dst["nrob_full_grid_estimator_stamp"] = flags["estimator"]
    dst["nrob_full_grid_lowpass_stamp"] = flags["lowpass"]
    dst["nrob_carry_md_reject"] = flags.get("carry_md_reject", "off")


def _nrob_make_scoped_stamp(flags: dict, *, full_rl, use_clean_data) -> dict:
    stamp = _nrob_expr_scoped_blank(
        flags["flag"],
        flags["select"],
        flags["edge"],
        flags["k"],
        flags["scope"],
        flags["level"],
        str(flags.get("edge_rule") or "zmax"),
        flags["z"],
        flags["shared_ctx"],
        flags["tie"],
    )
    stamp["activated"] = _nrob_expr_scoped_activate(flags["flag"], full_rl, use_clean_data)
    stamp["edge_crop_position"] = _nrob_edge_crop_position_token(
        flags.get("edge_position")
    )
    stamp["edge_crop_wrap_sees_full"] = bool(
        stamp["edge_crop_position"] == "post_refresh"
    )
    stamp["edge_crop_2d"] = _nrob_on_off(flags.get("crop_2d", "off"))
    stamp["edge_crop_cap_frac"] = flags.get("cap_frac")
    stamp["edge_crop_refit_quantile"] = _nrob_on_off(
        flags.get("refit_quantile", "off")
    )
    stamp["nrob_noisy_hf_sr_order4_pass2_when_multiterm"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_order4_pass2_when_multiterm", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    stamp["nrob_noisy_hf_sr_clear_product_prune_protect"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_clear_product_prune_protect", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    stamp["nrob_noisy_hf_sr_force_drop_nonprotected_clear_products"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_force_drop_nonprotected_clear_products", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    stamp["nrob_noisy_hf_sr_force_drop_nonprotected_clear_atoms"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_force_drop_nonprotected_clear_atoms", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    stamp["nrob_noisy_hf_sr_post_drop_fullgrid_relstsq"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_post_drop_fullgrid_relstsq", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    stamp["nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq"] = (
        "on"
        if str(
            flags.get("noisy_hf_sr_post_drop_resid_gtls_relstsq", "off") or "off"
        ).strip().lower()
        == "on"
        else "off"
    )
    return stamp


def _nrob_drive_scoped_passes(stamp: dict, flags: dict, rl_once, u, *, halt_trigger=None):
    _nrob_stamp = stamp
    _nrob_edge = flags["edge"]
    _nrob_level = flags["level"]
    _nrob_scope = flags["scope"]
    _nrob_rule = flags["rule"]
    _nrob_z = flags["z"]
    _nrob_k = flags["k"]
    _nrob_select = flags["select"]
    _nrob_shared_ctx = flags["shared_ctx"]
    _nrob_tie = flags["tie"]
    _nrob_ctx_dir = flags["ctx_dir"]
    _nrob_sib_dir = flags.get("sib_dir")
    _nrob_ctx_pass_i = [0]
    _nrob_live_snaps = []

    def _nrob_rl_call():
        tsn.nrob_reset_live_full_grid_holder()
        if _nrob_ctx_dir is None:
            tsn.set_nrob_ctx_capture(None, None)
        else:
            _nrob_ctx_pass_i[0] += 1
            tsn.set_nrob_ctx_capture(
                _nrob_ctx_dir,
                "pass1" if _nrob_ctx_pass_i[0] == 1 else "pass2",
            )
        if _nrob_sib_dir is None:
            tsn.set_nrob_sibling_call_capture(None)
        else:
            tsn.set_nrob_sibling_call_capture(_nrob_sib_dir)
        _out = rl_once()
        _nrob_live_snaps.append(tsn.nrob_live_full_grid_snapshot())
        return _out

    _edge_on = _nrob_edge_crop_on(_nrob_stamp["activated"], _nrob_edge)
    _edge_stat = _nrob_edge_data_stat(
        _nrob_stamp["activated"], _nrob_edge, _nrob_level
    )
    _data_on = _edge_stat is not None
    _arm_rule = (
        str(flags.get("edge_rule") or _nrob_rule)
        if _edge_stat == "deriv"
        else _nrob_rule
    )
    _nrob_pos = _nrob_edge_crop_position_token(flags.get("edge_position"))
    _nrob_crop_2d = _nrob_on_off(flags.get("crop_2d", "off"))
    _nrob_cap_frac = flags.get("cap_frac")
    _st1 = None
    if _data_on and _nrob_scope == "both":
        with _nrob_data_edge_crop_arm(
            _arm_rule,
            _nrob_z,
            _nrob_k,
            _edge_stat,
            _nrob_pos,
            _nrob_crop_2d,
            _nrob_cap_frac,
        ):
            result = _nrob_rl_call()
        _nrob_stamp["edge_pass1"] = _nrob_take_data_edge_stamp()
    else:
        result = _nrob_rl_call()
    if _nrob_live_snaps:
        _nrob_log_live_snap(_nrob_stamp, "pass1", _nrob_live_snaps[0])
    _p1 = _nrob_fill_pass1(_nrob_stamp, result, flags.get("final", "off"))
    if _nrob_stamp["activated"] and _nrob_expr_scoped_should_rerun(
        _p1["expression"],
        _nrob_stamp,
        scope=flags.get("cadence_scope"),
        u=u,
        pde_name=flags.get("pde_name"),
        y_coords=flags.get("y_coords"),
    ):
        _nrob_stamp["rerun"] = True
        tsn.set_freq_hf_full_cadence_names_override(_p1["atoms"])
        _st2 = None
        if _data_on:
            with _nrob_data_edge_crop_arm(
                _arm_rule,
                _nrob_z,
                _nrob_k,
                _edge_stat,
                _nrob_pos,
                _nrob_crop_2d,
                _nrob_cap_frac,
            ):
                _result2 = _nrob_rl_call()
            _nrob_stamp["edge_pass2"] = _nrob_take_data_edge_stamp()
        else:
            _result2 = _nrob_rl_call()
        if len(_nrob_live_snaps) >= 2:
            _nrob_log_live_snap(_nrob_stamp, "pass2", _nrob_live_snaps[1])
        _p2 = _nrob_snapshot_pass(_result2)
        _nrob_stamp["pass2_expression"] = _p2["expression"]
        _nrob_stamp["pass2_cache_key"] = _p2["cache_key"]
        _nrob_stamp["pass2_denoise"] = dict(_p2["denoise"])
        _nrob_stamp["pass2_terms_ok"] = _p2["terms_ok"]
        _nrob_stamp["pass2_atoms"] = list(_p2["atoms"])
        _nrob_stamp["pass2_max_order"] = _p2["max_order"]
        _nrob_copy_census_fields(_nrob_stamp, _result2, "pass2")
        _nrob_copy_carry_band(_nrob_stamp, "pass2", flags.get("final", "off"))
        _nrob_copy_carry_md_reject(_nrob_stamp, "pass2")
        if _st2 is not None and _st2.get("m") is not None:
            _nrob_stamp["edge_m"] = _st2.get("m")
            _nrob_stamp["edge_m_left"] = _st2.get("m_left")
            _nrob_stamp["edge_m_right"] = _st2.get("m_right")
            _nrob_stamp["edge_cap"] = _st2.get("cap")
            _nrob_stamp["edge_median_r"] = _st2.get("median_r")
            _nrob_stamp["edge_margin_nx"] = _st2.get("margin_nx")
        _keep2 = _nrob_select == "pass2" or (
            _nrob_select == "consistent_else_pass1"
            and _nrob_pass2_consistent(_p1["expression"], _p2["expression"])
        )
        if _keep2:
            result = _result2
            _nrob_stamp["selected"] = "pass2"
        result = _nrob_offer_sr_emitted_bases_and_band_final(
            _nrob_stamp,
            result,
            _nrob_live_snaps[-1] if _nrob_live_snaps else None,
            flags.get("final", "off"),
            flags.get("pool", "pass2"),
            flags.get("rule", "fit_gap"),
        )
    elif _nrob_stamp["activated"]:
        try:
            _offer_ok = tsn._nrob_sr_emitted_bases_offer_eligible()
        except Exception:
            _offer_ok = False
        if _offer_ok:
            result = _nrob_offer_sr_emitted_bases_and_band_final(
                _nrob_stamp,
                result,
                _nrob_live_snaps[-1] if _nrob_live_snaps else None,
                flags.get("final", "off"),
                flags.get("pool", "pass2"),
                flags.get("rule", "fit_gap"),
            )
    if (
        _nrob_stamp.get("edge_m") is None
        and _st1 is not None
        and _st1.get("m") is not None
    ):
        _nrob_stamp["edge_m"] = _st1.get("m")
        _nrob_stamp["edge_m_left"] = _st1.get("m_left")
        _nrob_stamp["edge_m_right"] = _st1.get("m_right")
        _nrob_stamp["edge_cap"] = _st1.get("cap")
        _nrob_stamp["edge_median_r"] = _st1.get("median_r")
        _nrob_stamp["edge_margin_nx"] = _st1.get("margin_nx")
    _nrob_fill_edge_obs(_nrob_stamp, _nrob_stamp.get("edge_pass2"))
    _nrob_fill_edge_obs(_nrob_stamp, _nrob_stamp.get("edge_pass1"))
    result = _nrob_halt_final_pick(
        result,
        _nrob_stamp,
        flag=flags.get("halt_final_pick", "off"),
        trigger=halt_trigger,
        u_field=u,
        use_live_holder=True,
        episode_sr_support_stamp=flags.get("episode_sr_support_stamp", "off"),
    )
    return result


def run_2d_core_once(
    *,
    stem: str,
    pde_name: str,
    mdbench_npz: Path | None,
    seed: int,
    bfgs_refinement_mode: str,
    force_refit: bool = False,
    optional_settings: dict | None = None,
    full_rl: bool = False,
    rl_episodes: int | None = None,
    mech_interior_margin: str = MECH_INTERIOR_MARGIN_DEFAULT,
    mech_interior_xy: int = MECH_INTERIOR_XY_DEFAULT,
    mech_interior_scope: str = MECH_INTERIOR_SCOPE_DEFAULT,
    noisy_npz: Path | None = None,
    noisy_loss_profile: str | None = None,
    denoiser_cache_pkl: Path | None = None,
    noisy_denoise_norm_strategy: str | None = None,
    freq_hf_spectral_weight: float | None = None,
    freq_hf_cutoff_ratio: float | None = None,
    freq_hf_cutoff_source: str | None = None,
    freq_hf_edge_margin: float | None = None,
    freq_hf_full_every_n: int | None = None,
    freq_hf_full_every_n_ref_bs: int | None = None,
    freq_hf_full_cadence_scope: str | None = None,
    freq_hf_full_spectral_weight_scope: str | None = None,
    freq_hf_full_spectral_weight_mult: float | None = None,
    freq_hf_norm_scale: str | None = None,
    noisy_denoise_norm_auto_ratio: float | None = None,
    noisy_denoise_fast_loader_scope: str | None = None,
    noisy_denoise_batch_trigger: str | None = None,
    noisy_denoise_batch_tau: float | None = None,
    noisy_denoise_fast_loader: bool = False,
    noisy_loss_profile_grid_resolve: str = "off",
    noisy_grid_resolve_axes: str = "both",
    mech_simplify_rel: str = MECH_SIMPLIFY_REL_DEFAULT,
    mech_simplify_aniso: float = MECH_SIMPLIFY_ANISO_DEFAULT,
    mech_simplify_rel_scope: str = MECH_SIMPLIFY_REL_SCOPE_DEFAULT,
    mech_simplify_aniso_cols: str = MECH_SIMPLIFY_ANISO_COLS_DEFAULT,
    nrob_expr_scoped_denoise: str = "off",
    nrob_expr_scoped_select: str = "consistent_else_pass1",
    nrob_shared_aic_ctx: str = "crop",
    nrob_shared_aic_tie: str = "pass1",
    nrob_edge_crop: str = "off",
    nrob_edge_crop_k: float = 2.0,
    nrob_edge_crop_scope: str = "pass2",
    nrob_census_names: str = "fixed",
    nrob_carry_band: str = "literal",
    nrob_carry_band_w_lo: float = 0.0,
    nrob_carry_band_w_hi: float = 4.0,
    nrob_carry_band_q: float = 0.25,
    nrob_carry_band_final_pool: str = "pass2",
    nrob_carry_band_final_rule: str = "fit_gap",
    nrob_carry_seed: str = "all_pairs",
    nrob_carry_sr_window: str = "run",
    nrob_carry_sr_closure: str = "bases",
    nrob_carry_sr_nonpoly: str = "keep",
    nrob_noisy_sr_seed_divisor_scope: str = "full_arm",
    nrob_noisy_hf_sibling_breadth: str = "2",
    nrob_noisy_hf_sibling_gate_ref: str = "carry_stamp",
    nrob_noisy_hf_pool_gap_relax: str = "off",
    nrob_noisy_hf_sr_denoise_column_cleanup: str = "off",
    nrob_noisy_hf_sr_uhat_denoise_refine: str = "off",
    nrob_uhat_refine_wrap_gate: str = "off",
    nrob_uhat_refine_wrap_z_tau: float = 3.0,
    nrob_uhat_refine_wrap_r_tau: float = 0.5,
    nrob_uhat_refine_wrap_field: str = "cropped",
    nrob_uhat_refine_wrap_skip: str = "keep_upstream",
    nrob_uhat_refine_surface: str = "spectral_wiener",
    nrob_n2_pad_follow_wrap: str = "off",
    nrob_n2_pad_width_frac: float = 0.5,
    nrob_n2_spec_admit_z: float = 3.0,
    nrob_uhat_refine_hf_guard_fallback: str = "wiener",
    nrob_band_final_resid_weight: str = "shaped",
    nrob_dual_hyp_atoms_prepick_protect: str = "all",
    nrob_noisy_hf_sr_multiterm_emitted_offer: str = "off",
    nrob_multiterm_compete_tie: str = "full",
    nrob_multiterm_oob_gate: str = "label",
    nrob_noisy_sr_refit_min_keep_floor: str = "off",
    nrob_sr_refit_floor_ref: str = "rmin",
    nrob_sr_refit_floor_mad_k: int = 2,
    nrob_noisy_sr_final_c_mode: str = "inherit",
    nrob_noisy_sr_refit_floor_rmin: float = 0.1,
    nrob_noisy_carry_off: str = "off",
    nrob_noisy_halt_final_pick: str = "off",
    episode_keep_sr_support_stamp: str = "off",
    nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq: str = "off",
    nrob_full_grid_estimator_stamp: str = "off",
    nrob_full_grid_lowpass_stamp: str = "off",
    nrob_edge_crop_level: str = "off",
    nrob_edge_crop_rule: str = "kmed",
    nrob_edge_crop_z: float = 3.0,
    nrob_edge_crop_position: str = "pre_refresh",
    nrob_edge_crop_2d: str = "off",
    nrob_edge_crop_cap_frac: float | None = None,
    clean_inert_gate: str = "entry",
) -> dict:
    if stem not in SUPPORTED_2D_STEMS:
        raise ValueError(f"{stem!r} is not a supported 2D stem")
    _profile = (
        str(noisy_loss_profile).strip() if noisy_loss_profile is not None else None
    )
    if _profile == "":
        _profile = None
    _clean_inert_gate = str(clean_inert_gate or "entry").strip().lower()
    if _clean_inert_gate not in ("entry", "use_clean", "off"):
        _clean_inert_gate = "entry"
    _noisy_entry = (_profile is not None) if _clean_inert_gate == "entry" else False
    if _profile is not None:
        npz_path = resolve_npz(stem, noisy_npz or mdbench_npz)
    else:
        npz_path = resolve_npz(stem, mdbench_npz)
    _nrob_array_on = False
    with tsn.nrob_array_dims_scope(npz_path if _nrob_array_on else None):
        u, x, y, _z, t = load_mdbench_train(npz_path, pde_name=pde_name)
        fixed_terms = [] if full_rl else get_fixed_terms(pde_name, "ut")
        eq_cfg = get_pde_equation_config(pde_name, "ut")
        run_kwargs = build_2d_discovery_kwargs(
            bfgs_refinement_mode=bfgs_refinement_mode,
            force_refit=force_refit,
            fixed_terms=fixed_terms,
            optional_settings=optional_settings,
        )
        if full_rl:
            _los = "off"
            _lrs = "off"
            _lfs = "off"
            _lcap = 2
            if optional_settings:
                _los = str(optional_settings.get("live_overlay_skip") or "off").strip().lower()
                if _los not in ("off", "on"):
                    _los = "off"
                _lrs = str(
                    optional_settings.get("live_redraw_run_seed") or "off"
                ).strip().lower()
                if _lrs not in ("off", "seed"):
                    _lrs = "off"
                _lfs = str(optional_settings.get("live_fire_slot") or "off").strip().lower()
                if _lfs not in ("off", "parity_cap"):
                    _lfs = "off"
                try:
                    _lcap = int(optional_settings.get("live_fire_payload_cap") or 2)
                except (TypeError, ValueError):
                    _lcap = 2
                if _lcap < 1:
                    _lcap = 2
                _ld2 = optional_settings.get("live_dim2_floor_k", "off")
                _ld2ff = optional_settings.get("live_dim2_fire_floor", "off")
                _lmrc = optional_settings.get("live_multidim_reject_consistent", "off")
                _lmrfs = optional_settings.get("live_multidim_reject_fallback_slack", "off")
                _lmrfc = optional_settings.get("live_multidim_reject_fallback_compose", "off")
                _lmrcm = optional_settings.get("live_multidim_compose_interior_margin", "1")
                _lscale = optional_settings.get("live_multidim_compose_aic_scale", "off")
                _lalph = optional_settings.get("live_multidim_compose_alphabet", "episode")
                _lwin = optional_settings.get("live_multidim_compose_sr_window", "run")
                _lclo = optional_settings.get("live_multidim_compose_sr_closure", "bases")
                _lcons = optional_settings.get("live_multidim_compose_consult", "off")
                _lscore = optional_settings.get("live_multidim_compose_score", "post_score")
                _lscope = optional_settings.get("live_multidim_consult_scope", "full")
                _lmarg = optional_settings.get("live_multidim_compose_margin", "0")
                _lmrp = optional_settings.get("live_multidim_reject_promote", "off")
                _lmrps = optional_settings.get("live_multidim_reject_promote_slack", "off")
                _lmrss = optional_settings.get("live_multidim_reject_skip_scope", "stale_only")
                _lnfp = optional_settings.get("live_newbest_require_finite_post", "off")
                _g18g = optional_settings.get("compose_refit_guard_b", "off")
                _stream_opt = optional_settings.get("full_grid_score_stream", "off")
                _g160c = optional_settings.get("full_grid_score_chunk", 1)
                _g160p = optional_settings.get("parity_log", "")
                _g18s = optional_settings.get("compose_budget_scope_b", "target")
                _pre_rank_opt = optional_settings.get("compose_pre_rank", "off")
                _g52m = optional_settings.get("compose_tiny_drop_b", "raw")
                _g52t = optional_settings.get("compose_tiny_tau_b", 0.01)
                _g52p = optional_settings.get("compose_ratio_log_b", "")
                _g90m = optional_settings.get("md_effective_terms", "off")
                _g90t = optional_settings.get("md_effective_tau", 0.01)
                _g91s = optional_settings.get("drop1_score", "aic")
                _g91m = optional_settings.get("drop1_margin", 0.0)
                _g91f = optional_settings.get("md_fire_confirm_reject", "off")
                _exempt_order = optional_settings.get("rl_state_exempt_order", "off")
                _g53k = optional_settings.get("md_compose_min_keep", "off")
                _g53e = optional_settings.get("md_compose_improve_eps", 0.0)
                _g53d = optional_settings.get("compose_context_dump_b", "")
                _g18rss = optional_settings.get("rss_watchdog_gb", None)
                _g18e = optional_settings.get("aic_expand_guard", "off")
                _g18ec = optional_settings.get("aic_expand_cap", 20000)
                _g18bk = optional_settings.get("bound_k_b", "unexpanded")
                _g18bl = optional_settings.get("bound_log_b", "")
                _g18sc = optional_settings.get("expand_scope_b", "aic")
                _g18fb = optional_settings.get("parse_fallback_b", "skip")
                _g18pl = optional_settings.get("parse_log_b", "")
            _g21ff = "off"
            _g21k = None
            if optional_settings:
                _g21ff = optional_settings.get("nrob_noisy_fire_floor", "off")
                _g21k = optional_settings.get("nrob_noisy_fire_floor_k", None)
            _apply_live_rl_loop(
                run_kwargs,
                rl_episodes=rl_episodes,
                live_redraw_run_seed=_lrs,
                live_fire_slot=_lfs,
                live_fire_payload_cap=_lcap,
                seed=seed,
                live_dim2_floor_k=_ld2,
                live_multidim_reject_fallback_compose=_lmrfc,
                live_multidim_compose_interior_margin=_lmrcm,
                live_multidim_compose_aic_scale=_lscale,
                live_multidim_compose_alphabet=_lalph,
                live_multidim_compose_sr_window=_lwin,
                live_multidim_compose_sr_closure=_lclo,
                live_multidim_compose_consult=_lcons,
                live_multidim_compose_score=_lscore,
                live_multidim_consult_scope=_lscope,
                live_multidim_compose_margin=_lmarg,
                live_multidim_reject_skip_scope=_lmrss,
                compose_refit_guard_b=_g18g,
                full_grid_score_stream=_stream_opt,
                full_grid_score_chunk=_g160c,
                compose_budget_scope_b=_g18s,
                compose_tiny_drop_b=_g52m,
                compose_tiny_tau_b=_g52t,
                md_effective_terms=_g90m,
                md_effective_tau=_g90t,
                drop1_score=_g91s,
                drop1_margin=_g91m,
                md_fire_confirm_reject=_g91f,
                md_compose_min_keep=_g53k,
                md_compose_improve_eps=_g53e,
                aic_expand_guard=_g18e,
                aic_expand_cap=_g18ec,
                bound_k_b=_g18bk,
                expand_scope_b=_g18sc,
                parse_fallback_b=_g18fb,
                n_dim_ge2=_n_dim_ge2_from_y(y),
            )
            run_kwargs["min_terms"] = int(
                PDE_DISCOVERY_BENCHMARK_KWARGS_2D.get("min_terms", 2)
            )
        if _profile is not None:
            run_kwargs["use_clean_data"] = False
            run_kwargs["noise_level"] = 0.0
            run_kwargs["noisy_loss_profile"] = str(_profile)
            run_kwargs["warmup_epochs"] = int(200)
            run_kwargs["return_on_success"] = False
        if noisy_denoise_norm_strategy is not None:
            run_kwargs["noisy_denoise_norm_strategy"] = str(
                noisy_denoise_norm_strategy
            )
        if freq_hf_spectral_weight is not None:
            run_kwargs["freq_hf_spectral_weight"] = float(freq_hf_spectral_weight)
        if freq_hf_cutoff_ratio is not None:
            run_kwargs["freq_hf_cutoff_ratio"] = float(freq_hf_cutoff_ratio)
        if freq_hf_cutoff_source is not None:
            run_kwargs["freq_hf_cutoff_source"] = str(freq_hf_cutoff_source)
        if freq_hf_edge_margin is not None:
            run_kwargs["freq_hf_edge_margin"] = float(freq_hf_edge_margin)
        _bdr_2d = "off"
        if _bdr_2d not in ("", "off"):
            run_kwargs["noisy_freq_hf_boundary"] = _bdr_2d
        if freq_hf_full_every_n is not None:
            run_kwargs["freq_hf_full_every_n"] = int(freq_hf_full_every_n)
        if freq_hf_full_every_n_ref_bs is not None:
            run_kwargs["freq_hf_full_every_n_ref_bs"] = int(
                freq_hf_full_every_n_ref_bs
            )
        if freq_hf_full_cadence_scope is not None:
            run_kwargs["freq_hf_full_cadence_scope"] = str(
                freq_hf_full_cadence_scope
            ).strip().lower()
        if freq_hf_full_spectral_weight_scope is not None:
            run_kwargs["freq_hf_full_spectral_weight_scope"] = str(
                freq_hf_full_spectral_weight_scope
            ).strip().lower()
        if freq_hf_full_spectral_weight_mult is not None:
            run_kwargs["freq_hf_full_spectral_weight_mult"] = float(
                freq_hf_full_spectral_weight_mult
            )
        if noisy_denoise_fast_loader_scope is not None:
            run_kwargs["noisy_denoise_fast_loader_scope"] = str(
                noisy_denoise_fast_loader_scope
            ).strip().lower()
        if noisy_denoise_batch_trigger is not None:
            run_kwargs["noisy_denoise_batch_trigger"] = str(
                noisy_denoise_batch_trigger
            )
        if noisy_denoise_batch_tau is not None:
            run_kwargs["noisy_denoise_batch_tau"] = float(noisy_denoise_batch_tau)
        if noisy_denoise_fast_loader:
            run_kwargs["noisy_denoise_fast_loader"] = True
        if freq_hf_norm_scale is not None:
            run_kwargs["freq_hf_norm_scale"] = str(freq_hf_norm_scale)
        try:
            _nb_2d = 0
        except (TypeError, ValueError):
            _nb_2d = 0
        if noisy_denoise_norm_auto_ratio is not None:
            run_kwargs["noisy_denoise_norm_auto_ratio"] = float(
                noisy_denoise_norm_auto_ratio
            )
        if _clean_inert_gate == "use_clean":
            _noisy_entry = run_kwargs.get("use_clean_data") is False
        if _clean_inert_gate == "off":
            _noisy_entry = True
        _cli_prof2 = run_kwargs.get("noisy_loss_profile")
        if _cli_prof2 is None:
            _cli_prof2 = _profile
        if _noisy_entry:
            _res_prof2, run_kwargs = _apply_noisy_loss_profile_grid_resolve(
                noisy_loss_profile_grid_resolve,
                u,
                y,
                _cli_prof2,
                run_kwargs,
                noisy_grid_resolve_axes=noisy_grid_resolve_axes,
            )
            if _res_prof2 is not None:
                run_kwargs["noisy_loss_profile"] = str(_res_prof2)
                _profile = str(_res_prof2)
        if _clean_inert_gate == "off":
            _noisy_entry = _profile is not None
        print(
            "[grid-resolve] "
            f"flag={str(noisy_loss_profile_grid_resolve or 'off')} "
            f"n_spatial={_n_spatial_dims_from_uy(u, y)} "
            f"profile={run_kwargs.get('noisy_loss_profile')}",
            flush=True,
        )

        print("=" * 80)
        mode_tag = "full-RL" if full_rl else "fixed-term"
        print(f"CORE {mode_tag} 2D: {stem} -> {pde_name}")
        print(f"NPZ: {npz_path}")
        print(f"u shape (train): {u.shape}")
        if full_rl:
            print(
                f"full-RL: n_episodes={run_kwargs.get('n_episodes')} "
                "(RL selects atom sets; no fixed_term_names)"
            )
            print(
                f"live RL: gap={run_kwargs.get('sr_cascade_min_episode_gap')} aic_only={run_kwargs.get('early_stopping_aic_only')} fire_confirm_halt={run_kwargs.get('sr_cascade_fire_confirm_halt')} first_pass_floor={run_kwargs.get('rl_first_pass_floor_policy')} live_dim2_floor_k={run_kwargs.get('live_dim2_floor_k')} n_dim_ge2={run_kwargs.get('n_dim_ge2')} floor_margin_k={run_kwargs.get('floor_margin_k')} force_cascade_fire={False}"
            )
        print(f"Ground truth: {eq_cfg['ground_truth']}")
        print(f"Fixed terms: {fixed_terms if fixed_terms else '(none: full RL)'}")
        print(f"Seed: {seed}")
        print(f"BFGS: {bfgs_refinement_mode}")
        print(f"force_cascade_fire: {False}")
        print(f"force_refit: {force_refit}")
        print(f"fd: {FD_MODE} (TSN FiniteDifference; leftover local-poly off)")
        print(
            f"use_clean_data: {run_kwargs.get('use_clean_data')} "
            f"noisy_loss_profile: {run_kwargs.get('noisy_loss_profile')} "
            f"warmup_epochs: {run_kwargs.get('warmup_epochs')}"
        )
        print("=" * 80)

        _seed_everything(seed)
        wall0 = time.perf_counter()
        _pkl = Path(denoiser_cache_pkl) if denoiser_cache_pkl else None
        _cache_snap = _load_denoiser_cache(_pkl, False, "off", log=True)
        _im = str(mech_interior_margin or "off").strip().lower()
        _scope = str(mech_interior_scope or MECH_INTERIOR_SCOPE_DEFAULT).strip().lower()
        _auto_int = _im == "auto" and _n_dim_ge2_from_y(y)
        _eval_xy = int(mech_interior_xy) if _auto_int else 0
        _samp_xy = _eval_xy if (_auto_int and _scope == "both") else 0
        _samp_kw = {}
        if _samp_xy:
            _samp_kw["spatial_xy_margin"] = _samp_xy
            _samp_kw["spatial_t_margin"] = 0
        _int_cm = (
            optional_interior_filter(_interior_field_shape(u), _eval_xy, 0, mask_ctx_shape="off")
            if _auto_int
            else nullcontext()
        )
        _col_alpha = (
            _mech_fd_atom_names(u, x, y, t) if full_rl else list(fixed_terms)
        )
        _col_stds, _ = _mech_alphabet_column_stds(
            u, x, y, t, list(_col_alpha), xy_margin=_eval_xy
        )
        _simp_stamp: dict = {}
        _nrob_stamp = None
        _apply_warmup(run_kwargs, None, None)
        if full_rl:
            import inspect

            _nrob_carry_off_token = _nrob_apply_noisy_carry_off(
                run_kwargs,
                nrob_noisy_carry_off,
                full_rl=full_rl,
                noisy=_noisy_entry,
            )
            if not _noisy_entry:
                _restore_clean_leak_keys(run_kwargs)
            _rl_once_kwargs = dict(run_kwargs)
            _rl_once_kwargs.pop("return_on_success", None)
            _nrob_flags = _nrob_scoped_live_flags(
                nrob_expr_scoped_denoise=nrob_expr_scoped_denoise,
                nrob_expr_scoped_select=nrob_expr_scoped_select,
                nrob_shared_aic_ctx=nrob_shared_aic_ctx,
                nrob_shared_aic_tie=nrob_shared_aic_tie,
                nrob_edge_crop=nrob_edge_crop,
                nrob_edge_crop_k=nrob_edge_crop_k,
                nrob_edge_crop_scope=nrob_edge_crop_scope,
                nrob_edge_crop_level=nrob_edge_crop_level,
                nrob_edge_crop_rule=nrob_edge_crop_rule,
                nrob_edge_crop_z=nrob_edge_crop_z,
                nrob_edge_crop_position=nrob_edge_crop_position,
                nrob_edge_crop_2d=nrob_edge_crop_2d,
                nrob_edge_crop_cap_frac=nrob_edge_crop_cap_frac,
                nrob_census_names=nrob_census_names,
                nrob_carry_band=nrob_carry_band,
                nrob_carry_band_w_lo=nrob_carry_band_w_lo,
                nrob_carry_band_w_hi=nrob_carry_band_w_hi,
                nrob_carry_band_q=nrob_carry_band_q,
                nrob_carry_band_final_pool=nrob_carry_band_final_pool,
                nrob_carry_band_final_rule=nrob_carry_band_final_rule,
                nrob_carry_seed=nrob_carry_seed,
                nrob_carry_sr_window=nrob_carry_sr_window,
                nrob_carry_sr_closure=nrob_carry_sr_closure,
                nrob_carry_sr_nonpoly=nrob_carry_sr_nonpoly,
                nrob_noisy_sr_seed_divisor_scope=nrob_noisy_sr_seed_divisor_scope,
                nrob_noisy_hf_sibling_breadth=nrob_noisy_hf_sibling_breadth,
                nrob_noisy_hf_sibling_gate_ref=nrob_noisy_hf_sibling_gate_ref,
                nrob_noisy_hf_pool_gap_relax=nrob_noisy_hf_pool_gap_relax,
                nrob_noisy_hf_sr_denoise_column_cleanup=nrob_noisy_hf_sr_denoise_column_cleanup,
                nrob_noisy_hf_sr_uhat_denoise_refine=nrob_noisy_hf_sr_uhat_denoise_refine,
                nrob_uhat_refine_wrap_gate=nrob_uhat_refine_wrap_gate,
                nrob_uhat_refine_wrap_z_tau=nrob_uhat_refine_wrap_z_tau,
                nrob_uhat_refine_wrap_r_tau=nrob_uhat_refine_wrap_r_tau,
                nrob_uhat_refine_wrap_field=nrob_uhat_refine_wrap_field,
                nrob_uhat_refine_wrap_skip=nrob_uhat_refine_wrap_skip,
                nrob_uhat_refine_surface=nrob_uhat_refine_surface,
                nrob_n2_pad_follow_wrap=nrob_n2_pad_follow_wrap,
                nrob_n2_pad_width_frac=nrob_n2_pad_width_frac,
                nrob_n2_spec_admit_z=nrob_n2_spec_admit_z,
                nrob_uhat_refine_hf_guard_fallback=nrob_uhat_refine_hf_guard_fallback,
                nrob_band_final_resid_weight=nrob_band_final_resid_weight,
                nrob_dual_hyp_atoms_prepick_protect=nrob_dual_hyp_atoms_prepick_protect,

                nrob_noisy_hf_sr_multiterm_emitted_offer=nrob_noisy_hf_sr_multiterm_emitted_offer,
                nrob_multiterm_compete_tie=nrob_multiterm_compete_tie,
                nrob_multiterm_oob_gate=nrob_multiterm_oob_gate,
                nrob_noisy_sr_refit_min_keep_floor=nrob_noisy_sr_refit_min_keep_floor,
                nrob_sr_refit_floor_ref=nrob_sr_refit_floor_ref,
                nrob_sr_refit_floor_mad_k=nrob_sr_refit_floor_mad_k,
                nrob_noisy_sr_final_c_mode=nrob_noisy_sr_final_c_mode,
                nrob_noisy_sr_refit_floor_rmin=nrob_noisy_sr_refit_floor_rmin,
                nrob_noisy_halt_final_pick=nrob_noisy_halt_final_pick,
                episode_keep_sr_support_stamp=episode_keep_sr_support_stamp,
                nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq=nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq,
                nrob_full_grid_estimator_stamp=nrob_full_grid_estimator_stamp,
                nrob_full_grid_lowpass_stamp=nrob_full_grid_lowpass_stamp,
            )
            _nrob_flags["noisy_field_gates"] = "off"
            _nrob_flags["y_coords"] = y
            _nrob_flags["z_coords"] = _z
            _nrob_flags["cadence_scope"] = freq_hf_full_cadence_scope
            _nrob_flags["pde_name"] = pde_name
            _nrob_flags["fixed_term_mode"] = not bool(full_rl)
            _nrob_flags["fixed_term_names"] = (
                None if full_rl else list(fixed_terms)
            )
            _nrob_stamp = _nrob_make_scoped_stamp(
                _nrob_flags,
                full_rl=True,
                use_clean_data=run_kwargs.get("use_clean_data"),
            )
            _nrob_stamp["nrob_noisy_carry_off"] = _nrob_carry_off_token
            if _nrob_carry_off_token == "on":
                print("[noisy-carry-off] on", flush=True)
            if _auto_int:
                _int_cm = optional_interior_filter(
                    _interior_field_shape(u),
                    _eval_xy,
                    0,
                    mask_ctx_shape="off",
                    crop_stamp=_nrob_stamp,
                )
            _nrob_put_scoped_run_kwargs(_rl_once_kwargs, _nrob_flags)
            if not _noisy_entry:
                _restore_clean_leak_keys(_rl_once_kwargs)
            _rl_allowed = set(inspect.signature(discovery_core.run_rl_once).parameters)
            _rl_kw = {
                k: v for k, v in _rl_once_kwargs.items() if k in _rl_allowed
            }
            _rl_kw.pop("quiet", None)
            _rl_kw.pop("bfgs_refinement_mode", None)
            _rl_kw.pop("y", None)
            _rl_dropped = sorted(
                k for k in _rl_once_kwargs if k not in _rl_allowed
            )
            if _rl_dropped:
                print(
                    "[full-rl] run_rl_once owns these (benchmark "
                    f"defaults): {_rl_dropped}"
                )
            with optional_simplify_thresholds(
                stem,
                rel_mode=mech_simplify_rel,
                aniso=mech_simplify_aniso,
                col_stds=_col_stds,
                rel_scope=mech_simplify_rel_scope,
                aniso_cols=mech_simplify_aniso_cols,
                n_dim_ge2=_n_dim_ge2_from_y(y),
            ) as _simp_stamp:
                with _int_cm:
                    def _rl_once():
                        return discovery_core.run_rl_once(
                            u,
                            x,
                            t,
                            pde_name,
                            y=y,
                            bfgs_refinement_mode=bfgs_refinement_mode,
                            quiet=False,
                            **_rl_kw
                        )

                    try:
                        result = _nrob_drive_scoped_passes(
                            _nrob_stamp,
                            _nrob_flags,
                            _rl_once,
                            u,
                            halt_trigger=run_kwargs.get("noisy_final_pick_trigger"),
                        )
                    finally:
                        tsn.set_freq_hf_full_cadence_names_override(None)
                        tsn.set_nrob_data_edge_crop_fn(None)
        outer_wall = float(time.perf_counter() - wall0)
        result = _normalize_tsn_result(result)
        row = _result_row(
            stem=stem,
            pde_name=pde_name,
            target_key="ut",
            npz_path=npz_path,
            fixed_terms=fixed_terms,
            seed=seed,
            bfgs_refinement_mode=bfgs_refinement_mode,
            force_refit=force_refit,
            run_kwargs=run_kwargs,
            result=result,
            outer_wall=outer_wall,
        )
        row["full_rl"] = bool(full_rl)
        row["rl_episodes"] = run_kwargs.get("n_episodes") if full_rl else None
        if _nrob_stamp is not None:
            row["nrob_expr_scoped"] = _nrob_stamp
        _expr = row.get("expression") or (result or {}).get("expression")
        if full_rl:
            try:
                _fd = calculate_derivatives_finite_difference(
                    np.asarray(u), x, y, t, is_2d=True, quiet=True
                )
                _int_alpha = _printed_expr_deriv_atoms(_expr, list(_fd))
            except Exception:
                _int_alpha = []
            _int_src = "printed_atoms"
        else:
            _int_alpha = list(fixed_terms)
            _int_src = "fixed_terms"
        attach_interior_lstsq_audit(
            row, u, x, y, t,
            xy_margin=int(mech_interior_xy) if _auto_int else 1,
            pde_name=pde_name,
            target_key="ut",
            alphabet=list(_int_alpha),
        )
        row["interior_alphabet_source"] = _int_src
        row.update(_simp_stamp)
        if _profile is not None:
            _attach_noisy_scores(
                row, stem=stem, pde_name=pde_name, fixed_terms=fixed_terms
            )
        _dump_denoiser_cache(_pkl, _cache_snap)
        if _nrob_array_on:
            _nrob_dim_stamp = tsn.LAST_NROB_PREPROCESS_DIM_STAMP
            row["nrob_array_dims"] = (
                dict(_nrob_dim_stamp) if isinstance(_nrob_dim_stamp, dict) else None
            )
        return row


def run_3d_core_once(
    *,
    stem: str,
    pde_name: str,
    mdbench_npz: Path | None,
    seed: int,
    bfgs_refinement_mode: str,
    quiet: bool,
    force_cascade_fire: bool = False,
    force_refit: bool = False,
    optional_settings: dict | None = None,
    use_our_fd: bool = True,
    grid3d_diversity_boost: bool = True,
    mech_simplify_rel: str = MECH_SIMPLIFY_REL_DEFAULT,
    mech_simplify_aniso: float = MECH_SIMPLIFY_ANISO_DEFAULT,
    mech_simplify_rel_scope: str = MECH_SIMPLIFY_REL_SCOPE_DEFAULT,
    mech_simplify_aniso_cols: str = MECH_SIMPLIFY_ANISO_COLS_DEFAULT,
) -> dict:
    _allowed_3d = set(SUPPORTED_3D_STEMS) | set(SOURCEFREE_3D_STEMS)
    if stem not in _allowed_3d:
        raise ValueError(f"{stem!r} is not a supported 3D stem")
    if stem in SOURCEFREE_3D_STEMS:
        npz_path = resolve_sourcefree_npz(stem, mdbench_npz)
        grid3d_diversity_boost = False
    else:
        npz_path = resolve_npz(stem, mdbench_npz)
    u, x, y, z, t = load_mdbench_train(npz_path, pde_name=pde_name)
    fixed_terms = get_fixed_terms(pde_name, "ut")
    eq_cfg = get_pde_equation_config(pde_name, "ut")
    run_kwargs = build_3d_discovery_kwargs(
        quiet=quiet,
        bfgs_refinement_mode=bfgs_refinement_mode,
        force_cascade_fire=force_cascade_fire,
        force_refit=force_refit,
        fixed_terms=fixed_terms,
        optional_settings=optional_settings,
        grid3d_diversity_boost=grid3d_diversity_boost,
    )
    if stem in SOURCEFREE_3D_STEMS and fixed_terms:
        run_kwargs["max_terms"] = max(
            int(run_kwargs.get("max_terms", 7)), len(fixed_terms)
        )
    z_margin = (
        SOURCEFREE_3D_Z_MARGIN
        if stem in SOURCEFREE_3D_STEMS
        else GRID3D_SPATIAL_Z_MARGIN
    )

    if not quiet:
        print("=" * 80)
        print(f"CORE fixed-term 3D: {stem} -> {pde_name}")
        print(f"NPZ: {npz_path}")
        print(f"u shape (train): {u.shape}")
        print(f"Ground truth: {eq_cfg['ground_truth']}")
        print(f"Fixed terms: {fixed_terms}")
        print(f"Seed: {seed}")
        print(f"BFGS: {bfgs_refinement_mode}")
        print(f"force_cascade_fire: {force_cascade_fire}")
        print(f"force_refit: {force_refit}")
        if use_our_fd:
            print(f"fd: {FD_MODE} (TSN FiniteDifference; leftover local-poly off)")
        else:
            print(
                "fd: coarse_z_local_poly "
                "(uz/uzz leftover local-poly; x/y/t TSN findiff)"
            )
        if grid3d_diversity_boost:
            print(
                "3D diversity_boost harden: "
                f"family_mode={GRID3D_DIVERSITY_BOOST_FAMILY_MODE} "
                f"family_ban_top_m={GRID3D_DIVERSITY_BOOST_FAMILY_BAN_TOP_M} "
                f"first_token_penalty={GRID3D_DIVERSITY_BOOST_FIRST_TOKEN_PENALTY:g} "
                f"anywhere_ops={GRID3D_DIVERSITY_BOOST_SEED_ANYWHERE_OPS} "
                f"anywhere_penalty={GRID3D_DIVERSITY_BOOST_ANYWHERE_PENALTY:g}"
            )
        print(
            "3D spatial sampler margins: "
            f"xy={GRID3D_SPATIAL_XY_MARGIN} "
            f"z={z_margin} "
            f"t={GRID3D_SPATIAL_T_MARGIN}"
        )
        print("=" * 80)

    _seed_everything(seed)
    wall0 = time.perf_counter()
    fd_label = FD_MODE if use_our_fd else "coarse_z_local_poly"
    fd_cm = (
        nullcontext()
        if use_our_fd
        else discovery_core.coarse_z_local_poly_fd_context()
    )
    _col_stds, _ = _mech_alphabet_column_stds(
        u, x, y, t, list(fixed_terms), xy_margin=0
    )
    _simp_stamp: dict = {}
    with fd_cm:
        with fixed_discovery_workspace(u, x, y, z, t, pde_name):
            with optional_simplify_thresholds(
                stem,
                rel_mode=mech_simplify_rel,
                aniso=mech_simplify_aniso,
                col_stds=_col_stds,
                rel_scope=mech_simplify_rel_scope,
                aniso_cols=mech_simplify_aniso_cols,
                n_dim_ge2=_n_dim_ge2_from_y(y),
            ) as _simp_stamp:
                with discovery_core.audit_sampler_context(
                    signal_sampler=False,
                    accumulative_sampler=False,
                    min_std_frac=0.05,
                    max_std_ratio=50.0,
                    max_attempts_per_sample=25,
                    ut_min_quantile=0.5,
                    max_subgrid_rounds=100,
                    global_tier_sampler=True,
                    selected_term_names=list(fixed_terms),
                    rejection_tiers=DEFAULT_REJECTION_TIERS,
                    spatial_xy_margin=GRID3D_SPATIAL_XY_MARGIN,
                    spatial_z_margin=z_margin,
                    spatial_t_margin=GRID3D_SPATIAL_T_MARGIN,
                ):
                    result = term_selection_main(
                        pde_name=pde_name,
                        fixed_term_names=list(fixed_terms),
                        **run_kwargs,
                    )
    outer_wall = float(time.perf_counter() - wall0)
    result = _normalize_tsn_result(result)
    row = _result_row(
        stem=stem,
        pde_name=pde_name,
        target_key="ut",
        npz_path=npz_path,
        fixed_terms=fixed_terms,
        seed=seed,
        bfgs_refinement_mode=bfgs_refinement_mode,
        force_refit=force_refit,
        run_kwargs=run_kwargs,
        result=result,
        outer_wall=outer_wall,
        fd=fd_label,
    )
    row.update(_simp_stamp)
    return row


def print_job_result(row: dict) -> None:
    target = row.get("target_key") or "ut"
    if row["stem"] in (NLS_STEM, RD_STEM) or row["stem"] in SOURCEFREE_STEMS:
        tag = f"{row['stem']}/{target}"
    else:
        tag = row["stem"]
    expr = row.get("expression") or "(none)"
    audit = row.get("audit_005") or {}
    print(
        f"[{tag}] success={row['success']} terms={row['terms_ok']} "
        f"coeffs={row['coeffs_ok']} pass_005={audit.get('pass_005')} "
        f"pass_005_honest={audit.get('pass_005_honest')} "
        f"per_coeff_rel={audit.get('per_coeff_rel_err')} "
        f"wall={row['outer_wall_s']:.1f}s "
        f"cascade_fired={row.get('cascade_fired')} fd={row.get('fd')} "
        f"expr={expr}"
    )


def _coerce_mech_census_maxdeg(raw):
    if raw is None:
        return None


def _arg_mech_census_maxdeg(value):
    text = str(value).strip().lower()
    if text in ("off", "none"):
        return None


DSG_STEM = "parabolic_double_sine_gordon"
EXP_STEM = "exponential_reaction_diffusion"
ORDERED_STEMS = (DSG_STEM, EXP_STEM)
DSG_CONFIG = {
    "description": "1D Parabolic Double Sine-Gordon scratch",
    "required_terms": ["u", "uxx"],
    "discovery_terms": ["u", "ux", "uxx", "uxxx", "uxxxx"],
    "ground_truth": "ut = uxx + sin(u) + 0.5*sin(2*u)",
    "coefficients": {"uxx": 1.0, "sin_u": 1.0, "sin_2u": 0.5},
}


def resolve_scope(raw, scope_arg: str) -> str:
    if scope_arg == "auto":
        if raw in ORDERED_STEMS:
            return "both"
        return "off"
    return scope_arg


def registrar_runs(all_mode: bool, raw, scope_arg: str) -> bool:
    if all_mode:
        return False
    return resolve_scope(raw, scope_arg) != "off"


def apply_stem_registrar(scope: str, rebuild: bool) -> None:
    global SUPPORTED_STEMS
    if scope == "off":
        return
    if scope == "both":
        admitted = {DSG_STEM, EXP_STEM}
    else:
        raise ValueError(f"unknown stem registrar scope {scope!r}")
    import reinsympde.benchmark_data as _dft
    from reinsympde.pde_configs import PDE_CONFIGS

    for stem in admitted:
        _dft.STEM_TO_PDE_NAME[stem] = stem
    if DSG_STEM in admitted and DSG_STEM not in PDE_CONFIGS:
        src = DSG_CONFIG
        PDE_CONFIGS[DSG_STEM] = {
            "description": src["description"],
            "required_terms": list(src["required_terms"]),
            "discovery_terms": list(src["discovery_terms"]),
            "ground_truth": src["ground_truth"],
            "coefficients": dict(src["coefficients"]),
        }
    if rebuild:
        SUPPORTED_STEMS = tuple(sorted(set(_BASE_SUPPORTED_STEMS) | admitted))


HIT_CHOICES = ("off", "on")
ENV_BY_DEST = (
    ("unary_capture_ungate", "UNARY_CAPTURE_UNGATE"),
    ("finder_func_diversity_boost", "FINDER_FUNC_DIVERSITY_BOOST"),
    ("residual_sr_compose", "RESIDUAL_SR_COMPOSE"),
    ("residual_sr_second_round_diversity_boost", "RESIDUAL_SR_SECOND_ROUND_DIVERSITY_BOOST"),
    (
        "residual_sr_second_round_comp_peel",
        "RESIDUAL_SR_SECOND_ROUND_COMP_PEEL",
    ),
    (
        "residual_sr_second_round_comp_peel_affine_refit",
        "RESIDUAL_SR_SECOND_ROUND_COMP_PEEL_AFFINE_REFIT",
    ),
    (
        "residual_sr_post_adopt_joint_affine_cont",
        "RESIDUAL_SR_POST_ADOPT_JOINT_AFFINE_CONT",
    ),
    (
        "ungate_keep_poly_finder_unless_beats",
        "UNGATE_KEEP_POLY_FINDER_UNLESS_BEATS",
    ),
)
G18CR_DESTS = (
    "keep_scored_on_wall",
    "anytime_harvest_group",
    "coverage_staging",
    "sibling_mirror_one_term",
    "sibling_mirror_full_lstsq",
)
HIT_FLAGS = tuple(
    "--" + dest.replace("_", "-")
    for dest, _env in ENV_BY_DEST
) + tuple("--" + dest.replace("_", "-") for dest in G18CR_DESTS)
HIT_EXTRA_ON = tuple(
    token for flag in HIT_FLAGS for token in (flag, "on")
)


def _write_hit_envs(args) -> None:
    import os as _os_c

    for dest, env_key in ENV_BY_DEST:
        raw = getattr(args, dest, "off")
        _os_c.environ[env_key] = str(raw or "off").strip().lower()


UNARY_ZERO_FLOOR_MARGIN_ENV = "UNARY_ZERO_FLOOR_MARGIN"


def _parse_unary_zero_floor_margin(raw):
    import math

    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in ("", "off"):
        return None
    try:
        val = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "UNARY_ZERO_FLOOR_MARGIN must be off or a finite float in [0, 1)"
        ) from exc
    if (not math.isfinite(val)) or val < 0.0 or val >= 1.0:
        raise ValueError(
            "UNARY_ZERO_FLOOR_MARGIN must be off or a finite float in [0, 1)"
        )
    return float(val)


def _unary_zero_floor_margin_arg(raw: str) -> str:
    parsed = _parse_unary_zero_floor_margin(raw)
    if parsed is None:
        return "off"
    return format(parsed, ".16g")


def _write_unary_zero_floor_margin_env(args) -> None:
    import os

    raw = getattr(args, "unary_zero_floor_margin", "off")
    os.environ[UNARY_ZERO_FLOOR_MARGIN_ENV] = _unary_zero_floor_margin_arg(
        raw
    )


def _write_keep_poly_score_env(args) -> None:
    import os

    raw = str(
        getattr(args, "keep_poly_score", KEEP_POLY_SCORE_DEFAULT)
        or KEEP_POLY_SCORE_DEFAULT
    ).strip().lower()
    if raw not in KEEP_POLY_SCORE_CHOICES:
        raw = KEEP_POLY_SCORE_DEFAULT
    os.environ[KEEP_POLY_SCORE_ENV] = raw


def _unary_zero_floor_margin():
    import os

    return _parse_unary_zero_floor_margin(
        os.environ.get(UNARY_ZERO_FLOOR_MARGIN_ENV, "off")
    )


UNGATE_SR_FINAL_FEED_ENV = "UNGATE_SR_FINAL_FEED"
UNGATE_SR_FINAL_FEED_CHOICES = (
    "off",
    "soup",
    "atom_union_finder",
    "soup_union_finder",
)
UNGATE_SR_FINAL_SCOPE_ENV = "UNGATE_SR_FINAL_SCOPE"
UNGATE_SR_FINAL_SCOPE_CHOICES = ("ungate_only", "shared")
UNGATE_SR_FINAL_SUPPORT_ENV = "UNGATE_SR_FINAL_SUPPORT"
UNGATE_SR_FINAL_SUPPORT_CHOICES = ("1", "2")


def _sr_final_feed_mode() -> str:
    import os

    raw = str(os.environ.get(UNGATE_SR_FINAL_FEED_ENV, "off")).strip().lower()
    if raw not in UNGATE_SR_FINAL_FEED_CHOICES:
        return "off"
    return raw


def _sr_final_scope() -> str:
    import os

    raw = str(
        os.environ.get(UNGATE_SR_FINAL_SCOPE_ENV, "ungate_only")
    ).strip().lower()
    if raw not in UNGATE_SR_FINAL_SCOPE_CHOICES:
        return "ungate_only"
    return raw


def _sr_final_support() -> int:
    import os

    raw = str(os.environ.get(UNGATE_SR_FINAL_SUPPORT_ENV, "1")).strip()
    return 2 if raw == "2" else 1


def _sr_final_capture_store():
    if _sr_final_feed_mode() == "off":
        return None
    return []


def _write_sr_final_feed_envs(args) -> None:
    import os

    feed = str(
        getattr(args, "ungate_sr_final_feed", "off") or "off"
    ).strip().lower()
    if feed not in UNGATE_SR_FINAL_FEED_CHOICES:
        feed = "off"
    scope = str(
        getattr(args, "ungate_sr_final_scope", "ungate_only") or "ungate_only"
    ).strip().lower()
    if scope not in UNGATE_SR_FINAL_SCOPE_CHOICES:
        scope = "ungate_only"
    support = str(getattr(args, "ungate_sr_final_support", "1") or "1").strip()
    if support not in UNGATE_SR_FINAL_SUPPORT_CHOICES:
        support = "1"
    os.environ[UNGATE_SR_FINAL_FEED_ENV] = feed
    os.environ[UNGATE_SR_FINAL_SCOPE_ENV] = scope
    os.environ[UNGATE_SR_FINAL_SUPPORT_ENV] = support


UNGATE_SR_FINAL_BASE_CAP_ENV = "UNGATE_SR_FINAL_BASE_CAP"
UNGATE_SR_FINAL_BASE_CAP_CHOICES = ("24", "none")
UNGATE_SR_FINAL_RANK_ENV = "UNGATE_SR_FINAL_RANK"
UNGATE_SR_FINAL_RANK_CHOICES = ("len_complexity", "group_lstsq_rel_rmse")
_SR_FINAL_BASE_CAP_UNSET = object()


def _sr_final_base_cap_token() -> str:
    import os

    raw = str(os.environ.get(UNGATE_SR_FINAL_BASE_CAP_ENV, "24")).strip().lower()
    if raw not in UNGATE_SR_FINAL_BASE_CAP_CHOICES:
        return "24"
    return raw


def _sr_final_rank_token() -> str:
    import os

    raw = str(
        os.environ.get(UNGATE_SR_FINAL_RANK_ENV, "len_complexity")
    ).strip().lower()
    if raw not in UNGATE_SR_FINAL_RANK_CHOICES:
        return "len_complexity"
    return raw


def _write_sr_final_rank_envs(args) -> None:
    import os

    cap = str(
        getattr(args, "ungate_sr_final_base_cap", "24") or "24"
    ).strip().lower()
    if cap not in UNGATE_SR_FINAL_BASE_CAP_CHOICES:
        cap = "24"
    rank = str(
        getattr(args, "ungate_sr_final_rank", "len_complexity")
        or "len_complexity"
    ).strip().lower()
    if rank not in UNGATE_SR_FINAL_RANK_CHOICES:
        rank = "len_complexity"
    os.environ[UNGATE_SR_FINAL_BASE_CAP_ENV] = cap
    os.environ[UNGATE_SR_FINAL_RANK_ENV] = rank


def _append_shared_sr_finals(cap_store, records) -> None:
    if records is None or cap_store is None:
        return
    if _sr_final_scope() != "shared":
        return


def _maybe_dump_keeppoly(
    *,
    derivs,
    allowed_names,
    mask,
    yv,
    ystd,
    state_names,
    finder_expr,
    new_expr,
    log,
) -> bool:
    import os

    path_s = str(os.environ.get("KEEPPOLY_PKL", "") or "").strip()
    if not path_s:
        return False


def _zero_floor_blocks_adopt(s_rel, z0, margin) -> bool:
    import math

    if margin is None:
        return False
    if z0 is None:
        return True
    try:
        z0f = float(z0)
        sf = float(s_rel)
        mf = float(margin)
    except (TypeError, ValueError):
        return True
    if not (math.isfinite(z0f) and math.isfinite(sf) and math.isfinite(mf)):
        return True
    return not (sf < z0f * (1.0 - mf))


KEEP_POLY_SCORE_ENV = "KEEP_POLY_SCORE"
KEEP_POLY_SCORE_DEFAULT = "printed_ratio"
KEEP_POLY_SCORE_CHOICES = (
    "printed_ratio",
    "lstsq_ratio",
    "lstsq_honest_aic",
)
KEEP_POLY_AIC_DELTA_ENV = "KEEP_POLY_AIC_DELTA"
KEEP_POLY_LSTSQ_FACTOR = 1.0


def _keep_poly_score_mode(raw=None) -> str:
    import os

    if raw is None:
        raw = os.environ.get(KEEP_POLY_SCORE_ENV, "")
    text = str(raw or "").strip().lower()
    if text in ("", KEEP_POLY_SCORE_DEFAULT):
        return KEEP_POLY_SCORE_DEFAULT
    if text in KEEP_POLY_SCORE_CHOICES:
        return text
    return KEEP_POLY_SCORE_DEFAULT


def _keep_poly_aic_delta(raw=None) -> float:
    import os

    if raw is None:
        raw = os.environ.get(KEEP_POLY_AIC_DELTA_ENV, "")
    text = str("" if raw is None else raw).strip()
    if text == "":
        return 0.0


def _keep_poly_finite(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


def _keep_poly_free_number(val) -> bool:
    number = _keep_poly_finite(val)
    if number is None:
        return False
    return min(abs(number + 1.0), abs(number), abs(number - 1.0)) > 1e-12


def _keep_poly_count_free_numbers(expr) -> int:
    import sympy as sp

    count = 0
    for node in expr.atoms(sp.Number):
        try:
            if _keep_poly_free_number(node):
                count += 1
        except Exception:
            continue
    return int(count)


def _keep_poly_honest_k(expr, k_full: int) -> int:
    return int(max(int(k_full), _keep_poly_count_free_numbers(expr)))


def _keep_poly_aic(k: int, mse):
    import math

    mse_f = _keep_poly_finite(mse)
    if mse_f is None or mse_f <= 0.0:
        return None
    return float(2.0 * int(k) + 2.0 * math.log(mse_f))


def _keep_poly_expand(expr_s, allowed_names):
    import sympy as sp

    locals_map = _mech_structure_locals(allowed_names)
    expr0 = sp.sympify(str(expr_s), locals=locals_map)
    return sp.expand(expr0)


def _keep_poly_lstsq_arm(expr_s, allowed_names, cols, yv, ystd):
    import sympy as sp

    try:
        expanded = _keep_poly_expand(expr_s, allowed_names)
    except Exception:
        return None
    terms = expanded.as_ordered_terms() if expanded.is_Add else [expanded]
    atoms = []
    for term in terms:
        if getattr(term, "is_number", False):
            continue
        _coeff, atom0 = _mech_split_placeholder_coeff(term)
        atom = atom0 if atom0 is not None else term
        if atom is None or getattr(atom, "is_number", False):
            continue
        atoms.append(atom)
    if not atoms:
        return None
    names = [str(n) for n in allowed_names]
    y = np.asarray(yv, dtype=np.float64).reshape(-1)
    columns = []
    for atom in atoms:
        try:
            fn = sp.lambdify(names, atom, modules=["numpy"])
            raw = fn(*[np.asarray(cols[n], dtype=np.float64) for n in names])
        except Exception:
            return None
        col = np.asarray(raw, dtype=np.float64).reshape(-1)
        if col.size == 1 and y.size != 1:
            col = np.full(y.shape, float(col[0]), dtype=np.float64)
        if col.shape != y.shape or not np.all(np.isfinite(col)):
            return None
        columns.append(col)
    design = np.column_stack(columns)
    try:
        coef, _residuals, _rank, _singular = np.linalg.lstsq(
            design, y, rcond=None
        )
    except Exception:
        return None
    coef = np.asarray(coef, dtype=np.float64).reshape(-1)
    if coef.shape != (len(atoms),) or not np.all(np.isfinite(coef)):
        return None
    pred = design @ coef
    if pred.shape != y.shape or not np.all(np.isfinite(pred)):
        return None
    resid = y - pred
    mse = float(np.mean(resid ** 2))
    scale = _keep_poly_finite(ystd)
    rel = None if scale is None or scale <= 0.0 else float(np.sqrt(mse) / scale)
    if rel is None or rel != rel or rel in (float("inf"), float("-inf")):
        return None
    pieces = [sp.Float(float(c)) * atom for c, atom in zip(coef, atoms)]
    rebuilt = pieces[0] if len(pieces) == 1 else sp.Add(*pieces)
    k_full = int(len(atoms))
    k_h = _keep_poly_honest_k(rebuilt, k_full)
    return {
        "rel": rel,
        "mse": mse,
        "aic": _keep_poly_aic(k_h, mse),
        "k_full": k_full,
        "honest_k": k_h,
        "expression": str(rebuilt),
    }


def _keep_poly_masked_cols(derivs, allowed_names, mask):
    mask_arr = np.asarray(mask, dtype=bool)
    cols = {}
    names = [str(n) for n in allowed_names]
    for name in names:
        cols[name] = np.asarray(derivs[name], dtype=np.float64)[mask_arr]
    return cols


def _keep_poly_structure_honest(expr_s, allowed_names, scored):
    if scored is None:
        return None, None, None
    mse = _keep_poly_finite(scored.get("mse"))
    k_full = int(scored.get("n_terms") or 0)
    try:
        expanded = _keep_poly_expand(expr_s, allowed_names)
        k_h = _keep_poly_honest_k(expanded, k_full)
    except Exception:
        k_h = k_full
    return mse, k_h, _keep_poly_aic(k_h, mse)


def _keep_poly_score_decision(
    *, finder_expr, structure_expr, derivs, allowed_names, mask, yv, ystd, state_names
) -> dict:
    mode = _keep_poly_score_mode(None)
    delta = _keep_poly_aic_delta(None)
    state_set = {str(s) for s in list(state_names or [])}
    k_unary = float(MECH_SR_STRUCTURE_K_UNARY_DEFAULT)
    finder_scored = _mech_score_named_expr(
        finder_expr,
        source="finder_poly",
        allowed_names=allowed_names,
        derivs=derivs,
        mask=mask,
        yv=yv,
        ystd=ystd,
        state_set=state_set,
        k_unary=k_unary,
    )
    struct_scored = _mech_score_named_expr(
        structure_expr,
        source="structure",
        allowed_names=allowed_names,
        derivs=derivs,
        mask=mask,
        yv=yv,
        ystd=ystd,
        state_set=state_set,
        k_unary=k_unary,
    )
    f_rel = None if finder_scored is None else finder_scored.get("rel_rmse")
    s_rel = None if struct_scored is None else struct_scored.get("rel_rmse")
    lstsq = None
    struct_mse, struct_k, struct_aic = None, None, None
    if mode != KEEP_POLY_SCORE_DEFAULT:
        cols = _keep_poly_masked_cols(derivs, allowed_names, mask)
        lstsq = _keep_poly_lstsq_arm(
            finder_expr, allowed_names, cols, yv, ystd
        )
        struct_mse, struct_k, struct_aic = _keep_poly_structure_honest(
            structure_expr, allowed_names, struct_scored
        )
    finder_aic = None if lstsq is None else lstsq.get("aic")
    finder_cmp = f_rel
    factor = float(MECH_SR_STRUCTURE_UNARY_REL_FACTOR)
    if mode == "lstsq_ratio":
        finder_cmp = None if lstsq is None else lstsq.get("rel")
        factor = float(KEEP_POLY_LSTSQ_FACTOR)
    would_adopt = False
    if mode == "lstsq_honest_aic":
        if finder_aic is None:
            keep_poly = True
            reason = "finder_score_failed_keep"
        elif struct_aic is None:
            keep_poly = True
            reason = "structure_score_failed_keep"
        elif float(struct_aic) < float(finder_aic) - float(delta):
            would_adopt = True
            keep_poly = False
            reason = "structure_beats_poly_finder"
        else:
            keep_poly = True
            reason = "kept_poly_finder_beats_structure"
    z0 = None
    margin = None
    zero_floor_evaluated = False
    if would_adopt:
        zero_floor_evaluated = True
        _yv = np.asarray(yv, dtype=np.float64).reshape(-1)
        try:
            _ystd = float(ystd)
        except (TypeError, ValueError):
            _ystd = float("nan")
        if _yv.size and bool(np.isfinite(_ystd)) and _ystd != 0.0:
            z0 = float(np.sqrt(float(np.mean(_yv * _yv))) / _ystd)
            if not bool(np.isfinite(z0)):
                z0 = None
        margin = _unary_zero_floor_margin()
        if _zero_floor_blocks_adopt(s_rel, z0, margin):
            keep_poly = True
            reason = "kept_poly_structure_at_zero_floor"
        else:
            keep_poly = False
            reason = "structure_beats_poly_finder"
    emitted = str(finder_expr) if keep_poly else str(structure_expr)
    return {
        "keep_poly": bool(keep_poly),
        "keep_poly_finder_reason": reason,
        "emitted_expression": emitted,
        "finder_poly_rel_rmse": f_rel,
        "structure_rel_rmse": s_rel,
        "finder_lstsq_rel": None if lstsq is None else lstsq.get("rel"),
        "finder_lstsq_mse": None if lstsq is None else lstsq.get("mse"),
        "finder_honest_k": None if lstsq is None else lstsq.get("honest_k"),
        "finder_aic_h": finder_aic,
        "structure_mse": struct_mse,
        "structure_honest_k": struct_k,
        "structure_aic_h": struct_aic,
        "zero_floor_rel": z0,
        "zero_floor_margin": margin,
        "zero_floor_evaluated": bool(zero_floor_evaluated),
        "keep_poly_score_mode": mode,
        "aic_delta": float(delta) if mode == "lstsq_honest_aic" else None,
        "ratio_factor": float(factor),
    }


RESIDUAL_SR_POST_ADOPT_JOINT_AFFINE_CONT_CHOICES = ("off", "on")
RESIDUAL_SR_POST_ADOPT_JOINT_AFFINE_CONT_ENV = (
    "RESIDUAL_SR_POST_ADOPT_JOINT_AFFINE_CONT"
)

def _residual_sr_post_adopt_joint_affine_cont_on() -> bool:
    import os

    return (
        str(
            os.environ.get(
                RESIDUAL_SR_POST_ADOPT_JOINT_AFFINE_CONT_ENV, "off"
            )
        )
        .strip()
        .lower()
        == "on"
    )


PRE_RESIDUAL_HEAD_RETUNE_ENV = "PRE_RESIDUAL_HEAD_RETUNE"
PRE_RESIDUAL_HEAD_RETUNE_MARGIN_ENV = "PRE_RESIDUAL_HEAD_RETUNE_AIC_MARGIN"
PRE_RESIDUAL_HEAD_RETUNE_STOP_ENV = "PRE_RESIDUAL_HEAD_RETUNE_STOP_AFTER_BASELINE"


def _pre_residual_head_retune_on() -> bool:
    import os

    return (
        str(os.environ.get(PRE_RESIDUAL_HEAD_RETUNE_ENV, "off")).strip().lower()
        == "on"
    )


def _pre_residual_head_retune_margin():
    import os

    raw = str(os.environ.get(PRE_RESIDUAL_HEAD_RETUNE_MARGIN_ENV, "1e-9")).strip()
    try:
        val = float(raw)
    except ValueError:
        return None
    if abs(val - 1e-9) < 1e-18 or abs(val - 2.0) < 1e-12:
        return float(val)
    return None


def _pre_residual_stop_after_baseline() -> bool:
    import os

    return str(os.environ.get(PRE_RESIDUAL_HEAD_RETUNE_STOP_ENV, "")).strip() == "1"


def _write_pre_residual_head_retune_envs(args) -> None:
    import os

    os.environ[PRE_RESIDUAL_HEAD_RETUNE_ENV] = str(
        getattr(args, "pre_residual_head_retune_b", "off") or "off"
    ).strip().lower()
    os.environ[PRE_RESIDUAL_HEAD_RETUNE_MARGIN_ENV] = str(
        getattr(args, "pre_residual_head_retune_aic_margin", "1e-9") or "1e-9"
    ).strip()


def _sympy_is_affine_in_names(node, names: set) -> bool:
    import sympy as sp

    if node is None:
        return False
    try:
        if getattr(node, "is_number", False):
            return True
    except Exception:
        pass
    try:
        if isinstance(node, sp.Symbol):
            return str(node) in names
    except Exception:
        pass
    try:
        if isinstance(node, sp.Add) or isinstance(node, sp.Mul):
            return all(_sympy_is_affine_in_names(a, names) for a in node.args)
    except Exception:
        pass
    return False

def _sympy_func_nest_depth(node) -> int:
    import sympy as sp

    if node is None:
        return 0
    try:
        is_fn = isinstance(node, sp.Function)
    except Exception:
        is_fn = False
    kids = list(getattr(node, "args", ()) or ())
    child_best = 0
    for c in kids:
        child_best = max(child_best, _sympy_func_nest_depth(c))
    if is_fn:
        return 1 + child_best
    return child_best

def _state_names_from_allowed(allowed_names: list) -> set:
    names = set(str(n) for n in (allowed_names or []))
    state_names = set(
        n for n in names if n in ("u", "v", "w") or (len(n) == 1 and n.isalpha())
    )
    return state_names if state_names else names

def _affine_func_ab(atom, allowed_names: list):
    import sympy as sp
    if atom is None:
        return None
    try:
        is_fn = isinstance(atom, sp.Function)
    except Exception:
        is_fn = False
    if not is_fn:
        return None
    if int(_sympy_func_nest_depth(atom)) != 1:
        return None
    args = list(getattr(atom, "args", ()) or ())
    if len(args) != 1:
        return None
    state_names = _state_names_from_allowed(allowed_names)
    arg = args[0]
    if not _sympy_is_affine_in_names(arg, state_names):
        return None
    prefer = ["u", "v", "w"]
    sym = None
    free = list(getattr(arg, "free_symbols", ()) or ())
    by_name = {str(s): s for s in free}
    for pref in prefer:
        if pref in by_name and pref in state_names:
            sym = by_name[pref]
            break
    if sym is None:
        return None
    try:
        arg_e = sp.expand(arg)
        slope = arg_e.coeff(sym)
        if slope is None:
            return None
        a = float(slope)
        b = float(arg_e.subs(sym, 0))
    except Exception:
        return None
    try:
        fname = str(atom.func.__name__)
    except Exception:
        fname = type(atom).__name__
    return (fname, sym, a, b)

def _numpy_unary_fn(fname: str):
    import numpy as _np
    key = str(fname)
    table = {
        "sin": _np.sin,
        "cos": _np.cos,
        "tan": _np.tan,
        "exp": _np.exp,
        "Abs": _np.abs,
        "abs": _np.abs,
        "atan": _np.arctan,
        "arctan": _np.arctan,
        "asin": _np.arcsin,
        "arcsin": _np.arcsin,
        "acos": _np.arccos,
        "arccos": _np.arccos,
        "sinh": _np.sinh,
        "cosh": _np.cosh,
        "tanh": _np.tanh,
        "log": _np.log,
        "ln": _np.log,
        "sqrt": _np.sqrt,
    }
    return table.get(key)

def _post_adopt_joint_affine_cont_refit(
    atoms,
    allowed_names,
    derivs,
    mask,
    yv,
    a_abs_max: float = 8.0,
):
    import numpy as _np
    import sympy as sp

    y = _np.asarray(yv, dtype=_np.float64).reshape(-1)
    if y.size < 8:
        return list(atoms or []), None, {
            "ok": False,
            "skip": "bad_yv",
            "n_func": 0,
            "samples": [],
        }
    state_names = _state_names_from_allowed(allowed_names)
    state_key = None
    for pref in ("u", "v", "w"):
        if pref in state_names and pref in derivs:
            state_key = pref
            break
    if state_key is None or state_key not in derivs:
        return list(atoms or []), None, {
            "ok": False,
            "skip": "no_state_field",
            "n_func": 0,
            "samples": [],
        }
    u = _np.asarray(derivs[state_key], dtype=_np.float64)[mask].reshape(-1)
    if u.size != y.size:
        return list(atoms or []), None, {
            "ok": False,
            "skip": "shape_mismatch",
            "n_func": 0,
            "samples": [],
        }
    func_items = []
    poly_atoms = []
    atom_kind = []
    for atom in atoms or []:
        info = _affine_func_ab(atom, allowed_names)
        if info is None:
            poly_atoms.append(atom)
            atom_kind.append(("poly", atom))
            continue
        fname, sym, a0, b0 = info
        fn = _numpy_unary_fn(fname)
        if fn is None:
            poly_atoms.append(atom)
            atom_kind.append(("poly", atom))
            continue
        idx = len(func_items)
        func_items.append({
            "atom": atom,
            "fname": fname,
            "sym": sym,
            "a0": float(a0),
            "b0": float(b0),
            "head": atom.func,
            "fn": fn,
        })
        atom_kind.append(("func", idx))
    n_func = len(func_items)
    if n_func < 1:
        return list(atoms or []), None, {
            "ok": False,
            "skip": "n_func_lt_2",
            "n_func": int(n_func),
            "samples": [],
        }
    poly_cols = []
    env = [
        _np.asarray(derivs[nm], dtype=_np.float64)[mask]
        for nm in allowed_names
    ]
    for atom in poly_atoms:
        try:
            fn_poly = sp.lambdify(allowed_names, atom, modules=["numpy"])
            arr = _np.asarray(fn_poly(*env), dtype=_np.float64)
            arr = _np.broadcast_to(arr, (y.size,)).astype(_np.float64).reshape(-1)
            if not _np.all(_np.isfinite(arr)) or float(_np.std(arr)) < 1e-15:
                continue
            poly_cols.append(arr)
        except Exception:
            continue

    x0 = []
    bounds = []
    for it in func_items:
        a0 = float(it["a0"])
        b0 = float(it["b0"])
        a_lo = max(-float(a_abs_max), a0 - 4.0)
        a_hi = min(float(a_abs_max), a0 + 4.0)
        if a_lo >= a_hi:
            a_lo, a_hi = -float(a_abs_max), float(a_abs_max)
        b_span = max(2.0, abs(b0) + 1.0)
        x0.extend([a0, b0])
        bounds.append((a_lo, a_hi))
        bounds.append((b0 - b_span, b0 + b_span))
    x0 = _np.asarray(x0, dtype=_np.float64)

    def _mse(params):
        cols = [_np.ones(y.size, dtype=_np.float64)]
        for pc in poly_cols:
            cols.append(pc)
        for i, it in enumerate(func_items):
            aa = float(params[2 * i])
            bb = float(params[2 * i + 1])
            try:
                col = _np.asarray(
                    it["fn"](aa * u + bb), dtype=_np.float64
                ).reshape(-1)
            except Exception:
                return 1e30
            if col.size != y.size:
                return 1e30
            if not _np.all(_np.isfinite(col)):
                return 1e30
            if float(_np.std(col)) < 1e-15:
                return 1e30
            cols.append(col)
        A = _np.column_stack(cols)
        try:
            coef, *_ = _np.linalg.lstsq(A, y, rcond=None)
        except Exception:
            return 1e30
        err = y - A @ coef
        return float(_np.mean(err * err))

    mse0 = float(_mse(x0))
    best_x = _np.asarray(x0, dtype=_np.float64).copy()
    best_mse = mse0
    for i in range(n_func):
        a_lo, a_hi = bounds[2 * i]
        for aa in _np.linspace(a_lo, a_hi, 9):
            trial = best_x.copy()
            trial[2 * i] = float(aa)
            m = float(_mse(trial))
            if m < best_mse:
                best_mse = m
                best_x = trial
    warm_x = _np.asarray(best_x, dtype=_np.float64).copy()
    warm_mse_saved = float(best_mse)
    try:
        from scipy.optimize import minimize

        res = minimize(
            _mse,
            x0=_np.asarray(best_x, dtype=_np.float64),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 80},
        )
        if bool(getattr(res, "success", False)) or _np.isfinite(res.fun):
            if float(res.fun) < best_mse:
                best_mse = float(res.fun)
                best_x = _np.asarray(res.x, dtype=_np.float64)
    except Exception:
        pass
    samples = []
    new_by_func = {}
    for i, it in enumerate(func_items):
        a_hat = float(best_x[2 * i])
        b_hat = float(best_x[2 * i + 1])
        a0 = float(it["a0"])
        b0 = float(it["b0"])
        changed = (abs(a_hat - a0) > 1e-6) or (abs(b_hat - b0) > 1e-6)
        try:
            new_atom = it["head"](a_hat * it["sym"] + b_hat)
        except Exception:
            new_atom = it["atom"]
            changed = False
        new_by_func[i] = new_atom
        samples.append({
            "before": str(it["atom"]),
            "after": str(new_atom),
            "fname": it["fname"],
            "sym": str(it["sym"]),
            "a0": a0,
            "b0": b0,
            "a_hat": a_hat,
            "b_hat": b_hat,
            "warm_a": float(warm_x[2 * i]),
            "warm_mse": float(warm_mse_saved),
            "changed": bool(changed),
        })
    new_atoms = []
    for kind, payload in atom_kind:
        if kind == "poly":
            new_atoms.append(payload)
        else:
            new_atoms.append(new_by_func[int(payload)])
    fit = _joint_lstsq_aic(
        new_atoms, allowed_names, derivs, mask, y
    )
    meta = {
        "ok": bool(fit.get("ok")),
        "skip": None if fit.get("ok") else str(fit.get("reason") or "fit_failed"),
        "n_func": int(n_func),
        "samples": samples,
        "mse0": float(mse0),
        "mse_hat": float(best_mse),
        "rel_rmse": fit.get("rel_rmse") if fit.get("ok") else None,
        "aic": fit.get("aic") if fit.get("ok") else None,
        "expression": fit.get("expression") if fit.get("ok") else None,
    }
    return new_atoms, (fit if fit.get("ok") else None), meta


def _num_b(value):
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


def _apply_pre_residual_head_retune(
    frozen_terms, unary_atoms, allowed_names, derivs, mask, yv
):
    frozen_atoms = [a for _c, a in list(frozen_terms or [])]
    unary_in = list(unary_atoms or [])
    atoms_in = list(frozen_atoms) + list(unary_in)
    margin = _pre_residual_head_retune_margin()
    pre = _joint_lstsq_aic(atoms_in, allowed_names, derivs, mask, yv)
    aic_before = _num_b(pre.get("aic")) if pre.get("ok") else None
    new_atoms, fit, meta = _post_adopt_joint_affine_cont_refit(
        atoms_in,
        list(allowed_names),
        derivs,
        mask,
        yv,
        a_abs_max=8.0,
    )
    meta = dict(meta or {})
    aic_after = None
    if fit is not None and fit.get("ok"):
        aic_after = _num_b(fit.get("aic"))
    chosen = None
    for sample in list(meta.get("samples") or []):
        if str(sample.get("fname")) == "sin" and str(sample.get("sym")) == "u":
            chosen = sample
            break
    a0 = _num_b(None if chosen is None else chosen.get("a0"))
    warm_a = _num_b(None if chosen is None else chosen.get("warm_a"))
    basin_jump = (
        a0 is not None and warm_a is not None and abs(warm_a - a0) > 1e-6
    )
    aic_delta = None
    if aic_before is not None and aic_after is not None:
        aic_delta = float(aic_after) - float(aic_before)
    unary_out = list(unary_in)
    changed = False
    if margin is None:
        skip = "bad_margin"
    elif str(meta.get("skip") or "") == "n_func_lt_2":
        skip = "n_func_lt_2"
    elif (
        fit is None
        or not fit.get("ok")
        or aic_before is None
        or aic_after is None
    ):
        skip = str(meta.get("skip") or "fit_failed")
    elif len(list(new_atoms)) != len(atoms_in):
        skip = "length_mismatch"
    elif float(aic_after) < float(aic_before) - float(margin):
        tail = list(new_atoms)[len(frozen_atoms):]
        if len(tail) != len(unary_in):
            skip = "length_mismatch"
        else:
            unary_out = tail
            changed = True
            skip = None
    else:
        skip = "margin_hold"
    info = {
        "margin": margin,
        "changed": bool(changed),
        "a0": a0,
        "a_hat": _num_b(None if chosen is None else chosen.get("a_hat")),
        "b0": _num_b(None if chosen is None else chosen.get("b0")),
        "b_hat": _num_b(None if chosen is None else chosen.get("b_hat")),
        "warm_a": warm_a,
        "warm_mse": _num_b(None if chosen is None else chosen.get("warm_mse")),
        "mse0": _num_b(meta.get("mse0")),
        "mse_hat": _num_b(meta.get("mse_hat")),
        "aic_before": aic_before,
        "aic_after": aic_after,
        "aic_delta": aic_delta,
        "n_func": meta.get("n_func"),
        "skip": skip,
        "basin_jump": bool(basin_jump),
    }
    return unary_out, info


def _joint_lstsq_aic(atoms, allowed_names, derivs, mask, yv):
    import sympy as sp

    n = int(yv.size)
    cols = {"1": np.ones(n, dtype=np.float64)}
    env = [np.asarray(derivs[nm], dtype=np.float64)[mask] for nm in allowed_names]
    for atom in atoms:
        key = str(atom)
        if key in cols:
            continue
        try:
            fn = sp.lambdify(allowed_names, atom, modules=["numpy"])
            arr = np.asarray(fn(*env), dtype=np.float64)
            arr = np.broadcast_to(arr, (n,)).astype(np.float64).reshape(-1)
            if not np.all(np.isfinite(arr)):
                continue
            if float(np.std(arr)) < 1e-15:
                continue
            cols[key] = arr
        except Exception:
            continue
    active = ["1"] + [k for k in cols if k != "1"]
    if len(active) < 1:
        return {"ok": False, "reason": "no_cols"}
    try:
        coef, mse, aic = _fit_aic_b(cols, active, yv)
        while len(active) > 1:
            best = None
            for i in range(len(active)):
                trial = active[:i] + active[i + 1:]
                _c, _m, _a = _fit_aic_b(cols, trial, yv)
                if _a < aic - 1e-9 and (best is None or _a < best[2]):
                    best = (trial, _c, _m, _a)
            if best is None:
                break
            active = best[0]
            coef = best[1]
            mse = best[2]
            aic = best[3]
    except Exception as exc:
        return {"ok": False, "reason": "fit:" + type(exc).__name__ + ":" + str(exc)}
    pairs = sorted(zip(coef, active), key=lambda zz: -abs(float(zz[0])))
    parts = []
    for c, k in pairs:
        if abs(float(c)) < 1e-12:
            continue
        if k == "1":
            parts.append("%.6g" % float(c))
        else:
            parts.append("%.6g*%s" % (float(c), k))
    _sp = " "
    _pl = "+"
    joined = (_sp + _pl + _sp).join(parts) if parts else "0"
    expr = joined.replace(_pl + _sp + "-", "- " )
    ystd = float(np.std(yv)) or 1.0
    out = {}
    out["ok"] = True
    out["expression"] = expr
    out["aic"] = float(aic)
    out["mse"] = float(mse)
    out["rel_rmse"] = float(np.sqrt(mse)) * (ystd ** -1)
    out["active"] = list(active)
    out["n_terms"] = len([k for k in active if k != "1"])
    return out

def _fit_aic_b(cols: dict, active: list, yv):
    A = np.stack([cols[k] for k in active], axis=1)
    coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
    mse = float(np.mean((yv - A @ coef) ** 2))
    return coef, mse, 2.0 * len(active) + 2.0 * float(np.log(max(mse, 1e-300)))


TRIG_HARMONICS_CHOICES = ("off", "on")
TRIG_HARMONICS_ENV = "TRIG_HARMONICS"

UNARY_CAPTURE_UNGATE_CHOICES = ("off", "on")
UNARY_CAPTURE_UNGATE_ENV = "UNARY_CAPTURE_UNGATE"


def _unary_capture_ungate_on() -> bool:
    import os

    return (
        str(os.environ.get(UNARY_CAPTURE_UNGATE_ENV, "off")).strip().lower()
        == "on"
    )


UNGATE_KEEP_POLY_FINDER_UNLESS_BEATS_CHOICES = ("off", "on")
UNGATE_KEEP_POLY_FINDER_UNLESS_BEATS_ENV = (
    "UNGATE_KEEP_POLY_FINDER_UNLESS_BEATS"
)


def _ungate_keep_poly_finder_unless_beats_on() -> bool:
    import os

    return (
        str(
            os.environ.get(UNGATE_KEEP_POLY_FINDER_UNLESS_BEATS_ENV, "off")
        )
        .strip()
        .lower()
        == "on"
    )


def _n_state_from_u(u) -> int:
    arr = np.asarray(u)
    if int(arr.ndim) == 2:
        return 1


def _sr_final_fn_keys(atom) -> list:
    import sympy as sp

    return [
        _mech_structure_atom_key(fn) for fn in atom.atoms(sp.Function)
    ]


def _sr_final_additive_atoms(text, allowed_names, locals_map) -> list:
    import sympy as sp

    def _log(reason, symbols=None):
        return

    try:
        expr0 = sp.sympify(str(text), locals=locals_map)
        if tsn._guard_site(expr0, "structure_bases", text=str(text)):
            _log("guard_empty")
            return []
        ex = sp.expand(expr0)
    except Exception:
        _log("parse_empty")
        return []
    terms = ex.as_ordered_terms() if getattr(ex, "is_Add", False) else [ex]
    atoms = []
    seen = set()
    allowed_syms = {sp.Symbol(str(name)) for name in allowed_names}
    for term in terms:
        _coeff, atom0 = _mech_split_placeholder_coeff(term)
        if atom0 is None:
            if getattr(term, "is_number", False):
                _log("number")
            else:
                _log("placeholder")
            continue
        spanned = _mech_span_expand_atom(atom0)
        for atom in spanned:
            if atom is None or getattr(atom, "is_number", False):
                _log("number")
                continue
            if _mech_collect_placeholders(atom):
                _log("placeholder")
                continue
            if tsn._guard_site(atom, "structure_bases", text=str(text)):
                _log("guard_empty")
                return []
            atom = sp.expand(atom)
            if getattr(atom, "is_number", False):
                _log("number")
                continue
            frees = set(getattr(atom, "free_symbols", ()) or ())
            if not frees or not frees.issubset(allowed_syms):
                if not frees:
                    symbols = ["<no_free_symbol>"]
                else:
                    symbols = sorted(
                        str(sym) for sym in frees if sym not in allowed_syms
                    )
                _log("free_symbol_outside", symbols)
                continue
            key = _mech_structure_atom_key(atom)
            if key in seen:
                _log("duplicate_key")
                continue
            seen.add(key)
            atoms.append(atom)
    return atoms


def _sr_final_keep_atom(atom, support_map, min_support, finder_poly_keys) -> bool:
    import sympy as sp

    keys = _sr_final_fn_keys(atom)
    if keys and any(int(support_map.get(key, 0)) < int(min_support) for key in keys):
        return False
    if not keys or not getattr(atom, "is_Mul", False):
        return True
    poly_facs = []
    for fac in atom.args:
        if fac.atoms(sp.Function):
            continue
        if getattr(fac, "is_number", False):
            continue
        poly_facs.append(fac)
    if not poly_facs:
        return True
    poly = poly_facs[0] if len(poly_facs) == 1 else sp.Mul(*poly_facs)
    poly = sp.expand(poly)
    return _mech_structure_atom_key(poly) in finder_poly_keys


def _sr_final_cap_atoms(atoms) -> list:
    cap = int(MECH_SR_STRUCTURE_MAX_ATOMS_DEFAULT)
    ranked = sorted(
        [atom for atom in atoms if atom is not None],
        key=_mech_structure_atom_complexity,
    )
    return ranked[:cap]


def _group_plain_lstsq_rel_rmse(atoms, allowed_names, derivs, mask, yv, ystd):
    import numpy as np
    import sympy as sp

    names = [str(name) for name in (allowed_names or []) if name]
    allowed_set = set(names)
    y = np.asarray(yv, dtype=np.float64).reshape(-1)
    try:
        scale = float(ystd)
    except (TypeError, ValueError):
        scale = float("nan")
    if (
        derivs is None
        or mask is None
        or y.size == 0
        or not np.isfinite(scale)
        or scale == 0.0
    ):
        return None
    cols = []
    ranked_atoms = sorted(
        [atom for atom in atoms if atom is not None],
        key=_mech_structure_atom_complexity,
    )
    for atom in ranked_atoms:
        missing = [
            str(sym)
            for sym in getattr(atom, "free_symbols", ())
            if str(sym) not in allowed_set
        ]
        if missing:
            continue
        try:
            fn = sp.lambdify(names, atom, modules=["numpy"])
            arr = np.asarray(
                fn(
                    *[
                        np.asarray(derivs[name], dtype=np.float64)[mask]
                        for name in names
                    ]
                ),
                dtype=np.float64,
            ).reshape(-1)
        except Exception:
            continue
        if arr.shape != y.shape or not np.all(np.isfinite(arr)):
            continue
        cols.append(arr)
    if not cols:
        return None
    matrix = np.stack(cols, axis=1)
    coef, *_rest = np.linalg.lstsq(matrix, y, rcond=None)
    resid = y - matrix @ coef
    mse = float(np.mean(resid * resid))
    if not np.isfinite(mse):
        return None
    return float(np.sqrt(mse)) / scale


def _sr_final_extra_groups(
    records,
    finder_expr,
    allowed_names,
    *,
    feed_mode,
    support,
    base_cap=_SR_FINAL_BASE_CAP_UNSET,
    rank_key="len_complexity",
    derivs=None,
    mask=None,
    yv=None,
    ystd=None,
    stats=None
):
    import sympy as sp

    mode = str(feed_mode or "off").strip().lower()
    if mode == "off" or records is None:
        return None
    if mode not in ("soup", "soup_union_finder", "atom_union_finder"):
        return None
    try:
        min_support = int(support)
    except (TypeError, ValueError):
        min_support = 1
    if min_support < 1:
        min_support = 1
    names = [str(name) for name in (allowed_names or []) if name]
    locals_map = _mech_structure_locals(names)
    per_record = []
    support_map = {}
    logged_rows = []
    for rec in records or []:
        if isinstance(rec, dict):
            text = str(rec.get("expr") or "").strip()
        else:
            text = str(rec or "").strip()
        atoms = (
            _sr_final_additive_atoms(text, names, locals_map) if text else []
        )
        per_record.append(atoms)
        seen_keys = set()
        for atom in atoms:
            for key in _sr_final_fn_keys(atom):
                seen_keys.add(key)
        for key in seen_keys:
            support_map[key] = int(support_map.get(key, 0)) + 1
    finder_poly = []
    finder_poly_keys = set()
    if finder_expr:
        for atom in _sr_final_additive_atoms(
            str(finder_expr), names, locals_map
        ):
            if atom.atoms(sp.Function):
                continue
            key = _mech_structure_atom_key(atom)
            if key in finder_poly_keys:
                continue
            finder_poly_keys.add(key)
            finder_poly.append(atom)
    union = mode in ("soup_union_finder", "atom_union_finder")
    built = []
    census = []
    n_span_empty = 0
    n_duplicate_keys = 0
    n_cap_removed = 0
    reason_keys = (
        "guard_empty",
        "free_symbol_outside",
        "placeholder",
        "number",
        "support",
        "poly_factor",
        "kept_not_unary",
        "parse_empty",
    )
    for index, atoms in enumerate(per_record):
        kept = [
            atom
            for atom in atoms
            if _sr_final_keep_atom(
                atom, support_map, min_support, finder_poly_keys
            )
        ]
        counts = {key: 0 for key in reason_keys}
        outside = []
        collapsed = False
        text = ""
        if not _mech_atoms_have_unary(kept, names):
            continue
        group = list(kept)
        if union:
            seen = {_mech_structure_atom_key(atom) for atom in group}
            for finder_atom in finder_poly:
                key = _mech_structure_atom_key(finder_atom)
                if key in seen:
                    continue
                group.append(finder_atom)
                seen.add(key)
        pre_cap = len(group)
        group = _sr_final_cap_atoms(group)
        if not _mech_atoms_have_unary(group, names):
            continue
        built.append(group)
    groups = {}
    order = []
    for group in built:
        fk = frozenset(_mech_structure_atom_key(atom) for atom in group)
        if fk in groups:
            continue
        groups[fk] = group
        order.append(fk)
    def _size_key(ats):
        return (
            len(ats),
            sum(_mech_structure_atom_complexity(atom)[0] for atom in ats),
        )

    rank = str(rank_key or "len_complexity").strip().lower()
    use_fit = (
        rank == "group_lstsq_rel_rmse"
        and derivs is not None
        and mask is not None
        and yv is not None
    )

    def _sort_key(ats):
        size = _size_key(ats)
        if not use_fit:
            return size
        score = _group_plain_lstsq_rel_rmse(
            ats, names, derivs, mask, yv, ystd
        )
        if score is None:
            return (1, 0.0) + size
        return (0, float(score)) + size

    ranked = sorted((groups[fk] for fk in order), key=_sort_key)
    if mode == "atom_union_finder":
        limit = 1
    elif base_cap is None:
        limit = None
    elif base_cap is _SR_FINAL_BASE_CAP_UNSET:
        limit = int(MECH_SR_STRUCTURE_MAX_BASES_DEFAULT)
    else:
        try:
            limit = int(base_cap)
        except (TypeError, ValueError):
            limit = int(MECH_SR_STRUCTURE_MAX_BASES_DEFAULT)
        if limit < 1:
            limit = int(MECH_SR_STRUCTURE_MAX_BASES_DEFAULT)
    if stats is not None:
        stats["n_groups_built"] = len(ranked)
        stats["rank_key"] = (
            "group_lstsq_rel_rmse" if use_fit else "len_complexity"
        )
        stats["base_cap"] = "none" if limit is None else int(limit)
        if rank == "group_lstsq_rel_rmse" and not use_fit:
            stats["rank_fallback"] = "missing_mask"
    if limit is None:
        kept_groups = list(ranked)
    else:
        kept_groups = list(ranked)[:limit]
    if not kept_groups:
        return None
    return kept_groups


def _feed_holds_finder_unary(has_finder_unary, extra_groups) -> bool:
    return bool(has_finder_unary) and bool(extra_groups)


def _maybe_unary_structure_refit(
    row: dict,
    u,
    x,
    y,
    t,
    *,
    captured: list | None = None,
    pde_name: str = "",
    sr_final_records: list | None = None
) -> None:
    if not _unary_capture_ungate_on():
        row["unary_capture_ungate"] = {"skip": "gate_off", "bound": False}
        return
    t0 = time.perf_counter()
    n_state = _n_state_from_u(u)
    finder_expr = row.get("expression")
    cap = list(captured or [])
    capture_on = True
    log: dict = {
        "n_state": int(n_state),
        "capture_on": bool(capture_on),
        "n_captured": len(cap),
        "bound": False,
        "structure_skipped": None,
        "selected_source": None,
        "bind_reason": None,
    }
    try:
        arr = np.asarray(u)
        is_2d = bool(_n_dim_ge2_from_y(y)) if y is not None else False
        state_names = ["u"]
        u_stack, state_names = _mech_audit_u_stack(arr, state_names)
        if is_2d:
            from reinsympde.multivariable import compute_multivar_derivatives

            derivs = compute_multivar_derivatives(
                u_stack, x, y, t, state_names, is_2d=True, quiet=True
            )
        else:
            derivs = calculate_derivatives_finite_difference(arr, x, y, t, is_2d=False, quiet=True)
        field_key = state_names[0] if state_names[0] in derivs else (
            "u" if "u" in derivs else next(
                k for k, v in derivs.items()
                if isinstance(v, np.ndarray) and not str(k).endswith("t")
            )
        )
        field_shape = np.asarray(derivs[field_key]).shape
        interior = np.ones(field_shape, dtype=bool)
        m = int(SPATIAL_XY_MARGIN)
        if field_shape[0] > 2 * m + 2:
            interior[:m] = False
            interior[-m:] = False
        if is_2d and len(field_shape) >= 2 and field_shape[1] > 2 * m + 2:
            interior[:, :m] = False
            interior[:, -m:] = False
        allowed_names = _mech_audit_allowed_names(derivs, field_shape, is_2d=bool(is_2d))
        feed_mode = _sr_final_feed_mode()
        cap_token = _sr_final_base_cap_token()
        rank_token = _sr_final_rank_token()
        final_texts = []
        if sr_final_records is not None:
            for rec in sr_final_records:
                if isinstance(rec, dict):
                    text = str(rec.get("expr") or "").strip()
                else:
                    text = str(rec or "").strip()
                if text:
                    final_texts.append(text)
        has_final_unary = (
            _mech_captured_has_unary(final_texts, allowed_names)
            if final_texts
            else False
        )
        log["feed_mode"] = feed_mode
        log["n_sr_final"] = (
            0 if sr_final_records is None else len(list(sr_final_records))
        )
        log["sr_final_scope"] = _sr_final_scope()
        log["sr_final_support"] = _sr_final_support()
        log["feed_base_cap"] = cap_token
        log["feed_rank"] = rank_token
        yfull = np.asarray(derivs["ut"], dtype=np.float64)
        q = float(np.quantile(np.abs(yfull[interior]), 0.3))
        mask = interior & (np.abs(yfull) >= q)
        yv = yfull[mask]
        ystd = float(np.std(yv)) if yv.size else 1.0
        log["mask_n"] = int(np.sum(mask))
        log["ystd"] = float(ystd)
        extra = None
        group_stats = {}
        if sr_final_records is not None and feed_mode != "off":
            extra = _sr_final_extra_groups(
                sr_final_records,
                finder_expr,
                allowed_names,
                feed_mode=feed_mode,
                support=_sr_final_support(),
                base_cap=None if cap_token == "none" else 24,
                rank_key=rank_token,
                derivs=derivs,
                mask=mask,
                yv=yv,
                ystd=ystd,
                stats=group_stats,
            )
        if extra:
            extra_flat = [
                atom
                for group in extra
                for atom in (group or [])
                if atom is not None
            ]
            if _mech_atoms_have_unary(extra_flat, allowed_names):
                has_final_unary = True
        log["n_groups_built"] = int(group_stats.get("n_groups_built") or 0)
        log["n_extra_groups"] = 0 if not extra else len(extra)
        if group_stats.get("rank_fallback"):
            log["rank_fallback"] = group_stats.get("rank_fallback")
        has_finder_unary = bool(finder_expr) and _mech_candidate_has_unary(
            {"expression": finder_expr}, allowed_names
        )
        has_cap_unary = _mech_captured_has_unary(cap, allowed_names)
        log["has_finder_unary"] = bool(has_finder_unary)
        log["has_cap_unary"] = bool(has_cap_unary)
        log["has_final_unary"] = bool(has_final_unary)
        harvest_row = {
            "target_key": "ut",
            "expression": finder_expr,
            "harvested_monomials": [],
        }
        refit = _mech_apply_structure_refit(
            harvest_row=harvest_row,
            structure_refit="on",
            structure_score=str(MECH_SR_STRUCTURE_SCORE_DEFAULT),
            k_unary=float(MECH_SR_STRUCTURE_K_UNARY_DEFAULT),
            captured=cap,
            allowed_names=allowed_names,
            derivs=derivs,
            mask=mask,
            yv=yv,
            ystd=ystd,
            tau=float(MECH_MREFIT_TAU),
            state_names=list(state_names),
            pde_name=str(pde_name or row.get("pde_name") or ""),
            target_key="ut",
            structure_captured=None,
            finder_expr=finder_expr,
            extra_atom_groups=extra if extra else None,
        )
        skipped = refit.get("structure_skipped")
        src = refit.get("selected_source")
        log["structure_skipped"] = skipped
        log["selected_source"] = src
        log["budget_stop"] = refit.get("budget_stop")
        log["unary_soups"] = refit.get("unary_soups")
        log["bases_scored"] = refit.get("bases_scored")
        new_expr = refit.get("expression")
        if skipped:
            log["bound"] = False
            log["bind_reason"] = str(skipped)
            log["adopted_reason"] = str(skipped)
        elif src in ("structure", "sr") and new_expr and new_expr != finder_expr:
            keep_poly = False
            gate_on = _ungate_keep_poly_finder_unless_beats_on()
            log["keep_poly_finder_gate"] = bool(gate_on)
            if (
                gate_on
                and (not has_finder_unary)
                and finder_expr
            ):
                dec = _keep_poly_score_decision(
                    finder_expr=finder_expr,
                    structure_expr=new_expr,
                    derivs=derivs,
                    allowed_names=allowed_names,
                    mask=mask,
                    yv=yv,
                    ystd=ystd,
                    state_names=state_names,
                )
                log["keep_poly_finder_factor"] = dec["ratio_factor"]
                log["finder_poly_rel_rmse"] = dec["finder_poly_rel_rmse"]
                log["structure_rel_rmse"] = dec["structure_rel_rmse"]
                keep_poly = bool(dec["keep_poly"])
                log["keep_poly_finder_reason"] = dec["keep_poly_finder_reason"]
                if dec["zero_floor_evaluated"]:
                    log["zero_floor_rel"] = dec["zero_floor_rel"]
                    log["zero_floor_margin"] = dec["zero_floor_margin"]
                if dec["keep_poly_score_mode"] != "printed_ratio":
                    log["finder_lstsq_rel"] = dec["finder_lstsq_rel"]
                    log["finder_aic_h"] = dec["finder_aic_h"]
                    log["structure_aic_h"] = dec["structure_aic_h"]
                    log["keep_poly_score_mode"] = dec["keep_poly_score_mode"]
                    log["aic_delta"] = dec["aic_delta"]
            feed_hold = _feed_holds_finder_unary(has_finder_unary, extra)
            log["feed_hold_finder_unary"] = bool(feed_hold)
            if feed_hold:
                row["finder_expression"] = finder_expr
                log["bound"] = False
                log["bind_reason"] = "kept_finder_unary_feed_held"
                log["adopted_reason"] = "kept_finder_unary_feed_held"
                log["selected_source"] = "finder_unary_kept"
                log["expression"] = finder_expr
            elif keep_poly:
                row["finder_expression"] = finder_expr
                log["bound"] = False
                log["bind_reason"] = str(log.get("keep_poly_finder_reason"))
                log["adopted_reason"] = str(log.get("keep_poly_finder_reason"))
                log["selected_source"] = "finder_poly_kept"
                log["expression"] = finder_expr
            else:
                refined_expr, inner_meta = _mech_refit_inner_constants(
                    new_expr,
                    allowed_names=allowed_names,
                    derivs=derivs,
                    mask=mask,
                    yv=yv,
                    ystd=ystd,
                    tau=float(MECH_MREFIT_TAU),
                    state_names=list(state_names),
                    k_unary=float(MECH_SR_STRUCTURE_K_UNARY_DEFAULT),
                )
                log["inner_refit"] = inner_meta
                if refined_expr:
                    new_expr = refined_expr
                row["finder_expression"] = finder_expr
                row["expression"] = new_expr
                log["bound"] = True
                log["bind_reason"] = "adopted_" + str(src)
                log["adopted_reason"] = "adopted_" + str(src)
                log["expression"] = new_expr
            _maybe_dump_keeppoly(
                derivs=derivs,
                allowed_names=allowed_names,
                mask=mask,
                yv=yv,
                ystd=ystd,
                state_names=state_names,
                finder_expr=finder_expr,
                new_expr=new_expr,
                log=log,
            )
        elif src in ("structure", "sr"):
            log["bound"] = True
            log["bind_reason"] = "bound_same_expr_" + str(src)
            log["adopted_reason"] = "bound_same_expr_" + str(src)
        else:
            log["bound"] = False
            log["bind_reason"] = "kept_harvest_or_none:" + str(src)
            log["adopted_reason"] = "kept_harvest_or_none:" + str(src)
    except Exception as exc:
        log["bound"] = False
        log["bind_reason"] = "error:" + type(exc).__name__ + ":" + str(exc)
        log["adopted_reason"] = "error:" + type(exc).__name__ + ":" + str(exc)
        log.setdefault("has_finder_unary", None)
        log.setdefault("has_cap_unary", None)
    log["wall_s"] = float(time.perf_counter() - t0)
    row["outer_wall_s"] = float(row.get("outer_wall_s") or 0.0) + log["wall_s"]
    row["unary_capture_ungate"] = log
    print(
        "[unary-capture-ungate] n_state=%s has_finder_unary=%s "
        "capture_on=%s n_captured=%s structure_skipped=%s bound=%s "
        "reason=%s wall=%.2fs"
        % (
            log.get("n_state"),
            log.get("has_finder_unary"),
            log.get("capture_on"),
            log.get("n_captured"),
            log.get("structure_skipped"),
            log.get("bound"),
            log.get("bind_reason"),
            log["wall_s"],
        ),
        flush=True,
    )


RESIDUAL_SR_COMPOSE_CHOICES = ("off", "on")
RESIDUAL_SR_COMPOSE_ENV = "RESIDUAL_SR_COMPOSE"
RESIDUAL_COMPOSE_MSE_ADOPT_CHOICES = ("off", "on")
RESIDUAL_COMPOSE_MSE_ADOPT_ENV = "RESIDUAL_COMPOSE_MSE_ADOPT"
RESIDUAL_SHALLOW_FUNC_BIAS_CHOICES = ("off", "on")
RESIDUAL_SHALLOW_FUNC_BIAS_ENV = "RESIDUAL_SHALLOW_FUNC_BIAS"
RESIDUAL_SHALLOW_ATOM_FILTER_CHOICES = ("off", "on")
RESIDUAL_SHALLOW_ATOM_FILTER_ENV = "RESIDUAL_SHALLOW_ATOM_FILTER"
RESIDUAL_ADDITIVE_JOINT_CHOICES = ("off", "on")
RESIDUAL_ADDITIVE_JOINT_ENV = "RESIDUAL_ADDITIVE_JOINT"
RESIDUAL_FORWARD_GREEDY_AIC_CHOICES = ("off", "on")
RESIDUAL_FORWARD_GREEDY_AIC_ENV = "RESIDUAL_FORWARD_GREEDY_AIC"
RESIDUAL_COMPLEMENTARY_PEEL_CHOICES = ("off", "on")
RESIDUAL_COMPLEMENTARY_PEEL_ENV = "RESIDUAL_COMPLEMENTARY_PEEL"
RESIDUAL_UNARY_REBUILD_GREEDY_CHOICES = ("off", "on")
RESIDUAL_UNARY_REBUILD_GREEDY_ENV = "RESIDUAL_UNARY_REBUILD_GREEDY"
RESIDUAL_AFFINE_ARG_DIVERSITY_CHOICES = ("off", "on")
RESIDUAL_AFFINE_ARG_DIVERSITY_ENV = "RESIDUAL_AFFINE_ARG_DIVERSITY"
RESIDUAL_AFFINE_ARG_MARGIN_DEFAULT = 0.35
RESIDUAL_AFFINE_ARG_MARGIN_ENV = "RESIDUAL_AFFINE_ARG_MARGIN"
RESIDUAL_AFFINE_CONT_REFIT_CHOICES = ("off", "on")
RESIDUAL_AFFINE_CONT_REFIT_ENV = "RESIDUAL_AFFINE_CONT_REFIT"
RESIDUAL_JOINT_TWO_FUNC_REFIT_CHOICES = ("off", "on")
RESIDUAL_JOINT_TWO_FUNC_REFIT_ENV = "RESIDUAL_JOINT_TWO_FUNC_REFIT"
RESIDUAL_JOINT_TWO_FUNC_ANCHOR_FINDER_CHOICES = ("off", "on")
RESIDUAL_JOINT_TWO_FUNC_ANCHOR_FINDER_ENV = "RESIDUAL_JOINT_TWO_FUNC_ANCHOR_FINDER"
RESIDUAL_JOINT_SIMPLE_AFFINE_STARTS_CHOICES = ("off", "on")
RESIDUAL_JOINT_SIMPLE_AFFINE_STARTS_ENV = "RESIDUAL_JOINT_SIMPLE_AFFINE_STARTS"
RESIDUAL_JOINT_GRID_LOCKED_AFFINE_CHOICES = ("off", "on")
RESIDUAL_JOINT_GRID_LOCKED_AFFINE_ENV = "RESIDUAL_JOINT_GRID_LOCKED_AFFINE"
RESIDUAL_JOINT_CANONICALIZE_CHOICES = ("off", "on")
RESIDUAL_JOINT_CANONICALIZE_ENV = "RESIDUAL_JOINT_CANONICALIZE"
RESIDUAL_SR_SECOND_ROUND_DIVERSITY_BOOST_CHOICES = ("off", "on")
RESIDUAL_SR_SECOND_ROUND_DIVERSITY_BOOST_ENV = "RESIDUAL_SR_SECOND_ROUND_DIVERSITY_BOOST"
RESIDUAL_SR_SECOND_ROUND_REBUILD_GREEDY_CHOICES = ("off", "on")
RESIDUAL_SR_SECOND_ROUND_REBUILD_GREEDY_ENV = "RESIDUAL_SR_SECOND_ROUND_REBUILD_GREEDY"
RESIDUAL_SR_SECOND_ROUND_COMP_PEEL_CHOICES = ("off", "on")
RESIDUAL_SR_SECOND_ROUND_COMP_PEEL_ENV = "RESIDUAL_SR_SECOND_ROUND_COMP_PEEL"
RESIDUAL_SR_SECOND_ROUND_COMP_PEEL_AFFINE_REFIT_CHOICES = ("off", "on")
RESIDUAL_SR_SECOND_ROUND_COMP_PEEL_AFFINE_REFIT_ENV = (
    "RESIDUAL_SR_SECOND_ROUND_COMP_PEEL_AFFINE_REFIT"
)
RESIDUAL_SR_POST_ADOPT_JOINT_AFFINE_CONT_CHOICES = ("off", "on")
RESIDUAL_SR_POST_ADOPT_JOINT_AFFINE_CONT_ENV = (
    "RESIDUAL_SR_POST_ADOPT_JOINT_AFFINE_CONT"
)
RESIDUAL_ENERGY_FRAC = 0.05
RESIDUAL_SR_N_POINTS = 800
RESIDUAL_SR_TIMEOUT_S = 120.0
RESIDUAL_SR_BEAM_SIZE = 4
RESIDUAL_SR_DIVERSITY_BOOST_ROUNDS = 2
RESIDUAL_SR_DIVERSITY_BOOST_POOL = 8


def _residual_sr_compose_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_SR_COMPOSE_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_sr_second_round_diversity_boost_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_SR_SECOND_ROUND_DIVERSITY_BOOST_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_sr_second_round_rebuild_greedy_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_SR_SECOND_ROUND_REBUILD_GREEDY_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_sr_second_round_comp_peel_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_SR_SECOND_ROUND_COMP_PEEL_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_sr_second_round_comp_peel_affine_refit_on() -> bool:
    import os

    return (
        str(
            os.environ.get(
                RESIDUAL_SR_SECOND_ROUND_COMP_PEEL_AFFINE_REFIT_ENV, "off"
            )
        )
        .strip()
        .lower()
        == "on"
    )


def _residual_compose_mse_adopt_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_COMPOSE_MSE_ADOPT_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_shallow_func_bias_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_SHALLOW_FUNC_BIAS_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_shallow_atom_filter_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_SHALLOW_ATOM_FILTER_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_additive_joint_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_ADDITIVE_JOINT_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_forward_greedy_aic_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_FORWARD_GREEDY_AIC_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_complementary_peel_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_COMPLEMENTARY_PEEL_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_unary_rebuild_greedy_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_UNARY_REBUILD_GREEDY_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_affine_arg_diversity_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_AFFINE_ARG_DIVERSITY_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_affine_arg_margin() -> float:
    import os

    raw = str(os.environ.get(RESIDUAL_AFFINE_ARG_MARGIN_ENV, "")).strip()
    if not raw:
        return float(RESIDUAL_AFFINE_ARG_MARGIN_DEFAULT)


def _residual_affine_cont_refit_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_AFFINE_CONT_REFIT_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_joint_two_func_refit_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_JOINT_TWO_FUNC_REFIT_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_joint_two_func_anchor_finder_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_JOINT_TWO_FUNC_ANCHOR_FINDER_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_joint_simple_affine_starts_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_JOINT_SIMPLE_AFFINE_STARTS_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_joint_grid_locked_affine_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_JOINT_GRID_LOCKED_AFFINE_ENV, "off")).strip().lower()
        == "on"
    )


def _residual_joint_canonicalize_on() -> bool:
    import os

    return (
        str(os.environ.get(RESIDUAL_JOINT_CANONICALIZE_ENV, "off")).strip().lower()
        == "on"
    )


def _partition_frozen_vs_unary(expr_s, allowed_names: list):
    import sympy as sp

    if not expr_s:
        return [], [], 0.0
    loc = _mech_structure_locals(list(allowed_names))
    try:
        ex = sp.expand(sp.sympify(str(expr_s).split("=", 1)[-1].strip(), locals=loc))
    except Exception:
        return [], [], 0.0
    frozen, unary = [], []
    const_c = 0.0
    for term in sp.Add.make_args(ex):
        c, atom = term.as_coeff_Mul()
        try:
            cf = float(c)
        except Exception:
            cf = 1.0
            atom = term
        if getattr(term, "is_number", False) or atom.is_number:
            try:
                const_c += float(term)
            except Exception:
                pass
            continue
        try:
            has_fn = bool(atom.atoms(sp.Function))
        except Exception:
            has_fn = False
        if has_fn:
            unary.append(atom)
        else:
            frozen.append((cf, atom))
    return frozen, unary, float(const_c)


def _eval_frozen_on_mask(frozen_terms, const_c, allowed_names, derivs, mask):
    import sympy as sp

    n = int(np.count_nonzero(mask))
    y = np.full(n, float(const_c), dtype=np.float64)
    if not frozen_terms:
        return y
    env = [np.asarray(derivs[nm], dtype=np.float64)[mask] for nm in allowed_names]
    for cf, atom in frozen_terms:
        try:
            fn = sp.lambdify(allowed_names, atom, modules=["numpy"])
            arr = np.asarray(fn(*env), dtype=np.float64)
            arr = np.broadcast_to(arr, (n,)).astype(np.float64).reshape(-1)
            if not np.all(np.isfinite(arr)):
                continue
            y = y + float(cf) * arr
        except Exception:
            continue
    return y


def _atoms_from_expr_strings(expr_list, allowed_names: list) -> list:
    import sympy as sp

    loc = _mech_structure_locals(list(allowed_names))
    loc.update({
        "arctan": sp.atan,
        "atan": sp.atan,
        "arcsin": sp.asin,
        "arccos": sp.acos,
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "tanh": sp.tanh,
        "log": sp.log,
        "ln": sp.log,
        "sqrt": sp.sqrt,
        "pow": sp.Pow,
        "pi": sp.pi,
    })
    out, seen = [], set()
    for s in expr_list or []:
        if not s:
            continue
        rhs = str(s).split("=", 1)[-1].strip()
        loc["inv"] = lambda a: a ** (-1)
        try:
            ex = sp.expand(sp.sympify(rhs, locals=loc))
        except Exception:
            continue
        if not getattr(ex, "is_number", False):
            key0 = _mech_structure_atom_key(ex)
            if key0 not in seen:
                seen.add(key0)
                out.append(ex)
        for term in sp.Add.make_args(ex):
            _c, atom = term.as_coeff_Mul()
            if atom.is_number:
                continue
            key = _mech_structure_atom_key(atom)
            if key in seen:
                continue
            seen.add(key)
            out.append(atom)
    return out

def _build_sr_xy(derivs, allowed_names, mask, residual, n_points: int):
    y_vec = np.asarray(residual, dtype=np.float64).reshape(-1)
    cols = []
    for name in allowed_names:
        arr = np.asarray(derivs[name], dtype=np.float64)[mask].reshape(-1)
        cols.append(arr)
    if not cols:
        return None, None
    X_full = np.stack(cols, axis=1)
    n = int(X_full.shape[0])
    if n <= 0 or y_vec.size != n:
        return None, None
    rng = np.random.RandomState(0)
    take = min(int(n_points), n)
    if take < n:
        sel = rng.choice(n, size=take, replace=False)
        return X_full[sel], y_vec[sel]
    return X_full, y_vec


def _load_sr_estimator(model_path: str = "model.pt"):
    import torch
    import symbolicregression

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError("model.pt not found for residual SR")
    if torch.cuda.is_available():
        model = torch.load(str(path))
        model = model.cuda()
    est = symbolicregression.model.SymbolicTransformerRegressor(
        model=model,
        max_input_points=100,
        n_trees_to_refine=0,
        rescale=False,
    )
    try:
        if hasattr(est, "model") and hasattr(est.model, "max_generated_output_len"):
            est.model.max_generated_output_len = 100
    except Exception:
        pass
    return est


def _soft_diversity_boost_skeletons(est, unary_atoms, term_names: list) -> list:
    skels = []
    for atom in unary_atoms or []:
        try:
            sk = tsn._skeleton_str_from_simplified_expr(est, str(atom), term_names)
        except Exception:
            sk = None
        if sk and sk not in skels:
            skels.append(sk)
    return skels


def _atom_is_admitted_shallow(atom, allowed_names: list) -> bool:
    import sympy as sp

    names = set(str(n) for n in (allowed_names or []))
    state_names = set(
        n for n in names if n in ("u", "v", "w") or (len(n) == 1 and n.isalpha())
    )
    if not state_names:
        state_names = names
    try:
        nest = int(_sympy_func_nest_depth(atom))
    except Exception:
        nest = 99
    if nest == 0:
        return True
    try:
        is_fn = isinstance(atom, sp.Function)
    except Exception:
        is_fn = False
    if not is_fn:
        return False
    if nest != 1:
        return False
    args = list(getattr(atom, "args", ()) or ())
    if len(args) != 1:
        return False
    try:
        return bool(
            _sympy_is_affine_in_names(args[0], state_names)
            and _sympy_func_nest_depth(args[0]) == 0
        )
    except Exception:
        return False


def _affine_state_slope(atom, allowed_names: list):
    import sympy as sp
    if atom is None:
        return None
    try:
        is_fn = isinstance(atom, sp.Function)
    except Exception:
        is_fn = False
    if not is_fn:
        return None
    if int(_sympy_func_nest_depth(atom)) != 1:
        return None
    args = list(getattr(atom, "args", ()) or ())
    if len(args) != 1:
        return None
    state_names = _state_names_from_allowed(allowed_names)
    arg = args[0]
    if not _sympy_is_affine_in_names(arg, state_names):
        return None
    prefer = ["u", "v", "w"]
    sym = None
    free = list(getattr(arg, "free_symbols", ()) or ())
    by_name = {str(s): s for s in free}
    for pref in prefer:
        if pref in by_name and pref in state_names:
            sym = by_name[pref]
            break
    if sym is None:
        return None
    try:
        slope = sp.expand(arg).coeff(sym)
        if slope is None:
            return None
        if getattr(slope, "is_number", False) or slope.free_symbols == set():
            return float(slope)
    except Exception:
        return None
    return None


def _affine_slope_is_near(slope, refs, margin: float, eps: float = 1e-8) -> bool:
    if slope is None:
        return False
    try:
        a = float(slope)
    except Exception:
        return False
    m = float(margin)
    for r in refs or []:
        try:
            ae = float(r)
        except Exception:
            continue
        ae_abs = abs(ae)
        a_abs = abs(a)
        if ae_abs < eps and a_abs < eps:
            return True
        ratio = a_abs * (ae_abs ** -1)
        if abs(ratio - 1.0) < m:
            return True
    return False


def _collect_affine_state_slopes(atoms, allowed_names: list) -> list:
    out = []
    for a in atoms or []:
        s = _affine_state_slope(a, allowed_names)
        if s is None:
            continue
        out.append(float(s))
    return out


def _affine_cont_refit_one_atom(
    atom, allowed_names, state_vec, resid, a_abs_max: float = 8.0
):
    import numpy as _np
    import sympy as sp
    info = _affine_func_ab(atom, allowed_names)
    if info is None:
        return atom, None
    fname, sym, a0, b0 = info
    fn = _numpy_unary_fn(fname)
    if fn is None:
        return atom, {"skip": "no_numpy_fn", "fname": fname}
    u = _np.asarray(state_vec, dtype=_np.float64).reshape(-1)
    y = _np.asarray(resid, dtype=_np.float64).reshape(-1)
    if u.size != y.size or u.size < 8:
        return atom, {"skip": "bad_shapes"}
    a0 = float(a0)
    b0 = float(b0)
    a_lo = max(-float(a_abs_max), a0 - 4.0)
    a_hi = min(float(a_abs_max), a0 + 4.0)
    if a_lo >= a_hi:
        a_lo, a_hi = -float(a_abs_max), float(a_abs_max)
    b_span = max(2.0, abs(b0) + 1.0)
    b_lo, b_hi = b0 - b_span, b0 + b_span

    def _mse(ab):
        aa, bb = float(ab[0]), float(ab[1])
        try:
            col = _np.asarray(fn(aa * u + bb), dtype=_np.float64).reshape(-1)
        except Exception:
            return 1e30
        if not _np.all(_np.isfinite(col)):
            return 1e30
        sd = float(_np.std(col))
        if sd < 1e-15:
            return 1e30
        denom = float(_np.dot(col, col))
        if denom < 1e-30:
            return 1e30
        c = float(_np.dot(col, y)) * (denom ** -1)
        err = y - c * col
        return float(_np.mean(err * err))

    mse0 = _mse((a0, b0))
    best_ab = (a0, b0)
    best_mse = mse0
    for aa in _np.linspace(a_lo, a_hi, 17):
        for bb in _np.linspace(b_lo, b_hi, 9):
            m = _mse((aa, bb))
            if m < best_mse:
                best_mse = m
                best_ab = (float(aa), float(bb))
    try:
        from scipy.optimize import minimize
        res = minimize(
            _mse,
            x0=_np.asarray(best_ab, dtype=_np.float64),
            method="L-BFGS-B",
            bounds=[(a_lo, a_hi), (b_lo, b_hi)],
            options={"maxiter": 40},
        )
        if bool(getattr(res, "success", False)) or _np.isfinite(res.fun):
            if float(res.fun) < best_mse:
                best_mse = float(res.fun)
                best_ab = (float(res.x[0]), float(res.x[1]))
    except Exception:
        pass
    a_hat, b_hat = best_ab
    changed = (abs(a_hat - a0) > 1e-6) or (abs(b_hat - b0) > 1e-6)
    meta = {
        "fname": fname,
        "a0": a0,
        "b0": b0,
        "a_hat": a_hat,
        "b_hat": b_hat,
        "mse0": mse0,
        "mse_hat": best_mse,
        "changed": bool(changed),
    }
    if not changed:
        return atom, meta
    try:
        head = atom.func
        new_atom = head(a_hat * sym + b_hat)
    except Exception:
        return atom, dict(meta, skip="rebuild_failed")
    return new_atom, meta

def _affine_cont_refit_atoms(
    atoms,
    allowed_names,
    derivs,
    mask,
    resid,
    a_abs_max: float = 8.0,
):
    import numpy as _np
    state_names = _state_names_from_allowed(allowed_names)
    state_key = None
    for pref in ("u", "v", "w"):
        if pref in state_names and pref in derivs:
            state_key = pref
            break
    if state_key is None or state_key not in derivs:
        return list(atoms or []), {
            "n_refit": 0,
            "skip": "no_state_field",
            "samples": [],
            "pairs": [],
        }
    state_vec = _np.asarray(derivs[state_key], dtype=_np.float64)[mask].reshape(-1)
    y = _np.asarray(resid, dtype=_np.float64).reshape(-1)
    out = []
    seen = set()
    samples = []
    pairs = []
    n_refit = 0
    n_tried = 0
    for atom in atoms or []:
        info = _affine_func_ab(atom, allowed_names)
        n_tried += 1
        new_atom, meta = _affine_cont_refit_one_atom(
            atom, allowed_names, state_vec, y, a_abs_max=float(a_abs_max)
        )
        if meta and meta.get("changed"):
            n_refit += 1
            _rec = {
                "before": str(atom),
                "after": str(new_atom),
                "a0": meta.get("a0"),
                "a_hat": meta.get("a_hat"),
                "b0": meta.get("b0"),
                "b_hat": meta.get("b_hat"),
                "fname": meta.get("fname"),
            }
            pairs.append(_rec)
            if len(samples) < 8:
                samples.append(_rec)
        try:
            key = _mech_structure_atom_key(new_atom)
        except Exception:
            key = str(new_atom)
        if key in seen:
            continue
        seen.add(key)
        out.append(new_atom)
    return out, {
        "n_refit": int(n_refit),
        "n_tried": int(n_tried),
        "samples": samples,
        "pairs": pairs,
        "skip": None,
    }


def _post_adopt_joint_affine_cont_refit_b(
    atoms,
    allowed_names,
    derivs,
    mask,
    yv,
    a_abs_max: float = 8.0,
):
    import numpy as _np
    import sympy as sp

    y = _np.asarray(yv, dtype=_np.float64).reshape(-1)
    if y.size < 8:
        return list(atoms or []), None, {
            "ok": False,
            "skip": "bad_yv",
            "n_func": 0,
            "samples": [],
        }
    state_names = _state_names_from_allowed(allowed_names)
    state_key = None
    for pref in ("u", "v", "w"):
        if pref in state_names and pref in derivs:
            state_key = pref
            break
    if state_key is None or state_key not in derivs:
        return list(atoms or []), None, {
            "ok": False,
            "skip": "no_state_field",
            "n_func": 0,
            "samples": [],
        }
    u = _np.asarray(derivs[state_key], dtype=_np.float64)[mask].reshape(-1)
    if u.size != y.size:
        return list(atoms or []), None, {
            "ok": False,
            "skip": "shape_mismatch",
            "n_func": 0,
            "samples": [],
        }
    func_items = []
    poly_atoms = []
    atom_kind = []
    for atom in atoms or []:
        info = _affine_func_ab(atom, allowed_names)
        if info is None:
            poly_atoms.append(atom)
            atom_kind.append(("poly", atom))
            continue
        fname, sym, a0, b0 = info
        fn = _numpy_unary_fn(fname)
        if fn is None:
            poly_atoms.append(atom)
            atom_kind.append(("poly", atom))
            continue
        idx = len(func_items)
        func_items.append({
            "atom": atom,
            "fname": fname,
            "sym": sym,
            "a0": float(a0),
            "b0": float(b0),
            "head": atom.func,
            "fn": fn,
        })
        atom_kind.append(("func", idx))
    n_func = len(func_items)
    if n_func < 2:
        return list(atoms or []), None, {
            "ok": False,
            "skip": "n_func_lt_2",
            "n_func": int(n_func),
            "samples": [],
        }
    poly_cols = []
    env = [
        _np.asarray(derivs[nm], dtype=_np.float64)[mask]
        for nm in allowed_names
    ]
    for atom in poly_atoms:
        try:
            fn_poly = sp.lambdify(allowed_names, atom, modules=["numpy"])
            arr = _np.asarray(fn_poly(*env), dtype=_np.float64)
            arr = _np.broadcast_to(arr, (y.size,)).astype(_np.float64).reshape(-1)
            if not _np.all(_np.isfinite(arr)) or float(_np.std(arr)) < 1e-15:
                continue
            poly_cols.append(arr)
        except Exception:
            continue

    x0 = []
    bounds = []
    for it in func_items:
        a0 = float(it["a0"])
        b0 = float(it["b0"])
        a_lo = max(-float(a_abs_max), a0 - 4.0)
        a_hi = min(float(a_abs_max), a0 + 4.0)
        if a_lo >= a_hi:
            a_lo, a_hi = -float(a_abs_max), float(a_abs_max)
        b_span = max(2.0, abs(b0) + 1.0)
        x0.extend([a0, b0])
        bounds.append((a_lo, a_hi))
        bounds.append((b0 - b_span, b0 + b_span))
    x0 = _np.asarray(x0, dtype=_np.float64)

    def _mse(params):
        cols = [_np.ones(y.size, dtype=_np.float64)]
        for pc in poly_cols:
            cols.append(pc)
        for i, it in enumerate(func_items):
            aa = float(params[2 * i])
            bb = float(params[2 * i + 1])
            try:
                col = _np.asarray(
                    it["fn"](aa * u + bb), dtype=_np.float64
                ).reshape(-1)
            except Exception:
                return 1e30
            if col.size != y.size:
                return 1e30
            if not _np.all(_np.isfinite(col)):
                return 1e30
            if float(_np.std(col)) < 1e-15:
                return 1e30
            cols.append(col)
        A = _np.column_stack(cols)
        try:
            coef, *_ = _np.linalg.lstsq(A, y, rcond=None)
        except Exception:
            return 1e30
        err = y - A @ coef
        return float(_np.mean(err * err))

    mse0 = float(_mse(x0))
    best_x = _np.asarray(x0, dtype=_np.float64).copy()
    best_mse = mse0
    for i in range(n_func):
        a_lo, a_hi = bounds[2 * i]
        for aa in _np.linspace(a_lo, a_hi, 9):
            trial = best_x.copy()
            trial[2 * i] = float(aa)
            m = float(_mse(trial))
            if m < best_mse:
                best_mse = m
                best_x = trial
    try:
        from scipy.optimize import minimize

        res = minimize(
            _mse,
            x0=_np.asarray(best_x, dtype=_np.float64),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 80},
        )
        if bool(getattr(res, "success", False)) or _np.isfinite(res.fun):
            if float(res.fun) < best_mse:
                best_mse = float(res.fun)
                best_x = _np.asarray(res.x, dtype=_np.float64)
    except Exception:
        pass
    samples = []
    new_by_func = {}
    for i, it in enumerate(func_items):
        a_hat = float(best_x[2 * i])
        b_hat = float(best_x[2 * i + 1])
        a0 = float(it["a0"])
        b0 = float(it["b0"])
        changed = (abs(a_hat - a0) > 1e-6) or (abs(b_hat - b0) > 1e-6)
        try:
            new_atom = it["head"](a_hat * it["sym"] + b_hat)
        except Exception:
            new_atom = it["atom"]
            changed = False
        new_by_func[i] = new_atom
        samples.append({
            "before": str(it["atom"]),
            "after": str(new_atom),
            "fname": it["fname"],
            "a0": a0,
            "b0": b0,
            "a_hat": a_hat,
            "b_hat": b_hat,
            "changed": bool(changed),
        })
    new_atoms = []
    for kind, payload in atom_kind:
        if kind == "poly":
            new_atoms.append(payload)
        else:
            new_atoms.append(new_by_func[int(payload)])
    fit = _joint_lstsq_aic(
        new_atoms, allowed_names, derivs, mask, y
    )
    meta = {
        "ok": bool(fit.get("ok")),
        "skip": None if fit.get("ok") else str(fit.get("reason") or "fit_failed"),
        "n_func": int(n_func),
        "samples": samples,
        "mse0": float(mse0),
        "mse_hat": float(best_mse),
        "rel_rmse": fit.get("rel_rmse") if fit.get("ok") else None,
        "aic": fit.get("aic") if fit.get("ok") else None,
        "expression": fit.get("expression") if fit.get("ok") else None,
    }
    return new_atoms, (fit if fit.get("ok") else None), meta


def _collect_residual_diversity_boost_skels(
    est, unary_atoms, allowed_names: list, *, captured: list | None = None
) -> list:
    skels = _soft_diversity_boost_skeletons(est, list(unary_atoms or []), list(allowed_names))
    try:
        for sk in list(_FFD_STATE.get("skels") or []):
            if sk and sk not in skels:
                skels.append(sk)
    except Exception:
        pass
    for cand in list(captured or []):
        try:
            if isinstance(cand, dict):
                es = cand.get("expression") or cand.get("expr") or ""
            else:
                es = str(cand)
        except Exception:
            continue
        if not es:
            continue
        try:
            _f, uatoms, _c = _partition_frozen_vs_unary(es, list(allowed_names))
        except Exception:
            uatoms = []
        if not uatoms:
            continue
        try:
            extra = _soft_diversity_boost_skeletons(est, list(uatoms), list(allowed_names))
        except Exception:
            extra = []
        for sk in extra or []:
            if sk and sk not in skels:
                skels.append(sk)
    return skels


def _run_residual_freeform_sr(
    X, y, term_names: list, diversity_boost_skels: list | None = None
) -> dict:
    out = {
        "ok": False,
        "expressions": [],
        "n_trees": 0,
        "skip": None,
        "diversity_boost_skels": list(diversity_boost_skels or []),
    }
    if X is None or y is None or X.size == 0:
        out["skip"] = "empty_xy"
        return out
    try:
        est = _load_sr_estimator()
    except Exception as exc:
        out["skip"] = "load:" + type(exc).__name__ + ":" + str(exc)
        return out
    skels = list(diversity_boost_skels or [])
    try:
        fit_kw = dict(
            timeout_seconds=float(RESIDUAL_SR_TIMEOUT_S),
            quiet=True,
            batch_mode=True,
            sr_beam_type="diversity_boost_restart",
            sr_beam_size=int(RESIDUAL_SR_BEAM_SIZE),
            sr_diversity_boost_rounds=int(RESIDUAL_SR_DIVERSITY_BOOST_ROUNDS),
            sr_diversity_boost_pool_target=int(RESIDUAL_SR_DIVERSITY_BOOST_POOL),
            sr_diversity_boost_stagnation_exit_patience=3,
            sr_max_generated_len=100,
        )
        if skels:
            fit_kw["sr_diversity_boost_initial_skeletons"] = list(skels)
        _held = bool(_FFD_STATE.get("hold_inject"))
        _FFD_STATE["hold_inject"] = True
        try:
            tsn.safe_symbolic_regression_fit(est, [X], [y], **fit_kw)
        finally:
            _FFD_STATE["hold_inject"] = _held
    except Exception as exc:
        out["skip"] = "fit:" + type(exc).__name__ + ":" + str(exc)
        return out
    exprs = []
    try:
        trees = est.retrieve_tree(
            refinement_type=None, dataset_idx=0, all_trees=True, with_infos=True
        )
    except Exception as exc:
        out["skip"] = "retrieve:" + type(exc).__name__ + ":" + str(exc)
        return out
    if not trees:
        out["skip"] = "no_trees"
        return out
    infos = trees if isinstance(trees, list) else [trees]
    for info in infos:
        try:
            tree = info.get("predicted_tree") if isinstance(info, dict) else info
        except Exception:
            tree = info
        if tree is None:
            continue
        try:
            infix = str(tree.infix())
        except Exception:
            continue
        _slash = chr(47)
        for _op, _rop in (
            ("add", "+"),
            ("mul", "*"),
            ("sub", "-"),
            ("pow", "**"),
            ("inv", "1" + _slash),
            ("div", _slash),
        ):
            infix = infix.replace(_op, _rop)
        mapped, unresolved = tsn._replace_placeholder_features(
            infix, term_names, norm_params=None
        )
        if unresolved:
            continue
        if mapped and mapped not in exprs:
            exprs.append(mapped)
    out["expressions"] = exprs
    out["n_trees"] = len(infos)
    out["ok"] = bool(exprs)
    if not exprs:
        out["skip"] = "no_mapped_expr"
    out["diversity_boost_skels"] = list(skels)
    return out


def _lstsq_predict_on_mask(atoms, allowed_names, derivs, mask, yv):
    import sympy as sp

    n = int(np.asarray(yv).size)
    cols = {"1": np.ones(n, dtype=np.float64)}
    env = [np.asarray(derivs[nm], dtype=np.float64)[mask] for nm in allowed_names]
    for atom in atoms or []:
        key = str(atom)
        if key in cols:
            continue
        try:
            fn = sp.lambdify(allowed_names, atom, modules=["numpy"])
            arr = np.asarray(fn(*env), dtype=np.float64)
            arr = np.broadcast_to(arr, (n,)).astype(np.float64).reshape(-1)
            if not np.all(np.isfinite(arr)):
                continue
            if float(np.std(arr)) < 1e-15:
                continue
            cols[key] = arr
        except Exception:
            continue
    active = ["1"] + [k for k in cols if k != "1"]
    if len(active) < 1:
        return np.zeros(n, dtype=np.float64)
    coef, _mse, _aic = _fit_aic_b(cols, active, yv)
    A = np.stack([cols[k] for k in active], axis=1)
    return (A @ coef).astype(np.float64).reshape(-1)


def _forward_greedy_additive_aic(
    frozen_atoms, unary_atoms, residual_atoms, allowed_names, derivs, mask, yv, max_adds=None
):
    active = []
    active_keys = set()
    for a in list(frozen_atoms or []) + list(unary_atoms or []):
        try:
            key = _mech_structure_atom_key(a)
        except Exception:
            key = str(a)
        if key in active_keys:
            continue
        active_keys.add(key)
        active.append(a)
    remaining = []
    rem_keys = set()
    for a in list(residual_atoms or []):
        try:
            key = _mech_structure_atom_key(a)
        except Exception:
            key = str(a)
        if key in active_keys or key in rem_keys:
            continue
        rem_keys.add(key)
        remaining.append(a)

    base_fit = _joint_lstsq_aic(active, allowed_names, derivs, mask, yv)
    if not base_fit.get("ok"):
        return {
            "ok": False,
            "reason": "baseline_" + str(base_fit.get("reason")),
            "joint_atoms": list(active),
            "n_greedy_adds": 0,
            "greedy_added_strs": [],
            "fit": base_fit,
            "start_aic": None,
        }
    cur_aic = float(base_fit["aic"])
    added = []
    _cap = None if max_adds is None else int(max_adds)
    _aff_m = None
    _slope_refs = []
    if _aff_m is not None:
        _slope_refs = _collect_affine_state_slopes(list([]) + list(active), allowed_names)
    while remaining:
        if _cap is not None and len(added) >= _cap:
            break
        best = None
        for i, cand in enumerate(remaining):
            trial_atoms = list(active) + [cand]
            fit = _joint_lstsq_aic(
                trial_atoms, allowed_names, derivs, mask, yv
            )
            if not fit.get("ok"):
                continue
            aic = float(fit["aic"])
            if aic < cur_aic - 1e-9 and (best is None or aic < best[0]):
                best = (aic, i, cand, fit)
        if best is None:
            break
        _aic, idx, cand, _fit = best
        active.append(cand)
        added.append(str(cand))
        cur_aic = float(_aic)
        remaining = remaining[:idx] + remaining[idx + 1 :]
    final_fit = _joint_lstsq_aic(active, allowed_names, derivs, mask, yv)
    return {
        "ok": bool(final_fit.get("ok")),
        "reason": final_fit.get("reason"),
        "joint_atoms": list(active),
        "n_greedy_adds": len(added),
        "greedy_added_strs": list(added),
        "fit": final_fit,
        "start_aic": float(base_fit["aic"]),
    }


def _parse_printed_expr(expr_s, allowed_names: list):
    import sympy as sp

    if not expr_s:
        return None
    loc = _mech_structure_locals(list(allowed_names))
    loc.update({
        "arctan": sp.atan,
        "atan": sp.atan,
        "arcsin": sp.asin,
        "arccos": sp.acos,
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "tanh": sp.tanh,
        "log": sp.log,
        "ln": sp.log,
        "sqrt": sp.sqrt,
        "Abs": sp.Abs,
        "abs": sp.Abs,
        "pow": sp.Pow,
        "pi": sp.pi,
        "inv": lambda a: a ** (-1),
    })
    rhs = str(expr_s).split("=", 1)[-1].strip()
    try:
        return sp.sympify(rhs, locals=loc)
    except Exception:
        return None


def _collect_shallow_func_atoms_from_node(node, allowed_names: list) -> list:
    import sympy as sp

    out = []
    if node is None:
        return out
    try:
        is_fn = isinstance(node, sp.Function)
    except Exception:
        is_fn = False
    if is_fn:
        try:
            if _atom_is_admitted_shallow(node, list(allowed_names)):
                if int(_sympy_func_nest_depth(node)) == 1:
                    out.append(node)
        except Exception:
            pass
        for a in list(getattr(node, "args", ()) or ()):
            out.extend(_collect_shallow_func_atoms_from_node(a, allowed_names))
        return out
    for a in list(getattr(node, "args", ()) or ()):
        out.extend(_collect_shallow_func_atoms_from_node(a, allowed_names))
    return out


def _shallow_func_atoms_from_printed_exprs(exprs, allowed_names: list) -> list:
    out = []
    seen = set()
    for s in exprs or []:
        node = _parse_printed_expr(s, list(allowed_names))
        if node is None:
            continue
        for atom in _collect_shallow_func_atoms_from_node(node, list(allowed_names)):
            try:
                key = _mech_structure_atom_key(atom)
            except Exception:
                key = str(atom)
            if key in seen:
                continue
            seen.add(key)
            out.append(atom)
    return out


def _union_sr_printed_func_atoms(round1_exprs, round2_exprs, allowed_names: list) -> dict:
    r1 = _shallow_func_atoms_from_printed_exprs(round1_exprs, list(allowed_names))
    r2 = _shallow_func_atoms_from_printed_exprs(round2_exprs, list(allowed_names))
    seen = set()
    union = []
    for a in list(r1) + list(r2):
        try:
            key = _mech_structure_atom_key(a)
        except Exception:
            key = str(a)
        if key in seen:
            continue
        seen.add(key)
        union.append(a)
    r1_keys = set()
    for a in r1:
        try:
            r1_keys.add(_mech_structure_atom_key(a))
        except Exception:
            r1_keys.add(str(a))
    n_new = 0
    for a in union:
        try:
            key = _mech_structure_atom_key(a)
        except Exception:
            key = str(a)
        if key not in r1_keys:
            n_new += 1
    return {
        "atoms": union,
        "round1_atoms": r1,
        "round2_atoms": r2,
        "n_sr_func_atoms": len(union),
        "n_new_vs_round1": int(n_new),
        "n_round1_func": len(r1),
        "n_round2_func": len(r2),
    }


def _hard_diversity_boost_skels_second_round(
    est,
    unary_atoms,
    allowed_names: list,
    round1_exprs=None,
    *,
    captured: list | None = None,
    margin: float | None = None,
) -> list:
    skels = _soft_diversity_boost_skeletons(est, list(unary_atoms or []), list(allowed_names))
    try:
        extra = _collect_residual_diversity_boost_skels(
            est,
            list(unary_atoms or []),
            list(allowed_names),
            captured=list(captured or []),
        )
        for sk in extra or []:
            if sk and sk not in skels:
                skels.append(sk)
    except Exception:
        pass
    m = float(margin) if margin is not None else float(RESIDUAL_AFFINE_ARG_MARGIN_DEFAULT)
    finder_slopes = _collect_affine_state_slopes(list(unary_atoms or []), list(allowed_names))
    r1_atoms = _shallow_func_atoms_from_printed_exprs(
        list(round1_exprs or []), list(allowed_names)
    )
    near_or_all = []
    for a in r1_atoms:
        s = _affine_state_slope(a, list(allowed_names))
        if s is None:
            near_or_all.append(a)
            continue
        if finder_slopes and _affine_slope_is_near(s, finder_slopes, m):
            near_or_all.append(a)
        elif not finder_slopes:
            near_or_all.append(a)
        else:
            near_or_all.append(a)
    try:
        extra2 = _soft_diversity_boost_skeletons(est, list(near_or_all), list(allowed_names))
    except Exception:
        extra2 = []
    for sk in extra2 or []:
        if sk and sk not in skels:
            skels.append(sk)
    return skels


def _trace_greedy_added_sr_infix(
    added_strs,
    round1_exprs,
    round2_exprs,
    pairs,
    allowed_names,
):
    names = list(allowed_names or [])

    def _key(atom):
        try:
            return _mech_structure_atom_key(atom)
        except Exception:
            return str(atom)

    def _atoms_of(text):
        node = _parse_printed_expr(text, names)
        if node is None:
            return []
        found = _collect_shallow_func_atoms_from_node(node, names)
        return list(found or [])

    def _infix_by_key(exprs):
        out = {}
        for expr in list(exprs or []):
            for atom in _atoms_of(expr):
                out.setdefault(_key(atom), str(expr))
        return out

    r2 = _infix_by_key(round2_exprs)
    r1 = _infix_by_key(round1_exprs)
    after_rows = []
    for pair in list(pairs or []):
        before_s = str(pair.get("before") or "")
        after_s = str(pair.get("after") or "")
        before_atoms = _atoms_of(before_s)
        after_atoms = _atoms_of(after_s)
        if not before_atoms or not after_atoms:
            continue
        after_rows.append(
            (
                _key(after_atoms[0]),
                _key(before_atoms[0]),
                before_s,
                after_s,
            )
        )
    traced = []
    for added in list(added_strs or []):
        added_s = str(added)
        added_atoms = _atoms_of(added_s)
        key = _key(added_atoms[0]) if added_atoms else added_s
        hit = {
            "atom": added_s,
            "ancestor_infix": "",
            "round": None,
            "via": None,
        }
        if key in r2:
            hit["ancestor_infix"] = r2[key]
            hit["round"] = "round2"
            hit["via"] = "direct"
        else:
            for after_key, before_key, before_s, after_s in after_rows:
                after_hit = after_key == key or after_s == added_s
                if after_hit and before_key in r2:
                    hit["ancestor_infix"] = r2[before_key]
                    hit["round"] = "round2"
                    hit["via"] = "affine_refit"
                    hit["before"] = before_s
                    break
            if hit["via"] is None and key in r1:
                hit["ancestor_infix"] = r1[key]
                hit["round"] = "round1"
                hit["via"] = "direct"
        traced.append(hit)
    return traced


def _denoised_eval_derivs(row: dict):
    if row.get("use_clean_data") is not False:
        return None
    try:
        ctx = tsn.nrob_live_full_grid_snapshot().get("aic_eval_context")
        mapped = _map_aic_eval_bundle(ctx)
    except Exception:
        return None
    if not mapped.get("has_bundle") or "u" not in mapped["derivs"]:
        return None
    derivs = {k: v for k, v in mapped["derivs"].items() if str(k).isidentifier()}
    derivs["ut"] = mapped["yv"]
    return derivs


def _maybe_residual_sr_compose(
    row: dict, u, x, y, t, *, captured: list | None = None, pde_name: str = ""
) -> None:
    if not _residual_sr_compose_on():
        row["residual_sr_compose"] = {
            "skip": "gate_off",
            "bound": False,
            "sr_ran": False,
        }
        return
    t0 = time.perf_counter()
    log: dict = {
        "bound": False,
        "skip": None,
        "n_residual_terms": 0,
        "aic_delta": None,
        "residual_energy_frac": None,
        "n_frozen": 0,
        "n_unary_dropped": 0,
        "sr_ran": False,
        "sr_n_expr": 0,
        "second_round_diversity_boost": False,
        "n_round2_exprs": 0,
        "n_sr_func_atoms": 0,
        "n_new_vs_round1": 0,
        "adopted_reason": None,
    }
    if not _unary_capture_ungate_on():
        log["skip"] = "ungate_off"
        row["residual_sr_compose"] = log
        print("[residual-sr-compose] skip=ungate_off wall=%.2fs" % (time.perf_counter() - t0), flush=True)
        return
    try:
        arr = np.asarray(u)
        is_2d = bool(_n_dim_ge2_from_y(y)) if y is not None else False
        state_names = ["u"]
        u_stack, state_names = _mech_audit_u_stack(arr, state_names)
        _den_derivs = _denoised_eval_derivs(row)
        log["deriv_source"] = "raw_fd" if _den_derivs is None else "denoised_aic_eval"
        if _den_derivs is not None:
            derivs = _den_derivs
        elif is_2d:
            from reinsympde.multivariable import compute_multivar_derivatives
            derivs = compute_multivar_derivatives(
                u_stack, x, y, t, state_names, is_2d=True, quiet=True
            )
        else:
            derivs = calculate_derivatives_finite_difference(arr, x, y, t, is_2d=False, quiet=True)
        field_key = state_names[0] if state_names[0] in derivs else (
            "u" if "u" in derivs else next(
                k for k, v in derivs.items()
                if isinstance(v, np.ndarray) and not str(k).endswith("t")
            )
        )
        field_shape = np.asarray(derivs[field_key]).shape
        interior = np.ones(field_shape, dtype=bool)
        m = int(SPATIAL_XY_MARGIN)
        if field_shape[0] > 2 * m + 2:
            interior[:m] = False
            interior[-m:] = False
        if is_2d and len(field_shape) >= 2 and field_shape[1] > 2 * m + 2:
            interior[:, :m] = False
            interior[:, -m:] = False
        allowed_names = _mech_audit_allowed_names(derivs, field_shape, is_2d=bool(is_2d))
        expr_s = row.get("expression") or row.get("finder_expression")
        cap = list(captured or [])
        has_finder_unary = bool(expr_s) and _mech_candidate_has_unary(
            {"expression": expr_s}, allowed_names
        )
        has_cap_unary = _mech_captured_has_unary(cap, allowed_names)
        log["has_finder_unary"] = bool(has_finder_unary)
        log["has_cap_unary"] = bool(has_cap_unary)
        if not has_finder_unary and not has_cap_unary:
            log["skip"] = "no_unary"
            row["residual_sr_compose"] = log
            row["outer_wall_s"] = float(row.get("outer_wall_s") or 0.0) + (
                time.perf_counter() - t0
            )
            print(
                "[residual-sr-compose] skip=no_unary wall=%.2fs"
                % (time.perf_counter() - t0),
                flush=True,
            )
            return
        frozen_terms, unary_atoms, const_c = _partition_frozen_vs_unary(
            expr_s, allowed_names
        )
        log["n_frozen"] = len(frozen_terms) + (1 if abs(const_c) > 0 else 0)
        log["n_unary_dropped"] = len(unary_atoms)
        if not unary_atoms and not has_cap_unary:
            log["skip"] = "no_unary_atoms"
            row["residual_sr_compose"] = log
            row["outer_wall_s"] = float(row.get("outer_wall_s") or 0.0) + (
                time.perf_counter() - t0
            )
            print(
                "[residual-sr-compose] skip=no_unary_atoms wall=%.2fs"
                % (time.perf_counter() - t0),
                flush=True,
            )
            return
        yfull = np.asarray(derivs["ut"], dtype=np.float64)
        q = float(np.quantile(np.abs(yfull[interior]), 0.3))
        mask = interior & (np.abs(yfull) >= q)
        if int(np.count_nonzero(mask)) < 32:
            mask = interior
        yv = yfull[mask].reshape(-1)
        ystd = float(np.std(yv)) if yv.size else 1.0
        if ystd < 1e-15:
            ystd = 1.0
        y_frozen = _eval_frozen_on_mask(
            frozen_terms, const_c, allowed_names, derivs, mask
        )
        resid_frozen = yv - y_frozen
        energy_frac_frozen = float(np.sqrt(np.mean(resid_frozen ** 2))) * (
            ystd ** -1
        )
        log["residual_energy_frac_frozen"] = energy_frac_frozen
        _post_adopt_flag = _residual_sr_post_adopt_joint_affine_cont_on()
        log["post_adopt_joint_affine_cont_b"] = bool(_post_adopt_flag)
        _sr2_cpar_flag = (
            _residual_sr_second_round_comp_peel_affine_refit_on()
            or bool(_post_adopt_flag)
        )
        log["second_round_comp_peel_affine_refit"] = bool(_sr2_cpar_flag)
        _sr2_comp_peel_flag = (
            _residual_sr_second_round_comp_peel_on() or bool(_sr2_cpar_flag)
        )
        log["second_round_comp_peel"] = bool(_sr2_comp_peel_flag)
        _comp_peel = bool(_residual_complementary_peel_on()) or bool(
            _sr2_comp_peel_flag
        )
        log["complementary_peel"] = bool(_comp_peel)
        if _pre_residual_head_retune_on():
            unary_atoms, _pre_log = _apply_pre_residual_head_retune(
                frozen_terms, unary_atoms, allowed_names, derivs, mask, yv
            )
            log["pre_residual_head_retune"] = _pre_log
        if _comp_peel:
            _frozen_atoms_early = [a for _c, a in frozen_terms]
            _baseline_atoms_early = list(_frozen_atoms_early) + list(unary_atoms)
            y_baseline = _lstsq_predict_on_mask(
                _baseline_atoms_early, allowed_names, derivs, mask, yv
            )
            resid = yv - y_baseline
            energy_frac = float(np.sqrt(np.mean(resid ** 2))) * (ystd ** -1)
            log["residual_energy_frac_baseline"] = energy_frac
        else:
            resid = resid_frozen
            energy_frac = energy_frac_frozen
            log["residual_energy_frac_baseline"] = None
        log["residual_energy_frac"] = energy_frac
        if _pre_residual_head_retune_on() and _pre_residual_stop_after_baseline():
            log["skip"] = "stop_after_baseline"
            row["residual_sr_compose"] = log
            row["outer_wall_s"] = float(row.get("outer_wall_s") or 0.0) + (
                time.perf_counter() - t0
            )
            print(
                "[residual-sr-compose] skip=stop_after_baseline "
                "frac=%.4g wall=%.2fs"
                % (energy_frac, time.perf_counter() - t0),
                flush=True,
            )
            return
        if (not np.isfinite(energy_frac)) or (
            energy_frac < float(RESIDUAL_ENERGY_FRAC)
        ):
            log["skip"] = (
                "residual_energy_low_baseline"
                if _comp_peel
                else "residual_energy_low"
            )
            row["residual_sr_compose"] = log
            row["outer_wall_s"] = float(row.get("outer_wall_s") or 0.0) + (
                time.perf_counter() - t0
            )
            print(
                "[residual-sr-compose] skip=%s "
                "frac=%.4g frac_frozen=%.4g wall=%.2fs"
                % (
                    log["skip"],
                    energy_frac,
                    energy_frac_frozen,
                    time.perf_counter() - t0,
                ),
                flush=True,
            )
            return
        _sr_names = [
            n for n in ("u", "ux", "uxx", "uxxx", "uxxxx")
            if n in allowed_names
        ]
        if not _sr_names:
            _sr_names = list(allowed_names)
        X, y_sr = _build_sr_xy(
            derivs, _sr_names, mask, resid, int(RESIDUAL_SR_N_POINTS)
        )
        _shallow_on = _residual_shallow_func_bias_on()
        log["shallow_func_bias"] = bool(_shallow_on)
        try:
            est0 = _load_sr_estimator()
            if _shallow_on:
                diversity_boost_skels = _collect_residual_diversity_boost_skels(
                    est0,
                    list(unary_atoms),
                    list(allowed_names),
                    captured=list(cap),
                )
            else:
                diversity_boost_skels = _soft_diversity_boost_skeletons(
                    est0, list(unary_atoms), list(allowed_names)
                )
            del est0
        except Exception:
            diversity_boost_skels = []
        log["diversity_boost_skels"] = list(diversity_boost_skels)
        log["n_diversity_boost_skels"] = len(diversity_boost_skels)
        sr = _run_residual_freeform_sr(
            X, y_sr, list(_sr_names), diversity_boost_skels=diversity_boost_skels
        )
        log["sr_ran"] = bool(sr.get("ok") or sr.get("n_trees"))
        exprs = list(sr.get("expressions") or [])
        log["shallow_reranked"] = False
        log["sr_n_expr"] = len(exprs)
        log["sr_expr_sample"] = list(exprs[:5])
        log["sr_skip"] = sr.get("skip")
        log["sr_n_trees"] = sr.get("n_trees")
        if not sr.get("ok"):
            log["skip"] = "sr_" + str(sr.get("skip") or "failed")
            row["residual_sr_compose"] = log
            row["outer_wall_s"] = float(row.get("outer_wall_s") or 0.0) + (
                time.perf_counter() - t0
            )
            print(
                "[residual-sr-compose] skip=%s sr_n_expr=%s wall=%.2fs"
                % (log["skip"], log["sr_n_expr"], time.perf_counter() - t0),
                flush=True,
            )
            return
        residual_atoms = _atoms_from_expr_strings(exprs, allowed_names)
        _atom_filt_on = _residual_shallow_atom_filter_on()
        log["shallow_atom_filter"] = bool(_atom_filt_on)
        log["n_residual_terms_pre_filter"] = len(residual_atoms or [])
        log["shallow_atom_filtered"] = False
        log["n_residual_terms"] = len(residual_atoms)
        log["residual_atom_strs"] = [str(a) for a in residual_atoms]
        _second = _residual_sr_second_round_diversity_boost_on()
        log["second_round_diversity_boost"] = bool(_second)
        log["n_round2_exprs"] = 0
        log["n_sr_func_atoms"] = 0
        log["n_new_vs_round1"] = 0
        log["round2_sr_ran"] = False
        log["round2_expr_sample"] = []
        log["round2_diversity_boost_skels"] = []
        log["n_round2_diversity_boost_skels"] = 0
        round1_exprs = []
        round2_exprs = []
        if _second:
            round1_exprs = list(exprs)
            try:
                est_r2 = _load_sr_estimator()
                hard_skels = _hard_diversity_boost_skels_second_round(
                    est_r2,
                    list(unary_atoms),
                    list(allowed_names),
                    round1_exprs,
                    captured=list(cap),
                    margin=_residual_affine_arg_margin(),
                )
                del est_r2
            except Exception:
                hard_skels = list(diversity_boost_skels or [])
            log["round2_diversity_boost_skels"] = list(hard_skels)[:12]
            log["n_round2_diversity_boost_skels"] = len(hard_skels)
            sr2 = _run_residual_freeform_sr(
                X, y_sr, list(_sr_names), diversity_boost_skels=hard_skels
            )
            log["round2_sr_ran"] = bool(sr2.get("ok") or sr2.get("n_trees"))
            round2_exprs = list(sr2.get("expressions") or [])
            log["n_round2_exprs"] = len(round2_exprs)
            log["round2_expr_sample"] = list(round2_exprs[:5])
            log["round2_sr_skip"] = sr2.get("skip")
            uni = _union_sr_printed_func_atoms(
                round1_exprs, round2_exprs, list(allowed_names)
            )
            residual_atoms = list(uni.get("atoms") or [])
            log["n_sr_func_atoms"] = int(uni.get("n_sr_func_atoms") or 0)
            log["n_new_vs_round1"] = int(uni.get("n_new_vs_round1") or 0)
            log["n_round1_func"] = int(uni.get("n_round1_func") or 0)
            log["n_round2_func"] = int(uni.get("n_round2_func") or 0)
            log["sr_func_atom_strs"] = [str(a) for a in residual_atoms][:16]
            log["n_residual_terms"] = len(residual_atoms)
            log["residual_atom_strs"] = [str(a) for a in residual_atoms]
            log["second_round_joint_mode"] = "frozen_plus_sr_printed_func"
            print(
                "[residual-sr-second-round] n_round2_exprs=%s n_sr_func_atoms=%s "
                "n_new_vs_round1=%s n_diversity_boost=%s wall=%.2fs"
                % (
                    log.get("n_round2_exprs"),
                    log.get("n_sr_func_atoms"),
                    log.get("n_new_vs_round1"),
                    log.get("n_round2_diversity_boost_skels"),
                    time.perf_counter() - t0,
                ),
                flush=True,
            )
        if not residual_atoms:
            log["skip"] = "no_residual_atoms"
            row["residual_sr_compose"] = log
            row["outer_wall_s"] = float(row.get("outer_wall_s") or 0.0) + (
                time.perf_counter() - t0
            )
            print(
                "[residual-sr-compose] skip=no_residual_atoms wall=%.2fs"
                % (time.perf_counter() - t0),
                flush=True,
            )
            return
        _aff_refit_cli = _residual_affine_cont_refit_on()
        _aff_refit = bool(_aff_refit_cli) or bool(
            log.get("second_round_comp_peel_affine_refit")
        )
        log["affine_cont_refit"] = bool(_aff_refit)
        log["n_affine_refit"] = 0
        log["affine_refit_samples"] = []
        log["affine_refit_pairs"] = []
        log["affine_refit_resid"] = None
        if _aff_refit:
            _use_comp_resid = bool(log.get("complementary_peel")) or bool(
                log.get("second_round_comp_peel_affine_refit")
            )
            _refit_resid = resid if _use_comp_resid else resid_frozen
            log["affine_refit_resid"] = (
                "complementary" if _use_comp_resid else "frozen"
            )
            _refit_atoms, _refit_log = _affine_cont_refit_atoms(
                residual_atoms,
                list(allowed_names),
                derivs,
                mask,
                _refit_resid,
                a_abs_max=8.0,
            )
            residual_atoms = list(_refit_atoms)
            log["n_affine_refit"] = int(_refit_log.get("n_refit") or 0)
            log["n_affine_refit_tried"] = int(_refit_log.get("n_tried") or 0)
            log["affine_refit_samples"] = list(_refit_log.get("samples") or [])
            log["affine_refit_pairs"] = list(_refit_log.get("pairs") or [])
            log["affine_refit_skip"] = _refit_log.get("skip")
            log["n_residual_terms"] = len(residual_atoms)
            log["residual_atom_strs"] = [str(a) for a in residual_atoms]
        atoms_for_joint = list(residual_atoms)
        frozen_atoms = [a for _c, a in frozen_terms]
        baseline_atoms = list(frozen_atoms) + list(unary_atoms)
        base = _joint_lstsq_aic(
            baseline_atoms, allowed_names, derivs, mask, yv
        )
        _add_joint = _residual_additive_joint_on()
        _fwd_greedy = _residual_forward_greedy_aic_on()
        _rebuild = _residual_unary_rebuild_greedy_on()
        _sr2_comp_peel = bool(log.get("second_round_diversity_boost")) and bool(
            log.get("second_round_comp_peel")
        )
        _sr2_rebuild = bool(log.get("second_round_diversity_boost")) and (
            _residual_sr_second_round_rebuild_greedy_on()
        ) and (not _sr2_comp_peel)
        log["second_round_rebuild_greedy"] = bool(_sr2_rebuild)
        if _sr2_comp_peel:
            log["second_round_joint_mode"] = (
                "baseline_fwd_greedy_comp_peel_sr_printed_func"
            )
        if bool(log.get("second_round_diversity_boost")):
            _add_joint = False
            if _sr2_comp_peel:
                _rebuild = False
                _fwd_greedy = False
            else:
                _fwd_greedy = False
                _rebuild = False
        _aff_div = _residual_affine_arg_diversity_on()
        _aff_margin = _residual_affine_arg_margin()
        _joint_two = _residual_joint_two_func_refit_on()
        if bool(log.get("second_round_diversity_boost")):
            _joint_two = False
        _anchor_ff = (
            bool(_joint_two) and _residual_joint_two_func_anchor_finder_on()
        )
        _simple_aff = (
            bool(_joint_two)
            and bool(_anchor_ff)
            and _residual_joint_simple_affine_starts_on()
        )
        _grid_lock = (
            bool(_joint_two)
            and bool(_anchor_ff)
            and _residual_joint_grid_locked_affine_on()
        )
        _canon = _residual_joint_canonicalize_on()
        _do_fwd = bool(_fwd_greedy) or bool(log.get("complementary_peel"))
        if bool(log.get("second_round_diversity_boost")):
            if _sr2_comp_peel:
                _do_fwd = True
                _rebuild = False
            else:
                _do_fwd = False
            _canon = False
        log["additive_joint"] = bool(_add_joint)
        log["unary_rebuild"] = bool(_rebuild)
        log["joint_two_func"] = bool(_joint_two)
        log["joint_two_anchor_finder"] = bool(_anchor_ff)
        log["simple_affine_starts"] = bool(_simple_aff)
        log["grid_locked_affine"] = bool(_grid_lock)
        log["joint_canonicalize"] = bool(_canon)
        log["canonicalize_changed"] = False
        log["affine_arg_diversity"] = bool(_aff_div)
        log["affine_arg_margin"] = float(_aff_margin) if (_aff_div or _joint_two) else None
        log["forward_greedy"] = bool(_do_fwd) or bool(_rebuild)
        log["joint_two_pair_tag"] = None
        log["joint_two_pair_kind"] = None
        log["joint_two_slopes"] = None
        log["joint_two_aic"] = None
        log["joint_two_aic_delta"] = None
        log["joint_two_skip"] = None
        log["finder_head"] = None
        log["n_FF_trials"] = 0
        log["n_mixed_trials"] = 0
        log["n_simple_trials"] = 0
        log["n_locked_trials"] = 0
        log["locked_beat_free"] = None
        log["best_locked_slopes"] = None
        log["n_greedy_adds"] = 0
        log["greedy_added_strs"] = []
        log["greedy_added_sr_infix"] = []
        log["max_adds"] = None
        log["post_adopt_joint_affine_cont"] = bool(
            log.get("post_adopt_joint_affine_cont_b")
        )
        log["n_post_adopt_func"] = 0
        log["post_adopt_affine_samples"] = []
        log["post_adopt_rel_rmse"] = None
        log["post_adopt_aic_delta"] = None
        log["post_adopt_adopted"] = None
        log["post_adopt_keep_reason"] = None
        log["n_slope_refs"] = 0
        log["n_diversity_dropped"] = 0
        log["diversity_dropped_strs"] = []
        _aff_kwargs = {}
        if _do_fwd:
            gre = _forward_greedy_additive_aic(
                frozen_atoms,
                unary_atoms,
                residual_atoms,
                allowed_names,
                derivs,
                mask,
                yv,
                **_aff_kwargs,
            )
            joint_atoms = list(gre.get("joint_atoms") or [])
            log["n_greedy_adds"] = int(gre.get("n_greedy_adds") or 0)
            log["greedy_added_strs"] = list(gre.get("greedy_added_strs") or [])
            log["greedy_added_sr_infix"] = _trace_greedy_added_sr_infix(
                log["greedy_added_strs"],
                round1_exprs,
                round2_exprs,
                log.get("affine_refit_pairs") or [],
                allowed_names,
            )
            log["n_joint_atoms"] = len(joint_atoms)
            if gre.get("fit") is not None:
                joint = gre["fit"]
            else:
                joint = _joint_lstsq_aic(
                    joint_atoms, allowed_names, derivs, mask, yv
                )
        joint_two_fit = None
        log["baseline_aic"] = base.get("aic")
        log["joint_aic"] = joint.get("aic")
        log["baseline_ok"] = bool(base.get("ok"))
        log["joint_ok"] = bool(joint.get("ok"))
        if not joint.get("ok"):
            log["skip"] = "joint_" + str(joint.get("reason"))
        else:
            aic_delta = float(joint["aic"]) - float(base["aic"])
            log["aic_delta"] = aic_delta
            if float(joint["aic"]) < float(base["aic"]) - 1e-9:
                row["finder_expression"] = row.get("finder_expression") or expr_s
                row["expression"] = joint["expression"]
                log["bound"] = True
                log["skip"] = None
                log["expression"] = joint["expression"]
                if log.get("joint_two_selected"):
                    log["bind_reason"] = "adopted_aic_joint_two_func"
                    log["adopted_reason"] = "adopted_aic_joint_two_func"
                else:
                    log["bind_reason"] = "adopted_aic"
                    log["adopted_reason"] = "adopted_aic"
                    if (
                        bool(log.get("complementary_peel"))
                        and int(log.get("n_greedy_adds") or 0) >= 1
                    ):
                        log["skip"] = None
                        log["bind_reason"] = "adopted_aic"
                        log["adopted_reason"] = "adopted_aic"
                log["joint_rel_rmse"] = joint.get("rel_rmse")
                log["baseline_rel_rmse"] = base.get("rel_rmse")
                if bool(log.get("post_adopt_joint_affine_cont_b")):
                    log["post_adopt_joint_affine_cont"] = True
                    _pa_atoms = list(joint_atoms or [])
                    _pa_n_func = 0
                    for _pa_a in _pa_atoms:
                        if _affine_func_ab(_pa_a, list(allowed_names)) is not None:
                            _pa_n_func += 1
                    log["n_post_adopt_func"] = int(_pa_n_func)
                    if _pa_n_func >= 2:
                        try:
                            _pa_new, _pa_fit, _pa_meta = (
                                _post_adopt_joint_affine_cont_refit_b(
                                    _pa_atoms,
                                    list(allowed_names),
                                    derivs,
                                    mask,
                                    yv,
                                    a_abs_max=8.0,
                                )
                            )
                        except Exception as _pa_exc:
                            _pa_new, _pa_fit, _pa_meta = (
                                _pa_atoms,
                                None,
                                {
                                    "ok": False,
                                    "skip": "error:" + type(_pa_exc).__name__,
                                    "n_func": int(_pa_n_func),
                                    "samples": [],
                                },
                            )
                        log["n_post_adopt_func"] = int(
                            _pa_meta.get("n_func") or _pa_n_func
                        )
                        log["post_adopt_affine_samples"] = list(
                            _pa_meta.get("samples") or []
                        )[:8]
                        _pre_aic = joint.get("aic")
                        if (
                            _pa_fit is not None
                            and _pa_fit.get("ok")
                            and _pa_fit.get("aic") is not None
                            and _pre_aic is not None
                            and float(_pa_fit["aic"]) < float(_pre_aic) - 1e-9
                        ):
                            joint = _pa_fit
                            joint_atoms = list(_pa_new)
                            row["expression"] = joint["expression"]
                            log["expression"] = joint["expression"]
                            log["joint_aic"] = joint.get("aic")
                            log["joint_rel_rmse"] = joint.get("rel_rmse")
                            log["n_joint_atoms"] = len(joint_atoms)
                            log["post_adopt_rel_rmse"] = joint.get("rel_rmse")
                            log["post_adopt_aic_delta"] = (
                                float(joint["aic"]) - float(_pre_aic)
                            )
                            if base.get("ok") and base.get("aic") is not None:
                                log["aic_delta"] = (
                                    float(joint["aic"]) - float(base["aic"])
                                )
                            log["post_adopt_adopted"] = True
                            log["post_adopt_keep_reason"] = None
                            log["bind_reason"] = "adopted_aic_post_adopt_joint_affine_cont"
                            log["adopted_reason"] = (
                                "adopted_aic_post_adopt_joint_affine_cont"
                            )
                    else:
                        log["post_adopt_adopted"] = False
                        log["post_adopt_keep_reason"] = "n_func_lt_2"
            else:
                log["joint_rel_rmse"] = joint.get("rel_rmse")
                log["baseline_rel_rmse"] = base.get("rel_rmse")
                log["joint_mse"] = joint.get("mse")
                log["baseline_mse"] = base.get("mse")
                _mse_adopt = _residual_compose_mse_adopt_on()
                _jrr = joint.get("rel_rmse")
                _brr = base.get("rel_rmse")
                log["skip"] = "kept_baseline_aic"
                log["bind_reason"] = "kept_baseline_aic"
                log["adopted_reason"] = "kept_baseline_aic"
    except Exception as exc:
        log["bound"] = False
        log["skip"] = "error:" + type(exc).__name__ + ":" + str(exc)
    log["wall_s"] = float(time.perf_counter() - t0)
    row["outer_wall_s"] = float(row.get("outer_wall_s") or 0.0) + log["wall_s"]
    row["residual_sr_compose"] = log
    print(
        "[residual-sr-compose] bound=%s skip=%s n_residual_terms=%s "
        "n_pre_filter=%s shallow_atom_filter=%s complementary_peel=%s "
        "unary_rebuild=%s max_adds=%s affine_refit=%s n_refit=%s "
        "affine_div=%s n_div_dropped=%s joint_two_func=%s joint_two_sel=%s "
        "anchor=%s simple_aff=%s grid_lock=%s locked_win=%s finder_head=%s pair_kind=%s "
        "n_FF=%s n_mixed=%s n_simple=%s n_locked=%s "
        "slopes=%s additive_joint=%s forward_greedy=%s "
        "n_greedy_adds=%s n_joint_atoms=%s aic_delta=%s energy_frac=%s "
        "energy_frac_frozen=%s sr_ran=%s sr_n_expr=%s "
        "second_round=%s n_round2_exprs=%s n_sr_func_atoms=%s n_new_vs_r1=%s "
        "adopted_reason=%s wall=%.2fs"
        % (
            log.get("bound"),
            log.get("skip"),
            log.get("n_residual_terms"),
            log.get("n_residual_terms_pre_filter"),
            log.get("shallow_atom_filter"),
            log.get("complementary_peel"),
            log.get("unary_rebuild"),
            log.get("max_adds"),
            log.get("affine_cont_refit"),
            log.get("n_affine_refit"),
            log.get("affine_arg_diversity"),
            log.get("n_diversity_dropped"),
            log.get("joint_two_func"),
            log.get("joint_two_selected"),
            log.get("joint_two_anchor_finder"),
            log.get("simple_affine_starts"),
            log.get("grid_locked_affine"),
            log.get("locked_beat_free"),
            log.get("finder_head"),
            log.get("joint_two_pair_kind"),
            log.get("n_FF_trials"),
            log.get("n_mixed_trials"),
            log.get("n_simple_trials"),
            log.get("n_locked_trials"),
            log.get("joint_two_slopes"),
            log.get("additive_joint"),
            log.get("forward_greedy"),
            log.get("n_greedy_adds"),
            log.get("n_joint_atoms"),
            log.get("aic_delta"),
            log.get("residual_energy_frac"),
            log.get("residual_energy_frac_frozen"),
            log.get("sr_ran"),
            log.get("sr_n_expr"),
            log.get("second_round_diversity_boost"),
            log.get("n_round2_exprs"),
            log.get("n_sr_func_atoms"),
            log.get("n_new_vs_round1"),
            log.get("adopted_reason") or log.get("bind_reason"),
            log["wall_s"],
        ),
        flush=True,
    )


FINDER_FUNC_DIVERSITY_BOOST_CHOICES = ("off", "on")
FINDER_FUNC_DIVERSITY_BOOST_ENV = "FINDER_FUNC_DIVERSITY_BOOST"

_FFD_STATE: dict = {
    "installed": False,
    "skels": [],
    "n_push": 0,
    "n_inject": 0,
    "n_fit_calls": 0,
    "n_cascade_calls": 0,
    "later_non_diversity_boost_func_atoms": [],
    "term_names": [],
    "orig_fit": None,
    "orig_cascade": None,
    "orig_diversity_boost_restart": None,
    "hold_inject": False,
}


def _finder_func_diversity_boost_on() -> bool:
    import os

    return (
        str(os.environ.get(FINDER_FUNC_DIVERSITY_BOOST_ENV, "off"))
        .strip()
        .lower()
        == "on"
    )


def _ffd_reset(term_names: list | None = None) -> None:
    _FFD_STATE["skels"] = []
    _FFD_STATE["n_push"] = 0
    _FFD_STATE["n_inject"] = 0
    _FFD_STATE["n_fit_calls"] = 0
    _FFD_STATE["n_cascade_calls"] = 0
    _FFD_STATE["later_non_diversity_boost_func_atoms"] = []
    _FFD_STATE["term_names"] = list(term_names or [])
    _FFD_STATE["installed"] = False
    _FFD_STATE["hold_inject"] = False


def _ffd_push_from_expr(est, expr_s, term_names: list | None = None) -> list:
    names = list(term_names or _FFD_STATE.get("term_names") or [])
    if not names:
        names = ["u", "ux", "uxx", "uxxx", "uxxxx"]
    if not expr_s:
        return []
    try:
        _frozen, unary_atoms, _c = _partition_frozen_vs_unary(expr_s, names)
    except Exception:
        unary_atoms = []
    if not unary_atoms:
        return []
    try:
        new_skels = _soft_diversity_boost_skeletons(est, list(unary_atoms), names)
    except Exception:
        new_skels = []
    added = []
    for sk in new_skels or []:
        if sk and sk not in _FFD_STATE["skels"]:
            _FFD_STATE["skels"].append(sk)
            added.append(sk)
            _FFD_STATE["n_push"] = int(_FFD_STATE["n_push"]) + 1
    return added


def _ffd_note_later_atoms(est, expr_list, term_names: list, injected: list) -> None:
    names = list(term_names or [])
    inj = set(str(s) for s in (injected or []))
    for expr_s in expr_list or []:
        if not expr_s:
            continue
        try:
            _f, unary_atoms, _c = _partition_frozen_vs_unary(expr_s, names)
        except Exception:
            continue
        if not unary_atoms:
            continue
        try:
            skels = _soft_diversity_boost_skeletons(est, list(unary_atoms), names)
        except Exception:
            skels = []
        for atom, sk in zip(list(unary_atoms), list(skels or [])):
            if sk and sk not in inj:
                key = str(atom)
                bag = _FFD_STATE["later_non_diversity_boost_func_atoms"]
                if key not in bag:
                    bag.append(key)


def _ffd_inject_skels(skels_now, beam_type):
    if _FFD_STATE.get("hold_inject"):
        return []
    if skels_now and str(beam_type or "") == "diversity_boost_restart":
        return list(skels_now)
    return []


def _ffd_merge_skel_arg(existing, extra: list):
    extra = [str(s) for s in (extra or []) if s]
    if not extra:
        return existing
    if existing is None:
        return list(extra)
    if isinstance(existing, (list, tuple)) and existing:
        if isinstance(existing[0], (set, frozenset)):
            out = []
            for item in existing:
                s = set(item) if item is not None else set()
                s.update(extra)
                out.append(s)
            return out


def _ffd_exprs_from_est(est, term_names: list, dataset_idx: int = 0) -> list:
    exprs = []
    try:
        trees = est.retrieve_tree(
            refinement_type=None,
            dataset_idx=int(dataset_idx),
            all_trees=True,
            with_infos=True,
        )
    except Exception:
        return exprs
    if not trees:
        return exprs
    infos = trees if isinstance(trees, list) else [trees]
    for info in infos[:16]:
        try:
            tree = info.get("predicted_tree") if isinstance(info, dict) else info
        except Exception:
            tree = info
        if tree is None:
            continue
        try:
            infix = str(tree.infix())
        except Exception:
            continue
        _slash = chr(47)
        for _op, _rop in (
            ("add", "+"),
            ("mul", "*"),
            ("sub", "-"),
            ("pow", "**"),
            ("inv", "1" + _slash),
            ("div", _slash),
        ):
            infix = infix.replace(_op, _rop)
        try:
            mapped, unresolved = tsn._replace_placeholder_features(
                infix, term_names, norm_params=None
            )
        except Exception:
            continue
        if unresolved or not mapped:
            continue
        if mapped not in exprs:
            exprs.append(mapped)
    return exprs

def _install_finder_func_diversity_boost(term_names: list | None = None) -> None:
    if not _finder_func_diversity_boost_on():
        return
    if _FFD_STATE.get("installed"):
        return
    _ffd_reset(term_names)
    names0 = list(term_names or ["u", "ux", "uxx", "uxxx", "uxxxx"])
    orig_fit = tsn.safe_symbolic_regression_fit
    orig_cascade = getattr(tsn, "_run_beam1_diversity_boost_cascade_batch")
    _FFD_STATE["orig_fit"] = orig_fit
    _FFD_STATE["orig_cascade"] = orig_cascade

    def _wrapped_fit(est, x, y, *args, **kwargs):
        _FFD_STATE["n_fit_calls"] = int(_FFD_STATE["n_fit_calls"]) + 1
        skels_now = list(_FFD_STATE["skels"])
        bt = kwargs.get("sr_beam_type")
        injected = _ffd_inject_skels(skels_now, bt)
        if injected:
            prev = kwargs.get("sr_diversity_boost_initial_skeletons")
            kwargs["sr_diversity_boost_initial_skeletons"] = _ffd_merge_skel_arg(
                prev, injected
            )
            _FFD_STATE["n_inject"] = int(_FFD_STATE["n_inject"]) + 1
        out = orig_fit(est, x, y, *args, **kwargs)
        try:
            exprs = _ffd_exprs_from_est(est, names0, dataset_idx=0)
            for _di in (1, 2, 3, 7, 15):
                try:
                    exprs.extend(_ffd_exprs_from_est(est, names0, dataset_idx=_di))
                except Exception:
                    pass
        except Exception:
            exprs = []
        if injected:
            _ffd_note_later_atoms(est, exprs, names0, injected)
        if exprs:
            _ffd_push_from_expr(est, exprs[0], names0)
        return out

    def _wrapped_cascade(payloads, **kwargs):
        _FFD_STATE["n_cascade_calls"] = int(_FFD_STATE["n_cascade_calls"]) + 1
        est = kwargs.get("est")
        skels_now = list(_FFD_STATE["skels"])
        if skels_now and payloads:
            for _fp in payloads:
                if not isinstance(_fp, dict):
                    continue
                skels = set(_fp.get("cascade_pre_skels") or [])
                before = len(skels)
                skels.update(str(s) for s in skels_now)
                _fp["cascade_pre_skels"] = skels
                if len(skels) > before:
                    _FFD_STATE["n_inject"] = int(_FFD_STATE["n_inject"]) + 1
                best = (_fp.get("best_expr_final") or _fp.get("cascade_pre_expr") or _fp.get("expression"))
                vt = list(_fp.get("valid_term_names") or _fp.get("terms") or names0)
                if best and est is not None:
                    added = _ffd_push_from_expr(est, best, vt)
                    if added:
                        skels.update(added)
                        _fp["cascade_pre_skels"] = skels
        result = orig_cascade(payloads, **kwargs)
        if payloads and est is not None:
            for _fp in payloads:
                if not isinstance(_fp, dict):
                    continue
                vt = list(_fp.get("valid_term_names") or _fp.get("terms") or names0)
                for key in ("best_expr_final", "cascade_post_expr", "expression", "adopted_expr"):
                    ex = _fp.get(key)
                    if ex:
                        _ffd_push_from_expr(est, ex, vt)
                if skels_now:
                    post = _fp.get("best_expr_final") or _fp.get("cascade_post_expr")
                    if post:
                        _ffd_note_later_atoms(est, [post], vt, skels_now)
        return result

    tsn.safe_symbolic_regression_fit = _wrapped_fit
    setattr(tsn, "_run_beam1_diversity_boost_cascade_batch", _wrapped_cascade)
    _FFD_STATE["installed"] = True
    _FFD_STATE["install_term_names"] = list(names0)
    print("[finder-func-diversity-boost] installed wrappers term_names=%s" % (names0,), flush=True)


def _uninstall_finder_func_diversity_boost() -> None:
    if not _FFD_STATE.get("installed"):
        return
    if _FFD_STATE.get("orig_fit") is not None:
        tsn.safe_symbolic_regression_fit = _FFD_STATE["orig_fit"]
    if _FFD_STATE.get("orig_cascade") is not None:
        setattr(tsn, "_run_beam1_diversity_boost_cascade_batch", _FFD_STATE["orig_cascade"])
    _FFD_STATE["installed"] = False
    _FFD_STATE["orig_fit"] = None
    _FFD_STATE["orig_cascade"] = None


def _finalize_finder_func_diversity_boost(row: dict) -> None:
    if not _finder_func_diversity_boost_on():
        row["finder_func_diversity_boost"] = {"skip": "gate_off", "bound": False}
        return
    skels = list(_FFD_STATE.get("skels") or [])
    later = list(_FFD_STATE.get("later_non_diversity_boost_func_atoms") or [])
    log = {
        "bound": bool(skels) or int(_FFD_STATE.get("n_inject") or 0) > 0,
        "n_diversity_boost_skels": len(skels),
        "diversity_boost_skels": list(skels),
        "n_push": int(_FFD_STATE.get("n_push") or 0),
        "n_inject": int(_FFD_STATE.get("n_inject") or 0),
        "n_fit_calls": int(_FFD_STATE.get("n_fit_calls") or 0),
        "n_cascade_calls": int(_FFD_STATE.get("n_cascade_calls") or 0),
        "later_non_diversity_boost_func_atoms": later[:12],
        "later_had_non_diversity_boost_func": bool(later),
        "skip": None if (skels or _FFD_STATE.get("n_fit_calls")) else "no_activity",
        "install_term_names": list(_FFD_STATE.get("install_term_names") or []),
    }
    if not skels and int(_FFD_STATE.get("n_push") or 0) == 0:
        log["bound"] = False
        log["skip"] = "no_function_unary"
    row["finder_func_diversity_boost"] = log
    print(
        "[finder-func-diversity-boost] bound=%s n_diversity_boost_skels=%s n_push=%s n_inject=%s n_fit=%s n_cascade=%s later_non_diversity_boost_func=%s skip=%s"
        % (log.get("bound"), log.get("n_diversity_boost_skels"), log.get("n_push"), log.get("n_inject"), log.get("n_fit_calls"), log.get("n_cascade_calls"), bool(later), log.get("skip")),
        flush=True,
    )
    _uninstall_finder_func_diversity_boost()


DIVERSITY_POOL_JOINT_REFIT_CHOICES = ("off", "on")
DIVERSITY_POOL_JOINT_REFIT_ENV = "DIVERSITY_POOL_JOINT_REFIT"


def _diversity_pool_joint_refit_on() -> bool:
    import os

    return (
        str(os.environ.get(DIVERSITY_POOL_JOINT_REFIT_ENV, "off"))
        .strip()
        .lower()
        == "on"
    )


def _feed_diversity_pool_into_captured(cap_store: list | None) -> int:
    if not _diversity_pool_joint_refit_on():
        return 0


def _maybe_diversity_pool_joint_refit(
    row: dict, u, x, y, t, *, pde_name: str = ""
) -> None:
    if not _diversity_pool_joint_refit_on():
        row["diversity_pool_joint_refit"] = {"skip": "gate_off", "bound": False}
        return


def _trig_harmonics_on() -> bool:
    import os

    return str(os.environ.get(TRIG_HARMONICS_ENV, "off")).strip().lower() == "on"


def _maybe_apply(row: dict, u, x, y, t) -> None:
    if not _trig_harmonics_on():
        row["trig_harmonics"] = {"skip": "gate_off", "bound_b": False}
        return


_BUNDLE_KEYS = ("allowed_names", "derivs", "mask", "yv")


def _map_aic_eval_bundle(ctx):
    import numpy as np

    out = {
        "mapped_names": [],
        "dropped_names": [],
        "len_yv": None,
        "lengths": {},
        "has_bundle": False,
    }
    if not isinstance(ctx, dict):
        return out
    if ctx.get("target_full_flat") is None:
        return out
    yv = np.asarray(ctx.get("target_full_flat"), dtype=np.float64).reshape(-1)
    if int(yv.size) == 0:
        return out
    n = int(yv.size)
    out["len_yv"] = n
    locals_map = ctx.get("safe_locals") or {}
    if not isinstance(locals_map, dict):
        return out
    kept = {}
    for name, value in locals_map.items():
        key = str(name)
        try:
            flat = np.asarray(value, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            out["dropped_names"].append(key)
            continue
        if int(flat.size) == n:
            kept[key] = flat
            out["mapped_names"].append(key)
            out["lengths"][key] = n
        else:
            out["dropped_names"].append(key)
            out["lengths"][key] = int(flat.size)
    if not kept:
        return out
    out["has_bundle"] = True
    out["allowed_names"] = list(out["mapped_names"])
    out["derivs"] = kept
    out["mask"] = np.ones(n, dtype=bool)
    out["yv"] = yv
    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        )
    parser.add_argument(
        "--pde",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--stem-registrar",
        choices=("auto", "off", "both", "dsg_only"),
        default="auto",
    )
    parser.add_argument(
        "--supported-rebuild",
        choices=("yes", "no"),
        default="yes",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        choices=list(SOURCEFREE_TARGET_CHOICES),
    )
    parser.add_argument(
        "--all",
        action="store_true",
    )
    parser.add_argument(
        "--all-2d",
        action="store_true",
    )
    parser.add_argument(
        "--all-3d",
        action="store_true",
    )
    parser.add_argument(
        "--all-source-free",
        action="store_true",
    )
    parser.add_argument("--mdbench-npz", type=Path, default=None)
    parser.add_argument(
        "--noisy-npz",
        dest="noisy_npz",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--noisy-loss-profile",
        dest="noisy_loss_profile",
        type=str,
        choices=(
            "mse_only",
            "freq_hf",
            "freq_lowfit",
            "freq_hf_full",
            "freq_lowfit_full",
        ),
        default=None,
    )
    parser.add_argument(
        "--noisy-loss-profile-grid-resolve",
        dest="noisy_loss_profile_grid_resolve",
        type=str,
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--noisy-grid-resolve-axes",
        dest="noisy_grid_resolve_axes",
        type=str,
        choices=("both", "spatial"),
        default="both",
    )
    parser.add_argument(
        "--freq-hf-spectral-weight",
        dest="freq_hf_spectral_weight",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--freq-hf-deriv-hf-weight",
        dest="freq_hf_deriv_hf_weight",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--freq-hf-cutoff-ratio",
        dest="freq_hf_cutoff_ratio",
        type=float,
        default=0.4,
    )
    parser.add_argument(
        "--freq-hf-cutoff-source",
        dest="freq_hf_cutoff_source",
        type=str,
        choices=("ratio", "edge"),
        default="ratio",
    )
    parser.add_argument(
        "--freq-hf-edge-margin",
        dest="freq_hf_edge_margin",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--noisy-freq-hf-boundary",
        dest="noisy_freq_hf_boundary",
        type=str,
        choices=("off", "hann", "reflect"),
        default="off",
    )
    parser.add_argument(
        "--freq-lowfit-axes",
        dest="freq_lowfit_axes",
        type=str,
        choices=("spatial", "both"),
        default="both",
    )
    parser.add_argument(
        "--freq-dcfair-mode",
        dest="freq_dcfair_mode",
        type=str,
        choices=("off", "dc_exclude", "per_bin_norm", "wiener", "wiener_tail", "err_adapt"),
        default="off",
    )
    parser.add_argument(
        "--freq-erradapt-floor",
        dest="freq_erradapt_floor",
        type=str,
        choices=("tail", "self"),
        default="tail",
    )
    parser.add_argument(
        "--freq-erradapt-wmax",
        dest="freq_erradapt_wmax",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--noisy-dc-anchor-weight",
        dest="freq_dc_anchor_weight",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--noisy-fire-gate",
        dest="noisy_fire_gate",
        type=str,
        choices=("off", "gt_free", "aic_only"),
        default="off",
    )
    parser.add_argument(
        "--freq-erradapt-gamma",
        dest="freq_erradapt_gamma",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--freq-patch-vectorize-columns",
        dest="freq_patch_vectorize_columns",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--freq-patch-vectorize-2d",
        dest="freq_patch_vectorize_2d",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--noisy-denoise-norm-strategy",
        dest="noisy_denoise_norm_strategy",
        type=str,
        default="rational",
        choices=["rational", "standard", "rational_zscore", "auto"],
    )
    parser.add_argument(
        "--noisy-denoise-norm-auto-ratio",
        dest="noisy_denoise_norm_auto_ratio",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--freq-hf-full-every-n",
        dest="freq_hf_full_every_n",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--freq-hf-full-every-n-ref-bs",
        dest="freq_hf_full_every_n_ref_bs",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--freq-hf-full-cadence-scope",
        dest="freq_hf_full_cadence_scope",
        type=str,
        default=None,
        choices=("any", "order4", "rp_noise"),
    )
    parser.add_argument(
        "--freq-hf-full-spectral-weight-scope",
        dest="freq_hf_full_spectral_weight_scope",
        type=str,
        default=None,
        choices=("any", "order4", "rp_noise"),
    )
    parser.add_argument(
        "--freq-hf-full-spectral-weight-mult",
        dest="freq_hf_full_spectral_weight_mult",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--freq-hf-norm-scale",
        dest="freq_hf_norm_scale",
        type=str,
        choices=("raw", "meansq"),
        default="raw",
    )
    parser.add_argument(
        "--freq-hf-full-fade",
        dest="freq_hf_full_fade",
        type=str,
        choices=("off", "out"),
        default="off",
    )
    parser.add_argument(
        "--freq-hf-full-fade-warmup-frac",
        dest="freq_hf_full_fade_warmup_frac",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--freq-hf-cutoff-mode",
        dest="freq_hf_cutoff_mode",
        type=str,
        choices=("literal", "y_noise_floor"),
        default="literal",
    )
    parser.add_argument(
        "--freq-hf-floor-k",
        dest="freq_hf_floor_k",
        type=float,
        default=4.0,
    )
    parser.add_argument(
        "--freq-deriv-lowband-weight",
        dest="freq_deriv_lowband_weight",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--noisy-denoise-batch-trigger",
        dest="noisy_denoise_batch_trigger",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--noisy-denoise-batch-tau",
        dest="noisy_denoise_batch_tau",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--noisy-denoise-fast-loader",
        dest="noisy_denoise_fast_loader",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--noisy-denoise-fast-loader-scope",
        dest="noisy_denoise_fast_loader_scope",
        type=str,
        default=None,
        choices=("any", "order4", "rp_noise"),
    )
    parser.add_argument(
        "--deriv-probe-only",
        dest="deriv_probe_only",
        action="store_true",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--force-cascade-fire",
        action="store_true",
    )
    parser.add_argument(
        "--fire-admission",
        dest="fire_admission",
        type=str,
        choices=("gap1",),
        default=None,
    )
    parser.add_argument(
        "--sr-cascade-fire-sample-top-k",
        dest="sr_cascade_fire_sample_top_k",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--sr-cascade-fire-diversity-boost-rounds",
        dest="sr_cascade_fire_diversity_boost_rounds",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--fire-redraw-max-per-fire-b",
        dest="fire_redraw_max_per_fire_b",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--redraw-adopt-mode",
        dest="redraw_adopt_mode",
        type=str,
        choices=("floor", "best_post"),
        default=None,
    )
    parser.add_argument(
        "--redraw-adopt-margin",
        dest="redraw_adopt_margin",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--final-pick-b",
        dest="final_pick_b",
        type=str,
        choices=("off", "window_aic", "window_holdout", "both"),
        default=None,
    )
    parser.add_argument(
        "--final-pick-margin",
        dest="final_pick_margin",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--noisy-final-pick-trigger",
        dest="noisy_final_pick_trigger",
        type=str,
        choices=("off", "hf_floor"),
        default=None,
    )
    parser.add_argument(
        "--sibling-seed-mode",
        dest="sibling_seed_mode",
        type=str,
        choices=("off", "expand_poly", "alphabet_poly"),
        default=None,
    )
    parser.add_argument(
        "--seed-max-degree",
        dest="seed_max_degree",
        type=int,
        choices=(2, 3),
        default=None,
    )
    parser.add_argument(
        "--seed-scope-b",
        dest="seed_scope_b",
        type=str,
        choices=("fallback_only", "union"),
        default=None,
    )
    parser.add_argument(
        "--noisy-wrap-atom-poly-trigger",
        dest="noisy_wrap_atom_poly_trigger",
        type=str,
        choices=("off", "hf_floor"),
        default=None,
    )
    parser.add_argument(
        "--noisy-wrap-atom-poly-degree",
        dest="noisy_wrap_atom_poly_degree",
        type=int,
        choices=(1, 2),
        default=None,
    )
    parser.add_argument(
        "--noisy-wrap-atom-poly-scope",
        dest="noisy_wrap_atom_poly_scope",
        type=str,
        choices=("fallback_only", "union"),
        default=None,
    )
    parser.add_argument(
        "--noisy-reconcile-wrap-free",
        dest="noisy_reconcile_wrap_free",
        type=str,
        choices=("off", "on"),
        default=None,
    )
    parser.add_argument(
        "--noisy-reconcile-wrap-free-lstsq",
        dest="noisy_reconcile_wrap_free_lstsq",
        type=str,
        choices=("off", "on"),
        default=None,
    )
    parser.add_argument(
        "--noisy-reconcile-wrap-free-prune",
        dest="noisy_reconcile_wrap_free_prune",
        type=str,
        choices=("off", "on"),
        default=None,
    )
    parser.add_argument(
        "--noisy-reconcile-wrap-free-prune-max-drops",
        dest="noisy_reconcile_wrap_free_prune_max_drops",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--noisy-reconcile-wrap-free-prune-min-keep",
        dest="noisy_reconcile_wrap_free_prune_min_keep",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--noisy-reconcile-wrap-free-prune-improve-eps",
        dest="noisy_reconcile_wrap_free_prune_improve_eps",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--noisy-reconcile-wrap-free-source",
        dest="noisy_reconcile_wrap_free_source",
        type=str,
        choices=("wrap_expr", "alphabet"),
        default=None,
    )
    parser.add_argument(
        "--noisy-reconcile-wrap-free-alphabet-clamp",
        dest="noisy_reconcile_wrap_free_alphabet_clamp",
        type=str,
        choices=("off", "census"),
        default=None,
    )
    parser.add_argument(
        "--noisy-sibling-star-seed-mode",
        dest="noisy_sibling_star_seed_mode",
        type=str,
        choices=(
            "off",
            "orig_skel",
            "row_expr",
            "include_star_row",
            "orig_and_star",
        ),
        default=None,
    )
    parser.add_argument(
        "--noisy-sibling-aic-floor-mode",
        dest="noisy_sibling_aic_floor_mode",
        type=str,
        choices=("off", "saturated_excess"),
        default=None,
    )
    parser.add_argument(
        "--noisy-sibling-aic-floor-rho",
        dest="noisy_sibling_aic_floor_rho",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--noisy-redraw-adopt-floor",
        dest="noisy_redraw_adopt_floor",
        type=str,
        choices=("literal", "null_aic"),
        default=None,
    )
    parser.add_argument(
        "--noisy-redraw-adopt-floor-k",
        dest="noisy_redraw_adopt_floor_k",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--sibling-stray-floor-tau",
        dest="sibling_stray_floor_tau",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--face-fit-mask-m",
        dest="face_fit_mask_m",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--face-fit-trigger-tau",
        dest="face_fit_trigger_tau",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--face-fit-estimator",
        dest="face_fit_estimator",
        type=str,
        choices=("fwd", "geo"),
        default=None,
    )
    parser.add_argument(
        "--noisy-refit-estimator",
        dest="noisy_refit_estimator",
        type=str,
        choices=("ols", "geo", "resid_gtls"),
        default="ols",
    )
    parser.add_argument(
        "--noisy-refit-c-mode",
        dest="noisy_refit_c_mode",
        type=str,
        choices=("diag", "regressor_only"),
        default="regressor_only",
    )
    parser.add_argument(
        "--noisy-refit-one-basis-policy",
        dest="noisy_refit_one_basis_policy",
        type=str,
        choices=("gtls", "geo"),
        default="geo",
    )
    parser.add_argument(
        "--bandproj-score-band-project",
        dest="bandproj_score_band_project",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--bandproj-score-band-min-kc",
        dest="bandproj_score_band_min_kc",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--noisy-column-band-project",
        dest="noisy_column_band_project",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--bandproj-alphabet-poly-prune-max-drops",
        dest="bandproj_alphabet_poly_prune_max_drops",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--bandproj-alphabet-poly-prune-min-keep",
        dest="bandproj_alphabet_poly_prune_min_keep",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--fixed-terms",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--reward-dump",
        dest="reward_dump",
        type=str,
        default="",
    )
    parser.add_argument(
        "--reward-dump-exit-episodes",
        dest="reward_dump_exit_episodes",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--dump-diag",
        dest="dump_diag",
        type=str,
        choices=("on", "off"),
        default="off",
    )
    parser.add_argument(
        "--diag-refit",
        dest="diag_refit",
        type=str,
        choices=("on", "off"),
        default="off",
    )
    parser.add_argument(
        "--rl-refit-reward",
        dest="rl_refit_reward",
        type=str,
        choices=("off", "raw", "neglog"),
        default="off",
    )
    parser.add_argument(
        "--rl-refit-reward-k",
        dest="rl_refit_reward_k",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--rl-refit-reward-budget-s",
        dest="rl_refit_reward_budget_s",
        type=float,
        default=30.0,
    )
    parser.add_argument(
        "--fd-degree-mode",
        dest="fd_degree_mode",
        type=str,
        choices=("our_fd", "literal", "alphabet", "our_fd_high_order"),
        default=FD_MODE,
    )
    parser.add_argument(
        "--fd-degree-offset",
        dest="fd_degree_offset",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--force-refit",
        action="store_true",
    )
    parser.add_argument(
        "--episode-bfgs-refine-top-k",
        dest="episode_bfgs_refine_top_k",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--skip-cmp-b",
        dest="skip_cmp_b",
        type=str,
        default="lt",
    )
    parser.add_argument(
        "--skip-confirm-mode",
        dest="skip_confirm_mode",
        type=str,
        default="guard",
    )
    parser.add_argument(
        "--carry-expr-b",
        dest="carry_expr_b",
        type=str,
        default="off",
        choices=("off", "confirm_row"),
    )
    parser.add_argument(
        "--live-overlay-skip",
        dest="live_overlay_skip",
        type=str,
        default="off",
        choices=("off", "on"),
    )
    parser.add_argument(
        "--live-redraw-run-seed",
        dest="live_redraw_run_seed",
        type=str,
        default="off",
        choices=("off", "seed"),
    )
    parser.add_argument(
        "--live-fire-slot",
        dest="live_fire_slot",
        type=str,
        default="off",
        choices=("off", "parity_cap"),
    )
    parser.add_argument(
        "--live-fire-payload-cap",
        dest="live_fire_payload_cap",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--live-nstate-episodes",
        dest="live_nstate_episodes",
        type=str,
        default="off",
    )
    parser.add_argument(
        "--live-nstate-band",
        dest="live_nstate_band",
        type=str,
        default="off",
        choices=("off", "ceiling", "ceiling_floor"),
    )
    parser.add_argument(
        "--live-dim2-floor-k",
        dest="live_dim2_floor_k",
        type=str,
        default="off",
    )
    parser.add_argument(
        "--live-dim2-fire-floor",
        dest="live_dim2_fire_floor",
        type=str,
        default="off",
        choices=("off", "null_min"),
    )
    parser.add_argument(
        "--nrob-noisy-fire-floor",
        dest="nrob_noisy_fire_floor",
        type=str,
        default="off",
        choices=("off", "null_min"),
    )
    parser.add_argument(
        "--nrob-noisy-fire-floor-k",
        dest="nrob_noisy_fire_floor_k",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--live-multidim-reject-consistent",
        dest="live_multidim_reject_consistent",
        type=str,
        default="off",
        choices=("off", "on"),
    )
    parser.add_argument(
        "--live-multidim-reject-fallback-slack",
        dest="live_multidim_reject_fallback_slack",
        type=str,
        default="off",
    )
    parser.add_argument(
        "--live-multidim-reject-fallback-compose",
        dest="live_multidim_reject_fallback_compose",
        type=str,
        default="off",
        choices=("off", "lstsq_episode", "lstsq_episode_interior"),
    )
    parser.add_argument(
        "--live-multidim-compose-interior-margin",
        dest="live_multidim_compose_interior_margin",
        type=str,
        default="1",
    )
    parser.add_argument(
        "--live-multidim-compose-aic-scale",
        dest="live_multidim_compose_aic_scale",
        type=str,
        default="off",
        choices=("off", "ystd"),
    )
    parser.add_argument(
        "--live-multidim-compose-alphabet",
        dest="live_multidim_compose_alphabet",
        type=str,
        default="episode",
        choices=("episode", "library_spatial", "sr_finals"),
    )
    parser.add_argument(
        "--live-multidim-compose-sr-window",
        dest="live_multidim_compose_sr_window",
        type=str,
        default="run",
        choices=("episode", "run"),
    )
    parser.add_argument(
        "--live-multidim-compose-sr-closure",
        dest="live_multidim_compose_sr_closure",
        type=str,
        default="bases",
        choices=("bases", "bases_divisor"),
    )
    parser.add_argument(
        "--live-multidim-compose-consult",
        dest="live_multidim_compose_consult",
        type=str,
        default="off",
        choices=("off", "one_term", "n_dyn_any"),
    )
    parser.add_argument(
        "--live-multidim-compose-score",
        dest="live_multidim_compose_score",
        type=str,
        default="post_score",
        choices=("post_score", "relative_ystd", "n_ln"),
    )
    parser.add_argument(
        "--live-multidim-consult-scope",
        dest="live_multidim_consult_scope",
        type=str,
        default="full",
        choices=("full", "interior"),
    )
    parser.add_argument(
        "--live-multidim-compose-margin",
        dest="live_multidim_compose_margin",
        type=str,
        default="0",
    )
    parser.add_argument(
        "--live-multidim-reject-promote",
        dest="live_multidim_reject_promote",
        type=str,
        default="off",
        choices=("off", "pre_gate"),
    )
    parser.add_argument(
        "--live-multidim-reject-promote-slack",
        dest="live_multidim_reject_promote_slack",
        type=str,
        default="off",
    )
    parser.add_argument(
        "--live-multidim-reject-skip-scope",
        dest="live_multidim_reject_skip_scope",
        type=str,
        default="stale_only",
        choices=("stale_only", "all_rejected"),
    )
    parser.add_argument(
        "--live-newbest-require-finite-post",
        dest="live_newbest_require_finite_post",
        type=str,
        default="off",
        choices=("off", "on"),
    )
    parser.add_argument(
        "--adopt-propagate",
        dest="adopt_propagate",
        type=str,
        default="off",
    )
    parser.add_argument(
        "--adopt-score-gate",
        dest="adopt_score_gate",
        type=str,
        default="beats_post",
        choices=("off", "beats_post"),
    )
    parser.add_argument(
        "--fire-relstsq-mode",
        dest="fire_relstsq_mode",
        type=str,
        default=None,
        choices=("floor", "always", "always_compose"),
    )
    parser.add_argument(
        "--fire-admit-mode",
        dest="fire_admit_mode",
        type=str,
        default="null_plus",
    )
    parser.add_argument(
        "--admit-margin-k",
        dest="admit_margin_k",
        type=float,
        default=30.0,
    )
    parser.add_argument(
        "--mse-ceiling-mode",
        dest="mse_ceiling_mode",
        type=str,
        default="literal",
    )
    parser.add_argument(
        "--rebfgs-floor-mode",
        dest="rebfgs_floor_mode",
        type=str,
        default="literal",
    )
    parser.add_argument(
        "--gap-mode-b",
        dest="gap_mode_b",
        type=str,
        default="literal",
    )
    parser.add_argument(
        "--sr-cascade-mse-pick-aic-ceiling",
        dest="sr_cascade_mse_pick_aic_ceiling",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--sr-cascade-distraction-aic-floor",
        dest="sr_cascade_distraction_aic_floor",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--sr-diversity-boost-seed-anywhere-ops",
        dest="sr_diversity_boost_seed_anywhere_ops",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--sr-diversity-boost-anywhere-penalty",
        dest="sr_diversity_boost_anywhere_penalty",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--episode-sample-size",
        dest="episode_sample_size",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--sr-census-sibling-harvest",
        dest="sr_census_sibling_harvest",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--denoiser-cache-pkl",
        dest="denoiser_cache_pkl",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--nrob-expr-scoped-denoise",
        dest="nrob_expr_scoped_denoise",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-carry-band",
        dest="nrob_carry_band",
        choices=("literal", "live_floor", "null_fit"),
        default="literal",
    )
    parser.add_argument(
        "--nrob-carry-seed",
        dest="nrob_carry_seed",
        choices=("all_pairs", "sr_finals"),
        default="all_pairs",
    )
    parser.add_argument(
        "--nrob-carry-sr-window",
        dest="nrob_carry_sr_window",
        choices=("run", "episode"),
        default="run",
    )
    parser.add_argument(
        "--nrob-carry-sr-closure",
        dest="nrob_carry_sr_closure",
        choices=("bases", "bases_divisor"),
        default="bases",
    )
    parser.add_argument(
        "--nrob-carry-sr-nonpoly",
        dest="nrob_carry_sr_nonpoly",
        choices=("keep", "drop"),
        default="keep",
    )
    parser.add_argument(
        "--nrob-carry-sr-guard",
        dest="nrob_carry_sr_guard",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-sr-core-credit",
        dest="nrob_sr_core_credit",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-sr-emit-route",
        dest="nrob_sr_emit_route",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-residual-product-notes",
        dest="nrob_noisy_residual_product_notes",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-residual-score",
        dest="nrob_noisy_hf_sr_residual_score",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sibling-divisor-closure",
        dest="nrob_noisy_hf_sibling_divisor_closure",
        choices=("off", "atoms", "full"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-sr-seed-divisor-closure",
        dest="nrob_noisy_sr_seed_divisor_closure",
        choices=("off", "atoms", "full"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-sr-seed-divisor-scope",
        dest="nrob_noisy_sr_seed_divisor_scope",
        choices=("full_arm", "pre_clear"),
        default="full_arm",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sibling-breadth",
        dest="nrob_noisy_hf_sibling_breadth",
        choices=("2", "4", "8", "all"),
        default="2",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sibling-gate-ref",
        dest="nrob_noisy_hf_sibling_gate_ref",
        choices=("carry_stamp", "sr_self"),
        default="carry_stamp",
    )
    parser.add_argument(
        "--nrob-noisy-hf-pool-gap-relax",
        dest="nrob_noisy_hf_pool_gap_relax",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-coord-suppress",
        dest="nrob_noisy_hf_sr_coord_suppress",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-mul-mutation-bias",
        dest="nrob_noisy_hf_sr_mul_mutation_bias",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-search-volume",
        dest="nrob_noisy_hf_sr_search_volume",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-denoise-column-cleanup",
        dest="nrob_noisy_hf_sr_denoise_column_cleanup",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-decode-temperature",
        dest="nrob_noisy_hf_sr_decode_temperature",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-uhat-denoise-refine",
        dest="nrob_noisy_hf_sr_uhat_denoise_refine",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-denoiser-cache-isolate",
        dest="nrob_denoiser_cache_isolate",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-array-dims",
        dest="nrob_array_dims",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-uhat-refine-wrap-gate",
        dest="nrob_uhat_refine_wrap_gate",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-uhat-refine-wrap-z-tau",
        dest="nrob_uhat_refine_wrap_z_tau",
        type=float,
        default=3.0,
    )
    parser.add_argument(
        "--nrob-uhat-refine-wrap-r-tau",
        dest="nrob_uhat_refine_wrap_r_tau",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--nrob-uhat-refine-wrap-field",
        dest="nrob_uhat_refine_wrap_field",
        choices=("cropped", "uncropped", "raw"),
        default="cropped",
    )
    parser.add_argument(
        "--nrob-uhat-refine-wrap-skip",
        dest="nrob_uhat_refine_wrap_skip",
        choices=("keep_upstream", "refd_unrefined"),
        default="keep_upstream",
    )
    parser.add_argument(
        "--nrob-uhat-refine-surface",
        dest="nrob_uhat_refine_surface",
        choices=("spectral_wiener", "n2_raw_whiteness"),
        default="spectral_wiener",
    )
    parser.add_argument(
        "--nrob-n2-pad-follow-wrap",
        dest="nrob_n2_pad_follow_wrap",
        choices=("off", "t_reflect"),
        default="off",
    )
    parser.add_argument(
        "--nrob-n2-pad-width-frac",
        dest="nrob_n2_pad_width_frac",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--nrob-n2-spec-admit",
        dest="nrob_n2_spec_admit",
        choices=("off", "r_edge", "twin", "none_only"),
        default="off",
    )
    parser.add_argument(
        "--nrob-n2-spec-admit-z",
        dest="nrob_n2_spec_admit_z",
        type=float,
        default=3.0,
    )
    parser.add_argument(
        "--nrob-uhat-refine-hf-guard-rho",
        dest="nrob_uhat_refine_hf_guard_rho",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--nrob-uhat-refine-hf-guard-fallback",
        dest="nrob_uhat_refine_hf_guard_fallback",
        choices=("wiener", "upstream"),
        default="wiener",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-uhat-ws-hybrid",
        dest="nrob_noisy_hf_sr_uhat_ws_hybrid",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-uhat-midband-diffusivity",
        dest="nrob_noisy_hf_sr_uhat_midband_diffusivity",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-uhat-axis-anisotropy",
        dest="nrob_noisy_hf_sr_uhat_axis_anisotropy",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-denoise-train-deriv-midband",
        dest="nrob_noisy_hf_sr_denoise_train_deriv_midband",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-denoise-train-deriv-midband-warmup",
        dest="nrob_noisy_hf_sr_denoise_train_deriv_midband_warmup",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-denoise-train-deriv-midband-field-clamp-lambda",
        dest="nrob_noisy_hf_sr_denoise_train_deriv_midband_field_clamp_lambda",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-residual-guided-select",
        dest="nrob_noisy_hf_sr_residual_guided_select",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-band-final-resid-weight",
        dest="nrob_band_final_resid_weight",
        choices=("shaped", "uniform"),
        default="shaped",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-residual-dual-hypothesis-protect",
        dest="nrob_noisy_hf_sr_residual_dual_hypothesis_protect",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-dual-hyp-atoms-pick-pressure",
        dest="nrob_noisy_hf_sr_dual_hyp_atoms_pick_pressure",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-dual-hyp-atoms-prepick-protect",
        dest="nrob_dual_hyp_atoms_prepick_protect",
        choices=("all", "top1", "none"),
        default="all",
    )
    parser.add_argument(
        "--nrob-dual-hyp-same-scorer",
        dest="nrob_dual_hyp_same_scorer",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-dual-hyp-winner-apply-commit",
        dest="nrob_noisy_hf_sr_dual_hyp_winner_apply_commit",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-eiv-uhat-target-aic-pick",
        dest="nrob_noisy_hf_sr_eiv_uhat_target_aic_pick",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-committed-atoms-hygiene",
        dest="nrob_noisy_hf_sr_committed_atoms_hygiene",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-eiv-lambda-unit-scale-pick",
        dest="nrob_noisy_hf_sr_eiv_lambda_unit_scale_pick",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-eiv-lambda-unit-scale-co-hygiene",
        dest="nrob_noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-organic-product-ledger-merge",
        dest="nrob_noisy_hf_sr_organic_product_ledger_merge",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-clear-product-prefer-state-order1",
        dest="nrob_noisy_hf_sr_clear_product_prefer_state_order1",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-product-protect-residual-clear-order2-coprod",
        dest="nrob_noisy_hf_sr_product_protect_residual_clear_order2_coprod",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-post-unit-scale-beta-recover-aic",
        dest="nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-post-product-recover-order2-column-whiten-refit",
        dest="nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-post-product-order2-whiten-adopt-freeze-prefer",
        dest="nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-post-product-order2-whiten-aic-rank-no-freeze-prefer",
        dest="nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-post-product-order2-whiten-order2-rank-soft-aic",
        dest="nrob_noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-multiterm-emitted-offer",
        dest="nrob_noisy_hf_sr_multiterm_emitted_offer",
        choices=("off", "on", "compete"),
        default="off",
    )
    parser.add_argument(
        "--nrob-multiterm-compete-tie",
        dest="nrob_multiterm_compete_tie",
        choices=("full", "clear"),
        default="full",
    )
    parser.add_argument(
        "--nrob-multiterm-oob-gate",
        dest="nrob_multiterm_oob_gate",
        choices=("label", "support", "full_win"),
        default="label",
    )
    parser.add_argument(
        "--nrob-noisy-block-cv-drop",
        dest="nrob_noisy_block_cv_drop",
        choices=("off", "x_slab", "t_slab"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-holdout-prune",
        dest="nrob_noisy_holdout_prune",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-sr-refit-min-keep-1",
        dest="nrob_noisy_sr_refit_min_keep_1",
        choices=("off", "on", "noise_gated"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-sr-refit-min-keep-floor",
        dest="nrob_noisy_sr_refit_min_keep_floor",
        choices=("off", "noise_ratio"),
        default="off",
    )
    parser.add_argument(
        "--nrob-sr-refit-floor-ref",
        dest="nrob_sr_refit_floor_ref",
        choices=("rmin", "target_mad", "target_stopband", "sat_mse"),
        default="rmin",
    )
    parser.add_argument(
        "--nrob-sr-refit-floor-mad-k",
        dest="nrob_sr_refit_floor_mad_k",
        type=int,
        choices=(2, 3),
        default=2,
    )
    parser.add_argument(
        "--nrob-noisy-sr-refit-floor-rmin",
        dest="nrob_noisy_sr_refit_floor_rmin",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--nrob-band-final-rescore",
        dest="nrob_band_final_rescore",
        choices=("off", "shared_ctx", "own_ep"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-mse-ceiling",
        dest="nrob_noisy_hf_mse_ceiling",
        choices=("off", "hf_floor"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-carry-off",
        dest="nrob_noisy_carry_off",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-field-gates",
        dest="nrob_noisy_field_gates",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-sr-final-c-mode",
        dest="nrob_noisy_sr_final_c_mode",
        choices=("inherit", "diag"),
        default="inherit",
    )
    parser.add_argument(
        "--nrob-noisy-carry-relabel-ineligible",
        dest="nrob_noisy_carry_relabel_ineligible",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-halt-final-pick",
        dest="nrob_noisy_halt_final_pick",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--episode-keep-sr-support-stamp",
        dest="episode_keep_sr_support_stamp",
        choices=("off", "subset"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-order4-pass2-when-multiterm",
        dest="nrob_noisy_hf_sr_order4_pass2_when_multiterm",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-clear-product-prune-protect",
        dest="nrob_noisy_hf_sr_clear_product_prune_protect",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-force-drop-nonprotected-clear-products",
        dest="nrob_noisy_hf_sr_force_drop_nonprotected_clear_products",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-force-drop-nonprotected-clear-atoms",
        dest="nrob_noisy_hf_sr_force_drop_nonprotected_clear_atoms",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-post-drop-fullgrid-relstsq",
        dest="nrob_noisy_hf_sr_post_drop_fullgrid_relstsq",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-noisy-hf-sr-post-drop-resid-gtls-relstsq",
        dest="nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-carry-band-q",
        dest="nrob_carry_band_q",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--nrob-carry-band-final",
        dest="nrob_carry_band_final",
        choices=("off", "band_first"),
        default="off",
    )
    parser.add_argument(
        "--nrob-carry-band-final-pool",
        dest="nrob_carry_band_final_pool",
        choices=("pass2", "both", "both_md"),
        default="pass2",
    )
    parser.add_argument(
        "--nrob-carry-band-final-rule",
        dest="nrob_carry_band_final_rule",
        choices=("fit_gap", "mse_over_null", "aic"),
        default="fit_gap",
    )
    parser.add_argument(
        "--nrob-compose-band-stash",
        dest="nrob_compose_band_stash",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-carry-band-w-hi",
        dest="nrob_carry_band_w_hi",
        type=float,
        default=4.0,
    )
    parser.add_argument(
        "--nrob-carry-band-w-lo",
        dest="nrob_carry_band_w_lo",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--nrob-carry-md-reject",
        dest="nrob_carry_md_reject",
        choices=("off", "count", "aic_drop1"),
        default="off",
    )
    parser.add_argument(
        "--nrob-full-grid-estimator-stamp",
        dest="nrob_full_grid_estimator_stamp",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-full-grid-lowpass-stamp",
        dest="nrob_full_grid_lowpass_stamp",
        choices=("off", "lp_full", "lp_mask"),
        default="off",
    )
    parser.add_argument(
        "--nrob-census-names",
        dest="nrob_census_names",
        choices=("fixed", "payload"),
        default="fixed",
    )
    parser.add_argument(
        "--nrob-expr-scoped-select",
        dest="nrob_expr_scoped_select",
        choices=_NROB_EXPR_SCOPED_SELECTS,
        default="consistent_else_pass1",
    )
    parser.add_argument(
        "--nrob-shared-aic-ctx",
        dest="nrob_shared_aic_ctx",
        choices=_NROB_SHARED_AIC_CTX,
        default="crop",
    )
    parser.add_argument(
        "--nrob-shared-aic-tie",
        dest="nrob_shared_aic_tie",
        choices=_NROB_SHARED_AIC_TIE,
        default="pass1",
    )
    parser.add_argument(
        "--nrob-edge-crop",
        dest="nrob_edge_crop",
        choices=_NROB_EDGE_CROP_CHOICES,
        default="off",
    )
    parser.add_argument(
        "--nrob-edge-crop-k",
        dest="nrob_edge_crop_k",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--nrob-edge-crop-scope",
        dest="nrob_edge_crop_scope",
        choices=_NROB_EDGE_CROP_SCOPES,
        default="pass2",
    )
    parser.add_argument(
        "--nrob-edge-crop-level",
        dest="nrob_edge_crop_level",
        choices=_NROB_EDGE_CROP_LEVELS,
        default="off",
    )
    parser.add_argument(
        "--nrob-edge-crop-rule",
        dest="nrob_edge_crop_rule",
        choices=_NROB_EDGE_CROP_RULES,
        default="kmed",
    )
    parser.add_argument(
        "--nrob-edge-crop-z",
        dest="nrob_edge_crop_z",
        type=float,
        default=3.0,
    )
    parser.add_argument(
        "--nrob-edge-crop-position",
        dest="nrob_edge_crop_position",
        choices=("pre_refresh", "post_refresh"),
        default="pre_refresh",
    )
    parser.add_argument(
        "--nrob-edge-crop-2d",
        dest="nrob_edge_crop_2d",
        choices=("off", "on"),
        default="off",
    )
    parser.add_argument(
        "--nrob-edge-crop-cap-frac",
        dest="nrob_edge_crop_cap_frac",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--term-select",
        dest="term_select_mode",
        choices=("policy", "random"),
        default="policy",
    )
    parser.add_argument(
        "--sr-aic-rank-mode",
        dest="sr_aic_rank_mode",
        type=str,
        default=None,
        choices=("literal", "n_ln"),
    )
    parser.add_argument(
        "--mech-cmp-holdout-frac",
        dest="mech_cmp_holdout_frac",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--mech-cmp-holdout-apply",
        dest="mech_cmp_holdout_apply",
        type=str,
        default=None,
        choices=("both", "adopt_only"),
    )
    parser.add_argument(
        "--mech-final-holdout-cmp",
        dest="mech_final_holdout_cmp",
        action="store_true",
    )
    parser.add_argument(
        "--mech-cmp-holdout-margin",
        dest="mech_cmp_holdout_margin",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--mech-guard-scope",
        dest="mech_guard_scope",
        type=str,
        default=None,
        choices=("always", "multi_atom"),
    )
    parser.add_argument(
        "--mech-ban-tan",
        dest="mech_ban_tan",
        action="store_true",
    )
    parser.add_argument(
        "--mech-ban-unary",
        dest="mech_ban_unary",
        action="store_true",
    )
    parser.add_argument(
        "--mech-fd-acc4",
        dest="mech_fd_acc4",
        action="store_true",
    )
    parser.add_argument(
        "--mech-halt-multiterm",
        dest="mech_halt_multiterm",
        action="store_true",
    )
    parser.add_argument(
        "--mech-sparse-aic-slack",
        dest="mech_sparse_aic_slack",
        type=float,
        default=MECH_HALT_SPARSE_AIC_SLACK,
    )
    parser.add_argument(
        "--mech-multinomial-refit",
        dest="mech_multinomial_refit",
        action="store_true",
    )
    parser.add_argument(
        "--mech-refit-tau",
        dest="mech_refit_tau",
        type=float,
        default=MECH_MREFIT_TAU,
    )
    parser.add_argument(
        "--mech-census-harvest",
        dest="mech_census_harvest",
        type=str,
        default="off",
        choices=MECH_CENSUS_HARVEST_CHOICES,
    )
    parser.add_argument(
        "--mech-census-maxdeg",
        dest="mech_census_maxdeg",
        type=_arg_mech_census_maxdeg,
        default=MECH_CENSUS_MAXDEG_DEFAULT,
    )
    parser.add_argument(
        "--mech-harvest-state-closure",
        dest="mech_harvest_state_closure",
        type=str,
        default="off",
        choices=MECH_HARVEST_STATE_CLOSURE_CHOICES,
    )
    parser.add_argument(
        "--mech-harvest-closure-maxdeg",
        dest="mech_harvest_closure_maxdeg",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--mech-census-capture-tier",
        dest="mech_census_capture_tier",
        type=str,
        default=MECH_CENSUS_CAPTURE_TIER_DEFAULT,
        choices=MECH_CENSUS_CAPTURE_TIER_CHOICES,
    )
    parser.add_argument(
        "--mech-census-const",
        dest="mech_census_const",
        type=str,
        default=MECH_CENSUS_CONST_DEFAULT,
        choices=MECH_CENSUS_CONST_CHOICES,
    )
    parser.add_argument(
        "--structure-admit-pos-frac-pow",
        dest="structure_admit_pos_frac_pow",
        type=str,
        default="off",
        choices=("off", "on"),
    )
    parser.add_argument(
        "--rl-state-exempt-order",
        dest="rl_state_exempt_order",
        type=str,
        default="off",
        choices=("off", "spare", "spare_noraise"),
    )
    parser.add_argument(
        "--rl-coord-mode",
        dest="rl_coord_mode",
        type=str,
        default="absorb",
        choices=("absorb", "nonabsorb"),
    )
    parser.add_argument(
        "--rl-min-terms-nstate",
        dest="rl_min_terms_nstate",
        type=int,
        default=None,
        choices=(2, 4, 5, 6),
    )
    parser.add_argument(
        "--parent-draw",
        dest="parent_draw",
        type=str,
        default="off",
        choices=("off", "greedy_sigma"),
    )
    parser.add_argument(
        "--parent-k",
        dest="parent_k",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--parent-degree",
        dest="parent_degree",
        type=str,
        default="sr",
        choices=("sr", "2", "3", "plus1"),
    )
    parser.add_argument(
        "--frozen-bags",
        dest="frozen_bags",
        type=str,
        default="off",
        choices=("off", "p0", "p1"),
    )
    parser.add_argument(
        "--parent0-b",
        dest="parent0_b",
        type=str,
        default="uniform",
        choices=("uniform", "greedy"),
    )
    parser.add_argument(
        "--cover-b",
        dest="cover_b",
        type=str,
        default="overlap",
        choices=("overlap", "disjoint"),
    )
    parser.add_argument(
        "--census-records-merge",
        dest="census_records_merge",
        type=str,
        default="off",
        choices=CENSUS_RECORDS_MERGE_CHOICES,
    )
    parser.add_argument(
        "--per-set-harvest",
        dest="per_set_harvest",
        type=str,
        default="off",
        choices=PER_SET_HARVEST_CHOICES,
    )
    parser.add_argument(
        "--reject-b",
        dest="reject_b",
        type=str,
        default=REJECT_DEFAULT,
        choices=REJECT_CHOICES,
    )
    parser.add_argument(
        "--per-set-borrow",
        dest="per_set_borrow",
        type=str,
        default="off",
        choices=("off", "sibling_all"),
    )
    parser.add_argument(
        "--expand-bound",
        dest="expand_bound",
        type=str,
        default="cap",
        choices=("cap", "off"),
    )
    parser.add_argument(
        "--null-margin-k-b",
        dest="null_margin_k_b",
        type=float,
        default=NULL_MARGIN_K_DEFAULT,
    )
    parser.add_argument(
        "--resid-margin-b",
        dest="resid_margin_b",
        type=float,
        default=RESID_MARGIN_DEFAULT,
    )
    parser.add_argument(
        "--state-closure-b",
        dest="state_closure_b",
        type=str,
        default="off",
        choices=("off", "n_state"),
    )
    parser.add_argument(
        "--closure-json",
        dest="closure_json",
        type=str,
        default="",
    )
    parser.add_argument(
        "--group-order-b",
        dest="group_order_b",
        type=str,
        default="alpha",
        choices=("alpha", "reward"),
    )
    parser.add_argument(
        "--record-flatten", dest="record_flatten", type=str, default="off", choices=("off", "deg16")
    )
    parser.add_argument(
        "--child-timeout-s",
        dest="child_timeout_s",
        type=float,
        default=CHILD_TIMEOUT_S_DEFAULT,
    )
    parser.add_argument(
        "--prune-order-b",
        dest="prune_order_b",
        type=str,
        default=PRUNE_ORDER_DEFAULT,
        choices=PRUNE_ORDER_CHOICES,
    )
    parser.add_argument(
        "--prune-delta-b",
        dest="prune_delta_b",
        type=float,
        default=PRUNE_DELTA_DEFAULT,
    )
    parser.add_argument(
        "--prune-swap-rounds-b",
        dest="prune_swap_rounds_b",
        type=int,
        default=PRUNE_SWAP_ROUNDS_DEFAULT,
    )
    parser.add_argument(
        "--prune-log-mult-b",
        dest="prune_log_mult_b",
        type=float,
        default=PRUNE_LOG_MULT_DEFAULT,
    )
    parser.add_argument(
        "--cap-borrow-b",
        dest="cap_borrow_b",
        type=str,
        default="off",
        choices=("off", "other", "other_same", "same_merge"),
    )
    parser.add_argument(
        "--group-fallback",
        dest="group_fallback",
        type=str,
        default=GROUP_FALLBACK_DEFAULT,
        choices=GROUP_FALLBACK_CHOICES,
    )
    parser.add_argument(
        "--harvest-unify",
        dest="harvest_unify",
        type=str,
        default="off",
        choices=HARVEST_UNIFY_CHOICES,
    )
    parser.add_argument(
        "--harvest-group-cap",
        dest="harvest_group_cap",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--dual-pool-b", dest="dual_pool_b", type=str, default="off", choices=DUAL_POOL_CHOICES
    )
    parser.add_argument(
        "--harvest-child-threads",
        dest="harvest_child_threads",
        type=int,
        default=HARVEST_CHILD_THREADS_DEFAULT,
    )
    parser.add_argument(
        "--isolate-accepted-stop",
        dest="isolate_accepted_stop",
        type=str,
        default="off",
        choices=ISOLATE_ACCEPTED_STOP_CHOICES,
    )
    parser.add_argument(
        "--full-grid-score-stream",
        dest="full_grid_score_stream",
        type=str,
        default="off",
        choices=("off", "on", "parity"),
    )
    parser.add_argument(
        "--full-grid-score-chunk",
        dest="full_grid_score_chunk",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--parity-log",
        dest="parity_log",
        type=str,
        default="",
    )
    parser.add_argument(
        "--stlsq-drop-b",
        dest="stlsq_drop_b",
        type=str,
        default=STLSQ_DROP_DEFAULT,
    )
    parser.add_argument(
        "--mech-stlsq-divisor-readmit",
        dest="mech_stlsq_divisor_readmit",
        type=str,
        default="off",
        choices=MECH_STLSQ_DIVISOR_READMIT_CHOICES,
    )
    parser.add_argument(
        "--mech-stlsq-readmit-accept",
        dest="mech_stlsq_readmit_accept",
        type=str,
        default=MECH_STLSQ_READMIT_ACCEPT_DEFAULT,
        choices=MECH_STLSQ_READMIT_ACCEPT_CHOICES,
    )
    parser.add_argument(
        "--mech-stlsq-readmit-cap",
        dest="mech_stlsq_readmit_cap",
        type=str,
        default=MECH_STLSQ_READMIT_CAP_DEFAULT,
        choices=MECH_STLSQ_READMIT_CAP_CHOICES,
    )
    parser.add_argument(
        "--sr-col-keep", dest="sr_col_keep", type=str, default="off", choices=SR_COL_KEEP_CHOICES
    )
    parser.add_argument(
        "--parent-seed",
        dest="parent_seed",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--mech-sr-structure-refit",
        dest="mech_sr_structure_refit",
        type=str,
        default="off",
        choices=MECH_SR_STRUCTURE_REFIT_CHOICES,
    )
    parser.add_argument(
        "--mech-sr-structure-score",
        dest="mech_sr_structure_score",
        type=str,
        default=MECH_SR_STRUCTURE_SCORE_DEFAULT,
        choices=MECH_SR_STRUCTURE_SCORE_CHOICES,
    )
    parser.add_argument(
        "--mech-sr-structure-k-unary",
        dest="mech_sr_structure_k_unary",
        type=float,
        default=MECH_SR_STRUCTURE_K_UNARY_DEFAULT,
    )
    parser.add_argument(
        "--mech-sr-structure-max-bases",
        dest="mech_sr_structure_max_bases",
        type=int,
        default=MECH_SR_STRUCTURE_MAX_BASES_DEFAULT,
    )
    parser.add_argument(
        "--mech-sr-structure-max-atoms",
        dest="mech_sr_structure_max_atoms",
        type=int,
        default=MECH_SR_STRUCTURE_MAX_ATOMS_DEFAULT,
    )
    parser.add_argument(
        "--mech-sr-structure-budget-s",
        dest="mech_sr_structure_budget_s",
        type=float,
        default=MECH_SR_STRUCTURE_BUDGET_S_DEFAULT,
    )
    parser.add_argument(
        "--mech-sr-structure-atom-budget-s",
        dest="mech_sr_structure_atom_budget_s",
        type=float,
        default=MECH_SR_STRUCTURE_ATOM_BUDGET_S_DEFAULT,
    )
    parser.add_argument(
        "--mech-sr-structure-span-dump",
        dest="mech_sr_structure_span_dump",
        type=str,
        default="",
    )
    parser.add_argument(
        "--mech-sr-structure-on-checkpoint",
        dest="mech_sr_structure_on_checkpoint",
        type=str,
        default="off",
        choices=("off", "on"),
    )
    parser.add_argument(
        "--compose-refit-guard-b",
        dest="compose_refit_guard_b",
        type=str,
        default="off",
        choices=("off", "on"),
    )
    parser.add_argument(
        "--compose-pre-rank",
        dest="compose_pre_rank",
        type=str,
        default="off",
        choices=("off", "on"),
    )
    parser.add_argument(
        "--compose-budget-scope-b",
        dest="compose_budget_scope_b",
        type=str,
        default="target",
        choices=("target", "call"),
    )
    parser.add_argument(
        "--compose-tiny-drop-b",
        dest="compose_tiny_drop_b",
        type=str,
        default="raw",
        choices=("raw", "contrib"),
    )
    parser.add_argument(
        "--compose-tiny-tau-b",
        dest="compose_tiny_tau_b",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--md-effective-terms",
        dest="md_effective_terms",
        type=str,
        default="off",
        choices=("off", "contrib", "aic_drop1"),
    )
    parser.add_argument(
        "--md-effective-tau",
        dest="md_effective_tau",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--drop1-score",
        dest="drop1_score",
        type=str,
        default="aic",
        choices=("aic", "aic_rel"),
    )
    parser.add_argument(
        "--drop1-margin",
        dest="drop1_margin",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--md-fire-confirm-reject",
        dest="md_fire_confirm_reject",
        type=str,
        default="off",
        choices=("off", "on"),
    )
    parser.add_argument(
        "--compose-ratio-log-b",
        dest="compose_ratio_log_b",
        type=str,
        default="",
    )
    parser.add_argument(
        "--md-compose-min-keep",
        dest="md_compose_min_keep",
        type=str,
        default="off",
        choices=("off", "1"),
    )
    parser.add_argument(
        "--md-compose-improve-eps",
        dest="md_compose_improve_eps",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--compose-context-dump-b",
        dest="compose_context_dump_b",
        type=str,
        default="",
    )
    parser.add_argument(
        "--sr-cascade-fire-residual-deflate",
        dest="sr_cascade_fire_residual_deflate",
        type=str,
        default="off",
        choices=("off", "on"),
    )
    parser.add_argument(
        "--sr-cascade-fire-residual-deflate-max-peels",
        dest="sr_cascade_fire_residual_deflate_max_peels",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--sr-cascade-fire-residual-deflate-base",
        dest="sr_cascade_fire_residual_deflate_base",
        type=str,
        default=None,
        choices=("top1_finite_aic", "best_library_support"),
    )
    parser.add_argument(
        "--peel-residual-grid",
        dest="peel_residual_grid",
        type=str,
        default="off",
        choices=("off", "full"),
    )
    parser.add_argument(
        "--peel-compose",
        dest="peel_compose",
        type=str,
        default="off",
        choices=("off", "on"),
    )
    parser.add_argument(
        "--rss-watchdog-gb",
        dest="rss_watchdog_gb",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--aic-expand-guard",
        dest="aic_expand_guard",
        type=str,
        default="off",
        choices=("off", "on"),
    )
    parser.add_argument(
        "--aic-expand-cap",
        dest="aic_expand_cap",
        type=int,
        default=20000,
    )
    parser.add_argument(
        "--bound-k-b",
        dest="bound_k_b",
        type=str,
        default="unexpanded",
        choices=("unexpanded", "cap_plus_1"),
    )
    parser.add_argument(
        "--bound-log-b",
        dest="bound_log_b",
        type=str,
        default="",
    )
    parser.add_argument(
        "--expand-scope-b",
        dest="expand_scope_b",
        type=str,
        default="aic",
        choices=("aic", "aic_parse", "all"),
    )
    parser.add_argument(
        "--parse-fallback-b",
        dest="parse_fallback_b",
        type=str,
        default="skip",
        choices=("skip", "unexpanded_args"),
    )
    parser.add_argument(
        "--parse-log-b",
        dest="parse_log_b",
        type=str,
        default="",
    )
    parser.add_argument(
        "--mech-census-seed-mode",
        dest="mech_census_seed_mode",
        type=str,
        default=MECH_CENSUS_SEED_MODE_DEFAULT,
        choices=MECH_CENSUS_SEED_MODE_CHOICES,
    )
    parser.add_argument(
        "--mech-sr-min-episode-support",
        dest="mech_sr_min_episode_support",
        type=int,
        default=MECH_SR_MIN_EPISODE_SUPPORT_DEFAULT,
    )
    parser.add_argument(
        "--mech-sr-harvest-recurse",
        dest="mech_sr_harvest_recurse",
        type=str,
        default=MECH_SR_HARVEST_RECURSE_DEFAULT,
        choices=MECH_SR_HARVEST_RECURSE_CHOICES,
    )
    parser.add_argument(
        "--mech-harvest-cross-target",
        dest="mech_harvest_cross_target",
        type=str,
        default="off",
        choices=MECH_HARVEST_CROSS_TARGET_CHOICES,
    )
    parser.add_argument(
        "--mech-interior-margin",
        dest="mech_interior_margin",
        type=str,
        default="off",
        choices=MECH_INTERIOR_MARGIN_CHOICES,
    )
    parser.add_argument(
        "--mech-interior-xy",
        dest="mech_interior_xy",
        type=int,
        default=MECH_INTERIOR_XY_DEFAULT,
    )
    parser.add_argument(
        "--mech-interior-scope",
        dest="mech_interior_scope",
        type=str,
        default=MECH_INTERIOR_SCOPE_DEFAULT,
        choices=MECH_INTERIOR_SCOPE_CHOICES,
    )
    parser.add_argument(
        "--mech-simplify-rel",
        dest="mech_simplify_rel",
        type=str,
        default=MECH_SIMPLIFY_REL_DEFAULT,
        choices=MECH_SIMPLIFY_REL_CHOICES,
    )
    parser.add_argument(
        "--mech-simplify-aniso",
        dest="mech_simplify_aniso",
        type=float,
        default=MECH_SIMPLIFY_ANISO_DEFAULT,
    )
    parser.add_argument(
        "--mech-simplify-rel-scope",
        dest="mech_simplify_rel_scope",
        type=str,
        default=MECH_SIMPLIFY_REL_SCOPE_DEFAULT,
        choices=MECH_SIMPLIFY_REL_SCOPE_CHOICES,
    )
    parser.add_argument(
        "--mech-simplify-aniso-cols",
        dest="mech_simplify_aniso_cols",
        type=str,
        default=MECH_SIMPLIFY_ANISO_COLS_DEFAULT,
        choices=MECH_SIMPLIFY_ANISO_COLS_CHOICES,
    )
    parser.add_argument(
        "--full-rl",
        action="store_true",
    )
    parser.add_argument(
        "--rl-episodes",
        type=int,
        default=CORE_LIVE_RL_EPISODES,
    )
    parser.add_argument(
        "--mech-shape-gate",
        dest="mech_shape_gate",
        action="store_true",
        default=CORE_MECH_SHAPE_GATE,
    )
    parser.add_argument(
        "--no-mech-shape-gate",
        dest="mech_shape_gate",
        action="store_false",
    )
    parser.add_argument(
        "--bfgs_refinement_mode",
        type=str,
        default=DEFAULT_BFGS_MODE,
        choices=BFGS_REFINEMENT_MODES,
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path(
            "outputs/"
            "summary_force_fire.json"
        ),
    )
    for _flag in HIT_FLAGS:
        parser.add_argument(
            _flag,
            dest=_flag.lstrip("-").replace("-", "_"),
            type=str,
            default="off",
            choices=HIT_CHOICES,
        )
    parser.add_argument(
        "--unary-zero-floor-margin",
        dest="unary_zero_floor_margin",
        type=_unary_zero_floor_margin_arg,
        default="off",
    )
    parser.add_argument(
        "--keep-poly-score",
        dest="keep_poly_score",
        type=str,
        default=KEEP_POLY_SCORE_DEFAULT,
        choices=KEEP_POLY_SCORE_CHOICES,
    )
    parser.add_argument(
        "--ungate-sr-final-feed",
        dest="ungate_sr_final_feed",
        type=str,
        default="off",
        choices=UNGATE_SR_FINAL_FEED_CHOICES,
    )
    parser.add_argument(
        "--ungate-sr-final-scope",
        dest="ungate_sr_final_scope",
        type=str,
        default="ungate_only",
        choices=UNGATE_SR_FINAL_SCOPE_CHOICES,
    )
    parser.add_argument(
        "--ungate-sr-final-support",
        dest="ungate_sr_final_support",
        type=str,
        default="1",
        choices=UNGATE_SR_FINAL_SUPPORT_CHOICES,
    )
    parser.add_argument(
        "--ungate-sr-final-base-cap",
        dest="ungate_sr_final_base_cap",
        type=str,
        default="24",
        choices=UNGATE_SR_FINAL_BASE_CAP_CHOICES,
    )
    parser.add_argument(
        "--ungate-sr-final-rank",
        dest="ungate_sr_final_rank",
        type=str,
        default="len_complexity",
        choices=UNGATE_SR_FINAL_RANK_CHOICES,
    )
    parser.add_argument(
        "--pre-residual-head-retune-b",
        dest="pre_residual_head_retune_b",
        type=str,
        default="off",
        choices=("off", "on"),
    )
    parser.add_argument(
        "--pre-residual-head-retune-aic-margin",
        dest="pre_residual_head_retune_aic_margin",
        type=str,
        default="1e-9",
        choices=("1e-9", "2.0"),
    )
    return parser


SINGLE_SETTING_FREE_SWITCHES = frozenset(
    {"pde", "output_json", "mdbench_npz", "noisy_npz", "denoiser_cache_pkl"}
)


def _require_single_setting(parser, args) -> None:
    given = vars(args)
    settings_file = Path(__file__).resolve().parent / "settings" / "default.json"
    settings = json.loads(settings_file.read_text(encoding="utf-8"))
    tokens = list(settings["noisy" if given.get("noisy_npz") else "clean"])
    expected = vars(parser.parse_args(tokens + ["--pde", str(given.get("pde"))]))
    differing = sorted(
        name
        for name, value in given.items()
        if name not in SINGLE_SETTING_FREE_SWITCHES and value != expected.get(name)
    )
    if differing:
        raise SystemExit(
            "ReinSymPDE implements the single setting stored in settings/default.json; "
            "other values are not supported for: " + ", ".join(differing)
        )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _require_single_setting(parser, args)
    _write_hit_envs(args)
    _write_unary_zero_floor_margin_env(args)
    _write_keep_poly_score_env(args)
    _write_sr_final_feed_envs(args)
    _write_sr_final_rank_envs(args)
    _write_pre_residual_head_retune_envs(args)


    n_modes = (
        int(bool(args.all))
        + int(bool(args.all_2d))
        + int(bool(args.all_3d))
        + int(bool(args.all_source_free))
        + int(args.pde is not None)
    )
    if n_modes != 1:
        parser.error(
            "use exactly one of --all, --all-2d, --all-3d, "
            "--all-source-free, or --pde"
        )
    fixed_terms_override: list[str] | None = None
    if (args.noisy_npz is None) != (args.noisy_loss_profile is None):
        parser.error(
            "--noisy-npz and --noisy-loss-profile must be set together"
        )
    if args.noisy_loss_profile == "freq_hf" and (
        args.freq_hf_spectral_weight is None
        or args.freq_hf_deriv_hf_weight is None
    ):
        parser.error(
            "freq_hf requires --freq-hf-spectral-weight and "
            "--freq-hf-deriv-hf-weight"
        )
    if args.noisy_loss_profile == "freq_lowfit" and (
        args.freq_hf_spectral_weight is None
    ):
        parser.error("freq_lowfit requires --freq-hf-spectral-weight")
    if args.noisy_loss_profile == "freq_hf_full" and (
        args.freq_hf_spectral_weight is None
    ):
        parser.error("freq_hf_full requires --freq-hf-spectral-weight")
    if args.noisy_loss_profile == "freq_lowfit_full" and (
        args.freq_hf_spectral_weight is None
    ):
        parser.error("freq_lowfit_full requires --freq-hf-spectral-weight")
    if (
        str(getattr(args, "freq_dcfair_mode", "off") or "off") != "off"
        and args.noisy_loss_profile not in ("freq_lowfit", "freq_lowfit_full")
    ):
        parser.error(
            "--freq-dcfair-mode requires --noisy-loss-profile "
            "freq_lowfit or freq_lowfit_full"
        )
    if (
        str(getattr(args, "freq_hf_full_fade", "off") or "off") == "out"
        and args.noisy_loss_profile != "freq_hf_full"
    ):
        parser.error(
            "--freq-hf-full-fade out requires --noisy-loss-profile freq_hf_full"
        )
    _w_dlow_cli = getattr(args, "freq_deriv_lowband_weight", None)
    if (
        args.all or args.all_2d or args.all_3d or args.all_source_free
    ) and (args.mdbench_npz is not None or args.noisy_npz is not None):
        print(
            "Error: --mdbench-npz/--noisy-npz is not supported with "
            "--all/--all-2d/--all-3d/--all-source-free"
        )
        return 1
    if args.all_source_free and args.full_rl:
        parser.error("--all-source-free rejects --full-rl")
    if args.full_rl and bool(getattr(args, "force_cascade_fire", False)):
        print(
            "full-RL: dropping --force-cascade-fire "
            "(1-episode fixed-set adapter; default gap=5 stays)"
        )
        args.force_cascade_fire = False
    if (
        bool(getattr(args, "force_cascade_fire", False))
        and str(getattr(args, "fire_admission", None) or "")
        .strip()
        .lower()
        == "gap1"
    ):
        parser.error(
            "--force-cascade-fire and --fire-admission gap1 "
            "are mutually exclusive"
        )
    _pde_l = (args.pde or "").lower()
    _target_ok = {
        "nls",
        RD_STEM,
        "reaction_diffusion_2d",
        SG_STEM,
        SOURCEFREE_CHANNEL,
        SOURCEFREE_CYLINDER,
        SOURCEFREE_LASER,
        SOURCEFREE_RD_CYL,
    }

    jobs_1d: list[tuple[str, str]] = []
    jobs_2d: list[tuple[str, str]] = []
    jobs_3d: list[tuple[str, str]] = []
    jobs_multivar: list[tuple[str, str, str]] = []
    raw = str(args.pde)
    raw_l = raw.lower()
    if raw_l in ("nls",):
        if args.target is not None and args.target not in MULTIVAR_TARGETS:
            print(
                f"Error: --target {args.target!r} is not valid for nls; "
                f"allowed={list(MULTIVAR_TARGETS)}"
            )
            return 1
        jobs_multivar = iter_nls_jobs(args.target)
    elif raw_l in ("heat3d", "heat_soil_uniform_3d"):
        jobs_3d = [
            ("heat_soil_uniform_3d_p1", "heat_soil_uniform_3d_p1")
        ]
    elif raw_l in (RD_STEM, "reaction_diffusion_2d"):
        if args.target is not None and args.target not in MULTIVAR_TARGETS:
            print(
                f"Error: --target {args.target!r} is not valid for "
                f"{RD_STEM}; allowed={list(MULTIVAR_TARGETS)}"
            )
            return 1
        jobs_multivar = iter_rd_jobs(args.target)
    else:
        if registrar_runs(False, raw, args.stem_registrar):
            apply_stem_registrar(
                resolve_scope(raw, args.stem_registrar),
                args.supported_rebuild == "yes",
            )
        try:
            stem, pde_name = resolve_stem_and_pde(raw)
        except ValueError as exc:
            print(exc)
            return 1
        if stem in SUPPORTED_STEMS:
            jobs_1d = [(stem, pde_name)]
        elif stem in SUPPORTED_2D_STEMS:
            jobs_2d = [(stem, pde_name)]
        else:
            print(
                f"Error: {stem!r} is not a supported PDE for this script. "
                f"1D: {list(SUPPORTED_STEMS)}; "
                f"2D: {list(SUPPORTED_2D_STEMS)}; "
                f"3D: {list(SUPPORTED_3D_STEMS)}; "
                f"also: {RD_STEM}, nls, "
                f"{', '.join(sorted(SOURCEFREE_STEMS))}"
            )
            return 1

    optional_settings = optional_settings_from_args(args)
    if args.deriv_probe_only and (jobs_2d or jobs_3d or jobs_multivar):
        print("Error: --deriv-probe-only is 1D only")
        return 1
    rows: list[dict] = []
    failures = 0
    n_jobs = len(jobs_1d) + len(jobs_2d) + len(jobs_3d) + len(jobs_multivar)
    print(f"Running {n_jobs} CORE fixed-term job(s)...")
    for stem, pde_name in jobs_1d:
        print("\n" + "#" * 80)
        print(f"# JOB: {stem} -> {pde_name}")
        print("#" * 80)
        try:
            row = run_core_once(
                stem=stem,
                pde_name=pde_name,
                mdbench_npz=(
                    args.noisy_npz
                    if args.noisy_loss_profile is not None
                    else args.mdbench_npz
                ),
                seed=args.seed,
                bfgs_refinement_mode=args.bfgs_refinement_mode,
                force_refit=bool(args.force_refit),
                fd_degree_mode=str(
                    getattr(args, "fd_degree_mode", FD_MODE)
                    or FD_MODE
                ),
                fd_degree_offset=int(
                    getattr(args, "fd_degree_offset", 3) or 3
                ),
                optional_settings=optional_settings,
                full_rl=bool(args.full_rl),
                rl_episodes=int(args.rl_episodes),
                use_clean_data=(
                    False if args.noisy_loss_profile is not None else None
                ),
                noise_level=(
                    0.0 if args.noisy_loss_profile is not None else None
                ),
                noisy_loss_profile=args.noisy_loss_profile,
                freq_hf_spectral_weight=args.freq_hf_spectral_weight,
                freq_hf_deriv_hf_weight=(
                    args.freq_hf_deriv_hf_weight
                    if args.noisy_loss_profile not in (
                        "freq_lowfit", "freq_hf_full"
                    )
                    else 0.0
                ),
                freq_hf_cutoff_ratio=args.freq_hf_cutoff_ratio,
                freq_hf_cutoff_source=(
                    str(args.freq_hf_cutoff_source)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_edge_margin=(
                    float(args.freq_hf_edge_margin)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_full_every_n=(
                    int(args.freq_hf_full_every_n)
                    if args.noisy_loss_profile in (
                        "freq_hf_full", "freq_lowfit_full"
                    )
                    else None
                ),
                freq_hf_full_every_n_ref_bs=(
                    getattr(args, "freq_hf_full_every_n_ref_bs", None)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_full_cadence_scope=(
                    getattr(args, "freq_hf_full_cadence_scope", None)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_full_spectral_weight_scope=(
                    getattr(args, "freq_hf_full_spectral_weight_scope", None)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_full_spectral_weight_mult=(
                    getattr(args, "freq_hf_full_spectral_weight_mult", None)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_norm_scale=(
                    str(getattr(args, "freq_hf_norm_scale", "raw") or "raw")
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_full_fade=(
                    str(args.freq_hf_full_fade)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_full_fade_warmup_frac=(
                    float(args.freq_hf_full_fade_warmup_frac)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_cutoff_mode=str(args.freq_hf_cutoff_mode),
                freq_hf_floor_k=float(args.freq_hf_floor_k),
                denoiser_cache_pkl=getattr(
                    args, "denoiser_cache_pkl", None
                ),
                term_select_mode=str(
                    getattr(args, "term_select_mode", "policy") or "policy"
                ),
                noisy_denoise_norm_strategy=getattr(
                    args, "noisy_denoise_norm_strategy", None
                ),
                noisy_denoise_norm_auto_ratio=getattr(
                    args, "noisy_denoise_norm_auto_ratio", None
                ),
                noisy_denoise_batch_trigger=getattr(
                    args, "noisy_denoise_batch_trigger", None
                ),
                noisy_denoise_batch_tau=getattr(
                    args, "noisy_denoise_batch_tau", None
                ),
                noisy_denoise_fast_loader=bool(
                    getattr(args, "noisy_denoise_fast_loader", False)
                ),
                noisy_denoise_fast_loader_scope=getattr(
                    args, "noisy_denoise_fast_loader_scope", None
                ),
                noisy_loss_profile_grid_resolve=str(
                    getattr(
                        args, "noisy_loss_profile_grid_resolve", "off"
                    )
                    or "off"
                ),
                noisy_grid_resolve_axes=str(
                    getattr(args, "noisy_grid_resolve_axes", "both")
                    or "both"
                ),
                mech_simplify_rel=str(
                    getattr(args, "mech_simplify_rel", MECH_SIMPLIFY_REL_DEFAULT)
                ),
                mech_simplify_aniso=float(
                    getattr(
                        args, "mech_simplify_aniso", MECH_SIMPLIFY_ANISO_DEFAULT
                    )
                ),
                mech_simplify_rel_scope=str(
                    getattr(
                        args,
                        "mech_simplify_rel_scope",
                        MECH_SIMPLIFY_REL_SCOPE_DEFAULT,
                    )
                ),
                mech_simplify_aniso_cols=str(
                    getattr(
                        args,
                        "mech_simplify_aniso_cols",
                        MECH_SIMPLIFY_ANISO_COLS_DEFAULT,
                    )
                ),
                nrob_expr_scoped_denoise=str(
                    getattr(args, "nrob_expr_scoped_denoise", "off") or "off"
                ),
                nrob_expr_scoped_select=str(
                    getattr(
                        args,
                        "nrob_expr_scoped_select",
                        "consistent_else_pass1",
                    )
                    or "consistent_else_pass1"
                ),
                nrob_shared_aic_ctx=str(
                    getattr(args, "nrob_shared_aic_ctx", "crop") or "crop"
                ),
                nrob_shared_aic_tie=str(
                    getattr(args, "nrob_shared_aic_tie", "pass1") or "pass1"
                ),
                nrob_edge_crop=str(
                    getattr(args, "nrob_edge_crop", "off") or "off"
                ),
                nrob_edge_crop_k=float(
                    2.0
                    if getattr(args, "nrob_edge_crop_k", 2.0) is None
                    else getattr(args, "nrob_edge_crop_k", 2.0)
                ),
                nrob_edge_crop_scope=str(
                    getattr(args, "nrob_edge_crop_scope", "pass2") or "pass2"
                ),
                nrob_edge_crop_level=str(
                    getattr(args, "nrob_edge_crop_level", "off") or "off"
                ),
                nrob_edge_crop_rule=str(
                    getattr(args, "nrob_edge_crop_rule", "kmed") or "kmed"
                ),
                nrob_edge_crop_z=float(
                    3.0
                    if getattr(args, "nrob_edge_crop_z", 3.0) is None
                    else getattr(args, "nrob_edge_crop_z", 3.0)
                ),
                nrob_edge_crop_position=str(
                    getattr(args, "nrob_edge_crop_position", "pre_refresh")
                    or "pre_refresh"
                ),
                nrob_edge_crop_2d=str(
                    getattr(args, "nrob_edge_crop_2d", "off") or "off"
                ),
                nrob_edge_crop_cap_frac=getattr(
                    args, "nrob_edge_crop_cap_frac", None
                ),
                nrob_census_names=str(
                    getattr(args, "nrob_census_names", "fixed") or "fixed"
                ),
                nrob_carry_band=str(
                    getattr(args, "nrob_carry_band", "literal") or "literal"
                ),
                nrob_carry_band_w_lo=float(
                    0.0
                    if getattr(args, "nrob_carry_band_w_lo", 0.0) is None
                    else getattr(args, "nrob_carry_band_w_lo", 0.0)
                ),
                nrob_carry_band_w_hi=float(
                    4.0
                    if getattr(args, "nrob_carry_band_w_hi", 4.0) is None
                    else getattr(args, "nrob_carry_band_w_hi", 4.0)
                ),
                nrob_carry_band_q=float(
                    0.25
                    if getattr(args, "nrob_carry_band_q", 0.25) is None
                    else getattr(args, "nrob_carry_band_q", 0.25)
                ),
                nrob_carry_band_final_pool=str(
                    getattr(args, "nrob_carry_band_final_pool", "pass2")
                    or "pass2"
                ),
                nrob_carry_band_final_rule=str(
                    getattr(args, "nrob_carry_band_final_rule", "fit_gap")
                    or "fit_gap"
                ),
                nrob_carry_seed=str(
                    getattr(args, "nrob_carry_seed", "all_pairs") or "all_pairs"
                ),
                nrob_carry_sr_window=str(
                    getattr(args, "nrob_carry_sr_window", "run") or "run"
                ),
                nrob_carry_sr_closure=str(
                    getattr(args, "nrob_carry_sr_closure", "bases") or "bases"
                ),
                nrob_carry_sr_nonpoly=str(
                    getattr(args, "nrob_carry_sr_nonpoly", "keep") or "keep"
                ),
                nrob_noisy_sr_seed_divisor_scope=(
                    _nrob_sr_seed_divisor_scope_mode(
                        getattr(
                            args,
                            "nrob_noisy_sr_seed_divisor_scope",
                            "full_arm",
                        )
                    )
                ),
                nrob_noisy_hf_sibling_breadth=_nrob_hf_sibling_breadth_mode(
                    getattr(args, "nrob_noisy_hf_sibling_breadth", "2")
                ),
                nrob_noisy_hf_sibling_gate_ref=_nrob_hf_sibling_gate_ref_mode(
                    getattr(
                        args, "nrob_noisy_hf_sibling_gate_ref", "carry_stamp"
                    )
                ),
                nrob_noisy_hf_pool_gap_relax=_nrob_hf_pool_gap_relax_mode(
                    getattr(args, "nrob_noisy_hf_pool_gap_relax", "off")
                ),
                nrob_noisy_hf_sr_denoise_column_cleanup=str(
                    getattr(
                        args, "nrob_noisy_hf_sr_denoise_column_cleanup", "off"
                    )
                    or "off"
                ),
                nrob_noisy_hf_sr_uhat_denoise_refine=str(
                    getattr(
                        args, "nrob_noisy_hf_sr_uhat_denoise_refine", "off"
                    )
                    or "off"
                ),
                nrob_uhat_refine_wrap_gate=str(
                    getattr(args, "nrob_uhat_refine_wrap_gate", "off") or "off"
                ),
                nrob_uhat_refine_wrap_z_tau=float(
                    getattr(args, "nrob_uhat_refine_wrap_z_tau", 3.0)
                ),
                nrob_uhat_refine_wrap_r_tau=float(
                    getattr(args, "nrob_uhat_refine_wrap_r_tau", 0.5)
                ),
                nrob_uhat_refine_wrap_field=str(
                    getattr(args, "nrob_uhat_refine_wrap_field", "cropped")
                    or "cropped"
                ),
                nrob_uhat_refine_wrap_skip=str(
                    getattr(args, "nrob_uhat_refine_wrap_skip", "keep_upstream")
                    or "keep_upstream"
                ),
                nrob_uhat_refine_surface=str(
                    getattr(args, "nrob_uhat_refine_surface", "spectral_wiener")
                    or "spectral_wiener"
                ),
                nrob_n2_pad_follow_wrap=str(
                    getattr(args, "nrob_n2_pad_follow_wrap", "off") or "off"
                ),
                nrob_n2_pad_width_frac=float(
                    getattr(args, "nrob_n2_pad_width_frac", 0.5)
                ),
                nrob_n2_spec_admit_z=float(
                    getattr(args, "nrob_n2_spec_admit_z", 3.0)
                ),
                nrob_uhat_refine_hf_guard_fallback=str(
                    getattr(args, "nrob_uhat_refine_hf_guard_fallback", "wiener")
                    or "wiener"
                ),
                nrob_band_final_resid_weight=str(
                    getattr(args, "nrob_band_final_resid_weight", "shaped")
                    or "shaped"
                ),
                nrob_dual_hyp_atoms_prepick_protect=str(
                    getattr(
                        args,
                        "nrob_dual_hyp_atoms_prepick_protect",
                        "all",
                    )
                    or "all"
                ),


                nrob_noisy_hf_sr_multiterm_emitted_offer=str(
                    getattr(
                        args,
                        "nrob_noisy_hf_sr_multiterm_emitted_offer",
                        "off",
                    )
                    or "off"
                ),
                nrob_multiterm_compete_tie=str(
                    getattr(args, "nrob_multiterm_compete_tie", "full") or "full"
                ),
                nrob_multiterm_oob_gate=str(
                    getattr(args, "nrob_multiterm_oob_gate", "label") or "label"
                ),
                nrob_noisy_sr_refit_min_keep_floor=str(
                    getattr(
                        args, "nrob_noisy_sr_refit_min_keep_floor", "off"
                    )
                    or "off"
                ),
                nrob_sr_refit_floor_ref=str(
                    getattr(args, "nrob_sr_refit_floor_ref", "rmin") or "rmin"
                ),
                nrob_sr_refit_floor_mad_k=int(
                    getattr(args, "nrob_sr_refit_floor_mad_k", 2) or 2
                ),
                nrob_noisy_sr_final_c_mode=str(
                    getattr(args, "nrob_noisy_sr_final_c_mode", "inherit")
                    or "inherit"
                ),
                nrob_noisy_sr_refit_floor_rmin=getattr(
                    args, "nrob_noisy_sr_refit_floor_rmin", 0.1
                ),
                nrob_noisy_carry_off=str(
                    getattr(args, "nrob_noisy_carry_off", "off") or "off"
                ),
                nrob_noisy_halt_final_pick=str(
                    getattr(args, "nrob_noisy_halt_final_pick", "off")
                    or "off"
                ),
                episode_keep_sr_support_stamp=str(
                    getattr(args, "episode_keep_sr_support_stamp", "off")
                    or "off"
                ),
                nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq=str(
                    getattr(
                        args,
                        "nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq",
                        "off",
                    )
                    or "off"
                ),
                nrob_full_grid_estimator_stamp=str(
                    getattr(args, "nrob_full_grid_estimator_stamp", "off")
                    or "off"
                ),
                nrob_full_grid_lowpass_stamp=str(
                    getattr(args, "nrob_full_grid_lowpass_stamp", "off")
                    or "off"
                ),
            )
        except Exception as exc:
            row = {
                "stem": stem,
                "pde_name": pde_name,
                "target_key": "ut",
                "success": False,
                "terms_ok": False,
                "coeffs_ok": False,
                "expression": None,
                "outer_wall_s": 0.0,
                "error": str(exc),
            }
            print(f"Discovery failed ({stem}): {exc}")
        attach_audit_005(row)
        if args.noisy_loss_profile is not None:
            attach_audit_015(row)
        rows.append(row)
        print_job_result(row)
        if not row.get("success"):
            failures += 1

    for stem, pde_name in jobs_2d:
        print("\n" + "#" * 80)
        print(f"# JOB: {stem} -> {pde_name} (2D)")
        print("#" * 80)
        try:
            row = run_2d_core_once(
                stem=stem,
                pde_name=pde_name,
                mdbench_npz=(
                    args.noisy_npz if args.noisy_loss_profile is not None else args.mdbench_npz
                ),
                seed=args.seed,
                bfgs_refinement_mode=args.bfgs_refinement_mode,
                force_refit=bool(args.force_refit),
                optional_settings=optional_settings,
                full_rl=bool(args.full_rl),
                rl_episodes=int(args.rl_episodes),
                mech_interior_margin=str(getattr(args, "mech_interior_margin", "off")),
                mech_interior_xy=int(getattr(args, "mech_interior_xy", MECH_INTERIOR_XY_DEFAULT)),
                mech_interior_scope=str(
                    getattr(args, "mech_interior_scope", MECH_INTERIOR_SCOPE_DEFAULT)
                ),
                noisy_npz=getattr(args, "noisy_npz", None),
                noisy_loss_profile=args.noisy_loss_profile,
                denoiser_cache_pkl=getattr(args, "denoiser_cache_pkl", None),
                noisy_denoise_norm_strategy=getattr(args, "noisy_denoise_norm_strategy", None),
                freq_hf_spectral_weight=(
                    float(args.freq_hf_spectral_weight)
                    if args.freq_hf_spectral_weight is not None
                    else None
                ),
                freq_hf_cutoff_ratio=(
                    float(args.freq_hf_cutoff_ratio)
                    if args.noisy_loss_profile
                    in ("freq_lowfit", "freq_lowfit_full", "freq_hf_full")
                    else None
                ),
                freq_hf_cutoff_source=(
                    str(args.freq_hf_cutoff_source)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_edge_margin=(
                    float(args.freq_hf_edge_margin)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_full_every_n=(
                    int(args.freq_hf_full_every_n)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_full_every_n_ref_bs=(
                    getattr(args, "freq_hf_full_every_n_ref_bs", None)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_full_cadence_scope=(
                    getattr(args, "freq_hf_full_cadence_scope", None)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_full_spectral_weight_scope=(
                    getattr(args, "freq_hf_full_spectral_weight_scope", None)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                freq_hf_full_spectral_weight_mult=(
                    getattr(args, "freq_hf_full_spectral_weight_mult", None)
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                noisy_denoise_fast_loader_scope=getattr(
                    args, "noisy_denoise_fast_loader_scope", None
                ),
                noisy_denoise_batch_trigger=getattr(args, "noisy_denoise_batch_trigger", None),
                noisy_denoise_batch_tau=getattr(args, "noisy_denoise_batch_tau", None),
                noisy_denoise_fast_loader=bool(getattr(args, "noisy_denoise_fast_loader", False)),
                noisy_loss_profile_grid_resolve=str(
                    getattr(args, "noisy_loss_profile_grid_resolve", "off") or "off"
                ),
                noisy_grid_resolve_axes=str(
                    getattr(args, "noisy_grid_resolve_axes", "both") or "both"
                ),
                freq_hf_norm_scale=(
                    str(getattr(args, "freq_hf_norm_scale", "raw") or "raw")
                    if args.noisy_loss_profile == "freq_hf_full"
                    else None
                ),
                noisy_denoise_norm_auto_ratio=getattr(args, "noisy_denoise_norm_auto_ratio", None),
                nrob_expr_scoped_denoise=str(
                    getattr(args, "nrob_expr_scoped_denoise", "off") or "off"
                ),
                nrob_expr_scoped_select=str(
                    getattr(args, "nrob_expr_scoped_select", "consistent_else_pass1")
                    or "consistent_else_pass1"
                ),
                nrob_shared_aic_ctx=str(getattr(args, "nrob_shared_aic_ctx", "crop") or "crop"),
                nrob_shared_aic_tie=str(getattr(args, "nrob_shared_aic_tie", "pass1") or "pass1"),
                nrob_edge_crop=str(getattr(args, "nrob_edge_crop", "off") or "off"),
                nrob_edge_crop_k=float(
                    2.0
                    if getattr(args, "nrob_edge_crop_k", 2.0) is None
                    else getattr(args, "nrob_edge_crop_k", 2.0)
                ),
                nrob_edge_crop_scope=str(getattr(args, "nrob_edge_crop_scope", "pass2") or "pass2"),
                nrob_edge_crop_level=str(getattr(args, "nrob_edge_crop_level", "off") or "off"),
                nrob_edge_crop_rule=str(getattr(args, "nrob_edge_crop_rule", "kmed") or "kmed"),
                nrob_edge_crop_z=float(
                    3.0
                    if getattr(args, "nrob_edge_crop_z", 3.0) is None
                    else getattr(args, "nrob_edge_crop_z", 3.0)
                ),
                nrob_edge_crop_position=str(
                    getattr(args, "nrob_edge_crop_position", "pre_refresh") or "pre_refresh"
                ),
                nrob_edge_crop_2d=str(getattr(args, "nrob_edge_crop_2d", "off") or "off"),
                nrob_edge_crop_cap_frac=getattr(args, "nrob_edge_crop_cap_frac", None),
                nrob_census_names=str(getattr(args, "nrob_census_names", "fixed") or "fixed"),
                nrob_carry_band=str(getattr(args, "nrob_carry_band", "literal") or "literal"),
                nrob_carry_band_w_lo=float(
                    0.0
                    if getattr(args, "nrob_carry_band_w_lo", 0.0) is None
                    else getattr(args, "nrob_carry_band_w_lo", 0.0)
                ),
                nrob_carry_band_w_hi=float(
                    4.0
                    if getattr(args, "nrob_carry_band_w_hi", 4.0) is None
                    else getattr(args, "nrob_carry_band_w_hi", 4.0)
                ),
                nrob_carry_band_q=float(
                    0.25
                    if getattr(args, "nrob_carry_band_q", 0.25) is None
                    else getattr(args, "nrob_carry_band_q", 0.25)
                ),
                nrob_carry_band_final_pool=str(
                    getattr(args, "nrob_carry_band_final_pool", "pass2") or "pass2"
                ),
                nrob_carry_band_final_rule=str(
                    getattr(args, "nrob_carry_band_final_rule", "fit_gap") or "fit_gap"
                ),
                nrob_carry_seed=str(getattr(args, "nrob_carry_seed", "all_pairs") or "all_pairs"),
                nrob_carry_sr_window=str(getattr(args, "nrob_carry_sr_window", "run") or "run"),
                nrob_carry_sr_closure=str(
                    getattr(args, "nrob_carry_sr_closure", "bases") or "bases"
                ),
                nrob_carry_sr_nonpoly=str(getattr(args, "nrob_carry_sr_nonpoly", "keep") or "keep"),
                nrob_noisy_sr_seed_divisor_scope=_nrob_sr_seed_divisor_scope_mode(
                    getattr(args, "nrob_noisy_sr_seed_divisor_scope", "full_arm")
                ),
                nrob_noisy_hf_sibling_breadth=_nrob_hf_sibling_breadth_mode(
                    getattr(args, "nrob_noisy_hf_sibling_breadth", "2")
                ),
                nrob_noisy_hf_sibling_gate_ref=_nrob_hf_sibling_gate_ref_mode(
                    getattr(args, "nrob_noisy_hf_sibling_gate_ref", "carry_stamp")
                ),
                nrob_noisy_hf_pool_gap_relax=_nrob_hf_pool_gap_relax_mode(
                    getattr(args, "nrob_noisy_hf_pool_gap_relax", "off")
                ),
                nrob_noisy_hf_sr_denoise_column_cleanup=str(
                    getattr(args, "nrob_noisy_hf_sr_denoise_column_cleanup", "off") or "off"
                ),
                nrob_noisy_hf_sr_uhat_denoise_refine=str(
                    getattr(args, "nrob_noisy_hf_sr_uhat_denoise_refine", "off") or "off"
                ),
                nrob_uhat_refine_wrap_gate=str(
                    getattr(args, "nrob_uhat_refine_wrap_gate", "off") or "off"
                ),
                nrob_uhat_refine_wrap_z_tau=float(
                    getattr(args, "nrob_uhat_refine_wrap_z_tau", 3.0)
                ),
                nrob_uhat_refine_wrap_r_tau=float(
                    getattr(args, "nrob_uhat_refine_wrap_r_tau", 0.5)
                ),
                nrob_uhat_refine_wrap_field=str(
                    getattr(args, "nrob_uhat_refine_wrap_field", "cropped") or "cropped"
                ),
                nrob_uhat_refine_wrap_skip=str(
                    getattr(args, "nrob_uhat_refine_wrap_skip", "keep_upstream") or "keep_upstream"
                ),
                nrob_uhat_refine_surface=str(
                    getattr(args, "nrob_uhat_refine_surface", "spectral_wiener")
                    or "spectral_wiener"
                ),
                nrob_n2_pad_follow_wrap=str(
                    getattr(args, "nrob_n2_pad_follow_wrap", "off") or "off"
                ),
                nrob_n2_pad_width_frac=float(getattr(args, "nrob_n2_pad_width_frac", 0.5)),
                nrob_n2_spec_admit_z=float(getattr(args, "nrob_n2_spec_admit_z", 3.0)),
                nrob_uhat_refine_hf_guard_fallback=str(
                    getattr(args, "nrob_uhat_refine_hf_guard_fallback", "wiener") or "wiener"
                ),
                nrob_band_final_resid_weight=str(
                    getattr(args, "nrob_band_final_resid_weight", "shaped") or "shaped"
                ),
                nrob_dual_hyp_atoms_prepick_protect=str(
                    getattr(args, "nrob_dual_hyp_atoms_prepick_protect", "all") or "all"
                ),
                nrob_noisy_hf_sr_multiterm_emitted_offer=str(
                    getattr(args, "nrob_noisy_hf_sr_multiterm_emitted_offer", "off") or "off"
                ),
                nrob_multiterm_compete_tie=str(
                    getattr(args, "nrob_multiterm_compete_tie", "full") or "full"
                ),
                nrob_multiterm_oob_gate=str(
                    getattr(args, "nrob_multiterm_oob_gate", "label") or "label"
                ),
                nrob_noisy_sr_refit_min_keep_floor=str(
                    getattr(args, "nrob_noisy_sr_refit_min_keep_floor", "off") or "off"
                ),
                nrob_sr_refit_floor_ref=str(
                    getattr(args, "nrob_sr_refit_floor_ref", "rmin") or "rmin"
                ),
                nrob_sr_refit_floor_mad_k=int(getattr(args, "nrob_sr_refit_floor_mad_k", 2) or 2),
                nrob_noisy_sr_final_c_mode=str(
                    getattr(args, "nrob_noisy_sr_final_c_mode", "inherit") or "inherit"
                ),
                nrob_noisy_sr_refit_floor_rmin=getattr(args, "nrob_noisy_sr_refit_floor_rmin", 0.1),
                nrob_noisy_carry_off=str(getattr(args, "nrob_noisy_carry_off", "off") or "off"),
                nrob_noisy_halt_final_pick=str(
                    getattr(args, "nrob_noisy_halt_final_pick", "off") or "off"
                ),
                episode_keep_sr_support_stamp=str(
                    getattr(args, "episode_keep_sr_support_stamp", "off") or "off"
                ),
                nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq=str(
                    getattr(args, "nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq", "off") or "off"
                ),
                nrob_full_grid_estimator_stamp=str(
                    getattr(args, "nrob_full_grid_estimator_stamp", "off") or "off"
                ),
                nrob_full_grid_lowpass_stamp=str(
                    getattr(args, "nrob_full_grid_lowpass_stamp", "off") or "off"
                ),
                mech_simplify_rel=str(
                    getattr(args, "mech_simplify_rel", MECH_SIMPLIFY_REL_DEFAULT)
                ),
                mech_simplify_aniso=float(
                    getattr(args, "mech_simplify_aniso", MECH_SIMPLIFY_ANISO_DEFAULT)
                ),
                mech_simplify_rel_scope=str(
                    getattr(args, "mech_simplify_rel_scope", MECH_SIMPLIFY_REL_SCOPE_DEFAULT)
                ),
                mech_simplify_aniso_cols=str(
                    getattr(args, "mech_simplify_aniso_cols", MECH_SIMPLIFY_ANISO_COLS_DEFAULT)
                ),
            )
        except Exception as exc:
            row = {
                "stem": stem,
                "pde_name": pde_name,
                "target_key": "ut",
                "success": False,
                "terms_ok": False,
                "coeffs_ok": False,
                "expression": None,
                "outer_wall_s": 0.0,
                "error": str(exc),
            }
            print(f"Discovery failed ({stem}): {exc}")
        attach_audit_005(row)
        if args.noisy_loss_profile is not None:
            attach_audit_015(row)
        rows.append(row)
        print_job_result(row)
        if not row.get("success"):
            failures += 1

    for stem, pde_name in jobs_3d:
        print("\n" + "#" * 80)
        print(f"# JOB: {stem} -> {pde_name} (3D)")
        print("#" * 80)
        try:
            row = run_3d_core_once(
                stem=stem,
                pde_name=pde_name,
                mdbench_npz=args.mdbench_npz,
                seed=args.seed,
                bfgs_refinement_mode=args.bfgs_refinement_mode,
                quiet=args.quiet,
                force_cascade_fire=bool(args.force_cascade_fire),
                force_refit=bool(args.force_refit),
                optional_settings=optional_settings,
                use_our_fd=str(
                    getattr(args, "fd_degree_mode", FD_MODE)
                    or FD_MODE
                ).strip().lower()
                == "our_fd",
                mech_simplify_rel=str(
                    getattr(args, "mech_simplify_rel", MECH_SIMPLIFY_REL_DEFAULT)
                ),
                mech_simplify_aniso=float(
                    getattr(
                        args, "mech_simplify_aniso", MECH_SIMPLIFY_ANISO_DEFAULT
                    )
                ),
                mech_simplify_rel_scope=str(
                    getattr(
                        args,
                        "mech_simplify_rel_scope",
                        MECH_SIMPLIFY_REL_SCOPE_DEFAULT,
                    )
                ),
                mech_simplify_aniso_cols=str(
                    getattr(
                        args,
                        "mech_simplify_aniso_cols",
                        MECH_SIMPLIFY_ANISO_COLS_DEFAULT,
                    )
                ),
            )
        except Exception as exc:
            row = {
                "stem": stem,
                "pde_name": pde_name,
                "target_key": "ut",
                "success": False,
                "terms_ok": False,
                "coeffs_ok": False,
                "expression": None,
                "outer_wall_s": 0.0,
                "error": str(exc),
            }
            print(f"Discovery failed ({stem}): {exc}")
        attach_audit_005(row)
        if stem in SOURCEFREE_STEMS:
            row["primitive_coverage"] = sourcefree_primitive_coverage(
                row.get("expression"),
                row.get("fixed_terms") or [],
            )
        rows.append(row)
        print_job_result(row)
        if not row.get("success"):
            failures += 1

    mech_captured: list = []
    sr_episode_records: list = []
    capture_by_target: dict = {}
    mech_capture_jobs: list = []
    mech_census_by_stem: dict = {}
    shape_meta_cache: dict = {}
    _capture_tier = str(
        getattr(args, "mech_census_capture_tier", MECH_CENSUS_CAPTURE_TIER_DEFAULT)
        or MECH_CENSUS_CAPTURE_TIER_DEFAULT
    ).strip().lower()
    if _capture_tier not in MECH_CENSUS_CAPTURE_TIER_CHOICES:
        _capture_tier = MECH_CENSUS_CAPTURE_TIER_DEFAULT

    def _arr_meta(stem_: str, pde_name_: str):
        if stem_ not in shape_meta_cache:
            try:
                _npz = (
                    resolve_sourcefree_npz(stem_, args.mdbench_npz)
                    if stem_ in SOURCEFREE_STEMS
                    else resolve_npz(stem_, args.mdbench_npz)
                )
                u_, *_rest = load_mdbench_train(
                    _npz, pde_name=pde_name_
                )
                arr = np.asarray(u_)
                n_state = int(arr.shape[-1]) if arr.ndim >= 1 else 0
                shape_meta_cache[stem_] = (int(arr.ndim), n_state)
            except Exception:
                shape_meta_cache[stem_] = None
        return shape_meta_cache[stem_]

    def _job_shape_gate(stem_: str, pde_name_: str) -> bool:
        meta = _arr_meta(stem_, pde_name_)
        if not meta:
            return False
        ndim, n_state = meta
        return bool(ndim == 4 and n_state >= 2)

    def _job_n_state_capture(stem_: str, pde_name_: str) -> bool:
        meta = _arr_meta(stem_, pde_name_)
        if not meta:
            return False
        ndim, n_state = meta
        return bool(n_state >= 2 and ndim in (3, 4))

    def _capture_pred(stem_: str, pde_name_: str) -> bool:
        if _capture_tier == "n_state":
            return _job_n_state_capture(stem_, pde_name_)
        return _job_shape_gate(stem_, pde_name_)

    for stem, pde_name, target in jobs_multivar:
        print("\n" + "#" * 80)
        dim = (
            "2D multivar"
            if stem in (RD_STEM, SOURCEFREE_RD_CYL)
            else "multivar"
        )
        print(f"# JOB: {stem} -> {pde_name} / {target} ({dim})")
        print("#" * 80)
        _capture_on = bool(args.mech_multinomial_refit) or (
            bool(args.mech_shape_gate) and _capture_pred(stem, pde_name)
        )
        if _capture_on:
            mech_capture_jobs.append((stem, pde_name))
        _harvest_mode = str(getattr(args, "mech_census_harvest", "off") or "off").strip().lower()
        _census_rows = []
        if _capture_on:
            mech_census_by_stem.setdefault(stem, {})[target] = _census_rows
        _sr_only_live = _mech_census_seed_mode(args) == "sr_only"
        _cap_t0 = time.perf_counter() if _sr_only_live else None
        try:
            with mech_candidate_capture(
                mech_captured,
                _capture_on,
                census_store=(
                    _census_rows
                    if _capture_on and _harvest_mode in ("pool", "all")
                    else None
                ),
                census_source=_harvest_mode,
                sr_record_store=(
                    sr_episode_records if _sr_only_live else None
                ),
                job_target=target if _sr_only_live else None,
            ):
                row = run_multivar_core_once(
                    stem=stem,
                    pde_name=pde_name,
                    target_key=target,
                    seed=args.seed,
                    bfgs_refinement_mode=args.bfgs_refinement_mode,
                    force_cascade_fire=bool(args.force_cascade_fire),
                    force_refit=bool(args.force_refit),
                    mech_sparse_aic_slack=float(args.mech_sparse_aic_slack),
                    optional_settings=optional_settings,
                    full_rl=bool(args.full_rl),
                    rl_episodes=int(args.rl_episodes),
                    mech_shape_gate=bool(args.mech_shape_gate),
                    mech_interior_margin=str(getattr(args, "mech_interior_margin", "off")),
                    mech_interior_xy=int(
                        getattr(args, "mech_interior_xy", MECH_INTERIOR_XY_DEFAULT)
                    ),
                    mech_interior_scope=str(
                        getattr(args, "mech_interior_scope", MECH_INTERIOR_SCOPE_DEFAULT)
                    ),
                    mech_simplify_rel=str(
                        getattr(args, "mech_simplify_rel", MECH_SIMPLIFY_REL_DEFAULT)
                    ),
                    mech_simplify_aniso=float(
                        getattr(args, "mech_simplify_aniso", MECH_SIMPLIFY_ANISO_DEFAULT)
                    ),
                    mech_simplify_rel_scope=str(
                        getattr(args, "mech_simplify_rel_scope", MECH_SIMPLIFY_REL_SCOPE_DEFAULT)
                    ),
                    mech_simplify_aniso_cols=str(
                        getattr(args, "mech_simplify_aniso_cols", MECH_SIMPLIFY_ANISO_COLS_DEFAULT)
                    ),
                    parent_k=int(getattr(args, "parent_k", 1)),
                    parent_degree=str(getattr(args, "parent_degree", "sr")),
                    parent_seed=getattr(args, "parent_seed", None),
                    parent0_b=str(getattr(args, "parent0_b", "uniform")),
                    cover_b=str(getattr(args, "cover_b", "overlap")),
                    rl_refit_reward=str(getattr(args, "rl_refit_reward", "off") or "off"),
                    rl_refit_reward_k=getattr(args, "rl_refit_reward_k", 3),
                    rl_refit_reward_budget_s=getattr(args, "rl_refit_reward_budget_s", 30.0),
                    state_closure_b=str(getattr(args, "state_closure_b", "off") or "off"),
                    clean_inert_gate="entry",
                )
        except Exception as exc:
            row = {
                "stem": stem,
                "pde_name": pde_name,
                "target_key": target,
                "success": False,
                "terms_ok": False,
                "coeffs_ok": False,
                "expression": None,
                "outer_wall_s": 0.0,
                "error": str(exc),
            }
            print(f"Discovery failed ({stem}/{target}): {exc}")
        if _cap_t0 is not None:
            capture_by_target[target] = float(time.perf_counter() - _cap_t0)
        attach_audit_005(row)
        rows.append(row)
        print_job_result(row)
        if not row.get("success"):
            failures += 1
        if (
            _harvest_mode in ("pool", "all")
            and _capture_on
            and getattr(args, "output_json", None) is not None
        ):
            try:
                _ck = _checkpoint_stem_harvest(
                    args=args,
                    audit_stem=stem,
                    audit_pde=pde_name,
                    census_slice=mech_census_by_stem.get(stem) or {},
                    mech_captured=mech_captured,
                    rows=rows,
                    out_path=args.output_json,
                    use_acc4=bool(args.mech_fd_acc4)
                    or (
                        bool(args.mech_shape_gate)
                        and _job_shape_gate(stem, pde_name)
                    ),
                    sr_records=sr_episode_records,
                    capture_wall_s=capture_by_target.get(target),
                )
                print(
                    f"[mech-harvest-ckpt] {stem}/{target} "
                    f"sidecar_n={len(_ck)} soups="
                    f"{(_ck[0].get('soups_captured') if _ck else 0)}"
                )
            except Exception as exc:
                print(f"[mech-harvest-ckpt] {stem}/{target} failed: {exc}")

    mech_mrefit_rows = None
    _harvest_mode_final = str(getattr(args, "mech_census_harvest", "off") or "off").strip().lower()
    _maxdeg_final = _coerce_mech_census_maxdeg(
        getattr(args, "mech_census_maxdeg", MECH_CENSUS_MAXDEG_DEFAULT)
    )
    _soups_captured = 0
    _n_census_rows = 0
    _n_families = 0
    if mech_capture_jobs:
        _seen_stems: list = []
        _unique_jobs: list = []
        for _st, _pd in mech_capture_jobs:
            if _st not in _seen_stems:
                _seen_stems.append(_st)
                _unique_jobs.append((_st, _pd))
        mech_mrefit_rows = []
        for audit_stem, audit_pde in _unique_jobs:
            census_slice = mech_census_by_stem.get(audit_stem) or {}
            captured_for_audit = _mech_captured_for_audit(
                harvest=_harvest_mode_final,
                regex_captured=mech_captured,
                census_by_target=census_slice,
                pde_name=audit_pde,
                key_mode="family",
                const_mode="one",
            )
            _const_mode = str(
                getattr(args, "mech_census_const", MECH_CENSUS_CONST_DEFAULT)
                or MECH_CENSUS_CONST_DEFAULT
            ).strip().lower()
            if _const_mode not in MECH_CENSUS_CONST_CHOICES:
                _const_mode = MECH_CENSUS_CONST_DEFAULT
            _struct_refit = (
                str(getattr(args, "mech_sr_structure_refit", "off") or "off").strip().lower()
            )
            structure_captured = None
            if (
                _struct_refit == "on"
                and _const_mode == "span"
                and _harvest_mode_final in ("pool", "all")
            ):
                structure_captured = _mech_captured_for_audit(
                    harvest=_harvest_mode_final,
                    regex_captured=mech_captured,
                    census_by_target=census_slice,
                    pde_name=audit_pde,
                    key_mode="family",
                    const_mode="span",
                )
                _span_dump = str(
                    getattr(args, "mech_sr_structure_span_dump", "") or ""
                ).strip()
            _stem_soups = 0
            _stem_rows = 0
            _stem_fams = 0
            if _harvest_mode_final in ("pool", "all"):
                _stem_soups = len(captured_for_audit)
                _stem_rows, _stem_fams = _mech_census_stats(
                    census_slice, _harvest_mode_final
                )
                _soups_captured += _stem_soups
                _n_census_rows += _stem_rows
                _n_families += _stem_fams
            _groups = None
            _reject = None
            _n_rewrite = 0
            if str(getattr(args, "per_set_harvest", "off") or "off").strip().lower() == "on":
                _order_b = _coerce_group_order(
                    getattr(args, "group_order_b", "alpha")
                )
                _rewards = (
                    _load_reward_rows(
                        getattr(args, "reward_dump", "") or ""
                    )
                    if _order_b == "reward"
                    else None
                )
                _cap_raw = getattr(args, "harvest_group_cap", None)
                _groups, _status, _unmatched = _groups_b(
                    census_slice,
                    sr_episode_records,
                    "pool",
                    group_order=_order_b,
                    reward_rows=_rewards,
                    cap_borrow=_coerce_cap_borrow(
                        getattr(args, "cap_borrow_b", "off")
                    ),
                )
                _reject = str(
                    getattr(args, "reject_b", REJECT_DEFAULT)
                    or REJECT_DEFAULT
                )
                print(
                    f"status={_status} "
                    f"n_groups={len(_groups)} "
                    f"unmatched={len(_unmatched)} "
                    f"reject={_reject} "
                    f"order={_order_b}",
                    flush=True,
                )
                if (
                    _coerce_flatten(
                        getattr(args, "record_flatten", "off")
                    )
                    == "deg16"
                ):
                    _n_expr, _n_rewrite = _flatten_groups(
                        _groups
                    )
                    print(
                        f"flatten n_expr={_n_expr} "
                        f"n_rewrite={_n_rewrite}",
                        flush=True,
                    )
            try:
                _t_audit = time.perf_counter()
                _stem_rows_out = mech_multinomial_refit_audit(
                    stem=audit_stem,
                    pde_name=audit_pde,
                    mdbench_npz=args.mdbench_npz,
                    captured=captured_for_audit,
                    use_acc4=bool(args.mech_fd_acc4)
                    or (bool(args.mech_shape_gate) and _job_shape_gate(audit_stem, audit_pde)),
                    tau=float(args.mech_refit_tau),
                    harvest_maxdeg=(
                        _maxdeg_final if _harvest_mode_final in ("pool", "all") else None
                    ),
                    state_closure=str(getattr(args, "mech_harvest_state_closure", "off") or "off"),
                    closure_maxdeg=getattr(args, "mech_harvest_closure_maxdeg", None),
                    structure_refit=_struct_refit,
                    structure_score=str(
                        getattr(args, "mech_sr_structure_score", MECH_SR_STRUCTURE_SCORE_DEFAULT)
                        or MECH_SR_STRUCTURE_SCORE_DEFAULT
                    ),
                    k_unary=float(
                        getattr(
                            args, "mech_sr_structure_k_unary", MECH_SR_STRUCTURE_K_UNARY_DEFAULT
                        )
                    ),
                    structure_budget_s=float(
                        getattr(
                            args, "mech_sr_structure_budget_s", MECH_SR_STRUCTURE_BUDGET_S_DEFAULT
                        )
                    ),
                    structure_max_bases=int(
                        getattr(
                            args, "mech_sr_structure_max_bases", MECH_SR_STRUCTURE_MAX_BASES_DEFAULT
                        )
                    ),
                    structure_max_atoms=int(
                        getattr(
                            args, "mech_sr_structure_max_atoms", MECH_SR_STRUCTURE_MAX_ATOMS_DEFAULT
                        )
                    ),
                    structure_atom_budget_s=float(
                        getattr(
                            args,
                            "mech_sr_structure_atom_budget_s",
                            MECH_SR_STRUCTURE_ATOM_BUDGET_S_DEFAULT,
                        )
                    ),
                    structure_captured=structure_captured,
                    finder_by_target={
                        j.get("target_key"): j.get("expression")
                        for j in rows
                        if j.get("stem") == audit_stem and j.get("expression")
                    },
                    admit_pos_frac_pow=str(
                        getattr(args, "structure_admit_pos_frac_pow", "off") or "off"
                    )
                    .strip()
                    .lower()
                    == "on",
                    **_prune_kwargs(args),
                    **_stlsq_kwargs(args),
                    **_mech_stlsq_readmit_kwargs(args),
                    **_mech_live_seed_kwargs(
                        args,
                        _seed_records(args, sr_episode_records, census_slice, _harvest_mode_final),
                    ),
                    record_groups=_groups,
                    reject_b=_reject,
                    null_margin_k_b=float(
                        NULL_MARGIN_K_DEFAULT
                        if getattr(args, "null_margin_k_b", None) is None
                        else args.null_margin_k_b
                    ),
                    resid_margin_b=float(
                        RESID_MARGIN_DEFAULT
                        if getattr(args, "resid_margin_b", None) is None
                        else args.resid_margin_b
                    ),
                    per_set_borrow=_coerce_borrow(getattr(args, "per_set_borrow", "off")),
                    expand_bound=_coerce_expand_bound(getattr(args, "expand_bound", "cap")),
                    cap_borrow_b=_coerce_cap_borrow(getattr(args, "cap_borrow_b", "off")),
                    child_timeout_s=_coerce_timeout(getattr(args, "child_timeout_s", 0)),
                    n_rewrite_b=int(_n_rewrite),
                    group_fallback=_coerce_fallback(getattr(args, "group_fallback", "always")),
                    harvest_unify=str(getattr(args, "harvest_unify", "off") or "off"),
                    dual_pool_b=_dual_pool_mode(getattr(args, "dual_pool_b", "off")),
                    harvest_child_threads=_coerce_child_threads(
                        getattr(args, "harvest_child_threads", 0)
                    ),
                    isolate_accepted_stop=str(
                        getattr(args, "isolate_accepted_stop", "off") or "off"
                    )
                )
                _audit_s = float(time.perf_counter() - _t_audit)
                for _mr in _stem_rows_out or []:
                    if isinstance(_mr, dict):
                        _mr["stem"] = audit_stem
                        if _harvest_mode_final in ("pool", "all"):
                            _mr["soups_captured"] = _stem_soups
                            _mr["n_census_rows"] = _stem_rows
                            _mr["n_families"] = _stem_fams
                        if _mech_census_seed_mode(args) == "sr_only":
                            _mr["audit_wall_s"] = _audit_s
                            _cap = capture_by_target.get(_mr.get("target_key"))
                            if _cap is None and capture_by_target:
                                _cap = float(sum(capture_by_target.values()))
                            _mr["capture_wall_s"] = (
                                0.0 if _cap is None else float(_cap)
                            )
                        mech_mrefit_rows.append(_mr)
            except Exception as exc:
                print(
                    f"[mech-multinomial-refit] audit failed "
                    f"({audit_stem}): {exc}"
                )
                mech_mrefit_rows.append(
                    {"stem": audit_stem, "error": str(exc)}
                )

    summary = {
        "recipe": "core live setting (data_ystd+armed_any) fd=our_fd + shape-gated bundle",
        "fd": FD_MODE,
        "force_cascade_fire": bool(args.force_cascade_fire),
        "force_refit": bool(args.force_refit),
        "sr_cascade_fire_residual_deflate": str(
            getattr(args, "sr_cascade_fire_residual_deflate", "off") or "off"
        )
        .strip()
        .lower()
        == "on",
        "sr_cascade_fire_residual_deflate_max_peels": getattr(
            args, "sr_cascade_fire_residual_deflate_max_peels", None
        ),
        "sr_cascade_fire_residual_deflate_base": getattr(
            args, "sr_cascade_fire_residual_deflate_base", None
        ),
        "peel_residual_grid": (
            "full"
            if str(getattr(args, "peel_residual_grid", "off") or "off").strip().lower() == "full"
            else None
        ),
        "peel_compose": (
            "on"
            if str(getattr(args, "peel_compose", "off") or "off").strip().lower() == "on"
            else None
        ),
        "mech_ban_tan": bool(args.mech_ban_tan),
        "mech_ban_unary": bool(args.mech_ban_unary),
        "mech_fd_acc4": bool(args.mech_fd_acc4),
        "mech_halt_multiterm": bool(args.mech_halt_multiterm),
        "mech_sparse_aic_slack": float(args.mech_sparse_aic_slack),
        "mech_multinomial_refit": bool(args.mech_multinomial_refit),
        "mech_refit_tau": float(args.mech_refit_tau),
        "mech_census_harvest": _harvest_mode_final,
        "mech_census_maxdeg": "off" if _maxdeg_final is None else _maxdeg_final,
        "mech_census_capture_tier": _capture_tier,
        "mech_census_const": str(
            getattr(args, "mech_census_const", MECH_CENSUS_CONST_DEFAULT)
            or MECH_CENSUS_CONST_DEFAULT
        ),
        "mech_sr_structure_refit": str(getattr(args, "mech_sr_structure_refit", "off") or "off"),
        "mech_sr_structure_score": str(
            getattr(args, "mech_sr_structure_score", MECH_SR_STRUCTURE_SCORE_DEFAULT)
            or MECH_SR_STRUCTURE_SCORE_DEFAULT
        ),
        "mech_sr_structure_k_unary": float(
            getattr(args, "mech_sr_structure_k_unary", MECH_SR_STRUCTURE_K_UNARY_DEFAULT)
        ),
        "mech_interior_margin": str(getattr(args, "mech_interior_margin", "off")),
        "mech_interior_xy": int(getattr(args, "mech_interior_xy", MECH_INTERIOR_XY_DEFAULT)),
        "mech_interior_scope": str(
            getattr(args, "mech_interior_scope", MECH_INTERIOR_SCOPE_DEFAULT)
        ),
        "mech_simplify_rel": str(getattr(args, "mech_simplify_rel", MECH_SIMPLIFY_REL_DEFAULT)),
        "mech_simplify_aniso": float(
            getattr(args, "mech_simplify_aniso", MECH_SIMPLIFY_ANISO_DEFAULT)
        ),
        "mech_simplify_rel_scope": str(
            getattr(args, "mech_simplify_rel_scope", MECH_SIMPLIFY_REL_SCOPE_DEFAULT)
        ),
        "mech_simplify_aniso_cols": str(
            getattr(args, "mech_simplify_aniso_cols", MECH_SIMPLIFY_ANISO_COLS_DEFAULT)
        ),
        "soups_captured": _soups_captured if _harvest_mode_final in ("pool", "all") else 0,
        "mech_multinomial_refit_rows": mech_mrefit_rows,
        "mech_captured_candidates": (
            list(dict.fromkeys(mech_captured))
            if bool(args.mech_multinomial_refit) or bool(args.mech_shape_gate)
            else None
        ),
        "full_rl": bool(args.full_rl),
        "rl_episodes": int(args.rl_episodes) if args.full_rl else None,
        "mech_census_seed_mode": _mech_census_seed_mode(args),
        "sr_episode_records": (
            list(sr_episode_records) if _mech_census_seed_mode(args) == "sr_only" else None
        ),
        "carry_expr_b": str(getattr(args, "carry_expr_b", "off") or "off"),
        "live_overlay_skip": str(getattr(args, "live_overlay_skip", "off") or "off"),
        "live_redraw_run_seed": str(getattr(args, "live_redraw_run_seed", "off") or "off"),
        "live_fire_slot": str(getattr(args, "live_fire_slot", "off") or "off"),
        "live_fire_payload_cap": int(getattr(args, "live_fire_payload_cap", 2) or 2),
        "live_nstate_band": str(getattr(args, "live_nstate_band", "off") or "off"),
        "live_nstate_episodes": str(getattr(args, "live_nstate_episodes", "off") or "off"),
        "live_dim2_floor_k": str(getattr(args, "live_dim2_floor_k", "off") or "off"),
        "live_dim2_fire_floor": str(getattr(args, "live_dim2_fire_floor", "off") or "off"),
        "live_multidim_reject_consistent": str(
            getattr(args, "live_multidim_reject_consistent", "off") or "off"
        ),
        "live_multidim_reject_fallback_slack": str(
            getattr(args, "live_multidim_reject_fallback_slack", "off") or "off"
        ),
        "live_multidim_reject_fallback_compose": str(
            getattr(args, "live_multidim_reject_fallback_compose", "off") or "off"
        ),
        "live_multidim_compose_interior_margin": str(
            getattr(args, "live_multidim_compose_interior_margin", "1") or "1"
        ),
        "live_multidim_compose_aic_scale": str(
            getattr(args, "live_multidim_compose_aic_scale", "off") or "off"
        ),
        "live_multidim_compose_alphabet": str(
            getattr(args, "live_multidim_compose_alphabet", "episode") or "episode"
        ),
        "live_multidim_compose_sr_window": str(
            getattr(args, "live_multidim_compose_sr_window", "run") or "run"
        ),
        "live_multidim_compose_sr_closure": str(
            getattr(args, "live_multidim_compose_sr_closure", "bases") or "bases"
        ),
        "live_multidim_compose_consult": str(
            getattr(args, "live_multidim_compose_consult", "off") or "off"
        ),
        "live_multidim_compose_score": str(
            getattr(args, "live_multidim_compose_score", "post_score") or "post_score"
        ),
        "live_multidim_consult_scope": str(
            getattr(args, "live_multidim_consult_scope", "full") or "full"
        ),
        "live_multidim_compose_margin": str(
            getattr(args, "live_multidim_compose_margin", "0") or "0"
        ),
        "live_multidim_reject_promote": str(
            getattr(args, "live_multidim_reject_promote", "off") or "off"
        ),
        "live_multidim_reject_promote_slack": str(
            getattr(args, "live_multidim_reject_promote_slack", "off") or "off"
        ),
        "live_multidim_reject_skip_scope": str(
            getattr(args, "live_multidim_reject_skip_scope", "stale_only") or "stale_only"
        ),
        "live_newbest_require_finite_post": str(
            getattr(args, "live_newbest_require_finite_post", "off") or "off"
        ),
        "compose_refit_guard_b": str(getattr(args, "compose_refit_guard_b", "off") or "off"),
        "compose_pre_rank": str(getattr(args, "compose_pre_rank", "off") or "off"),
        "compose_budget_scope_b": str(
            getattr(args, "compose_budget_scope_b", "target") or "target"
        ),
        "rl_state_exempt_order": str(getattr(args, "rl_state_exempt_order", "off") or "off")
        .strip()
        .lower(),
        "compose_tiny_drop_b": str(getattr(args, "compose_tiny_drop_b", "raw") or "raw"),
        "compose_tiny_tau_b": float(
            getattr(args, "compose_tiny_tau_b", 0.01)
            if getattr(args, "compose_tiny_tau_b", None) is not None
            else 0.01
        ),
        "compose_ratio_log_b": str(getattr(args, "compose_ratio_log_b", "") or ""),
        "md_compose_min_keep": (
            "1"
            if str(getattr(args, "md_compose_min_keep", "off") or "off").strip().lower()
            in {"1", "1.0"}
            else "off"
        ),
        "md_compose_improve_eps": float(
            getattr(args, "md_compose_improve_eps", 0.0)
            if getattr(args, "md_compose_improve_eps", None) is not None
            else 0.0
        ),
        "compose_context_dump_b": str(getattr(args, "compose_context_dump_b", "") or ""),
        "rss_watchdog_gb": getattr(args, "rss_watchdog_gb", None),
        "aic_expand_guard": str(getattr(args, "aic_expand_guard", "off") or "off"),
        "aic_expand_cap": int(getattr(args, "aic_expand_cap", 20000) or 20000),
        "bound_k_b": str(getattr(args, "bound_k_b", "unexpanded") or "unexpanded"),
        "bound_log_b": str(getattr(args, "bound_log_b", "") or ""),
        "expand_scope_b": str(getattr(args, "expand_scope_b", "aic") or "aic"),
        "parse_fallback_b": str(getattr(args, "parse_fallback_b", "skip") or "skip"),
        "parse_log_b": str(getattr(args, "parse_log_b", "") or ""),
        "mech_shape_gate": bool(args.mech_shape_gate),
        "seed": int(args.seed),
        "bfgs_refinement_mode": args.bfgs_refinement_mode,
        "n_jobs": len(rows),
        "n_success": len(rows) - failures,
        "n_fail": failures,
        "jobs": rows,
    }
    out_path = args.output_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if mech_census_by_stem:
        capture_path = out_path.parent / "census_capture.json"
        capture_path.write_text(
            json.dumps(
                {
                    "stems": mech_census_by_stem,
                    "capture_tier": _capture_tier,
                    "harvest": _harvest_mode_final,
                    "maxdeg": _maxdeg_final,
                    "tau": float(args.mech_refit_tau),
                    "mech_census_const": str(
                        getattr(args, "mech_census_const", MECH_CENSUS_CONST_DEFAULT)
                        or MECH_CENSUS_CONST_DEFAULT
                    ),
                    "mech_sr_structure_refit": str(
                        getattr(args, "mech_sr_structure_refit", "off") or "off"
                    ),
                    "mech_sr_structure_score": str(
                        getattr(args, "mech_sr_structure_score", MECH_SR_STRUCTURE_SCORE_DEFAULT)
                        or MECH_SR_STRUCTURE_SCORE_DEFAULT
                    ),
                    "mech_sr_structure_k_unary": float(
                        getattr(
                            args, "mech_sr_structure_k_unary", MECH_SR_STRUCTURE_K_UNARY_DEFAULT
                        )
                    ),
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

    print("\n" + "=" * 80)
    print(f"Done: {len(rows) - failures}/{len(rows)} succeeded")
    print(f"Summary JSON: {out_path}")
    print("=" * 80)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
