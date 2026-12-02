from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_POINT_SAMPLE_RNG = np.random


def reset_point_sample_rng() -> None:
    global _POINT_SAMPLE_RNG
    _POINT_SAMPLE_RNG = np.random


_REPO_ROOT = Path(__file__).resolve().parents[1]
_MDBENCH_ROOT = _REPO_ROOT / "mdbench-main"
if _MDBENCH_ROOT.is_dir() and str(_MDBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_MDBENCH_ROOT))

from reinsympde.mdbench_bridge import (
    PDE_DISCOVERY_BENCHMARK_KWARGS,
    _delete_checkpoint,
    _use_e2e_workspace,
    ensure_model_pt_in,
    ensure_warmup_checkpoint_in,
    export_train_to_pde_data,
    persist_warmup_checkpoint_to_e2e_root,
    temp_e2e_workspace,
)
import reinsympde.term_selection as tsn
from reinsympde.term_selection import clear_denoiser_cache, main as term_selection_main
from reinsympde.pde_configs import get_pde_equation_config

DEFAULT_NPZ = Path("mdbench-main/processed/data/pde/kdv/kdv.npz")
DEFAULT_BFGS_MODE = PDE_DISCOVERY_BENCHMARK_KWARGS["bfgs_refinement_mode"]
FIXED_TERMS = ["u", "ux", "uxxx"]


def _nrob_census_names_mode(mode) -> str:
    m = str(mode or "fixed").strip().lower()
    if m not in ("fixed", "payload"):
        return "fixed"
    return m
_SAMPLER_COORD_KEYS = frozenset({"x", "y", "t"})
COARSE_Z_LOCAL_POLY_WINDOW = 9
COARSE_Z_LOCAL_POLY_DEGREE = 8
_SPATIAL_TERM_RE = re.compile(r"^u+x+$")


BENCH_DATA_DIR_CANDIDATES = (
    Path("PDE_data/Kdv"),
    Path("PDE_data/Kdv"),
)

SOURCE_TO_PDE = {
    "mdbench": "kdv",
    "bench": "Kdv",
}

PDE_ALIASES = {
    "kdv": "kdv",
    "advection1d": "advection1d",
    "burgers": "burgers",
    "heat1d": "heat_soil_uniform_1d_p1",
    "ks": "kuramoto_sivishinky",
    "advection_diffusion_2d": "advection_diffusion_2d",
    "nls": "nls",
}


def build_discovery_kwargs(
    quiet: bool = False,
    return_on_success: bool | None = None,
    grid_index_mode: str = "legacy_scatter",
    bfgs_refinement_mode: str | None = None,
    use_full_grid_sampling: bool = False,
    num_point_samples: int | None = None,
    episode_sample_size: int | None = None,
    finalize_scoring_mode: str | None = None,
    sr_beam_type: str | None = None,
    sr_beam_size: int | None = None,
    sr_beam_temperature: float | None = None,
    sr_num_beam_groups: int | None = None,
    sr_diversity_penalty: float | None = None,
    sr_skeleton_oversample: int | None = None,
    sr_max_per_skeleton: int | None = None,
    sr_diversity_boost_rounds: int | None = None,
    sr_diversity_boost_first_token_penalty: float | None = None,
    sr_diversity_boost_pool_target: int | None = None,
    sr_prephase_diversity_boost_rounds: int | None = None,
    sr_prephase_timeout_s: float | None = None,
    sr_prephase_pool_target: int | None = None,
    sr_prephase_beam_size: int | None = None,
    rl_proxy_reward_topk: int | None = None,
    rl_prephase_datasets_per_seq: int | None = None,
    rl_proxy_reward_mode: str | None = None,
    floor_halt_every_iter: bool | None = None,
    rl_sr_memo: bool | None = None,
    emit_nosr_timing: bool | None = None,
    outside_wall_subattr_b: bool | None = None,
    iter_ledger_b: bool | None = None,
    promise_skip_fallthrough: bool | None = None,
    promise_skip_fallthrough_scope: str | None = None,
    dspseq_member_exempt: bool | None = None,
    dspseq_rank_mode: str | None = None,
    dspseq_rank_dump: str | None = None,
    fire_slot_ledger: str | None = None,
    fire_slot_carryover: bool | None = None,
    carryover_cap: int | None = None,
    carryover_age: int | None = None,
    retain_mode: str | None = None,
    slot_top_k_b: int | None = None,
    fire_slot_sort_mode: str | None = None,
    fire_slot_sort_lam: float | None = None,
    fire_slot_sort_eps: float | None = None,
    preaic_provenance: str | None = None,
    fire_refine_top_k: int | None = None,
    episode_bfgs_refine_top_k: int | None = None,
    fire_subowner_observe: bool | None = None,
    fire_subowner_ledger: str | None = None,
    adopt_autopsy_json: str | None = None,
    simplify_abs_floor_mode: str | None = None,
    simplify_abs_ystd_k: float | None = None,
    aic_floor_mode: str | None = None,
    floor_margin_k: float | None = None,
    skip_mode_b: str | None = None,
    band_mode_b: str | None = None,
    band_widen: float | None = None,
    band_hi_mode: str | None = None,
    null_margin: float | None = None,
    fire_band_score: str | None = None,
    prefire_lstsq_trigger: str | None = None,
    lstsq_support: str | None = None,
    prefire_composed_trigger: str | None = None,
    atom_source_b: str | None = None,
    carry_expr_b: str | None = None,
    nrob_carry_band: str | None = None,
    nrob_carry_band_w_lo: float | None = None,
    nrob_carry_band_w_hi: float | None = None,
    nrob_carry_band_q: float | None = None,
    nrob_carry_band_final: str | None = None,
    nrob_carry_band_final_pool: str | None = None,
    nrob_carry_band_final_rule: str | None = None,
    nrob_carry_seed: str | None = None,
    nrob_carry_sr_window: str | None = None,
    nrob_carry_sr_closure: str | None = None,
    nrob_carry_sr_nonpoly: str | None = None,
    nrob_carry_sr_guard: str | None = None,
    nrob_sr_core_credit: str | None = None,
    nrob_sr_emit_route: str | None = None,
    nrob_noisy_residual_product_notes: str | None = None,
    nrob_noisy_hf_sr_residual_score: str | None = None,
    nrob_noisy_hf_sibling_divisor_closure: str | None = None,
    nrob_noisy_sr_seed_divisor_closure: str | None = None,
    nrob_noisy_sr_seed_divisor_scope: str | None = None,
    nrob_noisy_hf_sibling_breadth: str | None = None,
    nrob_noisy_hf_sibling_gate_ref: str | None = None,
    nrob_noisy_hf_pool_gap_relax: str | None = None,
    nrob_noisy_hf_sr_coord_suppress: str | None = None,
    nrob_noisy_hf_mse_ceiling: str | None = None,
    nrob_noisy_hf_sr_mul_mutation_bias: str | None = None,
    nrob_noisy_hf_sr_search_volume: str | None = None,
    nrob_noisy_hf_sr_denoise_column_cleanup: str | None = None,
    nrob_noisy_hf_sr_decode_temperature: str | None = None,
    nrob_noisy_hf_sr_uhat_denoise_refine: str | None = None,
    nrob_denoiser_cache_isolate: str | None = None,
    nrob_uhat_refine_wrap_gate: str | None = None,
    nrob_uhat_refine_wrap_z_tau: float | None = None,
    nrob_uhat_refine_wrap_r_tau: float | None = None,
    nrob_uhat_refine_wrap_field: str | None = None,
    nrob_uhat_refine_wrap_skip: str | None = None,
    nrob_uhat_refine_surface: str | None = None,
    nrob_n2_pad_follow_wrap: str | None = None,
    nrob_n2_pad_width_frac: float | None = None,
    nrob_n2_spec_admit: str | None = None,
    nrob_n2_spec_admit_z: float | None = None,
    nrob_uhat_refine_hf_guard_rho: float | None = None,
    nrob_uhat_refine_hf_guard_fallback: str | None = None,
    nrob_noisy_hf_sr_residual_guided_select: str | None = None,
    nrob_band_final_resid_weight: str | None = None,
    nrob_noisy_hf_sr_residual_dual_hypothesis_protect: str | None = None,
    nrob_noisy_hf_sr_dual_hyp_atoms_pick_pressure: str | None = None,
    nrob_dual_hyp_atoms_prepick_protect: str | None = None,
    nrob_dual_hyp_same_scorer: str | None = None,
    nrob_noisy_hf_sr_dual_hyp_winner_apply_commit: str | None = None,
    nrob_noisy_hf_sr_eiv_uhat_target_aic_pick: str | None = None,
    nrob_noisy_hf_sr_committed_atoms_hygiene: str | None = None,
    nrob_noisy_hf_sr_eiv_lambda_unit_scale_pick: str | None = None,
    nrob_noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene: str | None = None,
    nrob_noisy_hf_sr_organic_product_ledger_merge: str | None = None,
    nrob_noisy_hf_sr_clear_product_prefer_state_order1: str | None = None,
    nrob_noisy_hf_sr_product_protect_residual_clear_order2_coprod: str | None = None,
    nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic: str | None = None,
    nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit: str | None = None,
    nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer: str | None = None,
    nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer: str | None = None,
    nrob_noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic: str | None = None,

    nrob_noisy_hf_sr_multiterm_emitted_offer: str | None = None,
    nrob_multiterm_compete_tie: str | None = None,
    nrob_multiterm_oob_gate: str | None = None,
    nrob_noisy_hf_sr_clear_product_prune_protect: str | None = None,
    nrob_noisy_hf_sr_force_drop_nonprotected_clear_products: str | None = None,
    nrob_noisy_hf_sr_force_drop_nonprotected_clear_atoms: str | None = None,
    nrob_noisy_hf_sr_post_drop_fullgrid_relstsq: str | None = None,
    nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq: str | None = None,
    nrob_compose_band_stash: str | None = None,
    nrob_carry_md_reject: str | None = None,
    nrob_full_grid_estimator_stamp: str | None = None,
    nrob_full_grid_lowpass_stamp: str | None = None,
    nrob_noisy_sr_refit_min_keep_1: str | None = None,
    nrob_noisy_sr_refit_min_keep_floor: str | None = None,
    nrob_noisy_sr_final_c_mode: str | None = None,
    nrob_noisy_field_gates: str | None = None,
    nrob_noisy_sr_refit_floor_rmin: float | None = None,
    nrob_noisy_carry_relabel_ineligible: str | None = None,
    trigger_score_scope: str | None = None,
    skip_confirm_mode: str | None = None,
    skip_confirm_max: int | None = None,
    adopt_propagate: str | None = None,
    adopt_floor_mode: str | None = None,
    adopt_margin_k: float | None = None,
    dim2_fire_floor: str | None = None,
    nrob_noisy_fire_floor: str | None = None,
    nrob_noisy_fire_floor_k: float | None = None,
    multidim_reject_consistent: str | None = None,
    multidim_reject_fallback_slack: str | None = None,
    multidim_reject_fallback_compose: str | None = None,
    compose_interior_margin: str | None = None,
    compose_aic_scale: str | None = None,
    compose_alphabet: str | None = None,
    sr_finals_window: str | None = None,
    sr_finals_closure: str | None = None,
    compose_refit_guard_b: str | None = None,
    full_grid_score_stream: str | None = None,
    full_grid_score_chunk: int | None = None,
    parity_log: str | None = None,
    compose_budget_scope_b: str | None = None,
    compose_pre_rank: str | None = None,
    compose_tiny_drop_b: str | None = None,
    compose_tiny_tau_b: float | None = None,
    compose_ratio_log_b: str | None = None,
    md_compose_min_keep: str | None = None,
    md_compose_improve_eps: float | None = None,
    compose_context_dump_b: str | None = None,
    rss_watchdog_gb: float | None = None,
    aic_expand_guard: str | None = None,
    aic_expand_cap: int | None = None,
    bound_k_b: str | None = None,
    bound_log_b: str | None = None,
    expand_scope_b: str | None = None,
    parse_fallback_b: str | None = None,
    parse_log_b: str | None = None,
    compose_consult: str | None = None,
    compose_score: str | None = None,
    compose_margin: float | None = None,
    multidim_reject_promote: str | None = None,
    multidim_reject_promote_slack: str | None = None,
    multidim_reject_skip_scope: str | None = None,
    newbest_require_finite_post: str | None = None,
    adopt_score_gate: str | None = None,
    sr_cascade_fire_relstsq_mode: str | None = None,
    fire_admit_mode: str | None = None,
    admit_margin_k: float | None = None,
    mse_ceiling_mode: str | None = None,
    rebfgs_floor_mode: str | None = None,
    gap_mode_b: str | None = None,
    allow_global_term_repeat: bool | None = None,
    global_record_reset_ratio: float | None = None,
    sr_diversity_boost_stagnation_exit_patience: int | None = None,
    sr_max_generated_len: int | None = None,
    sr_diversity_boost_initial_skeletons=None,
    sr_diversity_boost_initial_first_tokens=None,
    sr_diversity_boost_max_per_skeleton: int | None = None,
    sr_diversity_boost_score_noise_std: float | None = None,
    sr_diversity_boost_family_mode: str | None = None,
    sr_diversity_boost_seed_anywhere_ops: str | None = None,
    sr_diversity_boost_anywhere_penalty: float | None = None,
    sr_aic_rank_mode: str | None = None,
    sr_mech_cmp_holdout_frac: float | None = None,
    sr_mech_cmp_holdout_offset: int | None = None,
    sr_mech_cmp_holdout_apply: str | None = None,
    sr_mech_final_holdout_cmp: bool | None = None,
    sr_mech_cmp_holdout_margin: float | None = None,
    sr_mech_guard_scope: str | None = None,
    live_sat_anywhere_b: bool | None = None,
    sat_share_threshold: float | None = None,
    sat_anywhere_penalty: float | None = None,
    sat_scope_b: str | None = None,
    dump_decode_payload: str | None = None,
    armed_merge: str | None = None,
    sr_diversity_boost_family_ban_top_m: int | None = None,
    sr_diversity_boost_protect_mul_mode: str | None = None,
    sr_diversity_boost_candidate_census: bool | None = None,
    sr_diversity_boost_census_top_k: int | None = None,
    sr_diversity_boost_census_term_names=None,
    nrob_census_names: str | None = None,
    sr_diversity_boost_postpool_ledger: str | None = None,
    sr_census_sibling_refit: bool | None = None,
    sr_census_sibling_trigger: str | None = None,
    sr_census_refit_adopt_aic_mode: str | None = None,
    sr_prefer_census_sibling_refit: bool | None = None,
    sr_census_sibling_strip_variants: bool | None = None,
    sr_census_sibling_strip_variant_set: str | None = None,
    sr_census_sibling_strip_max_variants: int | None = None,
    sr_census_sibling_variant_ledger: bool | None = None,
    sr_census_sibling_strip_v2_precondition_mode: str | None = None,
    sr_census_sibling_strip_refit_clamp: str | None = None,
    sr_census_sibling_harvest: str | None = None,
    sr_census_sibling_harvest_descend_ops: str | None = None,
    sr_census_sibling_harvest_binary_mode: str | None = None,
    refit_prune_mode: str | None = None,
    prune_max_drops: int | None = None,
    prune_min_keep: int | None = None,
    prune_improve_eps: float | None = None,
    sr_cascade_seed_first_token_bans: bool | None = None,
    sr_beam1_diversity_boost_cascade: bool | None = None,
    sr_aic_margin: float | None = None,
    sr_cascade_early_stop_aic_floor: float | None = None,
    sr_cascade_distraction_aic_floor: float | None = None,
    sr_cascade_re_bfgs_aic_floor: float | None = None,
    sr_cascade_post_bfgs_top_k_cap: int | None = None,
    sr_cascade_post_bfgs_early_accept: bool | None = None,
    sr_cascade_min_episode_gap: int | None = None,
    sr_cascade_first_seen_fire: str | None = None,
    sr_cascade_first_seen_fire_cap: int | None = None,
    sr_cascade_mse_pick_factor: float | None = None,
    sr_cascade_mse_pick_aic_ceiling: float | None = None,
    sr_cascade_buffer_min_gap: float | None = None,
    sr_cascade_buffer_min_mode_skel_freq: float | None = None,
    sr_cascade_buffer_max_mse_cv: float | None = None,
    sr_aic_ut_quantile: float | None = None,
    sr_cascade_sample_top_k: int | None = None,
    sr_cascade_fire_diversity_boost_rounds: int | None = None,
    sr_cascade_fire_pool_target: int | None = None,
    fire_beam: int | None = None,
    fire_rng_isolate: bool = False,
    two_tier_fire: bool = False,
    t1_rounds_b: int = 1,
    t1_pool: int | None = None,
    t1_sample: int | None = None,
    escalate_margin: float = 0.0,
    sr_cascade_fire_sample_top_k: int | None = None,
    sr_cascade_fire_sample_top_k_per_payload: bool = False,
    sr_cascade_fire_family_ban_top_m: int | None = None,
    sr_cascade_fire_protect_mul_mode: str | None = None,
    sr_cascade_fire_decode_deadline_s: float | None = None,
    sr_cascade_fire_max_fires: int | None = None,
    sr_cascade_fire_gate_dedup: bool | None = None,
    sr_cascade_fire_wall_cap_s: float | None = None,
    sr_cascade_fire_confirm_halt: bool | None = None,
    sr_cascade_parity_legacy_mode: bool | None = None,
    g8cr_fire_ledger_json: str | None = None,
    fire_capture_dir: str | None = None,
    replay_points_npz: str | None = None,
    replay_bans_json: str | None = None,
    replay_bans_mode: str | None = None,
    replay_force_cascade_arm: bool = False,
    characterize_aic_inputs: str | None = None,
    entries_aic_ledger: str | None = None,
    aic_first_rerank: bool = False,
    rerank_top_k: int = 0,
    aic_source_b: str = "fresh_full_grid",
    mfh_no_worse_escape_adopt: bool | None = None,
    mfh_sparse_escape: bool | None = None,
    g8cr_fire_budget: int | None = None,
    admit_membership: str | None = None,
    membership_observe: bool | None = None,
    score_skip_threshold: float | None = None,
    score_skip_agg: str | None = "mean",
    skip_cmp_b: str | None = None,
    mfh_fire_batch_width: int | None = None,
    prelock2_capture_dir: str | None = None,
    pin_match_mode: str | None = None,
    pin_replace_any: bool | None = None,
    min_keep_b: int | None = None,
    stub_bag_attach: bool | None = None,
    stub_bag_precap: bool | None = None,
    memo_member_exempt: str | None = None,
    member_replay_cap: int | None = None,
    g8cr_fire_payload_cap: int | None = None,
    g8cr_refire_aic_floor: float | None = None,
    g8cr_refire_max_per_key: int | None = None,
    g8cr_refire_rounds: int | None = None,
    g8cr_refire_pool_target: int | None = None,
    g8cr_refire_junk_token_ban: bool | None = None,
    g8cr_refire_noise_std: float | None = None,
    g8cr_refire_global_cap: int | None = None,
    condemn_adopted_families: bool | None = None,
    condemn_top_k: int | None = None,
    condemn_cap: int | None = None,
    fire_redraw_retry_b: bool | None = None,
    fire_redraw_ladder_b=None,
    fire_redraw_max_per_fire_b: int | None = None,
    fire_redraw_run_cap_b: int | None = None,
    fire_redraw_whiff_b: str | None = None,
    fire_redraw_adopt_mode_b: str | None = None,
    fire_redraw_adopt_margin_b: float | None = None,
    noisy_redraw_adopt_floor: str | None = None,
    noisy_redraw_adopt_floor_k: float | None = None,
    final_pick_b: str | None = None,
    final_pick_margin: float | None = None,
    noisy_final_pick_trigger: str | None = None,
    noisy_wrap_atom_poly_trigger: str | None = None,
    noisy_wrap_atom_poly_degree: int | None = None,
    noisy_wrap_atom_poly_scope: str | None = None,
    noisy_reconcile_wrap_free: str | None = None,
    noisy_reconcile_wrap_free_lstsq: str | None = None,
    noisy_reconcile_wrap_free_prune: str | None = None,
    noisy_reconcile_wrap_free_prune_max_drops: int | None = None,
    noisy_reconcile_wrap_free_prune_min_keep: int | None = None,
    noisy_reconcile_wrap_free_prune_improve_eps: float | None = None,
    noisy_reconcile_wrap_free_source: str | None = None,
    noisy_reconcile_wrap_free_alphabet_clamp: str | None = None,
    sibling_seed_mode: str | None = None,
    noisy_sibling_star_seed_mode: str | None = None,
    noisy_sibling_aic_floor_mode: str | None = None,
    noisy_sibling_aic_floor_rho: float | None = None,
    seed_max_degree: int | None = None,
    seed_scope_b: str | None = None,
    sibling_stray_floor_tau: float | None = None,
    face_fit_mask_m: int | None = None,
    face_fit_trigger_tau: float | None = None,
    face_fit_estimator: str | None = None,
    noisy_refit_estimator: str | None = None,
    noisy_refit_c_mode: str | None = None,
    noisy_refit_one_basis_policy: str | None = None,
    bandproj_score_band_project: float | None = None,
    bandproj_score_band_min_kc: int | None = None,
    noisy_column_band_project: float | None = None,
    bandproj_alphabet_poly_prune_max_drops: int | None = None,
    bandproj_alphabet_poly_prune_min_keep: int | None = None,
    redraw_run_seed=None,
    first_fire_enrich: bool | None = None,
    first_fire_samples: int | None = None,
    first_fire_point_seed: int | None = None,
    fire_canonical_repin_ps: int | None = None,
    fire_repin_scope: str | None = None,
    sr_cascade_fire_residual_deflate: bool | None = None,
    sr_cascade_fire_residual_deflate_base: str | None = None,
    sr_cascade_fire_residual_deflate_max_peels: int | None = None,
    peel_residual_grid: str | None = None,
    peel_compose: str | None = None,
    sr_cascade_resimplify_after_re_bfgs: bool | None = None,
    early_stopping_aic_only: bool | None = None,
    gt_free_b: bool | None = None,
    rl_first_pass_floor_policy: str | None = None,
    gt_free_quorum_halt: bool | None = None,
    finalize_winner_only_simplify: bool | None = None,
    finalize_winner_only_fullgrid_tree_score: bool | None = None,
    finalize_winner_rank_source: str | None = None,
    finalize_winner_rank_top_k: int | None = None,
    quorum_k: int | None = None,
    quorum_coeff_rel_tol: float | None = None,
    quorum_max_cascade_fires: int | None = None,
    independence_confirm_farm: bool | None = None,
    icf_wall_budget_s: float | None = None,
    icf_explore_frac: float | None = None,
    icf_exploit_frac: float | None = None,
    icf_farm_eligible_quality_band: str | None = None,
    icf_farm_max_attempts_per_skeleton: int | None = None,
    icf_farm_cooldown_cascade_rounds: int | None = None,
    icf_farm_global_max_schedules: int | None = None,
    icf_soft_explore_diversity: bool | None = None,
    fold_invariance_halt: bool | None = None,
    fih_n_folds: int | None = None,
    fih_coeff_spread_rel_tol: float | None = None,
    fih_fold_quality_collapse_factor: float | None = None,
    fih_micro_quorum_k: int | None = None,
    fih_ade_partner_seek_budget_max: int | None = None,
    fih_micro_quorum_coeff_rel_tol: float | None = None,
    fih_prefer_soft_diversity_boost: bool | None = None,
    fih_soft_diversity_boost_first_token_penalty: float | None = None,
    fih_rl_residual_bonus_scale: float | None = None,
    fih_rl_residual_bonus_cap: float | None = None,
    fih_fold_split_seed: int | None = None,
    fih_sufficiency_probe_enabled: bool | None = None,
    fih_sufficiency_probe_rel_improvement: float | None = None,
    fih_sufficiency_probe_max_terms: int | None = None,
    fih_sufficiency_probe_min_fold_hits: int | None = None,
    fih_allow_fold_like_micro_quorum: bool | None = None,
    fih_library_ceiling_enabled: bool | None = None,
    fih_library_ceiling_mse_slack: float | None = None,
    fih_residual_orthogonality_enabled: bool | None = None,
    fih_residual_orthogonality_n_perm: int | None = None,
    fih_residual_orthogonality_block_size: int | None = None,
    fih_residual_orthogonality_alpha: float | None = None,
    fih_shadow_guidance_enabled: bool | None = None,
    fih_shadow_support_coeff_threshold: float | None = None,
    fih_shadow_support_top_k: int | None = None,
    fih_shadow_rl_credit_zero_overlap_penalty: float | None = None,
    fih_shadow_rl_credit_overlap_bonus: float | None = None,
    fih_shadow_sr_downweight_factor: float | None = None,
    fih_shadow_diversity_boost_pushes_cap_per_round: int | None = None,
    necessity_jackknife_halt: bool | None = None,
    njh_n_blocks: int | None = None,
    njh_necessity_rel_margin: float | None = None,
    njh_sufficiency_rel_tol: float | None = None,
    njh_coeff_spread_rel_tol: float | None = None,
    njh_min_witnesses: int | None = None,
    njh_block_split_seed: int | None = None,
    refit_agreement_halt: bool | None = None,
    rah_max_sr_retries: int | None = None,
    rah_agree_k: int | None = None,
    rah_coeff_rel_tol: float | None = None,
    rah_fire_aic_rel_tol: float | None = None,
    rah_min_agree_terms: int | None = None,
    rah_agree_aic_rel_tol: float | None = None,
    rah_max_skel_chars: int | None = None,
    rah_nonlinear_requires_field: bool | None = None,
    cra_enabled: bool | None = None,
    cra_max_rounds: int | None = None,
    cra_agree_k: int | None = None,
    cra_coeff_rel_tol: float | None = None,
    cra_aic_rel_tol: float | None = None,
    cra_ban_top_m: int | None = None,
    cra_ban_cap_total: int | None = None,
    cra_first_token_penalty: float | None = None,
    cra_min_agree_terms: int | None = None,
    cra_accept_aic_rel_margin: float | None = None,
    cra_accept_aic_ceiling: float | None = None,
    cra_min_agree_pairs: int | None = None,
    cra_accept_min_round: int | None = None,
    cra_require_perturbed_pair: bool | None = None,
    cra_accept_rel_resid_max: float | None = None,
    cra_ban_ops_anywhere: bool | None = None,
    cra_anywhere_ban_cap: int | None = None,
    cra_anywhere_penalty: float | None = None,
    cra_decode_jitter_std: float | None = None,
    cra_proactive_anywhere: bool | None = None,
    cra_proactive_anywhere_scope: str | None = None,
    cra_proactive_anywhere_penalty: float | None = None,
    cra_sr_beam_size: int | None = None,
    cra_sr_diversity_boost_pool_target: int | None = None,
    support_coeff_agreement_halt: bool | None = None,
    scah_max_sr_retries: int | None = None,
    scah_agree_k: int | None = None,
    scah_coeff_rel_tol: float | None = None,
    scah_fire_aic_rel_tol: float | None = None,
    scah_min_agree_terms: int | None = None,
    scah_support_coeff_atol: float | None = None,
    scah_dominance_rel_margin: float | None = None,
    scah_holdout_frac: float | None = None,
    scah_retry_seed_stride: int | None = None,
    free_form_equivalence_halt: bool | None = None,
    ffeh_holdout_frac: float | None = None,
    ffeh_rel_resid_tol: float | None = None,
    ffeh_split_stability_rel_tol: float | None = None,
    ffeh_outcome_resid_rel_tol: float | None = None,
    ffeh_lsq_demote_ratio: float | None = None,
    ffeh_agree_k: int | None = None,
    ffeh_max_diversify_retries: int | None = None,
    ffeh_global_max_diversify_schedules: int | None = None,
    ffeh_max_eval_points: int | None = None,
    ffeh_min_eval_points: int | None = None,
    ffeh_retry_seed_stride: int | None = None,
    ffeh_fire_aic_rel_tol: float | None = None,
    margin_frontier_halt: bool | None = None,
    mfh_margin: float | None = None,
    mfh_consecutive_n: int | None = None,
    mfh_top_k: int | None = None,
    mfh_distinct_corr: float | None = None,
    mfh_ablation_min_degrade: float | None = None,
    mfh_ablation_max_ops: int | None = None,
    mfh_holdout_frac: float | None = None,
    mfh_max_diversify_retries: int | None = None,
    mfh_global_max_diversify_schedules: int | None = None,
    mfh_retry_seed_stride: int | None = None,
    mfh_fire_aic_rel_tol: float | None = None,
    mfh_min_eval_points: int | None = None,
    mfh_max_eval_points: int | None = None,
    mfh_sparse_aic_slack: float | None = None,
    mfh_sparse_evict_extra: int | None = None,
    mfh_wall_budget_s: float | None = None,
    mfh_residual_deflation_max: int | None = None,
    mfh_wall_first_fire_frac: float | None = None,
    mfh_wall_force_halt_frac: float | None = None,
    mfh_predecode_ewma_alpha: float | None = None,
    mfh_predecode_min_beam: int | None = None,
    mfh_predecode_min_sample_top_k: int | None = None,
    mfh_predecode_min_diversity_boost_rounds: int | None = None,
    mfh_predecode_enable_early_exit: bool | None = None,
    mfh_predecode_safety_frac: float | None = None,
    mfh_deflation_dup_corr: float | None = None,
    mfh_deflation_force_keep: bool | None = None,
    mfh_deflation_base_diversity_boost: bool | None = None,
    mfh_deflation_peer_cascade: bool | None = None,
    mfh_deflation_peer_max_rounds: int | None = None,
    mfh_residual_dominance_halt: bool | None = None,
    mfh_rd_rel_thresh: float | None = None,
    mfh_rd_peer_margin: float | None = None,
    mfh_rd_mdl_stable_k: int | None = None,
    mfh_rd_mdl_lambda: float | None = None,
    mfh_rd_soft_wall_relax_k: bool | None = None,
    mfh_rd_soft_wall_relax_margin: bool | None = None,
    mfh_rd_soft_wall_relax_thresh: bool | None = None,
    mfh_diversity_boost_diet: bool | None = None,
    mfh_diversity_boost_max_insert_per_iter: int | None = None,
    mfh_diversity_boost_max_total: int | None = None,
    mfh_sterile_cooldown_fires: int | None = None,
    mfh_sterile_penalty: float | None = None,
    mfh_sterile_max_entries: int | None = None,
    mfh_multi_anchor_beam: bool | None = None,
    mfh_beam_k: int | None = None,
    mfh_beam_max_k: int | None = None,
    mfh_joint_refit: bool | None = None,
    mfh_pending_deadline_attempts: int | None = None,
    mfh_pending_deadline_wall_frac: float | None = None,
    mfh_candidate_bus: bool | None = None,
    mfh_bus_dedupe: bool | None = None,
    mfh_bus_diversity_boost_at_boundary: bool | None = None,
    mfh_bus_rl_only: bool | None = None,
    mfh_rl_context: bool | None = None,
    mfh_arb_pool_demoted_quarantine_N: int | None = None,
    mfh_scheduled_arb: bool | None = None,
    mfh_scheduled_arb_every_ingests: int | None = None,
    mfh_scheduled_arb_wall_frac: float | None = None,
    mfh_rl_term_prior: bool | None = None,
    mfh_rl_term_prior_lo: float | None = None,
    mfh_rl_term_prior_hi: float | None = None,
    mfh_ablation_demote_n: int | None = None,
    mfh_ablation_demote_max_per_run: int | None = None,
    mfh_offdist_gate: bool | None = None,
    mfh_offdist_frac: float | None = None,
    mfh_offdist_axis: str | None = None,
    mfh_offdist_degrade_max: float | None = None,
    mfh_offdist_abs_slack: float | None = None,
    mfh_offdist_max_refusals: int | None = None,
    mfh_symmetry_gate: bool | None = None,
    mfh_symmetry_axes: str | None = None,
    mfh_symmetry_shift_frac: float | None = None,
    mfh_symmetry_degrade_max: float | None = None,
    mfh_symmetry_abs_slack: float | None = None,
    mfh_symmetry_max_refusals: int | None = None,
    mfh_loto_gate: bool | None = None,
    mfh_loto_min_degrade: float | None = None,
    mfh_loto_max_drops: int | None = None,
    mfh_loto_reemerge_corr: float | None = None,
    mfh_loto_max_decodes: int | None = None,
    mfh_loto_diversity_boost_cap: int | None = None,
    mfh_loto_diversity_boost_decay: float | None = None,
    mfh_loto_diversity_boost_penalty: float | None = None,
    mfh_loto_stall_ticks: int | None = None,
    mfh_loto_confirm_on_no_prune: bool | None = None,
    mfh_loto_max_refusals: int | None = None,
    mfh_loto_soft_wall_frac: float | None = None,
    mfh_confirm_backend: str | None = None,
    mfh_wf_num_testfns: int | None = None,
    mfh_wf_tourney_margin: float | None = None,
    mfh_wf_stability_resamples: int | None = None,
    mfh_wf_coeff_stability_tol: float | None = None,
    mfh_diversity_boost_ladder: bool | None = None,
    mfh_ladder_max_rungs: int | None = None,
    mfh_ladder_ban_top_m: int | None = None,
    mfh_ladder_ban_cap_total: int | None = None,
    mfh_ladder_rung_diversity_boost_rounds: str | None = None,
    mfh_ladder_ban_fam_top_m: int | None = None,
    mfh_ladder_fam_ban_cap: int | None = None,
    mfh_ladder_min_rungs_before_exit: int | None = None,
    mfh_ladder_rounds_cap: int | None = None,
    mfh_ladder_seed_first_tokens: bool | None = None,
    mfh_ladder_rl_malus: bool | None = None,
    mfh_ladder_growth_escalation: bool | None = None,
    mfh_sample_portfolio: bool | None = None,
    mfh_portfolio_draws: int | None = None,
    mfh_portfolio_seed_substride: int | None = None,
    mfh_portfolio_cheap_beam: int | None = None,
    mfh_portfolio_cheap_sample_top_k: int | None = None,
    mfh_portfolio_min_draws: int | None = None,
    mfh_identity_spread: bool | None = None,
    mfh_id_spread_strata: int | None = None,
    mfh_id_spread_xrefit: bool | None = None,
    mfh_id_spread_xrefit_tol: float | None = None,
    mfh_id_spread_xrefit_max_defers: int | None = None,
    mfh_subset_descent: bool | None = None,
    mfh_sd_top_k: int | None = None,
    mfh_sd_rung_wall_frac: float | None = None,
    mfh_sd_include_full_superset: bool | None = None,
    mfh_sd_pruner: str | None = None,
    mfh_head_quota: int | None = None,
    mfh_head_quota_heads: str | None = None,
    mfh_diversify_ban_top_m_schedule: str | None = None,
    mfh_sd_phase_b: bool | None = None,
    mfh_sd_diversity_boost_rounds_cap: int | None = None,
    mfh_sd_early_exit_on_confirm: bool | None = None,
    mfh_sd_micro_decode: bool | None = None,
    mfh_sd_micro_max_calls: int | None = None,
    mfh_sd_micro_call_rounds: int | None = None,
    mfh_sd_micro_call_est_s: float | None = None,
    mfh_sd_micro_safety_frac: float | None = None,
    mfh_sd_micro_beam_size: int | None = None,
    mfh_sd_micro_pool_target: int | None = None,
    mfh_view_portfolio: bool | None = None,
    mfh_vp_views: int | None = None,
    mfh_vp_micro_beam: int | None = None,
    mfh_vp_micro_pool: int | None = None,
    mfh_vp_micro_rounds: int | None = None,
    mfh_vp_sterile_min_distinct: int | None = None,
    mfh_vp_temp_ladder: str | None = None,
    mfh_vp_temp_max_rungs: int | None = None,
    mfh_vp_refit_pool: bool | None = None,
    mfh_vp_motif_cap: int | None = None,
    mfh_vp_motif_decay_fires: int | None = None,
    mfh_residual_peel: bool | None = None,
    mfh_rp_bags: int | None = None,
    mfh_rp_trunc_rel: float | None = None,
    mfh_rp_accept_floor: float | None = None,
    mfh_rp_max_stages: int | None = None,
    mfh_rp_improve_min: float | None = None,
    mfh_rp_motif_cap: int | None = None,
    mfh_noref_refit_top_k: int | None = None,
    mfh_noref_refit_order: str | None = None,
    mfh_skelarch: bool | None = None,
    mfh_skelarch_cap: int | None = None,
    mfh_skelarch_refit_top_k: int | None = None,
    mfh_skelarch_order: str | None = None,
    mfh_skelarch_max_halt_defers: int | None = None,
    n_episodes: int | None = None,
    greedy_only_decode: bool | None = None,
    select_mode: str | None = None,
    select_refit_top_k: int | str | None = None,
    select_rerank_scorer: str | None = None,
    select_simplify_mode: str | None = None,
    target_time_derivative: str | None = None,
    reuse_warmup_checkpoint: bool | None = None,
    use_clean_data: bool | None = None,
    noise_level: float | None = None,
    noisy_loss_profile: str | None = None,
    freq_hf_spectral_weight: float | None = None,
    freq_hf_deriv_hf_weight: float | None = None,
    freq_hf_deriv_hf_terms=None,
    freq_hf_cutoff_ratio: float | None = None,
    freq_lowfit_axes: str | None = None,
    freq_hf_full_every_n: int | None = None,
    freq_hf_full_every_n_ref_bs: int | None = None,
    freq_hf_full_cadence_scope: str | None = None,
    freq_hf_full_spectral_weight_scope: str | None = None,
    freq_hf_full_spectral_weight_mult: float | None = None,
    freq_hf_full_t_chunk: int | None = None,
    freq_hf_full_t_subset: int | None = None,
    freq_hf_norm_scale: str | None = None,
    freq_hf_full_fade: str | None = None,
    freq_hf_full_fade_warmup_frac: float | None = None,
    freq_hf_cutoff_mode: str | None = None,
    freq_hf_floor_k: float | None = None,
    freq_hf_cutoff_source: str | None = None,
    freq_hf_edge_margin: float | None = None,
    freq_dcfair_mode: str | None = None,
    freq_wiener_p: float | None = None,
    freq_wiener_c: float | None = None,
    freq_wiener_q: float | None = None,
    freq_wiener_floor_source: str | None = None,
    freq_wiener_psd: str | None = None,
    freq_erradapt_floor: str | None = None,
    freq_erradapt_wmax: float | None = None,
    freq_erradapt_gamma: float | None = None,
    freq_erradapt_renorm: str | None = None,
    freq_patch_vectorize_columns: bool = False,
    freq_patch_vectorize_2d: bool = False,
    log_every_n_epochs_b: int | None = None,
    freq_deriv_lowband_weight: float | None = None,
    freq_deriv_lowband_t_chunk: int | None = None,
    freq_deriv_lowband_cutoff_ratio: float | None = None,
    freq_deriv_lowband_terms=None,
    noisy_denoise_norm_strategy: str | None = None,
    noisy_coord_freq_dual_channel: bool = False,
    noisy_denoise_norm_auto_ratio: float | None = None,
    noisy_denoise_lr_schedule=None,
    noisy_denoise_epochs: int | None = None,
    noisy_denoise_batch_size: int | None = None,
    noisy_denoise_batch_trigger: str | None = None,
    noisy_denoise_batch_tau: float | None = None,
    noisy_denoise_fast_loader: bool = False,
    noisy_denoise_fast_loader_scope: str | None = None,
    noisy_denoise_hidden_dim: int | None = None,
    rl_state_exempt_order: str | None = None,
    rl_coord_mode: str | None = None,
    rl_min_terms_nstate: int | None = None,
) -> dict:
    kwargs = copy.deepcopy(PDE_DISCOVERY_BENCHMARK_KWARGS)
    kwargs["grid_index_mode"] = grid_index_mode
    kwargs["use_full_grid_sampling"] = bool(use_full_grid_sampling)
    kwargs["quiet"] = quiet
    if return_on_success is not None:
        kwargs["return_on_success"] = bool(return_on_success)
    if bfgs_refinement_mode is not None:
        kwargs["bfgs_refinement_mode"] = bfgs_refinement_mode
    if select_mode is not None:
        kwargs["select_mode"] = select_mode
    if select_refit_top_k is not None:
        kwargs["select_refit_top_k"] = select_refit_top_k
    if select_rerank_scorer is not None:
        kwargs["select_rerank_scorer"] = select_rerank_scorer
    if select_simplify_mode is not None:
        kwargs["select_simplify_mode"] = select_simplify_mode
    if num_point_samples is not None:
        kwargs["num_point_samples"] = int(num_point_samples)
    if episode_sample_size is not None:
        kwargs["episode_sample_size"] = int(episode_sample_size)
    if finalize_scoring_mode is not None:
        kwargs["finalize_scoring_mode"] = finalize_scoring_mode
    if sr_beam_type is not None:
        kwargs["sr_beam_type"] = sr_beam_type
    if sr_beam_size is not None:
        kwargs["sr_beam_size"] = int(sr_beam_size)
    if sr_beam_temperature is not None:
        kwargs["sr_beam_temperature"] = sr_beam_temperature
    if sr_num_beam_groups is not None:
        kwargs["sr_num_beam_groups"] = int(sr_num_beam_groups)
    if sr_diversity_penalty is not None:
        kwargs["sr_diversity_penalty"] = float(sr_diversity_penalty)
    if sr_skeleton_oversample is not None:
        kwargs["sr_skeleton_oversample"] = int(sr_skeleton_oversample)
    if sr_max_per_skeleton is not None:
        kwargs["sr_max_per_skeleton"] = int(sr_max_per_skeleton)
    if sr_diversity_boost_rounds is not None:
        kwargs["sr_diversity_boost_rounds"] = int(sr_diversity_boost_rounds)
    if sr_diversity_boost_first_token_penalty is not None:
        kwargs["sr_diversity_boost_first_token_penalty"] = float(sr_diversity_boost_first_token_penalty)
    if sr_diversity_boost_pool_target is not None:
        kwargs["sr_diversity_boost_pool_target"] = int(sr_diversity_boost_pool_target)
    if sr_prephase_diversity_boost_rounds is not None:
        kwargs["sr_prephase_diversity_boost_rounds"] = int(sr_prephase_diversity_boost_rounds)
    if sr_prephase_timeout_s is not None:
        kwargs["sr_prephase_timeout_s"] = float(sr_prephase_timeout_s)
    if sr_prephase_pool_target is not None:
        kwargs["sr_prephase_pool_target"] = int(sr_prephase_pool_target)
    if sr_prephase_beam_size is not None:
        kwargs["sr_prephase_beam_size"] = int(sr_prephase_beam_size)
    if rl_proxy_reward_topk is not None:
        kwargs["rl_proxy_reward_topk"] = int(rl_proxy_reward_topk)
    if rl_prephase_datasets_per_seq is not None:
        kwargs["rl_prephase_datasets_per_seq"] = int(rl_prephase_datasets_per_seq)
    if rl_proxy_reward_mode is not None:
        kwargs["rl_proxy_reward_mode"] = str(rl_proxy_reward_mode)
    if floor_halt_every_iter:
        kwargs["floor_halt_every_iter"] = True
    if rl_sr_memo:
        kwargs["rl_sr_memo"] = True
    if emit_nosr_timing:
        kwargs["emit_nosr_timing"] = True
    if outside_wall_subattr_b:
        kwargs["outside_wall_subattr_b"] = True
    if iter_ledger_b:
        kwargs["iter_ledger_b"] = True
    if promise_skip_fallthrough:
        kwargs["promise_skip_fallthrough"] = True
    if promise_skip_fallthrough_scope is not None:
        kwargs["promise_skip_fallthrough_scope"] = str(
            promise_skip_fallthrough_scope
        )
    if dspseq_member_exempt:
        kwargs["dspseq_member_exempt"] = True
    if dspseq_rank_mode is not None:
        kwargs["dspseq_rank_mode"] = str(dspseq_rank_mode)
    if dspseq_rank_dump is not None:
        kwargs["dspseq_rank_dump"] = str(dspseq_rank_dump)
    if fire_slot_ledger is not None:
        kwargs["fire_slot_ledger"] = str(fire_slot_ledger)
    if fire_slot_carryover:
        kwargs["fire_slot_carryover"] = True
    if carryover_cap is not None:
        kwargs["carryover_cap"] = int(carryover_cap)
    if carryover_age is not None:
        kwargs["carryover_age"] = int(carryover_age)
    if retain_mode is not None:
        kwargs["retain_mode"] = str(retain_mode)
    if slot_top_k_b is not None:
        kwargs["slot_top_k_b"] = int(slot_top_k_b)
    if fire_slot_sort_mode is not None:
        kwargs["fire_slot_sort_mode"] = str(fire_slot_sort_mode)
    if fire_slot_sort_lam is not None:
        kwargs["fire_slot_sort_lam"] = float(fire_slot_sort_lam)
    if fire_slot_sort_eps is not None:
        kwargs["fire_slot_sort_eps"] = float(fire_slot_sort_eps)
    if preaic_provenance is not None:
        kwargs["preaic_provenance"] = str(preaic_provenance)
    if fire_refine_top_k is not None:
        kwargs["fire_refine_top_k"] = int(fire_refine_top_k)
    if episode_bfgs_refine_top_k is not None:
        kwargs["episode_bfgs_refine_top_k"] = int(
            episode_bfgs_refine_top_k
        )
    if fire_subowner_observe:
        kwargs["fire_subowner_observe"] = True
    if fire_subowner_ledger is not None:
        kwargs["fire_subowner_ledger"] = str(fire_subowner_ledger)
    if adopt_autopsy_json is not None:
        kwargs["adopt_autopsy_json"] = str(adopt_autopsy_json)
    if simplify_abs_floor_mode is not None:
        kwargs["simplify_abs_floor_mode"] = str(simplify_abs_floor_mode)
    if simplify_abs_ystd_k is not None:
        kwargs["simplify_abs_ystd_k"] = float(simplify_abs_ystd_k)
    if aic_floor_mode is not None:
        kwargs["aic_floor_mode"] = str(aic_floor_mode)
    if floor_margin_k is not None:
        kwargs["floor_margin_k"] = float(floor_margin_k)
    if skip_mode_b is not None:
        kwargs["skip_mode_b"] = str(skip_mode_b)
    if band_mode_b is not None:
        kwargs["band_mode_b"] = str(band_mode_b)
    if band_widen is not None:
        kwargs["band_widen"] = float(band_widen)
    if band_hi_mode is not None:
        kwargs["band_hi_mode"] = str(band_hi_mode)
    if null_margin is not None:
        kwargs["null_margin"] = float(null_margin)
    if fire_band_score is not None:
        kwargs["fire_band_score"] = str(fire_band_score)
    if prefire_lstsq_trigger is not None:
        kwargs["prefire_lstsq_trigger"] = str(prefire_lstsq_trigger)
    if lstsq_support is not None:
        kwargs["lstsq_support"] = str(lstsq_support)
    if prefire_composed_trigger is not None:
        kwargs["prefire_composed_trigger"] = str(
            prefire_composed_trigger
        )
    if atom_source_b is not None:
        kwargs["atom_source_b"] = str(atom_source_b)
    if carry_expr_b is not None:
        kwargs["carry_expr_b"] = str(carry_expr_b)
    if nrob_carry_band is not None:
        kwargs["nrob_carry_band"] = str(nrob_carry_band)
    if nrob_carry_band_w_lo is not None:
        kwargs["nrob_carry_band_w_lo"] = float(nrob_carry_band_w_lo)
    if nrob_carry_band_w_hi is not None:
        kwargs["nrob_carry_band_w_hi"] = float(nrob_carry_band_w_hi)
    if nrob_carry_band_q is not None:
        kwargs["nrob_carry_band_q"] = float(nrob_carry_band_q)
    if nrob_carry_band_final is not None:
        kwargs["nrob_carry_band_final"] = str(nrob_carry_band_final)
    if nrob_carry_band_final_pool is not None:
        kwargs["nrob_carry_band_final_pool"] = str(nrob_carry_band_final_pool)
    if nrob_carry_band_final_rule is not None:
        kwargs["nrob_carry_band_final_rule"] = str(nrob_carry_band_final_rule)
    if nrob_carry_seed is not None:
        kwargs["nrob_carry_seed"] = str(nrob_carry_seed)
    if nrob_carry_sr_window is not None:
        kwargs["nrob_carry_sr_window"] = str(nrob_carry_sr_window)
    if nrob_carry_sr_closure is not None:
        kwargs["nrob_carry_sr_closure"] = str(nrob_carry_sr_closure)
    if nrob_carry_sr_nonpoly is not None:
        kwargs["nrob_carry_sr_nonpoly"] = str(nrob_carry_sr_nonpoly)
    if nrob_carry_sr_guard is not None:
        kwargs["nrob_carry_sr_guard"] = str(nrob_carry_sr_guard)
    if nrob_sr_core_credit is not None:
        kwargs["nrob_sr_core_credit"] = str(nrob_sr_core_credit)
    if nrob_sr_emit_route is not None:
        kwargs["nrob_sr_emit_route"] = str(nrob_sr_emit_route)
        if str(nrob_sr_emit_route).strip().lower() == "on":
            kwargs["compose_alphabet"] = "sr_finals"
    if nrob_noisy_residual_product_notes is not None:
        kwargs["nrob_noisy_residual_product_notes"] = str(
            nrob_noisy_residual_product_notes
        )
    if nrob_noisy_hf_sr_residual_score is not None:
        kwargs["nrob_noisy_hf_sr_residual_score"] = str(
            nrob_noisy_hf_sr_residual_score
        )
    if nrob_noisy_hf_sibling_divisor_closure is not None:
        kwargs["nrob_noisy_hf_sibling_divisor_closure"] = str(
            nrob_noisy_hf_sibling_divisor_closure
        )
    if nrob_noisy_sr_seed_divisor_closure is not None:
        kwargs["nrob_noisy_sr_seed_divisor_closure"] = str(
            nrob_noisy_sr_seed_divisor_closure
        )
    if nrob_noisy_sr_seed_divisor_scope is not None:
        kwargs["nrob_noisy_sr_seed_divisor_scope"] = str(
            nrob_noisy_sr_seed_divisor_scope
        )
    if nrob_noisy_hf_sibling_breadth is not None:
        kwargs["nrob_noisy_hf_sibling_breadth"] = str(
            nrob_noisy_hf_sibling_breadth
        )
    if nrob_noisy_hf_sibling_gate_ref is not None:
        kwargs["nrob_noisy_hf_sibling_gate_ref"] = str(
            nrob_noisy_hf_sibling_gate_ref
        )
    if nrob_noisy_hf_pool_gap_relax is not None:
        kwargs["nrob_noisy_hf_pool_gap_relax"] = str(
            nrob_noisy_hf_pool_gap_relax
        )
    if nrob_noisy_hf_sr_coord_suppress is not None:
        kwargs["nrob_noisy_hf_sr_coord_suppress"] = str(
            nrob_noisy_hf_sr_coord_suppress
        )
    if nrob_noisy_hf_mse_ceiling is not None:
        kwargs["nrob_noisy_hf_mse_ceiling"] = str(nrob_noisy_hf_mse_ceiling)
    if nrob_noisy_hf_sr_mul_mutation_bias is not None:
        kwargs["nrob_noisy_hf_sr_mul_mutation_bias"] = str(
            nrob_noisy_hf_sr_mul_mutation_bias
        )
    if nrob_noisy_hf_sr_search_volume is not None:
        kwargs["nrob_noisy_hf_sr_search_volume"] = str(
            nrob_noisy_hf_sr_search_volume
        )
    if nrob_noisy_hf_sr_denoise_column_cleanup is not None:
        kwargs["nrob_noisy_hf_sr_denoise_column_cleanup"] = str(
            nrob_noisy_hf_sr_denoise_column_cleanup
        )
    if nrob_noisy_hf_sr_decode_temperature is not None:
        kwargs["nrob_noisy_hf_sr_decode_temperature"] = str(
            nrob_noisy_hf_sr_decode_temperature
        )
    if nrob_noisy_hf_sr_uhat_denoise_refine is not None:
        kwargs["nrob_noisy_hf_sr_uhat_denoise_refine"] = str(
            nrob_noisy_hf_sr_uhat_denoise_refine
        )
    if nrob_denoiser_cache_isolate is not None:
        kwargs["nrob_denoiser_cache_isolate"] = str(nrob_denoiser_cache_isolate)
    if nrob_uhat_refine_wrap_gate is not None:
        kwargs["nrob_uhat_refine_wrap_gate"] = str(nrob_uhat_refine_wrap_gate)
    if nrob_uhat_refine_wrap_z_tau is not None:
        kwargs["nrob_uhat_refine_wrap_z_tau"] = float(nrob_uhat_refine_wrap_z_tau)
    if nrob_uhat_refine_wrap_r_tau is not None:
        kwargs["nrob_uhat_refine_wrap_r_tau"] = float(nrob_uhat_refine_wrap_r_tau)
    if nrob_uhat_refine_wrap_field is not None:
        kwargs["nrob_uhat_refine_wrap_field"] = str(nrob_uhat_refine_wrap_field)
    if nrob_uhat_refine_wrap_skip is not None:
        kwargs["nrob_uhat_refine_wrap_skip"] = str(nrob_uhat_refine_wrap_skip)
    if nrob_uhat_refine_surface is not None:
        kwargs["nrob_uhat_refine_surface"] = str(nrob_uhat_refine_surface)
    if nrob_n2_pad_follow_wrap is not None:
        kwargs["nrob_n2_pad_follow_wrap"] = str(nrob_n2_pad_follow_wrap)
    if nrob_n2_pad_width_frac is not None:
        kwargs["nrob_n2_pad_width_frac"] = float(nrob_n2_pad_width_frac)
    if nrob_n2_spec_admit is not None:
        kwargs["nrob_n2_spec_admit"] = str(nrob_n2_spec_admit)
    if nrob_n2_spec_admit_z is not None:
        kwargs["nrob_n2_spec_admit_z"] = float(nrob_n2_spec_admit_z)
    if nrob_uhat_refine_hf_guard_rho is not None:
        kwargs["nrob_uhat_refine_hf_guard_rho"] = float(
            nrob_uhat_refine_hf_guard_rho
        )
    if nrob_uhat_refine_hf_guard_fallback is not None:
        kwargs["nrob_uhat_refine_hf_guard_fallback"] = str(
            nrob_uhat_refine_hf_guard_fallback
        )
    if nrob_noisy_hf_sr_residual_guided_select is not None:
        kwargs["nrob_noisy_hf_sr_residual_guided_select"] = str(
            nrob_noisy_hf_sr_residual_guided_select
        )
    if nrob_band_final_resid_weight is not None:
        kwargs["nrob_band_final_resid_weight"] = str(nrob_band_final_resid_weight)
    if nrob_noisy_hf_sr_residual_dual_hypothesis_protect is not None:
        kwargs["nrob_noisy_hf_sr_residual_dual_hypothesis_protect"] = str(
            nrob_noisy_hf_sr_residual_dual_hypothesis_protect
        )
    if nrob_noisy_hf_sr_dual_hyp_atoms_pick_pressure is not None:
        kwargs["nrob_noisy_hf_sr_dual_hyp_atoms_pick_pressure"] = str(
            nrob_noisy_hf_sr_dual_hyp_atoms_pick_pressure
        )
    if nrob_dual_hyp_atoms_prepick_protect is not None:
        kwargs["nrob_dual_hyp_atoms_prepick_protect"] = str(
            nrob_dual_hyp_atoms_prepick_protect
        )
    if nrob_dual_hyp_same_scorer is not None:
        kwargs["nrob_dual_hyp_same_scorer"] = str(nrob_dual_hyp_same_scorer)
    if nrob_noisy_hf_sr_dual_hyp_winner_apply_commit is not None:
        kwargs["nrob_noisy_hf_sr_dual_hyp_winner_apply_commit"] = str(
            nrob_noisy_hf_sr_dual_hyp_winner_apply_commit
        )
    if nrob_noisy_hf_sr_eiv_uhat_target_aic_pick is not None:
        kwargs["nrob_noisy_hf_sr_eiv_uhat_target_aic_pick"] = str(
            nrob_noisy_hf_sr_eiv_uhat_target_aic_pick
        )
    if nrob_noisy_hf_sr_committed_atoms_hygiene is not None:
        kwargs["nrob_noisy_hf_sr_committed_atoms_hygiene"] = str(
            nrob_noisy_hf_sr_committed_atoms_hygiene
        )
    if nrob_noisy_hf_sr_eiv_lambda_unit_scale_pick is not None:
        kwargs["nrob_noisy_hf_sr_eiv_lambda_unit_scale_pick"] = str(
            nrob_noisy_hf_sr_eiv_lambda_unit_scale_pick
        )
    if nrob_noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene is not None:
        kwargs["nrob_noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene"] = str(
            nrob_noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene
        )
    if nrob_noisy_hf_sr_organic_product_ledger_merge is not None:
        kwargs["nrob_noisy_hf_sr_organic_product_ledger_merge"] = str(
            nrob_noisy_hf_sr_organic_product_ledger_merge
        )
    if nrob_noisy_hf_sr_clear_product_prefer_state_order1 is not None:
        kwargs["nrob_noisy_hf_sr_clear_product_prefer_state_order1"] = str(
            nrob_noisy_hf_sr_clear_product_prefer_state_order1
        )
    if nrob_noisy_hf_sr_product_protect_residual_clear_order2_coprod is not None:
        kwargs["nrob_noisy_hf_sr_product_protect_residual_clear_order2_coprod"] = str(
            nrob_noisy_hf_sr_product_protect_residual_clear_order2_coprod
        )
    if nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic is not None:
        kwargs["nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic"] = str(
            nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic
        )
    if nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit is not None:
        kwargs["nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit"] = str(
            nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit
        )
    if nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer is not None:
        kwargs["nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer"] = str(
            nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer
        )
    if nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer is not None:
        kwargs["nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer"] = str(
            nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer
        )
    if nrob_noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic is not None:
        kwargs["nrob_noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic"] = str(
            nrob_noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic
        )
    if nrob_noisy_hf_sr_multiterm_emitted_offer is not None:
        kwargs["nrob_noisy_hf_sr_multiterm_emitted_offer"] = str(
            nrob_noisy_hf_sr_multiterm_emitted_offer
        )
    if nrob_multiterm_compete_tie is not None:
        kwargs["nrob_multiterm_compete_tie"] = str(nrob_multiterm_compete_tie)
    if nrob_multiterm_oob_gate is not None:
        kwargs["nrob_multiterm_oob_gate"] = str(nrob_multiterm_oob_gate)
    if nrob_noisy_hf_sr_clear_product_prune_protect is not None:
        kwargs["nrob_noisy_hf_sr_clear_product_prune_protect"] = str(
            nrob_noisy_hf_sr_clear_product_prune_protect
        )
    if nrob_noisy_hf_sr_force_drop_nonprotected_clear_products is not None:
        kwargs["nrob_noisy_hf_sr_force_drop_nonprotected_clear_products"] = str(
            nrob_noisy_hf_sr_force_drop_nonprotected_clear_products
        )
    if nrob_noisy_hf_sr_force_drop_nonprotected_clear_atoms is not None:
        kwargs["nrob_noisy_hf_sr_force_drop_nonprotected_clear_atoms"] = str(
            nrob_noisy_hf_sr_force_drop_nonprotected_clear_atoms
        )
    if nrob_noisy_hf_sr_post_drop_fullgrid_relstsq is not None:
        kwargs["nrob_noisy_hf_sr_post_drop_fullgrid_relstsq"] = str(
            nrob_noisy_hf_sr_post_drop_fullgrid_relstsq
        )
    if nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq is not None:
        kwargs["nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq"] = str(
            nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq
        )
    if nrob_compose_band_stash is not None:
        kwargs["nrob_compose_band_stash"] = str(nrob_compose_band_stash)
    if nrob_carry_md_reject is not None:
        kwargs["nrob_carry_md_reject"] = str(nrob_carry_md_reject)
    if nrob_full_grid_estimator_stamp is not None:
        kwargs["nrob_full_grid_estimator_stamp"] = str(nrob_full_grid_estimator_stamp)
    if nrob_full_grid_lowpass_stamp is not None:
        kwargs["nrob_full_grid_lowpass_stamp"] = str(nrob_full_grid_lowpass_stamp)
    if nrob_noisy_sr_refit_min_keep_1 is not None:
        kwargs["nrob_noisy_sr_refit_min_keep_1"] = str(
            nrob_noisy_sr_refit_min_keep_1
        )
    if nrob_noisy_sr_refit_min_keep_floor is not None:
        kwargs["nrob_noisy_sr_refit_min_keep_floor"] = str(
            nrob_noisy_sr_refit_min_keep_floor
        )
    if nrob_noisy_sr_final_c_mode is not None:
        kwargs["nrob_noisy_sr_final_c_mode"] = str(nrob_noisy_sr_final_c_mode)
    if nrob_noisy_field_gates is not None:
        kwargs["nrob_noisy_field_gates"] = str(nrob_noisy_field_gates)
    if nrob_noisy_sr_refit_floor_rmin is not None:
        kwargs["nrob_noisy_sr_refit_floor_rmin"] = float(
            nrob_noisy_sr_refit_floor_rmin
        )
    if nrob_noisy_carry_relabel_ineligible is not None:
        kwargs["nrob_noisy_carry_relabel_ineligible"] = str(
            nrob_noisy_carry_relabel_ineligible
        )
    if trigger_score_scope is not None:
        kwargs["trigger_score_scope"] = str(trigger_score_scope)
    if skip_confirm_mode is not None:
        kwargs["skip_confirm_mode"] = str(skip_confirm_mode)
    if skip_confirm_max is not None:
        kwargs["skip_confirm_max"] = int(skip_confirm_max)
    if adopt_propagate is not None:
        kwargs["adopt_propagate"] = str(adopt_propagate)
    if adopt_floor_mode is not None:
        kwargs["adopt_floor_mode"] = str(adopt_floor_mode)
    if dim2_fire_floor is not None:
        kwargs["dim2_fire_floor"] = str(dim2_fire_floor)
    if nrob_noisy_fire_floor is not None:
        kwargs["nrob_noisy_fire_floor"] = str(nrob_noisy_fire_floor)
    if nrob_noisy_fire_floor_k is not None:
        kwargs["nrob_noisy_fire_floor_k"] = float(nrob_noisy_fire_floor_k)
    if multidim_reject_consistent is not None:
        kwargs["multidim_reject_consistent"] = str(
            multidim_reject_consistent
        )
    if multidim_reject_fallback_slack is not None:
        kwargs["multidim_reject_fallback_slack"] = str(
            multidim_reject_fallback_slack
        )
    if multidim_reject_fallback_compose is not None:
        kwargs["multidim_reject_fallback_compose"] = str(
            multidim_reject_fallback_compose
        )
    if compose_interior_margin is not None:
        kwargs["compose_interior_margin"] = str(
            compose_interior_margin
        )
    if compose_aic_scale is not None:
        kwargs["compose_aic_scale"] = str(compose_aic_scale)
    if compose_alphabet is not None:
        kwargs["compose_alphabet"] = str(compose_alphabet)
    if sr_finals_window is not None:
        kwargs["sr_finals_window"] = str(sr_finals_window)
    if sr_finals_closure is not None:
        kwargs["sr_finals_closure"] = str(sr_finals_closure)
    if rl_state_exempt_order is not None:
        kwargs["rl_state_exempt_order"] = str(rl_state_exempt_order)
    if rl_coord_mode is not None:
        kwargs["rl_coord_mode"] = str(rl_coord_mode)
    if rl_min_terms_nstate is not None:
        kwargs["rl_min_terms_nstate"] = int(rl_min_terms_nstate)
    if compose_refit_guard_b is not None:
        kwargs["compose_refit_guard_b"] = str(compose_refit_guard_b)
    if full_grid_score_stream is not None:
        kwargs["full_grid_score_stream"] = str(
            full_grid_score_stream
        )
    if full_grid_score_chunk is not None:
        kwargs["full_grid_score_chunk"] = int(
            full_grid_score_chunk
        )
    if parity_log is not None:
        kwargs["parity_log"] = str(parity_log)
    if compose_budget_scope_b is not None:
        kwargs["compose_budget_scope_b"] = str(compose_budget_scope_b)
    if compose_pre_rank is not None:
        kwargs["compose_pre_rank"] = str(compose_pre_rank)
    if compose_tiny_drop_b is not None:
        kwargs["compose_tiny_drop_b"] = str(compose_tiny_drop_b)
    if compose_tiny_tau_b is not None:
        kwargs["compose_tiny_tau_b"] = float(compose_tiny_tau_b)
    if compose_ratio_log_b is not None:
        kwargs["compose_ratio_log_b"] = str(compose_ratio_log_b)
    if md_compose_min_keep is not None:
        _g53k = str(md_compose_min_keep).strip().lower()
        kwargs["md_compose_min_keep"] = (
            "1" if _g53k in {"1", "1.0"} else "off"
        )
    if md_compose_improve_eps is not None:
        try:
            _g53e = float(md_compose_improve_eps)
        except (TypeError, ValueError):
            _g53e = 0.0
        if _g53e != _g53e or _g53e == float("inf") or _g53e == float("-inf"):
            _g53e = 0.0
        kwargs["md_compose_improve_eps"] = float(_g53e)
    if compose_context_dump_b is not None:
        kwargs["compose_context_dump_b"] = str(
            compose_context_dump_b
        )
    if aic_expand_guard is not None:
        if str(aic_expand_guard).strip().lower() == "on":
            kwargs["aic_expand_guard"] = "on"
            try:
                _g18ec = int(
                    20000
                    if aic_expand_cap is None
                    else aic_expand_cap
                )
            except Exception:
                _g18ec = 20000
            if _g18ec < 1:
                _g18ec = 20000
            kwargs["aic_expand_cap"] = _g18ec
            _g18bk = str(bound_k_b or "unexpanded").strip().lower()
            if _g18bk != "cap_plus_1":
                _g18bk = "unexpanded"
            kwargs["bound_k_b"] = _g18bk
            _g18bl = str(bound_log_b or "").strip()
            if _g18bl:
                kwargs["bound_log_b"] = _g18bl
            _g18sc = str(expand_scope_b or "aic").strip().lower()
            if _g18sc not in ("aic_parse", "all"):
                _g18sc = "aic"
            kwargs["expand_scope_b"] = _g18sc
            _g18fb = str(parse_fallback_b or "skip").strip().lower()
            if _g18fb != "unexpanded_args":
                _g18fb = "skip"
            kwargs["parse_fallback_b"] = _g18fb
            _g18pl = str(parse_log_b or "").strip()
            if _g18pl:
                kwargs["parse_log_b"] = _g18pl
    if compose_consult is not None:
        kwargs["compose_consult"] = str(compose_consult)
    if compose_score is not None:
        kwargs["compose_score"] = str(compose_score)
    if compose_margin is not None:
        kwargs["compose_margin"] = float(compose_margin)
    if multidim_reject_promote is not None:
        kwargs["multidim_reject_promote"] = str(
            multidim_reject_promote
        )
    if multidim_reject_promote_slack is not None:
        kwargs["multidim_reject_promote_slack"] = str(
            multidim_reject_promote_slack
        )
    if multidim_reject_skip_scope is not None:
        kwargs["multidim_reject_skip_scope"] = str(
            multidim_reject_skip_scope
        )
    if newbest_require_finite_post is not None:
        kwargs["newbest_require_finite_post"] = str(
            newbest_require_finite_post
        )
    if adopt_margin_k is not None:
        kwargs["adopt_margin_k"] = float(adopt_margin_k)
    if adopt_score_gate is not None:
        kwargs["adopt_score_gate"] = str(adopt_score_gate)
    if sr_cascade_fire_relstsq_mode is not None:
        kwargs["sr_cascade_fire_relstsq_mode"] = str(sr_cascade_fire_relstsq_mode)
    if fire_admit_mode is not None:
        kwargs["fire_admit_mode"] = str(fire_admit_mode)
    if admit_margin_k is not None:
        kwargs["admit_margin_k"] = float(admit_margin_k)
    if mse_ceiling_mode is not None:
        kwargs["mse_ceiling_mode"] = str(mse_ceiling_mode)
    if rebfgs_floor_mode is not None:
        kwargs["rebfgs_floor_mode"] = str(rebfgs_floor_mode)
    if gap_mode_b is not None:
        kwargs["gap_mode_b"] = str(gap_mode_b)
    if allow_global_term_repeat:
        kwargs["allow_global_term_repeat"] = True
    if global_record_reset_ratio is not None:
        kwargs["global_record_reset_ratio"] = float(global_record_reset_ratio)
    if sr_diversity_boost_stagnation_exit_patience is not None:
        kwargs["sr_diversity_boost_stagnation_exit_patience"] = int(
            sr_diversity_boost_stagnation_exit_patience
        )
    if sr_max_generated_len is not None:
        kwargs["sr_max_generated_len"] = int(sr_max_generated_len)
    if sr_diversity_boost_initial_skeletons is not None:
        kwargs["sr_diversity_boost_initial_skeletons"] = sr_diversity_boost_initial_skeletons
    if sr_diversity_boost_initial_first_tokens is not None:
        kwargs["sr_diversity_boost_initial_first_tokens"] = sr_diversity_boost_initial_first_tokens
    if sr_diversity_boost_max_per_skeleton is not None:
        kwargs["sr_diversity_boost_max_per_skeleton"] = int(sr_diversity_boost_max_per_skeleton)
    if sr_diversity_boost_score_noise_std is not None:
        kwargs["sr_diversity_boost_score_noise_std"] = float(sr_diversity_boost_score_noise_std)
    if sr_diversity_boost_family_mode is not None:
        kwargs["sr_diversity_boost_family_mode"] = str(sr_diversity_boost_family_mode)
    if sr_diversity_boost_seed_anywhere_ops is not None:
        kwargs["sr_diversity_boost_seed_anywhere_ops"] = str(sr_diversity_boost_seed_anywhere_ops)
    if sr_diversity_boost_anywhere_penalty is not None:
        kwargs["sr_diversity_boost_anywhere_penalty"] = float(sr_diversity_boost_anywhere_penalty)
    if sr_aic_rank_mode is not None and str(sr_aic_rank_mode).strip():
        kwargs["sr_aic_rank_mode"] = str(sr_aic_rank_mode).strip().lower()
    if sr_mech_final_holdout_cmp:
        kwargs["sr_mech_final_holdout_cmp"] = True
    if sr_mech_cmp_holdout_margin is not None:
        kwargs["sr_mech_cmp_holdout_margin"] = float(sr_mech_cmp_holdout_margin)
    if sr_mech_guard_scope is not None and str(sr_mech_guard_scope).strip():
        kwargs["sr_mech_guard_scope"] = str(sr_mech_guard_scope).strip()
    if dump_decode_payload:
        kwargs["dump_decode_payload"] = str(dump_decode_payload)
    if str(armed_merge or "") == "pass2_only":
        kwargs["armed_merge"] = "pass2_only"
    if sr_diversity_boost_family_ban_top_m is not None:
        kwargs["sr_diversity_boost_family_ban_top_m"] = int(sr_diversity_boost_family_ban_top_m)
    if sr_diversity_boost_protect_mul_mode is not None:
        kwargs["sr_diversity_boost_protect_mul_mode"] = str(sr_diversity_boost_protect_mul_mode)
    _nrob_mode = _nrob_census_names_mode(nrob_census_names)
    try:
        import reinsympde.term_selection as _tsn_nrob

        _tsn_nrob.arm_nrob_census_names(_nrob_mode)
    except Exception:
        pass
    if sr_diversity_boost_candidate_census:
        kwargs["sr_diversity_boost_candidate_census"] = True
        if sr_diversity_boost_census_top_k is not None:
            kwargs["sr_diversity_boost_census_top_k"] = int(sr_diversity_boost_census_top_k)
        if _nrob_mode != "payload":
            names = sr_diversity_boost_census_term_names
            if names is None:
                names = list(FIXED_TERMS)
            kwargs["sr_diversity_boost_census_term_names"] = [
                str(t).strip() for t in list(names) if str(t).strip()
            ]
    if sr_diversity_boost_postpool_ledger:
        kwargs["sr_diversity_boost_postpool_ledger"] = str(sr_diversity_boost_postpool_ledger)
    if sr_census_sibling_refit is not None:
        kwargs["sr_census_sibling_refit"] = bool(sr_census_sibling_refit)
    if sr_census_sibling_trigger is not None:
        kwargs["sr_census_sibling_trigger"] = str(sr_census_sibling_trigger)
    if sr_census_refit_adopt_aic_mode is not None:
        kwargs["sr_census_refit_adopt_aic_mode"] = str(
            sr_census_refit_adopt_aic_mode
        )
    if sr_prefer_census_sibling_refit is not None:
        kwargs["sr_prefer_census_sibling_refit"] = bool(
            sr_prefer_census_sibling_refit
        )
    if sr_census_sibling_strip_variants is not None:
        kwargs["sr_census_sibling_strip_variants"] = bool(
            sr_census_sibling_strip_variants
        )
    if sr_census_sibling_strip_variant_set is not None:
        kwargs["sr_census_sibling_strip_variant_set"] = str(
            sr_census_sibling_strip_variant_set
        )
    if sr_census_sibling_strip_max_variants is not None:
        kwargs["sr_census_sibling_strip_max_variants"] = int(
            sr_census_sibling_strip_max_variants
        )
    if sr_census_sibling_variant_ledger is not None:
        kwargs["sr_census_sibling_variant_ledger"] = bool(
            sr_census_sibling_variant_ledger
        )
    if sr_census_sibling_strip_v2_precondition_mode is not None:
        kwargs["sr_census_sibling_strip_v2_precondition_mode"] = str(
            sr_census_sibling_strip_v2_precondition_mode
        )
    if sr_census_sibling_strip_refit_clamp is not None:
        kwargs["sr_census_sibling_strip_refit_clamp"] = str(
            sr_census_sibling_strip_refit_clamp
        )
    if sr_census_sibling_harvest is not None:
        kwargs["sr_census_sibling_harvest"] = str(sr_census_sibling_harvest)
    if sr_census_sibling_harvest_descend_ops is not None:
        kwargs["sr_census_sibling_harvest_descend_ops"] = str(
            sr_census_sibling_harvest_descend_ops
        )
    if sr_census_sibling_harvest_binary_mode is not None:
        kwargs["sr_census_sibling_harvest_binary_mode"] = str(
            sr_census_sibling_harvest_binary_mode
        )
    if refit_prune_mode is not None:
        kwargs["refit_prune_mode"] = str(refit_prune_mode)
    if prune_max_drops is not None:
        kwargs["prune_max_drops"] = int(prune_max_drops)
    if prune_min_keep is not None:
        kwargs["prune_min_keep"] = int(prune_min_keep)
    if prune_improve_eps is not None:
        kwargs["prune_improve_eps"] = float(prune_improve_eps)
    if sr_cascade_seed_first_token_bans is not None:
        kwargs["sr_cascade_seed_first_token_bans"] = bool(
            sr_cascade_seed_first_token_bans
        )
    if sr_beam1_diversity_boost_cascade is not None:
        kwargs["sr_beam1_diversity_boost_cascade"] = bool(sr_beam1_diversity_boost_cascade)
    if sr_aic_margin is not None:
        kwargs["sr_aic_margin"] = float(sr_aic_margin)
    if sr_cascade_early_stop_aic_floor is not None:
        kwargs["sr_cascade_early_stop_aic_floor"] = float(
            sr_cascade_early_stop_aic_floor
        )
    if sr_cascade_distraction_aic_floor is not None:
        kwargs["sr_cascade_distraction_aic_floor"] = float(
            sr_cascade_distraction_aic_floor
        )
    if sr_cascade_re_bfgs_aic_floor is not None:
        kwargs["sr_cascade_re_bfgs_aic_floor"] = float(sr_cascade_re_bfgs_aic_floor)
    if sr_cascade_post_bfgs_top_k_cap is not None:
        kwargs["sr_cascade_post_bfgs_top_k_cap"] = int(sr_cascade_post_bfgs_top_k_cap)
    if sr_cascade_post_bfgs_early_accept:
        kwargs["sr_cascade_post_bfgs_early_accept"] = True
    if sr_cascade_min_episode_gap is not None:
        kwargs["sr_cascade_min_episode_gap"] = int(sr_cascade_min_episode_gap)
    if sr_cascade_first_seen_fire is not None:
        kwargs["sr_cascade_first_seen_fire"] = str(sr_cascade_first_seen_fire)
    if sr_cascade_first_seen_fire_cap is not None:
        kwargs["sr_cascade_first_seen_fire_cap"] = int(
            sr_cascade_first_seen_fire_cap
        )
    if sr_cascade_mse_pick_factor is not None:
        kwargs["sr_cascade_mse_pick_factor"] = float(sr_cascade_mse_pick_factor)
    if sr_cascade_mse_pick_aic_ceiling is not None:
        kwargs["sr_cascade_mse_pick_aic_ceiling"] = float(
            sr_cascade_mse_pick_aic_ceiling
        )
    if sr_cascade_buffer_min_gap is not None:
        kwargs["sr_cascade_buffer_min_gap"] = float(sr_cascade_buffer_min_gap)
    if sr_cascade_buffer_min_mode_skel_freq is not None:
        kwargs["sr_cascade_buffer_min_mode_skel_freq"] = float(
            sr_cascade_buffer_min_mode_skel_freq
        )
    if sr_cascade_buffer_max_mse_cv is not None:
        kwargs["sr_cascade_buffer_max_mse_cv"] = float(
            sr_cascade_buffer_max_mse_cv
        )
    if sr_aic_ut_quantile is not None:
        kwargs["sr_aic_ut_quantile"] = float(sr_aic_ut_quantile)
    if sr_cascade_sample_top_k is not None:
        kwargs["sr_cascade_sample_top_k"] = int(sr_cascade_sample_top_k)
    if sr_cascade_fire_diversity_boost_rounds is not None:
        kwargs["sr_cascade_fire_diversity_boost_rounds"] = int(sr_cascade_fire_diversity_boost_rounds)
    if sr_cascade_fire_pool_target is not None:
        kwargs["sr_cascade_fire_pool_target"] = int(sr_cascade_fire_pool_target)
    if fire_beam is not None:
        kwargs["fire_beam"] = int(fire_beam)
    if fire_rng_isolate:
        kwargs["fire_rng_isolate"] = True
    if two_tier_fire:
        kwargs["two_tier_fire"] = True
    if t1_rounds_b is not None:
        kwargs["t1_rounds_b"] = int(t1_rounds_b)
    if t1_pool is not None:
        kwargs["t1_pool"] = int(t1_pool)
    if t1_sample is not None:
        kwargs["t1_sample"] = int(t1_sample)
    if escalate_margin is not None:
        kwargs["escalate_margin"] = float(escalate_margin)
    if sr_cascade_fire_sample_top_k is not None:
        kwargs["sr_cascade_fire_sample_top_k"] = int(sr_cascade_fire_sample_top_k)
    if sr_cascade_fire_sample_top_k_per_payload:
        kwargs["sr_cascade_fire_sample_top_k_per_payload"] = True
    if sr_cascade_fire_family_ban_top_m is not None:
        kwargs["sr_cascade_fire_family_ban_top_m"] = int(
            sr_cascade_fire_family_ban_top_m
        )
    if sr_cascade_fire_protect_mul_mode is not None:
        kwargs["sr_cascade_fire_protect_mul_mode"] = str(
            sr_cascade_fire_protect_mul_mode
        )
    if sr_cascade_fire_decode_deadline_s is not None:
        kwargs["sr_cascade_fire_decode_deadline_s"] = float(
            sr_cascade_fire_decode_deadline_s
        )
    if sr_cascade_fire_max_fires is not None:
        kwargs["sr_cascade_fire_max_fires"] = int(sr_cascade_fire_max_fires)
    if sr_cascade_fire_gate_dedup is not None:
        kwargs["sr_cascade_fire_gate_dedup"] = bool(sr_cascade_fire_gate_dedup)
    if sr_cascade_fire_wall_cap_s is not None:
        kwargs["sr_cascade_fire_wall_cap_s"] = float(sr_cascade_fire_wall_cap_s)
    if sr_cascade_fire_confirm_halt is not None:
        kwargs["sr_cascade_fire_confirm_halt"] = bool(sr_cascade_fire_confirm_halt)
    if sr_cascade_parity_legacy_mode is not None:
        kwargs["sr_cascade_parity_legacy_mode"] = bool(
            sr_cascade_parity_legacy_mode
        )
    if g8cr_fire_ledger_json is not None:
        kwargs["g8cr_fire_ledger_json"] = str(g8cr_fire_ledger_json)
    if fire_capture_dir is not None:
        kwargs["fire_capture_dir"] = str(fire_capture_dir)
    if replay_points_npz is not None:
        kwargs["replay_points_npz"] = str(replay_points_npz)
    if replay_bans_json is not None:
        kwargs["replay_bans_json"] = str(replay_bans_json)
    if replay_bans_mode is not None:
        kwargs["replay_bans_mode"] = str(replay_bans_mode)
    if replay_force_cascade_arm:
        kwargs["replay_force_cascade_arm"] = True
    if characterize_aic_inputs:
        kwargs["characterize_aic_inputs"] = str(
            characterize_aic_inputs
        )
    if entries_aic_ledger:
        kwargs["entries_aic_ledger"] = str(entries_aic_ledger)
    if aic_first_rerank:
        kwargs["aic_first_rerank"] = True
    if rerank_top_k:
        kwargs["rerank_top_k"] = int(rerank_top_k)
    if aic_source_b and str(aic_source_b) != "fresh_full_grid":
        kwargs["aic_source_b"] = str(aic_source_b)
    elif entries_aic_ledger or aic_first_rerank:
        kwargs["aic_source_b"] = str(aic_source_b or "fresh_full_grid")
    if mfh_no_worse_escape_adopt is not None:
        kwargs["mfh_no_worse_escape_adopt"] = bool(mfh_no_worse_escape_adopt)
    if mfh_sparse_escape is not None:
        kwargs["mfh_sparse_escape"] = bool(mfh_sparse_escape)
    if g8cr_fire_budget is not None:
        kwargs["g8cr_fire_budget"] = int(g8cr_fire_budget)
    if admit_membership is not None:
        kwargs["admit_membership"] = str(admit_membership)
    if membership_observe:
        kwargs["membership_observe"] = True
    if score_skip_threshold is not None:
        kwargs["score_skip_threshold"] = float(score_skip_threshold)
    if score_skip_agg is not None:
        kwargs["score_skip_agg"] = str(score_skip_agg)
    if skip_cmp_b is not None and str(skip_cmp_b).strip():
        kwargs["skip_cmp_b"] = str(skip_cmp_b)
    if mfh_fire_batch_width is not None:
        kwargs["mfh_fire_batch_width"] = int(mfh_fire_batch_width)
    if prelock2_capture_dir is not None and str(
        prelock2_capture_dir
    ).strip():
        kwargs["prelock2_capture_dir"] = str(prelock2_capture_dir)
    if pin_match_mode is not None:
        kwargs["pin_match_mode"] = str(pin_match_mode)
    if pin_replace_any:
        kwargs["pin_replace_any"] = True
    if min_keep_b is not None:
        kwargs["min_keep_b"] = int(min_keep_b)
    if stub_bag_attach:
        kwargs["stub_bag_attach"] = True
    if stub_bag_precap:
        kwargs["stub_bag_precap"] = True
    kwargs["memo_member_exempt"] = str(
        memo_member_exempt if memo_member_exempt is not None else "off"
    )
    if member_replay_cap is not None:
        kwargs["member_replay_cap"] = int(member_replay_cap)
    if g8cr_fire_payload_cap is not None:
        kwargs["g8cr_fire_payload_cap"] = int(g8cr_fire_payload_cap)
    if g8cr_refire_aic_floor is not None:
        kwargs["g8cr_refire_aic_floor"] = float(g8cr_refire_aic_floor)
    if g8cr_refire_max_per_key is not None:
        kwargs["g8cr_refire_max_per_key"] = int(g8cr_refire_max_per_key)
    if g8cr_refire_rounds is not None:
        kwargs["g8cr_refire_rounds"] = int(g8cr_refire_rounds)
    if g8cr_refire_pool_target is not None:
        kwargs["g8cr_refire_pool_target"] = int(g8cr_refire_pool_target)
    if g8cr_refire_junk_token_ban is not None:
        kwargs["g8cr_refire_junk_token_ban"] = bool(g8cr_refire_junk_token_ban)
    if g8cr_refire_noise_std is not None:
        kwargs["g8cr_refire_noise_std"] = float(g8cr_refire_noise_std)
    if g8cr_refire_global_cap is not None:
        kwargs["g8cr_refire_global_cap"] = int(g8cr_refire_global_cap)
    if condemn_adopted_families is not None:
        kwargs["condemn_adopted_families"] = bool(
            condemn_adopted_families
        )
    if condemn_top_k is not None:
        kwargs["condemn_top_k"] = int(condemn_top_k)
    if condemn_cap is not None:
        kwargs["condemn_cap"] = int(condemn_cap)
    if fire_redraw_retry_b is not None:
        kwargs["fire_redraw_retry_b"] = bool(fire_redraw_retry_b)
    if fire_redraw_ladder_b is not None:
        kwargs["fire_redraw_ladder_b"] = fire_redraw_ladder_b
    if fire_redraw_max_per_fire_b is not None:
        kwargs["fire_redraw_max_per_fire_b"] = int(
            fire_redraw_max_per_fire_b
        )
    if fire_redraw_run_cap_b is not None:
        kwargs["fire_redraw_run_cap_b"] = int(fire_redraw_run_cap_b)
    if fire_redraw_whiff_b is not None:
        kwargs["fire_redraw_whiff_b"] = str(fire_redraw_whiff_b)
    if fire_redraw_adopt_mode_b is not None:
        kwargs["fire_redraw_adopt_mode_b"] = str(
            fire_redraw_adopt_mode_b
        )
    if fire_redraw_adopt_margin_b is not None:
        kwargs["fire_redraw_adopt_margin_b"] = float(
            fire_redraw_adopt_margin_b
        )
    if noisy_redraw_adopt_floor is not None:
        kwargs["noisy_redraw_adopt_floor"] = str(noisy_redraw_adopt_floor)
    if noisy_redraw_adopt_floor_k is not None:
        kwargs["noisy_redraw_adopt_floor_k"] = float(noisy_redraw_adopt_floor_k)
    if final_pick_b is not None:
        kwargs["final_pick_b"] = str(final_pick_b)
    if final_pick_margin is not None:
        kwargs["final_pick_margin"] = float(final_pick_margin)
    if noisy_final_pick_trigger is not None:
        kwargs["noisy_final_pick_trigger"] = str(noisy_final_pick_trigger)
    if noisy_wrap_atom_poly_trigger is not None:
        kwargs["noisy_wrap_atom_poly_trigger"] = str(
            noisy_wrap_atom_poly_trigger
        )
    if noisy_wrap_atom_poly_degree is not None:
        kwargs["noisy_wrap_atom_poly_degree"] = int(
            noisy_wrap_atom_poly_degree
        )
    if noisy_wrap_atom_poly_scope is not None:
        kwargs["noisy_wrap_atom_poly_scope"] = str(
            noisy_wrap_atom_poly_scope
        )
    if noisy_reconcile_wrap_free is not None:
        kwargs["noisy_reconcile_wrap_free"] = str(
            noisy_reconcile_wrap_free
        )
    if noisy_reconcile_wrap_free_lstsq is not None:
        kwargs["noisy_reconcile_wrap_free_lstsq"] = str(
            noisy_reconcile_wrap_free_lstsq
        )
    if noisy_reconcile_wrap_free_prune is not None:
        kwargs["noisy_reconcile_wrap_free_prune"] = str(
            noisy_reconcile_wrap_free_prune
        )
    if noisy_reconcile_wrap_free_prune_max_drops is not None:
        kwargs["noisy_reconcile_wrap_free_prune_max_drops"] = int(
            noisy_reconcile_wrap_free_prune_max_drops
        )
    if noisy_reconcile_wrap_free_prune_min_keep is not None:
        kwargs["noisy_reconcile_wrap_free_prune_min_keep"] = int(
            noisy_reconcile_wrap_free_prune_min_keep
        )
    if noisy_reconcile_wrap_free_prune_improve_eps is not None:
        kwargs["noisy_reconcile_wrap_free_prune_improve_eps"] = float(
            noisy_reconcile_wrap_free_prune_improve_eps
        )
    if noisy_reconcile_wrap_free_source is not None:
        kwargs["noisy_reconcile_wrap_free_source"] = str(
            noisy_reconcile_wrap_free_source
        )
    if noisy_reconcile_wrap_free_alphabet_clamp is not None:
        kwargs["noisy_reconcile_wrap_free_alphabet_clamp"] = str(
            noisy_reconcile_wrap_free_alphabet_clamp
        )
    if sibling_seed_mode is not None:
        kwargs["sibling_seed_mode"] = str(sibling_seed_mode)
    if noisy_sibling_star_seed_mode is not None:
        kwargs["noisy_sibling_star_seed_mode"] = str(
            noisy_sibling_star_seed_mode
        )
    if noisy_sibling_aic_floor_mode is not None:
        kwargs["noisy_sibling_aic_floor_mode"] = str(
            noisy_sibling_aic_floor_mode
        )
    if noisy_sibling_aic_floor_rho is not None:
        kwargs["noisy_sibling_aic_floor_rho"] = float(
            noisy_sibling_aic_floor_rho
        )
    if seed_max_degree is not None:
        kwargs["seed_max_degree"] = int(seed_max_degree)
    if seed_scope_b is not None:
        kwargs["seed_scope_b"] = str(seed_scope_b)
    if sibling_stray_floor_tau is not None:
        kwargs["sibling_stray_floor_tau"] = float(
            sibling_stray_floor_tau
        )
    if face_fit_mask_m is not None:
        kwargs["face_fit_mask_m"] = int(face_fit_mask_m)
    if face_fit_trigger_tau is not None:
        kwargs["face_fit_trigger_tau"] = float(
            face_fit_trigger_tau
        )
    if face_fit_estimator is not None:
        kwargs["face_fit_estimator"] = str(
            face_fit_estimator
        ).strip()
    if noisy_refit_estimator is not None:
        kwargs["noisy_refit_estimator"] = str(noisy_refit_estimator).strip()
    if noisy_refit_c_mode is not None:
        kwargs["noisy_refit_c_mode"] = str(noisy_refit_c_mode).strip()
    if noisy_refit_one_basis_policy is not None:
        kwargs["noisy_refit_one_basis_policy"] = str(
            noisy_refit_one_basis_policy
        ).strip()
    if bandproj_score_band_project is not None:
        kwargs["bandproj_score_band_project"] = float(bandproj_score_band_project)
    if bandproj_score_band_min_kc is not None:
        kwargs["bandproj_score_band_min_kc"] = int(bandproj_score_band_min_kc)
    if noisy_column_band_project is not None:
        kwargs["noisy_column_band_project"] = float(noisy_column_band_project)
    if bandproj_alphabet_poly_prune_max_drops is not None:
        kwargs["bandproj_alphabet_poly_prune_max_drops"] = int(
            bandproj_alphabet_poly_prune_max_drops
        )
    if bandproj_alphabet_poly_prune_min_keep is not None:
        kwargs["bandproj_alphabet_poly_prune_min_keep"] = int(
            bandproj_alphabet_poly_prune_min_keep
        )
    if redraw_run_seed is not None:
        kwargs["redraw_run_seed"] = int(redraw_run_seed)
    if first_fire_enrich is not None:
        kwargs["first_fire_enrich"] = bool(first_fire_enrich)
    if first_fire_samples is not None:
        kwargs["first_fire_samples"] = int(first_fire_samples)
    if first_fire_point_seed is not None:
        kwargs["first_fire_point_seed"] = int(
            first_fire_point_seed
        )
    if fire_canonical_repin_ps is not None:
        kwargs["fire_canonical_repin_ps"] = int(fire_canonical_repin_ps)
    if fire_repin_scope is not None:
        kwargs["fire_repin_scope"] = str(fire_repin_scope)
    if sr_cascade_fire_residual_deflate is not None:
        kwargs["sr_cascade_fire_residual_deflate"] = bool(
            sr_cascade_fire_residual_deflate
        )
    if sr_cascade_fire_residual_deflate_base is not None:
        kwargs["sr_cascade_fire_residual_deflate_base"] = str(
            sr_cascade_fire_residual_deflate_base
        )
    if sr_cascade_fire_residual_deflate_max_peels is not None:
        kwargs["sr_cascade_fire_residual_deflate_max_peels"] = int(
            sr_cascade_fire_residual_deflate_max_peels
        )
    if str(peel_residual_grid or "").strip().lower() == "full":
        kwargs["peel_residual_grid"] = "full"
    if str(peel_compose or "").strip().lower() == "on":
        kwargs["peel_compose"] = "on"
    if sr_cascade_resimplify_after_re_bfgs is not None:
        kwargs["sr_cascade_resimplify_after_re_bfgs"] = bool(
            sr_cascade_resimplify_after_re_bfgs
        )
    if early_stopping_aic_only is not None:
        kwargs["early_stopping_aic_only"] = bool(early_stopping_aic_only)
    if gt_free_b is not None:
        kwargs["gt_free_b"] = bool(gt_free_b)
    if rl_first_pass_floor_policy is not None:
        kwargs["rl_first_pass_floor_policy"] = str(rl_first_pass_floor_policy)
    if gt_free_quorum_halt is not None:
        kwargs["gt_free_quorum_halt"] = bool(gt_free_quorum_halt)
    if finalize_winner_only_simplify is not None:
        kwargs["finalize_winner_only_simplify"] = bool(finalize_winner_only_simplify)
    if finalize_winner_only_fullgrid_tree_score is not None:
        kwargs["finalize_winner_only_fullgrid_tree_score"] = bool(
            finalize_winner_only_fullgrid_tree_score
        )
    if finalize_winner_rank_source is not None:
        kwargs["finalize_winner_rank_source"] = str(finalize_winner_rank_source)
    if finalize_winner_rank_top_k is not None:
        kwargs["finalize_winner_rank_top_k"] = int(finalize_winner_rank_top_k)
    if quorum_k is not None:
        kwargs["quorum_k"] = int(quorum_k)
    if quorum_coeff_rel_tol is not None:
        kwargs["quorum_coeff_rel_tol"] = float(quorum_coeff_rel_tol)
    if quorum_max_cascade_fires is not None:
        kwargs["quorum_max_cascade_fires"] = int(quorum_max_cascade_fires)
    if independence_confirm_farm is not None:
        kwargs["independence_confirm_farm"] = bool(independence_confirm_farm)
    if icf_wall_budget_s is not None:
        kwargs["icf_wall_budget_s"] = float(icf_wall_budget_s)
    if icf_explore_frac is not None:
        kwargs["icf_explore_frac"] = float(icf_explore_frac)
    if icf_exploit_frac is not None:
        kwargs["icf_exploit_frac"] = float(icf_exploit_frac)
    if icf_farm_eligible_quality_band is not None:
        kwargs["icf_farm_eligible_quality_band"] = str(icf_farm_eligible_quality_band)
    if icf_farm_max_attempts_per_skeleton is not None:
        kwargs["icf_farm_max_attempts_per_skeleton"] = int(
            icf_farm_max_attempts_per_skeleton
        )
    if icf_farm_cooldown_cascade_rounds is not None:
        kwargs["icf_farm_cooldown_cascade_rounds"] = int(
            icf_farm_cooldown_cascade_rounds
        )
    if icf_farm_global_max_schedules is not None:
        kwargs["icf_farm_global_max_schedules"] = int(icf_farm_global_max_schedules)
    if icf_soft_explore_diversity is not None:
        kwargs["icf_soft_explore_diversity"] = bool(icf_soft_explore_diversity)
    if fold_invariance_halt is not None:
        kwargs["fold_invariance_halt"] = bool(fold_invariance_halt)
    if fih_n_folds is not None:
        kwargs["fih_n_folds"] = int(fih_n_folds)
    if fih_coeff_spread_rel_tol is not None:
        kwargs["fih_coeff_spread_rel_tol"] = float(fih_coeff_spread_rel_tol)
    if fih_fold_quality_collapse_factor is not None:
        kwargs["fih_fold_quality_collapse_factor"] = float(
            fih_fold_quality_collapse_factor
        )
    if fih_micro_quorum_k is not None:
        kwargs["fih_micro_quorum_k"] = int(fih_micro_quorum_k)
    if fih_ade_partner_seek_budget_max is not None:
        kwargs["fih_ade_partner_seek_budget_max"] = int(
            fih_ade_partner_seek_budget_max
        )
    if fih_micro_quorum_coeff_rel_tol is not None:
        kwargs["fih_micro_quorum_coeff_rel_tol"] = float(
            fih_micro_quorum_coeff_rel_tol
        )
    if fih_prefer_soft_diversity_boost is not None:
        kwargs["fih_prefer_soft_diversity_boost"] = bool(fih_prefer_soft_diversity_boost)
    if fih_soft_diversity_boost_first_token_penalty is not None:
        kwargs["fih_soft_diversity_boost_first_token_penalty"] = float(
            fih_soft_diversity_boost_first_token_penalty
        )
    if fih_rl_residual_bonus_scale is not None:
        kwargs["fih_rl_residual_bonus_scale"] = float(fih_rl_residual_bonus_scale)
    if fih_rl_residual_bonus_cap is not None:
        kwargs["fih_rl_residual_bonus_cap"] = float(fih_rl_residual_bonus_cap)
    if fih_fold_split_seed is not None:
        kwargs["fih_fold_split_seed"] = int(fih_fold_split_seed)
    if fih_sufficiency_probe_enabled is not None:
        kwargs["fih_sufficiency_probe_enabled"] = bool(fih_sufficiency_probe_enabled)
    if fih_sufficiency_probe_rel_improvement is not None:
        kwargs["fih_sufficiency_probe_rel_improvement"] = float(
            fih_sufficiency_probe_rel_improvement
        )
    if fih_sufficiency_probe_max_terms is not None:
        kwargs["fih_sufficiency_probe_max_terms"] = int(
            fih_sufficiency_probe_max_terms
        )
    if fih_sufficiency_probe_min_fold_hits is not None:
        kwargs["fih_sufficiency_probe_min_fold_hits"] = int(
            fih_sufficiency_probe_min_fold_hits
        )
    if fih_allow_fold_like_micro_quorum is not None:
        kwargs["fih_allow_fold_like_micro_quorum"] = bool(
            fih_allow_fold_like_micro_quorum
        )
    if fih_library_ceiling_enabled is not None:
        kwargs["fih_library_ceiling_enabled"] = bool(fih_library_ceiling_enabled)
    if fih_library_ceiling_mse_slack is not None:
        kwargs["fih_library_ceiling_mse_slack"] = float(fih_library_ceiling_mse_slack)
    if fih_residual_orthogonality_enabled is not None:
        kwargs["fih_residual_orthogonality_enabled"] = bool(
            fih_residual_orthogonality_enabled
        )
    if fih_residual_orthogonality_n_perm is not None:
        kwargs["fih_residual_orthogonality_n_perm"] = int(
            fih_residual_orthogonality_n_perm
        )
    if fih_residual_orthogonality_block_size is not None:
        kwargs["fih_residual_orthogonality_block_size"] = int(
            fih_residual_orthogonality_block_size
        )
    if fih_residual_orthogonality_alpha is not None:
        kwargs["fih_residual_orthogonality_alpha"] = float(
            fih_residual_orthogonality_alpha
        )
    if fih_shadow_guidance_enabled is not None:
        kwargs["fih_shadow_guidance_enabled"] = bool(fih_shadow_guidance_enabled)
    if fih_shadow_support_coeff_threshold is not None:
        kwargs["fih_shadow_support_coeff_threshold"] = float(
            fih_shadow_support_coeff_threshold
        )
    if fih_shadow_support_top_k is not None:
        kwargs["fih_shadow_support_top_k"] = int(fih_shadow_support_top_k)
    if fih_shadow_rl_credit_zero_overlap_penalty is not None:
        kwargs["fih_shadow_rl_credit_zero_overlap_penalty"] = float(
            fih_shadow_rl_credit_zero_overlap_penalty
        )
    if fih_shadow_rl_credit_overlap_bonus is not None:
        kwargs["fih_shadow_rl_credit_overlap_bonus"] = float(
            fih_shadow_rl_credit_overlap_bonus
        )
    if fih_shadow_sr_downweight_factor is not None:
        kwargs["fih_shadow_sr_downweight_factor"] = float(
            fih_shadow_sr_downweight_factor
        )
    if fih_shadow_diversity_boost_pushes_cap_per_round is not None:
        kwargs["fih_shadow_diversity_boost_pushes_cap_per_round"] = int(
            fih_shadow_diversity_boost_pushes_cap_per_round
        )
    if necessity_jackknife_halt is not None:
        kwargs["necessity_jackknife_halt"] = bool(necessity_jackknife_halt)
    if njh_n_blocks is not None:
        kwargs["njh_n_blocks"] = int(njh_n_blocks)
    if njh_necessity_rel_margin is not None:
        kwargs["njh_necessity_rel_margin"] = float(njh_necessity_rel_margin)
    if njh_sufficiency_rel_tol is not None:
        kwargs["njh_sufficiency_rel_tol"] = float(njh_sufficiency_rel_tol)
    if njh_coeff_spread_rel_tol is not None:
        kwargs["njh_coeff_spread_rel_tol"] = float(njh_coeff_spread_rel_tol)
    if njh_min_witnesses is not None:
        kwargs["njh_min_witnesses"] = int(njh_min_witnesses)
    if njh_block_split_seed is not None:
        kwargs["njh_block_split_seed"] = int(njh_block_split_seed)
    if refit_agreement_halt is not None:
        kwargs["refit_agreement_halt"] = bool(refit_agreement_halt)
    if rah_max_sr_retries is not None:
        kwargs["rah_max_sr_retries"] = int(rah_max_sr_retries)
    if rah_agree_k is not None:
        kwargs["rah_agree_k"] = int(rah_agree_k)
    if rah_coeff_rel_tol is not None:
        kwargs["rah_coeff_rel_tol"] = float(rah_coeff_rel_tol)
    if rah_fire_aic_rel_tol is not None:
        kwargs["rah_fire_aic_rel_tol"] = float(rah_fire_aic_rel_tol)
    if rah_min_agree_terms is not None:
        kwargs["rah_min_agree_terms"] = int(rah_min_agree_terms)
    if rah_agree_aic_rel_tol is not None:
        kwargs["rah_agree_aic_rel_tol"] = float(rah_agree_aic_rel_tol)
    if rah_max_skel_chars is not None:
        kwargs["rah_max_skel_chars"] = int(rah_max_skel_chars)
    if rah_nonlinear_requires_field is not None:
        kwargs["rah_nonlinear_requires_field"] = bool(
            rah_nonlinear_requires_field
        )
    if cra_enabled is not None:
        kwargs["cra_enabled"] = bool(cra_enabled)
    if cra_max_rounds is not None:
        kwargs["cra_max_rounds"] = int(cra_max_rounds)
    if cra_agree_k is not None:
        kwargs["cra_agree_k"] = int(cra_agree_k)
    if cra_coeff_rel_tol is not None:
        kwargs["cra_coeff_rel_tol"] = float(cra_coeff_rel_tol)
    if cra_aic_rel_tol is not None:
        kwargs["cra_aic_rel_tol"] = float(cra_aic_rel_tol)
    if cra_ban_top_m is not None:
        kwargs["cra_ban_top_m"] = int(cra_ban_top_m)
    if cra_ban_cap_total is not None:
        kwargs["cra_ban_cap_total"] = int(cra_ban_cap_total)
    if cra_first_token_penalty is not None:
        kwargs["cra_first_token_penalty"] = float(cra_first_token_penalty)
    if cra_min_agree_terms is not None:
        kwargs["cra_min_agree_terms"] = int(cra_min_agree_terms)
    if cra_accept_aic_rel_margin is not None:
        kwargs["cra_accept_aic_rel_margin"] = float(cra_accept_aic_rel_margin)
    if cra_accept_aic_ceiling is not None:
        kwargs["cra_accept_aic_ceiling"] = float(cra_accept_aic_ceiling)
    if cra_min_agree_pairs is not None:
        kwargs["cra_min_agree_pairs"] = int(cra_min_agree_pairs)
    if cra_accept_min_round is not None:
        kwargs["cra_accept_min_round"] = int(cra_accept_min_round)
    if cra_require_perturbed_pair is not None:
        kwargs["cra_require_perturbed_pair"] = bool(cra_require_perturbed_pair)
    if cra_accept_rel_resid_max is not None:
        kwargs["cra_accept_rel_resid_max"] = float(cra_accept_rel_resid_max)
    if cra_ban_ops_anywhere is not None:
        kwargs["cra_ban_ops_anywhere"] = bool(cra_ban_ops_anywhere)
    if cra_anywhere_ban_cap is not None:
        kwargs["cra_anywhere_ban_cap"] = int(cra_anywhere_ban_cap)
    if cra_anywhere_penalty is not None:
        kwargs["cra_anywhere_penalty"] = float(cra_anywhere_penalty)
    if cra_decode_jitter_std is not None:
        kwargs["cra_decode_jitter_std"] = float(cra_decode_jitter_std)
    if cra_proactive_anywhere is not None:
        kwargs["cra_proactive_anywhere"] = bool(cra_proactive_anywhere)
    if cra_proactive_anywhere_scope is not None:
        kwargs["cra_proactive_anywhere_scope"] = str(cra_proactive_anywhere_scope)
    if cra_proactive_anywhere_penalty is not None:
        kwargs["cra_proactive_anywhere_penalty"] = float(
            cra_proactive_anywhere_penalty
        )
    if cra_sr_beam_size is not None:
        kwargs["cra_sr_beam_size"] = int(cra_sr_beam_size)
    if cra_sr_diversity_boost_pool_target is not None:
        kwargs["cra_sr_diversity_boost_pool_target"] = int(cra_sr_diversity_boost_pool_target)
    if support_coeff_agreement_halt is not None:
        kwargs["support_coeff_agreement_halt"] = bool(
            support_coeff_agreement_halt
        )
    if scah_max_sr_retries is not None:
        kwargs["scah_max_sr_retries"] = int(scah_max_sr_retries)
    if scah_agree_k is not None:
        kwargs["scah_agree_k"] = int(scah_agree_k)
    if scah_coeff_rel_tol is not None:
        kwargs["scah_coeff_rel_tol"] = float(scah_coeff_rel_tol)
    if scah_fire_aic_rel_tol is not None:
        kwargs["scah_fire_aic_rel_tol"] = float(scah_fire_aic_rel_tol)
    if scah_min_agree_terms is not None:
        kwargs["scah_min_agree_terms"] = int(scah_min_agree_terms)
    if scah_support_coeff_atol is not None:
        kwargs["scah_support_coeff_atol"] = float(scah_support_coeff_atol)
    if scah_dominance_rel_margin is not None:
        kwargs["scah_dominance_rel_margin"] = float(scah_dominance_rel_margin)
    if scah_holdout_frac is not None:
        kwargs["scah_holdout_frac"] = float(scah_holdout_frac)
    if scah_retry_seed_stride is not None:
        kwargs["scah_retry_seed_stride"] = int(scah_retry_seed_stride)
    if free_form_equivalence_halt is not None:
        kwargs["free_form_equivalence_halt"] = bool(free_form_equivalence_halt)
    if ffeh_holdout_frac is not None:
        kwargs["ffeh_holdout_frac"] = float(ffeh_holdout_frac)
    if ffeh_rel_resid_tol is not None:
        kwargs["ffeh_rel_resid_tol"] = float(ffeh_rel_resid_tol)
    if ffeh_split_stability_rel_tol is not None:
        kwargs["ffeh_split_stability_rel_tol"] = float(ffeh_split_stability_rel_tol)
    if ffeh_outcome_resid_rel_tol is not None:
        kwargs["ffeh_outcome_resid_rel_tol"] = float(ffeh_outcome_resid_rel_tol)
    if ffeh_lsq_demote_ratio is not None:
        kwargs["ffeh_lsq_demote_ratio"] = float(ffeh_lsq_demote_ratio)
    if ffeh_agree_k is not None:
        kwargs["ffeh_agree_k"] = int(ffeh_agree_k)
    if ffeh_max_diversify_retries is not None:
        kwargs["ffeh_max_diversify_retries"] = int(ffeh_max_diversify_retries)
    if ffeh_global_max_diversify_schedules is not None:
        kwargs["ffeh_global_max_diversify_schedules"] = int(
            ffeh_global_max_diversify_schedules
        )
    if ffeh_max_eval_points is not None:
        kwargs["ffeh_max_eval_points"] = int(ffeh_max_eval_points)
    if ffeh_min_eval_points is not None:
        kwargs["ffeh_min_eval_points"] = int(ffeh_min_eval_points)
    if ffeh_retry_seed_stride is not None:
        kwargs["ffeh_retry_seed_stride"] = int(ffeh_retry_seed_stride)
    if ffeh_fire_aic_rel_tol is not None:
        kwargs["ffeh_fire_aic_rel_tol"] = float(ffeh_fire_aic_rel_tol)
    if margin_frontier_halt is not None:
        kwargs["margin_frontier_halt"] = bool(margin_frontier_halt)
    if mfh_margin is not None:
        kwargs["mfh_margin"] = float(mfh_margin)
    if mfh_consecutive_n is not None:
        kwargs["mfh_consecutive_n"] = int(mfh_consecutive_n)
    if mfh_top_k is not None:
        kwargs["mfh_top_k"] = int(mfh_top_k)
    if mfh_distinct_corr is not None:
        kwargs["mfh_distinct_corr"] = float(mfh_distinct_corr)
    if mfh_ablation_min_degrade is not None:
        kwargs["mfh_ablation_min_degrade"] = float(mfh_ablation_min_degrade)
    if mfh_ablation_max_ops is not None:
        kwargs["mfh_ablation_max_ops"] = int(mfh_ablation_max_ops)
    if mfh_holdout_frac is not None:
        kwargs["mfh_holdout_frac"] = float(mfh_holdout_frac)
    if mfh_max_diversify_retries is not None:
        kwargs["mfh_max_diversify_retries"] = int(mfh_max_diversify_retries)
    if mfh_global_max_diversify_schedules is not None:
        kwargs["mfh_global_max_diversify_schedules"] = int(
            mfh_global_max_diversify_schedules
        )
    if mfh_retry_seed_stride is not None:
        kwargs["mfh_retry_seed_stride"] = int(mfh_retry_seed_stride)
    if mfh_fire_aic_rel_tol is not None:
        kwargs["mfh_fire_aic_rel_tol"] = float(mfh_fire_aic_rel_tol)
    if mfh_min_eval_points is not None:
        kwargs["mfh_min_eval_points"] = int(mfh_min_eval_points)
    if mfh_max_eval_points is not None:
        kwargs["mfh_max_eval_points"] = int(mfh_max_eval_points)
    if mfh_sparse_aic_slack is not None:
        kwargs["mfh_sparse_aic_slack"] = float(mfh_sparse_aic_slack)
    if mfh_sparse_evict_extra is not None:
        kwargs["mfh_sparse_evict_extra"] = int(mfh_sparse_evict_extra)
    if mfh_wall_budget_s is not None:
        kwargs["mfh_wall_budget_s"] = float(mfh_wall_budget_s)
    if mfh_residual_deflation_max is not None:
        kwargs["mfh_residual_deflation_max"] = int(mfh_residual_deflation_max)
    if mfh_wall_first_fire_frac is not None:
        kwargs["mfh_wall_first_fire_frac"] = float(mfh_wall_first_fire_frac)
    if mfh_wall_force_halt_frac is not None:
        kwargs["mfh_wall_force_halt_frac"] = float(mfh_wall_force_halt_frac)
    if mfh_predecode_ewma_alpha is not None:
        kwargs["mfh_predecode_ewma_alpha"] = float(mfh_predecode_ewma_alpha)
    if mfh_predecode_min_beam is not None:
        kwargs["mfh_predecode_min_beam"] = int(mfh_predecode_min_beam)
    if mfh_predecode_min_sample_top_k is not None:
        kwargs["mfh_predecode_min_sample_top_k"] = int(mfh_predecode_min_sample_top_k)
    if mfh_predecode_min_diversity_boost_rounds is not None:
        kwargs["mfh_predecode_min_diversity_boost_rounds"] = int(mfh_predecode_min_diversity_boost_rounds)
    if mfh_predecode_enable_early_exit is not None:
        kwargs["mfh_predecode_enable_early_exit"] = bool(mfh_predecode_enable_early_exit)
    if mfh_predecode_safety_frac is not None:
        kwargs["mfh_predecode_safety_frac"] = float(mfh_predecode_safety_frac)
    if mfh_deflation_dup_corr is not None:
        kwargs["mfh_deflation_dup_corr"] = float(mfh_deflation_dup_corr)
    if mfh_deflation_force_keep is not None:
        kwargs["mfh_deflation_force_keep"] = bool(mfh_deflation_force_keep)
    if mfh_deflation_base_diversity_boost is not None:
        kwargs["mfh_deflation_base_diversity_boost"] = bool(mfh_deflation_base_diversity_boost)
    if mfh_deflation_peer_cascade is not None:
        kwargs["mfh_deflation_peer_cascade"] = bool(mfh_deflation_peer_cascade)
    if mfh_deflation_peer_max_rounds is not None:
        kwargs["mfh_deflation_peer_max_rounds"] = int(mfh_deflation_peer_max_rounds)
    if mfh_residual_dominance_halt is not None:
        kwargs["mfh_residual_dominance_halt"] = bool(mfh_residual_dominance_halt)
    if mfh_rd_rel_thresh is not None:
        kwargs["mfh_rd_rel_thresh"] = float(mfh_rd_rel_thresh)
    if mfh_rd_peer_margin is not None:
        kwargs["mfh_rd_peer_margin"] = float(mfh_rd_peer_margin)
    if mfh_rd_mdl_stable_k is not None:
        kwargs["mfh_rd_mdl_stable_k"] = int(mfh_rd_mdl_stable_k)
    if mfh_rd_mdl_lambda is not None:
        kwargs["mfh_rd_mdl_lambda"] = float(mfh_rd_mdl_lambda)
    if mfh_rd_soft_wall_relax_k is not None:
        kwargs["mfh_rd_soft_wall_relax_k"] = bool(mfh_rd_soft_wall_relax_k)
    if mfh_rd_soft_wall_relax_margin is not None:
        kwargs["mfh_rd_soft_wall_relax_margin"] = bool(mfh_rd_soft_wall_relax_margin)
    if mfh_rd_soft_wall_relax_thresh is not None:
        kwargs["mfh_rd_soft_wall_relax_thresh"] = bool(mfh_rd_soft_wall_relax_thresh)
    if mfh_diversity_boost_diet is not None:
        kwargs["mfh_diversity_boost_diet"] = bool(mfh_diversity_boost_diet)
    if mfh_diversity_boost_max_insert_per_iter is not None:
        kwargs["mfh_diversity_boost_max_insert_per_iter"] = int(mfh_diversity_boost_max_insert_per_iter)
    if mfh_diversity_boost_max_total is not None:
        kwargs["mfh_diversity_boost_max_total"] = int(mfh_diversity_boost_max_total)
    if mfh_sterile_cooldown_fires is not None:
        kwargs["mfh_sterile_cooldown_fires"] = int(mfh_sterile_cooldown_fires)
    if mfh_sterile_penalty is not None:
        kwargs["mfh_sterile_penalty"] = float(mfh_sterile_penalty)
    if mfh_sterile_max_entries is not None:
        kwargs["mfh_sterile_max_entries"] = int(mfh_sterile_max_entries)
    if mfh_multi_anchor_beam is not None:
        kwargs["mfh_multi_anchor_beam"] = bool(mfh_multi_anchor_beam)
    if mfh_beam_k is not None:
        kwargs["mfh_beam_k"] = int(mfh_beam_k)
    if mfh_beam_max_k is not None:
        kwargs["mfh_beam_max_k"] = int(mfh_beam_max_k)
    if mfh_joint_refit is not None:
        kwargs["mfh_joint_refit"] = bool(mfh_joint_refit)
    if mfh_pending_deadline_attempts is not None:
        kwargs["mfh_pending_deadline_attempts"] = int(mfh_pending_deadline_attempts)
    if mfh_pending_deadline_wall_frac is not None:
        kwargs["mfh_pending_deadline_wall_frac"] = float(mfh_pending_deadline_wall_frac)
    if mfh_candidate_bus is not None:
        kwargs["mfh_candidate_bus"] = bool(mfh_candidate_bus)
    if mfh_bus_dedupe is not None:
        kwargs["mfh_bus_dedupe"] = bool(mfh_bus_dedupe)
    if mfh_bus_diversity_boost_at_boundary is not None:
        kwargs["mfh_bus_diversity_boost_at_boundary"] = bool(mfh_bus_diversity_boost_at_boundary)
    if mfh_bus_rl_only is not None:
        kwargs["mfh_bus_rl_only"] = bool(mfh_bus_rl_only)
    if mfh_rl_context is not None:
        kwargs["mfh_rl_context"] = bool(mfh_rl_context)
    if mfh_arb_pool_demoted_quarantine_N is not None:
        kwargs["mfh_arb_pool_demoted_quarantine_N"] = int(
            mfh_arb_pool_demoted_quarantine_N
        )
    if mfh_scheduled_arb is not None:
        kwargs["mfh_scheduled_arb"] = bool(mfh_scheduled_arb)
    if mfh_scheduled_arb_every_ingests is not None:
        kwargs["mfh_scheduled_arb_every_ingests"] = int(
            mfh_scheduled_arb_every_ingests
        )
    if mfh_scheduled_arb_wall_frac is not None:
        kwargs["mfh_scheduled_arb_wall_frac"] = float(mfh_scheduled_arb_wall_frac)
    if mfh_rl_term_prior is not None:
        kwargs["mfh_rl_term_prior"] = bool(mfh_rl_term_prior)
    if mfh_rl_term_prior_lo is not None:
        kwargs["mfh_rl_term_prior_lo"] = float(mfh_rl_term_prior_lo)
    if mfh_rl_term_prior_hi is not None:
        kwargs["mfh_rl_term_prior_hi"] = float(mfh_rl_term_prior_hi)
    if mfh_ablation_demote_n is not None:
        kwargs["mfh_ablation_demote_n"] = int(mfh_ablation_demote_n)
    if mfh_ablation_demote_max_per_run is not None:
        kwargs["mfh_ablation_demote_max_per_run"] = int(
            mfh_ablation_demote_max_per_run
        )
    if mfh_offdist_gate is not None:
        kwargs["mfh_offdist_gate"] = bool(mfh_offdist_gate)
    if mfh_offdist_frac is not None:
        kwargs["mfh_offdist_frac"] = float(mfh_offdist_frac)
    if mfh_offdist_axis is not None:
        kwargs["mfh_offdist_axis"] = str(mfh_offdist_axis)
    if mfh_offdist_degrade_max is not None:
        kwargs["mfh_offdist_degrade_max"] = float(mfh_offdist_degrade_max)
    if mfh_offdist_abs_slack is not None:
        kwargs["mfh_offdist_abs_slack"] = float(mfh_offdist_abs_slack)
    if mfh_offdist_max_refusals is not None:
        kwargs["mfh_offdist_max_refusals"] = int(mfh_offdist_max_refusals)
    if mfh_symmetry_gate is not None:
        kwargs["mfh_symmetry_gate"] = bool(mfh_symmetry_gate)
    if mfh_symmetry_axes is not None:
        kwargs["mfh_symmetry_axes"] = str(mfh_symmetry_axes)
    if mfh_symmetry_shift_frac is not None:
        kwargs["mfh_symmetry_shift_frac"] = float(mfh_symmetry_shift_frac)
    if mfh_symmetry_degrade_max is not None:
        kwargs["mfh_symmetry_degrade_max"] = float(mfh_symmetry_degrade_max)
    if mfh_symmetry_abs_slack is not None:
        kwargs["mfh_symmetry_abs_slack"] = float(mfh_symmetry_abs_slack)
    if mfh_symmetry_max_refusals is not None:
        kwargs["mfh_symmetry_max_refusals"] = int(mfh_symmetry_max_refusals)
    if mfh_loto_gate is not None:
        kwargs['mfh_loto_gate'] = bool(mfh_loto_gate)
    if mfh_loto_min_degrade is not None:
        kwargs['mfh_loto_min_degrade'] = float(mfh_loto_min_degrade)
    if mfh_loto_max_drops is not None:
        kwargs['mfh_loto_max_drops'] = int(mfh_loto_max_drops)
    if mfh_loto_reemerge_corr is not None:
        kwargs['mfh_loto_reemerge_corr'] = float(mfh_loto_reemerge_corr)
    if mfh_loto_max_decodes is not None:
        kwargs['mfh_loto_max_decodes'] = int(mfh_loto_max_decodes)
    if mfh_loto_diversity_boost_cap is not None:
        kwargs['mfh_loto_diversity_boost_cap'] = int(mfh_loto_diversity_boost_cap)
    if mfh_loto_diversity_boost_decay is not None:
        kwargs['mfh_loto_diversity_boost_decay'] = float(mfh_loto_diversity_boost_decay)
    if mfh_loto_diversity_boost_penalty is not None:
        kwargs['mfh_loto_diversity_boost_penalty'] = float(mfh_loto_diversity_boost_penalty)
    if mfh_loto_stall_ticks is not None:
        kwargs['mfh_loto_stall_ticks'] = int(mfh_loto_stall_ticks)
    if mfh_loto_confirm_on_no_prune is not None:
        kwargs['mfh_loto_confirm_on_no_prune'] = bool(mfh_loto_confirm_on_no_prune)
    if mfh_loto_max_refusals is not None:
        kwargs['mfh_loto_max_refusals'] = int(mfh_loto_max_refusals)
    if mfh_loto_soft_wall_frac is not None:
        kwargs['mfh_loto_soft_wall_frac'] = float(mfh_loto_soft_wall_frac)
    if mfh_confirm_backend is not None:
        kwargs['mfh_confirm_backend'] = str(mfh_confirm_backend)
    if mfh_wf_num_testfns is not None:
        kwargs['mfh_wf_num_testfns'] = int(mfh_wf_num_testfns)
    if mfh_wf_tourney_margin is not None:
        kwargs['mfh_wf_tourney_margin'] = float(mfh_wf_tourney_margin)
    if mfh_wf_stability_resamples is not None:
        kwargs['mfh_wf_stability_resamples'] = int(mfh_wf_stability_resamples)
    if mfh_wf_coeff_stability_tol is not None:
        kwargs['mfh_wf_coeff_stability_tol'] = float(mfh_wf_coeff_stability_tol)
    if mfh_diversity_boost_ladder is not None:
        kwargs['mfh_diversity_boost_ladder'] = bool(mfh_diversity_boost_ladder)
    if mfh_ladder_max_rungs is not None:
        kwargs['mfh_ladder_max_rungs'] = int(mfh_ladder_max_rungs)
    if mfh_ladder_ban_top_m is not None:
        kwargs['mfh_ladder_ban_top_m'] = int(mfh_ladder_ban_top_m)
    if mfh_ladder_ban_cap_total is not None:
        kwargs['mfh_ladder_ban_cap_total'] = int(mfh_ladder_ban_cap_total)
    if mfh_ladder_rung_diversity_boost_rounds is not None:
        kwargs['mfh_ladder_rung_diversity_boost_rounds'] = str(mfh_ladder_rung_diversity_boost_rounds)
    if mfh_ladder_ban_fam_top_m is not None:
        kwargs['mfh_ladder_ban_fam_top_m'] = int(mfh_ladder_ban_fam_top_m)
    if mfh_ladder_fam_ban_cap is not None:
        kwargs['mfh_ladder_fam_ban_cap'] = int(mfh_ladder_fam_ban_cap)
    if mfh_ladder_min_rungs_before_exit is not None:
        kwargs['mfh_ladder_min_rungs_before_exit'] = int(
            mfh_ladder_min_rungs_before_exit
        )
    if mfh_ladder_rounds_cap is not None:
        kwargs['mfh_ladder_rounds_cap'] = int(mfh_ladder_rounds_cap)
    if mfh_ladder_seed_first_tokens is not None:
        kwargs['mfh_ladder_seed_first_tokens'] = bool(mfh_ladder_seed_first_tokens)
    if mfh_ladder_rl_malus is not None:
        kwargs['mfh_ladder_rl_malus'] = bool(mfh_ladder_rl_malus)
    if mfh_ladder_growth_escalation is not None:
        kwargs['mfh_ladder_growth_escalation'] = bool(mfh_ladder_growth_escalation)
    if mfh_sample_portfolio is not None:
        kwargs['mfh_sample_portfolio'] = bool(mfh_sample_portfolio)
    if mfh_portfolio_draws is not None:
        kwargs['mfh_portfolio_draws'] = int(mfh_portfolio_draws)
    if mfh_portfolio_seed_substride is not None:
        kwargs['mfh_portfolio_seed_substride'] = int(mfh_portfolio_seed_substride)
    if mfh_portfolio_cheap_beam is not None:
        kwargs['mfh_portfolio_cheap_beam'] = int(mfh_portfolio_cheap_beam)
    if mfh_portfolio_cheap_sample_top_k is not None:
        kwargs['mfh_portfolio_cheap_sample_top_k'] = int(
            mfh_portfolio_cheap_sample_top_k
        )
    if mfh_portfolio_min_draws is not None:
        kwargs['mfh_portfolio_min_draws'] = int(mfh_portfolio_min_draws)
    if mfh_identity_spread is not None:
        kwargs['mfh_identity_spread'] = bool(mfh_identity_spread)
    if mfh_id_spread_strata is not None:
        kwargs['mfh_id_spread_strata'] = int(mfh_id_spread_strata)
    if mfh_id_spread_xrefit is not None:
        kwargs['mfh_id_spread_xrefit'] = bool(mfh_id_spread_xrefit)
    if mfh_id_spread_xrefit_tol is not None:
        kwargs['mfh_id_spread_xrefit_tol'] = float(mfh_id_spread_xrefit_tol)
    if mfh_id_spread_xrefit_max_defers is not None:
        kwargs['mfh_id_spread_xrefit_max_defers'] = int(mfh_id_spread_xrefit_max_defers)
    if mfh_subset_descent is not None:
        kwargs['mfh_subset_descent'] = bool(mfh_subset_descent)
    if mfh_sd_top_k is not None:
        kwargs['mfh_sd_top_k'] = int(mfh_sd_top_k)
    if mfh_sd_rung_wall_frac is not None:
        kwargs['mfh_sd_rung_wall_frac'] = float(mfh_sd_rung_wall_frac)
    if mfh_sd_include_full_superset is not None:
        kwargs['mfh_sd_include_full_superset'] = bool(mfh_sd_include_full_superset)
    if mfh_sd_pruner is not None:
        kwargs['mfh_sd_pruner'] = str(mfh_sd_pruner)
    if mfh_head_quota is not None:
        kwargs['mfh_head_quota'] = int(mfh_head_quota)
    if mfh_head_quota_heads is not None:
        kwargs['mfh_head_quota_heads'] = str(mfh_head_quota_heads)
    if mfh_diversify_ban_top_m_schedule is not None:
        kwargs['mfh_diversify_ban_top_m_schedule'] = str(
            mfh_diversify_ban_top_m_schedule
        )
    if mfh_sd_phase_b is not None:
        kwargs['mfh_sd_phase_b'] = bool(mfh_sd_phase_b)
    if mfh_sd_diversity_boost_rounds_cap is not None:
        kwargs['mfh_sd_diversity_boost_rounds_cap'] = int(mfh_sd_diversity_boost_rounds_cap)
    if mfh_sd_early_exit_on_confirm is not None:
        kwargs['mfh_sd_early_exit_on_confirm'] = bool(mfh_sd_early_exit_on_confirm)
    if mfh_sd_micro_decode is not None:
        kwargs['mfh_sd_micro_decode'] = bool(mfh_sd_micro_decode)
    if mfh_sd_micro_max_calls is not None:
        kwargs['mfh_sd_micro_max_calls'] = int(mfh_sd_micro_max_calls)
    if mfh_sd_micro_call_rounds is not None:
        kwargs['mfh_sd_micro_call_rounds'] = int(mfh_sd_micro_call_rounds)
    if mfh_sd_micro_call_est_s is not None:
        kwargs['mfh_sd_micro_call_est_s'] = float(mfh_sd_micro_call_est_s)
    if mfh_sd_micro_safety_frac is not None:
        kwargs['mfh_sd_micro_safety_frac'] = float(mfh_sd_micro_safety_frac)
    if mfh_sd_micro_beam_size is not None:
        kwargs['mfh_sd_micro_beam_size'] = int(mfh_sd_micro_beam_size)
    if mfh_sd_micro_pool_target is not None:
        kwargs['mfh_sd_micro_pool_target'] = int(mfh_sd_micro_pool_target)
    if mfh_view_portfolio is not None:
        kwargs['mfh_view_portfolio'] = bool(mfh_view_portfolio)
    if mfh_vp_views is not None:
        kwargs['mfh_vp_views'] = int(mfh_vp_views)
    if mfh_vp_micro_beam is not None:
        kwargs['mfh_vp_micro_beam'] = int(mfh_vp_micro_beam)
    if mfh_vp_micro_pool is not None:
        kwargs['mfh_vp_micro_pool'] = int(mfh_vp_micro_pool)
    if mfh_vp_micro_rounds is not None:
        kwargs['mfh_vp_micro_rounds'] = int(mfh_vp_micro_rounds)
    if mfh_vp_sterile_min_distinct is not None:
        kwargs['mfh_vp_sterile_min_distinct'] = int(mfh_vp_sterile_min_distinct)
    if mfh_vp_temp_ladder is not None:
        kwargs['mfh_vp_temp_ladder'] = str(mfh_vp_temp_ladder)
    if mfh_vp_temp_max_rungs is not None:
        kwargs['mfh_vp_temp_max_rungs'] = int(mfh_vp_temp_max_rungs)
    if mfh_vp_refit_pool is not None:
        kwargs['mfh_vp_refit_pool'] = bool(mfh_vp_refit_pool)
    if mfh_vp_motif_cap is not None:
        kwargs['mfh_vp_motif_cap'] = int(mfh_vp_motif_cap)
    if mfh_vp_motif_decay_fires is not None:
        kwargs['mfh_vp_motif_decay_fires'] = int(mfh_vp_motif_decay_fires)
    if mfh_residual_peel is not None:
        kwargs['mfh_residual_peel'] = bool(mfh_residual_peel)
    if mfh_rp_bags is not None:
        kwargs['mfh_rp_bags'] = int(mfh_rp_bags)
    if mfh_rp_trunc_rel is not None:
        kwargs['mfh_rp_trunc_rel'] = float(mfh_rp_trunc_rel)
    if mfh_rp_accept_floor is not None:
        kwargs['mfh_rp_accept_floor'] = float(mfh_rp_accept_floor)
    if mfh_rp_max_stages is not None:
        kwargs['mfh_rp_max_stages'] = int(mfh_rp_max_stages)
    if mfh_rp_improve_min is not None:
        kwargs['mfh_rp_improve_min'] = float(mfh_rp_improve_min)
    if mfh_rp_motif_cap is not None:
        kwargs['mfh_rp_motif_cap'] = int(mfh_rp_motif_cap)
    if mfh_noref_refit_top_k is not None:
        kwargs['mfh_noref_refit_top_k'] = int(mfh_noref_refit_top_k)
    if mfh_noref_refit_order is not None:
        kwargs['mfh_noref_refit_order'] = str(mfh_noref_refit_order)
    if mfh_skelarch is not None:
        kwargs['mfh_skelarch'] = bool(mfh_skelarch)
    if mfh_skelarch_cap is not None:
        kwargs['mfh_skelarch_cap'] = int(mfh_skelarch_cap)
    if mfh_skelarch_refit_top_k is not None:
        kwargs['mfh_skelarch_refit_top_k'] = int(mfh_skelarch_refit_top_k)
    if mfh_skelarch_order is not None:
        kwargs['mfh_skelarch_order'] = str(mfh_skelarch_order)
    if mfh_skelarch_max_halt_defers is not None:
        kwargs['mfh_skelarch_max_halt_defers'] = int(mfh_skelarch_max_halt_defers)
    if n_episodes is not None:
        kwargs["n_episodes"] = int(n_episodes)
    if greedy_only_decode is not None:
        kwargs["greedy_only_decode"] = bool(greedy_only_decode)
    if target_time_derivative is not None:
        kwargs["target_time_derivative"] = str(target_time_derivative)
    if reuse_warmup_checkpoint is not None:
        kwargs["reuse_warmup_checkpoint"] = bool(reuse_warmup_checkpoint)
    if use_clean_data is not None:
        kwargs["use_clean_data"] = bool(use_clean_data)
    if noise_level is not None:
        kwargs["noise_level"] = float(noise_level)
    if noisy_loss_profile is not None:
        kwargs["noisy_loss_profile"] = str(noisy_loss_profile)
    if freq_hf_spectral_weight is not None:
        kwargs["freq_hf_spectral_weight"] = float(freq_hf_spectral_weight)
    if freq_hf_deriv_hf_weight is not None:
        kwargs["freq_hf_deriv_hf_weight"] = float(freq_hf_deriv_hf_weight)
    if freq_hf_deriv_hf_terms is not None:
        kwargs["freq_hf_deriv_hf_terms"] = tuple(freq_hf_deriv_hf_terms)
    if freq_hf_cutoff_ratio is not None:
        kwargs["freq_hf_cutoff_ratio"] = float(freq_hf_cutoff_ratio)
    if freq_lowfit_axes is not None:
        kwargs["freq_lowfit_axes"] = str(freq_lowfit_axes)
    if freq_hf_full_every_n is not None:
        kwargs["freq_hf_full_every_n"] = int(freq_hf_full_every_n)
    if freq_hf_full_every_n_ref_bs is not None:
        kwargs["freq_hf_full_every_n_ref_bs"] = int(freq_hf_full_every_n_ref_bs)
    if freq_hf_full_cadence_scope is not None:
        kwargs["freq_hf_full_cadence_scope"] = str(
            freq_hf_full_cadence_scope
        ).strip().lower()
    if freq_hf_full_spectral_weight_scope is not None:
        kwargs["freq_hf_full_spectral_weight_scope"] = str(
            freq_hf_full_spectral_weight_scope
        ).strip().lower()
    if freq_hf_full_spectral_weight_mult is not None:
        kwargs["freq_hf_full_spectral_weight_mult"] = float(
            freq_hf_full_spectral_weight_mult
        )
    if freq_hf_full_t_chunk is not None:
        kwargs["freq_hf_full_t_chunk"] = int(freq_hf_full_t_chunk)
    if freq_hf_full_t_subset is not None:
        kwargs["freq_hf_full_t_subset"] = int(freq_hf_full_t_subset)
    if freq_hf_norm_scale is not None:
        kwargs["freq_hf_norm_scale"] = str(freq_hf_norm_scale)
    if freq_hf_full_fade is not None:
        kwargs["freq_hf_full_fade"] = str(freq_hf_full_fade)
    if freq_hf_full_fade_warmup_frac is not None:
        kwargs["freq_hf_full_fade_warmup_frac"] = float(
            freq_hf_full_fade_warmup_frac
        )
    if freq_hf_cutoff_mode is not None:
        kwargs["freq_hf_cutoff_mode"] = str(freq_hf_cutoff_mode)
    if freq_hf_floor_k is not None:
        kwargs["freq_hf_floor_k"] = float(freq_hf_floor_k)
    if freq_dcfair_mode is not None:
        kwargs["freq_dcfair_mode"] = str(freq_dcfair_mode)
    if freq_wiener_p is not None:
        kwargs["freq_wiener_p"] = float(freq_wiener_p)
    if freq_wiener_c is not None:
        kwargs["freq_wiener_c"] = float(freq_wiener_c)
    if freq_wiener_q is not None:
        kwargs["freq_wiener_q"] = float(freq_wiener_q)
    if freq_wiener_floor_source is not None:
        kwargs["freq_wiener_floor_source"] = str(freq_wiener_floor_source)
    if freq_wiener_psd is not None:
        kwargs["freq_wiener_psd"] = str(freq_wiener_psd)
    if freq_hf_cutoff_source is not None:
        kwargs["freq_hf_cutoff_source"] = str(freq_hf_cutoff_source)
    if freq_hf_edge_margin is not None:
        kwargs["freq_hf_edge_margin"] = float(freq_hf_edge_margin)
    if freq_erradapt_floor is not None:
        kwargs["freq_erradapt_floor"] = str(freq_erradapt_floor)
    if freq_erradapt_wmax is not None:
        kwargs["freq_erradapt_wmax"] = float(freq_erradapt_wmax)
    if freq_erradapt_gamma is not None:
        kwargs["freq_erradapt_gamma"] = float(freq_erradapt_gamma)
    if freq_patch_vectorize_columns:
        kwargs["freq_patch_vectorize_columns"] = True
    if freq_patch_vectorize_2d:
        kwargs["freq_patch_vectorize_2d"] = True
    if log_every_n_epochs_b is not None:
        kwargs["log_every_n_epochs_b"] = int(log_every_n_epochs_b)
    if freq_deriv_lowband_weight is not None:
        kwargs["freq_deriv_lowband_weight"] = float(freq_deriv_lowband_weight)
    if freq_deriv_lowband_t_chunk is not None:
        kwargs["freq_deriv_lowband_t_chunk"] = int(freq_deriv_lowband_t_chunk)
    if freq_deriv_lowband_cutoff_ratio is not None:
        kwargs["freq_deriv_lowband_cutoff_ratio"] = float(
            freq_deriv_lowband_cutoff_ratio
        )
    if freq_deriv_lowband_terms is not None:
        kwargs["freq_deriv_lowband_terms"] = tuple(freq_deriv_lowband_terms)
    if noisy_denoise_norm_strategy is not None:
        kwargs["noisy_denoise_norm_strategy"] = str(noisy_denoise_norm_strategy)
    if noisy_coord_freq_dual_channel:
        kwargs["noisy_coord_freq_dual_channel"] = True
    try:
        _nb_bdk = 0
    except (TypeError, ValueError):
        _nb_bdk = 0
    if noisy_denoise_norm_auto_ratio is not None:
        kwargs["noisy_denoise_norm_auto_ratio"] = float(
            noisy_denoise_norm_auto_ratio
        )
    if noisy_denoise_lr_schedule is not None:
        kwargs["noisy_denoise_lr_schedule"] = noisy_denoise_lr_schedule
    if noisy_denoise_epochs is not None:
        kwargs["noisy_denoise_epochs"] = int(noisy_denoise_epochs)
    if noisy_denoise_batch_size is not None:
        kwargs["noisy_denoise_batch_size"] = int(noisy_denoise_batch_size)
    if noisy_denoise_batch_trigger is not None:
        kwargs["noisy_denoise_batch_trigger"] = str(
            noisy_denoise_batch_trigger
        )
    if noisy_denoise_batch_tau is not None:
        kwargs["noisy_denoise_batch_tau"] = float(noisy_denoise_batch_tau)
    if noisy_denoise_fast_loader:
        kwargs["noisy_denoise_fast_loader"] = True
    if noisy_denoise_fast_loader_scope is not None:
        kwargs["noisy_denoise_fast_loader_scope"] = str(
            noisy_denoise_fast_loader_scope
        ).strip().lower()
    if noisy_denoise_hidden_dim is not None:
        kwargs["noisy_denoise_hidden_dim"] = int(noisy_denoise_hidden_dim)
    return kwargs


_OUR_FD_KEYS = ("u", "ux", "uxx", "uxxx", "uxxxx", "ut", "utt")


def _local_poly_derivative_nd(
    u: np.ndarray,
    coords: np.ndarray,
    *,
    axis: int,
    order: int,
    window: int,
    degree: int,
) -> np.ndarray:
    values = np.asarray(u, dtype=np.float64)
    coord = np.asarray(coords, dtype=np.float64).reshape(-1)
    moved = np.moveaxis(values, axis, 0)
    n = int(moved.shape[0])
    if window > n:
        raise ValueError(f"Window {window} is larger than axis length {n}")
    if window % 2 == 0:
        raise ValueError(f"Window must be odd, got {window}")
    if degree >= window:
        raise ValueError(f"Degree {degree} must be < window {window}")
    if degree < order:
        raise ValueError(f"Degree {degree} cannot compute derivative order {order}")
    flat = moved.reshape(n, -1)
    out = np.zeros_like(flat)
    half = window // 2
    for idx in range(n):
        start = min(max(idx - half, 0), n - window)
        stop = start + window
        x_local = coord[start:stop] - coord[idx]
        vandermonde = np.vander(x_local, N=degree + 1, increasing=True)
        coeffs, *_ = np.linalg.lstsq(vandermonde, flat[start:stop, :], rcond=None)
        out[idx, :] = math.factorial(order) * coeffs[order, :]
    return np.moveaxis(out.reshape(moved.shape), 0, axis)


def compute_coarse_z_local_poly_overrides(
    u: np.ndarray,
    z: np.ndarray,
    *,
    window: int = COARSE_Z_LOCAL_POLY_WINDOW,
    degree: int = COARSE_Z_LOCAL_POLY_DEGREE,
) -> dict[str, np.ndarray]:
    arr = np.asarray(u, dtype=np.float64)
    if arr.ndim == 5 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 4:
        raise ValueError(f"Expected 3D field (nx,ny,nz,nt), got {arr.shape}")
    overrides = {
        "uz": _local_poly_derivative_nd(
            arr, z, axis=2, order=1, window=window, degree=degree
        ),
        "uzz": _local_poly_derivative_nd(
            arr, z, axis=2, order=2, window=window, degree=degree
        ),
    }
    if degree >= 3:
        overrides["uzzz"] = _local_poly_derivative_nd(
            arr, z, axis=2, order=3, window=window, degree=degree
        )
    if degree >= 4:
        overrides["uzzzz"] = _local_poly_derivative_nd(
            arr, z, axis=2, order=4, window=window, degree=degree
        )
    return overrides


@contextmanager
def coarse_z_local_poly_fd_context(
    *,
    window: int = COARSE_Z_LOCAL_POLY_WINDOW,
    degree: int = COARSE_Z_LOCAL_POLY_DEGREE,
    pde_names: frozenset[str] | None = None,
):
    allowed = pde_names or frozenset({"heat_soil_uniform_3d_p1"})
    original_tsn = tsn.prepare_episode_data

    def patched_prepare_episode_data(
        u_original,
        pde_name,
        x_coords,
        y_coords,
        t_coords,
        **kwargs,
    ):
        derivatives = original_tsn(
            u_original,
            pde_name,
            x_coords,
            y_coords,
            t_coords,
            **kwargs,
        )
        if not kwargs.get("use_clean_data", True):
            return derivatives
        if pde_name not in allowed:
            return derivatives
        z_coords = kwargs.get("z_coords")
        if z_coords is None or len(np.asarray(z_coords).reshape(-1)) < 3:
            return derivatives
        try:
            overrides = compute_coarse_z_local_poly_overrides(
                u_original,
                z_coords,
                window=window,
                degree=degree,
            )
        except Exception as exc:
            print(f"[coarse-z local-poly] skip override: {exc}")
            return derivatives
        for key, val in overrides.items():
            if key in derivatives or key.startswith("uz"):
                derivatives[key] = val
        print(
            f"[coarse-z local-poly] overridden uz/uzz for {pde_name} "
            f"(window={window}, degree={degree})"
        )
        return derivatives

    tsn.prepare_episode_data = patched_prepare_episode_data
    try:
        yield
    finally:
        tsn.prepare_episode_data = original_tsn


@contextmanager
def optional_derivative_mode(*, mdbench_fd: bool, local_poly_fd: bool):
    yield


def _normalize_rejection_probability(rejection_probability: float) -> float:
    p = float(rejection_probability)
    if not np.isfinite(p):
        return 1.0
    return float(np.clip(p, 0.0, 1.0))


@dataclass(frozen=True)
class SamplerRejectionPolicy:

    scalar: float = 1.0
    tiers: tuple[tuple[float, float], ...] | None = None

    def is_tiered(self) -> bool:
        return self.tiers is not None and len(self.tiers) > 0

    def format_summary(self) -> str:
        if self.is_tiered():
            inner = ",".join(f"{q:g}:{p:g}" for q, p in self.tiers)
            return f"tiers[{inner}]"
        return f"{self.scalar:g}"

    def build_abs_thresholds(self, abs_flat: np.ndarray) -> tuple[tuple[float, float], ...]:
        if not self.is_tiered():
            return ()
        abs_flat = np.asarray(abs_flat, dtype=np.float64).flatten()
        return tuple(
            (
                float(np.quantile(abs_flat, float(q_upper))),
                _normalize_rejection_probability(p),
            )
            for q_upper, p in self.tiers
        )


def _parse_sampler_rejection_tiers(spec: str) -> tuple[tuple[float, float], ...]:
    if spec is None or not str(spec).strip():
        raise ValueError("empty --sampler-rejection-tiers spec")
    parsed: list[tuple[float, float]] = []
    for chunk in str(spec).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ValueError(
                f"invalid rejection tier {chunk!r}; expected quantile:probability"
            )
        q_raw, p_raw = chunk.split(":", 1)
        q_upper = float(q_raw.strip())
        reject_p = float(p_raw.strip())
        if not (0.0 < q_upper <= 1.0):
            raise ValueError(f"tier quantile must be in (0, 1], got {q_upper}")
        if not (0.0 <= reject_p <= 1.0):
            raise ValueError(f"tier probability must be in [0, 1], got {reject_p}")
        parsed.append((q_upper, reject_p))
    if not parsed:
        raise ValueError("no rejection tiers parsed")
    parsed.sort(key=lambda item: item[0])
    if parsed[-1][0] < 1.0 - 1e-12:
        raise ValueError("last tier quantile must be 1.0")
    for idx in range(1, len(parsed)):
        if parsed[idx][0] <= parsed[idx - 1][0]:
            raise ValueError("tier quantiles must be strictly increasing")
    return tuple(parsed)


def resolve_sampler_rejection_policy(
    *,
    rejection_probability: float = 1.0,
    rejection_tiers: str | None = None,
) -> SamplerRejectionPolicy:
    if rejection_tiers is not None and str(rejection_tiers).strip():
        return SamplerRejectionPolicy(
            scalar=_normalize_rejection_probability(rejection_probability),
            tiers=_parse_sampler_rejection_tiers(rejection_tiers),
        )
    return SamplerRejectionPolicy(
        scalar=_normalize_rejection_probability(rejection_probability),
        tiers=None,
    )


def _build_point_set_from_flat_indices(
    flat_indices: np.ndarray,
    derivatives_dict: dict,
    selectable_term_names: list[str],
    target_key: str,
) -> tuple:
    flat_indices = np.asarray(flat_indices, dtype=np.int64)
    episode_terms = [
        np.asarray(derivatives_dict[name], dtype=np.float64).flatten()[flat_indices]
        for name in selectable_term_names
    ]
    target_episode = np.asarray(derivatives_dict[target_key], dtype=np.float64).flatten()[flat_indices]
    return episode_terms, target_episode, flat_indices


def _accept_probs_from_rejection_tiers(
    abs_flat: np.ndarray,
    rejection_policy: SamplerRejectionPolicy,
    tier_abs_thresholds: tuple[tuple[float, float], ...],
) -> np.ndarray:
    abs_flat = np.asarray(abs_flat, dtype=np.float64).ravel()
    n = int(abs_flat.size)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if not rejection_policy.is_tiered() or not tier_abs_thresholds:
        keep = 1.0 - float(rejection_policy.scalar)
        return np.full(n, float(np.clip(keep, 0.0, 1.0)), dtype=np.float64)

    accept = np.empty(n, dtype=np.float64)
    assigned = np.zeros(n, dtype=bool)
    for thr, p_rej in tier_abs_thresholds:
        band = (~assigned) & (abs_flat <= float(thr))
        accept[band] = 1.0 - float(p_rej)
        assigned |= band
    if not bool(np.all(assigned)):
        accept[~assigned] = 1.0 - float(tier_abs_thresholds[-1][1])
    return np.clip(accept, 0.0, 1.0)


def _weighted_sample_without_replacement(
    weights: np.ndarray,
    n_draw: int,
    rng=None,
) -> np.ndarray:
    _rng = _POINT_SAMPLE_RNG if rng is None else rng
    w = np.asarray(weights, dtype=np.float64).ravel()
    n = int(w.size)
    k = int(min(max(0, n_draw), n))
    if k <= 0 or n <= 0:
        return np.zeros(0, dtype=np.int64)
    if not np.any(w > 0):
        return _rng.choice(n, size=k, replace=False).astype(np.int64)
    noise = _rng.gumbel(size=n)
    log_w = np.full(n, -np.inf, dtype=np.float64)
    pos = w > 0
    log_w[pos] = np.log(w[pos])
    scores = log_w + noise
    if k >= n:
        return np.arange(n, dtype=np.int64)
    part = np.argpartition(-scores, kth=k - 1)[:k]
    return part.astype(np.int64)


def _spatial_interior_flat_mask(
    u_shape,
    *,
    xy_margin: int = 0,
    z_margin: int = 0,
    t_margin: int = 0,
) -> np.ndarray | None:
    xy_m = max(0, int(xy_margin))
    z_m = max(0, int(z_margin))
    t_m = max(0, int(t_margin))
    if xy_m == 0 and z_m == 0 and t_m == 0:
        return None
    shape = tuple(int(s) for s in u_shape)
    if len(shape) == 3:
        nx, ny, nt = shape
        if 2 * xy_m >= nx or 2 * xy_m >= ny or 2 * t_m >= nt:
            raise ValueError(
                f"spatial margins too large for shape {shape}: "
                f"xy={xy_m} t={t_m}"
            )
        ix = np.arange(nx)
        iy = np.arange(ny)
        it = np.arange(nt)
        I, J, L = np.meshgrid(ix, iy, it, indexing="ij")
        keep = (
            (I >= xy_m)
            & (I < nx - xy_m)
            & (J >= xy_m)
            & (J < ny - xy_m)
            & (L >= t_m)
            & (L < nt - t_m)
        )
        return keep.ravel()
    raise ValueError(f"unsupported u_shape for spatial mask: {shape}")


@contextmanager
def global_tier_sampler_context(
    *,
    enabled: bool,
    rejection_probability: float = 1.0,
    rejection_tiers: str | None = None,
    spatial_xy_margin: int = 0,
    spatial_z_margin: int = 0,
    spatial_t_margin: int = 0,
):
    rejection_policy = resolve_sampler_rejection_policy(
        rejection_probability=rejection_probability,
        rejection_tiers=rejection_tiers,
    )
    stats: dict = {
        "enabled": bool(enabled),
        "mode": "global_tier",
        "rejection_probability": rejection_policy.scalar,
        "rejection_policy_summary": rejection_policy.format_summary(),
        "rejection_tiers": (
            None if not rejection_policy.is_tiered() else list(rejection_policy.tiers)
        ),
        "spatial_xy_margin": int(spatial_xy_margin),
        "spatial_z_margin": int(spatial_z_margin),
        "spatial_t_margin": int(spatial_t_margin),
        "spatial_keep_frac": None,
        "requested_episodes": 0,
        "grid_size": 0,
        "mean_accept_p": 0.0,
        "min_accept_p": 0.0,
        "max_accept_p": 0.0,
        "total_points_accepted": 0,
        "weight_build_ms": 0.0,
        "sample_ms": 0.0,
    }
    if not enabled:
        yield stats
        return

    original_sampler = tsn.sample_multiple_point_sets
    cached: dict = {"weights": None, "n": 0, "shape": None}

    def global_tier_sample_multiple_point_sets(
        derivatives_dict,
        u_shape,
        num_samples=10,
        points_per_sample=100,
        grid_sample_size=2000,
        use_full_grid_sampling=False,
        is_2d=False,
        x_coords=None,
        y_coords=None,
        selectable_term_names=None,
        target_key: str = "ut",
        grid_index_mode: str = "legacy_scatter",
        is_3d=False,
        z_coords=None,
        t_coords=None,
        rng=None,
        parent_draw: str = "off",
        parent_k: int = 1,
        parent_degree: str = "sr",
        parent_seed=None,
        frozen_bags: str = "off",
        parent0_b: str = "uniform",
        cover_b: str = "overlap",
    ):
        import time as _time

        _draw = str(parent_draw or "off").strip().lower()
        try:
            _k_b = int(1 if parent_k is None else parent_k)
        except (TypeError, ValueError):
            _k_b = 1
        _frozen_b = str(frozen_bags or "off").strip().lower()
        _parent0 = str(parent0_b or "uniform").strip().lower()
        _cover = str(cover_b or "overlap").strip().lower()
        _deg_e = str(parent_degree or "sr").strip().lower()
        _delegate = (
            (_draw == "greedy_sigma" and _k_b > 1)
            or _frozen_b in ("p0", "p1")
            or _parent0 != "uniform"
            or _cover != "overlap"
            or _deg_e in ("3", "plus1")
        )
        if _delegate:
            return original_sampler(
                derivatives_dict,
                u_shape,
                num_samples=num_samples,
                points_per_sample=points_per_sample,
                grid_sample_size=grid_sample_size,
                use_full_grid_sampling=use_full_grid_sampling,
                is_2d=is_2d,
                x_coords=x_coords,
                y_coords=y_coords,
                selectable_term_names=selectable_term_names,
                target_key=target_key,
                grid_index_mode=grid_index_mode,
                is_3d=is_3d,
                z_coords=z_coords,
                t_coords=t_coords,
                rng=rng,
                parent_draw=parent_draw,
                parent_k=parent_k,
                parent_degree=parent_degree,
                parent_seed=parent_seed,
                frozen_bags=frozen_bags,
                parent0_b=parent0_b,
                cover_b=cover_b,
            )

        if selectable_term_names is None:
            selectable_term_names = list(FIXED_TERMS)
        target_abs_full = np.abs(
            np.asarray(derivatives_dict[target_key], dtype=np.float64).flatten()
        )
        n_grid = int(target_abs_full.size)
        shape_key = tuple(int(s) for s in u_shape)
        stats["requested_episodes"] += int(num_samples)
        stats["grid_size"] = n_grid

        if (
            cached["weights"] is None
            or cached["n"] != n_grid
            or cached["shape"] != shape_key
        ):
            t0 = _time.time()
            tier_abs_thresholds = rejection_policy.build_abs_thresholds(target_abs_full)
            if rejection_policy.is_tiered():
                stats["rejection_tier_abs_thresholds"] = [
                    {"quantile_upper": q, "abs_threshold": thr, "reject_p": p}
                    for (q, _), (thr, p) in zip(
                        rejection_policy.tiers, tier_abs_thresholds
                    )
                ]
            weights = _accept_probs_from_rejection_tiers(
                target_abs_full, rejection_policy, tier_abs_thresholds
            )
            spat = _spatial_interior_flat_mask(
                shape_key,
                xy_margin=spatial_xy_margin,
                z_margin=spatial_z_margin,
                t_margin=spatial_t_margin,
            )
            cached["weights"] = weights
            cached["n"] = n_grid
            cached["shape"] = shape_key
            stats["weight_build_ms"] = (_time.time() - t0) * 1000.0
            stats["mean_accept_p"] = float(np.mean(weights)) if weights.size else 0.0
            stats["min_accept_p"] = float(np.min(weights)) if weights.size else 0.0
            stats["max_accept_p"] = float(np.max(weights)) if weights.size else 0.0

        weights = cached["weights"]
        t_s0 = _time.time()
        point_sets = []
        for _ in range(int(num_samples)):
            flat_ix = _weighted_sample_without_replacement(
                weights, int(points_per_sample), rng=rng
            )
            point_sets.append(
                _build_point_set_from_flat_indices(
                    flat_ix,
                    derivatives_dict,
                    selectable_term_names,
                    target_key,
                )
            )
            tsn._maybe_dump_n20(
                flat_ix,
                points_per_sample=int(points_per_sample),
                rejection_tiers=stats.get("rejection_tiers"),
                grid_size=stats.get("grid_size"),
            )
            stats["total_points_accepted"] += int(flat_ix.size)
        stats["sample_ms"] = float(stats.get("sample_ms", 0.0)) + (
            _time.time() - t_s0
        ) * 1000.0
        return point_sets

    tsn.sample_multiple_point_sets = global_tier_sample_multiple_point_sets
    try:
        yield stats
    finally:
        tsn.sample_multiple_point_sets = original_sampler


@contextmanager
def audit_sampler_context(
    *,
    signal_sampler: bool,
    accumulative_sampler: bool,
    min_std_frac: float,
    max_std_ratio: float,
    max_attempts_per_sample: int,
    ut_min_quantile: float,
    max_subgrid_rounds: int,
    points_per_subgrid_round: int = 10,
    selected_term_sampler: bool = False,
    selected_term_names: list[str] | None = None,
    selected_term_target_quantile: float = 0.5,
    selected_term_term_quantile: float = 0.6,
    selected_term_min_active_terms: int = 3,
    selected_term_max_subgrid_rounds: int | None = None,
    selected_term_points_per_subgrid: int | None = None,
    selected_term_max_condition_number: float = 0.0,
    selected_term_full_grid_sampler: bool = False,
    global_tier_sampler: bool = False,
    uniform_term_sampler: bool = False,
    uniform_term_bin_count: int = 5,
    accumulative_term_quantile: float | None = None,
    accumulative_min_active_terms: int = 3,
    rejection_probability: float = 1.0,
    rejection_tiers: str | None = None,
    spatial_xy_margin: int = 0,
    spatial_z_margin: int = 0,
    spatial_t_margin: int = 0,
):
    if global_tier_sampler:
        with global_tier_sampler_context(
            enabled=True,
            rejection_probability=rejection_probability,
            rejection_tiers=rejection_tiers,
            spatial_xy_margin=spatial_xy_margin,
            spatial_z_margin=spatial_z_margin,
            spatial_t_margin=spatial_t_margin,
        ) as stats:
            yield stats
    else:
        yield {"enabled": False, "mode": "default"}


@contextmanager
def discovery_workspace(
    u: np.ndarray,
    x: np.ndarray,
    t: np.ndarray,
    pde_name: str,
    y: np.ndarray | None = None,
):
    prefix = f"discover_{pde_name}_"
    with temp_e2e_workspace(prefix) as tmp_root:
        if y is None:
            export_train_to_pde_data(tmp_root, pde_name, u, x, t)
            ensure_model_pt_in(tmp_root)
            ensure_warmup_checkpoint_in(tmp_root)
        else:
            export_train_to_pde_data(tmp_root, pde_name, u, x, t, y=y)
            ensure_model_pt_in(tmp_root)
            ensure_warmup_checkpoint_in(tmp_root, is_2d=True)
        with _use_e2e_workspace(tmp_root):
            try:
                import reinsympde.term_selection as _tsn_cache
                _keep_cache = bool(_tsn_cache._denoiser_cache)
            except Exception:
                _keep_cache = False
            if not _keep_cache:
                try:
                    clear_denoiser_cache(quiet=True)
                except TypeError:
                    clear_denoiser_cache()
            _delete_checkpoint()
            try:
                yield
            finally:
                persist_warmup_checkpoint_to_e2e_root(tmp_root)


def run_rl_once(
    u: np.ndarray,
    x: np.ndarray,
    t: np.ndarray,
    pde_name: str,
    bfgs_refinement_mode: str,
    quiet: bool = False,
    y: np.ndarray | None = None,
    grid_index_mode: str = "legacy_scatter",
    use_full_grid_sampling: bool = False,
    global_tier_sampler: bool = False,
    uniform_term_bin_count: int = 5,
    signal_min_std_frac: float = 0.05,
    signal_max_std_ratio: float = 50.0,
    signal_max_attempts_per_sample: int = 25,
    accumulative_ut_min_quantile: float = 0.5,
    accumulative_max_subgrid_rounds: int = 100,
    accumulative_points_per_subgrid: int = 10,
    accumulative_min_active_terms: int = 3,
    selected_term_target_quantile: float = 0.5,
    selected_term_term_quantile: float = 0.6,
    selected_term_min_active_terms: int = 3,
    selected_term_max_subgrid_rounds: int = 100,
    selected_term_points_per_subgrid: int = 50,
    selected_term_max_condition_number: float = 0.0,
    sampler_rejection_probability: float = 1.0,
    sampler_rejection_tiers: str | None = None,
    num_point_samples: int | None = None,
    episode_sample_size: int | None = None,
    n_episodes: int | None = None,
    sr_beam_type: str | None = None,
    sr_beam_size: int | None = None,
    sr_beam_temperature: float | None = None,
    sr_num_beam_groups: int | None = None,
    sr_diversity_penalty: float | None = None,
    sr_skeleton_oversample: int | None = None,
    sr_max_per_skeleton: int | None = None,
    sr_diversity_boost_rounds: int | None = None,
    sr_diversity_boost_first_token_penalty: float | None = None,
    sr_diversity_boost_pool_target: int | None = None,
    sr_prephase_diversity_boost_rounds: int | None = None,
    sr_prephase_timeout_s: float | None = None,
    sr_prephase_pool_target: int | None = None,
    sr_prephase_beam_size: int | None = None,
    rl_proxy_reward_topk: int | None = None,
    rl_prephase_datasets_per_seq: int | None = None,
    rl_proxy_reward_mode: str | None = None,
    floor_halt_every_iter: bool | None = None,
    rl_sr_memo: bool | None = None,
    emit_nosr_timing: bool | None = None,
    outside_wall_subattr_b: bool | None = None,
    iter_ledger_b: bool | None = None,
    promise_skip_fallthrough: bool | None = None,
    promise_skip_fallthrough_scope: str | None = None,
    dspseq_member_exempt: bool | None = None,
    dspseq_rank_mode: str | None = None,
    dspseq_rank_dump: str | None = None,
    fire_slot_ledger: str | None = None,
    fire_slot_carryover: bool | None = None,
    carryover_cap: int | None = None,
    carryover_age: int | None = None,
    retain_mode: str | None = None,
    slot_top_k_b: int | None = None,
    fire_slot_sort_mode: str | None = None,
    fire_slot_sort_lam: float | None = None,
    fire_slot_sort_eps: float | None = None,
    preaic_provenance: str | None = None,
    fire_refine_top_k: int | None = None,
    episode_bfgs_refine_top_k: int | None = None,
    fire_subowner_observe: bool | None = None,
    fire_subowner_ledger: str | None = None,
    adopt_autopsy_json: str | None = None,
    simplify_abs_floor_mode: str | None = None,
    simplify_abs_ystd_k: float | None = None,
    aic_floor_mode: str | None = None,
    floor_margin_k: float | None = None,
    skip_mode_b: str | None = None,
    band_mode_b: str | None = None,
    band_widen: float | None = None,
    band_hi_mode: str | None = None,
    null_margin: float | None = None,
    fire_band_score: str | None = None,
    prefire_lstsq_trigger: str | None = None,
    lstsq_support: str | None = None,
    prefire_composed_trigger: str | None = None,
    atom_source_b: str | None = None,
    carry_expr_b: str | None = None,
    nrob_carry_band: str | None = None,
    nrob_carry_band_w_lo: float | None = None,
    nrob_carry_band_w_hi: float | None = None,
    nrob_carry_band_q: float | None = None,
    nrob_carry_band_final: str | None = None,
    nrob_carry_band_final_pool: str | None = None,
    nrob_carry_band_final_rule: str | None = None,
    nrob_carry_seed: str | None = None,
    nrob_carry_sr_window: str | None = None,
    nrob_carry_sr_closure: str | None = None,
    nrob_carry_sr_nonpoly: str | None = None,
    nrob_carry_sr_guard: str | None = None,
    nrob_sr_core_credit: str | None = None,
    nrob_sr_emit_route: str | None = None,
    nrob_noisy_residual_product_notes: str | None = None,
    nrob_noisy_hf_sr_residual_score: str | None = None,
    nrob_noisy_hf_sibling_divisor_closure: str | None = None,
    nrob_noisy_sr_seed_divisor_closure: str | None = None,
    nrob_noisy_sr_seed_divisor_scope: str | None = None,
    nrob_noisy_hf_sibling_breadth: str | None = None,
    nrob_noisy_hf_sibling_gate_ref: str | None = None,
    nrob_noisy_hf_pool_gap_relax: str | None = None,
    nrob_noisy_hf_sr_coord_suppress: str | None = None,
    nrob_noisy_hf_mse_ceiling: str | None = None,
    nrob_noisy_hf_sr_mul_mutation_bias: str | None = None,
    nrob_noisy_hf_sr_search_volume: str | None = None,
    nrob_noisy_hf_sr_denoise_column_cleanup: str | None = None,
    nrob_noisy_hf_sr_decode_temperature: str | None = None,
    nrob_noisy_hf_sr_uhat_denoise_refine: str | None = None,
    nrob_denoiser_cache_isolate: str | None = None,
    nrob_uhat_refine_wrap_gate: str | None = None,
    nrob_uhat_refine_wrap_z_tau: float | None = None,
    nrob_uhat_refine_wrap_r_tau: float | None = None,
    nrob_uhat_refine_wrap_field: str | None = None,
    nrob_uhat_refine_wrap_skip: str | None = None,
    nrob_uhat_refine_surface: str | None = None,
    nrob_n2_pad_follow_wrap: str | None = None,
    nrob_n2_pad_width_frac: float | None = None,
    nrob_n2_spec_admit: str | None = None,
    nrob_n2_spec_admit_z: float | None = None,
    nrob_uhat_refine_hf_guard_rho: float | None = None,
    nrob_uhat_refine_hf_guard_fallback: str | None = None,
    nrob_noisy_hf_sr_residual_guided_select: str | None = None,
    nrob_band_final_resid_weight: str | None = None,
    nrob_noisy_hf_sr_residual_dual_hypothesis_protect: str | None = None,
    nrob_noisy_hf_sr_dual_hyp_atoms_pick_pressure: str | None = None,
    nrob_dual_hyp_atoms_prepick_protect: str | None = None,
    nrob_dual_hyp_same_scorer: str | None = None,
    nrob_noisy_hf_sr_dual_hyp_winner_apply_commit: str | None = None,
    nrob_noisy_hf_sr_eiv_uhat_target_aic_pick: str | None = None,
    nrob_noisy_hf_sr_committed_atoms_hygiene: str | None = None,
    nrob_noisy_hf_sr_eiv_lambda_unit_scale_pick: str | None = None,
    nrob_noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene: str | None = None,
    nrob_noisy_hf_sr_organic_product_ledger_merge: str | None = None,
    nrob_noisy_hf_sr_clear_product_prefer_state_order1: str | None = None,
    nrob_noisy_hf_sr_product_protect_residual_clear_order2_coprod: str | None = None,
    nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic: str | None = None,
    nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit: str | None = None,
    nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer: str | None = None,
    nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer: str | None = None,
    nrob_noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic: str | None = None,

    nrob_noisy_hf_sr_multiterm_emitted_offer: str | None = None,
    nrob_multiterm_compete_tie: str | None = None,
    nrob_multiterm_oob_gate: str | None = None,
    nrob_noisy_hf_sr_clear_product_prune_protect: str | None = None,
    nrob_noisy_hf_sr_force_drop_nonprotected_clear_products: str | None = None,
    nrob_noisy_hf_sr_force_drop_nonprotected_clear_atoms: str | None = None,
    nrob_noisy_hf_sr_post_drop_fullgrid_relstsq: str | None = None,
    nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq: str | None = None,
    nrob_compose_band_stash: str | None = None,
    nrob_carry_md_reject: str | None = None,
    nrob_full_grid_estimator_stamp: str | None = None,
    nrob_full_grid_lowpass_stamp: str | None = None,
    nrob_noisy_sr_refit_min_keep_1: str | None = None,
    nrob_noisy_sr_refit_min_keep_floor: str | None = None,
    nrob_noisy_sr_final_c_mode: str | None = None,
    nrob_noisy_field_gates: str | None = None,
    nrob_noisy_sr_refit_floor_rmin: float | None = None,
    nrob_noisy_carry_relabel_ineligible: str | None = None,
    trigger_score_scope: str | None = None,
    skip_confirm_mode: str | None = None,
    skip_confirm_max: int | None = None,
    adopt_propagate: str | None = None,
    adopt_floor_mode: str | None = None,
    adopt_margin_k: float | None = None,
    dim2_fire_floor: str | None = None,
    nrob_noisy_fire_floor: str | None = None,
    nrob_noisy_fire_floor_k: float | None = None,
    multidim_reject_consistent: str | None = None,
    multidim_reject_fallback_slack: str | None = None,
    multidim_reject_fallback_compose: str | None = None,
    compose_interior_margin: str | None = None,
    compose_aic_scale: str | None = None,
    compose_alphabet: str | None = None,
    sr_finals_window: str | None = None,
    sr_finals_closure: str | None = None,
    compose_refit_guard_b: str | None = None,
    full_grid_score_stream: str | None = None,
    full_grid_score_chunk: int | None = None,
    parity_log: str | None = None,
    compose_budget_scope_b: str | None = None,
    compose_pre_rank: str | None = None,
    compose_tiny_drop_b: str | None = None,
    compose_tiny_tau_b: float | None = None,
    compose_ratio_log_b: str | None = None,
    md_compose_min_keep: str | None = None,
    md_compose_improve_eps: float | None = None,
    compose_context_dump_b: str | None = None,
    rss_watchdog_gb: float | None = None,
    aic_expand_guard: str | None = None,
    aic_expand_cap: int | None = None,
    bound_k_b: str | None = None,
    bound_log_b: str | None = None,
    expand_scope_b: str | None = None,
    parse_fallback_b: str | None = None,
    parse_log_b: str | None = None,
    compose_consult: str | None = None,
    compose_score: str | None = None,
    compose_margin: float | None = None,
    multidim_reject_promote: str | None = None,
    multidim_reject_promote_slack: str | None = None,
    multidim_reject_skip_scope: str | None = None,
    newbest_require_finite_post: str | None = None,
    adopt_score_gate: str | None = None,
    sr_cascade_fire_relstsq_mode: str | None = None,
    fire_admit_mode: str | None = None,
    admit_margin_k: float | None = None,
    mse_ceiling_mode: str | None = None,
    rebfgs_floor_mode: str | None = None,
    gap_mode_b: str | None = None,
    allow_global_term_repeat: bool | None = None,
    global_record_reset_ratio: float | None = None,
    sr_diversity_boost_stagnation_exit_patience: int | None = None,
    sr_max_generated_len: int | None = None,
    sr_diversity_boost_initial_skeletons=None,
    sr_diversity_boost_initial_first_tokens=None,
    sr_diversity_boost_max_per_skeleton: int | None = None,
    sr_diversity_boost_score_noise_std: float | None = None,
    sr_diversity_boost_family_mode: str | None = None,
    sr_diversity_boost_seed_anywhere_ops: str | None = None,
    sr_diversity_boost_anywhere_penalty: float | None = None,
    sr_aic_rank_mode: str | None = None,
    sr_mech_cmp_holdout_frac: float | None = None,
    sr_mech_cmp_holdout_offset: int | None = None,
    sr_mech_cmp_holdout_apply: str | None = None,
    sr_mech_final_holdout_cmp: bool | None = None,
    sr_mech_cmp_holdout_margin: float | None = None,
    sr_mech_guard_scope: str | None = None,
    live_sat_anywhere_b: bool | None = None,
    sat_share_threshold: float | None = None,
    sat_anywhere_penalty: float | None = None,
    sat_scope_b: str | None = None,
    dump_decode_payload: str | None = None,
    armed_merge: str | None = None,
    sr_diversity_boost_family_ban_top_m: int | None = None,
    sr_diversity_boost_protect_mul_mode: str | None = None,
    sr_diversity_boost_candidate_census: bool | None = None,
    sr_diversity_boost_census_top_k: int | None = None,
    sr_diversity_boost_census_term_names=None,
    nrob_census_names: str | None = None,
    sr_diversity_boost_postpool_ledger: str | None = None,
    sr_census_sibling_refit: bool | None = None,
    sr_census_sibling_trigger: str | None = None,
    sr_census_refit_adopt_aic_mode: str | None = None,
    sr_prefer_census_sibling_refit: bool | None = None,
    sr_census_sibling_strip_variants: bool | None = None,
    sr_census_sibling_strip_variant_set: str | None = None,
    sr_census_sibling_strip_max_variants: int | None = None,
    sr_census_sibling_variant_ledger: bool | None = None,
    sr_census_sibling_strip_v2_precondition_mode: str | None = None,
    sr_census_sibling_strip_refit_clamp: str | None = None,
    sr_census_sibling_harvest: str | None = None,
    sr_census_sibling_harvest_descend_ops: str | None = None,
    sr_census_sibling_harvest_binary_mode: str | None = None,
    refit_prune_mode: str | None = None,
    prune_max_drops: int | None = None,
    prune_min_keep: int | None = None,
    prune_improve_eps: float | None = None,
    sr_cascade_seed_first_token_bans: bool | None = None,
    sr_beam1_diversity_boost_cascade: bool | None = None,
    sr_aic_margin: float | None = None,
    sr_cascade_early_stop_aic_floor: float | None = None,
    sr_cascade_distraction_aic_floor: float | None = None,
    sr_cascade_re_bfgs_aic_floor: float | None = None,
    sr_cascade_post_bfgs_top_k_cap: int | None = None,
    sr_cascade_post_bfgs_early_accept: bool | None = None,
    sr_cascade_min_episode_gap: int | None = None,
    sr_cascade_first_seen_fire: str | None = None,
    sr_cascade_first_seen_fire_cap: int | None = None,
    sr_cascade_mse_pick_factor: float | None = None,
    sr_cascade_mse_pick_aic_ceiling: float | None = None,
    sr_cascade_buffer_min_gap: float | None = None,
    sr_cascade_buffer_min_mode_skel_freq: float | None = None,
    sr_cascade_buffer_max_mse_cv: float | None = None,
    sr_aic_ut_quantile: float | None = None,
    sr_cascade_sample_top_k: int | None = None,
    sr_cascade_fire_diversity_boost_rounds: int | None = None,
    sr_cascade_fire_pool_target: int | None = None,
    fire_beam: int | None = None,
    fire_rng_isolate: bool = False,
    two_tier_fire: bool = False,
    t1_rounds_b: int = 1,
    t1_pool: int | None = None,
    t1_sample: int | None = None,
    escalate_margin: float = 0.0,
    sr_cascade_fire_sample_top_k: int | None = None,
    sr_cascade_fire_sample_top_k_per_payload: bool = False,
    sr_cascade_fire_family_ban_top_m: int | None = None,
    sr_cascade_fire_protect_mul_mode: str | None = None,
    sr_cascade_fire_decode_deadline_s: float | None = None,
    sr_cascade_fire_max_fires: int | None = None,
    sr_cascade_fire_gate_dedup: bool | None = None,
    sr_cascade_fire_wall_cap_s: float | None = None,
    sr_cascade_fire_confirm_halt: bool | None = None,
    sr_cascade_parity_legacy_mode: bool | None = None,
    g8cr_fire_ledger_json: str | None = None,
    fire_capture_dir: str | None = None,
    replay_points_npz: str | None = None,
    replay_bans_json: str | None = None,
    replay_bans_mode: str | None = None,
    replay_force_cascade_arm: bool = False,
    characterize_aic_inputs: str | None = None,
    entries_aic_ledger: str | None = None,
    aic_first_rerank: bool = False,
    rerank_top_k: int = 0,
    aic_source_b: str = "fresh_full_grid",
    mfh_no_worse_escape_adopt: bool | None = None,
    mfh_sparse_escape: bool | None = None,
    g8cr_fire_budget: int | None = None,
    admit_membership: str | None = None,
    membership_observe: bool | None = None,
    score_skip_threshold: float | None = None,
    score_skip_agg: str | None = "mean",
    skip_cmp_b: str | None = None,
    mfh_fire_batch_width: int | None = None,
    prelock2_capture_dir: str | None = None,
    pin_match_mode: str | None = None,
    pin_replace_any: bool | None = None,
    min_keep_b: int | None = None,
    stub_bag_attach: bool | None = None,
    stub_bag_precap: bool | None = None,
    memo_member_exempt: str | None = None,
    member_replay_cap: int | None = None,
    g8cr_fire_payload_cap: int | None = None,
    g8cr_refire_aic_floor: float | None = None,
    g8cr_refire_max_per_key: int | None = None,
    g8cr_refire_rounds: int | None = None,
    g8cr_refire_pool_target: int | None = None,
    g8cr_refire_junk_token_ban: bool | None = None,
    g8cr_refire_noise_std: float | None = None,
    g8cr_refire_global_cap: int | None = None,
    condemn_adopted_families: bool | None = None,
    condemn_top_k: int | None = None,
    condemn_cap: int | None = None,
    fire_redraw_retry_b: bool | None = None,
    fire_redraw_ladder_b=None,
    fire_redraw_max_per_fire_b: int | None = None,
    fire_redraw_run_cap_b: int | None = None,
    fire_redraw_whiff_b: str | None = None,
    fire_redraw_adopt_mode_b: str | None = None,
    fire_redraw_adopt_margin_b: float | None = None,
    noisy_redraw_adopt_floor: str | None = None,
    noisy_redraw_adopt_floor_k: float | None = None,
    final_pick_b: str | None = None,
    final_pick_margin: float | None = None,
    noisy_final_pick_trigger: str | None = None,
    noisy_wrap_atom_poly_trigger: str | None = None,
    noisy_wrap_atom_poly_degree: int | None = None,
    noisy_wrap_atom_poly_scope: str | None = None,
    noisy_reconcile_wrap_free: str | None = None,
    noisy_reconcile_wrap_free_lstsq: str | None = None,
    noisy_reconcile_wrap_free_prune: str | None = None,
    noisy_reconcile_wrap_free_prune_max_drops: int | None = None,
    noisy_reconcile_wrap_free_prune_min_keep: int | None = None,
    noisy_reconcile_wrap_free_prune_improve_eps: float | None = None,
    noisy_reconcile_wrap_free_source: str | None = None,
    noisy_reconcile_wrap_free_alphabet_clamp: str | None = None,
    sibling_seed_mode: str | None = None,
    noisy_sibling_star_seed_mode: str | None = None,
    noisy_sibling_aic_floor_mode: str | None = None,
    noisy_sibling_aic_floor_rho: float | None = None,
    seed_max_degree: int | None = None,
    seed_scope_b: str | None = None,
    sibling_stray_floor_tau: float | None = None,
    face_fit_mask_m: int | None = None,
    face_fit_trigger_tau: float | None = None,
    face_fit_estimator: str | None = None,
    noisy_refit_estimator: str | None = None,
    noisy_refit_c_mode: str | None = None,
    noisy_refit_one_basis_policy: str | None = None,
    bandproj_score_band_project: float | None = None,
    bandproj_score_band_min_kc: int | None = None,
    noisy_column_band_project: float | None = None,
    bandproj_alphabet_poly_prune_max_drops: int | None = None,
    bandproj_alphabet_poly_prune_min_keep: int | None = None,
    redraw_run_seed=None,
    first_fire_enrich: bool | None = None,
    first_fire_samples: int | None = None,
    first_fire_point_seed: int | None = None,
    fire_canonical_repin_ps: int | None = None,
    fire_repin_scope: str | None = None,
    sr_cascade_fire_residual_deflate: bool | None = None,
    sr_cascade_fire_residual_deflate_base: str | None = None,
    sr_cascade_fire_residual_deflate_max_peels: int | None = None,
    sr_cascade_resimplify_after_re_bfgs: bool | None = None,
    early_stopping_aic_only: bool | None = None,
    gt_free_b: bool | None = None,
    rl_first_pass_floor_policy: str | None = None,
    gt_free_quorum_halt: bool | None = None,
    finalize_winner_only_simplify: bool | None = None,
    finalize_winner_only_fullgrid_tree_score: bool | None = None,
    finalize_winner_rank_source: str | None = None,
    finalize_winner_rank_top_k: int | None = None,
    quorum_k: int | None = None,
    quorum_coeff_rel_tol: float | None = None,
    quorum_max_cascade_fires: int | None = None,
    independence_confirm_farm: bool | None = None,
    icf_wall_budget_s: float | None = None,
    icf_explore_frac: float | None = None,
    icf_exploit_frac: float | None = None,
    icf_farm_eligible_quality_band: str | None = None,
    icf_farm_max_attempts_per_skeleton: int | None = None,
    icf_farm_cooldown_cascade_rounds: int | None = None,
    icf_farm_global_max_schedules: int | None = None,
    icf_soft_explore_diversity: bool | None = None,
    fold_invariance_halt: bool | None = None,
    fih_n_folds: int | None = None,
    fih_coeff_spread_rel_tol: float | None = None,
    fih_fold_quality_collapse_factor: float | None = None,
    fih_micro_quorum_k: int | None = None,
    fih_ade_partner_seek_budget_max: int | None = None,
    fih_micro_quorum_coeff_rel_tol: float | None = None,
    fih_prefer_soft_diversity_boost: bool | None = None,
    fih_soft_diversity_boost_first_token_penalty: float | None = None,
    fih_rl_residual_bonus_scale: float | None = None,
    fih_rl_residual_bonus_cap: float | None = None,
    fih_fold_split_seed: int | None = None,
    fih_sufficiency_probe_enabled: bool | None = None,
    fih_sufficiency_probe_rel_improvement: float | None = None,
    fih_sufficiency_probe_max_terms: int | None = None,
    fih_sufficiency_probe_min_fold_hits: int | None = None,
    fih_allow_fold_like_micro_quorum: bool | None = None,
    fih_library_ceiling_enabled: bool | None = None,
    fih_library_ceiling_mse_slack: float | None = None,
    fih_residual_orthogonality_enabled: bool | None = None,
    fih_residual_orthogonality_n_perm: int | None = None,
    fih_residual_orthogonality_block_size: int | None = None,
    fih_residual_orthogonality_alpha: float | None = None,
    fih_shadow_guidance_enabled: bool | None = None,
    fih_shadow_support_coeff_threshold: float | None = None,
    fih_shadow_support_top_k: int | None = None,
    fih_shadow_rl_credit_zero_overlap_penalty: float | None = None,
    fih_shadow_rl_credit_overlap_bonus: float | None = None,
    fih_shadow_sr_downweight_factor: float | None = None,
    fih_shadow_diversity_boost_pushes_cap_per_round: int | None = None,
    necessity_jackknife_halt: bool | None = None,
    njh_n_blocks: int | None = None,
    njh_necessity_rel_margin: float | None = None,
    njh_sufficiency_rel_tol: float | None = None,
    njh_coeff_spread_rel_tol: float | None = None,
    njh_min_witnesses: int | None = None,
    njh_block_split_seed: int | None = None,
    refit_agreement_halt: bool | None = None,
    rah_max_sr_retries: int | None = None,
    rah_agree_k: int | None = None,
    rah_coeff_rel_tol: float | None = None,
    rah_fire_aic_rel_tol: float | None = None,
    rah_min_agree_terms: int | None = None,
    rah_agree_aic_rel_tol: float | None = None,
    rah_max_skel_chars: int | None = None,
    rah_nonlinear_requires_field: bool | None = None,
    cra_enabled: bool | None = None,
    cra_max_rounds: int | None = None,
    cra_agree_k: int | None = None,
    cra_coeff_rel_tol: float | None = None,
    cra_aic_rel_tol: float | None = None,
    cra_ban_top_m: int | None = None,
    cra_ban_cap_total: int | None = None,
    cra_first_token_penalty: float | None = None,
    cra_min_agree_terms: int | None = None,
    cra_accept_aic_rel_margin: float | None = None,
    cra_accept_aic_ceiling: float | None = None,
    cra_min_agree_pairs: int | None = None,
    cra_accept_min_round: int | None = None,
    cra_require_perturbed_pair: bool | None = None,
    cra_accept_rel_resid_max: float | None = None,
    cra_ban_ops_anywhere: bool | None = None,
    cra_anywhere_ban_cap: int | None = None,
    cra_anywhere_penalty: float | None = None,
    cra_decode_jitter_std: float | None = None,
    cra_proactive_anywhere: bool | None = None,
    cra_proactive_anywhere_scope: str | None = None,
    cra_proactive_anywhere_penalty: float | None = None,
    cra_sr_beam_size: int | None = None,
    cra_sr_diversity_boost_pool_target: int | None = None,
    support_coeff_agreement_halt: bool | None = None,
    scah_max_sr_retries: int | None = None,
    scah_agree_k: int | None = None,
    scah_coeff_rel_tol: float | None = None,
    scah_fire_aic_rel_tol: float | None = None,
    scah_min_agree_terms: int | None = None,
    scah_support_coeff_atol: float | None = None,
    scah_dominance_rel_margin: float | None = None,
    scah_holdout_frac: float | None = None,
    scah_retry_seed_stride: int | None = None,
    free_form_equivalence_halt: bool | None = None,
    ffeh_holdout_frac: float | None = None,
    ffeh_rel_resid_tol: float | None = None,
    ffeh_split_stability_rel_tol: float | None = None,
    ffeh_outcome_resid_rel_tol: float | None = None,
    ffeh_lsq_demote_ratio: float | None = None,
    ffeh_agree_k: int | None = None,
    ffeh_max_diversify_retries: int | None = None,
    ffeh_global_max_diversify_schedules: int | None = None,
    ffeh_max_eval_points: int | None = None,
    ffeh_min_eval_points: int | None = None,
    ffeh_retry_seed_stride: int | None = None,
    ffeh_fire_aic_rel_tol: float | None = None,
    margin_frontier_halt: bool | None = None,
    mfh_margin: float | None = None,
    mfh_consecutive_n: int | None = None,
    mfh_top_k: int | None = None,
    mfh_distinct_corr: float | None = None,
    mfh_ablation_min_degrade: float | None = None,
    mfh_ablation_max_ops: int | None = None,
    mfh_holdout_frac: float | None = None,
    mfh_max_diversify_retries: int | None = None,
    mfh_global_max_diversify_schedules: int | None = None,
    mfh_retry_seed_stride: int | None = None,
    mfh_fire_aic_rel_tol: float | None = None,
    mfh_min_eval_points: int | None = None,
    mfh_max_eval_points: int | None = None,
    mfh_sparse_aic_slack: float | None = None,
    mfh_sparse_evict_extra: int | None = None,
    mfh_wall_budget_s: float | None = None,
    mfh_residual_deflation_max: int | None = None,
    mfh_wall_first_fire_frac: float | None = None,
    mfh_wall_force_halt_frac: float | None = None,
    mfh_predecode_ewma_alpha: float | None = None,
    mfh_predecode_min_beam: int | None = None,
    mfh_predecode_min_sample_top_k: int | None = None,
    mfh_predecode_min_diversity_boost_rounds: int | None = None,
    mfh_predecode_enable_early_exit: bool | None = None,
    mfh_predecode_safety_frac: float | None = None,
    mfh_deflation_dup_corr: float | None = None,
    mfh_deflation_force_keep: bool | None = None,
    mfh_deflation_base_diversity_boost: bool | None = None,
    mfh_deflation_peer_cascade: bool | None = None,
    mfh_deflation_peer_max_rounds: int | None = None,
    mfh_residual_dominance_halt: bool | None = None,
    mfh_rd_rel_thresh: float | None = None,
    mfh_rd_peer_margin: float | None = None,
    mfh_rd_mdl_stable_k: int | None = None,
    mfh_rd_mdl_lambda: float | None = None,
    mfh_rd_soft_wall_relax_k: bool | None = None,
    mfh_rd_soft_wall_relax_margin: bool | None = None,
    mfh_rd_soft_wall_relax_thresh: bool | None = None,
    mfh_diversity_boost_diet: bool | None = None,
    mfh_diversity_boost_max_insert_per_iter: int | None = None,
    mfh_diversity_boost_max_total: int | None = None,
    mfh_sterile_cooldown_fires: int | None = None,
    mfh_sterile_penalty: float | None = None,
    mfh_sterile_max_entries: int | None = None,
    mfh_multi_anchor_beam: bool | None = None,
    mfh_beam_k: int | None = None,
    mfh_beam_max_k: int | None = None,
    mfh_joint_refit: bool | None = None,
    mfh_pending_deadline_attempts: int | None = None,
    mfh_pending_deadline_wall_frac: float | None = None,
    mfh_candidate_bus: bool | None = None,
    mfh_bus_dedupe: bool | None = None,
    mfh_bus_diversity_boost_at_boundary: bool | None = None,
    mfh_bus_rl_only: bool | None = None,
    mfh_rl_context: bool | None = None,
    mfh_arb_pool_demoted_quarantine_N: int | None = None,
    mfh_scheduled_arb: bool | None = None,
    mfh_scheduled_arb_every_ingests: int | None = None,
    mfh_scheduled_arb_wall_frac: float | None = None,
    mfh_rl_term_prior: bool | None = None,
    mfh_rl_term_prior_lo: float | None = None,
    mfh_rl_term_prior_hi: float | None = None,
    mfh_ablation_demote_n: int | None = None,
    mfh_ablation_demote_max_per_run: int | None = None,
    mfh_offdist_gate: bool | None = None,
    mfh_offdist_frac: float | None = None,
    mfh_offdist_axis: str | None = None,
    mfh_offdist_degrade_max: float | None = None,
    mfh_offdist_abs_slack: float | None = None,
    mfh_offdist_max_refusals: int | None = None,
    mfh_symmetry_gate: bool | None = None,
    mfh_symmetry_axes: str | None = None,
    mfh_symmetry_shift_frac: float | None = None,
    mfh_symmetry_degrade_max: float | None = None,
    mfh_symmetry_abs_slack: float | None = None,
    mfh_symmetry_max_refusals: int | None = None,
    mfh_loto_gate: bool | None = None,
    mfh_loto_min_degrade: float | None = None,
    mfh_loto_max_drops: int | None = None,
    mfh_loto_reemerge_corr: float | None = None,
    mfh_loto_max_decodes: int | None = None,
    mfh_loto_diversity_boost_cap: int | None = None,
    mfh_loto_diversity_boost_decay: float | None = None,
    mfh_loto_diversity_boost_penalty: float | None = None,
    mfh_loto_stall_ticks: int | None = None,
    mfh_loto_confirm_on_no_prune: bool | None = None,
    mfh_loto_max_refusals: int | None = None,
    mfh_loto_soft_wall_frac: float | None = None,
    mfh_confirm_backend: str | None = None,
    mfh_wf_num_testfns: int | None = None,
    mfh_wf_tourney_margin: float | None = None,
    mfh_wf_stability_resamples: int | None = None,
    mfh_wf_coeff_stability_tol: float | None = None,
    mfh_diversity_boost_ladder: bool | None = None,
    mfh_ladder_max_rungs: int | None = None,
    mfh_ladder_ban_top_m: int | None = None,
    mfh_ladder_ban_cap_total: int | None = None,
    mfh_ladder_rung_diversity_boost_rounds: str | None = None,
    mfh_ladder_ban_fam_top_m: int | None = None,
    mfh_ladder_fam_ban_cap: int | None = None,
    mfh_ladder_min_rungs_before_exit: int | None = None,
    mfh_ladder_rounds_cap: int | None = None,
    mfh_ladder_seed_first_tokens: bool | None = None,
    mfh_ladder_rl_malus: bool | None = None,
    mfh_ladder_growth_escalation: bool | None = None,
    mfh_sample_portfolio: bool | None = None,
    mfh_portfolio_draws: int | None = None,
    mfh_portfolio_seed_substride: int | None = None,
    mfh_portfolio_cheap_beam: int | None = None,
    mfh_portfolio_cheap_sample_top_k: int | None = None,
    mfh_portfolio_min_draws: int | None = None,
    mfh_identity_spread: bool | None = None,
    mfh_id_spread_strata: int | None = None,
    mfh_id_spread_xrefit: bool | None = None,
    mfh_id_spread_xrefit_tol: float | None = None,
    mfh_id_spread_xrefit_max_defers: int | None = None,
    mfh_subset_descent: bool | None = None,
    mfh_sd_top_k: int | None = None,
    mfh_sd_rung_wall_frac: float | None = None,
    mfh_sd_include_full_superset: bool | None = None,
    mfh_sd_pruner: str | None = None,
    mfh_head_quota: int | None = None,
    mfh_head_quota_heads: str | None = None,
    mfh_diversify_ban_top_m_schedule: str | None = None,
    mfh_sd_phase_b: bool | None = None,
    mfh_sd_diversity_boost_rounds_cap: int | None = None,
    mfh_sd_early_exit_on_confirm: bool | None = None,
    mfh_sd_micro_decode: bool | None = None,
    mfh_sd_micro_max_calls: int | None = None,
    mfh_sd_micro_call_rounds: int | None = None,
    mfh_sd_micro_call_est_s: float | None = None,
    mfh_sd_micro_safety_frac: float | None = None,
    mfh_sd_micro_beam_size: int | None = None,
    mfh_sd_micro_pool_target: int | None = None,
    mfh_view_portfolio: bool | None = None,
    mfh_vp_views: int | None = None,
    mfh_vp_micro_beam: int | None = None,
    mfh_vp_micro_pool: int | None = None,
    mfh_vp_micro_rounds: int | None = None,
    mfh_vp_sterile_min_distinct: int | None = None,
    mfh_vp_temp_ladder: str | None = None,
    mfh_vp_temp_max_rungs: int | None = None,
    mfh_vp_refit_pool: bool | None = None,
    mfh_vp_motif_cap: int | None = None,
    mfh_vp_motif_decay_fires: int | None = None,
    mfh_residual_peel: bool | None = None,
    mfh_rp_bags: int | None = None,
    mfh_rp_trunc_rel: float | None = None,
    mfh_rp_accept_floor: float | None = None,
    mfh_rp_max_stages: int | None = None,
    mfh_rp_improve_min: float | None = None,
    mfh_rp_motif_cap: int | None = None,
    mfh_noref_refit_top_k: int | None = None,
    mfh_noref_refit_order: str | None = None,
    mfh_skelarch: bool | None = None,
    mfh_skelarch_cap: int | None = None,
    mfh_skelarch_refit_top_k: int | None = None,
    mfh_skelarch_order: str | None = None,
    mfh_skelarch_max_halt_defers: int | None = None,
    greedy_only_decode: bool | None = None,
    target_time_derivative: str | None = None,
    reuse_warmup_checkpoint: bool | None = None,
    rl_state_exempt_order: str | None = None,
    rl_coord_mode: str | None = None,
    rl_min_terms_nstate: int | None = None,
    freq_dc_anchor_weight: float | None = None,
    use_clean_data: bool | None = None,
    noise_level: float | None = None,
    noisy_loss_profile: str | None = None,
    freq_hf_spectral_weight: float | None = None,
    freq_hf_deriv_hf_weight: float | None = None,
    freq_hf_deriv_hf_terms=None,
    freq_hf_cutoff_ratio: float | None = None,
    freq_lowfit_axes: str | None = None,
    freq_hf_full_every_n: int | None = None,
    freq_hf_full_every_n_ref_bs: int | None = None,
    freq_hf_full_cadence_scope: str | None = None,
    freq_hf_full_spectral_weight_scope: str | None = None,
    freq_hf_full_spectral_weight_mult: float | None = None,
    freq_hf_full_t_chunk: int | None = None,
    freq_hf_full_t_subset: int | None = None,
    freq_hf_norm_scale: str | None = None,
    freq_hf_full_fade: str | None = None,
    freq_hf_full_fade_warmup_frac: float | None = None,
    freq_hf_cutoff_mode: str | None = None,
    freq_hf_floor_k: float | None = None,
    freq_hf_cutoff_source: str | None = None,
    freq_hf_edge_margin: float | None = None,
    freq_dcfair_mode: str | None = None,
    freq_wiener_p: float | None = None,
    freq_wiener_c: float | None = None,
    freq_wiener_q: float | None = None,
    freq_wiener_floor_source: str | None = None,
    freq_wiener_psd: str | None = None,
    freq_erradapt_floor: str | None = None,
    freq_erradapt_wmax: float | None = None,
    freq_erradapt_gamma: float | None = None,
    freq_erradapt_renorm: str | None = None,
    freq_patch_vectorize_columns: bool = False,
    freq_patch_vectorize_2d: bool = False,
    log_every_n_epochs_b: int | None = None,
    freq_deriv_lowband_weight: float | None = None,
    freq_deriv_lowband_t_chunk: int | None = None,
    freq_deriv_lowband_cutoff_ratio: float | None = None,
    freq_deriv_lowband_terms=None,
    noisy_denoise_norm_strategy: str | None = None,
    noisy_coord_freq_dual_channel: bool = False,
    noisy_denoise_norm_auto_ratio: float | None = None,
    noisy_denoise_lr_schedule=None,
    noisy_denoise_epochs: int | None = None,
    noisy_denoise_batch_size: int | None = None,
    noisy_denoise_batch_trigger: str | None = None,
    noisy_denoise_batch_tau: float | None = None,
    noisy_denoise_fast_loader: bool = False,
    noisy_denoise_fast_loader_scope: str | None = None,
    noisy_denoise_hidden_dim: int | None = None,
) -> dict:
    import reinsympde.term_selection as _tsn
    from reinsympde.term_selection import (
        arm_rl_phase_stamps,
        disarm_rl_phase_stamps,
        validate_expression_coefficients,
        validate_expression_terms,
    )

    arm_rl_phase_stamps(None)
    try:
            discovery_kwargs = build_discovery_kwargs(
                quiet=quiet,
                grid_index_mode=grid_index_mode,
                bfgs_refinement_mode=bfgs_refinement_mode,
                use_full_grid_sampling=use_full_grid_sampling,
                num_point_samples=num_point_samples,
                episode_sample_size=episode_sample_size,
                n_episodes=n_episodes,
                sr_beam_type=sr_beam_type,
                sr_beam_size=sr_beam_size,
                sr_beam_temperature=sr_beam_temperature,
                sr_num_beam_groups=sr_num_beam_groups,
                sr_diversity_penalty=sr_diversity_penalty,
                sr_skeleton_oversample=sr_skeleton_oversample,
                sr_max_per_skeleton=sr_max_per_skeleton,
                sr_diversity_boost_rounds=sr_diversity_boost_rounds,
                sr_diversity_boost_first_token_penalty=sr_diversity_boost_first_token_penalty,
                sr_diversity_boost_pool_target=sr_diversity_boost_pool_target,
                sr_prephase_diversity_boost_rounds=sr_prephase_diversity_boost_rounds,
                sr_prephase_timeout_s=sr_prephase_timeout_s,
                sr_prephase_pool_target=sr_prephase_pool_target,
                sr_prephase_beam_size=sr_prephase_beam_size,
                rl_proxy_reward_topk=rl_proxy_reward_topk,
                rl_prephase_datasets_per_seq=rl_prephase_datasets_per_seq,
                rl_proxy_reward_mode=rl_proxy_reward_mode,
                floor_halt_every_iter=floor_halt_every_iter,
                rl_sr_memo=bool(rl_sr_memo) if rl_sr_memo is not None else False,
                emit_nosr_timing=(
                    bool(emit_nosr_timing)
                    if emit_nosr_timing is not None
                    else False
                ),
                outside_wall_subattr_b=(
                    bool(outside_wall_subattr_b)
                    if outside_wall_subattr_b is not None
                    else False
                ),
                iter_ledger_b=(
                    bool(iter_ledger_b)
                    if iter_ledger_b is not None
                    else False
                ),
                promise_skip_fallthrough=(
                    bool(promise_skip_fallthrough)
                    if promise_skip_fallthrough is not None
                    else False
                ),
                promise_skip_fallthrough_scope=(
                    str(promise_skip_fallthrough_scope)
                    if promise_skip_fallthrough_scope is not None
                    else "tail_only"
                ),
                dspseq_member_exempt=(
                    bool(dspseq_member_exempt)
                    if dspseq_member_exempt is not None
                    else False
                ),
                dspseq_rank_mode=(
                    str(dspseq_rank_mode)
                    if dspseq_rank_mode is not None
                    else "first_idx"
                ),
                dspseq_rank_dump=(
                    str(dspseq_rank_dump)
                    if dspseq_rank_dump is not None
                    else None
                ),
                fire_slot_ledger=(
                    str(fire_slot_ledger)
                    if fire_slot_ledger is not None
                    else None
                ),
                fire_slot_carryover=bool(fire_slot_carryover),
                carryover_cap=(
                    int(carryover_cap)
                    if carryover_cap is not None
                    else None
                ),
                carryover_age=(
                    int(carryover_age)
                    if carryover_age is not None
                    else None
                ),
                retain_mode=(
                    str(retain_mode)
                    if retain_mode is not None
                    else None
                ),
                slot_top_k_b=(
                    int(slot_top_k_b)
                    if slot_top_k_b is not None
                    else None
                ),
                fire_slot_sort_mode=(
                    str(fire_slot_sort_mode)
                    if fire_slot_sort_mode is not None
                    else None
                ),
                fire_slot_sort_lam=(
                    float(fire_slot_sort_lam)
                    if fire_slot_sort_lam is not None
                    else None
                ),
                fire_slot_sort_eps=(
                    float(fire_slot_sort_eps)
                    if fire_slot_sort_eps is not None
                    else None
                ),
                preaic_provenance=(
                    str(preaic_provenance)
                    if preaic_provenance is not None
                    else None
                ),
                fire_refine_top_k=(
                    int(fire_refine_top_k)
                    if fire_refine_top_k is not None
                    else None
                ),
                episode_bfgs_refine_top_k=(
                    int(episode_bfgs_refine_top_k)
                    if episode_bfgs_refine_top_k is not None
                    else None
                ),
                fire_subowner_observe=(
                    bool(fire_subowner_observe)
                    if fire_subowner_observe
                    else None
                ),
                fire_subowner_ledger=(
                    str(fire_subowner_ledger)
                    if fire_subowner_ledger is not None
                    else None
                ),
                adopt_autopsy_json=(
                    str(adopt_autopsy_json)
                    if adopt_autopsy_json is not None
                    else None
                ),
                simplify_abs_floor_mode=(
                    str(simplify_abs_floor_mode)
                    if simplify_abs_floor_mode is not None
                    else None
                ),
                simplify_abs_ystd_k=(
                    float(simplify_abs_ystd_k)
                    if simplify_abs_ystd_k is not None
                    else None
                ),
                aic_floor_mode=(
                    str(aic_floor_mode)
                    if aic_floor_mode is not None
                    else None
                ),
                floor_margin_k=(
                    float(floor_margin_k)
                    if floor_margin_k is not None
                    else None
                ),
                skip_mode_b=(
                    str(skip_mode_b) if skip_mode_b is not None else None
                ),
                band_mode_b=(
                    str(band_mode_b) if band_mode_b is not None else None
                ),
                band_widen=(
                    float(band_widen) if band_widen is not None else None
                ),
                band_hi_mode=(
                    str(band_hi_mode)
                    if band_hi_mode is not None
                    else None
                ),
                null_margin=(
                    float(null_margin)
                    if null_margin is not None
                    else None
                ),
                fire_band_score=(
                    str(fire_band_score)
                    if fire_band_score is not None
                    else None
                ),
                prefire_lstsq_trigger=(
                    str(prefire_lstsq_trigger)
                    if prefire_lstsq_trigger is not None
                    else None
                ),
                lstsq_support=(
                    str(lstsq_support)
                    if lstsq_support is not None
                    else None
                ),
                prefire_composed_trigger=(
                    str(prefire_composed_trigger)
                    if prefire_composed_trigger is not None
                    else None
                ),
                atom_source_b=(
                    str(atom_source_b)
                    if atom_source_b is not None
                    else None
                ),
                carry_expr_b=(
                    str(carry_expr_b)
                    if carry_expr_b is not None
                    else None
                ),
                nrob_carry_band=(
                    str(nrob_carry_band) if nrob_carry_band is not None else None
                ),
                nrob_carry_band_w_lo=(
                    float(nrob_carry_band_w_lo)
                    if nrob_carry_band_w_lo is not None
                    else None
                ),
                nrob_carry_band_w_hi=(
                    float(nrob_carry_band_w_hi)
                    if nrob_carry_band_w_hi is not None
                    else None
                ),
                nrob_carry_band_q=(
                    float(nrob_carry_band_q)
                    if nrob_carry_band_q is not None
                    else None
                ),
                nrob_carry_band_final=(
                    str(nrob_carry_band_final)
                    if nrob_carry_band_final is not None
                    else None
                ),
                nrob_carry_band_final_pool=(
                    str(nrob_carry_band_final_pool)
                    if nrob_carry_band_final_pool is not None
                    else None
                ),
                nrob_carry_band_final_rule=(
                    str(nrob_carry_band_final_rule)
                    if nrob_carry_band_final_rule is not None
                    else None
                ),
                nrob_carry_seed=(
                    str(nrob_carry_seed) if nrob_carry_seed is not None else None
                ),
                nrob_carry_sr_window=(
                    str(nrob_carry_sr_window)
                    if nrob_carry_sr_window is not None
                    else None
                ),
                nrob_carry_sr_closure=(
                    str(nrob_carry_sr_closure)
                    if nrob_carry_sr_closure is not None
                    else None
                ),
                nrob_carry_sr_nonpoly=(
                    str(nrob_carry_sr_nonpoly)
                    if nrob_carry_sr_nonpoly is not None
                    else None
                ),
                nrob_carry_sr_guard=(
                    str(nrob_carry_sr_guard)
                    if nrob_carry_sr_guard is not None
                    else None
                ),
                nrob_sr_core_credit=(
                    str(nrob_sr_core_credit)
                    if nrob_sr_core_credit is not None
                    else None
                ),
                nrob_sr_emit_route=(
                    str(nrob_sr_emit_route)
                    if nrob_sr_emit_route is not None
                    else None
                ),
                nrob_noisy_residual_product_notes=(
                    str(nrob_noisy_residual_product_notes)
                    if nrob_noisy_residual_product_notes is not None
                    else None
                ),
                nrob_noisy_hf_sr_residual_score=(
                    str(nrob_noisy_hf_sr_residual_score)
                    if nrob_noisy_hf_sr_residual_score is not None
                    else None
                ),
                nrob_noisy_hf_sibling_divisor_closure=(
                    str(nrob_noisy_hf_sibling_divisor_closure)
                    if nrob_noisy_hf_sibling_divisor_closure is not None
                    else None
                ),
                nrob_noisy_sr_seed_divisor_closure=(
                    str(nrob_noisy_sr_seed_divisor_closure)
                    if nrob_noisy_sr_seed_divisor_closure is not None
                    else None
                ),
                nrob_noisy_sr_seed_divisor_scope=(
                    str(nrob_noisy_sr_seed_divisor_scope)
                    if nrob_noisy_sr_seed_divisor_scope is not None
                    else None
                ),
                nrob_noisy_hf_sibling_breadth=(
                    str(nrob_noisy_hf_sibling_breadth)
                    if nrob_noisy_hf_sibling_breadth is not None
                    else None
                ),
                nrob_noisy_hf_sibling_gate_ref=(
                    str(nrob_noisy_hf_sibling_gate_ref)
                    if nrob_noisy_hf_sibling_gate_ref is not None
                    else None
                ),
                nrob_noisy_hf_pool_gap_relax=(
                    str(nrob_noisy_hf_pool_gap_relax)
                    if nrob_noisy_hf_pool_gap_relax is not None
                    else None
                ),
                nrob_noisy_hf_sr_coord_suppress=(
                    str(nrob_noisy_hf_sr_coord_suppress)
                    if nrob_noisy_hf_sr_coord_suppress is not None
                    else None
                ),
                nrob_noisy_hf_mse_ceiling=(
                    str(nrob_noisy_hf_mse_ceiling)
                    if nrob_noisy_hf_mse_ceiling is not None
                    else None
                ),
        nrob_noisy_hf_sr_mul_mutation_bias=(
            str(nrob_noisy_hf_sr_mul_mutation_bias)
            if nrob_noisy_hf_sr_mul_mutation_bias is not None
            else None
        ),
                nrob_noisy_hf_sr_search_volume=(
                    str(nrob_noisy_hf_sr_search_volume)
                    if nrob_noisy_hf_sr_search_volume is not None
                    else None
                ),                nrob_noisy_hf_sr_denoise_column_cleanup=(
                    str(nrob_noisy_hf_sr_denoise_column_cleanup)
                    if nrob_noisy_hf_sr_denoise_column_cleanup is not None
                    else None
                ),                nrob_noisy_hf_sr_decode_temperature=(
                    str(nrob_noisy_hf_sr_decode_temperature)
                    if nrob_noisy_hf_sr_decode_temperature is not None
                    else None
                ),        nrob_noisy_hf_sr_uhat_denoise_refine=(
            str(nrob_noisy_hf_sr_uhat_denoise_refine)
            if nrob_noisy_hf_sr_uhat_denoise_refine is not None
            else None
        ),        nrob_denoiser_cache_isolate=(
            str(nrob_denoiser_cache_isolate)
            if nrob_denoiser_cache_isolate is not None
            else None
        ),        nrob_uhat_refine_wrap_gate=(
            str(nrob_uhat_refine_wrap_gate)
            if nrob_uhat_refine_wrap_gate is not None
            else None
        ),        nrob_uhat_refine_wrap_z_tau=(
            float(nrob_uhat_refine_wrap_z_tau)
            if nrob_uhat_refine_wrap_z_tau is not None
            else None
        ),        nrob_uhat_refine_wrap_r_tau=(
            float(nrob_uhat_refine_wrap_r_tau)
            if nrob_uhat_refine_wrap_r_tau is not None
            else None
        ),        nrob_uhat_refine_wrap_field=(
            str(nrob_uhat_refine_wrap_field)
            if nrob_uhat_refine_wrap_field is not None
            else None
        ),        nrob_uhat_refine_wrap_skip=(
            str(nrob_uhat_refine_wrap_skip)
            if nrob_uhat_refine_wrap_skip is not None
            else None
        ),        nrob_uhat_refine_surface=(
            str(nrob_uhat_refine_surface)
            if nrob_uhat_refine_surface is not None
            else None
        ),        nrob_n2_pad_follow_wrap=(
            str(nrob_n2_pad_follow_wrap)
            if nrob_n2_pad_follow_wrap is not None
            else None
        ),        nrob_n2_pad_width_frac=(
            float(nrob_n2_pad_width_frac)
            if nrob_n2_pad_width_frac is not None
            else None
        ),        nrob_n2_spec_admit=(
            str(nrob_n2_spec_admit)
            if nrob_n2_spec_admit is not None
            else None
        ),        nrob_n2_spec_admit_z=(
            float(nrob_n2_spec_admit_z)
            if nrob_n2_spec_admit_z is not None
            else None
        ),        nrob_uhat_refine_hf_guard_rho=(
            float(nrob_uhat_refine_hf_guard_rho)
            if nrob_uhat_refine_hf_guard_rho is not None
            else None
        ),        nrob_uhat_refine_hf_guard_fallback=(
            str(nrob_uhat_refine_hf_guard_fallback)
            if nrob_uhat_refine_hf_guard_fallback is not None
            else None
        ),        nrob_noisy_hf_sr_residual_guided_select=(
            str(nrob_noisy_hf_sr_residual_guided_select)
            if nrob_noisy_hf_sr_residual_guided_select is not None
            else None
        ),        nrob_band_final_resid_weight=(
            str(nrob_band_final_resid_weight)
            if nrob_band_final_resid_weight is not None
            else None
        ),nrob_noisy_hf_sr_residual_dual_hypothesis_protect=(
            str(nrob_noisy_hf_sr_residual_dual_hypothesis_protect)
            if nrob_noisy_hf_sr_residual_dual_hypothesis_protect is not None
            else None
        ),nrob_noisy_hf_sr_dual_hyp_atoms_pick_pressure=(
            str(nrob_noisy_hf_sr_dual_hyp_atoms_pick_pressure)
            if nrob_noisy_hf_sr_dual_hyp_atoms_pick_pressure is not None
            else None
        ),nrob_dual_hyp_atoms_prepick_protect=(
            str(nrob_dual_hyp_atoms_prepick_protect)
            if nrob_dual_hyp_atoms_prepick_protect is not None
            else None
        ),nrob_dual_hyp_same_scorer=(
            str(nrob_dual_hyp_same_scorer)
            if nrob_dual_hyp_same_scorer is not None
            else None
        ),nrob_noisy_hf_sr_dual_hyp_winner_apply_commit=(
            str(nrob_noisy_hf_sr_dual_hyp_winner_apply_commit)
            if nrob_noisy_hf_sr_dual_hyp_winner_apply_commit is not None
            else None
        ),nrob_noisy_hf_sr_eiv_uhat_target_aic_pick=(
            str(nrob_noisy_hf_sr_eiv_uhat_target_aic_pick)
            if nrob_noisy_hf_sr_eiv_uhat_target_aic_pick is not None
            else None
        ),nrob_noisy_hf_sr_committed_atoms_hygiene=(
            str(nrob_noisy_hf_sr_committed_atoms_hygiene)
            if nrob_noisy_hf_sr_committed_atoms_hygiene is not None
            else None
        ),nrob_noisy_hf_sr_eiv_lambda_unit_scale_pick=(
            str(nrob_noisy_hf_sr_eiv_lambda_unit_scale_pick)
            if nrob_noisy_hf_sr_eiv_lambda_unit_scale_pick is not None
            else None
        ),nrob_noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene=(
            str(nrob_noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene)
            if nrob_noisy_hf_sr_eiv_lambda_unit_scale_co_hygiene is not None
            else None
        ),nrob_noisy_hf_sr_organic_product_ledger_merge=(
            str(nrob_noisy_hf_sr_organic_product_ledger_merge)
            if nrob_noisy_hf_sr_organic_product_ledger_merge is not None
            else None
        ),nrob_noisy_hf_sr_clear_product_prefer_state_order1=(
            str(nrob_noisy_hf_sr_clear_product_prefer_state_order1)
            if nrob_noisy_hf_sr_clear_product_prefer_state_order1 is not None
            else None
        ),nrob_noisy_hf_sr_product_protect_residual_clear_order2_coprod=(
            str(nrob_noisy_hf_sr_product_protect_residual_clear_order2_coprod)
            if nrob_noisy_hf_sr_product_protect_residual_clear_order2_coprod is not None
            else None
        ),nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic=(
            str(nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic)
            if nrob_noisy_hf_sr_post_unit_scale_beta_recover_aic is not None
            else None
        ),nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit=(
            str(nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit)
            if nrob_noisy_hf_sr_post_product_recover_order2_column_whiten_refit is not None
            else None
        ),nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer=(
            str(nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer)
            if nrob_noisy_hf_sr_post_product_order2_whiten_adopt_freeze_prefer is not None
            else None
        ),nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer=(
            str(nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer)
            if nrob_noisy_hf_sr_post_product_order2_whiten_aic_rank_no_freeze_prefer is not None
            else None
        ),nrob_noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic=(
            str(nrob_noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic)
            if nrob_noisy_hf_sr_post_product_order2_whiten_order2_rank_soft_aic is not None
            else None
        ),nrob_noisy_hf_sr_multiterm_emitted_offer=(
                    str(nrob_noisy_hf_sr_multiterm_emitted_offer)
                    if nrob_noisy_hf_sr_multiterm_emitted_offer is not None
                    else None
                ),
                nrob_multiterm_compete_tie=(
                    str(nrob_multiterm_compete_tie)
                    if nrob_multiterm_compete_tie is not None
                    else None
                ),
                nrob_multiterm_oob_gate=(
                    str(nrob_multiterm_oob_gate)
                    if nrob_multiterm_oob_gate is not None
                    else None
                ),
                nrob_noisy_hf_sr_clear_product_prune_protect=(
                    str(nrob_noisy_hf_sr_clear_product_prune_protect)
                    if nrob_noisy_hf_sr_clear_product_prune_protect is not None
                    else None
                ),
                nrob_noisy_hf_sr_force_drop_nonprotected_clear_products=(
                    str(nrob_noisy_hf_sr_force_drop_nonprotected_clear_products)
                    if nrob_noisy_hf_sr_force_drop_nonprotected_clear_products is not None
                    else None
                ),
                nrob_noisy_hf_sr_force_drop_nonprotected_clear_atoms=(
                    str(nrob_noisy_hf_sr_force_drop_nonprotected_clear_atoms)
                    if nrob_noisy_hf_sr_force_drop_nonprotected_clear_atoms is not None
                    else None
                ),
                nrob_noisy_hf_sr_post_drop_fullgrid_relstsq=(

                    str(nrob_noisy_hf_sr_post_drop_fullgrid_relstsq)

                    if nrob_noisy_hf_sr_post_drop_fullgrid_relstsq is not None

                    else None

                ),

                nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq=(

                    str(nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq)

                    if nrob_noisy_hf_sr_post_drop_resid_gtls_relstsq is not None

                    else None

                ),
                nrob_compose_band_stash=(
                    str(nrob_compose_band_stash)
                    if nrob_compose_band_stash is not None
                    else None
                ),
                nrob_carry_md_reject=(
                    str(nrob_carry_md_reject)
                    if nrob_carry_md_reject is not None
                    else None
                ),
                nrob_full_grid_estimator_stamp=(
                    str(nrob_full_grid_estimator_stamp)
                    if nrob_full_grid_estimator_stamp is not None
                    else None
                ),
                nrob_full_grid_lowpass_stamp=(
                    str(nrob_full_grid_lowpass_stamp)
                    if nrob_full_grid_lowpass_stamp is not None
                    else None
                ),
                nrob_noisy_sr_refit_min_keep_1=(
                    str(nrob_noisy_sr_refit_min_keep_1)
                    if nrob_noisy_sr_refit_min_keep_1 is not None
                    else None
                ),
                nrob_noisy_sr_refit_min_keep_floor=(
                    str(nrob_noisy_sr_refit_min_keep_floor)
                    if nrob_noisy_sr_refit_min_keep_floor is not None
                    else None
                ),
                nrob_noisy_sr_final_c_mode=(
                    str(nrob_noisy_sr_final_c_mode)
                    if nrob_noisy_sr_final_c_mode is not None
                    else None
                ),
                nrob_noisy_field_gates=(
                    str(nrob_noisy_field_gates)
                    if nrob_noisy_field_gates is not None
                    else None
                ),
                nrob_noisy_sr_refit_floor_rmin=(
                    float(nrob_noisy_sr_refit_floor_rmin)
                    if nrob_noisy_sr_refit_floor_rmin is not None
                    else None
                ),
                nrob_noisy_carry_relabel_ineligible=(
                    str(nrob_noisy_carry_relabel_ineligible)
                    if nrob_noisy_carry_relabel_ineligible is not None
                    else None
                ),
                trigger_score_scope=(
                    str(trigger_score_scope)
                    if trigger_score_scope is not None
                    else None
                ),
                skip_confirm_mode=(
                    str(skip_confirm_mode)
                    if skip_confirm_mode is not None
                    else None
                ),
                skip_confirm_max=(
                    int(skip_confirm_max)
                    if skip_confirm_max is not None
                    else None
                ),
                adopt_propagate=(
                    str(adopt_propagate)
                    if adopt_propagate is not None
                    else None
                ),
                adopt_score_gate=(
                    str(adopt_score_gate)
                    if adopt_score_gate is not None
                    else None
                ),
                sr_cascade_fire_relstsq_mode=(
                    str(sr_cascade_fire_relstsq_mode)
                    if sr_cascade_fire_relstsq_mode is not None
                    else None
                ),
                adopt_floor_mode=(
                    str(adopt_floor_mode)
                    if adopt_floor_mode is not None
                    else None
                ),
                dim2_fire_floor=(
                    str(dim2_fire_floor)
                    if dim2_fire_floor is not None
                    else None
                ),
                nrob_noisy_fire_floor=(
                    str(nrob_noisy_fire_floor)
                    if nrob_noisy_fire_floor is not None
                    else None
                ),
                nrob_noisy_fire_floor_k=(
                    float(nrob_noisy_fire_floor_k)
                    if nrob_noisy_fire_floor_k is not None
                    else None
                ),
                multidim_reject_consistent=(
                    str(multidim_reject_consistent)
                    if multidim_reject_consistent is not None
                    else None
                ),
                multidim_reject_fallback_slack=(
                    str(multidim_reject_fallback_slack)
                    if multidim_reject_fallback_slack is not None
                    else None
                ),
                multidim_reject_fallback_compose=(
                    str(multidim_reject_fallback_compose)
                    if multidim_reject_fallback_compose is not None
                    else None
                ),
                compose_interior_margin=(
                    str(compose_interior_margin)
                    if compose_interior_margin is not None
                    else None
                ),
                compose_aic_scale=(
                    str(compose_aic_scale)
                    if compose_aic_scale is not None
                    else None
                ),
                compose_alphabet=(
                    str(compose_alphabet)
                    if compose_alphabet is not None
                    else None
                ),
                sr_finals_window=(
                    str(sr_finals_window)
                    if sr_finals_window is not None
                    else None
                ),
                sr_finals_closure=(
                    str(sr_finals_closure)
                    if sr_finals_closure is not None
                    else None
                ),
                compose_refit_guard_b=(
                    str(compose_refit_guard_b)
                    if compose_refit_guard_b is not None
                    else None
                ),
                full_grid_score_stream=(
                    str(full_grid_score_stream)
                    if full_grid_score_stream is not None
                    else None
                ),
                full_grid_score_chunk=(
                    int(full_grid_score_chunk)
                    if full_grid_score_chunk is not None
                    else None
                ),
                parity_log=(
                    str(parity_log)
                    if parity_log is not None
                    else None
                ),
                compose_budget_scope_b=(
                    str(compose_budget_scope_b)
                    if compose_budget_scope_b is not None
                    else None
                ),
                compose_pre_rank=(
                    str(compose_pre_rank)
                    if compose_pre_rank is not None
                    else None
                ),
                rl_state_exempt_order=(
                    str(rl_state_exempt_order)
                    if rl_state_exempt_order is not None
                    else None
                ),
                rl_coord_mode=(
                    str(rl_coord_mode)
                    if rl_coord_mode is not None
                    else None
                ),
                rl_min_terms_nstate=(
                    int(rl_min_terms_nstate)
                    if rl_min_terms_nstate is not None
                    else None
                ),
                compose_tiny_drop_b=(
                    str(compose_tiny_drop_b)
                    if compose_tiny_drop_b is not None
                    else None
                ),
                compose_tiny_tau_b=(
                    float(compose_tiny_tau_b)
                    if compose_tiny_tau_b is not None
                    else None
                ),
                compose_ratio_log_b=(
                    str(compose_ratio_log_b)
                    if compose_ratio_log_b is not None
                    else None
                ),
                md_compose_min_keep=(
                    str(md_compose_min_keep)
                    if md_compose_min_keep is not None
                    else None
                ),
                md_compose_improve_eps=(
                    float(md_compose_improve_eps)
                    if md_compose_improve_eps is not None
                    else None
                ),
                compose_context_dump_b=(
                    str(compose_context_dump_b)
                    if compose_context_dump_b is not None
                    else None
                ),
                rss_watchdog_gb=(
                    float(rss_watchdog_gb)
                    if rss_watchdog_gb is not None
                    else None
                ),
                aic_expand_guard=(
                    str(aic_expand_guard)
                    if aic_expand_guard is not None
                    else None
                ),
                aic_expand_cap=(
                    int(aic_expand_cap)
                    if aic_expand_cap is not None
                    else None
                ),
                bound_k_b=(
                    str(bound_k_b)
                    if bound_k_b is not None
                    else None
                ),
                bound_log_b=(
                    str(bound_log_b)
                    if bound_log_b is not None
                    else None
                ),
                expand_scope_b=(
                    str(expand_scope_b)
                    if expand_scope_b is not None
                    else None
                ),
                parse_fallback_b=(
                    str(parse_fallback_b)
                    if parse_fallback_b is not None
                    else None
                ),
                parse_log_b=(
                    str(parse_log_b)
                    if parse_log_b is not None
                    else None
                ),
                compose_consult=(
                    str(compose_consult)
                    if compose_consult is not None
                    else None
                ),
                compose_score=(
                    str(compose_score)
                    if compose_score is not None
                    else None
                ),
                compose_margin=(
                    float(compose_margin)
                    if compose_margin is not None
                    else None
                ),
                multidim_reject_promote=(
                    str(multidim_reject_promote)
                    if multidim_reject_promote is not None
                    else None
                ),
                multidim_reject_promote_slack=(
                    str(multidim_reject_promote_slack)
                    if multidim_reject_promote_slack is not None
                    else None
                ),
                multidim_reject_skip_scope=(
                    str(multidim_reject_skip_scope)
                    if multidim_reject_skip_scope is not None
                    else None
                ),
                newbest_require_finite_post=(
                    str(newbest_require_finite_post)
                    if newbest_require_finite_post is not None
                    else None
                ),
                adopt_margin_k=(
                    float(adopt_margin_k)
                    if adopt_margin_k is not None
                    else None
                ),
                fire_admit_mode=(
                    str(fire_admit_mode)
                    if fire_admit_mode is not None
                    else None
                ),
                admit_margin_k=(
                    float(admit_margin_k)
                    if admit_margin_k is not None
                    else None
                ),
                mse_ceiling_mode=(
                    str(mse_ceiling_mode)
                    if mse_ceiling_mode is not None
                    else None
                ),
                rebfgs_floor_mode=(
                    str(rebfgs_floor_mode)
                    if rebfgs_floor_mode is not None
                    else None
                ),
                gap_mode_b=(
                    str(gap_mode_b)
                    if gap_mode_b is not None
                    else None
                ),
                allow_global_term_repeat=(
                    bool(allow_global_term_repeat)
                    if allow_global_term_repeat is not None
                    else False
                ),
                **(
                    {"global_record_reset_ratio": float(global_record_reset_ratio)}
                    if global_record_reset_ratio is not None
                    else {}
                ),
                sr_diversity_boost_stagnation_exit_patience=sr_diversity_boost_stagnation_exit_patience,
                sr_max_generated_len=sr_max_generated_len,
                sr_diversity_boost_initial_skeletons=sr_diversity_boost_initial_skeletons,
                sr_diversity_boost_initial_first_tokens=sr_diversity_boost_initial_first_tokens,
                sr_diversity_boost_max_per_skeleton=sr_diversity_boost_max_per_skeleton,
                sr_diversity_boost_score_noise_std=sr_diversity_boost_score_noise_std,
                sr_diversity_boost_family_mode=sr_diversity_boost_family_mode,
                sr_diversity_boost_seed_anywhere_ops=sr_diversity_boost_seed_anywhere_ops,
                sr_diversity_boost_anywhere_penalty=sr_diversity_boost_anywhere_penalty,
                sr_aic_rank_mode=sr_aic_rank_mode,
                sr_mech_cmp_holdout_frac=sr_mech_cmp_holdout_frac,
                sr_mech_cmp_holdout_offset=sr_mech_cmp_holdout_offset,
                sr_mech_cmp_holdout_apply=sr_mech_cmp_holdout_apply,
                sr_mech_final_holdout_cmp=sr_mech_final_holdout_cmp,
                sr_mech_cmp_holdout_margin=sr_mech_cmp_holdout_margin,
                sr_mech_guard_scope=sr_mech_guard_scope,
                live_sat_anywhere_b=live_sat_anywhere_b,
                sat_share_threshold=sat_share_threshold,
                sat_anywhere_penalty=sat_anywhere_penalty,
                sat_scope_b=sat_scope_b,
                dump_decode_payload=dump_decode_payload,
                armed_merge=armed_merge,
                sr_diversity_boost_family_ban_top_m=sr_diversity_boost_family_ban_top_m,
                sr_diversity_boost_protect_mul_mode=sr_diversity_boost_protect_mul_mode,
                sr_diversity_boost_candidate_census=sr_diversity_boost_candidate_census,
                sr_diversity_boost_census_top_k=sr_diversity_boost_census_top_k,
                sr_diversity_boost_census_term_names=sr_diversity_boost_census_term_names,
        nrob_census_names=nrob_census_names,
                sr_diversity_boost_postpool_ledger=sr_diversity_boost_postpool_ledger,
                sr_census_sibling_refit=sr_census_sibling_refit,
                sr_census_sibling_trigger=sr_census_sibling_trigger,
                sr_census_refit_adopt_aic_mode=sr_census_refit_adopt_aic_mode,
                sr_prefer_census_sibling_refit=sr_prefer_census_sibling_refit,
                sr_census_sibling_strip_variants=sr_census_sibling_strip_variants,
                sr_census_sibling_strip_variant_set=sr_census_sibling_strip_variant_set,
                sr_census_sibling_strip_max_variants=sr_census_sibling_strip_max_variants,
                sr_census_sibling_variant_ledger=sr_census_sibling_variant_ledger,
                sr_census_sibling_strip_v2_precondition_mode=sr_census_sibling_strip_v2_precondition_mode,
                sr_census_sibling_strip_refit_clamp=sr_census_sibling_strip_refit_clamp,
                sr_census_sibling_harvest=sr_census_sibling_harvest,
                sr_census_sibling_harvest_descend_ops=sr_census_sibling_harvest_descend_ops,
                sr_census_sibling_harvest_binary_mode=sr_census_sibling_harvest_binary_mode,
                refit_prune_mode=refit_prune_mode,
                prune_max_drops=prune_max_drops,
                prune_min_keep=prune_min_keep,
                prune_improve_eps=prune_improve_eps,
                sr_cascade_seed_first_token_bans=sr_cascade_seed_first_token_bans,
                sr_beam1_diversity_boost_cascade=sr_beam1_diversity_boost_cascade,
                sr_aic_margin=sr_aic_margin,
                sr_cascade_early_stop_aic_floor=sr_cascade_early_stop_aic_floor,
                sr_cascade_distraction_aic_floor=sr_cascade_distraction_aic_floor,
                sr_cascade_re_bfgs_aic_floor=sr_cascade_re_bfgs_aic_floor,
                sr_cascade_post_bfgs_top_k_cap=sr_cascade_post_bfgs_top_k_cap,
                sr_cascade_post_bfgs_early_accept=sr_cascade_post_bfgs_early_accept,
                sr_cascade_min_episode_gap=sr_cascade_min_episode_gap,
                sr_cascade_first_seen_fire=sr_cascade_first_seen_fire,
                sr_cascade_first_seen_fire_cap=sr_cascade_first_seen_fire_cap,
                sr_cascade_mse_pick_factor=sr_cascade_mse_pick_factor,
                sr_cascade_mse_pick_aic_ceiling=sr_cascade_mse_pick_aic_ceiling,
                sr_cascade_buffer_min_gap=sr_cascade_buffer_min_gap,
                sr_cascade_buffer_min_mode_skel_freq=sr_cascade_buffer_min_mode_skel_freq,
                sr_cascade_buffer_max_mse_cv=sr_cascade_buffer_max_mse_cv,
                sr_aic_ut_quantile=sr_aic_ut_quantile,
                sr_cascade_sample_top_k=sr_cascade_sample_top_k,
                sr_cascade_fire_diversity_boost_rounds=sr_cascade_fire_diversity_boost_rounds,
                sr_cascade_fire_pool_target=sr_cascade_fire_pool_target,
                fire_beam=fire_beam,
                fire_rng_isolate=fire_rng_isolate,
                two_tier_fire=two_tier_fire,
                t1_rounds_b=t1_rounds_b,
                t1_pool=t1_pool,
                t1_sample=t1_sample,
                escalate_margin=escalate_margin,
                sr_cascade_fire_sample_top_k=sr_cascade_fire_sample_top_k,
                sr_cascade_fire_sample_top_k_per_payload=sr_cascade_fire_sample_top_k_per_payload,
                sr_cascade_fire_family_ban_top_m=sr_cascade_fire_family_ban_top_m,
                sr_cascade_fire_protect_mul_mode=sr_cascade_fire_protect_mul_mode,
                sr_cascade_fire_decode_deadline_s=sr_cascade_fire_decode_deadline_s,
                sr_cascade_fire_max_fires=sr_cascade_fire_max_fires,
                sr_cascade_fire_gate_dedup=sr_cascade_fire_gate_dedup,
                sr_cascade_fire_wall_cap_s=sr_cascade_fire_wall_cap_s,
                sr_cascade_fire_confirm_halt=sr_cascade_fire_confirm_halt,
                sr_cascade_parity_legacy_mode=sr_cascade_parity_legacy_mode,
                g8cr_fire_ledger_json=g8cr_fire_ledger_json,
                fire_capture_dir=fire_capture_dir,
                replay_points_npz=replay_points_npz,
                replay_bans_json=replay_bans_json,
                replay_bans_mode=replay_bans_mode,
                replay_force_cascade_arm=replay_force_cascade_arm,
                characterize_aic_inputs=characterize_aic_inputs,
                entries_aic_ledger=entries_aic_ledger,
                aic_first_rerank=aic_first_rerank,
                rerank_top_k=rerank_top_k,
                aic_source_b=aic_source_b,
                mfh_no_worse_escape_adopt=mfh_no_worse_escape_adopt,
                mfh_sparse_escape=mfh_sparse_escape,
                g8cr_fire_budget=g8cr_fire_budget,
                admit_membership=admit_membership,
                membership_observe=membership_observe,
                score_skip_threshold=score_skip_threshold,
                score_skip_agg=score_skip_agg,
                skip_cmp_b=skip_cmp_b,
                mfh_fire_batch_width=mfh_fire_batch_width,
                prelock2_capture_dir=prelock2_capture_dir,
                pin_match_mode=pin_match_mode,
                pin_replace_any=pin_replace_any,
                min_keep_b=min_keep_b,
                stub_bag_attach=stub_bag_attach,
                stub_bag_precap=stub_bag_precap,
                memo_member_exempt=memo_member_exempt,
                member_replay_cap=member_replay_cap,
                g8cr_fire_payload_cap=g8cr_fire_payload_cap,
                g8cr_refire_aic_floor=g8cr_refire_aic_floor,
                g8cr_refire_max_per_key=g8cr_refire_max_per_key,
                g8cr_refire_rounds=g8cr_refire_rounds,
                g8cr_refire_pool_target=g8cr_refire_pool_target,
                g8cr_refire_junk_token_ban=g8cr_refire_junk_token_ban,
                g8cr_refire_noise_std=g8cr_refire_noise_std,
                g8cr_refire_global_cap=g8cr_refire_global_cap,
                condemn_adopted_families=condemn_adopted_families,
                condemn_top_k=condemn_top_k,
                condemn_cap=condemn_cap,
                fire_redraw_retry_b=fire_redraw_retry_b,
                fire_redraw_ladder_b=fire_redraw_ladder_b,
                fire_redraw_max_per_fire_b=fire_redraw_max_per_fire_b,
                fire_redraw_run_cap_b=fire_redraw_run_cap_b,
                fire_redraw_whiff_b=fire_redraw_whiff_b,
                fire_redraw_adopt_mode_b=fire_redraw_adopt_mode_b,
                fire_redraw_adopt_margin_b=fire_redraw_adopt_margin_b,
                noisy_redraw_adopt_floor=noisy_redraw_adopt_floor,
                noisy_redraw_adopt_floor_k=noisy_redraw_adopt_floor_k,
                final_pick_b=final_pick_b,
                final_pick_margin=final_pick_margin,
                noisy_final_pick_trigger=noisy_final_pick_trigger,
                noisy_wrap_atom_poly_trigger=noisy_wrap_atom_poly_trigger,
                noisy_wrap_atom_poly_degree=noisy_wrap_atom_poly_degree,
                noisy_wrap_atom_poly_scope=noisy_wrap_atom_poly_scope,
                noisy_reconcile_wrap_free=(
                    noisy_reconcile_wrap_free
                    if use_clean_data is False
                    else None
                ),
                noisy_reconcile_wrap_free_lstsq=(
                    noisy_reconcile_wrap_free_lstsq
                    if use_clean_data is False
                    else None
                ),
                noisy_reconcile_wrap_free_prune=(
                    noisy_reconcile_wrap_free_prune
                    if use_clean_data is False
                    else None
                ),
                noisy_reconcile_wrap_free_prune_max_drops=(
                    noisy_reconcile_wrap_free_prune_max_drops
                    if use_clean_data is False
                    else None
                ),
                noisy_reconcile_wrap_free_prune_min_keep=(
                    noisy_reconcile_wrap_free_prune_min_keep
                    if use_clean_data is False
                    else None
                ),
                noisy_reconcile_wrap_free_prune_improve_eps=(
                    noisy_reconcile_wrap_free_prune_improve_eps
                    if use_clean_data is False
                    else None
                ),
                noisy_reconcile_wrap_free_source=(
                    noisy_reconcile_wrap_free_source
                    if use_clean_data is False
                    else None
                ),
                noisy_reconcile_wrap_free_alphabet_clamp=(
                    noisy_reconcile_wrap_free_alphabet_clamp
                    if use_clean_data is False
                    else None
                ),
                sibling_seed_mode=sibling_seed_mode,
                noisy_sibling_star_seed_mode=noisy_sibling_star_seed_mode,
                noisy_sibling_aic_floor_mode=noisy_sibling_aic_floor_mode,
                noisy_sibling_aic_floor_rho=noisy_sibling_aic_floor_rho,
                seed_max_degree=seed_max_degree,
                seed_scope_b=seed_scope_b,
                sibling_stray_floor_tau=sibling_stray_floor_tau,
                face_fit_mask_m=face_fit_mask_m,
                face_fit_trigger_tau=face_fit_trigger_tau,
                face_fit_estimator=face_fit_estimator,
                noisy_refit_estimator=noisy_refit_estimator,
                noisy_refit_c_mode=noisy_refit_c_mode,
                noisy_refit_one_basis_policy=noisy_refit_one_basis_policy,
                bandproj_score_band_project=bandproj_score_band_project,
                bandproj_score_band_min_kc=bandproj_score_band_min_kc,
                noisy_column_band_project=noisy_column_band_project,
                bandproj_alphabet_poly_prune_max_drops=bandproj_alphabet_poly_prune_max_drops,
                bandproj_alphabet_poly_prune_min_keep=bandproj_alphabet_poly_prune_min_keep,
                redraw_run_seed=redraw_run_seed,
                first_fire_enrich=first_fire_enrich,
                first_fire_samples=first_fire_samples,
                first_fire_point_seed=first_fire_point_seed,
                fire_canonical_repin_ps=fire_canonical_repin_ps,
                fire_repin_scope=fire_repin_scope,
                sr_cascade_fire_residual_deflate=sr_cascade_fire_residual_deflate,
                sr_cascade_fire_residual_deflate_base=sr_cascade_fire_residual_deflate_base,
                sr_cascade_fire_residual_deflate_max_peels=(
                    sr_cascade_fire_residual_deflate_max_peels
                ),
                sr_cascade_resimplify_after_re_bfgs=sr_cascade_resimplify_after_re_bfgs,
                early_stopping_aic_only=early_stopping_aic_only,
                gt_free_b=gt_free_b,
                rl_first_pass_floor_policy=rl_first_pass_floor_policy,
                gt_free_quorum_halt=gt_free_quorum_halt,
                finalize_winner_only_simplify=finalize_winner_only_simplify,
                finalize_winner_only_fullgrid_tree_score=finalize_winner_only_fullgrid_tree_score,
                finalize_winner_rank_source=finalize_winner_rank_source,
                finalize_winner_rank_top_k=finalize_winner_rank_top_k,
                quorum_k=quorum_k,
                quorum_coeff_rel_tol=quorum_coeff_rel_tol,
                quorum_max_cascade_fires=quorum_max_cascade_fires,
                independence_confirm_farm=independence_confirm_farm,
                icf_wall_budget_s=icf_wall_budget_s,
                icf_explore_frac=icf_explore_frac,
                icf_exploit_frac=icf_exploit_frac,
                icf_farm_eligible_quality_band=icf_farm_eligible_quality_band,
                icf_farm_max_attempts_per_skeleton=icf_farm_max_attempts_per_skeleton,
                icf_farm_cooldown_cascade_rounds=icf_farm_cooldown_cascade_rounds,
                icf_farm_global_max_schedules=icf_farm_global_max_schedules,
                icf_soft_explore_diversity=icf_soft_explore_diversity,
                fold_invariance_halt=fold_invariance_halt,
                fih_n_folds=fih_n_folds,
                fih_coeff_spread_rel_tol=fih_coeff_spread_rel_tol,
                fih_fold_quality_collapse_factor=fih_fold_quality_collapse_factor,
                fih_micro_quorum_k=fih_micro_quorum_k,
                fih_ade_partner_seek_budget_max=fih_ade_partner_seek_budget_max,
                fih_micro_quorum_coeff_rel_tol=fih_micro_quorum_coeff_rel_tol,
                fih_prefer_soft_diversity_boost=fih_prefer_soft_diversity_boost,
                fih_soft_diversity_boost_first_token_penalty=fih_soft_diversity_boost_first_token_penalty,
                fih_rl_residual_bonus_scale=fih_rl_residual_bonus_scale,
                fih_rl_residual_bonus_cap=fih_rl_residual_bonus_cap,
                fih_fold_split_seed=fih_fold_split_seed,
                fih_sufficiency_probe_enabled=fih_sufficiency_probe_enabled,
                fih_sufficiency_probe_rel_improvement=fih_sufficiency_probe_rel_improvement,
                fih_sufficiency_probe_max_terms=fih_sufficiency_probe_max_terms,
                fih_sufficiency_probe_min_fold_hits=fih_sufficiency_probe_min_fold_hits,
                fih_allow_fold_like_micro_quorum=fih_allow_fold_like_micro_quorum,
                fih_library_ceiling_enabled=fih_library_ceiling_enabled,
                fih_library_ceiling_mse_slack=fih_library_ceiling_mse_slack,
                fih_residual_orthogonality_enabled=fih_residual_orthogonality_enabled,
                fih_residual_orthogonality_n_perm=fih_residual_orthogonality_n_perm,
                fih_residual_orthogonality_block_size=fih_residual_orthogonality_block_size,
                fih_residual_orthogonality_alpha=fih_residual_orthogonality_alpha,
                fih_shadow_guidance_enabled=fih_shadow_guidance_enabled,
                fih_shadow_support_coeff_threshold=fih_shadow_support_coeff_threshold,
                fih_shadow_support_top_k=fih_shadow_support_top_k,
                fih_shadow_rl_credit_zero_overlap_penalty=fih_shadow_rl_credit_zero_overlap_penalty,
                fih_shadow_rl_credit_overlap_bonus=fih_shadow_rl_credit_overlap_bonus,
                fih_shadow_sr_downweight_factor=fih_shadow_sr_downweight_factor,
                fih_shadow_diversity_boost_pushes_cap_per_round=fih_shadow_diversity_boost_pushes_cap_per_round,
                necessity_jackknife_halt=necessity_jackknife_halt,
                njh_n_blocks=njh_n_blocks,
                njh_necessity_rel_margin=njh_necessity_rel_margin,
                njh_sufficiency_rel_tol=njh_sufficiency_rel_tol,
                njh_coeff_spread_rel_tol=njh_coeff_spread_rel_tol,
                njh_min_witnesses=njh_min_witnesses,
                njh_block_split_seed=njh_block_split_seed,
                refit_agreement_halt=refit_agreement_halt,
                rah_max_sr_retries=rah_max_sr_retries,
                rah_agree_k=rah_agree_k,
                rah_coeff_rel_tol=rah_coeff_rel_tol,
                rah_fire_aic_rel_tol=rah_fire_aic_rel_tol,
                rah_min_agree_terms=rah_min_agree_terms,
                rah_agree_aic_rel_tol=rah_agree_aic_rel_tol,
                rah_max_skel_chars=rah_max_skel_chars,
                rah_nonlinear_requires_field=rah_nonlinear_requires_field,
                cra_enabled=cra_enabled,
                cra_max_rounds=cra_max_rounds,
                cra_agree_k=cra_agree_k,
                cra_coeff_rel_tol=cra_coeff_rel_tol,
                cra_aic_rel_tol=cra_aic_rel_tol,
                cra_ban_top_m=cra_ban_top_m,
                cra_ban_cap_total=cra_ban_cap_total,
                cra_first_token_penalty=cra_first_token_penalty,
                cra_min_agree_terms=cra_min_agree_terms,
                cra_accept_aic_rel_margin=cra_accept_aic_rel_margin,
                cra_accept_aic_ceiling=cra_accept_aic_ceiling,
                cra_min_agree_pairs=cra_min_agree_pairs,
                cra_accept_min_round=cra_accept_min_round,
                cra_require_perturbed_pair=cra_require_perturbed_pair,
                cra_accept_rel_resid_max=cra_accept_rel_resid_max,
                cra_ban_ops_anywhere=cra_ban_ops_anywhere,
                cra_anywhere_ban_cap=cra_anywhere_ban_cap,
                cra_anywhere_penalty=cra_anywhere_penalty,
                cra_decode_jitter_std=cra_decode_jitter_std,
                cra_proactive_anywhere=cra_proactive_anywhere,
                cra_proactive_anywhere_scope=cra_proactive_anywhere_scope,
                cra_proactive_anywhere_penalty=cra_proactive_anywhere_penalty,
                cra_sr_beam_size=cra_sr_beam_size,
                cra_sr_diversity_boost_pool_target=cra_sr_diversity_boost_pool_target,
                support_coeff_agreement_halt=support_coeff_agreement_halt,
                scah_max_sr_retries=scah_max_sr_retries,
                scah_agree_k=scah_agree_k,
                scah_coeff_rel_tol=scah_coeff_rel_tol,
                scah_fire_aic_rel_tol=scah_fire_aic_rel_tol,
                scah_min_agree_terms=scah_min_agree_terms,
                scah_support_coeff_atol=scah_support_coeff_atol,
                scah_dominance_rel_margin=scah_dominance_rel_margin,
                scah_holdout_frac=scah_holdout_frac,
                scah_retry_seed_stride=scah_retry_seed_stride,
                free_form_equivalence_halt=free_form_equivalence_halt,
                ffeh_holdout_frac=ffeh_holdout_frac,
                ffeh_rel_resid_tol=ffeh_rel_resid_tol,
                ffeh_split_stability_rel_tol=ffeh_split_stability_rel_tol,
                ffeh_outcome_resid_rel_tol=ffeh_outcome_resid_rel_tol,
                ffeh_lsq_demote_ratio=ffeh_lsq_demote_ratio,
                ffeh_agree_k=ffeh_agree_k,
                ffeh_max_diversify_retries=ffeh_max_diversify_retries,
                ffeh_global_max_diversify_schedules=ffeh_global_max_diversify_schedules,
                ffeh_max_eval_points=ffeh_max_eval_points,
                ffeh_min_eval_points=ffeh_min_eval_points,
                ffeh_retry_seed_stride=ffeh_retry_seed_stride,
                ffeh_fire_aic_rel_tol=ffeh_fire_aic_rel_tol,
                margin_frontier_halt=margin_frontier_halt,
                mfh_margin=mfh_margin,
                mfh_consecutive_n=mfh_consecutive_n,
                mfh_top_k=mfh_top_k,
                mfh_distinct_corr=mfh_distinct_corr,
                mfh_ablation_min_degrade=mfh_ablation_min_degrade,
                mfh_ablation_max_ops=mfh_ablation_max_ops,
                mfh_holdout_frac=mfh_holdout_frac,
                mfh_max_diversify_retries=mfh_max_diversify_retries,
                mfh_global_max_diversify_schedules=mfh_global_max_diversify_schedules,
                mfh_retry_seed_stride=mfh_retry_seed_stride,
                mfh_fire_aic_rel_tol=mfh_fire_aic_rel_tol,
                mfh_min_eval_points=mfh_min_eval_points,
                mfh_max_eval_points=mfh_max_eval_points,
                mfh_sparse_aic_slack=mfh_sparse_aic_slack,
                mfh_sparse_evict_extra=mfh_sparse_evict_extra,
                mfh_wall_budget_s=mfh_wall_budget_s,
                mfh_residual_deflation_max=mfh_residual_deflation_max,
                mfh_wall_first_fire_frac=mfh_wall_first_fire_frac,
                mfh_wall_force_halt_frac=mfh_wall_force_halt_frac,
                mfh_predecode_ewma_alpha=mfh_predecode_ewma_alpha,
                mfh_predecode_min_beam=mfh_predecode_min_beam,
                mfh_predecode_min_sample_top_k=mfh_predecode_min_sample_top_k,
                mfh_predecode_min_diversity_boost_rounds=mfh_predecode_min_diversity_boost_rounds,
                mfh_predecode_enable_early_exit=mfh_predecode_enable_early_exit,
                mfh_predecode_safety_frac=mfh_predecode_safety_frac,
                mfh_deflation_dup_corr=mfh_deflation_dup_corr,
                mfh_deflation_force_keep=mfh_deflation_force_keep,
                mfh_deflation_base_diversity_boost=mfh_deflation_base_diversity_boost,
                mfh_deflation_peer_cascade=mfh_deflation_peer_cascade,
                mfh_deflation_peer_max_rounds=mfh_deflation_peer_max_rounds,
                mfh_residual_dominance_halt=mfh_residual_dominance_halt,
                mfh_rd_rel_thresh=mfh_rd_rel_thresh,
                mfh_rd_peer_margin=mfh_rd_peer_margin,
                mfh_rd_mdl_stable_k=mfh_rd_mdl_stable_k,
                mfh_rd_mdl_lambda=mfh_rd_mdl_lambda,
                mfh_rd_soft_wall_relax_k=mfh_rd_soft_wall_relax_k,
                mfh_rd_soft_wall_relax_margin=mfh_rd_soft_wall_relax_margin,
                mfh_rd_soft_wall_relax_thresh=mfh_rd_soft_wall_relax_thresh,
                mfh_diversity_boost_diet=mfh_diversity_boost_diet,
                mfh_diversity_boost_max_insert_per_iter=mfh_diversity_boost_max_insert_per_iter,
                mfh_diversity_boost_max_total=mfh_diversity_boost_max_total,
                mfh_sterile_cooldown_fires=mfh_sterile_cooldown_fires,
                mfh_sterile_penalty=mfh_sterile_penalty,
                mfh_sterile_max_entries=mfh_sterile_max_entries,
                mfh_multi_anchor_beam=mfh_multi_anchor_beam,
                mfh_beam_k=mfh_beam_k,
                mfh_beam_max_k=mfh_beam_max_k,
                mfh_joint_refit=mfh_joint_refit,
                mfh_pending_deadline_attempts=mfh_pending_deadline_attempts,
                mfh_pending_deadline_wall_frac=mfh_pending_deadline_wall_frac,
                mfh_candidate_bus=mfh_candidate_bus,
                mfh_bus_dedupe=mfh_bus_dedupe,
                mfh_bus_diversity_boost_at_boundary=mfh_bus_diversity_boost_at_boundary,
                mfh_bus_rl_only=mfh_bus_rl_only,
                mfh_rl_context=mfh_rl_context,
                mfh_arb_pool_demoted_quarantine_N=mfh_arb_pool_demoted_quarantine_N,
                mfh_scheduled_arb=mfh_scheduled_arb,
                mfh_scheduled_arb_every_ingests=mfh_scheduled_arb_every_ingests,
                mfh_scheduled_arb_wall_frac=mfh_scheduled_arb_wall_frac,
                mfh_rl_term_prior=mfh_rl_term_prior,
                mfh_rl_term_prior_lo=mfh_rl_term_prior_lo,
                mfh_rl_term_prior_hi=mfh_rl_term_prior_hi,
                mfh_ablation_demote_n=mfh_ablation_demote_n,
                mfh_ablation_demote_max_per_run=mfh_ablation_demote_max_per_run,
                mfh_offdist_gate=mfh_offdist_gate,
                mfh_offdist_frac=mfh_offdist_frac,
                mfh_offdist_axis=mfh_offdist_axis,
                mfh_offdist_degrade_max=mfh_offdist_degrade_max,
                mfh_offdist_abs_slack=mfh_offdist_abs_slack,
                mfh_offdist_max_refusals=mfh_offdist_max_refusals,
                mfh_symmetry_gate=mfh_symmetry_gate,
                mfh_symmetry_axes=mfh_symmetry_axes,
                mfh_symmetry_shift_frac=mfh_symmetry_shift_frac,
                mfh_symmetry_degrade_max=mfh_symmetry_degrade_max,
                mfh_symmetry_abs_slack=mfh_symmetry_abs_slack,
                mfh_symmetry_max_refusals=mfh_symmetry_max_refusals,
                mfh_loto_gate=mfh_loto_gate,
                mfh_loto_min_degrade=mfh_loto_min_degrade,
                mfh_loto_max_drops=mfh_loto_max_drops,
                mfh_loto_reemerge_corr=mfh_loto_reemerge_corr,
                mfh_loto_max_decodes=mfh_loto_max_decodes,
                mfh_loto_diversity_boost_cap=mfh_loto_diversity_boost_cap,
                mfh_loto_diversity_boost_decay=mfh_loto_diversity_boost_decay,
                mfh_loto_diversity_boost_penalty=mfh_loto_diversity_boost_penalty,

                mfh_loto_stall_ticks=mfh_loto_stall_ticks,

                mfh_loto_confirm_on_no_prune=mfh_loto_confirm_on_no_prune,
                mfh_loto_max_refusals=mfh_loto_max_refusals,
                mfh_loto_soft_wall_frac=mfh_loto_soft_wall_frac,
                mfh_confirm_backend=mfh_confirm_backend,
                mfh_wf_num_testfns=mfh_wf_num_testfns,
                mfh_wf_tourney_margin=mfh_wf_tourney_margin,
                mfh_wf_stability_resamples=mfh_wf_stability_resamples,
                mfh_wf_coeff_stability_tol=mfh_wf_coeff_stability_tol,
                mfh_diversity_boost_ladder=mfh_diversity_boost_ladder,
                mfh_ladder_max_rungs=mfh_ladder_max_rungs,
                mfh_ladder_ban_top_m=mfh_ladder_ban_top_m,
                mfh_ladder_ban_cap_total=mfh_ladder_ban_cap_total,
                mfh_ladder_rung_diversity_boost_rounds=mfh_ladder_rung_diversity_boost_rounds,
                mfh_ladder_ban_fam_top_m=mfh_ladder_ban_fam_top_m,
                mfh_ladder_fam_ban_cap=mfh_ladder_fam_ban_cap,
                mfh_ladder_min_rungs_before_exit=mfh_ladder_min_rungs_before_exit,
                mfh_ladder_rounds_cap=mfh_ladder_rounds_cap,
                mfh_ladder_seed_first_tokens=mfh_ladder_seed_first_tokens,
                mfh_ladder_rl_malus=mfh_ladder_rl_malus,
                mfh_ladder_growth_escalation=mfh_ladder_growth_escalation,
                mfh_sample_portfolio=mfh_sample_portfolio,
                mfh_portfolio_draws=mfh_portfolio_draws,
                mfh_portfolio_seed_substride=mfh_portfolio_seed_substride,
                mfh_portfolio_cheap_beam=mfh_portfolio_cheap_beam,
                mfh_portfolio_cheap_sample_top_k=mfh_portfolio_cheap_sample_top_k,
                mfh_portfolio_min_draws=mfh_portfolio_min_draws,
                mfh_identity_spread=mfh_identity_spread,
                mfh_id_spread_strata=mfh_id_spread_strata,
                mfh_id_spread_xrefit=mfh_id_spread_xrefit,
                mfh_id_spread_xrefit_tol=mfh_id_spread_xrefit_tol,
                mfh_id_spread_xrefit_max_defers=mfh_id_spread_xrefit_max_defers,
                mfh_subset_descent=mfh_subset_descent,
                mfh_sd_top_k=mfh_sd_top_k,
                mfh_sd_rung_wall_frac=mfh_sd_rung_wall_frac,
                mfh_sd_include_full_superset=mfh_sd_include_full_superset,
                mfh_sd_pruner=mfh_sd_pruner,
                mfh_head_quota=mfh_head_quota,
                mfh_head_quota_heads=mfh_head_quota_heads,
                mfh_diversify_ban_top_m_schedule=mfh_diversify_ban_top_m_schedule,
                mfh_sd_phase_b=mfh_sd_phase_b,
                mfh_sd_diversity_boost_rounds_cap=mfh_sd_diversity_boost_rounds_cap,
                mfh_sd_early_exit_on_confirm=mfh_sd_early_exit_on_confirm,
                mfh_sd_micro_decode=mfh_sd_micro_decode,
                mfh_sd_micro_max_calls=mfh_sd_micro_max_calls,
                mfh_sd_micro_call_rounds=mfh_sd_micro_call_rounds,
                mfh_sd_micro_call_est_s=mfh_sd_micro_call_est_s,
                mfh_sd_micro_safety_frac=mfh_sd_micro_safety_frac,
                mfh_sd_micro_beam_size=mfh_sd_micro_beam_size,
                mfh_sd_micro_pool_target=mfh_sd_micro_pool_target,
                mfh_view_portfolio=mfh_view_portfolio,
                mfh_vp_views=mfh_vp_views,
                mfh_vp_micro_beam=mfh_vp_micro_beam,
                mfh_vp_micro_pool=mfh_vp_micro_pool,
                mfh_vp_micro_rounds=mfh_vp_micro_rounds,
                mfh_vp_sterile_min_distinct=mfh_vp_sterile_min_distinct,
                mfh_vp_temp_ladder=mfh_vp_temp_ladder,
                mfh_vp_temp_max_rungs=mfh_vp_temp_max_rungs,
                mfh_vp_refit_pool=mfh_vp_refit_pool,
                mfh_vp_motif_cap=mfh_vp_motif_cap,
                mfh_vp_motif_decay_fires=mfh_vp_motif_decay_fires,
                mfh_residual_peel=mfh_residual_peel,
                mfh_rp_bags=mfh_rp_bags,
                mfh_rp_trunc_rel=mfh_rp_trunc_rel,
                mfh_rp_accept_floor=mfh_rp_accept_floor,
                mfh_rp_max_stages=mfh_rp_max_stages,
                mfh_rp_improve_min=mfh_rp_improve_min,
                mfh_rp_motif_cap=mfh_rp_motif_cap,
                mfh_noref_refit_top_k=mfh_noref_refit_top_k,
                mfh_noref_refit_order=mfh_noref_refit_order,
                mfh_skelarch=mfh_skelarch,
                mfh_skelarch_cap=mfh_skelarch_cap,
                mfh_skelarch_refit_top_k=mfh_skelarch_refit_top_k,
                mfh_skelarch_order=mfh_skelarch_order,
                mfh_skelarch_max_halt_defers=mfh_skelarch_max_halt_defers,
                greedy_only_decode=greedy_only_decode,
                target_time_derivative=target_time_derivative,
                reuse_warmup_checkpoint=reuse_warmup_checkpoint,
                use_clean_data=(
                    False if use_clean_data is False else None
                ),
                noise_level=(
                    noise_level if use_clean_data is False else None
                ),
                noisy_loss_profile=(
                    noisy_loss_profile if use_clean_data is False else None
                ),
                freq_hf_spectral_weight=(
                    freq_hf_spectral_weight if use_clean_data is False else None
                ),
                freq_hf_deriv_hf_weight=(
                    freq_hf_deriv_hf_weight if use_clean_data is False else None
                ),
                freq_hf_deriv_hf_terms=(
                    freq_hf_deriv_hf_terms if use_clean_data is False else None
                ),
                freq_hf_cutoff_ratio=(
                    freq_hf_cutoff_ratio if use_clean_data is False else None
                ),
                freq_lowfit_axes=(
                    freq_lowfit_axes if use_clean_data is False else None
                ),
                freq_hf_full_every_n=(
                    freq_hf_full_every_n if use_clean_data is False else None
                ),
                freq_hf_full_every_n_ref_bs=(
                    freq_hf_full_every_n_ref_bs
                    if use_clean_data is False
                    else None
                ),
                freq_hf_full_cadence_scope=(
                    freq_hf_full_cadence_scope
                    if use_clean_data is False
                    else None
                ),
                freq_hf_full_spectral_weight_scope=(
                    freq_hf_full_spectral_weight_scope
                    if use_clean_data is False
                    else None
                ),
                freq_hf_full_spectral_weight_mult=(
                    freq_hf_full_spectral_weight_mult
                    if use_clean_data is False
                    else None
                ),
                freq_hf_full_t_chunk=(
                    freq_hf_full_t_chunk if use_clean_data is False else None
                ),
                freq_hf_full_t_subset=(
                    freq_hf_full_t_subset if use_clean_data is False else None
                ),
                freq_hf_norm_scale=(
                    freq_hf_norm_scale if use_clean_data is False else None
                ),
                freq_hf_full_fade=(
                    freq_hf_full_fade if use_clean_data is False else None
                ),
                freq_hf_full_fade_warmup_frac=(
                    freq_hf_full_fade_warmup_frac
                    if use_clean_data is False
                    else None
                ),
                freq_hf_cutoff_mode=(
                    freq_hf_cutoff_mode if use_clean_data is False else None
                ),
                freq_hf_floor_k=(
                    freq_hf_floor_k if use_clean_data is False else None
                ),
                freq_hf_cutoff_source=(
                    freq_hf_cutoff_source if use_clean_data is False else None
                ),
                freq_hf_edge_margin=(
                    freq_hf_edge_margin if use_clean_data is False else None
                ),
                freq_dcfair_mode=(
                    freq_dcfair_mode if use_clean_data is False else None
                ),
                freq_wiener_p=(
                    freq_wiener_p if use_clean_data is False else None
                ),
                freq_wiener_c=(
                    freq_wiener_c if use_clean_data is False else None
                ),
                freq_wiener_q=(
                    freq_wiener_q if use_clean_data is False else None
                ),
                freq_wiener_floor_source=(
                    freq_wiener_floor_source if use_clean_data is False else None
                ),
                freq_wiener_psd=(
                    freq_wiener_psd if use_clean_data is False else None
                ),
                freq_erradapt_floor=(
                    freq_erradapt_floor if use_clean_data is False else None
                ),
                freq_erradapt_wmax=(
                    freq_erradapt_wmax if use_clean_data is False else None
                ),
                freq_erradapt_gamma=(
                    freq_erradapt_gamma if use_clean_data is False else None
                ),
                freq_erradapt_renorm=(
                    freq_erradapt_renorm if use_clean_data is False else None
                ),
                freq_patch_vectorize_columns=(
                    freq_patch_vectorize_columns
                    if use_clean_data is False
                    else False
                ),
                freq_patch_vectorize_2d=(
                    freq_patch_vectorize_2d if use_clean_data is False else False
                ),
                log_every_n_epochs_b=(
                    log_every_n_epochs_b if use_clean_data is False else None
                ),
                freq_deriv_lowband_weight=(
                    freq_deriv_lowband_weight if use_clean_data is False else None
                ),
                freq_deriv_lowband_t_chunk=(
                    freq_deriv_lowband_t_chunk
                    if use_clean_data is False
                    else None
                ),
                freq_deriv_lowband_cutoff_ratio=(
                    freq_deriv_lowband_cutoff_ratio
                    if use_clean_data is False
                    else None
                ),
                freq_deriv_lowband_terms=(
                    freq_deriv_lowband_terms if use_clean_data is False else None
                ),
                noisy_denoise_norm_strategy=(
                    noisy_denoise_norm_strategy
                    if use_clean_data is False
                    else None
                ),
                noisy_coord_freq_dual_channel=(
                    noisy_coord_freq_dual_channel
                    if use_clean_data is False
                    else False
                ),
                noisy_denoise_norm_auto_ratio=(
                    noisy_denoise_norm_auto_ratio
                    if use_clean_data is False
                    else None
                ),
                noisy_denoise_lr_schedule=(
                    noisy_denoise_lr_schedule if use_clean_data is False else None
                ),
                noisy_denoise_epochs=(
                    noisy_denoise_epochs if use_clean_data is False else None
                ),
                noisy_denoise_batch_size=(
                    noisy_denoise_batch_size if use_clean_data is False else None
                ),
                noisy_denoise_batch_trigger=(
                    noisy_denoise_batch_trigger
                    if use_clean_data is False
                    else None
                ),
                noisy_denoise_batch_tau=(
                    noisy_denoise_batch_tau if use_clean_data is False else None
                ),
                noisy_denoise_fast_loader=(
                    noisy_denoise_fast_loader if use_clean_data is False else False
                ),
                noisy_denoise_fast_loader_scope=(
                    noisy_denoise_fast_loader_scope
                    if use_clean_data is False
                    else None
                ),
                noisy_denoise_hidden_dim=(
                    noisy_denoise_hidden_dim if use_clean_data is False else None
                ),
            )
            if use_clean_data is False and freq_dc_anchor_weight is not None:
                discovery_kwargs["freq_dc_anchor_weight"] = float(
                    freq_dc_anchor_weight
                )
            if discovery_kwargs.get("margin_frontier_halt"):
                discovery_kwargs["mfh_rl_context"] = True
                discovery_kwargs["mfh_scheduled_arb"] = True
                discovery_kwargs["mfh_rl_term_prior"] = True
            discovery_kwargs.pop("fixed_term_names", None)

            result: dict | None = None
            with discovery_workspace(u, x, t, pde_name, y=y):
                with audit_sampler_context(
                    signal_sampler=False,
                    accumulative_sampler=False,
                    min_std_frac=signal_min_std_frac,
                    max_std_ratio=signal_max_std_ratio,
                    max_attempts_per_sample=signal_max_attempts_per_sample,
                    ut_min_quantile=accumulative_ut_min_quantile,
                    max_subgrid_rounds=accumulative_max_subgrid_rounds,
                    points_per_subgrid_round=accumulative_points_per_subgrid,
                    selected_term_sampler=False,
                    selected_term_full_grid_sampler=False,
                    global_tier_sampler=global_tier_sampler,
                    uniform_term_sampler=False,
                    uniform_term_bin_count=uniform_term_bin_count,
                    selected_term_names=None,
                    selected_term_target_quantile=selected_term_target_quantile,
                    selected_term_term_quantile=selected_term_term_quantile,
                    selected_term_min_active_terms=selected_term_min_active_terms,
                    selected_term_max_subgrid_rounds=selected_term_max_subgrid_rounds,
                    selected_term_points_per_subgrid=selected_term_points_per_subgrid,
                    selected_term_max_condition_number=selected_term_max_condition_number,
                    accumulative_term_quantile=None,
                    accumulative_min_active_terms=accumulative_min_active_terms,
                    rejection_probability=sampler_rejection_probability,
                    rejection_tiers=sampler_rejection_tiers,
                ) as sampler_stats:
                    result = term_selection_main(
                        pde_name=pde_name,
                        **discovery_kwargs,
                    )

            cascade_stats = dict(getattr(_tsn, "LAST_CASCADE_STATS", None) or {})

            aic_only = bool(discovery_kwargs.get("early_stopping_aic_only"))
            if isinstance(result, (tuple, list)):
                ok = bool(result[0]) if len(result) >= 1 else False
                iters = int(result[1]) if len(result) >= 2 and result[1] is not None else 0
                elapsed = float(result[2]) if len(result) >= 3 and result[2] is not None else 0.0
                expr = result[3] if len(result) >= 4 else None
                live_target_key = str(
                    discovery_kwargs.get("target_time_derivative") or "ut"
                ).lower()
                result = {
                    "success": ok,
                    "expression": expr,
                    "terms_ok": ok,
                    "coeffs_ok": ok,
                    "elapsed_seconds": elapsed,
                    "iterations": iters,
                    "target_key": live_target_key,
                }
                result = _tsn._stamp_aic_eval_context(result)
                if expr:
                    cfg = get_pde_equation_config(pde_name, live_target_key)
                    expected = set(t.lower() for t in cfg["required_terms"])
                    for ck in cfg.get("coefficients", {}):
                        expected.add(str(ck).lower())
                    terms_ok = validate_expression_terms(expr, sorted(expected))
                    coeffs_ok = validate_expression_coefficients(
                        expr, pde_name, 0.2, target_key=live_target_key
                    )
                    result["terms_ok"] = bool(terms_ok)
                    result["coeffs_ok"] = bool(coeffs_ok)
                    if aic_only:
                        result["success"] = bool(ok)

            result["bfgs_refinement_mode"] = discovery_kwargs["bfgs_refinement_mode"]
            result["sr_beam_type"] = discovery_kwargs.get("sr_beam_type")
            result["sr_beam_size"] = discovery_kwargs.get("sr_beam_size")
            result["sr_beam1_diversity_boost_cascade"] = discovery_kwargs.get("sr_beam1_diversity_boost_cascade")
            result["early_stopping_aic_only"] = discovery_kwargs.get("early_stopping_aic_only")
            result["gt_free_quorum_halt"] = discovery_kwargs.get("gt_free_quorum_halt")
            result["quorum_k"] = discovery_kwargs.get("quorum_k")
            result["quorum_coeff_rel_tol"] = discovery_kwargs.get("quorum_coeff_rel_tol")
            result["quorum_max_cascade_fires"] = discovery_kwargs.get(
                "quorum_max_cascade_fires"
            )
            result["sr_aic_margin"] = discovery_kwargs.get("sr_aic_margin")
            result["sr_cascade_early_stop_aic_floor"] = discovery_kwargs.get(
                "sr_cascade_early_stop_aic_floor"
            )
            result["sr_cascade_distraction_aic_floor"] = discovery_kwargs.get(
                "sr_cascade_distraction_aic_floor"
            )
            result["sr_cascade_re_bfgs_aic_floor"] = discovery_kwargs.get(
                "sr_cascade_re_bfgs_aic_floor"
            )
            result["sr_cascade_post_bfgs_top_k_cap"] = discovery_kwargs.get(
                "sr_cascade_post_bfgs_top_k_cap"
            )
            result["sr_cascade_post_bfgs_early_accept"] = discovery_kwargs.get(
                "sr_cascade_post_bfgs_early_accept"
            )
            result["sr_cascade_min_episode_gap"] = discovery_kwargs.get(
                "sr_cascade_min_episode_gap"
            )
            result["sr_cascade_mse_pick_factor"] = discovery_kwargs.get(
                "sr_cascade_mse_pick_factor"
            )
            result["sr_cascade_mse_pick_aic_ceiling"] = discovery_kwargs.get(
                "sr_cascade_mse_pick_aic_ceiling"
            )
            result["sr_cascade_buffer_min_gap"] = discovery_kwargs.get(
                "sr_cascade_buffer_min_gap"
            )
            result["sr_cascade_buffer_min_mode_skel_freq"] = discovery_kwargs.get(
                "sr_cascade_buffer_min_mode_skel_freq"
            )
            result["sr_cascade_buffer_max_mse_cv"] = discovery_kwargs.get(
                "sr_cascade_buffer_max_mse_cv"
            )
            result["sr_aic_ut_quantile"] = discovery_kwargs.get("sr_aic_ut_quantile")
            result["sr_cascade_sample_top_k"] = discovery_kwargs.get(
                "sr_cascade_sample_top_k"
            )
            result["sr_cascade_fire_diversity_boost_rounds"] = discovery_kwargs.get(
                "sr_cascade_fire_diversity_boost_rounds"
            )
            result["sr_cascade_fire_pool_target"] = discovery_kwargs.get(
                "sr_cascade_fire_pool_target"
            )
            result["fire_beam"] = discovery_kwargs.get(
                "fire_beam"
            )
            result["fire_rng_isolate"] = bool(
                discovery_kwargs.get("fire_rng_isolate")
            )
            result["two_tier_fire"] = bool(
                discovery_kwargs.get("two_tier_fire")
            )
            result["t1_rounds_b"] = discovery_kwargs.get("t1_rounds_b")
            result["t1_pool"] = discovery_kwargs.get("t1_pool")
            result["t1_sample"] = discovery_kwargs.get("t1_sample")
            result["escalate_margin"] = discovery_kwargs.get(
                "escalate_margin"
            )
            result["sr_cascade_fire_sample_top_k"] = discovery_kwargs.get(
                "sr_cascade_fire_sample_top_k"
            )
            result["sr_cascade_fire_sample_top_k_per_payload"] = bool(
                discovery_kwargs.get("sr_cascade_fire_sample_top_k_per_payload")
            )
            result["sr_cascade_fire_family_ban_top_m"] = discovery_kwargs.get(
                "sr_cascade_fire_family_ban_top_m"
            )
            result["sr_cascade_fire_protect_mul_mode"] = discovery_kwargs.get(
                "sr_cascade_fire_protect_mul_mode"
            )
            result["sr_cascade_fire_decode_deadline_s"] = discovery_kwargs.get(
                "sr_cascade_fire_decode_deadline_s"
            )
            result["sr_cascade_fire_max_fires"] = discovery_kwargs.get(
                "sr_cascade_fire_max_fires"
            )
            result["sr_cascade_fire_gate_dedup"] = discovery_kwargs.get(
                "sr_cascade_fire_gate_dedup"
            )
            result["sr_cascade_fire_wall_cap_s"] = discovery_kwargs.get(
                "sr_cascade_fire_wall_cap_s"
            )
            result["sr_cascade_fire_confirm_halt"] = discovery_kwargs.get(
                "sr_cascade_fire_confirm_halt"
            )
            result["sr_cascade_parity_legacy_mode"] = discovery_kwargs.get(
                "sr_cascade_parity_legacy_mode"
            )
            result["g8cr_fire_ledger_json"] = discovery_kwargs.get(
                "g8cr_fire_ledger_json"
            )
            result["fire_capture_dir"] = discovery_kwargs.get(
                "fire_capture_dir"
            )
            result["replay_points_npz"] = discovery_kwargs.get(
                "replay_points_npz"
            )
            result["replay_bans_json"] = discovery_kwargs.get(
                "replay_bans_json"
            )
            result["replay_bans_mode"] = discovery_kwargs.get(
                "replay_bans_mode"
            )
            result["replay_force_cascade_arm"] = bool(
                discovery_kwargs.get("replay_force_cascade_arm")
            )
            result["mfh_no_worse_escape_adopt"] = discovery_kwargs.get(
                "mfh_no_worse_escape_adopt"
            )
            result["mfh_sparse_escape"] = discovery_kwargs.get(
                "mfh_sparse_escape"
            )
            result["g8cr_fire_budget"] = discovery_kwargs.get(
                "g8cr_fire_budget"
            )
            result["admit_membership"] = discovery_kwargs.get(
                "admit_membership"
            )
            result["score_skip_threshold"] = discovery_kwargs.get(
                "score_skip_threshold"
            )
            result["score_skip_agg"] = discovery_kwargs.get(
                "score_skip_agg"
            )
            result["skip_cmp_b"] = discovery_kwargs.get(
                "skip_cmp_b"
            )
            result["mfh_fire_batch_width"] = discovery_kwargs.get(
                "mfh_fire_batch_width"
            )
            result["prelock2_capture_dir"] = discovery_kwargs.get(
                "prelock2_capture_dir"
            )
            result["pin_match_mode"] = discovery_kwargs.get(
                "pin_match_mode"
            )
            result["pin_replace_any"] = discovery_kwargs.get(
                "pin_replace_any"
            )
            result["min_keep_b"] = discovery_kwargs.get("min_keep_b")
            result["stub_bag_attach"] = discovery_kwargs.get(
                "stub_bag_attach"
            )
            result["stub_bag_precap"] = discovery_kwargs.get(
                "stub_bag_precap"
            )
            result["memo_member_exempt"] = discovery_kwargs.get(
                "memo_member_exempt", "off"
            )
            result["member_replay_cap"] = discovery_kwargs.get(
                "member_replay_cap"
            )
            result["g8cr_fire_payload_cap"] = discovery_kwargs.get(
                "g8cr_fire_payload_cap"
            )
            result["g8cr_refire_aic_floor"] = discovery_kwargs.get(
                "g8cr_refire_aic_floor"
            )
            result["g8cr_refire_max_per_key"] = discovery_kwargs.get(
                "g8cr_refire_max_per_key"
            )
            result["g8cr_refire_rounds"] = discovery_kwargs.get(
                "g8cr_refire_rounds"
            )
            result["g8cr_refire_pool_target"] = discovery_kwargs.get(
                "g8cr_refire_pool_target"
            )
            result["g8cr_refire_junk_token_ban"] = discovery_kwargs.get(
                "g8cr_refire_junk_token_ban"
            )
            result["g8cr_refire_noise_std"] = discovery_kwargs.get(
                "g8cr_refire_noise_std"
            )
            result["g8cr_refire_global_cap"] = discovery_kwargs.get(
                "g8cr_refire_global_cap"
            )
            result["condemn_adopted_families"] = discovery_kwargs.get(
                "condemn_adopted_families"
            )
            result["condemn_top_k"] = discovery_kwargs.get(
                "condemn_top_k"
            )
            result["condemn_cap"] = discovery_kwargs.get(
                "condemn_cap"
            )
            result["fire_redraw_retry_b"] = discovery_kwargs.get(
                "fire_redraw_retry_b"
            )
            result["fire_redraw_ladder_b"] = discovery_kwargs.get(
                "fire_redraw_ladder_b"
            )
            result["fire_redraw_max_per_fire_b"] = discovery_kwargs.get(
                "fire_redraw_max_per_fire_b"
            )
            result["fire_redraw_run_cap_b"] = discovery_kwargs.get(
                "fire_redraw_run_cap_b"
            )
            result["fire_redraw_whiff_b"] = discovery_kwargs.get(
                "fire_redraw_whiff_b"
            )
            result["fire_redraw_adopt_mode_b"] = discovery_kwargs.get(
                "fire_redraw_adopt_mode_b"
            )
            result["fire_redraw_adopt_margin_b"] = discovery_kwargs.get(
                "fire_redraw_adopt_margin_b"
            )
            result["noisy_redraw_adopt_floor"] = discovery_kwargs.get(
                "noisy_redraw_adopt_floor"
            )
            result["noisy_redraw_adopt_floor_k"] = discovery_kwargs.get(
                "noisy_redraw_adopt_floor_k"
            )
            result["final_pick_b"] = discovery_kwargs.get(
                "final_pick_b"
            )
            result["final_pick_margin"] = discovery_kwargs.get(
                "final_pick_margin"
            )
            result["noisy_final_pick_trigger"] = discovery_kwargs.get(
                "noisy_final_pick_trigger"
            )
            result["noisy_wrap_atom_poly_trigger"] = discovery_kwargs.get(
                "noisy_wrap_atom_poly_trigger"
            )
            result["noisy_wrap_atom_poly_degree"] = discovery_kwargs.get(
                "noisy_wrap_atom_poly_degree"
            )
            result["noisy_wrap_atom_poly_scope"] = discovery_kwargs.get(
                "noisy_wrap_atom_poly_scope"
            )
            result["sibling_seed_mode"] = discovery_kwargs.get(
                "sibling_seed_mode"
            )
            result["noisy_sibling_star_seed_mode"] = discovery_kwargs.get(
                "noisy_sibling_star_seed_mode"
            )
            result["noisy_sibling_aic_floor_mode"] = discovery_kwargs.get(
                "noisy_sibling_aic_floor_mode"
            )
            result["noisy_sibling_aic_floor_rho"] = discovery_kwargs.get(
                "noisy_sibling_aic_floor_rho"
            )
            result["seed_max_degree"] = discovery_kwargs.get(
                "seed_max_degree"
            )
            result["seed_scope_b"] = discovery_kwargs.get(
                "seed_scope_b"
            )
            result["sibling_stray_floor_tau"] = discovery_kwargs.get(
                "sibling_stray_floor_tau"
            )
            result["face_fit_mask_m"] = discovery_kwargs.get(
                "face_fit_mask_m"
            )
            result["face_fit_trigger_tau"] = discovery_kwargs.get(
                "face_fit_trigger_tau"
            )
            result["face_fit_estimator"] = discovery_kwargs.get(
                "face_fit_estimator"
            )
            result["noisy_refit_estimator"] = discovery_kwargs.get(
                "noisy_refit_estimator"
            )
            result["noisy_refit_c_mode"] = discovery_kwargs.get(
                "noisy_refit_c_mode"
            )
            result["noisy_refit_one_basis_policy"] = discovery_kwargs.get(
                "noisy_refit_one_basis_policy"
            )
            result["bandproj_score_band_project"] = discovery_kwargs.get(
                "bandproj_score_band_project"
            )
            result["bandproj_score_band_min_kc"] = discovery_kwargs.get(
                "bandproj_score_band_min_kc"
            )
            result["noisy_column_band_project"] = discovery_kwargs.get(
                "noisy_column_band_project"
            )
            result["bandproj_alphabet_poly_prune_max_drops"] = discovery_kwargs.get(
                "bandproj_alphabet_poly_prune_max_drops"
            )
            result["bandproj_alphabet_poly_prune_min_keep"] = discovery_kwargs.get(
                "bandproj_alphabet_poly_prune_min_keep"
            )
            result["redraw_run_seed"] = discovery_kwargs.get(
                "redraw_run_seed"
            )
            result["first_fire_enrich"] = discovery_kwargs.get(
                "first_fire_enrich"
            )
            result["first_fire_samples"] = discovery_kwargs.get(
                "first_fire_samples"
            )
            result["first_fire_point_seed"] = discovery_kwargs.get(
                "first_fire_point_seed"
            )
            result["fire_canonical_repin_ps"] = discovery_kwargs.get(
                "fire_canonical_repin_ps"
            )
            result["fire_repin_scope"] = discovery_kwargs.get("fire_repin_scope")
            result["sr_cascade_fire_residual_deflate"] = discovery_kwargs.get(
                "sr_cascade_fire_residual_deflate"
            )
            result["sr_cascade_fire_residual_deflate_base"] = discovery_kwargs.get(
                "sr_cascade_fire_residual_deflate_base"
            )
            result["sr_cascade_fire_residual_deflate_max_peels"] = discovery_kwargs.get(
                "sr_cascade_fire_residual_deflate_max_peels"
            )
            result["sr_cascade_resimplify_after_re_bfgs"] = discovery_kwargs.get(
                "sr_cascade_resimplify_after_re_bfgs"
            )
            result["sr_diversity_boost_rounds"] = discovery_kwargs.get("sr_diversity_boost_rounds")
            result["sr_diversity_boost_pool_target"] = discovery_kwargs.get("sr_diversity_boost_pool_target")
            result["sr_diversity_boost_stagnation_exit_patience"] = discovery_kwargs.get(
                "sr_diversity_boost_stagnation_exit_patience"
            )
            result["sr_max_generated_len"] = discovery_kwargs.get("sr_max_generated_len")
            result["sr_diversity_boost_score_noise_std"] = discovery_kwargs.get(
                "sr_diversity_boost_score_noise_std"
            )
            result["sr_diversity_boost_family_mode"] = discovery_kwargs.get(
                "sr_diversity_boost_family_mode"
            )
            result["sr_diversity_boost_seed_anywhere_ops"] = discovery_kwargs.get(
                "sr_diversity_boost_seed_anywhere_ops"
            )
            result["sr_diversity_boost_anywhere_penalty"] = discovery_kwargs.get(
                "sr_diversity_boost_anywhere_penalty"
            )
            result["live_sat_anywhere_b"] = discovery_kwargs.get(
                "live_sat_anywhere_b"
            )
            result["sat_share_threshold"] = discovery_kwargs.get(
                "sat_share_threshold"
            )
            result["sat_anywhere_penalty"] = discovery_kwargs.get(
                "sat_anywhere_penalty"
            )
            result["sat_scope_b"] = discovery_kwargs.get("sat_scope_b")
            result["dump_decode_payload"] = discovery_kwargs.get(
                "dump_decode_payload"
            )
            result["armed_merge"] = discovery_kwargs.get("armed_merge")
            result["sr_diversity_boost_family_ban_top_m"] = discovery_kwargs.get(
                "sr_diversity_boost_family_ban_top_m"
            )
            result["sr_diversity_boost_protect_mul_mode"] = discovery_kwargs.get(
                "sr_diversity_boost_protect_mul_mode"
            )
            result["sr_diversity_boost_candidate_census"] = discovery_kwargs.get(
                "sr_diversity_boost_candidate_census"
            )
            result["sr_diversity_boost_census_top_k"] = discovery_kwargs.get(
                "sr_diversity_boost_census_top_k"
            )
            result["sr_diversity_boost_census_term_names"] = discovery_kwargs.get(
                "sr_diversity_boost_census_term_names"
            )
            result["sr_diversity_boost_postpool_ledger"] = discovery_kwargs.get(
                "sr_diversity_boost_postpool_ledger"
            )
            result["sr_census_sibling_refit"] = discovery_kwargs.get(
                "sr_census_sibling_refit"
            )
            result["sr_census_sibling_trigger"] = discovery_kwargs.get(
                "sr_census_sibling_trigger"
            )
            result["sr_census_refit_adopt_aic_mode"] = discovery_kwargs.get(
                "sr_census_refit_adopt_aic_mode"
            )
            result["sr_prefer_census_sibling_refit"] = discovery_kwargs.get(
                "sr_prefer_census_sibling_refit"
            )
            result["sr_census_sibling_strip_variants"] = discovery_kwargs.get(
                "sr_census_sibling_strip_variants"
            )
            result["sr_census_sibling_strip_variant_set"] = discovery_kwargs.get(
                "sr_census_sibling_strip_variant_set"
            )
            result["sr_census_sibling_strip_max_variants"] = discovery_kwargs.get(
                "sr_census_sibling_strip_max_variants"
            )
            result["sr_census_sibling_variant_ledger"] = discovery_kwargs.get(
                "sr_census_sibling_variant_ledger"
            )
            result["sr_census_sibling_harvest"] = discovery_kwargs.get(
                "sr_census_sibling_harvest"
            )
            result["sr_census_sibling_harvest_descend_ops"] = discovery_kwargs.get(
                "sr_census_sibling_harvest_descend_ops"
            )
            result["sr_census_sibling_harvest_binary_mode"] = discovery_kwargs.get(
                "sr_census_sibling_harvest_binary_mode"
            )
            result["refit_prune_mode"] = discovery_kwargs.get(
                "refit_prune_mode"
            )
            result["prune_max_drops"] = discovery_kwargs.get(
                "prune_max_drops"
            )
            result["prune_min_keep"] = discovery_kwargs.get(
                "prune_min_keep"
            )
            result["prune_improve_eps"] = discovery_kwargs.get(
                "prune_improve_eps"
            )
            result["n_episodes"] = discovery_kwargs.get("n_episodes")
            result["grid_index_mode"] = grid_index_mode
            result["use_full_grid_sampling"] = bool(use_full_grid_sampling)
            result["pde_name"] = pde_name
            result["sampler_filter_stats"] = sampler_stats
            result["cascade_stats"] = cascade_stats
            result["quorum_stats"] = dict(getattr(__import__("reinsympde.gt_free_quorum_halt", fromlist=["_"]), "LAST_QUORUM_STATS", None) or {})
            result["independence_confirm_farm"] = discovery_kwargs.get("independence_confirm_farm")
            result["fold_invariance_halt"] = discovery_kwargs.get("fold_invariance_halt")
            result["necessity_jackknife_halt"] = discovery_kwargs.get("necessity_jackknife_halt")
            result["refit_agreement_halt"] = discovery_kwargs.get("refit_agreement_halt")
            result["cra_enabled"] = discovery_kwargs.get("cra_enabled")
            result["support_coeff_agreement_halt"] = discovery_kwargs.get(
                "support_coeff_agreement_halt"
            )
            result["free_form_equivalence_halt"] = discovery_kwargs.get(
                "free_form_equivalence_halt"
            )
            result["margin_frontier_halt"] = discovery_kwargs.get(
                "margin_frontier_halt"
            )
            expr = result.get("expression")
            if expr:
                live_target_key = str(
                    discovery_kwargs.get("target_time_derivative") or "ut"
                ).lower()
                cfg = get_pde_equation_config(pde_name, live_target_key)
                expected = set(t.lower() for t in cfg["required_terms"])
                for ck in cfg.get("coefficients", {}):
                    expected.add(str(ck).lower())
                result["auto_eval_terms_ok_5pct"] = bool(
                    validate_expression_terms(expr, sorted(expected))
                )
                result["auto_eval_coeffs_ok_5pct"] = bool(
                    validate_expression_coefficients(
                        expr, pde_name, 0.05, target_key=live_target_key
                    )
                )
            else:
                result["auto_eval_terms_ok_5pct"] = False
                result["auto_eval_coeffs_ok_5pct"] = False
            if isinstance(result, dict):
                try:
                    import reinsympde.term_selection as _tsn_nrob

                    result.update(_tsn_nrob.nrob_census_job_fields())
                except Exception:
                    pass
            return result

    finally:
        payload = disarm_rl_phase_stamps()
        if payload is not None and not quiet:
            print(
                "wrote rl phase stamps: "
                f"attr={payload.get('attribution_frac')} "
                f"dominant_ool={payload.get('dominant_out_of_loop_phase')}",
                flush=True,
            )


