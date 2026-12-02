from __future__ import annotations

import ast
import copy
import json
import re
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from reinsympde.support_coeff_agreement_halt import (
    canonicalize_expression_to_support_coeffs,
    prune_negligible_support_coeffs,
)

LOG_TAG = "[margin-frontier-halt]"

LAST_MFH_STATS: dict = {}

_MFH_PORTFOLIO_SEEN: dict[str, set[str]] = {}

_MFH_SKELARCH_STORE: dict[str, dict] = {}
_MFH_SKELARCH_SEQ: int = 0

_MFH_HEAD_QUOTA_LEDGER = None
_MFH_SD_ACTIVE_RUNG: dict | None = None


_MANDATORY_STAT_KEYS = (
    "ingest_attempts",
    "ingest_kept",
    "ingest_merged",
    "ingest_eval_fails",
    "frontier_size",
    "mov_checks",
    "mov_hits",
    "consecutive_mov",
    "ablation_gate_attempts",
    "ablation_gate_passes",
    "ablation_gate_fails",
    "ablation_ops_tried",
    "ablation_ops_success",
    "mfh_halts",
    "diversify_retries_scheduled",
    "diversify_retries_blocked_budget",
    "diversify_retries_blocked_cap",
    "diversify_retries_completed",
    "diversify_term_set_charges",
    "diversify_global",
    "double_charge_blocks",
    "explore_s_charged",
    "sterile_frontier_events",
    "mfh_margin",
    "mfh_consecutive_n",
    "mfh_top_k",
    "mfh_distinct_corr",
    "mfh_ablation_min_degrade",
    "mfh_ablation_max_ops",
    "mfh_holdout_frac",
    "mfh_max_diversify_retries",
    "mfh_global_max_diversify_schedules",
    "mfh_max_eval_points",
    "mfh_min_eval_points",
    "mfh_retry_seed_stride",
    "mfh_fire_aic_rel_tol",
    "mfh_sparse_aic_slack",
    "mfh_sparse_evict_extra",
    "mfh_wall_budget_s",
    "mfh_residual_deflation_max",
    "mfh_wall_first_fire_frac",
    "mfh_wall_force_halt_frac",
    "sparse_canon_evictions",
    "sparse_evict_rearms",
    "mfh_wall_skip_diversify",
    "residual_deflation_scheduled",
    "residual_deflation_completed",
    "residual_deflation_ingest_kept",
    "residual_deflation_blocked_cap",
    "residual_debt_cleared",
    "residual_debt_escape_used",
    "mfh_wall_cost_degrades",
    "mfh_wall_force_halts",
    "mfh_wall_force_halt_checks",
    "mfh_wall_first_fire_deadline_hits",
    "mfh_predecode_ewma_alpha",
    "mfh_predecode_min_beam",
    "mfh_predecode_min_sample_top_k",
    "mfh_predecode_min_diversity_boost_rounds",
    "mfh_predecode_enable_early_exit",
    "mfh_predecode_safety_frac",
    "mfh_deflation_dup_corr",
    "mfh_deflation_force_keep",
    "mfh_deflation_base_diversity_boost",
    "mfh_sterile_cooldown_fires",
    "mfh_sterile_penalty",
    "mfh_sterile_max_entries",
    "predecode_shrinks",
    "predecode_skips",
    "predecode_early_exits",
    "residual_deflation_dup_rejects",
    "residual_deflation_force_keeps",
    "sterile_suppresses",
    "sterile_penalties_applied",
    "sterile_ledger_size",
    "quarantine_marks",
    "quarantine_halt_blocks",
    "quarantine_clears",
    "quarantine_displaced",
    "anti_skeleton_schedules",
    "anti_skeleton_escape_used",
    "mfh_ff_window_open",
    "mfh_ff_window_admits",
    "mfh_early_arm_fires",
    "halt_reason",
    "halt",
    "soft_sparse_demotes",
    "contested_mov_races",
    "contested_peer_mov_evals",
    "sparse_terminal_suppressed",
    "frontier_multiterm_count",
    "mfh_mt_peer_attempts",
    "deflation_peer_cascade_schedules",
    "deflation_peer_ingest_kept",
    "deflation_peer_compose_fails",
    "mfh_residual_dominance_halts",
    "diversity_boost_diet_inserts",
    "diversity_boost_diet_dedupes",
    "diversity_boost_diet_capped",
    "contested_peer_pending_ticks",
    "contested_peer_arbitrations",
    "contested_peer_deadline_fires",
    "contested_peer_wall_deadline_fires",
    "arb_pool_frontier_size",
    "arb_pool_demoted_size",
    "demoted_ledger_appends",
    "bus_ingest_attempts",
    "bus_ingest_kept",
    "bus_dedupes",
    "bus_diversity_boost_rejects",
    "beam_size",
    "best_joint_refit_hold_rel",
    "mfh_multi_anchor_beam",
    "mfh_beam_k",
    "mfh_joint_refit",
    "mfh_pending_deadline_attempts",
    "mfh_pending_deadline_wall_frac",
    "mfh_candidate_bus",
    "mfh_bus_rl_only",
    "mfh_rl_context",
    "mfh_arb_pool_demoted_quarantine_N",
    "mfh_scheduled_arb",
    "mfh_scheduled_arb_every_ingests",
    "scheduled_arb_fires",
    "scheduled_arb_pool_size",
    "scheduled_arb_pool_size_max",
    "scheduled_arb_demotes",
    "scheduled_arb_skips_lt2",
    "scheduled_arb_gate_rejects",
    "mfh_rl_term_prior",
    "mfh_rl_term_prior_lo",
    "mfh_rl_term_prior_hi",
    "mfh_ablation_demote_n",
    "mfh_ablation_demote_max_per_run",
    "rl_term_prior_updates",
    "rl_term_prior_bonus_events",
    "rl_term_prior_malus_events",
    "ablation_fail_demotes",
    "ablation_fail_demote_blocked_cap",
    "ablation_fail_streak_max",
    "mfh_offdist_checks",
    "mfh_offdist_passes",
    "mfh_offdist_refusals",
    "mfh_offdist_stand_downs",
    "mfh_offdist_skipped_no_axis",
    "mfh_offdist_last_hold_rel",
    "mfh_offdist_last_in_rel",
    "mfh_offdist_last_degrade_ratio",
    "mfh_offdist_last_refused",
    "mfh_offdist_check_log",
    "mfh_symmetry_checks",
    "mfh_symmetry_passes",
    "mfh_symmetry_refusals",
    "mfh_symmetry_stand_downs",
    "mfh_symmetry_skipped_no_coord",
    "mfh_symmetry_last_base_rel",
    "mfh_symmetry_last_shift_rel",
    "mfh_symmetry_last_degrade_ratio",
    "mfh_symmetry_last_refused",
    "mfh_symmetry_check_log",
    "mfh_symmetry_stand_down_run",
    "mfh_symmetry_refused_skels",
    "mfh_symmetry_refuse_rehits",
    "mfh_loto_checks",
    "mfh_loto_prunes",
    "mfh_loto_refusals",
    "mfh_loto_reemerge_hits",
    "mfh_loto_decodes",
    "mfh_loto_diversity_boost_inserts",
    "mfh_loto_diversity_boost_expired",
    "mfh_loto_stall_escalations",
    "mfh_loto_subset_probes_scheduled",
    "mfh_loto_subset_probes_executed",
    "mfh_loto_confirm_checks",
    "mfh_loto_confirm_refusals",
    "mfh_loto_escalate_eval_fails",
    "mfh_loto_probe_results_ingested",
    "mfh_loto_probe_result_crowns",
    "mfh_loto_dynres_confirms",
    "mfh_loto_dynres_refusals",
    "mfh_loto_episode_top_drains",
    "mfh_loto_soft_wall_hits",
    "mfh_loto_soft_wall_halts",
    "mfh_wf_checks",
    "mfh_wf_confirms",
    "mfh_wf_refusals",
    "mfh_wf_stability_fails",
    "mfh_wf_tourney_refusals",
    "mfh_wf_fallback_dynres",
    "mfh_wf_leader_score",
    "mfh_wf_n_comparators",
    "ladder_rungs_started",
    "ladder_bans_inserted",
    "ladder_bans_capped",
    "ladder_early_exits",
    "ladder_exhausted",
    "ladder_family_bans_inserted",
    "ladder_family_rejects",
    "ladder_escalations",
    "ladder_exit_deferred",
    "ladder_deferred_reconfirmed",
    "ladder_ban_demotions",
    "ladder_early_exit_halts",
    "ladder_sr_bans_translated",
    "ladder_sr_ban_translate_fails",
    "ladder_first_token_bans_seeded",
    "ladder_rl_malus_events",
    "ladder_rl_coverage_bonuses",
    "ladder_no_growth_rungs",
    "portfolio_fires",
    "portfolio_draws_planned",
    "portfolio_draws_executed",
    "portfolio_draws_shrunk",
    "portfolio_pool_unique_skels",
    "portfolio_pool_dupe_skips",
    "portfolio_pool_nonlib_kept",
    "portfolio_refit_once_skips",
    "portfolio_halt_deferred",
    "portfolio_obligation_forced",
    "portfolio_obligation_planned",
    "portfolio_keep_reject_empty_key",
    "portfolio_keep_reject_no_group",
    "portfolio_keep_reject_simplify_none",
    "portfolio_keep_reject_empty_cands",
    "portfolio_keep_reject_banned",
    "portfolio_keep_reject_xrefit",
    "portfolio_keep_ban_exempted",
    "portfolio_keep_accept",
    "portfolio_decode_pf_active",
    "portfolio_decode_pf_missing",
    "portfolio_keep_calls",
    "portfolio_halt_gate_entries",
    "portfolio_xrefit_pass",
    "id_spread_rounds",
    "id_spread_kept_strata",
    "id_spread_halt_deferred",
    "id_spread_leader_xrefit_ok",
    "mfh_sample_portfolio",
    "mfh_portfolio_draws",
    "mfh_portfolio_seed_substride",
    "mfh_portfolio_cheap_beam",
    "mfh_portfolio_cheap_sample_top_k",
    "mfh_portfolio_min_draws",
    "mfh_identity_spread",
    "mfh_id_spread_strata",
    "mfh_id_spread_xrefit",
    "mfh_id_spread_xrefit_tol",
    "mfh_id_spread_xrefit_max_defers",
    "mfh_subset_descent",
    "mfh_sd_top_k",
    "mfh_sd_rung_wall_frac",
    "mfh_sd_include_full_superset",
    "mfh_sd_pruner",
    "mfh_head_quota",
    "mfh_head_quota_heads",
    "mfh_diversify_ban_top_m_schedule",
    "mfh_sd_phase_b",
    "mfh_sd_diversity_boost_rounds_cap",
    "mfh_sd_early_exit_on_confirm",
    "mfh_sd_micro_decode",
    "mfh_sd_micro_max_calls",
    "mfh_sd_micro_call_rounds",
    "mfh_sd_micro_call_est_s",
    "mfh_sd_micro_safety_frac",
    "mfh_sd_micro_beam_size",
    "mfh_sd_micro_pool_target",
    "sd_rungs_planned",
    "sd_rungs_run",
    "sd_pruner_rank",
    "sd_true_subset_rank",
    "sd_rung_accepts",
    "head_quota_rejects",
    "head_quota_diversity_boosts",
    "sd_early_exits",
    "sd_cache_hits",
    "sd_rung_of_accept",
    "sd_inline_simplify_used",
    "sd_simplify_cache_hits",
    "sd_inner_deadline_fired",
    "sd_decode_deadline_interrupts",
    "sd_rung_deadline_decode_skips",
    "sd_micro_calls_completed",
    "sd_micro_calls_budget_skips",
    "sd_micro_call_walls",
    "sd_micro_distinct_skels",
    "sd_micro_prephase_simplify_skips",
    "sd_micro_empty_aic_bypasses",
    "mfh_view_portfolio",
    "mfh_vp_views",
    "mfh_vp_micro_beam",
    "mfh_vp_micro_pool",
    "mfh_vp_micro_rounds",
    "mfh_vp_sterile_min_distinct",
    "mfh_vp_temp_ladder",
    "mfh_vp_temp_max_rungs",
    "mfh_vp_refit_pool",
    "mfh_vp_motif_cap",
    "mfh_vp_motif_decay_fires",
    "vp_fires",
    "vp_views_run",
    "vp_pool_size",
    "vp_pool_unique_skels",
    "vp_pool_nonlib_kept",
    "vp_sterile_pools",
    "vp_sterile_events",
    "vp_temp_rungs_used",
    "vp_refit_ok",
    "vp_refit_success",
    "vp_refit_fail",
    "vp_motif_bans",
    "vp_motif_diversity_boost_inserts",
    "vp_motif_diversity_boost_evictions",
    "mfh_residual_peel",
    "mfh_rp_bags",
    "mfh_rp_trunc_rel",
    "mfh_rp_accept_floor",
    "mfh_rp_max_stages",
    "mfh_rp_improve_min",
    "mfh_rp_motif_cap",
    "rp_fires",
    "rp_bags_run",
    "rp_stages_run",
    "rp_stages_accepted",
    "rp_round1_accepts",
    "rp_nonlib_kept",
    "rp_expand_truncates",
    "rp_junk_guard_halts",
    "rp_motif_diversity_boost_inserts",
    "rp_motif_diversity_boost_evictions",
    "rp_refit_ok",
    "rp_refit_fail",
    "rp_pool_size",
)


MFH_SOFT_SPARSE_RECOVERY_REASONS = frozenset(
    {
        "mfh_sparse_support",
        "mfh_sparse_demoted",
        "mfh_contested_peer_pending",
    }
)

MFH_LOCK78_RECOVERY_REASONS = (
    "mfh_sparse_leader_forbid_halt",
    "mfh_residual_incomplete",
    "mfh_quarantine_block",
    "mfh_sparse_support",
    "mfh_sparse_demoted",
    "mfh_contested_peer_pending",
)

MFH_PEER_DEFICIT_CONSIDER_REASONS = frozenset(
    {
        "mfh_contested_peer_pending",
        "mfh_sparse_support",
        "mfh_sparse_demoted",
        "mfh_sterile_frontier",
        "mfh_no_runner_up",
    }
)

MFH_STATS_KEYS = _MANDATORY_STAT_KEYS


def _bump(key: str, n: int | float = 1) -> None:
    global LAST_MFH_STATS
    if not LAST_MFH_STATS:
        return
    cur = LAST_MFH_STATS.get(key, 0)
    try:
        LAST_MFH_STATS[key] = type(cur)(cur + n) if cur is not None else n
    except Exception:
        LAST_MFH_STATS[key] = (0 if cur is None else cur) + n


@dataclass
class MarginFrontierHaltConfig:
    enabled: bool = False
    mfh_margin: float = 0.20
    mfh_consecutive_n: int = 2
    mfh_top_k: int = 5
    mfh_distinct_corr: float = 0.92
    mfh_ablation_min_degrade: float = 0.10
    mfh_ablation_max_ops: int = 8
    mfh_holdout_frac: float = 0.25
    mfh_max_diversify_retries: int = 3
    mfh_global_max_diversify_schedules: int = 6
    mfh_retry_seed_stride: int = 17
    mfh_fire_aic_rel_tol: float = 0.30
    mfh_min_eval_points: int = 16
    mfh_max_eval_points: int = 4096
    mfh_sparse_aic_slack: float = 1.0
    mfh_sparse_evict_extra: int = 1
    mfh_wall_budget_s: float | None = None
    mfh_residual_deflation_max: int = 1
    mfh_wall_first_fire_frac: float = 0.40
    mfh_wall_force_halt_frac: float = 0.90
    mfh_predecode_ewma_alpha: float = 0.3
    mfh_predecode_min_beam: int = 4
    mfh_predecode_min_sample_top_k: int = 1
    mfh_predecode_min_diversity_boost_rounds: int = 1
    mfh_predecode_enable_early_exit: bool = True
    mfh_predecode_safety_frac: float = 0.85
    mfh_deflation_dup_corr: float = 0.98
    mfh_deflation_force_keep: bool = True
    mfh_deflation_base_diversity_boost: bool = True
    mfh_deflation_peer_cascade: bool = True
    mfh_deflation_peer_max_rounds: int = 2
    mfh_residual_dominance_halt: bool = True
    mfh_rd_rel_thresh: float = 0.15
    mfh_rd_peer_margin: float = 0.05
    mfh_rd_mdl_stable_k: int = 2
    mfh_rd_mdl_lambda: float = 0.01
    mfh_rd_soft_wall_relax_k: bool = True
    mfh_rd_soft_wall_relax_margin: bool = True
    mfh_rd_soft_wall_relax_thresh: bool = False
    mfh_diversity_boost_diet: bool = True
    mfh_diversity_boost_max_insert_per_iter: int = 4
    mfh_diversity_boost_max_total: int = 64
    mfh_sterile_cooldown_fires: int = 2
    mfh_sterile_penalty: float = -0.5
    mfh_sterile_max_entries: int = 8
    mfh_multi_anchor_beam: bool = True
    mfh_beam_k: int = 2
    mfh_beam_max_k: int = 3
    mfh_beam_distinct_corr: float = 0.92
    mfh_joint_refit: bool = True
    mfh_pending_deadline_attempts: int = 4
    mfh_pending_arbitrate_on_expiry: bool = True
    mfh_pending_deadline_wall_frac: float = 0.5
    mfh_candidate_bus: bool = True
    mfh_bus_dedupe: bool = True
    mfh_bus_diversity_boost_at_boundary: bool = True
    mfh_bus_rl_only: bool = True
    mfh_rl_context: bool = False
    mfh_arb_pool_demoted_quarantine_N: int = 5
    mfh_scheduled_arb: bool = False
    mfh_scheduled_arb_every_ingests: int = 6
    mfh_scheduled_arb_wall_frac: float | None = None
    mfh_rl_term_prior: bool = False
    mfh_rl_term_prior_lo: float = 0.5
    mfh_rl_term_prior_hi: float = 2.0
    mfh_ablation_demote_n: int = 2
    mfh_ablation_demote_max_per_run: int = 3
    mfh_offdist_gate: bool = False
    mfh_offdist_frac: float = 0.15
    mfh_offdist_axis: str = "x"
    mfh_offdist_degrade_max: float = 1.5
    mfh_offdist_abs_slack: float = 0.05
    mfh_offdist_max_refusals: int = 3
    mfh_symmetry_gate: bool = False
    mfh_symmetry_axes: str = "x"
    mfh_symmetry_shift_frac: float = 0.25
    mfh_symmetry_degrade_max: float = 1.5
    mfh_symmetry_abs_slack: float = 0.05
    mfh_symmetry_max_refusals: int = 3
    mfh_loto_gate: bool = False
    mfh_loto_min_degrade: float = 0.10
    mfh_loto_max_drops: int = 8
    mfh_loto_reemerge_corr: float = 0.92
    mfh_loto_max_decodes: int = 2
    mfh_loto_diversity_boost_cap: int = 32
    mfh_loto_diversity_boost_decay: float = 0.9
    mfh_loto_diversity_boost_penalty: float = -0.5
    mfh_loto_stall_ticks: int = 3
    mfh_loto_confirm_on_no_prune: bool = True
    mfh_loto_max_refusals: int = 3
    mfh_loto_soft_wall_frac: float = 0.85
    mfh_confirm_backend: str = "dynres"
    mfh_wf_num_testfns: int = 24
    mfh_wf_tourney_margin: float = 0.02
    mfh_wf_stability_resamples: int = 4
    mfh_wf_coeff_stability_tol: float = 0.05
    mfh_diversity_boost_ladder: bool = False
    mfh_ladder_max_rungs: int = 3
    mfh_ladder_ban_top_m: int = 4
    mfh_ladder_ban_cap_total: int = 24
    mfh_ladder_rung_diversity_boost_rounds: str = "1,2,3"
    mfh_ladder_ban_fam_top_m: int = 2
    mfh_ladder_fam_ban_cap: int = 8
    mfh_ladder_min_rungs_before_exit: int = 2
    mfh_ladder_rounds_cap: int = 5
    mfh_ladder_seed_first_tokens: bool = True
    mfh_ladder_rl_malus: bool = True
    mfh_ladder_growth_escalation: bool = True
    mfh_sample_portfolio: bool = False
    mfh_portfolio_draws: int = 4
    mfh_portfolio_seed_substride: int = 7
    mfh_portfolio_cheap_beam: int = 2
    mfh_portfolio_cheap_sample_top_k: int = 2
    mfh_portfolio_min_draws: int = 2
    mfh_identity_spread: bool = False
    mfh_id_spread_strata: int = 0
    mfh_id_spread_xrefit: bool = True
    mfh_id_spread_xrefit_tol: float = 1e3
    mfh_id_spread_xrefit_max_defers: int = 2
    mfh_subset_descent: bool = False
    mfh_sd_top_k: int = 3
    mfh_sd_rung_wall_frac: float = 0.35
    mfh_sd_include_full_superset: bool = True
    mfh_sd_pruner: str = "lsq_stridge"
    mfh_head_quota: int = 0
    mfh_head_quota_heads: str = "arctan,cos,sin,tan,exp,log"
    mfh_diversify_ban_top_m_schedule: str | None = None
    mfh_sd_phase_b: bool = False
    mfh_sd_diversity_boost_rounds_cap: int = 0
    mfh_sd_early_exit_on_confirm: bool = True
    mfh_sd_micro_decode: bool = False
    mfh_sd_micro_max_calls: int = 6
    mfh_sd_micro_call_rounds: int = 1
    mfh_sd_micro_call_est_s: float = 4.0
    mfh_sd_micro_safety_frac: float = 1.15
    mfh_sd_micro_beam_size: int = 1
    mfh_sd_micro_pool_target: int = 4
    mfh_view_portfolio: bool = False
    mfh_vp_views: int = 6
    mfh_vp_micro_beam: int = 1
    mfh_vp_micro_pool: int = 4
    mfh_vp_micro_rounds: int = 1
    mfh_vp_sterile_min_distinct: int = 2
    mfh_vp_temp_ladder: str = "1.2,1.6,2.0"
    mfh_vp_temp_max_rungs: int = 3
    mfh_vp_refit_pool: bool = True
    mfh_vp_motif_cap: int = 16
    mfh_vp_motif_decay_fires: int = 8
    mfh_residual_peel: bool = False
    mfh_rp_bags: int = 4
    mfh_rp_trunc_rel: float = 1e-2
    mfh_rp_accept_floor: float = 0.05
    mfh_rp_max_stages: int = 3
    mfh_rp_improve_min: float = 0.10
    mfh_rp_motif_cap: int = 16
    mfh_noref_refit_top_k: int = 0
    mfh_noref_refit_order: str = "mse_rank"
    mfh_skelarch: bool = False
    mfh_skelarch_cap: int = 64
    mfh_skelarch_refit_top_k: int = 6
    mfh_skelarch_order: str = "mse_rank"
    mfh_skelarch_max_halt_defers: int = 2

    def __post_init__(self) -> None:
        if not self.enabled:
            return
        if not (0.0 < float(self.mfh_holdout_frac) <= 0.5):
            raise ValueError("mfh_holdout_frac must be in (0, 0.5]")
        if float(self.mfh_margin) <= 0.0:
            raise ValueError("mfh_margin must be > 0")
        if int(self.mfh_consecutive_n) < 1:
            raise ValueError("mfh_consecutive_n must be >= 1")
        if int(self.mfh_top_k) < 2:
            raise ValueError("mfh_top_k must be >= 2")
        if not (0.0 < float(self.mfh_distinct_corr) <= 1.0):
            raise ValueError("mfh_distinct_corr must be in (0, 1]")
        if float(self.mfh_ablation_min_degrade) <= 0.0:
            raise ValueError("mfh_ablation_min_degrade must be > 0")
        if int(self.mfh_ablation_max_ops) < 1:
            raise ValueError("mfh_ablation_max_ops must be >= 1")
        if int(self.mfh_max_diversify_retries) not in (1, 2, 3):
            raise ValueError(
                "mfh_max_diversify_retries must be in {1,2,3} "
                f"(got {self.mfh_max_diversify_retries})"
            )
        if int(self.mfh_global_max_diversify_schedules) < 1:
            raise ValueError("mfh_global_max_diversify_schedules must be >= 1")
        if int(self.mfh_min_eval_points) < 8:
            raise ValueError("mfh_min_eval_points must be >= 8")
        if int(self.mfh_max_eval_points) < int(self.mfh_min_eval_points):
            raise ValueError("mfh_max_eval_points must be >= mfh_min_eval_points")
        if int(self.mfh_retry_seed_stride) < 1:
            raise ValueError("mfh_retry_seed_stride must be >= 1")
        if float(self.mfh_fire_aic_rel_tol) <= 0.0:
            raise ValueError("mfh_fire_aic_rel_tol must be > 0")
        if float(self.mfh_sparse_aic_slack) < 0.0:
            raise ValueError("mfh_sparse_aic_slack must be >= 0")
        if int(self.mfh_sparse_evict_extra) not in (0, 1):
            raise ValueError(
                "mfh_sparse_evict_extra must be in {0,1} "
                f"(got {self.mfh_sparse_evict_extra})"
            )
        if self.mfh_wall_budget_s is not None and float(self.mfh_wall_budget_s) <= 0.0:
            raise ValueError("mfh_wall_budget_s must be > 0 when set")
        if int(self.mfh_residual_deflation_max) not in (0, 1, 2):
            raise ValueError(
                "mfh_residual_deflation_max must be in {0,1,2} "
                f"(got {self.mfh_residual_deflation_max})"
            )
        if not (0.0 < float(self.mfh_wall_first_fire_frac) < 1.0):
            raise ValueError("mfh_wall_first_fire_frac must be in (0,1)")
        if not (0.0 < float(self.mfh_wall_force_halt_frac) <= 1.0):
            raise ValueError("mfh_wall_force_halt_frac must be in (0,1]")
        if float(self.mfh_wall_force_halt_frac) <= float(self.mfh_wall_first_fire_frac):
            raise ValueError(
                "mfh_wall_force_halt_frac must be > mfh_wall_first_fire_frac"
            )
        if not (0.0 < float(self.mfh_predecode_ewma_alpha) <= 1.0):
            raise ValueError("mfh_predecode_ewma_alpha must be in (0,1]")
        if int(self.mfh_predecode_min_beam) < 1:
            raise ValueError("mfh_predecode_min_beam must be >= 1")
        if int(self.mfh_predecode_min_sample_top_k) < 1:
            raise ValueError("mfh_predecode_min_sample_top_k must be >= 1")
        if int(self.mfh_predecode_min_diversity_boost_rounds) < 0:
            raise ValueError("mfh_predecode_min_diversity_boost_rounds must be >= 0")
        if not (0.0 < float(self.mfh_predecode_safety_frac) <= 1.0):
            raise ValueError("mfh_predecode_safety_frac must be in (0,1]")
        if not (0.0 < float(self.mfh_deflation_dup_corr) <= 1.0):
            raise ValueError("mfh_deflation_dup_corr must be in (0,1]")
        if int(self.mfh_deflation_peer_max_rounds) < 1:
            raise ValueError("mfh_deflation_peer_max_rounds must be >= 1")
        if float(self.mfh_rd_rel_thresh) <= 0.0:
            raise ValueError("mfh_rd_rel_thresh must be > 0")
        if float(self.mfh_rd_peer_margin) < 0.0:
            raise ValueError("mfh_rd_peer_margin must be >= 0")
        if int(self.mfh_rd_mdl_stable_k) < 1:
            raise ValueError("mfh_rd_mdl_stable_k must be >= 1")
        if float(self.mfh_rd_mdl_lambda) < 0.0:
            raise ValueError("mfh_rd_mdl_lambda must be >= 0")
        if int(self.mfh_diversity_boost_max_insert_per_iter) < 1:
            raise ValueError("mfh_diversity_boost_max_insert_per_iter must be >= 1")
        if int(self.mfh_diversity_boost_max_total) < 1:
            raise ValueError("mfh_diversity_boost_max_total must be >= 1")
        if int(self.mfh_sterile_cooldown_fires) < 1:
            raise ValueError("mfh_sterile_cooldown_fires must be >= 1")
        if int(self.mfh_sterile_max_entries) < 1 or int(self.mfh_sterile_max_entries) > 8:
            raise ValueError("mfh_sterile_max_entries must be in [1,8]")
        if int(self.mfh_beam_k) not in (2, 3):
            raise ValueError(
                "mfh_beam_k must be in {2,3} "
                f"(got {self.mfh_beam_k})"
            )
        if int(self.mfh_beam_k) > int(self.mfh_beam_max_k):
            raise ValueError("mfh_beam_k must be <= mfh_beam_max_k")
        if int(self.mfh_beam_max_k) < 1 or int(self.mfh_beam_max_k) > 3:
            raise ValueError("mfh_beam_max_k must be in [1,3]")
        if not (0.0 < float(self.mfh_beam_distinct_corr) <= 1.0):
            raise ValueError("mfh_beam_distinct_corr must be in (0, 1]")
        if int(self.mfh_pending_deadline_attempts) < 1:
            raise ValueError("mfh_pending_deadline_attempts must be >= 1")
        if not (0.0 < float(self.mfh_pending_deadline_wall_frac) <= 1.0):
            raise ValueError("mfh_pending_deadline_wall_frac must be in (0,1]")
        if float(self.mfh_pending_deadline_wall_frac) >= float(
            self.mfh_wall_force_halt_frac
        ):
            raise ValueError(
                "mfh_pending_deadline_wall_frac must be < mfh_wall_force_halt_frac "
                "so arb can fire before force-halt"
            )
        if int(self.mfh_arb_pool_demoted_quarantine_N) < 1:
            raise ValueError("mfh_arb_pool_demoted_quarantine_N must be >= 1")
        if bool(getattr(self, "mfh_scheduled_arb", False)):
            if int(self.mfh_scheduled_arb_every_ingests) < 1:
                raise ValueError(
                    "mfh_scheduled_arb_every_ingests must be >= 1 when "
                    "mfh_scheduled_arb is True"
                )
            wf = getattr(self, "mfh_scheduled_arb_wall_frac", None)
            if wf is not None and not (0.0 < float(wf) <= 1.0):
                raise ValueError(
                    "mfh_scheduled_arb_wall_frac must be in (0,1] or None"
                )
        if float(self.mfh_rl_term_prior_lo) <= 0.0:
            raise ValueError("mfh_rl_term_prior_lo must be > 0")
        if float(self.mfh_rl_term_prior_hi) < float(self.mfh_rl_term_prior_lo):
            raise ValueError("mfh_rl_term_prior_hi must be >= mfh_rl_term_prior_lo")
        if int(self.mfh_ablation_demote_n) < 1:
            raise ValueError("mfh_ablation_demote_n must be >= 1")
        if int(self.mfh_ablation_demote_max_per_run) not in (1, 2, 3):
            raise ValueError(
                "mfh_ablation_demote_max_per_run must be in {1,2,3} "
                f"(got {self.mfh_ablation_demote_max_per_run})"
            )
        if not (0.0 < float(self.mfh_offdist_frac) <= 0.5):
            raise ValueError("mfh_offdist_frac must be in (0, 0.5]")
        if float(self.mfh_offdist_degrade_max) < 1.0:
            raise ValueError("mfh_offdist_degrade_max must be >= 1.0")
        if float(self.mfh_offdist_abs_slack) < 0.0:
            raise ValueError("mfh_offdist_abs_slack must be >= 0")
        if int(self.mfh_offdist_max_refusals) < 1:
            raise ValueError("mfh_offdist_max_refusals must be >= 1")
        if not (0.0 < float(self.mfh_symmetry_shift_frac) <= 0.5):
            raise ValueError("mfh_symmetry_shift_frac must be in (0, 0.5]")
        if float(self.mfh_symmetry_degrade_max) < 1.0:
            raise ValueError("mfh_symmetry_degrade_max must be >= 1.0")
        if float(self.mfh_symmetry_abs_slack) < 0.0:
            raise ValueError("mfh_symmetry_abs_slack must be >= 0")
        if int(self.mfh_symmetry_max_refusals) < 1:
            raise ValueError("mfh_symmetry_max_refusals must be >= 1")
        _mfh_symmetry_parse_axes(self.mfh_symmetry_axes)
        if float(self.mfh_loto_min_degrade) <= 0.0:
            raise ValueError("mfh_loto_min_degrade must be > 0")
        if int(self.mfh_loto_max_drops) < 1:
            raise ValueError("mfh_loto_max_drops must be >= 1")
        if not (0.0 < float(self.mfh_loto_reemerge_corr) <= 1.0):
            raise ValueError("mfh_loto_reemerge_corr must be in (0, 1]")
        if int(self.mfh_loto_max_decodes) < 0:
            raise ValueError("mfh_loto_max_decodes must be >= 0")
        if int(self.mfh_loto_diversity_boost_cap) < 1:
            raise ValueError("mfh_loto_diversity_boost_cap must be >= 1")
        if not (0.0 < float(self.mfh_loto_diversity_boost_decay) <= 1.0):
            raise ValueError("mfh_loto_diversity_boost_decay must be in (0, 1]")
        if int(self.mfh_loto_max_refusals) < 1:
            raise ValueError("mfh_loto_max_refusals must be >= 1")
        if bool(getattr(self, "mfh_loto_gate", False)):
            if int(self.mfh_loto_stall_ticks) < 1:
                raise ValueError("mfh_loto_stall_ticks must be >= 1 when mfh_loto_gate")
        if not (0.0 < float(self.mfh_loto_soft_wall_frac) <= 1.0):
            raise ValueError("mfh_loto_soft_wall_frac must be in (0, 1]")
        backend = str(getattr(self, "mfh_confirm_backend", "dynres") or "dynres")
        if backend not in {"dynres", "weakform"}:
            raise ValueError(
                "mfh_confirm_backend must be in {'dynres','weakform'} "
                f"(got {self.mfh_confirm_backend!r})"
            )
        self.mfh_confirm_backend = backend
        if int(self.mfh_wf_num_testfns) < 4:
            raise ValueError("mfh_wf_num_testfns must be >= 4")
        if not (0.0 <= float(self.mfh_wf_tourney_margin) < 0.5):
            raise ValueError("mfh_wf_tourney_margin must be in [0, 0.5)")
        if int(self.mfh_wf_stability_resamples) < 2:
            raise ValueError("mfh_wf_stability_resamples must be >= 2")
        if not (0.0 < float(self.mfh_wf_coeff_stability_tol) <= 0.5):
            raise ValueError("mfh_wf_coeff_stability_tol must be in (0, 0.5]")
        if int(self.mfh_portfolio_draws) < 1:
            raise ValueError("mfh_portfolio_draws must be >= 1")
        if int(self.mfh_portfolio_seed_substride) < 1:
            raise ValueError("mfh_portfolio_seed_substride must be >= 1")
        if int(self.mfh_portfolio_cheap_beam) < 1:
            raise ValueError("mfh_portfolio_cheap_beam must be >= 1")
        if int(self.mfh_portfolio_cheap_sample_top_k) < 1:
            raise ValueError("mfh_portfolio_cheap_sample_top_k must be >= 1")
        if not (
            1
            <= int(self.mfh_portfolio_min_draws)
            <= int(self.mfh_portfolio_draws)
        ):
            raise ValueError(
                "mfh_portfolio_min_draws must satisfy "
                "1 <= min_draws <= mfh_portfolio_draws"
            )
        if int(self.mfh_id_spread_strata) < 0:
            raise ValueError("mfh_id_spread_strata must be >= 0")
        if float(self.mfh_id_spread_xrefit_tol) <= 0.0:
            raise ValueError("mfh_id_spread_xrefit_tol must be > 0")
        if int(self.mfh_id_spread_xrefit_max_defers) < 0:
            raise ValueError("mfh_id_spread_xrefit_max_defers must be >= 0")
        if int(self.mfh_sd_top_k) < 1:
            raise ValueError("mfh_sd_top_k must be >= 1")
        if not (0.0 < float(self.mfh_sd_rung_wall_frac) <= 1.0):
            raise ValueError("mfh_sd_rung_wall_frac must be in (0, 1]")
        pruner = str(getattr(self, "mfh_sd_pruner", "lsq_stridge") or "lsq_stridge")
        if pruner not in {"lsq_stridge", "lsq_aic"}:
            raise ValueError(
                "mfh_sd_pruner must be in {'lsq_stridge','lsq_aic'} "
                f"(got {self.mfh_sd_pruner!r})"
            )
        self.mfh_sd_pruner = pruner
        if int(self.mfh_head_quota) < 0:
            raise ValueError("mfh_head_quota must be >= 0")
        _mfh_parse_diversify_ban_top_m_schedule(
            getattr(self, "mfh_diversify_ban_top_m_schedule", None)
        )
        if int(self.mfh_sd_diversity_boost_rounds_cap) < 0:
            raise ValueError("mfh_sd_diversity_boost_rounds_cap must be >= 0")
        if int(self.mfh_sd_micro_max_calls) < 1:
            raise ValueError("mfh_sd_micro_max_calls must be >= 1")
        if int(self.mfh_sd_micro_call_rounds) < 1:
            raise ValueError("mfh_sd_micro_call_rounds must be >= 1")
        if float(self.mfh_sd_micro_call_est_s) <= 0.0:
            raise ValueError("mfh_sd_micro_call_est_s must be > 0")
        if float(self.mfh_sd_micro_safety_frac) < 1.0:
            raise ValueError("mfh_sd_micro_safety_frac must be >= 1.0")
        if int(self.mfh_sd_micro_beam_size) < 1:
            raise ValueError("mfh_sd_micro_beam_size must be >= 1")
        if int(self.mfh_sd_micro_pool_target) < 1:
            raise ValueError("mfh_sd_micro_pool_target must be >= 1")
        if int(self.mfh_vp_views) < 1:
            raise ValueError("mfh_vp_views must be >= 1")
        if int(self.mfh_vp_micro_beam) < 1:
            raise ValueError("mfh_vp_micro_beam must be >= 1")
        if int(self.mfh_vp_micro_pool) < 1:
            raise ValueError("mfh_vp_micro_pool must be >= 1")
        if int(self.mfh_vp_micro_rounds) < 1:
            raise ValueError("mfh_vp_micro_rounds must be >= 1")
        if int(self.mfh_vp_sterile_min_distinct) < 0:
            raise ValueError("mfh_vp_sterile_min_distinct must be >= 0")
        if int(self.mfh_vp_temp_max_rungs) < 0:
            raise ValueError("mfh_vp_temp_max_rungs must be >= 0")
        if int(self.mfh_vp_motif_cap) < 1:
            raise ValueError("mfh_vp_motif_cap must be >= 1")
        if int(self.mfh_vp_motif_decay_fires) < 1:
            raise ValueError("mfh_vp_motif_decay_fires must be >= 1")
        if int(self.mfh_rp_bags) < 1:
            raise ValueError("mfh_rp_bags must be >= 1")
        if float(self.mfh_rp_trunc_rel) <= 0.0:
            raise ValueError("mfh_rp_trunc_rel must be > 0")
        if float(self.mfh_rp_accept_floor) < 0.0:
            raise ValueError("mfh_rp_accept_floor must be >= 0")
        if int(self.mfh_rp_max_stages) < 1:
            raise ValueError("mfh_rp_max_stages must be >= 1")
        if float(self.mfh_rp_improve_min) < 0.0:
            raise ValueError("mfh_rp_improve_min must be >= 0")
        if int(self.mfh_rp_motif_cap) < 1:
            raise ValueError("mfh_rp_motif_cap must be >= 1")
        if bool(getattr(self, "mfh_view_portfolio", False)):
            self.mfh_subset_descent = False
        if bool(getattr(self, "mfh_residual_peel", False)):
            self.mfh_subset_descent = False
        _mfh_sd_parse_quota_heads(self.mfh_head_quota_heads)


def _mfh_symmetry_parse_axes(axes: str | None) -> list[str]:
    raw = str(axes if axes is not None else "x")
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("mfh_symmetry_axes must be a nonempty subset of {x,t}")
    allowed = {"x", "t"}
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        if p not in allowed:
            raise ValueError(
                "mfh_symmetry_axes must be a nonempty subset of {x,t} "
                f"(got {axes!r})"
            )
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def build_mfh_config(
    *,
    enabled: bool = False,
    mfh_margin: float = 0.20,
    mfh_consecutive_n: int = 2,
    mfh_top_k: int = 5,
    mfh_distinct_corr: float = 0.92,
    mfh_ablation_min_degrade: float = 0.10,
    mfh_ablation_max_ops: int = 8,
    mfh_holdout_frac: float = 0.25,
    mfh_max_diversify_retries: int = 3,
    mfh_global_max_diversify_schedules: int = 6,
    mfh_retry_seed_stride: int = 17,
    mfh_fire_aic_rel_tol: float = 0.30,
    mfh_min_eval_points: int = 16,
    mfh_max_eval_points: int = 4096,
    mfh_sparse_aic_slack: float = 1.0,
    mfh_sparse_evict_extra: int = 1,
    mfh_wall_budget_s: float | None = None,
    mfh_residual_deflation_max: int = 1,
    mfh_wall_first_fire_frac: float = 0.40,
    mfh_wall_force_halt_frac: float = 0.90,
    mfh_predecode_ewma_alpha: float = 0.3,
    mfh_predecode_min_beam: int = 4,
    mfh_predecode_min_sample_top_k: int = 1,
    mfh_predecode_min_diversity_boost_rounds: int = 1,
    mfh_predecode_enable_early_exit: bool = True,
    mfh_predecode_safety_frac: float = 0.85,
    mfh_deflation_dup_corr: float = 0.98,
    mfh_deflation_force_keep: bool = True,
    mfh_deflation_base_diversity_boost: bool = True,
    mfh_deflation_peer_cascade: bool = True,
    mfh_deflation_peer_max_rounds: int = 2,
    mfh_residual_dominance_halt: bool = True,
    mfh_rd_rel_thresh: float = 0.15,
    mfh_rd_peer_margin: float = 0.05,
    mfh_rd_mdl_stable_k: int = 2,
    mfh_rd_mdl_lambda: float = 0.01,
    mfh_rd_soft_wall_relax_k: bool = True,
    mfh_rd_soft_wall_relax_margin: bool = True,
    mfh_rd_soft_wall_relax_thresh: bool = False,
    mfh_diversity_boost_diet: bool = True,
    mfh_diversity_boost_max_insert_per_iter: int = 4,
    mfh_diversity_boost_max_total: int = 64,
    mfh_sterile_cooldown_fires: int = 2,
    mfh_sterile_penalty: float = -0.5,
    mfh_sterile_max_entries: int = 8,
    mfh_multi_anchor_beam: bool = True,
    mfh_beam_k: int = 2,
    mfh_beam_max_k: int = 3,
    mfh_beam_distinct_corr: float = 0.92,
    mfh_joint_refit: bool = True,
    mfh_pending_deadline_attempts: int = 4,
    mfh_pending_arbitrate_on_expiry: bool = True,
    mfh_pending_deadline_wall_frac: float = 0.5,
    mfh_candidate_bus: bool = True,
    mfh_bus_dedupe: bool = True,
    mfh_bus_diversity_boost_at_boundary: bool = True,
    mfh_bus_rl_only: bool = True,
    mfh_rl_context: bool = False,
    mfh_arb_pool_demoted_quarantine_N: int = 5,
    mfh_scheduled_arb: bool = False,
    mfh_scheduled_arb_every_ingests: int = 6,
    mfh_scheduled_arb_wall_frac: float | None = None,
    mfh_rl_term_prior: bool = False,
    mfh_rl_term_prior_lo: float = 0.5,
    mfh_rl_term_prior_hi: float = 2.0,
    mfh_ablation_demote_n: int = 2,
    mfh_ablation_demote_max_per_run: int = 3,
    mfh_offdist_gate: bool = False,
    mfh_offdist_frac: float = 0.15,
    mfh_offdist_axis: str = "x",
    mfh_offdist_degrade_max: float = 1.5,
    mfh_offdist_abs_slack: float = 0.05,
    mfh_offdist_max_refusals: int = 3,
    mfh_symmetry_gate: bool = False,
    mfh_symmetry_axes: str = "x",
    mfh_symmetry_shift_frac: float = 0.25,
    mfh_symmetry_degrade_max: float = 1.5,
    mfh_symmetry_abs_slack: float = 0.05,
    mfh_symmetry_max_refusals: int = 3,
    mfh_loto_gate: bool = False,
    mfh_loto_min_degrade: float = 0.10,
    mfh_loto_max_drops: int = 8,
    mfh_loto_reemerge_corr: float = 0.92,
    mfh_loto_max_decodes: int = 2,
    mfh_loto_diversity_boost_cap: int = 32,
    mfh_loto_diversity_boost_decay: float = 0.9,
    mfh_loto_diversity_boost_penalty: float = -0.5,
    mfh_loto_stall_ticks: int = 3,
    mfh_loto_confirm_on_no_prune: bool = True,
    mfh_loto_max_refusals: int = 3,
    mfh_loto_soft_wall_frac: float = 0.85,
    mfh_confirm_backend: str = "dynres",
    mfh_wf_num_testfns: int = 24,
    mfh_wf_tourney_margin: float = 0.02,
    mfh_wf_stability_resamples: int = 4,
    mfh_wf_coeff_stability_tol: float = 0.05,
    mfh_diversity_boost_ladder: bool = False,
    mfh_ladder_max_rungs: int = 3,
    mfh_ladder_ban_top_m: int = 4,
    mfh_ladder_ban_cap_total: int = 24,
    mfh_ladder_rung_diversity_boost_rounds: str = "1,2,3",
    mfh_ladder_ban_fam_top_m: int = 2,
    mfh_ladder_fam_ban_cap: int = 8,
    mfh_ladder_min_rungs_before_exit: int = 2,
    mfh_ladder_rounds_cap: int = 5,
    mfh_ladder_seed_first_tokens: bool = True,
    mfh_ladder_rl_malus: bool = True,
    mfh_ladder_growth_escalation: bool = True,
    mfh_sample_portfolio: bool = False,
    mfh_portfolio_draws: int = 4,
    mfh_portfolio_seed_substride: int = 7,
    mfh_portfolio_cheap_beam: int = 2,
    mfh_portfolio_cheap_sample_top_k: int = 2,
    mfh_portfolio_min_draws: int = 2,
    mfh_identity_spread: bool = False,
    mfh_id_spread_strata: int = 0,
    mfh_id_spread_xrefit: bool = True,
    mfh_id_spread_xrefit_tol: float = 1e3,
    mfh_id_spread_xrefit_max_defers: int = 2,
    mfh_subset_descent: bool = False,
    mfh_sd_top_k: int = 3,
    mfh_sd_rung_wall_frac: float = 0.35,
    mfh_sd_include_full_superset: bool = True,
    mfh_sd_pruner: str = "lsq_stridge",
    mfh_head_quota: int = 0,
    mfh_head_quota_heads: str = "arctan,cos,sin,tan,exp,log",
    mfh_diversify_ban_top_m_schedule: str | None = None,
    mfh_sd_phase_b: bool = False,
    mfh_sd_diversity_boost_rounds_cap: int = 0,
    mfh_sd_early_exit_on_confirm: bool = True,
    mfh_sd_micro_decode: bool = False,
    mfh_sd_micro_max_calls: int = 6,
    mfh_sd_micro_call_rounds: int = 1,
    mfh_sd_micro_call_est_s: float = 4.0,
    mfh_sd_micro_safety_frac: float = 1.15,
    mfh_sd_micro_beam_size: int = 1,
    mfh_sd_micro_pool_target: int = 4,
    mfh_view_portfolio: bool = False,
    mfh_vp_views: int = 6,
    mfh_vp_micro_beam: int = 1,
    mfh_vp_micro_pool: int = 4,
    mfh_vp_micro_rounds: int = 1,
    mfh_vp_sterile_min_distinct: int = 2,
    mfh_vp_temp_ladder: str = "1.2,1.6,2.0",
    mfh_vp_temp_max_rungs: int = 3,
    mfh_vp_refit_pool: bool = True,
    mfh_vp_motif_cap: int = 16,
    mfh_vp_motif_decay_fires: int = 8,
    mfh_residual_peel: bool = False,
    mfh_rp_bags: int = 4,
    mfh_rp_trunc_rel: float = 1e-2,
    mfh_rp_accept_floor: float = 0.05,
    mfh_rp_max_stages: int = 3,
    mfh_rp_improve_min: float = 0.10,
    mfh_rp_motif_cap: int = 16,
    mfh_noref_refit_top_k: int = 0,
    mfh_noref_refit_order: str = "mse_rank",
    mfh_skelarch: bool = False,
    mfh_skelarch_cap: int = 64,
    mfh_skelarch_refit_top_k: int = 6,
    mfh_skelarch_order: str = "mse_rank",
    mfh_skelarch_max_halt_defers: int = 2,
) -> MarginFrontierHaltConfig:
    return MarginFrontierHaltConfig(
        enabled=bool(enabled),
        mfh_margin=float(mfh_margin),
        mfh_consecutive_n=int(mfh_consecutive_n),
        mfh_top_k=int(mfh_top_k),
        mfh_distinct_corr=float(mfh_distinct_corr),
        mfh_ablation_min_degrade=float(mfh_ablation_min_degrade),
        mfh_ablation_max_ops=int(mfh_ablation_max_ops),
        mfh_holdout_frac=float(mfh_holdout_frac),
        mfh_max_diversify_retries=int(mfh_max_diversify_retries),
        mfh_global_max_diversify_schedules=int(mfh_global_max_diversify_schedules),
        mfh_retry_seed_stride=int(mfh_retry_seed_stride),
        mfh_fire_aic_rel_tol=float(mfh_fire_aic_rel_tol),
        mfh_min_eval_points=int(mfh_min_eval_points),
        mfh_max_eval_points=int(mfh_max_eval_points),
        mfh_sparse_aic_slack=float(mfh_sparse_aic_slack),
        mfh_sparse_evict_extra=int(mfh_sparse_evict_extra),
        mfh_wall_budget_s=(
            None if mfh_wall_budget_s is None else float(mfh_wall_budget_s)
        ),
        mfh_residual_deflation_max=int(mfh_residual_deflation_max),
        mfh_wall_first_fire_frac=float(mfh_wall_first_fire_frac),
        mfh_wall_force_halt_frac=float(mfh_wall_force_halt_frac),
        mfh_predecode_ewma_alpha=float(mfh_predecode_ewma_alpha),
        mfh_predecode_min_beam=int(mfh_predecode_min_beam),
        mfh_predecode_min_sample_top_k=int(mfh_predecode_min_sample_top_k),
        mfh_predecode_min_diversity_boost_rounds=int(mfh_predecode_min_diversity_boost_rounds),
        mfh_predecode_enable_early_exit=bool(mfh_predecode_enable_early_exit),
        mfh_predecode_safety_frac=float(mfh_predecode_safety_frac),
        mfh_deflation_dup_corr=float(mfh_deflation_dup_corr),
        mfh_deflation_force_keep=bool(mfh_deflation_force_keep),
        mfh_deflation_base_diversity_boost=bool(mfh_deflation_base_diversity_boost),
        mfh_deflation_peer_cascade=bool(mfh_deflation_peer_cascade),
        mfh_deflation_peer_max_rounds=int(mfh_deflation_peer_max_rounds),
        mfh_residual_dominance_halt=bool(mfh_residual_dominance_halt),
        mfh_rd_rel_thresh=float(mfh_rd_rel_thresh),
        mfh_rd_peer_margin=float(mfh_rd_peer_margin),
        mfh_rd_mdl_stable_k=int(mfh_rd_mdl_stable_k),
        mfh_rd_mdl_lambda=float(mfh_rd_mdl_lambda),
        mfh_rd_soft_wall_relax_k=bool(mfh_rd_soft_wall_relax_k),
        mfh_rd_soft_wall_relax_margin=bool(mfh_rd_soft_wall_relax_margin),
        mfh_rd_soft_wall_relax_thresh=bool(mfh_rd_soft_wall_relax_thresh),
        mfh_diversity_boost_diet=bool(mfh_diversity_boost_diet),
        mfh_diversity_boost_max_insert_per_iter=int(mfh_diversity_boost_max_insert_per_iter),
        mfh_diversity_boost_max_total=int(mfh_diversity_boost_max_total),
        mfh_sterile_cooldown_fires=int(mfh_sterile_cooldown_fires),
        mfh_sterile_penalty=float(mfh_sterile_penalty),
        mfh_sterile_max_entries=int(mfh_sterile_max_entries),
        mfh_multi_anchor_beam=bool(mfh_multi_anchor_beam),
        mfh_beam_k=int(mfh_beam_k),
        mfh_beam_max_k=int(mfh_beam_max_k),
        mfh_beam_distinct_corr=float(mfh_beam_distinct_corr),
        mfh_joint_refit=bool(mfh_joint_refit),
        mfh_pending_deadline_attempts=int(mfh_pending_deadline_attempts),
        mfh_pending_arbitrate_on_expiry=bool(mfh_pending_arbitrate_on_expiry),
        mfh_pending_deadline_wall_frac=float(mfh_pending_deadline_wall_frac),
        mfh_candidate_bus=bool(mfh_candidate_bus),
        mfh_bus_dedupe=bool(mfh_bus_dedupe),
        mfh_bus_diversity_boost_at_boundary=bool(mfh_bus_diversity_boost_at_boundary),
        mfh_bus_rl_only=bool(mfh_bus_rl_only),
        mfh_rl_context=bool(mfh_rl_context),
        mfh_arb_pool_demoted_quarantine_N=int(mfh_arb_pool_demoted_quarantine_N),
        mfh_scheduled_arb=bool(mfh_scheduled_arb),
        mfh_scheduled_arb_every_ingests=int(mfh_scheduled_arb_every_ingests),
        mfh_scheduled_arb_wall_frac=(
            None
            if mfh_scheduled_arb_wall_frac is None
            else float(mfh_scheduled_arb_wall_frac)
        ),
        mfh_rl_term_prior=bool(mfh_rl_term_prior),
        mfh_rl_term_prior_lo=float(mfh_rl_term_prior_lo),
        mfh_rl_term_prior_hi=float(mfh_rl_term_prior_hi),
        mfh_ablation_demote_n=int(mfh_ablation_demote_n),
        mfh_ablation_demote_max_per_run=int(mfh_ablation_demote_max_per_run),
        mfh_offdist_gate=bool(mfh_offdist_gate),
        mfh_offdist_frac=float(mfh_offdist_frac),
        mfh_offdist_axis=str(mfh_offdist_axis),
        mfh_offdist_degrade_max=float(mfh_offdist_degrade_max),
        mfh_offdist_abs_slack=float(mfh_offdist_abs_slack),
        mfh_offdist_max_refusals=int(mfh_offdist_max_refusals),
        mfh_symmetry_gate=bool(mfh_symmetry_gate),
        mfh_symmetry_axes=str(mfh_symmetry_axes),
        mfh_symmetry_shift_frac=float(mfh_symmetry_shift_frac),
        mfh_symmetry_degrade_max=float(mfh_symmetry_degrade_max),
        mfh_symmetry_abs_slack=float(mfh_symmetry_abs_slack),
        mfh_symmetry_max_refusals=int(mfh_symmetry_max_refusals),
        mfh_loto_gate=bool(mfh_loto_gate),
        mfh_loto_min_degrade=float(mfh_loto_min_degrade),
        mfh_loto_max_drops=int(mfh_loto_max_drops),
        mfh_loto_reemerge_corr=float(mfh_loto_reemerge_corr),
        mfh_loto_max_decodes=int(mfh_loto_max_decodes),
        mfh_loto_diversity_boost_cap=int(mfh_loto_diversity_boost_cap),
        mfh_loto_diversity_boost_decay=float(mfh_loto_diversity_boost_decay),
        mfh_loto_diversity_boost_penalty=float(mfh_loto_diversity_boost_penalty),
        mfh_loto_stall_ticks=int(mfh_loto_stall_ticks),
        mfh_loto_confirm_on_no_prune=bool(mfh_loto_confirm_on_no_prune),
        mfh_loto_max_refusals=int(mfh_loto_max_refusals),
        mfh_loto_soft_wall_frac=float(mfh_loto_soft_wall_frac),
        mfh_confirm_backend=str(mfh_confirm_backend or "dynres"),
        mfh_wf_num_testfns=int(mfh_wf_num_testfns),
        mfh_wf_tourney_margin=float(mfh_wf_tourney_margin),
        mfh_wf_stability_resamples=int(mfh_wf_stability_resamples),
        mfh_wf_coeff_stability_tol=float(mfh_wf_coeff_stability_tol),
        mfh_diversity_boost_ladder=bool(mfh_diversity_boost_ladder),
        mfh_ladder_max_rungs=int(mfh_ladder_max_rungs),
        mfh_ladder_ban_top_m=int(mfh_ladder_ban_top_m),
        mfh_ladder_ban_cap_total=int(mfh_ladder_ban_cap_total),
        mfh_ladder_rung_diversity_boost_rounds=str(mfh_ladder_rung_diversity_boost_rounds),
        mfh_ladder_ban_fam_top_m=int(mfh_ladder_ban_fam_top_m),
        mfh_ladder_fam_ban_cap=int(mfh_ladder_fam_ban_cap),
        mfh_ladder_min_rungs_before_exit=int(mfh_ladder_min_rungs_before_exit),
        mfh_ladder_rounds_cap=int(mfh_ladder_rounds_cap),
        mfh_ladder_seed_first_tokens=bool(mfh_ladder_seed_first_tokens),
        mfh_ladder_rl_malus=bool(mfh_ladder_rl_malus),
        mfh_ladder_growth_escalation=bool(mfh_ladder_growth_escalation),
        mfh_sample_portfolio=bool(mfh_sample_portfolio),
        mfh_portfolio_draws=int(mfh_portfolio_draws),
        mfh_portfolio_seed_substride=int(mfh_portfolio_seed_substride),
        mfh_portfolio_cheap_beam=int(mfh_portfolio_cheap_beam),
        mfh_portfolio_cheap_sample_top_k=int(mfh_portfolio_cheap_sample_top_k),
        mfh_portfolio_min_draws=int(mfh_portfolio_min_draws),
        mfh_identity_spread=bool(mfh_identity_spread),
        mfh_id_spread_strata=int(mfh_id_spread_strata),
        mfh_id_spread_xrefit=bool(mfh_id_spread_xrefit),
        mfh_id_spread_xrefit_tol=float(mfh_id_spread_xrefit_tol),
        mfh_id_spread_xrefit_max_defers=int(mfh_id_spread_xrefit_max_defers),
        mfh_subset_descent=bool(mfh_subset_descent),
        mfh_sd_top_k=int(mfh_sd_top_k),
        mfh_sd_rung_wall_frac=float(mfh_sd_rung_wall_frac),
        mfh_sd_include_full_superset=bool(mfh_sd_include_full_superset),
        mfh_sd_pruner=str(mfh_sd_pruner or "lsq_stridge"),
        mfh_head_quota=int(mfh_head_quota),
        mfh_head_quota_heads=str(
            mfh_head_quota_heads
            if mfh_head_quota_heads is not None
            else "arctan,cos,sin,tan,exp,log"
        ),
        mfh_diversify_ban_top_m_schedule=(
            None
            if mfh_diversify_ban_top_m_schedule is None
            else str(mfh_diversify_ban_top_m_schedule)
        ),
        mfh_sd_phase_b=bool(mfh_sd_phase_b),
        mfh_sd_diversity_boost_rounds_cap=int(mfh_sd_diversity_boost_rounds_cap),
        mfh_sd_early_exit_on_confirm=bool(mfh_sd_early_exit_on_confirm),
        mfh_sd_micro_decode=bool(mfh_sd_micro_decode),
        mfh_sd_micro_max_calls=int(mfh_sd_micro_max_calls),
        mfh_sd_micro_call_rounds=int(mfh_sd_micro_call_rounds),
        mfh_sd_micro_call_est_s=float(mfh_sd_micro_call_est_s),
        mfh_sd_micro_safety_frac=float(mfh_sd_micro_safety_frac),
        mfh_sd_micro_beam_size=int(mfh_sd_micro_beam_size),
        mfh_sd_micro_pool_target=int(mfh_sd_micro_pool_target),
        mfh_view_portfolio=bool(mfh_view_portfolio),
        mfh_vp_views=int(mfh_vp_views),
        mfh_vp_micro_beam=int(mfh_vp_micro_beam),
        mfh_vp_micro_pool=int(mfh_vp_micro_pool),
        mfh_vp_micro_rounds=int(mfh_vp_micro_rounds),
        mfh_vp_sterile_min_distinct=int(mfh_vp_sterile_min_distinct),
        mfh_vp_temp_ladder=str(mfh_vp_temp_ladder or "1.2,1.6,2.0"),
        mfh_vp_temp_max_rungs=int(mfh_vp_temp_max_rungs),
        mfh_vp_refit_pool=bool(mfh_vp_refit_pool),
        mfh_vp_motif_cap=int(mfh_vp_motif_cap),
        mfh_vp_motif_decay_fires=int(mfh_vp_motif_decay_fires),
        mfh_residual_peel=bool(mfh_residual_peel),
        mfh_rp_bags=int(mfh_rp_bags),
        mfh_rp_trunc_rel=float(mfh_rp_trunc_rel),
        mfh_rp_accept_floor=float(mfh_rp_accept_floor),
        mfh_rp_max_stages=int(mfh_rp_max_stages),
        mfh_rp_improve_min=float(mfh_rp_improve_min),
        mfh_rp_motif_cap=int(mfh_rp_motif_cap),
        mfh_noref_refit_top_k=int(mfh_noref_refit_top_k),
        mfh_noref_refit_order=str(mfh_noref_refit_order or "mse_rank"),
        mfh_skelarch=bool(mfh_skelarch),
        mfh_skelarch_cap=int(mfh_skelarch_cap),
        mfh_skelarch_refit_top_k=int(mfh_skelarch_refit_top_k),
        mfh_skelarch_order=str(mfh_skelarch_order or "mse_rank"),
        mfh_skelarch_max_halt_defers=int(mfh_skelarch_max_halt_defers),
    )


build_margin_frontier_halt_config = build_mfh_config


def mfh_should_pre_sr_bus_push(cfg: MarginFrontierHaltConfig | None) -> bool:
    if cfg is None:
        return False
    return (
        bool(getattr(cfg, "enabled", False))
        and bool(getattr(cfg, "mfh_candidate_bus", False))
        and bool(getattr(cfg, "mfh_bus_rl_only", True))
        and bool(getattr(cfg, "mfh_rl_context", False))
    )


def mfh_record_engagement_skip(reason: str, n: int = 1) -> None:
    if not reason or LAST_MFH_STATS is None:
        return
    sd_on = bool(LAST_MFH_STATS.get("mfh_subset_descent")) or False
    if not sd_on:
        return


def mfh_library_support_count(
    expression: str | None,
    valid_term_names: Sequence[str] | None,
    *,
    coeff_atol: float = 1e-6,
) -> int:
    can = canonicalize_expression_to_support_coeffs(
        expression, valid_term_names, coeff_atol=float(coeff_atol)
    )
    if can is None:
        return 0
    _support, coeffs = can
    pruned = prune_negligible_support_coeffs(
        coeffs, rel_margin=1e-3, atol=float(coeff_atol)
    )
    if pruned:
        return int(len(pruned))
    return int(len(_support or []))


_MFH_DIVERSITY_BOOST_LADDER_STATE: dict[tuple, dict] = {}


def mfh_wall_budget_armed(
    cfg: MarginFrontierHaltConfig | None,
    *,
    run_t0: float | None,
) -> bool:
    if cfg is None or not cfg.enabled or cfg.mfh_wall_budget_s is None:
        return False
    return run_t0 is not None


def mfh_wall_elapsed(
    cfg: MarginFrontierHaltConfig | None,
    *,
    run_t0: float | None,
    now: float | None = None,
) -> float | None:
    if cfg is None or not cfg.enabled or cfg.mfh_wall_budget_s is None:
        return None
    if run_t0 is None:
        return None
    import time as _time

    t0 = float(run_t0)
    if now is not None:
        elapsed = float(now) - t0
    elif t0 > 1.0e8:
        elapsed = float(_time.time()) - t0
    else:
        elapsed = float(_time.perf_counter()) - t0
    if elapsed < 0.0:
        alt = float(_time.time()) - t0
        if alt < 0.0:
            alt = float(_time.perf_counter()) - t0
        elapsed = alt
    return float(max(0.0, elapsed))


_MFH_PORTFOLIO_PAYLOAD_KEYS = (
    "_mfh_portfolio",
    "_mfh_portfolio_group",
    "_mfh_portfolio_draw",
    "_mfh_portfolio_cheap",
    "_mfh_portfolio_obligation",
    "_mfh_portfolio_fire_suffix",
)


def mfh_portfolio_payload_active(payload: dict | None) -> bool:
    if not isinstance(payload, dict):
        return False
    return bool(
        payload.get("_mfh_portfolio") or payload.get("_mfh_portfolio_group")
    )


def mfh_portfolio_copy_payload_keys(
    src: dict | None, dst: dict | None
) -> dict | None:
    if not isinstance(src, dict) or not isinstance(dst, dict):
        return dst
    for k in _MFH_PORTFOLIO_PAYLOAD_KEYS:
        if k in src:
            dst[k] = src[k]
    return dst


def mfh_skelarch_active() -> bool:
    return False


def mfh_skelarch_note(
    skel,
    payload: dict | None,
    mse,
    *,
    banned: bool = False,
) -> bool:
    global _MFH_SKELARCH_STORE, _MFH_SKELARCH_SEQ
    if skel is None:
        return False
    sks = str(skel)
    if not sks:
        return False
    try:
        mse_f = float(mse)
    except Exception:
        mse_f = float("inf")
    store = _MFH_SKELARCH_STORE
    prev = store.get(sks)
    if prev is not None:
        try:
            prev_mse = float(prev.get("mse", float("inf")))
        except Exception:
            prev_mse = float("inf")
        if not (mse_f < prev_mse):
            return False
        refit_done = bool(prev.get("refit_done"))
        seq = int(prev.get("seq") or 0)
        if isinstance(prev, dict):
            merged_pay = dict(prev)
            if isinstance(payload, dict):
                merged_pay.update(payload)
            payload = merged_pay
    else:
        refit_done = False
        _MFH_SKELARCH_SEQ += 1
        seq = int(_MFH_SKELARCH_SEQ)
        _bump("skelarch_stored", 1)
        if banned:
            _bump("skelarch_stored_banned", 1)
    ent = dict(payload or {})
    ent["skel"] = sks
    ent["mse"] = mse_f
    ent["from_banned"] = bool(banned) or bool(ent.get("from_banned"))
    ent["refit_done"] = bool(refit_done)
    ent["seq"] = int(seq)
    if "mse_proxy" not in ent:
        ent["mse_proxy"] = bool(banned)
    store[sks] = ent
    try:
        cap = int((LAST_MFH_STATS or {}).get("skelarch_cap") or 0)
    except Exception:
        cap = 0
    if cap <= 0:
        cap = 64
    while len(store) > int(cap):
        worst_k = None
        worst_mse = -1.0
        for k, e in store.items():
            try:
                em = float(e.get("mse", float("inf")))
            except Exception:
                em = float("inf")
            if em > worst_mse or (
                em == worst_mse and worst_k is not None and str(k) > str(worst_k)
            ):
                worst_mse = em
                worst_k = k
        if worst_k is None:
            break
        store.pop(worst_k, None)
        _bump("skelarch_evictions", 1)
    return True


def mfh_skelarch_take_for_refit(
    top_k: int,
    order: str = "mse_rank",
    exclude_skels=None,
):
    if int(top_k) <= 0:
        return []
    excl = set(str(s) for s in (exclude_skels or []) if s)
    pending = []
    for sks, ent in (_MFH_SKELARCH_STORE or {}).items():
        if not isinstance(ent, dict):
            continue
        if bool(ent.get("refit_done")):
            continue
        if str(sks) in excl:
            continue
        pending.append(ent)
    if not pending:
        return []
    order_s = str(order or "mse_rank").strip().lower()
    if order_s == "diverse":
        buckets = {}
        for e in pending:
            s = str(e.get("skel") or "").strip()
            key = "leaf:none"
            if s:
                ss = s
                for sep in ("+", "-", "*", "/", "("):
                    if sep in ss:
                        ss = ss.split(sep, 1)[0]
                key = "leaf:%s" % ss.strip()[:32]
            buckets.setdefault(key, []).append(e)
        for k in buckets:
            buckets[k].sort(key=lambda r: float(r.get("mse", float("inf"))))
        ordered = []
        keys = sorted(buckets.keys())
        idxs = {k: 0 for k in keys}
        while len(ordered) < len(pending):
            progressed = False
            for k in keys:
                i = idxs[k]
                if i < len(buckets[k]):
                    ordered.append(buckets[k][i])
                    idxs[k] = i + 1
                    progressed = True
                    if len(ordered) >= int(top_k):
                        break
            if not progressed or len(ordered) >= int(top_k):
                break
        return ordered[: int(top_k)]
    pending.sort(key=lambda r: float(r.get("mse", float("inf"))))
    return pending[: int(top_k)]


def mfh_skelarch_mark_refit_done(skel) -> None:
    if skel is None:
        return
    sks = str(skel)
    ent = (_MFH_SKELARCH_STORE or {}).get(sks)
    if isinstance(ent, dict):
        ent["refit_done"] = True


MFH_SD_BEAM_BUS_INNER_PRESET: dict[str, Any] = {
    "mfh_multi_anchor_beam": True,
    "mfh_beam_k": 2,
    "mfh_joint_refit": True,
    "mfh_candidate_bus": True,
    "mfh_pending_deadline_attempts": 4,
}


def _mfh_parse_diversify_ban_top_m_schedule(
    spec: str | None,
) -> list[int] | None:
    if spec is None:
        return None
    raw = str(spec).strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError(
            "mfh_diversify_ban_top_m_schedule must be None or "
            "comma-separated positive ints (e.g. '1,2,4')"
        )
    out: list[int] = []
    for p in parts:
        try:
            v = int(p)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "mfh_diversify_ban_top_m_schedule must be None or "
                "comma-separated positive ints (e.g. '1,2,4') "
                f"(got {spec!r})"
            ) from exc
        if v < 1:
            raise ValueError(
                "mfh_diversify_ban_top_m_schedule entries must be >= 1 "
                f"(got {spec!r})"
            )
        out.append(int(v))
    return out


def _mfh_sd_parse_quota_heads(spec: str | None) -> list[str]:
    raw = str(spec if spec is not None else "arctan,cos,sin,tan,exp,log")
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("mfh_head_quota_heads must be nonempty")
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def mfh_sd_unary_heads_in_expression(expression: str | None) -> list[str]:
    if expression is None or not str(expression).strip():
        return []
    expr = str(expression).strip()
    if "=" in expr:
        expr = expr.split("=", 1)[-1].strip()
    alias = {"atan": "arctan", "asin": "arcsin", "acos": "arccos"}
    found: list[str] = []
    seen: set[str] = set()
    try:
        tree = ast.parse(expr, mode="eval")
    except Exception:
        return []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = None
        if isinstance(fn, ast.Name):
            name = str(fn.id)
        elif isinstance(fn, ast.Attribute):
            name = str(fn.attr)
        if not name:
            continue
        name = alias.get(name.lower(), name.lower())
        if name not in seen:
            seen.add(name)
            found.append(name)
    return found


class MfhHeadQuotaLedger:

    def __init__(self, quota: int = 0, heads: Sequence[str] | None = None) -> None:
        self.quota = max(0, int(quota))
        self.heads = frozenset(
            _mfh_sd_parse_quota_heads(
                ",".join(heads) if heads is not None else None
            )
        )
        self.counts: dict[str, int] = {}
        self.diversity_boost_heads: set[str] = set()

    @property
    def enabled(self) -> bool:
        return self.quota > 0 and bool(self.heads)

    def reset_rung(self) -> None:
        self.counts.clear()
        self.diversity_boost_heads.clear()

    def tracked_heads(self, expression: str | None) -> list[str]:
        return [h for h in mfh_sd_unary_heads_in_expression(expression) if h in self.heads]

    def allow_ingest(self, expression: str | None) -> bool:
        if not self.enabled:
            return True
        tracked = self.tracked_heads(expression)
        if not tracked:
            return True
        for h in tracked:
            if h in self.diversity_boost_heads or int(self.counts.get(h, 0)) >= self.quota:
                _bump("head_quota_rejects", 1)
                return False
        return True

    def note_kept(self, expression: str | None) -> None:
        if not self.enabled:
            return
        for h in self.tracked_heads(expression):
            n = int(self.counts.get(h, 0)) + 1
            self.counts[h] = n
            if n >= self.quota and h not in self.diversity_boost_heads:
                self.diversity_boost_heads.add(h)
                _bump("head_quota_diversity_boosts", 1)


def get_mfh_head_quota_ledger(
    cfg: "MarginFrontierHaltConfig | None",
    *,
    reset: bool = False,
) -> MfhHeadQuotaLedger | None:
    global _MFH_HEAD_QUOTA_LEDGER
    if cfg is None or not bool(getattr(cfg, "enabled", False)):
        return None
    if not bool(getattr(cfg, "mfh_subset_descent", False)) and int(
        getattr(cfg, "mfh_head_quota", 0) or 0
    ) <= 0:
        return None
    quota = int(getattr(cfg, "mfh_head_quota", 0) or 0)
    if quota <= 0:
        return None
    if reset or _MFH_HEAD_QUOTA_LEDGER is None:
        _MFH_HEAD_QUOTA_LEDGER = MfhHeadQuotaLedger(
            quota=quota,
            heads=_mfh_sd_parse_quota_heads(
                getattr(cfg, "mfh_head_quota_heads", None)
            ),
        )
    return _MFH_HEAD_QUOTA_LEDGER


def mfh_sd_active_selectable_terms(
    default_terms: Sequence[str] | None = None,
) -> list[str] | None:
    active = None
    if not isinstance(active, dict):
        return None


def mfh_sd_active_rung_deadline_s() -> float | None:
    import time

    active = None
    if not isinstance(active, dict):
        return None


def mfh_sd_rung_budget_exhausted() -> bool:
    rem = mfh_sd_active_rung_deadline_s()
    if rem is None:
        return False


