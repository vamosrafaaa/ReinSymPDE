from __future__ import annotations

import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import numpy as np

E2E_ROOT = Path(__file__).resolve().parent / "assets"
MDBENCH_EASY_1D = frozenset({
    'burgers',
    'kdv',
    'kuramoto_sivishinky',
    'advection1d',
    'heat_soil_uniform_1d_p1',
})
MDBENCH_EASY_2D = frozenset({'advection_diffusion_2d', 'heat_soil_uniform_2d_p1'})
MDBENCH_EASY_3D = frozenset({'heat_soil_uniform_3d_p1'})
MDBENCH_MULTIVAR = frozenset({'reaction_diffusion_2d', 'nls'})
MDBENCH_SOURCE_FREE_3D = frozenset({'heat_laser'})
MDBENCH_SOURCE_FREE_MULTIVAR = frozenset({
    'navier_stokes_channel',
    'navier_stokes_cylinder',
    'reaction_diffusion_cylinder',
})
MDBENCH_2D_SPATIAL = (
    MDBENCH_EASY_2D
    | frozenset({'reaction_diffusion_2d'})
    | MDBENCH_SOURCE_FREE_MULTIVAR
)
MDBENCH_SUPPORTED = (
    MDBENCH_EASY_1D
    | MDBENCH_EASY_2D
    | MDBENCH_EASY_3D
    | MDBENCH_MULTIVAR
    | MDBENCH_SOURCE_FREE_3D
    | MDBENCH_SOURCE_FREE_MULTIVAR
)
STEM_TO_PDE_NAME = {
    'burgers': 'Burgers',
    'kuramoto_sivishinky': 'KS',
    'kdv': 'kdv',
    'advection1d': 'advection1d',
    'heat_soil_uniform_1d_p1': 'heat_soil_uniform_1d_p1',
    'advection_diffusion_2d': 'advection_diffusion_2d',
    'heat_soil_uniform_2d_p1': 'heat_soil_uniform_2d_p1',
    'heat_soil_uniform_3d_p1': 'heat_soil_uniform_3d_p1',
    'reaction_diffusion_2d': 'reaction_diffusion_2d',
    'nls': 'nls',
    'heat_laser': 'heat_laser',
    'navier_stokes_channel': 'navier_stokes_channel',
    'navier_stokes_cylinder': 'navier_stokes_cylinder',
    'reaction_diffusion_cylinder': 'reaction_diffusion_cylinder',
}

MAX_TERMS_1D = 5
MAX_TERMS_2D = 7
MAX_TERMS_3D = 7
MAX_TERMS_MULTIVAR = 7
WARMUP_EPOCHS_1D = 200
WARMUP_EPOCHS_2D = 5
WARMUP_EPOCHS_3D = 5
WARMUP_EPOCHS_MULTIVAR = 5

_BENCHMARK_BASE_KWARGS = dict(
    n_episodes=1000,
    batch_size=5,
    learning_rate=0.001,
    min_terms=2,
    episode_sample_size=100,
    use_clean_data=True,
    noise_level=0.0,
    early_stopping=True,
    max_coefficient_error=0.2,
    return_on_success=True,
    num_point_samples=20,
    grid_sample_size=2000,
    use_full_grid_sampling=False,
    use_batch_sr=True,
    use_risk_seeking=True,
    risk_factor=0.9,
    entropy_coefficient=0.005,
    noisy_bfgs_mode='all',
    save_visualizations=False,
    quiet=False,
    greedy_only_decode=False,
    sr_beam_type='search',
    sr_beam_size=1,
    candidate_selection_mode='best',
    max_global_resamples=100,
    reuse_warmup_checkpoint=True,
    allow_global_term_repeat=False,
    global_record_reset_ratio=0.9,
    bfgs_refinement_mode='top1_per_seq_global_top7_sample_best_simplify_eval_top1',
    rl_reward_mode='pre_bfgs_consistent',
    scoring_mode='composite',
    finalize_scoring_mode='aic',
    full_grid_x_hf_weight=0.0,
    full_grid_x_hf_target='absolute',
    full_grid_x_hf_cutoff_ratio=0.4,
    denoiser_verbose=False,
)

PDE_DISCOVERY_BENCHMARK_KWARGS = dict(_BENCHMARK_BASE_KWARGS, max_terms=MAX_TERMS_1D, warmup_epochs=WARMUP_EPOCHS_1D)
PDE_DISCOVERY_BENCHMARK_KWARGS_2D = dict(_BENCHMARK_BASE_KWARGS, max_terms=MAX_TERMS_2D, warmup_epochs=WARMUP_EPOCHS_2D)
PDE_DISCOVERY_BENCHMARK_KWARGS_3D = dict(
    _BENCHMARK_BASE_KWARGS, max_terms=MAX_TERMS_3D, warmup_epochs=WARMUP_EPOCHS_3D
)
PDE_DISCOVERY_BENCHMARK_KWARGS_MULTIVAR = dict(
    _BENCHMARK_BASE_KWARGS, max_terms=MAX_TERMS_MULTIVAR, warmup_epochs=WARMUP_EPOCHS_MULTIVAR
)

CLEAN_BENCHMARK_KWARGS = dict(PDE_DISCOVERY_BENCHMARK_KWARGS, quiet=True)
CLEAN_BENCHMARK_KWARGS_2D = dict(PDE_DISCOVERY_BENCHMARK_KWARGS_2D, quiet=True)
CLEAN_BENCHMARK_KWARGS_3D = dict(PDE_DISCOVERY_BENCHMARK_KWARGS_3D, quiet=True)
CLEAN_BENCHMARK_KWARGS_MULTIVAR = dict(PDE_DISCOVERY_BENCHMARK_KWARGS_MULTIVAR, quiet=True)


def squeeze_u(u: np.ndarray, *, is_2d: bool = False) -> np.ndarray:
    arr = np.asarray(u, dtype=np.float64)
    if arr.ndim >= 1 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if is_2d:
        if arr.ndim != 3:
            raise ValueError(f"Expected 2D PDE u with shape (nx, ny, nt), got {arr.shape}")
        return arr
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D PDE u with shape (nx, nt), got {arr.shape}")
    return arr


def normalize_axis(raw: np.ndarray, expected_len: int) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if arr.shape[0] != expected_len:
        raise ValueError(f"Coordinate length {arr.shape[0]} != expected {expected_len}")
    return arr


def _delete_checkpoint(checkpoint_path: str = "term_selection_checkpoint.pt") -> None:
    try:
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
    except OSError:
        pass


def release_e2e_workspace_handles() -> None:
    e2e_root_str = str(E2E_ROOT)
    inserted = False
    if e2e_root_str not in sys.path:
        sys.path.insert(0, e2e_root_str)
        inserted = True
    try:
        from reinsympde.term_selection import _stop_persistent_simplifier_worker

        _stop_persistent_simplifier_worker(force=True)
    except Exception:
        pass
    finally:
        if inserted:
            sys.path.remove(e2e_root_str)
    _delete_checkpoint()


@contextmanager
def temp_e2e_workspace(prefix: str):
    tmp_root = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield tmp_root
    finally:
        release_e2e_workspace_handles()
        shutil.rmtree(tmp_root, ignore_errors=True)


def export_train_to_pde_data(
    root: Path,
    pde_name: str,
    u: np.ndarray,
    x: np.ndarray,
    t: np.ndarray,
    y: Optional[np.ndarray] = None,
) -> Path:
    data_dir = root / "PDE_data" / pde_name
    data_dir.mkdir(parents=True, exist_ok=True)
    np.save(data_dir / "u.npy", np.asarray(u, dtype=np.float64))
    np.save(data_dir / "x.npy", np.asarray(x, dtype=np.float64))
    np.save(data_dir / "t.npy", np.asarray(t, dtype=np.float64))
    if y is not None:
        np.save(data_dir / "y.npy", np.asarray(y, dtype=np.float64))
    return data_dir


def ensure_model_pt_in(work_dir: Path) -> None:
    dst = work_dir / "model.pt"
    if dst.exists():
        return
    src = Path(os.environ.get("REINSYMPDE_E2E_MODEL") or (E2E_ROOT / "model.pt"))
    if not src.is_file():
        raise FileNotFoundError(
            f"Could not find {src}. Download the pre-trained E2E model as described in the README."
        )
    shutil.copyfile(src, dst)


def ensure_warmup_checkpoint_in(work_dir: Path, *, is_2d: bool = False) -> None:
    for src in E2E_ROOT.glob('term_selection_warmup_*.pt'):
        dst = work_dir / src.name
        if not dst.exists():
            shutil.copyfile(src, dst)


def persist_warmup_checkpoint_to_e2e_root(work_dir: Path) -> None:
    for src in Path(work_dir).glob('term_selection_warmup_*.pt'):
        dst = E2E_ROOT / src.name
        if dst.exists():
            continue


@contextmanager
def _use_e2e_workspace(tmp_root: Path):
    previous_cwd = os.getcwd()
    e2e_root_str = str(E2E_ROOT)
    inserted = False
    if e2e_root_str not in sys.path:
        sys.path.insert(0, e2e_root_str)
        inserted = True
    os.chdir(tmp_root)
    try:
        yield
    finally:
        os.chdir(previous_cwd)
        if inserted:
            sys.path.remove(e2e_root_str)


def normalize_expression(expression: Optional[str]) -> Optional[str]:
    if expression is None:
        return None
    text = str(expression).strip()
    if not text:
        return None
    if '\n' in text:
        return text
    if '=' in text:
        text = text.split('=', 1)[1].strip()
    return f"ut = {text}"


def parse_discovered_equations(expression: Optional[str]) -> list[tuple[str, str]]:
    if expression is None:
        return []
    text = str(expression).strip()
    if not text:
        return []
    equations = []
    for i, line in enumerate(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        if '=' in line:
            lhs, rhs = line.split('=', 1)
            lhs, rhs = lhs.strip(), rhs.strip()
            if not rhs:
                continue
            if lhs in ('ut', 'u_t'):
                lhs = 'u0_t'
            equations.append((lhs, rhs))
        else:
            equations.append((f'u{i}_t', line))
    return equations


def predict_discovered_ut(
    expression: Optional[str],
    u: np.ndarray,
    x: np.ndarray,
    t: np.ndarray,
    y: Optional[np.ndarray] = None,
    z: Optional[np.ndarray] = None,
    *,
    pde_name: Optional[str] = None,
) -> np.ndarray:
    e2e_root_str = str(E2E_ROOT)
    inserted = False
    if e2e_root_str not in sys.path:
        sys.path.insert(0, e2e_root_str)
        inserted = True
    try:
        from reinsympde.pde_configs import (
            PDE_CONFIGS,
            is_2d_pde,
            is_3d_pde,
            is_multivar_pde,
        )
        from reinsympde.term_selection import (
            calculate_derivatives_finite_difference,
            predict_expression_grid,
        )
        from reinsympde.multivariable import compute_multivar_derivatives

        if pde_name is None:
            raise ValueError("pde_name is required for predict_discovered_ut")
        multivar = is_multivar_pde(pde_name)
        is_3d = is_3d_pde(pde_name)
        is_2d = (is_2d_pde(pde_name) or (multivar and y is not None)) and not is_3d
        u_arr = squeeze_u(u, is_2d=is_2d)
        x_1d = normalize_axis(x, u_arr.shape[0])
        t_axis = -2 if multivar else -1
        t_1d = normalize_axis(t, u_arr.shape[t_axis])
        y_1d = None
        z_1d = None
        if is_2d:
            if y is None:
                raise ValueError(f"2D PDE '{pde_name}' requires y spatial coordinates")
            y_1d = normalize_axis(y, u_arr.shape[1])

        target_shape = u.shape

        if expression is None:
            return np.zeros(target_shape, dtype=np.float64)

        derivatives_dict = calculate_derivatives_finite_difference(
            u_arr,
            x_1d,
            y_1d,
            t_1d,
            is_2d=is_2d,
            quiet=True,
        )
        pred = predict_expression_grid(
            expression,
            derivatives_dict,
            u_arr,
            x_1d,
            y_1d,
            is_2d=is_2d,
            target_key='ut',
        )
    finally:
        if inserted:
            sys.path.remove(e2e_root_str)

    if pred is None:
        return np.zeros(target_shape, dtype=np.float64)

    pred = np.asarray(pred, dtype=np.float64)
    if pred.shape == target_shape:
        return pred


def format_equation_mdbench(expression: Optional[str]) -> str:
    equations = parse_discovered_equations(expression)
    if not equations:
        return ''
    return '\n'.join(f'{lhs} = {rhs}' for lhs, rhs in equations)


def expression_complexity(expression: Optional[str]) -> int:
    normalized = normalize_expression(expression)
    if not normalized:
        return 0

    e2e_root_str = str(E2E_ROOT)
    inserted = False
    if e2e_root_str not in sys.path:
        sys.path.insert(0, e2e_root_str)
        inserted = True
    try:
        import sympy as sp
        from reinsympde.mdbench_metrics import str_to_sympy

        equations = str_to_sympy(format_equation_mdbench(normalized))
        complexity = 0
        for equation in equations:
            if equation.rhs is None:
                continue
            for _ in sp.preorder_traversal(equation.rhs):
                complexity += 1
        return int(complexity)
    except Exception:
        return 0
    finally:
        if inserted:
            sys.path.remove(e2e_root_str)
