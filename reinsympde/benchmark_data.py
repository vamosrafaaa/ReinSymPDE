from __future__ import annotations

import argparse
import copy
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MDBENCH_ROOT = _REPO_ROOT / "mdbench-main"
if _MDBENCH_ROOT.is_dir() and str(_MDBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_MDBENCH_ROOT))

from reinsympde.mdbench_bridge import (
    MDBENCH_SUPPORTED,
    PDE_DISCOVERY_BENCHMARK_KWARGS,
    PDE_DISCOVERY_BENCHMARK_KWARGS_2D,
    PDE_DISCOVERY_BENCHMARK_KWARGS_3D,
    PDE_DISCOVERY_BENCHMARK_KWARGS_MULTIVAR,
    STEM_TO_PDE_NAME,
    _delete_checkpoint,
    _use_e2e_workspace,
    ensure_model_pt_in,
    ensure_warmup_checkpoint_in,
    export_train_to_pde_data,
    persist_warmup_checkpoint_to_e2e_root,
    squeeze_u,
    temp_e2e_workspace,
)
from reinsympde.term_selection import clear_denoiser_cache
from reinsympde.pde_configs import (
    get_pde_discovery_terms,
    is_2d_spatial,
    is_multivar_pde,
    is_source_free_pde,
)


def _clear_denoiser_cache_unless_preloaded() -> bool:
    try:
        import reinsympde.term_selection as _tsn_cache

        if _tsn_cache._denoiser_cache:
            return False
    except Exception:
        pass
    try:
        clear_denoiser_cache(quiet=True)
    except TypeError:
        clear_denoiser_cache()
    return True


MDBENCH_TRAIN_RATIO = 0.8
SUPPORTED_STEMS = tuple(
    sorted(
        stem
        for stem in MDBENCH_SUPPORTED
        if not is_source_free_pde(STEM_TO_PDE_NAME[stem])
    )
)
PDE_NAME_TO_STEM = {
    pde: stem
    for stem, pde in STEM_TO_PDE_NAME.items()
    if not is_source_free_pde(pde)
}
SUPPORTED_TARGETS = ("ut", "vt")

DEFAULT_NPZ = {
    stem: Path(f"mdbench-main/processed/data/pde/{stem}/{stem}.npz")
    for stem in SUPPORTED_STEMS
}

DEFAULT_BFGS_MODE_1D = PDE_DISCOVERY_BENCHMARK_KWARGS["bfgs_refinement_mode"]
DEFAULT_BFGS_MODE_2D = PDE_DISCOVERY_BENCHMARK_KWARGS_2D["bfgs_refinement_mode"]
DEFAULT_BFGS_MODE_3D = PDE_DISCOVERY_BENCHMARK_KWARGS_3D["bfgs_refinement_mode"]
DEFAULT_BFGS_MODE_MULTIVAR = PDE_DISCOVERY_BENCHMARK_KWARGS_MULTIVAR[
    "bfgs_refinement_mode"
]


def resolve_stem_and_pde(name: str) -> tuple[str, str]:
    if str(name or "").strip().lower() == "ks":
        name = "kuramoto_sivishinky"
    if name in STEM_TO_PDE_NAME:
        pde_name = STEM_TO_PDE_NAME[name]
        if is_source_free_pde(pde_name):
            raise ValueError(
                f"{name!r} has no MDBench-provided GT terms; use the official "
                "term_selection Estimator instead of fixed-term audit"
            )
        return name, pde_name


def get_fixed_terms(pde_name: str, target_key: str = "ut") -> list[str]:
    return get_pde_discovery_terms(pde_name, target_key)


def load_mdbench_train(
    npz_path: Path,
    *,
    pde_name: str,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray
]:
    data = np.load(npz_path)
    x = np.asarray(data["x"], dtype=np.float64).reshape(-1)
    t = np.asarray(data["t"], dtype=np.float64).reshape(-1)
    n_train = int(len(t) * MDBENCH_TRAIN_RATIO)

    if is_multivar_pde(pde_name):
        u = np.asarray(data["u"], dtype=np.float64)
        if is_2d_spatial(pde_name):
            if u.ndim != 4:
                raise ValueError(
                    f"Expected u shape (nx, ny, nt, n_states), got {u.shape}"
                )
            if "y" not in data:
                raise ValueError(f"NPZ missing y coordinates: {npz_path}")
            y = np.asarray(data["y"], dtype=np.float64).reshape(-1)
            return u[..., :n_train, :], x, y, None, t[:n_train]
        if u.ndim != 3:
            raise ValueError(f"Expected u shape (nx, nt, n_states), got {u.shape}")
        return u[..., :n_train, :], x, None, None, t[:n_train]


    if is_2d_spatial(pde_name):
        if "y" not in data:
            raise ValueError(f"NPZ missing y coordinates: {npz_path}")
        u = squeeze_u(data["u"], is_2d=True)
        y = np.asarray(data["y"], dtype=np.float64).reshape(-1)
        return u[..., :n_train], x, y, None, t[:n_train]

    u = squeeze_u(data["u"])
    return u[..., :n_train], x, None, None, t[:n_train]


def resolve_npz(stem: str, explicit: Path | None) -> Path:
    npz_path = explicit or DEFAULT_NPZ[stem]
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing NPZ: {npz_path}")
    return npz_path


@contextmanager
def discovery_workspace(
    u: np.ndarray,
    x: np.ndarray,
    y: np.ndarray | None,
    z: np.ndarray | None,
    t: np.ndarray,
    pde_name: str,
):
    prefix = f"discover_fixed_{pde_name}_"
    with temp_e2e_workspace(prefix) as tmp_root:
        export_train_to_pde_data(tmp_root, pde_name, u, x, t, y=y)
        ensure_model_pt_in(tmp_root)
        ensure_warmup_checkpoint_in(
            tmp_root,
            is_2d=is_2d_spatial(pde_name),
        )
        with _use_e2e_workspace(tmp_root):
            _clear_denoiser_cache_unless_preloaded()
            _delete_checkpoint()
            try:
                yield
            finally:
                persist_warmup_checkpoint_to_e2e_root(tmp_root)


