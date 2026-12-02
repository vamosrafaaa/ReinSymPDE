from __future__ import annotations

import torch
import numpy as np
import sympy as sp
import os, sys
import json
import symbolicregression
import pathlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import Axes3D
import signal
import time
from contextlib import contextmanager

if os.name == "nt":
    pathlib.PosixPath = pathlib.WindowsPath
else:
    pathlib.WindowsPath = pathlib.PosixPath


GRID_INDEX_MODES = ("legacy_scatter", "contiguous_subgrid")


def _flat_index_2d(nx: int, ny: int, nt: int, x: int, y: int, t: int, grid_index_mode: str) -> int:
    if grid_index_mode == "legacy_scatter":
        return t * (nx * ny) + y * nx + x


def sample_grid_indices(
    original_shape,
    target_points,
    quiet: bool = False,
    grid_index_mode: str = "legacy_scatter",
    rng=np.random,
):
    if grid_index_mode not in GRID_INDEX_MODES:
        raise ValueError(
            f"grid_index_mode must be one of {GRID_INDEX_MODES}, got {grid_index_mode!r}"
        )
    if len(original_shape) == 3:
        nx, ny, nt = original_shape
        total_points = nx * ny * nt

        if target_points >= total_points:
            return np.arange(total_points)

        spatial_ratio = nx / ny
        nt_sub = int(np.cbrt(target_points / spatial_ratio))
        nx_sub = int(np.sqrt(target_points / nt_sub * spatial_ratio))
        ny_sub = int(target_points / (nx_sub * nt_sub))

        nx_sub = min(nx_sub, nx)
        ny_sub = min(ny_sub, ny)
        nt_sub = min(nt_sub, nt)

        x_start = rng.randint(0, max(1, nx - nx_sub + 1))
        y_start = rng.randint(0, max(1, ny - ny_sub + 1))
        t_start = rng.randint(0, max(1, nt - nt_sub + 1))

        indices = []
        for t in range(t_start, t_start + nt_sub):
            for y in range(y_start, y_start + ny_sub):
                for x in range(x_start, x_start + nx_sub):
                    flat_index = _flat_index_2d(nx, ny, nt, x, y, t, grid_index_mode)
                    indices.append(flat_index)

        indices = np.array(indices)
        actual_points = len(indices)

        if not quiet:
            print(f"2D: Sampled {actual_points} points from {nx_sub}×{ny_sub}×{nt_sub} subgrid at position ({x_start}, {y_start}, {t_start})")

        return indices

    else:
        raise ValueError(f"Unsupported shape dimensions: {len(original_shape)}")


def fast_random_sampling(data_list, n_samples, rng=np.random):
    total_length = len(data_list[0])
    indices = rng.choice(total_length, size=n_samples, replace=False)
    return indices


PDE_2D_NAMES = frozenset({
    'allen_cahn',
    'advection_diffusion_2d',
    'heat_soil_uniform_2d_p1',
    'reaction_diffusion_2d',
    'navier_stokes_channel',
    'navier_stokes_cylinder',
    'reaction_diffusion_cylinder',
})

PDE_3D_NAMES = frozenset({
    'heat_soil_uniform_3d_p1',
    'heat_laser',
})

PDE_MULTIVAR_NAMES = frozenset({
    'reaction_diffusion_2d',
    'nls',
    'sine_gordon_sys',
    'navier_stokes_channel',
    'navier_stokes_cylinder',
    'reaction_diffusion_cylinder',
})

PDE_SOURCE_FREE_NAMES = frozenset({
    'heat_laser',
    'navier_stokes_channel',
    'navier_stokes_cylinder',
    'reaction_diffusion_cylinder',
})


_NROB_ARRAY_DIM_RECORD = None


def _nrob_array_dim_record():
    rec = _NROB_ARRAY_DIM_RECORD
    if isinstance(rec, dict):
        return rec
    return None


def is_2d_pde(pde_name: str) -> bool:
    rec = _nrob_array_dim_record()
    if rec is not None:
        return bool(rec["is_2d"])
    return pde_name in PDE_2D_NAMES


def is_3d_pde(pde_name: str) -> bool:
    rec = _nrob_array_dim_record()
    if rec is not None:
        return bool(rec["is_3d"])
    return pde_name in PDE_3D_NAMES


def is_multivar_pde(pde_name: str) -> bool:
    rec = _nrob_array_dim_record()
    if rec is not None:
        return bool(rec["multivar"])
    return pde_name in PDE_MULTIVAR_NAMES


def is_source_free_pde(pde_name: str) -> bool:
    return pde_name in PDE_SOURCE_FREE_NAMES


def spatial_dim(pde_name: str) -> int:
    rec = _nrob_array_dim_record()
    if rec is not None:
        return int(rec["spatial_dim"])
    cfg = PDE_CONFIGS.get(pde_name, {})
    sd = cfg.get('spatial_dim')
    if sd is not None:
        return int(sd)
    if is_3d_pde(pde_name):
        return 3
    return 2 if is_2d_pde(pde_name) else 1


def is_2d_spatial(pde_name: str) -> bool:
    return spatial_dim(pde_name) == 2


def is_3d_spatial(pde_name: str) -> bool:
    return spatial_dim(pde_name) == 3


def get_pde_equation_config(pde_name: str, target_key: str = 'ut') -> dict:
    if pde_name not in PDE_CONFIGS:
        raise KeyError(f"Unknown PDE: {pde_name}")
    cfg = PDE_CONFIGS[pde_name]
    if 'equations' not in cfg:
        return cfg
    eq = cfg['equations'].get(target_key)
    if eq is None:
        raise KeyError(
            f"No equation config for target {target_key!r} in PDE {pde_name!r}; "
            f"available: {sorted(cfg['equations'].keys())}"
        )
    merged = dict(cfg)
    merged.update(eq)
    return merged


def get_pde_discovery_terms(pde_name: str, target_key: str = 'ut') -> list[str]:
    cfg = get_pde_equation_config(pde_name, target_key)
    if 'discovery_terms' in cfg:
        return list(cfg['discovery_terms'])
    return list(cfg['required_terms'])


PDE_CONFIGS = {
    'Burgers': {
        'description': 'Burgers Equation',
        'required_terms': ['u', 'ux', 'uxx'],
        'ground_truth': 'ut = -u*ux + 0.1*uxx',
        'coefficients': {'u_ux': -1.0, 'uxx': 0.1}
    },
    'chafee_infante': {
        'description': 'Chafee-Infante Equation',
        'required_terms': ['u', 'uxx'],
        'ground_truth': 'ut = uxx - u + u³',
        'coefficients': {'uxx': 1.0, 'u': -1.0, 'u_cubed': 1.0}
    },
    'Kdv': {
        'description': 'Korteweg-de Vries Equation',
        'required_terms': ['u', 'ux', 'uxxx'],
        'ground_truth': 'ut = -u*ux - 0.0025*uxxx',
        'coefficients': {'u_ux': -1.0, 'uxxx': -0.0025}
    },
    'PDE_divide': {
        'description': 'PDE with Division',
        'required_terms': ['x', 'ux', 'uxx'],
        'ground_truth': 'ut = -ux/x + 0.25*uxx',
        'coefficients': {'ux_div_x': -1.0, 'uxx': 0.25}
    },
    'PDE_compound': {
        'description': 'Compound PDE',
        'required_terms': ['u', 'ux', 'uxx'],
        'ground_truth': 'ut = ux² + u*uxx',
        'coefficients': {'ux_squared': 1.0, 'u_uxx': 1.0}
    },
    'KS': {
        'description': 'Kuramoto-Sivashinsky Equation',
        'required_terms': ['u', 'ux', 'uxx', 'uxxxx'],
        'ground_truth': 'ut = -u*ux - uxx - uxxxx',
        'coefficients': {'u_ux': -1.0, 'uxx': -1.0, 'uxxxx': -1.0}
    },
    'kdv': {
        'description': 'Korteweg-de Vries Equation (MDBench scaling)',
        'required_terms': ['u', 'ux', 'uxxx'],
        'ground_truth': 'ut = -6*u*ux - uxxx',
        'coefficients': {'u_ux': -6.0, 'uxxx': -1.0}
    },
    'advection1d': {
        'description': '1D Advection Equation (MDBench)',
        'required_terms': ['ux'],
        'ground_truth': 'ut = -0.1*ux',
        'coefficients': {'ux': -0.1}
    },
    'fisher': {
        'description': 'Fisher-KPP Equation',
        'required_terms': ['u', 'uxx'],
        'ground_truth': 'ut = 0.02*uxx + 10*u - 10*u²',
        'coefficients': {'uxx': 0.02, 'u': 10.0, 'u_squared': -10.0}
    },
    'fisher_nonlinear': {
        'description': 'Nonlinear Fisher-KPP Equation',
        'required_terms': ['u', 'ux', 'uxx'],
        'ground_truth': 'ut = 0.02*u*uxx + 0.02*ux² + 10*u - 10*u²',
        'coefficients': {'u_uxx': 0.02, 'ux_squared': 0.02, 'u': 10.0, 'u_squared': -10.0}
    },
    'allen_cahn': {
        'description': 'Allen-Cahn Equation',
        'required_terms': ['u', 'uxx', 'uyy'],
        'ground_truth': 'ut = 0.001*(uxx + uyy) - u³ + u',
        'coefficients': {'uxx': 0.001, 'uyy': 0.001, 'u_cubed': -1.0, 'u': 1.0}
    },
    'advection_diffusion_2d': {
        'description': '2D Advection-Diffusion (MDBench / DeePyMoD)',
        'required_terms': ['ux', 'uy', 'uxx', 'uyy'],
        'ground_truth': 'ut = 0.25*ux + 0.5*uy + 0.5*uxx + 0.5*uyy',
        'coefficients': {'ux': 0.25, 'uy': 0.5, 'uxx': 0.5, 'uyy': 0.5},
    },
    'heat_soil_uniform_1d_p1': {
        'description': '1D Heat in Soil uniform kappa P1 (MDBench)',
        'spatial_dim': 1,
        'required_terms': ['uxx'],
        'ground_truth': 'ut = 9.583333333333334e-07*uxx',
        'coefficients': {'uxx': 2.3 / 2400000.0},
    },
    'heat_soil_uniform_2d_p1': {
        'description': '2D Heat in Soil uniform kappa P1 (MDBench)',
        'spatial_dim': 2,
        'required_terms': ['uxx', 'uyy'],
        'ground_truth': 'ut = 9.583333333333334e-07*(uxx + uyy)',
        'coefficients': {'uxx': 2.3 / 2400000.0, 'uyy': 2.3 / 2400000.0},
    },
    'heat_soil_uniform_3d_p1': {
        'description': '3D Heat in Soil uniform kappa P1 (MDBench)',
        'spatial_dim': 3,
        'required_terms': ['uxx', 'uyy', 'uzz'],
        'ground_truth': 'ut = 9.583333333333334e-07*(uxx + uyy + uzz)',
        'coefficients': {
            'uxx': 2.3 / 2400000.0,
            'uyy': 2.3 / 2400000.0,
            'uzz': 2.3 / 2400000.0,
        },
    },
    'reaction_diffusion_2d': {
        'description': '2D FitzHugh-Nagumo-style reaction-diffusion (MDBench, d=0.1, beta=1)',
        'spatial_dim': 2,
        'state_names': ['u', 'v'],
        'equations': {
            'ut': {
                'discovery_terms': ['uxx', 'uyy', 'u', 'v'],
                'required_terms': ['uxx', 'uyy', 'u', 'v'],
                'ground_truth': (
                    'ut = 0.1*(uxx + uyy) + u - u**3 - u*v**2 + u**2*v + v**3'
                ),
                'coefficients': {'uxx': 0.1, 'uyy': 0.1},
            },
            'vt': {
                'discovery_terms': ['vxx', 'vyy', 'u', 'v'],
                'required_terms': ['vxx', 'vyy', 'u', 'v'],
                'ground_truth': (
                    'vt = 0.1*(vxx + vyy) + v - u**2*v - v**3 - u**3 - u*v**2'
                ),
                'coefficients': {'vxx': 0.1, 'vyy': 0.1},
            },
        },
    },
    'nls': {
        'description': 'Nonlinear Schrödinger system (MDBench, 1D spatial)',
        'spatial_dim': 1,
        'state_names': ['u', 'v'],
        'equations': {
            'ut': {
                'discovery_terms': ['vxx', 'u', 'v'],
                'required_terms': ['vxx', 'u', 'v'],
                'ground_truth': 'ut = 0.5*vxx + u**2*v + v**3',
                'coefficients': {'vxx': 0.5},
            },
            'vt': {
                'discovery_terms': ['uxx', 'u', 'v'],
                'required_terms': ['uxx', 'u', 'v'],
                'ground_truth': 'vt = -0.5*uxx - u*v**2 - u**3',
                'coefficients': {'uxx': -0.5},
            },
        },
    },
    'sine_gordon_sys': {
        'description': '1D 2-state sine-Gordon (synthetic)',
        'spatial_dim': 1,
        'state_names': ['u', 'v'],
        'equations': {
            'ut': {
                'discovery_terms': ['u', 'v', 'uxx'],
                'required_terms': ['u', 'v', 'uxx'],
                'ground_truth': 'ut = v',
                'coefficients': {'v': 1.0},
            },
            'vt': {
                'discovery_terms': ['u', 'v', 'uxx'],
                'required_terms': ['u', 'v', 'uxx'],
                'ground_truth': 'vt = uxx - sin(u)',
                'coefficients': {'uxx': 1.0, 'sin_u': -1.0},
            },
        },
    },
    'heat_laser': {
        'description': '3D heat with unspecified laser source (MDBench; no GT source)',
        'spatial_dim': 3,
        'source_free': True,
        'required_terms': ['uxx', 'uyy', 'x', 'y', 't'],
        'discovery_terms': ['uxx', 'uyy', 'x', 'y', 't'],
        'ground_truth': 'ut = 6.136e-6*(uxx + uyy + uzz) + Laser(x, y, t)/c',
        'coefficients': {},
    },
    'navier_stokes_channel': {
        'description': '2D Navier-Stokes channel (MDBench; no GT source)',
        'spatial_dim': 2,
        'state_names': ['u', 'v'],
        'source_free': True,
        'equations': {
            'ut': {
                'discovery_terms': ['u', 'ux', 'v', 'uy', 'uxx', 'uyy'],
                'required_terms': ['u', 'ux', 'v', 'uy', 'uxx', 'uyy'],
                'ground_truth': 'ut = -u*ux - v*uy + uxx + uyy',
                'coefficients': {},
            },
            'vt': {
                'discovery_terms': ['u', 'vx', 'v', 'vy', 'vxx', 'vyy'],
                'required_terms': ['u', 'vx', 'v', 'vy', 'vxx', 'vyy'],
                'ground_truth': 'vt = -u*vx - v*vy + vxx + vyy',
                'coefficients': {},
            },
        },
    },
    'navier_stokes_cylinder': {
        'description': '2D Navier-Stokes cylinder (MDBench; no GT source)',
        'spatial_dim': 2,
        'state_names': ['u', 'v', 'p'],
        'source_free': True,
        'equations': {
            'ut': {
                'discovery_terms': ['u', 'ux', 'v', 'uy', 'uxx', 'uyy', 'px'],
                'required_terms': ['u', 'ux', 'v', 'uy', 'uxx', 'uyy', 'px'],
                'ground_truth': 'ut = -u*ux - v*uy + 0.001*(uxx + uyy) - px',
                'coefficients': {},
            },
            'vt': {
                'discovery_terms': ['u', 'vx', 'v', 'vy', 'vxx', 'vyy', 'py'],
                'required_terms': ['u', 'vx', 'v', 'vy', 'vxx', 'vyy', 'py'],
                'ground_truth': 'vt = -u*vx - v*vy + 0.001*(vxx + vyy) - py',
                'coefficients': {},
            },
            'pt': {
                'discovery_terms': ['pxx', 'pyy', 'ux', 'uy', 'vx', 'vy'],
                'required_terms': ['pxx', 'pyy', 'ux', 'uy', 'vx', 'vy'],
                'ground_truth': 'pt = ? (incompressible; no closed pt law)',
                'coefficients': {},
            },
        },
    },
    'reaction_diffusion_cylinder': {
        'description': '2D reaction-diffusion cylinder (MDBench; no GT source)',
        'spatial_dim': 2,
        'state_names': ['u', 'v', 'p', 'a', 'b', 'c'],
        'source_free': True,
        'equations': {
            'at': {
                'discovery_terms': ['u', 'ax', 'v', 'ay', 'axx', 'ayy', 'a', 'b'],
                'required_terms': ['u', 'ax', 'v', 'ay', 'axx', 'ayy', 'a', 'b'],
                'ground_truth': 'at = -u*ax - v*ay + 0.01*(axx + ayy) - 10*a*b',
                'coefficients': {},
            },
            'bt': {
                'discovery_terms': ['u', 'bx', 'v', 'by', 'bxx', 'byy', 'a', 'b'],
                'required_terms': ['u', 'bx', 'v', 'by', 'bxx', 'byy', 'a', 'b'],
                'ground_truth': 'bt = -u*bx - v*by + 0.01*(bxx + byy) - 10*a*b',
                'coefficients': {},
            },
            'ct': {
                'discovery_terms': ['u', 'cx', 'v', 'cy', 'cxx', 'cyy', 'a', 'b', 'c'],
                'required_terms': ['u', 'cx', 'v', 'cy', 'cxx', 'cyy', 'a', 'b', 'c'],
                'ground_truth': 'ct = -u*cx - v*cy + 0.01*(cxx + cyy) + 10*a*b - 10*c',
                'coefficients': {},
            },
            'ut': {
                'discovery_terms': ['u', 'ux', 'v', 'uy', 'uxx', 'uyy', 'px'],
                'required_terms': ['u', 'ux', 'v', 'uy', 'uxx', 'uyy', 'px'],
                'ground_truth': 'ut = -u*ux - v*uy + 0.001*(uxx + uyy) - px',
                'coefficients': {},
            },
            'vt': {
                'discovery_terms': ['u', 'vx', 'v', 'vy', 'vxx', 'vyy', 'py'],
                'required_terms': ['u', 'vx', 'v', 'vy', 'vxx', 'vyy', 'py'],
                'ground_truth': 'vt = -u*vx - v*vy + 0.001*(vxx + vyy) - py',
                'coefficients': {},
            },
            'pt': {
                'discovery_terms': ['pxx', 'pyy', 'ux', 'uy', 'vx', 'vy'],
                'required_terms': ['pxx', 'pyy', 'ux', 'uy', 'vx', 'vy'],
                'ground_truth': 'pt = ? (incompressible; no closed pt law)',
                'coefficients': {},
            },
        },
    },
    'parabolic_sine_gordon': {
        'description': 'Parabolic Sine-Gordon Equation',
        'required_terms': ['u', 'uxx'],
        'ground_truth': 'ut = uxx + sin(u + c)',
        'coefficients': {'uxx': 1.0, 'sin_u': 1.0}
    },
    'exponential_reaction_diffusion': {
        'description': 'Exponential Reaction-Diffusion Equation',
        'required_terms': ['u', 'uxx'],
        'ground_truth': 'ut = uxx + exp(u)',
        'coefficients': {'uxx': 1.0, 'exp_u': 1.0}
    },
    'spherical_radial': {
        'description': '3D spherical radial diffusion + centrifugal (ell=2)',
        'required_terms': ['u', 'ux', 'uxx', 'x'],
        'ground_truth': 'ut = uxx + 2*ux/x - 6*u/x²',
        'coefficients': {'uxx': 1.0, 'ux_div_x': 2.0, 'u_div_x2': -6.0}
    },
    'burgers_huxley': {
        'description': 'Generalized Burgers-Huxley (delta=1)',
        'required_terms': ['u', 'ux', 'uxx', 'u_ux', 'u_squared', 'u_cubed'],
        'discovery_terms': ['u', 'ux', 'uxx'],
        'ground_truth': 'ut = 0.35*uxx - u*ux + 5*u² - u - 4*u³',
        'coefficients': {
            'uxx': 0.35,
            'u_ux': -1.0,
            'u_squared': 5.0,
            'u': -1.0,
            'u_cubed': -4.0,
        },
    }
}


