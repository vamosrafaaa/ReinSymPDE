from __future__ import annotations

import re
from typing import Any

import numpy as np

from reinsympde.finite_difference import FiniteDifference

FORBIDDEN_COMPOUND_IDENTIFIERS = (
    'u_squared',
    'v_squared',
    'u_cubed',
    'v_cubed',
    'u2v',
    'uv2',
)

PRIMITIVE_MULTIVAR_TERMS = (
    'u', 'ux', 'uxx', 'uxxx', 'uxxxx',
    'uy', 'uyy', 'uyyy', 'uyyyy',
    'v', 'vx', 'vxx', 'vxxx', 'vxxxx',
    'vy', 'vyy', 'vyyy', 'vyyyy',
    'x', 'y',
)


def _fd_axis_derivatives(field: np.ndarray, dx: float, dy: float, dt: float, is_2d: bool) -> dict[str, np.ndarray]:
    if is_2d:
        sx = FiniteDifference(d=1, axis=0, drop_endpoints=False)._differentiate(field, dx)
        sxx = FiniteDifference(d=2, axis=0, drop_endpoints=False)._differentiate(field, dx)
        sxxx = FiniteDifference(d=3, axis=0, drop_endpoints=False)._differentiate(field, dx)
        sxxxx = FiniteDifference(d=4, axis=0, drop_endpoints=False)._differentiate(field, dx)
        sy = FiniteDifference(d=1, axis=1, drop_endpoints=False)._differentiate(field, dy)
        syy = FiniteDifference(d=2, axis=1, drop_endpoints=False)._differentiate(field, dy)
        syyy = FiniteDifference(d=3, axis=1, drop_endpoints=False)._differentiate(field, dy)
        syyyy = FiniteDifference(d=4, axis=1, drop_endpoints=False)._differentiate(field, dy)
        time_axis = 2
    else:
        sx = FiniteDifference(d=1, axis=0, drop_endpoints=False)._differentiate(field, dx)
        sxx = FiniteDifference(d=2, axis=0, drop_endpoints=False)._differentiate(field, dx)
        sxxx = FiniteDifference(d=3, axis=0, drop_endpoints=False)._differentiate(field, dx)
        sxxxx = FiniteDifference(d=4, axis=0, drop_endpoints=False)._differentiate(field, dx)
        sy = np.zeros_like(field)
        syy = np.zeros_like(field)
        syyy = np.zeros_like(field)
        syyyy = np.zeros_like(field)
        time_axis = 1

    if field.shape[time_axis] > 1:
        st = FiniteDifference(d=1, axis=time_axis, drop_endpoints=False)._differentiate(field, dt)
        stt = FiniteDifference(d=2, axis=time_axis, drop_endpoints=False)._differentiate(field, dt)
    else:
        st = np.zeros_like(field)
        stt = np.zeros_like(field)

    return {
        'x': sx,
        'xx': sxx,
        'xxx': sxxx,
        'xxxx': sxxxx,
        'y': sy,
        'yy': syy,
        'yyy': syyy,
        'yyyy': syyyy,
        't': st,
        'tt': stt,
    }


def compute_multivar_derivatives(
    u_stack: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray | None,
    t_coords: np.ndarray,
    state_names: list[str],
    *,
    is_2d: bool,
    quiet: bool = False,
) -> dict[str, np.ndarray]:
    del quiet
    arr = np.asarray(u_stack, dtype=np.float64)
    if arr.ndim not in (3, 4):
        raise ValueError(f"Expected u stack shape (nx, nt, n_states) or (nx, ny, nt, n_states), got {arr.shape}")

    if arr.shape[-1] != len(state_names):
        raise ValueError(f"Last dim {arr.shape[-1]} != n_states {len(state_names)}")

    dx = float(x_coords[1] - x_coords[0]) if len(x_coords) > 1 else 1.0
    dy = float(y_coords[1] - y_coords[0]) if is_2d and y_coords is not None and len(y_coords) > 1 else 1.0
    dt = float(t_coords[1] - t_coords[0]) if len(t_coords) > 1 else 1.0

    derivatives: dict[str, np.ndarray] = {}
    fields: dict[str, np.ndarray] = {}
    for idx, name in enumerate(state_names):
        fields[name] = arr[..., idx]
        derivs = _fd_axis_derivatives(fields[name], dx, dy, dt, is_2d)
        derivatives[name] = fields[name]
        for suffix, value in derivs.items():
            if suffix in ('t', 'tt'):
                key = f"{name}t" if suffix == 't' else f"{name}tt"
            else:
                key = f"{name}{suffix}"
            derivatives[key] = value

    if is_2d:
        nx, ny, nt = arr.shape[0], arr.shape[1], arr.shape[2]
        derivatives['x'] = np.tile(x_coords.reshape(-1, 1, 1), (1, ny, nt))
        derivatives['y'] = np.tile(y_coords.reshape(1, -1, 1), (nx, 1, nt))
    else:
        nx, nt = arr.shape[0], arr.shape[1]
        derivatives['x'] = np.tile(x_coords.reshape(-1, 1), (1, nt))
        derivatives['y'] = np.zeros_like(derivatives['x'])

    derivatives['u'] = fields[state_names[0]]
    derivatives['ux'] = derivatives[f"{state_names[0]}x"]
    derivatives['uxx'] = derivatives[f"{state_names[0]}xx"]
    derivatives['uxxx'] = derivatives[f"{state_names[0]}xxx"]
    derivatives['uxxxx'] = derivatives[f"{state_names[0]}xxxx"]
    derivatives['uy'] = derivatives.get(f"{state_names[0]}y", np.zeros_like(derivatives['u']))
    derivatives['uyy'] = derivatives.get(f"{state_names[0]}yy", np.zeros_like(derivatives['u']))
    derivatives['uyyy'] = derivatives.get(f"{state_names[0]}yyy", np.zeros_like(derivatives['u']))
    derivatives['uyyyy'] = derivatives.get(f"{state_names[0]}yyyy", np.zeros_like(derivatives['u']))
    derivatives['ut'] = derivatives[f"{state_names[0]}t"]
    derivatives['utt'] = derivatives[f"{state_names[0]}tt"]
    if len(state_names) > 1:
        derivatives['vt'] = derivatives[f"{state_names[1]}t"]
        derivatives['vtt'] = derivatives.get(f"{state_names[1]}tt", np.zeros_like(derivatives['vt']))

    return derivatives


def multivar_term_operators_list(state_names: list[str], *, is_2d: bool) -> list[str]:
    terms: list[str] = []
    for name in state_names:
        terms.extend([name, f"{name}x", f"{name}xx", f"{name}xxx", f"{name}xxxx"])
        if is_2d:
            terms.extend([f"{name}y", f"{name}yy", f"{name}yyy", f"{name}yyyy"])
    if is_2d:
        terms.extend(['x', 'y'])
    else:
        terms.append('x')
    return terms


def build_term_pool_slice(
    derivatives_dict: dict[str, np.ndarray],
    batch_indices: np.ndarray,
    selectable_term_names: list[str],
    *,
    is_2d: bool,
    u_shape: tuple[int, ...],
    x_coords: np.ndarray,
    y_coords: np.ndarray | None,
) -> dict[str, np.ndarray]:
    pool: dict[str, np.ndarray] = {}
    for name in selectable_term_names:
        if name not in derivatives_dict:
            raise KeyError(f"Missing term {name!r} in derivatives_dict")
        pool[name] = np.asarray(derivatives_dict[name], dtype=np.float64).reshape(-1)[batch_indices]

    return pool


def build_eval_locals(
    derivatives_dict: dict[str, np.ndarray],
    u_original: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray | None,
    *,
    is_2d: bool,
    t_coords: np.ndarray | None = None,
) -> dict[str, Any]:
    locals_dict: dict[str, Any] = {
        'np': np,
        'pi': np.pi,
        'sin': np.sin,
        'cos': np.cos,
        'tan': np.tan,
        'arctan': np.arctan,
        'exp': np.exp,
        'log': np.log,
        'sqrt': np.sqrt,
        'abs': np.abs,
        'Abs': np.abs,
        'e': np.e,
    }
    skip = {'x', 'y', 't'}
    for key, arr in derivatives_dict.items():
        if key in skip and isinstance(arr, np.ndarray) and arr.ndim > 1:
            continue
        if key in FORBIDDEN_COMPOUND_IDENTIFIERS:
            continue
        locals_dict[key] = np.asarray(arr, dtype=np.float64).reshape(-1)

    if is_2d:
        x_coord_full_flat = np.tile(
            x_coords.reshape(-1, 1, 1), (1, u_original.shape[1], u_original.shape[2])
        ).flatten()
        y_coord_full_flat = np.tile(
            y_coords.reshape(1, -1, 1), (u_original.shape[0], 1, u_original.shape[2])
        ).flatten()
    else:
        x_coord_full_flat = np.tile(x_coords.reshape(-1, 1), (1, u_original.shape[1])).flatten()
        y_coord_full_flat = np.zeros_like(x_coord_full_flat)
    locals_dict.setdefault('x', x_coord_full_flat)
    locals_dict.setdefault('y', y_coord_full_flat)
    shape = tuple(u_original.shape)
    if len(shape) >= 2:
        nt = int(shape[-1])
        if t_coords is None:
            t_1d = np.linspace(0.0, 1.0, nt, dtype=np.float64)
        else:
            t_1d = np.asarray(t_coords, dtype=np.float64).ravel()
            if t_1d.size != nt:
                t_1d = np.linspace(0.0, 1.0, nt, dtype=np.float64)
        lead = int(np.prod(shape[:-1]))
        t_coord_full_flat = np.tile(t_1d.reshape(1, -1), (lead, 1)).reshape(-1)
        locals_dict.setdefault('t', t_coord_full_flat)
    return locals_dict


def reference_field_shape(u_stack: np.ndarray) -> tuple[int, ...]:
    if u_stack.ndim == 4:
        return tuple(int(v) for v in u_stack.shape[:3])
    if u_stack.ndim == 3:
        return tuple(int(v) for v in u_stack.shape[:2])
    raise ValueError(f"Unsupported u_stack shape: {u_stack.shape}")


def uses_multivar_derivatives(derivatives_dict: dict[str, np.ndarray]) -> bool:
    return 'v' in derivatives_dict and 'vt' in derivatives_dict


