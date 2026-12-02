"""Simulator of post-excitation carrier transport in a trap-rich disordered semiconductor.

A short excitation pulse deposits a localized free-carrier packet. The simulator then evolves
the free-carrier density ``n(x, t)`` coupled to two hidden fields:

* ``theta(x, t)``: occupancy of a saturable trap population that captures and releases carriers;
* ``q(x, t)``: an ionic screening field that relaxes toward the local free and trapped charge
  and drives carrier drift.

Carriers also diffuse and recombine through monomolecular and bimolecular channels. The
diffusivity, the trap capacity and the monomolecular recombination rate are modulated by smooth
static disorder. Only the carrier density is exposed to discovery; no closed-form equation for
``n`` alone is written anywhere in this file.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Dict

import numpy as np


def _laplacian_neumann(field: np.ndarray, dx: float) -> np.ndarray:
    padded = np.pad(np.asarray(field, dtype=np.float64), (1, 1), mode="edge")
    return (padded[2:] - 2.0 * padded[1:-1] + padded[:-2]) / (float(dx) ** 2)


def _transport_rhs(n, q, diffusion_local, screening, dx):
    """Conservative face-flux form of diffusion plus screening-driven drift (zero-flux walls)."""
    n = np.asarray(n, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    diffusion_local = np.asarray(diffusion_local, dtype=np.float64)
    step = float(dx)
    if n.size < 2:
        return np.zeros_like(n)
    d_face = 0.5 * (diffusion_local[:-1] + diffusion_local[1:])
    n_face = 0.5 * (n[:-1] + n[1:])
    n_face_grad = (n[1:] - n[:-1]) / step
    q_face_grad = (q[1:] - q[:-1]) / step
    flux_face = -d_face * n_face_grad + float(screening) * n_face * q_face_grad
    flux_left = np.zeros_like(n)
    flux_right = np.zeros_like(n)
    flux_left[1:] = flux_face
    flux_right[:-1] = flux_face
    return -((flux_right - flux_left) / step)


def gaussian_kernel_1d(sigma_cells: float) -> np.ndarray:
    sigma = float(sigma_cells)
    if sigma <= 0.0:
        return np.asarray([1.0], dtype=np.float64)
    radius = max(1, int(np.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= np.sum(kernel)
    return kernel.astype(np.float64)


def smooth_1d(field: np.ndarray, sigma_cells: float) -> np.ndarray:
    kernel = gaussian_kernel_1d(sigma_cells)
    radius = int(kernel.size // 2)
    if radius == 0:
        return np.asarray(field, dtype=np.float64)
    padded = np.pad(np.asarray(field, dtype=np.float64), (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _gaussian_profile(x: np.ndarray, center: float, sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 1e-12)
    return np.exp(-0.5 * ((np.asarray(x, dtype=np.float64) - float(center)) / sigma) ** 2)


def _normalize_nonconstant(field: np.ndarray) -> np.ndarray:
    arr = np.asarray(field, dtype=np.float64)
    arr = arr - np.mean(arr)
    std = float(np.std(arr))
    if std <= 1e-12:
        return np.zeros_like(arr)
    return arr / std


@dataclass(frozen=True)
class CarrierTransportParams:
    """Microscopic parameters of the simulator (see ``config.json``)."""

    carrier_diffusion: float
    carrier_diffusion_disorder_strength: float
    screening_drift_strength: float
    trap_capture_rate: float
    trap_release_rate: float
    monomolecular_recombination_rate: float
    bimolecular_recombination_rate: float
    trap_capacity_base: float
    trap_capacity_disorder_strength: float
    recombination_disorder_strength: float
    disorder_smooth_sigma_cells: float
    ionic_diffusion: float
    ionic_relax_time: float
    ionic_carrier_coupling: float
    ionic_trap_coupling: float
    pulse_center_fraction: float
    pulse_center_jitter_fraction: float
    pulse_width_fraction: float
    pulse_width_jitter_fraction: float
    pulse_amplitude: float
    pulse_amplitude_jitter_fraction: float
    pulse_time_envelope_power: float
    initial_trap_fill_fraction: float
    background_carrier_density: float
    max_carrier_density: float
    max_abs_screening: float
    cfl_safety: float

    @staticmethod
    def from_dict(d: dict) -> "CarrierTransportParams":
        names = [f.name for f in fields(CarrierTransportParams)]
        missing = [name for name in names if name not in d]
        if missing:
            raise KeyError(f"Missing simulator parameters: {missing}")
        return CarrierTransportParams(**{name: float(d[name]) for name in names})


def resolve_substeps(params: CarrierTransportParams, diffusion_local, dt: float, dx: float) -> int:
    """Number of explicit sub-steps per recorded step from the diffusion, drift and capture limits."""
    safety = float(params.cfl_safety)
    if not np.isfinite(safety) or safety <= 0.0:
        raise ValueError(f"cfl_safety must be positive, got {safety}")
    d_max = float(np.max(np.asarray(diffusion_local, dtype=np.float64)))
    drift_alpha = (
        abs(float(params.screening_drift_strength))
        * float(params.ionic_carrier_coupling)
        * float(params.max_carrier_density)
    )
    n_diff = int(np.ceil(float(dt) * (d_max + drift_alpha) / (safety * float(dx) ** 2)))
    n_cap = int(np.ceil(float(dt) * float(params.trap_capture_rate) / safety))
    sub = max(1, n_diff, n_cap)
    if sub > 256:
        raise RuntimeError(f"Unstable configuration: {sub} sub-steps per step would be required")
    return sub


def evolve_carrier_transport(
    *,
    x: np.ndarray,
    dt: float,
    warmup_steps: int,
    steps: int,
    record_every: int,
    params: CarrierTransportParams,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Run one excitation-and-relaxation experiment.

    The excitation pulse acts during ``warmup_steps``; recording starts when the pulse ends and
    covers ``steps`` further steps, stored every ``record_every`` steps. Returns the hidden clean
    carrier density ``n_clean[T, Nx]`` and the hidden fields ``theta`` and ``q``.
    """
    x = np.asarray(x, dtype=np.float64)
    dx = float(x[1] - x[0]) if x.size > 1 else 1.0
    nx = int(x.shape[0])
    rng = np.random.default_rng(int(seed))

    disorder_raw = rng.normal(0.0, 1.0, size=nx)
    disorder_profile = _normalize_nonconstant(smooth_1d(disorder_raw, params.disorder_smooth_sigma_cells))
    disorder_profile = np.clip(disorder_profile, -2.5, 2.5)

    trap_capacity = params.trap_capacity_base * (
        1.0 + params.trap_capacity_disorder_strength * disorder_profile
    )
    trap_capacity = np.clip(trap_capacity, 0.05, None)

    diffusion_local = params.carrier_diffusion * (
        1.0 + params.carrier_diffusion_disorder_strength * disorder_profile
    )
    diffusion_local = np.clip(diffusion_local, 0.15 * params.carrier_diffusion, None)

    recombination_local = params.monomolecular_recombination_rate * (
        1.0 + params.recombination_disorder_strength * disorder_profile
    )
    recombination_local = np.clip(recombination_local, 0.05 * params.monomolecular_recombination_rate, None)

    length = float(x[-1] - x[0] + dx)
    center = length * (
        params.pulse_center_fraction + rng.uniform(-1.0, 1.0) * params.pulse_center_jitter_fraction
    )
    center = float(np.clip(center, x[0] + 0.05 * length, x[-1] - 0.05 * length))
    sigma = length * params.pulse_width_fraction * (
        1.0 + rng.uniform(-1.0, 1.0) * params.pulse_width_jitter_fraction
    )
    sigma = float(max(sigma, 2.0 * dx))
    amplitude = params.pulse_amplitude * (
        1.0 + rng.uniform(-1.0, 1.0) * params.pulse_amplitude_jitter_fraction
    )
    amplitude = float(max(amplitude, 0.05))

    spatial_pulse = _gaussian_profile(x, center, sigma)
    spatial_pulse /= max(float(np.max(spatial_pulse)), 1e-12)

    n = np.full(nx, params.background_carrier_density, dtype=np.float64)
    theta = np.full(nx, params.initial_trap_fill_fraction, dtype=np.float64)
    theta = np.clip(theta + 0.015 * disorder_profile, 0.0, 1.0)
    q = np.zeros(nx, dtype=np.float64)

    substeps = resolve_substeps(params, diffusion_local, dt, dx)
    dt_sub = float(dt) / float(substeps)

    rec_steps = list(range(0, int(steps) + 1, int(record_every)))
    n_record = np.empty((len(rec_steps), nx), dtype=np.float32)
    theta_record = np.empty_like(n_record)
    q_record = np.empty_like(n_record)

    def step_with_source(source_profile: np.ndarray) -> None:
        nonlocal n, theta, q
        for _ in range(substeps):
            q_xx = _laplacian_neumann(q, dx)
            transport_rhs = _transport_rhs(n, q, diffusion_local, params.screening_drift_strength, dx)

            trap_fill_rate = params.trap_capture_rate * n * (1.0 - theta) - params.trap_release_rate * theta
            trap_exchange = trap_capacity * trap_fill_rate

            occupied_traps = trap_capacity * theta
            q_equilibrium = params.ionic_carrier_coupling * n + params.ionic_trap_coupling * occupied_traps
            q_rhs = params.ionic_diffusion * q_xx + (q_equilibrium - q) / max(params.ionic_relax_time, 1e-6)

            recombination = recombination_local * n + params.bimolecular_recombination_rate * n * n
            n_rhs = transport_rhs - trap_exchange - recombination + source_profile
            theta_rhs = trap_fill_rate

            n = np.clip(n + dt_sub * n_rhs, 0.0, params.max_carrier_density)
            theta = np.clip(theta + dt_sub * theta_rhs, 0.0, 1.0)
            q = np.clip(q + dt_sub * q_rhs, -params.max_abs_screening, params.max_abs_screening)

    for step_idx in range(int(warmup_steps)):
        phase = (float(step_idx) + 0.5) / max(float(warmup_steps), 1.0)
        envelope = np.sin(np.pi * phase) ** params.pulse_time_envelope_power
        step_with_source(amplitude * envelope * spatial_pulse)

    rec_lookup = {step: idx for idx, step in enumerate(rec_steps)}
    n_record[0] = n.astype(np.float32)
    theta_record[0] = theta.astype(np.float32)
    q_record[0] = q.astype(np.float32)

    for step_idx in range(1, int(steps) + 1):
        step_with_source(np.zeros_like(n))
        out_idx = rec_lookup.get(step_idx)
        if out_idx is not None:
            n_record[out_idx] = n.astype(np.float32)
            theta_record[out_idx] = theta.astype(np.float32)
            q_record[out_idx] = q.astype(np.float32)

    return {
        "n_clean": n_record.astype(np.float32),
        "theta": theta_record.astype(np.float32),
        "q": q_record.astype(np.float32),
        "disorder_profile": disorder_profile.astype(np.float32),
    }
