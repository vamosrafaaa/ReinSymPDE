"""Data generation for the PDEs with richer operators (Supplementary Note 2).

Both datasets are produced by method-of-lines integration of a second-order finite-difference
semi-discretisation and are written in MDBench ``.npz`` layout (``u[Nx, T, 1]``, ``du``, ``x``, ``t``).

* Parabolic double sine-Gordon, ``u_t = u_xx + sin(u) + 0.5 sin(2u)``, periodic boundaries,
  integrated with the explicit Dormand-Prince Runge-Kutta pair (RK45).
* Exponential reaction-diffusion, ``u_t = u_xx + exp(u)``, Neumann boundaries, integrated with
  the implicit Radau IIA scheme.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
from scipy.integrate import solve_ivp


def laplacian_periodic(u: np.ndarray, dx: float) -> np.ndarray:
    out = np.zeros_like(u)
    out[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / (dx**2)
    out[0] = (u[1] - 2 * u[0] + u[-1]) / (dx**2)
    out[-1] = (u[0] - 2 * u[-1] + u[-2]) / (dx**2)
    return out


def laplacian_neumann(u: np.ndarray, dx: float) -> np.ndarray:
    out = np.zeros_like(u)
    out[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / (dx**2)
    out[0] = (2 * u[1] - 2 * u[0]) / (dx**2)
    out[-1] = (2 * u[-2] - 2 * u[-1]) / (dx**2)
    return out


def _integrate(
    rhs: Callable[[np.ndarray, float], np.ndarray],
    u0: np.ndarray,
    x: np.ndarray,
    t: np.ndarray,
    *,
    method: str,
    rtol: float,
    atol: float,
) -> Dict[str, np.ndarray]:
    dx = float(x[1] - x[0])
    horizon = float(t[-1])
    sol = solve_ivp(
        fun=lambda _t, u: rhs(u, dx),
        t_span=(0, horizon),
        y0=u0,
        t_eval=t,
        method=method,
        rtol=rtol,
        atol=atol,
        max_step=horizon / 1000,
    )
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")
    u = sol.y.reshape(x.size, t.size)
    du = np.gradient(u, t, axis=1)
    return {"u": u[..., None], "du": du[..., None], "x": x, "t": t}


def double_sine_gordon(
    nx: int = 256, nt: int = 400, length: float = 15.0, horizon: float = 3.0, amplitude: float = 3.14
) -> Dict[str, np.ndarray]:
    """Parabolic double sine-Gordon field from a bipolar pair of Gaussian lobes."""
    x = np.linspace(0, length, nx)
    t = np.linspace(0, horizon, nt)
    x_plus, x_minus = length / 3, 2 * length / 3
    sigma = length / 12
    u0 = amplitude * (
        np.exp(-(((x - x_plus) / sigma) ** 2)) - 0.8 * np.exp(-(((x - x_minus) / sigma) ** 2))
    )
    return _integrate(
        lambda u, dx: laplacian_periodic(u, dx) + np.sin(u) + 0.5 * np.sin(2 * u),
        u0,
        x,
        t,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
    )


def exponential_reaction_diffusion(
    nx: int = 200,
    nt: int = 120,
    length: float = 2.0,
    horizon: float = 0.035,
    amplitude: float = 1.3,
    offset: float = 2.275,
    periods: int = 1,
) -> Dict[str, np.ndarray]:
    """Exponential reaction-diffusion field from a cosine with offset."""
    x = np.linspace(0, length, nx)
    t = np.linspace(0, horizon, nt)
    u0 = amplitude * np.cos(2 * np.pi * periods / length * x) + offset
    return _integrate(
        lambda u, dx: laplacian_neumann(u, dx) + np.exp(u),
        u0,
        x,
        t,
        method="Radau",
        rtol=1e-6,
        atol=1e-8,
    )


GENERATORS: Dict[str, Tuple[Callable[[], Dict[str, np.ndarray]], str]] = {
    "parabolic_double_sine_gordon": (double_sine_gordon, "u_t = u_xx + sin(u) + 0.5*sin(2*u)"),
    "exponential_reaction_diffusion": (exponential_reaction_diffusion, "u_t = u_xx + exp(u)"),
}


def generate(dataset: str, out_npz: Path) -> Path:
    """Generate one dataset and store it in MDBench ``.npz`` layout."""
    builder, _ = GENERATORS[dataset]
    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **builder())
    return out_npz


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate the datasets of the PDEs with richer operators.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "richer_operators" / "data")
    cli = parser.parse_args()
    for name in GENERATORS:
        print(generate(name, cli.output_dir / f"{name}.npz"))
