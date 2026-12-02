"""Camera-like acquisition model applied to the clean carrier-density field.

The field is recorded through, in order: finite exposure over neighbouring frames, Gaussian
optical blur, smooth spatial sensor-sensitivity variation, signal-dependent shot noise plus
readout noise, and detector clipping.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from experiments.simulation.carrier_transport import gaussian_kernel_1d, smooth_1d


def _combine_seed(seed: Optional[int], cfg_seed: Any = 0, salt: int = 0) -> int:
    base = 0 if seed is None else int(seed)
    return int((base + int(cfg_seed or 0) + int(salt)) % (2**32 - 1))


def apply_exposure(field: np.ndarray, exposure_cfg: Optional[Dict[str, Any]]) -> np.ndarray:
    """Average each frame with its neighbours (boxcar exposure window)."""
    if not exposure_cfg:
        return np.asarray(field, dtype=np.float32)
    window = int(exposure_cfg.get("window_frames", 1))
    if window <= 1:
        return np.asarray(field, dtype=np.float32)
    if window % 2 == 0:
        window += 1
    radius = window // 2
    field_tx = np.asarray(field, dtype=np.float64)
    padded = np.pad(field_tx, ((radius, radius), (0, 0)), mode="edge")
    out = np.empty_like(field_tx)
    for ti in range(field_tx.shape[0]):
        out[ti] = np.mean(padded[ti : ti + window], axis=0)
    return out.astype(np.float32)


def apply_blur(field: np.ndarray, blur_cfg: Optional[Dict[str, Any]]) -> np.ndarray:
    """Gaussian optical blur along the spatial axis."""
    if not blur_cfg:
        return np.asarray(field, dtype=np.float32)
    kernel = gaussian_kernel_1d(float(blur_cfg.get("sigma_cells", 0.0)))
    radius = int(kernel.size // 2)
    if radius == 0:
        return np.asarray(field, dtype=np.float32)
    field_tx = np.asarray(field, dtype=np.float64)
    out = np.empty_like(field_tx)
    for ti in range(field_tx.shape[0]):
        row = np.pad(field_tx[ti], (radius, radius), mode="edge")
        out[ti] = np.convolve(row, kernel, mode="valid")
    return out.astype(np.float32)


def sensor_sensitivity(
    x: np.ndarray, sensitivity_cfg: Optional[Dict[str, Any]], seed: Optional[int]
) -> Optional[np.ndarray]:
    """Smooth random pixel-to-pixel gain profile of the sensor."""
    if not sensitivity_cfg:
        return None
    rng = np.random.default_rng(_combine_seed(seed, sensitivity_cfg.get("seed", 0), 659))
    raw = rng.normal(0.0, 1.0, size=int(x.shape[0]))
    smooth = smooth_1d(raw, float(sensitivity_cfg.get("smooth_sigma_cells", 10.0)))
    smooth = smooth - float(np.mean(smooth))
    std = float(np.std(smooth))
    if std > 1e-12:
        smooth = smooth / std
    strength = float(sensitivity_cfg.get("strength", 0.05))
    sensitivity = 1.0 + strength * smooth
    clip_min = float(sensitivity_cfg.get("clip_min", 0.75))
    clip_max = float(sensitivity_cfg.get("clip_max", 1.25))
    return np.clip(sensitivity, clip_min, clip_max).astype(np.float32)


def add_camera_noise(
    field: np.ndarray, noise_cfg: Optional[Dict[str, Any]], seed: Optional[int] = None
) -> np.ndarray:
    """Signal-dependent shot noise plus signal-independent readout noise."""
    if not noise_cfg:
        return np.asarray(field, dtype=np.float32)
    out = np.asarray(field, dtype=np.float32).copy()
    valid = np.isfinite(out)
    if not np.any(valid):
        return out
    rng = np.random.default_rng(_combine_seed(seed, noise_cfg.get("seed", 0), 853))
    dark_offset = float(noise_cfg.get("dark_offset", 0.0))
    shot_sigma_rel = float(noise_cfg.get("shot_sigma_rel", 0.0))
    readout_sigma = float(noise_cfg.get("readout_sigma_abs", 0.0))
    signal = np.maximum(out[valid] + dark_offset, 0.0)
    shot_sigma = shot_sigma_rel * np.sqrt(signal + 1e-12)
    noise = rng.normal(0.0, shot_sigma) + rng.normal(0.0, readout_sigma, size=int(np.sum(valid)))
    out[valid] = out[valid] + dark_offset + noise
    return out


def apply_clipping(field: np.ndarray, saturation_cfg: Optional[Dict[str, Any]]) -> np.ndarray:
    """Detector clipping to its dynamic range."""
    if not saturation_cfg:
        return np.asarray(field, dtype=np.float32)
    out = np.asarray(field, dtype=np.float32)
    return np.clip(out, saturation_cfg.get("min", None), saturation_cfg.get("max", None)).astype(np.float32)


def acquire(
    *,
    n_clean: np.ndarray,
    x: np.ndarray,
    acquisition_cfg: Optional[Dict[str, Any]],
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Record the clean field ``n_clean[T, Nx]`` through the acquisition model."""
    cfg = acquisition_cfg or {}
    out = apply_exposure(n_clean, cfg.get("exposure"))
    out = apply_blur(out, cfg.get("blur"))

    extras: Dict[str, np.ndarray] = {}
    gain = sensor_sensitivity(np.asarray(x, dtype=np.float64), cfg.get("sensitivity"), seed)
    if gain is not None:
        out = (np.asarray(out, dtype=np.float32) * gain[None, :]).astype(np.float32)
        extras["sensor_sensitivity"] = gain.astype(np.float32)

    out = add_camera_noise(out, cfg.get("noise"), seed=seed)
    out = apply_clipping(out, cfg.get("saturation"))
    return out.astype(np.float32), extras
