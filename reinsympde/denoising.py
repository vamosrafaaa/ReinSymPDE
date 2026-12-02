import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Union, Optional, Tuple
import time
import os
import json


class DenoiserDataset(Dataset):

    def __init__(self, coords, u_values, noise_level=0.0, is_validation=False, noise_seed=None,
                 noise_distribution: str = "gaussian"):
        self.coords = torch.tensor(coords, dtype=torch.float32)
        self.u_clean = torch.tensor(u_values, dtype=torch.float32).reshape(-1, 1)

        self.u_noisy = self.u_clean.clone()

        self.is_validation = is_validation
        self.targets = self.u_noisy

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx):
        return self.coords[idx], self.targets[idx]


class _FastIndexLoader:

    def __init__(self, coords, targets, batch_size, shuffle, device):
        self.coords = torch.as_tensor(coords, dtype=torch.float32).to(device)
        self.targets = torch.as_tensor(targets, dtype=torch.float32).to(device)
        if self.targets.ndim == 1:
            self.targets = self.targets.view(-1, 1)
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self._n = int(self.coords.shape[0])
        self._n_batches = (
            (self._n + self.batch_size - 1) // self.batch_size if self._n else 0
        )

    def __len__(self):
        return self._n_batches

    def __iter__(self):
        n = self._n
        bs = self.batch_size
        if n <= 0:
            return
        if self.shuffle:
            order = torch.randperm(n)
        else:
            order = torch.arange(n, dtype=torch.long)
        device = self.coords.device
        for start in range(0, n, bs):
            idx = order[start : start + bs].to(device)
            yield self.coords[idx], self.targets[idx]


def _make_point_mode_loaders(
    train_dataset_full,
    val_dataset_full,
    train_indices,
    val_indices,
    batch_size,
    device,
    fast_loader=False,
):
    if bool(fast_loader):
        if torch.is_tensor(train_indices):
            tr_idx = train_indices.long().cpu()
        else:
            tr_idx = torch.as_tensor(train_indices, dtype=torch.long)
        if torch.is_tensor(val_indices):
            va_idx = val_indices.long().cpu()
        else:
            va_idx = torch.as_tensor(val_indices, dtype=torch.long)
        train_loader = _FastIndexLoader(
            train_dataset_full.coords[tr_idx],
            train_dataset_full.targets[tr_idx],
            batch_size,
            shuffle=True,
            device=device,
        )
        val_loader = _FastIndexLoader(
            val_dataset_full.coords[va_idx],
            val_dataset_full.targets[va_idx],
            batch_size,
            shuffle=False,
            device=device,
        )
        return train_loader, val_loader
    train_dataset = torch.utils.data.Subset(train_dataset_full, train_indices)
    val_dataset = torch.utils.data.Subset(val_dataset_full, val_indices)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


class DenoiserPatchDataset(Dataset):

    def __init__(self, coords, u_values, grid_shape, patch_size=None, noise_level=0.0, is_validation=False,
                 pre_smooth: bool = False, smooth_sigma_px: float = 1.0, smooth_sigma_t: float = 1.0,
                 pre_smooth_method: str = 'gaussian', preclip_outliers: bool = False, preclip_k: float = 3.0,
                 tv_backend: str = 'torch', tv_weight: float = 0.08, tv_iterations: int = 50,
                 median_ksize_x: int = 3, median_ksize_t: int = 3, padding_mode: str = 'reflect',
                 wavelet_name: str = 'sym8', wavelet_levels: Union[str, int] = 'auto',
                 wavelet_threshold_mode: str = 'bayes', wavelet_threshold_type: str = 'soft',
                 wavelet_sigma_estimation: str = 'mad', wavelet_post_temporal_sg: bool = False,
                 wavelet_post_temporal_window: int = 7, wavelet_post_temporal_poly: int = 2,
                 temporal_only_smoothing: bool = False, temporal_only_method: str = 'savgol',
                 temporal_only_window: int = 7, temporal_only_poly: int = 2, temporal_only_sigma_t: float = 1.0,
                 temporal_only_sigma_px: float = 0.3,
                 post_savgol_after_presmooth: bool = False, post_savgol_window: int = 7,
                 post_savgol_poly: int = 2,
                 anisotropic_n_iter: int = 10, anisotropic_kappa: float = 50.0, anisotropic_gamma: float = 0.1,
                 bilateral_sigma_color: float = 0.1, bilateral_sigma_space: float = 1.0, bilateral_ksize: int = 5,
                 derivative_aware_presmooth: bool = False, derivative_max_order: int = 4,
                 derivative_base_cutoff_ratio: float = 0.4, derivative_spectral_dims: str = 'xt',
                 noise_seed=None, noise_distribution: str = "gaussian", random_patches: bool = False,
                 patch_size_range: Optional[Tuple[int, int]] = None):
        self.coords = torch.tensor(coords, dtype=torch.float32)
        self.u_clean = torch.tensor(u_values, dtype=torch.float32)
        self.grid_shape = grid_shape
        self.is_validation = is_validation
        self.random_patches = random_patches
        self.patch_size_range = patch_size_range
        self.pre_smooth = pre_smooth
        self.smooth_sigma_px = float(smooth_sigma_px)
        self.smooth_sigma_t = float(smooth_sigma_t)
        self.pre_smooth_method = str(pre_smooth_method or 'gaussian')
        self.preclip_outliers = bool(preclip_outliers)
        self.preclip_k = float(preclip_k)
        self.tv_backend = str(tv_backend or 'torch')
        self.tv_weight = float(tv_weight)
        self.tv_iterations = int(tv_iterations)
        self.median_ksize_x = int(median_ksize_x)
        self.median_ksize_t = int(median_ksize_t)
        self.padding_mode = str(padding_mode or 'reflect')
        self.wavelet_name = str(wavelet_name or 'sym8')
        self.wavelet_levels = wavelet_levels
        self.wavelet_threshold_mode = str(wavelet_threshold_mode or 'bayes')
        self.wavelet_threshold_type = str(wavelet_threshold_type or 'soft')
        self.wavelet_sigma_estimation = str(wavelet_sigma_estimation or 'mad')
        self.wavelet_post_temporal_sg = bool(wavelet_post_temporal_sg)
        self.wavelet_post_temporal_window = int(wavelet_post_temporal_window)
        self.wavelet_post_temporal_poly = int(wavelet_post_temporal_poly)
        self.temporal_only_smoothing = bool(temporal_only_smoothing)
        self.temporal_only_method = str(temporal_only_method or 'savgol')
        self.temporal_only_window = int(temporal_only_window)
        self.temporal_only_poly = int(temporal_only_poly)
        self.temporal_only_sigma_t = float(temporal_only_sigma_t)
        self.temporal_only_sigma_px = float(temporal_only_sigma_px)
        self.post_savgol_after_presmooth = bool(post_savgol_after_presmooth)
        self.post_savgol_window = int(post_savgol_window)
        self.post_savgol_poly = int(post_savgol_poly)
        self.anisotropic_n_iter = int(anisotropic_n_iter)
        self.anisotropic_kappa = float(anisotropic_kappa)
        self.anisotropic_gamma = float(anisotropic_gamma)
        self.bilateral_sigma_color = float(bilateral_sigma_color)
        self.bilateral_sigma_space = float(bilateral_sigma_space)
        self.bilateral_ksize = int(bilateral_ksize)
        self.derivative_aware_presmooth = bool(derivative_aware_presmooth)
        self.derivative_max_order = int(derivative_max_order)
        self.derivative_base_cutoff_ratio = float(derivative_base_cutoff_ratio)
        self.derivative_spectral_dims = str(derivative_spectral_dims or 'xt')

        self.coords_grid = self.coords.view(*grid_shape, self.coords.shape[-1])
        self.u_clean_grid = self.u_clean.view(*grid_shape)

        self.u_noisy_grid = self.u_clean_grid.clone()

        if patch_size is None:
            self.patch_size = tuple(max(4, dim // 4) for dim in grid_shape)
        else:
            self.patch_size = patch_size

        self.patch_positions = []
        if len(grid_shape) == 3:
            nx, ny, nt = grid_shape
            px, py, pt = self.patch_size
            sx = px if self.random_patches else max(1, px // 2)
            sy = py if self.random_patches else max(1, py // 2)
            st = pt if self.random_patches else max(1, pt // 2)
            for i in range(0, nx - px + 1, sx):
                for j in range(0, ny - py + 1, sy):
                    for k in range(0, nt - pt + 1, st):
                        self.patch_positions.append((i, j, k))

        self.target_grid = self.u_noisy_grid


    def __len__(self):
        return len(self.patch_positions)

    def __getitem__(self, idx):
        current_patch_size = self.patch_size
        pos = self.patch_positions[idx]

        if len(self.grid_shape) == 3:
            i, j, k = pos
            px, py, pt = current_patch_size

            coords_patch = self.coords_grid[i:i+px, j:j+py, k:k+pt].reshape(-1, self.coords_grid.shape[-1])
            targets_patch = self.target_grid[i:i+px, j:j+py, k:k+pt].reshape(-1, 1)

            return coords_patch, targets_patch, (px, py, pt)


def compute_derivatives_autodiff(model, coords, create_graph=True):
    if not coords.requires_grad:
        coords = coords.detach().requires_grad_(True)

    u = model(coords)

    def safe_grad(outputs, inputs, create_graph=True, retain_graph=True):
        try:
            if not torch.is_grad_enabled() or not getattr(outputs, "requires_grad", False) or not getattr(inputs, "requires_grad", False):
                return torch.zeros_like(outputs)
            grad = torch.autograd.grad(
                outputs=outputs,
                inputs=inputs,
                grad_outputs=torch.ones_like(outputs),
                create_graph=create_graph,
                retain_graph=retain_graph,
                allow_unused=True
            )[0]
            return grad if grad is not None else torch.zeros_like(outputs)
        except Exception as e:
            if torch.is_grad_enabled():
                print(f"Gradient computation failed: {e}")
            return torch.zeros_like(outputs)

    if coords.shape[1] == 2:
        x = coords[:, 0:1].clone().detach().requires_grad_(True)
        t = coords[:, 1:2].clone().detach().requires_grad_(True)

        coords_new = torch.cat([x, t], dim=1)
        u = model(coords_new)

        u_x = safe_grad(u, x, create_graph, True)
        u_t = safe_grad(u, t, create_graph, True)

        u_xx = safe_grad(u_x, x, create_graph, True)

        u_xxx = safe_grad(u_xx, x, create_graph, True)

        u_xxxx = safe_grad(u_xxx, x, create_graph, True)

        derivatives = {
            'u': u,
            'ux': u_x,
            'uxx': u_xx,
            'uxxx': u_xxx,
            'uxxxx': u_xxxx,
            'ut': u_t,
            'uy': torch.zeros_like(u),
            'uyy': torch.zeros_like(u),
            'uyyy': torch.zeros_like(u),
            'uyyyy': torch.zeros_like(u),
        }

    elif coords.shape[1] == 3:
        x = coords[:, 0:1].clone().detach().requires_grad_(True)
        y = coords[:, 1:2].clone().detach().requires_grad_(True)
        t = coords[:, 2:3].clone().detach().requires_grad_(True)

        coords_new = torch.cat([x, y, t], dim=1)
        u = model(coords_new)

        u_x = safe_grad(u, x, create_graph, True)
        u_y = safe_grad(u, y, create_graph, True)
        u_t = safe_grad(u, t, create_graph, True)

        u_xx = safe_grad(u_x, x, create_graph, True)
        u_yy = safe_grad(u_y, y, create_graph, True)

        u_xxx = safe_grad(u_xx, x, create_graph, True)
        u_yyy = safe_grad(u_yy, y, create_graph, True)

        u_xxxx = safe_grad(u_xxx, x, create_graph, True)
        u_yyyy = safe_grad(u_yyy, y, create_graph, True)

        derivatives = {
            'u': u,
            'ux': u_x,
            'uxx': u_xx,
            'uxxx': u_xxx,
            'uxxxx': u_xxxx,
            'uy': u_y,
            'uyy': u_yy,
            'uyyy': u_yyy,
            'uyyyy': u_yyyy,
            'ut': u_t,
        }

    else:
        raise ValueError(f"Unsupported coords dim {coords.shape[1]} for autodiff")

    return derivatives


def get_frequency_mask(shape, frequency_cutoff_ratio=0.8, dim_type='1d'):
    if dim_type == '1d':
        n = shape[0]
        freqs = torch.fft.fftfreq(n)
        cutoff = frequency_cutoff_ratio * 0.5
        mask = torch.abs(freqs) > cutoff
    else:
        nx, ny = shape
        freqs_x = torch.fft.fftfreq(nx).unsqueeze(1)
        freqs_y = torch.fft.fftfreq(ny).unsqueeze(0)
        freq_magnitude = torch.sqrt(freqs_x**2 + freqs_y**2)
        cutoff = frequency_cutoff_ratio * 0.5
        mask = freq_magnitude > cutoff

    return mask


_FREQ_DCFAIR_MODES = (
    "off", "dc_exclude", "per_bin_norm", "wiener", "wiener_tail", "err_adapt"
)


def _renorm_erradapt_weights(w_b, ac, renorm, *, reduce_dim=None):
    kind = str(renorm or "none").strip().lower()
    if kind in ("", "none"):
        return w_b


def _norm_wiener_floor_source(src):
    s = str(src or "tail_median").strip().lower()
    return s if s in ("tail_median", "diff_mad", "rel_energy") else "tail_median"


def _norm_wiener_psd(psd):
    s = str(psd or "per_col").strip().lower()
    return s if s in ("per_col", "patch_mean") else "per_col"


def _cfg_wiener_floor_kwargs(cfg):
    src = _norm_wiener_floor_source(
        (cfg or {}).get("freq_wiener_floor_source", "tail_median")
    )
    psd = _norm_wiener_psd((cfg or {}).get("freq_wiener_psd", "per_col"))
    s2 = (cfg or {}).get("freq_wiener_sigma2", None)
    try:
        s2 = None if s2 is None else float(s2)
    except (TypeError, ValueError):
        s2 = None
    return {
        "freq_wiener_floor_source": src,
        "freq_wiener_psd": psd,
        "freq_wiener_sigma2": s2,
    }


def _norm_freq_dc_anchor_weight(w):
    if w is None:
        return None


def _apply_dc_anchor_or_zero(out, residual, dc_idx, w):
    wf = _norm_freq_dc_anchor_weight(w)
    if wf is None:
        out[dc_idx] = 0
        return out
    out[dc_idx] = residual[dc_idx] * residual.new_tensor(wf).sqrt()
    return out


def _apply_freq_dcfair_residual(
    residual,
    t_fft,
    mode="off",
    *,
    kept_mask=None,
    fft_dims=(0,),
    freq_wiener_p=1.0,
    freq_wiener_c=1.0,
    freq_wiener_q=0.0,
    freq_erradapt_floor="tail",
    freq_erradapt_wmax=1.0,
    freq_erradapt_gamma=1.0,
    freq_wiener_floor_source="tail_median",
    freq_wiener_psd="per_col"
):
    mode = str(mode or "off").strip().lower()
    if mode in ("", "off"):
        return residual
    if mode not in (
        "dc_exclude", "per_bin_norm", "wiener", "wiener_tail", "err_adapt"
    ):
        raise ValueError(
            f"freq_dcfair_mode must be one of {_FREQ_DCFAIR_MODES}, got {mode!r}"
        )
    dc_idx = [slice(None)] * residual.ndim
    for dim in fft_dims:
        dc_idx[int(dim)] = 0
    dc_idx = tuple(dc_idx)
    if mode == "dc_exclude":
        out = residual.clone()
        out[dc_idx] = 0
        return out
    if kept_mask is None:
        kept = torch.ones_like(t_fft, dtype=torch.bool)
    else:
        kept = kept_mask
        if kept.shape != residual.shape:
            kept = kept.expand_as(residual)
    ac = kept.clone()
    ac[dc_idx] = False
    if mode == "err_adapt":
        floor_kind = str(freq_erradapt_floor or "tail").strip().lower()
        if floor_kind not in ("tail", "self"):
            floor_kind = "tail"
        w_max = float(1.0 if freq_erradapt_wmax is None else freq_erradapt_wmax)
        gamma = float(1.0 if freq_erradapt_gamma is None else freq_erradapt_gamma)
        r2 = torch.abs(residual) ** 2
        power = torch.abs(t_fft) ** 2
        ac_all = torch.ones_like(power, dtype=torch.bool)
        ac_all[dc_idx] = False
        hf = torch.ones_like(ac_all)
        for dim in fft_dims:
            n = int(residual.shape[int(dim)])
            freqs = torch.fft.fftfreq(
                n, device=residual.device, dtype=power.dtype
            )
            shape = [1] * residual.ndim
            shape[int(dim)] = n
            hf = hf & (torch.abs(freqs).view(*shape) > 0.25)
        sel = ac_all & hf
        if bool(sel.any()):
            p_floor = torch.median(power[sel])
        else:
            p_floor = power.new_tensor(1e-12)
        if (not torch.isfinite(p_floor)) or float(p_floor) <= 0.0:
            p_floor = power.new_tensor(1e-12)
        w_b = (torch.clamp(r2 - p_floor, min=0.0) / p_floor) ** gamma
        w_b = _renorm_erradapt_weights(w_b, ac, "none")
        w_b = torch.clamp(w_b, max=w_max)
        out = residual * torch.sqrt(w_b.detach())
        out = out.clone()
        _apply_dc_anchor_or_zero(out, residual, dc_idx, None)
        return out


_DFT_MATRIX_CACHE = {}


def _spectral_boundary_kwargs(spectral_config, training_config=None):
    kw = {
        "freq_hf_boundary": str(
            (spectral_config or {}).get("freq_hf_boundary", "off") or "off"
        ),
    }
    if isinstance(training_config, dict) and isinstance(
        training_config.get("boundary_trace"), dict
    ):
        kw["boundary_trace"] = training_config["boundary_trace"]
    return kw


def _freq_hf_boundary_extend_spatial(
    u_s, t_s, n0, n1, freq_hf_boundary, use_window, boundary_trace
):
    mode = str(freq_hf_boundary or "off").strip().lower()
    if mode not in ("off", "hann", "reflect"):
        raise ValueError(
            "freq_hf_boundary must be 'off', 'hann', or 'reflect', "
            f"got {freq_hf_boundary!r}"
        )
    fft_n0 = int(n0)
    fft_n1 = None if n1 is None else int(n1)
    if isinstance(boundary_trace, dict):
        boundary_trace["fft_n0"] = int(fft_n0)
        boundary_trace["fft_n1"] = None if fft_n1 is None else int(fft_n1)
        boundary_trace["hann_applied"] = bool(use_window)
    return u_s, t_s, fft_n0, fft_n1


def compute_spectral_smoothing_loss_patch(u_pred, patch_shape, spectral_weight=0.01,
                                         frequency_cutoff_ratio=0.8, adaptive_cutoff=False,
                                         spectral_norm_type='l2',
                                         include_spatial_frequency=True,
                                         include_temporal_frequency=True,
                                         spatiotemporal_combine='mean',
                                         use_window=False,
                                         u_target=None,
                                         spectral_data_fit=False,
                                         freq_dcfair_mode="off",
                                         freq_wiener_p=1.0,
                                         freq_wiener_c=1.0,
                                         freq_wiener_q=0.0,
                                         freq_erradapt_floor="tail",
                                         freq_erradapt_wmax=1.0,
                                         freq_erradapt_gamma=1.0,
                                         freq_dc_anchor_weight=None,
                                         freq_patch_vectorize_columns=False,
                                         freq_patch_vectorize_2d=False,
                                         freq_erradapt_renorm="none",
                                         freq_wiener_floor_source="tail_median",
                                         freq_wiener_psd="per_col",
                                         freq_wiener_sigma2=None,
                                         spectral_norm_scale="raw",
                                         freq_hf_boundary="off",
                                         boundary_trace=None):
    if spectral_data_fit:
        if u_target is None:
            raise ValueError("spectral_data_fit requires u_target")
    _ns_scale = str(spectral_norm_scale or "raw").strip().lower()
    if _ns_scale not in ("raw", "meansq"):
        raise ValueError(
            "spectral_norm_scale must be 'raw' or 'meansq', "
            f"got {spectral_norm_scale!r}"
        )
    _bdr_mode = str(freq_hf_boundary or "off").strip().lower()
    if _bdr_mode not in ("off", "hann", "reflect"):
        raise ValueError(
            "freq_hf_boundary must be 'off', 'hann', or 'reflect', "
            f"got {freq_hf_boundary!r}"
        )
    freq_hf_boundary = _bdr_mode
    try:
        u_patch = u_pred.view(*patch_shape)
        t_patch = u_target.view(*patch_shape) if spectral_data_fit else None

        if len(patch_shape) == 2:
            px, pt = patch_shape
            _px_ms = int(px)

            spatial_loss = 0.0
            temporal_loss = 0.0

            if include_spatial_frequency:
                u_s = u_patch
                t_s = t_patch

                u_s, t_s, _fft_n0, _fft_n1 = _freq_hf_boundary_extend_spatial(
                    u_s, t_s, px, None, freq_hf_boundary, use_window, boundary_trace
                )
                px = int(_fft_n0)

                _dcf = str(freq_dcfair_mode or "off").strip().lower()
                _use_vec = (
                    bool(freq_patch_vectorize_columns)
                    and bool(spectral_data_fit)
                    and (not adaptive_cutoff)
                    and _dcf in ("off", "dc_exclude", "wiener", "wiener_tail", "err_adapt")
                    and t_s is not None
                )
                _use_vec_hf = (
                    bool(freq_patch_vectorize_columns)
                    and (not spectral_data_fit)
                    and (not adaptive_cutoff)
                    and spectral_norm_type != "l1"
                )
                for t in range(pt):
                    u_spatial = u_s[:, t]

                    mask = get_frequency_mask((px,), frequency_cutoff_ratio, '1d')

                    mask = mask.to(u_pred.device)

                    u_fft = torch.fft.fft(u_spatial)
                    high_freq_spectrum = u_fft * mask

                    if spectral_norm_type == 'l1':
                        spatial_loss += torch.sum(torch.abs(high_freq_spectrum))
                    else:
                        _col = torch.sum(torch.abs(high_freq_spectrum) ** 2)
                        if _ns_scale == "meansq":
                            _col = _col / float(_px_ms * _px_ms)
                        spatial_loss += _col

                spatial_loss = spatial_loss / pt

            px = _px_ms

            if include_spatial_frequency:
                spectral_loss = spatial_loss
            else:
                spectral_loss = torch.tensor(0.0, requires_grad=True, device=u_pred.device)

        elif len(patch_shape) == 3:
            px, py, pt = patch_shape
            _px_ms = int(px)
            _py_ms = int(py)

            spatial_loss = 0.0
            temporal_loss = 0.0

            if include_spatial_frequency:
                u_s = u_patch
                t_s = t_patch

                u_s, t_s, _fft_n0, _fft_n1 = _freq_hf_boundary_extend_spatial(
                    u_s, t_s, px, py, freq_hf_boundary, use_window, boundary_trace
                )
                px = int(_fft_n0)
                py = int(_fft_n1)

                _use_vec2d = bool(freq_patch_vectorize_2d) and (not adaptive_cutoff)
                if _use_vec2d:
                    mask = get_frequency_mask(
                        (px, py), frequency_cutoff_ratio, '2d'
                    ).to(u_pred.device)
                    u_fft = torch.fft.fft2(u_s, dim=(0, 1))
                    if spectral_data_fit:
                        t_fft = torch.fft.fft2(t_s, dim=(0, 1))
                        kept = (~mask).view(px, py, 1)
                        residual = (u_fft - t_fft) * kept
                        _dcf2 = str(freq_dcfair_mode or "off").strip().lower()
                        if _dcf2 == "err_adapt":
                            floor_kind = str(
                                freq_erradapt_floor or "tail"
                            ).strip().lower()
                            if floor_kind not in ("tail", "self"):
                                floor_kind = "tail"
                            w_max = float(
                                1.0 if freq_erradapt_wmax is None
                                else freq_erradapt_wmax
                            )
                            gamma = float(
                                1.0 if freq_erradapt_gamma is None
                                else freq_erradapt_gamma
                            )
                            r2 = torch.abs(residual) ** 2
                            ac = kept.expand_as(residual).clone()
                            ac[0, 0, :] = False
                            power = torch.abs(t_fft) ** 2
                            ac_all = torch.ones_like(power, dtype=torch.bool)
                            ac_all[0, 0, :] = False
                            fx = torch.fft.fftfreq(
                                px, device=residual.device, dtype=power.dtype
                            ).view(px, 1, 1)
                            fy = torch.fft.fftfreq(
                                py, device=residual.device, dtype=power.dtype
                            ).view(1, py, 1)
                            hf = (torch.abs(fx) > 0.25) & (
                                torch.abs(fy) > 0.25
                            )
                            sel = ac_all & hf
                            nan = power.new_tensor(float("nan"))
                            power_sel = torch.where(sel, power, nan).reshape(
                                px * py, pt
                            )
                            p_floor = torch.nanmedian(
                                power_sel, dim=0
                            ).values
                            floor_ok = torch.isfinite(p_floor) & (p_floor > 0)
                            p_floor = torch.where(
                                floor_ok, p_floor, p_floor.new_tensor(1e-12)
                            )
                            pf = p_floor.view(1, 1, pt)
                            if floor_kind == "self":
                                w_b = (r2 / pf) ** gamma
                            else:
                                w_b = (
                                    torch.clamp(r2 - pf, min=0.0) / pf
                                ) ** gamma
                            w_flat = w_b.reshape(px * py, pt)
                            ac_flat = ac.reshape(px * py, pt)
                            w_flat = _renorm_erradapt_weights(
                                w_flat,
                                ac_flat,
                                freq_erradapt_renorm,
                                reduce_dim=0,
                            )
                            w_b = w_flat.reshape(px, py, pt)
                            w_b = torch.clamp(w_b, max=w_max)
                            high_freq_spectrum = residual * torch.sqrt(
                                w_b.detach()
                            )
                            high_freq_spectrum = high_freq_spectrum.clone()
                            _apply_dc_anchor_or_zero(
                                high_freq_spectrum,
                                residual,
                                (0, 0, slice(None)),
                                freq_dc_anchor_weight,
                            )
                            if spectral_norm_type == 'l1':
                                spatial_loss = torch.sum(
                                    torch.abs(high_freq_spectrum)
                                ) / pt
                            else:
                                spatial_loss = torch.sum(
                                    torch.abs(high_freq_spectrum) ** 2
                                )
                                if _ns_scale == "meansq":
                                    spatial_loss = spatial_loss / (
                                        float(_px_ms * _py_ms) ** 2
                                    )
                                spatial_loss = spatial_loss / pt

            px = _px_ms
            py = _py_ms
            if include_temporal_frequency and pt >= 2:
                u_t = u_patch
                t_t = t_patch

                mask_t = get_frequency_mask((pt,), frequency_cutoff_ratio, '1d')

                mask_t = mask_t.to(u_pred.device)

                u_fft_t = torch.fft.fft(u_t, dim=2)
                if spectral_data_fit:
                    t_fft_t = torch.fft.fft(t_t, dim=2)
                    high_freq_t = _apply_freq_dcfair_residual(
                        (u_fft_t - t_fft_t) * (~mask_t).view(1, 1, pt),
                        t_fft_t,
                        freq_dcfair_mode,
                        kept_mask=(~mask_t).view(1, 1, pt),
                        fft_dims=(2,),
                        freq_wiener_p=freq_wiener_p,
                        freq_wiener_c=freq_wiener_c,
                        freq_wiener_q=freq_wiener_q,
                        freq_erradapt_floor=freq_erradapt_floor,
                        freq_erradapt_wmax=freq_erradapt_wmax,
                        freq_erradapt_gamma=freq_erradapt_gamma,
                        freq_wiener_floor_source=freq_wiener_floor_source,
                        freq_wiener_psd=freq_wiener_psd,
                    )
                else:
                    high_freq_t = u_fft_t * mask_t.view(1, 1, pt)

                num_spatial = px * py
                if spectral_norm_type == 'l1':
                    temporal_loss = torch.sum(torch.abs(high_freq_t)) / num_spatial
                else:
                    temporal_loss = torch.sum(torch.abs(high_freq_t) ** 2) / num_spatial

            if include_spatial_frequency and include_temporal_frequency and pt >= 2:
                if spatiotemporal_combine == 'sum':
                    spectral_loss = spatial_loss + temporal_loss
                else:
                    spectral_loss = (spatial_loss + temporal_loss) / 2
            else:
                spectral_loss = torch.tensor(0.0, requires_grad=True, device=u_pred.device)

        else:
            spectral_loss = torch.tensor(0.0, requires_grad=True, device=u_pred.device)

        return spectral_loss

    except Exception as e:
        print(f"Spectral loss computation failed: {e}")
        return torch.tensor(0.0, requires_grad=True, device=u_pred.device)


def create_coordinate_grid(x_coords, y_coords=None, t_coords=None):
    if y_coords is None:
        X, T = np.meshgrid(x_coords, t_coords, indexing='ij')
        coords = np.column_stack([X.ravel(), T.ravel()])
        u_shape = X.shape
    else:
        X, Y, T = np.meshgrid(x_coords, y_coords, t_coords, indexing='ij')
        coords = np.column_stack([X.ravel(), Y.ravel(), T.ravel()])
        u_shape = X.shape

    return coords, u_shape


def spectral_mode_for_train(training_config, requested=None):
    cfg = training_config or {}
    mode = str(requested if requested is not None else cfg.get("spectral_mode", "patch"))
    if bool(cfg.get("force_cpu", False)) and mode == "full":
        return "patch"
    return mode


class NeuralDenoiser:

    def __init__(self, input_dim=2, hidden_dim=100, num_layers=4, activation='sin',
                 spectral_weight=0.01, frequency_cutoff_ratio=0.8, adaptive_cutoff=False,
                 spectral_norm_type='l2',
                 use_fourier_features: bool = False, num_fourier_features: int = 64,
                 fourier_sigma_init: float = 1.0, fourier_sigma_final: float = 5.0,
                 network_arch: str = 'single',
                 n_scales: int = 3, base_scale: float = 1.0, scale_factor: float = 2.0,
                 siren_w0: float = 30.0,
                 use_siren_linear_init: bool = False,
                 siren_linear_init_scope: str = "all"):
        self.network_arch = str(network_arch or 'single')
        self.n_scales = int(n_scales)
        self.base_scale = float(base_scale)
        self.scale_factor = float(scale_factor)
        self.siren_w0 = float(siren_w0)
        self.use_siren_linear_init = bool(use_siren_linear_init)
        self.siren_linear_init_scope = str(siren_linear_init_scope or "all")

        if self.network_arch == 'rational_b':
            from reinsympde.rational_network import RationalNetwork
            self.model = RationalNetwork(
                num_hidden_layers=5,
                neurons_per_layer=50,
                input_dim=input_dim,
                output_dim=1,
                data_type=torch.float32,
                device=torch.device('cpu'),
                activation_function=str(activation),
                siren_w0=self.siren_w0,
                batch_norm=False,
                use_siren_linear_init=self.use_siren_linear_init,
                siren_linear_init_scope=self.siren_linear_init_scope
            )
        self.input_dim = input_dim
        self.is_trained = False
        self.optimizer = None
        self.optimizer_state_dict = None
        self.total_epochs_trained = 0
        self.best_val_loss = float('inf')
        self.normalization_params = {}

        self.spectral_config = {
            'spectral_weight': spectral_weight,
            'frequency_cutoff_ratio': frequency_cutoff_ratio,
            'adaptive_cutoff': adaptive_cutoff,
            'spectral_norm_type': spectral_norm_type,
            'include_spatial_frequency': True,
            'include_temporal_frequency': True,
            'spatiotemporal_combine': 'mean',
            'use_window': False,
            'spectral_data_fit': False,
            'freq_patch_vectorize_columns': False,
            'freq_patch_vectorize_2d': False,
        }
        self.training_config = {
            'use_ut_fd_consistency': True,
            'ut_fd_consistency_weight': 0.01,
            'use_sobolev_proxy': True,
            'sobolev_proxy_weight': 0.002,
            'use_jitter_consistency': True,
            'jitter_consistency_weight': 0.002,
            'use_fd_ad_self_consistency': False,
            'fd_ad_self_consistency_weight': 0.01,
            'fd_ad_self_consistency_terms': ('ux', 'uxx', 'ut'),
            'fd_ad_self_consistency_second_order_weight': 1.0,
            'use_torch_compile': False,
            'torch_compile_mode': 'default',
            'torch_compile_fullgraph': False,
            'torch_compile_dynamic': False,
            'freeze_activation_params_epochs': 0,
            'freeze_activation_only_when_activation': 'WeightedSum',
            'freeze_activation_verbose': False,
            'weighted_sum_decorrelation_weight': 0.0,
            'weighted_sum_decorrelation_max_rows': 8192,
            'weighted_sum_decorrelation_eps': 1e-6,
            'weighted_sum_derivative_decorrelation_weight': 0.0,
            'weighted_sum_derivative_decorrelation_max_rows': 8192,
            'weighted_sum_derivative_decorrelation_eps': 1e-6,
            'weighted_sum_derivative_decorrelation_terms': ("x", "t"),
            'residual_whiteness_weight': 0.0,
            'residual_whiteness_max_lag': 5,
            'derivative_spectral_weight': 0.0,
            'derivative_spectral_terms': ('ux', 'ut'),
            'full_grid_x_hf_weight': 0.05,
            'full_grid_x_hf_cutoff_ratio': 0.4,
            'full_grid_x_hf_norm_type': 'l2',
            'full_grid_x_hf_use_hann': False,
            'full_grid_x_hf_target': 'absolute',
            'full_grid_x_hf_every_n_steps': 1,
            'deriv_high_order_x_hf_weight': 0.0,
            'deriv_high_order_x_hf_terms': ('uxx',),
            'deriv_high_order_x_hf_term_weights': None,
            'deriv_high_order_x_hf_batch_size': 2048,
            'deriv_lowband_x_weight': 0.0,
            'deriv_lowband_x_terms': None,
            'deriv_lowband_x_t_chunk': None,
            'deriv_lowband_x_cutoff_ratio': None,
            'deriv_lowband_x_batch_size': 32,
            'deriv_lowband_x_warmup_frac': 0.0,
            'deriv_lowband_x_field_clamp_lambda': None,
            'jitter_std_x': None,
            'jitter_std_t': None,
            'ut_temporal_smoothness_weight': 0.002,
            'spectral_weight_schedule': {
                'initial': spectral_weight,
                'final': spectral_weight,
                'decay_steps': None,
                'warmup_steps': 0
            },
            'ignore_boundary_margin': 2,
            'pre_smooth_targets': False,
            'pre_smooth_point_targets': False,
            'pre_smooth_method': 'gaussian',
            'pre_smooth_padding_mode': 'reflect',
            'preclip_outliers': False,
            'preclip_k': 3.0,
            'pre_smooth_sigma_space': 1.0,
            'pre_smooth_sigma_time': 1.0,
            'tv_backend': 'torch',
            'tv_weight': 0.08,
            'tv_iterations': 50,
            'median_ksize_x': 3,
            'median_ksize_t': 3,
            'wavelet_name': 'sym8',
            'wavelet_levels': 'auto',
            'wavelet_threshold_mode': 'bayes',
            'wavelet_threshold_type': 'soft',
            'wavelet_sigma_estimation': 'mad',
            'wavelet_post_temporal_sg': False,
            'wavelet_post_temporal_window': 7,
            'wavelet_post_temporal_poly': 2
            ,
            'temporal_only_smoothing': False,
            'temporal_only_method': 'savgol',
            'temporal_only_window': 7,
            'temporal_only_poly': 2,
            'temporal_only_sigma_t': 1.0,
            'temporal_only_sigma_px': 0.3,
            'post_savgol_after_presmooth': False,
            'post_savgol_window': 7,
            'post_savgol_poly': 2,
            'derivative_aware_presmooth': False,
            'derivative_max_order': 4,
            'derivative_base_cutoff_ratio': 0.4,
            'derivative_spectral_dims': 'xt',
            'patch_size': None,
            'spectral_mode': 'patch',
            'full_spectral_every_n_steps': 1,
        }

    def normalize_data(self, coords, u_values, strategy='standard'):
        if self.normalization_params:
            saved_strategy = self.normalization_params.get('strategy', 'MISSING')
            print(f"   WARNING: Normalization params exist but strategy mismatch: saved={saved_strategy}, requested={strategy}")
        else:
            print(f"   Computing new normalization params (strategy={strategy})")

        if strategy == 'rational_zscore':
            coords_min = np.min(coords, axis=0)
            coords_max = np.max(coords, axis=0)
            coords_range = coords_max - coords_min + 1e-8
            normalized_coords = 2.0 * (coords - coords_min) / coords_range - 1.0
            u_mean = np.mean(u_values)
            u_std = np.std(u_values) + 1e-8
            normalized_u = (u_values - u_mean) / u_std
            self.normalization_params = {
                'coords_min': coords_min,
                'coords_max': coords_max,
                'coords_range': coords_range,
                'u_mean': u_mean,
                'u_std': u_std,
                'u_min': u_mean,
                'u_range': u_std,
                'strategy': 'rational_zscore',
                'raw_u_min': np.min(u_values),
                'raw_u_max': np.max(u_values)
            }

        return normalized_coords, normalized_u

    def save(self, path: str):
        with torch.no_grad():
            weight_sum = sum(p.sum().item() for p in self.model.parameters())
        print(f"   Saving model weights checksum: {weight_sum:.4f}")

        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer is not None else None,
            'total_epochs_trained': self.total_epochs_trained,
            'best_val_loss': self.best_val_loss,
            'normalization_params': self.normalization_params,
            'spectral_config': self.spectral_config,
            'training_config': self.training_config,
            'input_dim': self.input_dim,
            'network_arch': self.network_arch,
            'is_trained': self.is_trained
        }
        torch.save(checkpoint, path)
        print(f"Model saved to {path}")

    def load(self, path: str, device=None):
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        checkpoint = torch.load(path, map_location=device)

        with torch.no_grad():
            before_sum = sum(p.sum().item() for p in self.model.parameters())

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])

            self.optimizer_state_dict = checkpoint.get('optimizer_state_dict')
            self.total_epochs_trained = checkpoint.get('total_epochs_trained', 0)
            self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))

            if self.optimizer_state_dict is not None:
                print(f"   Optimizer state found in checkpoint (will be restored in train())")

            self.normalization_params = checkpoint.get('normalization_params', {})
        else:
            self.model.load_state_dict(checkpoint)
            self.optimizer_state_dict = None
            self.total_epochs_trained = 0
            self.best_val_loss = float('inf')
            self.normalization_params = {}
            print(f"   NOTICE: Loaded raw state_dict (no optimizer state or normalization params)")

        with torch.no_grad():
            after_sum = sum(p.sum().item() for p in self.model.parameters())
        print(f"   Model weights checksum: before={before_sum:.4f}, after={after_sum:.4f}")

        if self.normalization_params:
            strategy = self.normalization_params.get('strategy', 'UNKNOWN')
            print(f"   Loaded normalization params: strategy={strategy}, keys={list(self.normalization_params.keys())}")
        else:
            print(f"   WARNING: No normalization params found in checkpoint!")


        self.is_trained = checkpoint.get('is_trained', True)
        self.model.to(device)
        print(f"Model loaded from {path} (inherited weights and normalization)")


    def denormalize_derivatives(self, derivatives_dict):
        if not self.normalization_params:
            return derivatives_dict

        denormalized = {}

        if self.normalization_params['strategy'] in ('rational', 'rational_zscore'):
            u_range = self.normalization_params['u_range']
            u_min = self.normalization_params['u_min']
            coords_range = self.normalization_params['coords_range']

            x_range = coords_range[0] if len(coords_range) > 0 else 1.0
            t_range = coords_range[-1] if len(coords_range) > 0 else 1.0

            denormalized['u'] = derivatives_dict['u'] * u_range + u_min

            denormalized['ux'] = derivatives_dict['ux'] * (u_range * (2.0 / x_range))
            denormalized['uxx'] = derivatives_dict['uxx'] * (u_range * (2.0 / x_range)**2)
            denormalized['uxxx'] = derivatives_dict['uxxx'] * (u_range * (2.0 / x_range)**3)
            denormalized['uxxxx'] = derivatives_dict['uxxxx'] * (u_range * (2.0 / x_range)**4)

            if self.input_dim >= 3:
                y_range = coords_range[1]
                denormalized['uy'] = derivatives_dict['uy'] * (u_range * (2.0 / y_range))
                denormalized['uyy'] = derivatives_dict['uyy'] * (u_range * (2.0 / y_range)**2)
                denormalized['uyyy'] = derivatives_dict['uyyy'] * (u_range * (2.0 / y_range)**3)
                denormalized['uyyyy'] = derivatives_dict['uyyyy'] * (u_range * (2.0 / y_range)**4)
            else:
                denormalized['uy'] = derivatives_dict['uy']
                denormalized['uyy'] = derivatives_dict['uyy']
                denormalized['uyyy'] = derivatives_dict['uyyy']
                denormalized['uyyyy'] = derivatives_dict['uyyyy']

            if self.input_dim >= 4:
                z_range = coords_range[2]
                denormalized['uz'] = derivatives_dict['uz'] * (u_range * (2.0 / z_range))
                denormalized['uzz'] = derivatives_dict['uzz'] * (u_range * (2.0 / z_range)**2)
                denormalized['uzzz'] = derivatives_dict.get('uzzz', 0) * (u_range * (2.0 / z_range)**3)
                denormalized['uzzzz'] = derivatives_dict.get('uzzzz', 0) * (u_range * (2.0 / z_range)**4)

            denormalized['ut'] = derivatives_dict['ut'] * (u_range * (2.0 / t_range))

        return denormalized


    def compute_composite_loss(self, u_pred, targets, patch_shape=None, epoch=0,
                               coords_flat: torch.Tensor = None,
                               grid_spacing: tuple = None):
        mse_loss = nn.MSELoss()(u_pred, targets)
        spectral_loss_val = 0.0
        if patch_shape is not None:
            _data_fit = bool(self.spectral_config.get("spectral_data_fit", False))
            spectral_loss = compute_spectral_smoothing_loss_patch(
                u_pred,
                patch_shape,
                spectral_weight=self.spectral_config['spectral_weight'],
                frequency_cutoff_ratio=self.spectral_config['frequency_cutoff_ratio'],
                adaptive_cutoff=self.spectral_config['adaptive_cutoff'],
                spectral_norm_type=self.spectral_config['spectral_norm_type'],
                include_spatial_frequency=self.spectral_config['include_spatial_frequency'],
                include_temporal_frequency=self.spectral_config['include_temporal_frequency'],
                spatiotemporal_combine=self.spectral_config['spatiotemporal_combine'],
                use_window=self.spectral_config.get('use_window', False),
                **_spectral_boundary_kwargs(
                    self.spectral_config, self.training_config
                ),
                u_target=targets if _data_fit else None,
                spectral_data_fit=_data_fit,
                freq_dcfair_mode=(
                    str(self.spectral_config.get("freq_dcfair_mode", "off") or "off")
                    if _data_fit
                    else "off"
                ),
                freq_wiener_p=float(
                    self.spectral_config.get("freq_wiener_p", 1.0) or 1.0
                ),
                freq_wiener_c=float(
                    self.spectral_config.get("freq_wiener_c", 1.0) or 1.0
                ),
                freq_wiener_q=float(
                    self.spectral_config.get("freq_wiener_q", 0.0) or 0.0
                ),
                freq_erradapt_floor=str(
                    self.spectral_config.get("freq_erradapt_floor", "tail")
                    or "tail"
                ),
                freq_erradapt_wmax=float(
                    self.spectral_config.get("freq_erradapt_wmax", 1.0) or 1.0
                ),
                freq_dc_anchor_weight=_norm_freq_dc_anchor_weight(
                    self.spectral_config.get("freq_dc_anchor_weight")
                ),
                freq_erradapt_gamma=float(
                    self.spectral_config.get("freq_erradapt_gamma", 1.0) or 1.0
                ),
                freq_erradapt_renorm=str(
                    self.spectral_config.get("freq_erradapt_renorm", "none")
                    or "none"
                ),
                freq_patch_vectorize_columns=bool(
                    self.spectral_config.get(
                        "freq_patch_vectorize_columns", False
                    )
                ),
                freq_patch_vectorize_2d=bool(
                    self.spectral_config.get("freq_patch_vectorize_2d", False)
                ),
                **_cfg_wiener_floor_kwargs(self.spectral_config),
            )
            spectral_loss_val = float(spectral_loss.item())
            adaptive_spectral_weight = self.update_spectral_weight(epoch)
        else:
            spectral_loss = torch.tensor(0.0, device=u_pred.device, dtype=u_pred.dtype)
            adaptive_spectral_weight = 0.0
        total_loss = mse_loss + float(adaptive_spectral_weight) * spectral_loss
        loss_components = {
            'mse_loss': float(mse_loss.item()),
            'spectral_loss': float(spectral_loss_val),
            'adaptive_spectral_weight': float(adaptive_spectral_weight),
            'total_loss': float(total_loss.item())
        }
        return total_loss, loss_components


    def update_spectral_weight(self, epoch, decay_rate=500):
        schedule = self.training_config.get('spectral_weight_schedule', {})
        if not schedule:
            return self.spectral_config['spectral_weight']

        initial_w = float(schedule.get('initial', self.spectral_config['spectral_weight']))
        final_w = float(schedule.get('final', initial_w))
        warmup = int(schedule.get('warmup_steps', 0))
        decay_steps = int(schedule.get('decay_steps', 100))

        if epoch < warmup:
            return initial_w

        progress = min(1.0, (epoch - warmup) / max(1, decay_steps))
        return initial_w + progress * (final_w - initial_w)


    def train(self, coords, u_values, grid_shape=None, noise_level=0.1, epochs=1000, batch_size=512,
              learning_rate=1e-3, validation_split=0.2, early_stopping_patience=50,
              normalization_strategy='standard', verbose=True, use_validation_best=True,
              x_coords=None, y_coords=None, t_coords=None, grid_spacing=None,
              use_fourier_features: bool = None, num_fourier_features: int = None,
              fourier_sigma_init: float = None, fourier_sigma_final: float = None,
              noise_seed=None, noise_distribution: str = "gaussian", patch_size=None, random_patches: bool = False,
              patch_size_range: Optional[Tuple[int, int]] = None):
        if bool(self.training_config.get('force_cpu', False)):
            desired_device = torch.device('cpu')
        else:
            desired_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(
            f"Training neural denoiser with {len(coords)} data points on {desired_device}...",
            flush=True,
        )
        current_device = next(self.model.parameters()).device
        if current_device != desired_device:
            self.model.to(desired_device)
        device = desired_device
        _cfs = self.training_config.get("coord_freq_scale")
        print("DENOISING SETUP:")
        print("   Training: (x,t) → NOISY u targets (learn to fit noisy observations)")
        print("   Validation: held-out noisy u from the same noise draw. Clean u is not a training or checkpoint target.")
        print("   This makes the network naturally denoise through coordinate-based representation")
        print(f"   Network architecture: {self.network_arch}")
        if self.network_arch == 'mscale':
            print(f"   MScale config: n_scales={self.n_scales}, base_scale={self.base_scale}, scale_factor={self.scale_factor}")

        normalized_coords, normalized_u = self.normalize_data(coords, u_values, normalization_strategy)

        if patch_size is not None:
            self.training_config['patch_size'] = patch_size
        if random_patches:
            self.training_config['random_patches'] = True

        if grid_spacing is not None:
            dx = float(grid_spacing[0]) if len(grid_spacing) > 0 and grid_spacing[0] is not None else 1.0
            dy = float(grid_spacing[1]) if len(grid_spacing) > 1 and grid_spacing[1] is not None else 1.0
            dt = float(grid_spacing[-1]) if len(grid_spacing) > 0 and grid_spacing[-1] is not None else 1.0
        else:
            dx = float(x_coords[1] - x_coords[0]) if x_coords is not None and len(x_coords) > 1 else 1.0
            dy = float(y_coords[1] - y_coords[0]) if y_coords is not None and len(y_coords) > 1 else 1.0
            dt = float(t_coords[1] - t_coords[0]) if t_coords is not None and len(t_coords) > 1 else 1.0
        if self.training_config.get('jitter_std_x') is None:
            self.training_config['jitter_std_x'] = 0.25 * dx
        if self.training_config.get('jitter_std_t') is None:
            self.training_config['jitter_std_t'] = 0.25 * dt
        if self.training_config['spectral_weight_schedule'].get('decay_steps') is None:
            self.training_config['spectral_weight_schedule']['decay_steps'] = max(1, epochs // 2)
        if fourier_sigma_init is not None:
            self.model.fourier_sigma_init = float(fourier_sigma_init)
            self.model.fourier_sigma_current = float(fourier_sigma_init)
        if fourier_sigma_final is not None:
            self.model.fourier_sigma_final = float(fourier_sigma_final)

        spectral_schedule = self.training_config.get('spectral_weight_schedule', {})
        if spectral_schedule:
            final_spectral_weight = float(spectral_schedule.get('final', self.spectral_config['spectral_weight']))
        else:
            final_spectral_weight = float(self.spectral_config['spectral_weight'])

        requested_spectral_mode = str(self.training_config.get('spectral_mode', 'patch'))
        spectral_mode = spectral_mode_for_train(self.training_config, requested_spectral_mode)
        if spectral_mode != requested_spectral_mode:
            print(
                f"   spectral_mode={requested_spectral_mode} -> {spectral_mode} "
                f"(force_cpu avoids full-grid FFT backward)",
                flush=True,
            )

        use_patch_training = (
            spectral_mode == 'patch'
            and grid_shape is not None
            and (
                self.spectral_config['spectral_weight'] > 0
                or self.training_config.get('pre_smooth_targets', False)
                or self.training_config.get('use_fd_ad_self_consistency', False)
                or float(self.training_config.get('fd_ad_self_consistency_weight', 0.0) or 0.0) > 0
            )
        )

        use_full_spectral = (
            spectral_mode == 'full'
            and grid_shape is not None
            and self.spectral_config['spectral_weight'] > 0
        )

        full_spectral_every_n_steps = int(self.training_config.get('full_spectral_every_n_steps', 1) or 1)
        full_grid_x_hf_weight = float(self.training_config.get('full_grid_x_hf_weight', 0.05) or 0.0)
        use_full_grid_x_hf = full_grid_x_hf_weight > 0.0 and grid_shape is not None
        deriv_high_order_x_hf_weight = float(
            self.training_config.get('deriv_high_order_x_hf_weight', 0.0) or 0.0
        )
        use_deriv_high_order_x_hf = deriv_high_order_x_hf_weight > 0.0 and grid_shape is not None
        deriv_lowband_x_weight = float(
            self.training_config.get('deriv_lowband_x_weight', 0.0) or 0.0
        )
        use_deriv_lowband_x = deriv_lowband_x_weight > 0.0 and grid_shape is not None
        full_grid_x_hf_every_n_steps = int(self.training_config.get('full_grid_x_hf_every_n_steps', 1) or 1)
        if full_grid_x_hf_every_n_steps <= 0:
            full_grid_x_hf_every_n_steps = 1

        if use_patch_training:
            print(f"🔧 SPECTRAL SMOOTHING ENABLED: Using patch-based training")
            print(f"   Grid shape: {grid_shape}")
            print(f"   Spectral weight: {self.spectral_config['spectral_weight']}")
            print(f"   Pre-smoothing: DISABLED")

            train_dataset_full = DenoiserPatchDataset(
                normalized_coords, normalized_u, grid_shape,
                patch_size=self.training_config.get('patch_size'),
                noise_level=noise_level, is_validation=False,
                pre_smooth=self.training_config.get('pre_smooth_targets', False),
                smooth_sigma_px=self.training_config.get('pre_smooth_sigma_space', 1.0),
                smooth_sigma_t=self.training_config.get('pre_smooth_sigma_time', 1.0),
                pre_smooth_method=self.training_config.get('pre_smooth_method', 'gaussian'),
                preclip_outliers=self.training_config.get('preclip_outliers', False),
                preclip_k=self.training_config.get('preclip_k', 3.0),
                tv_backend=self.training_config.get('tv_backend', 'torch'),
                tv_weight=self.training_config.get('tv_weight', 0.08),
                tv_iterations=self.training_config.get('tv_iterations', 50),
                median_ksize_x=self.training_config.get('median_ksize_x', 3),
                median_ksize_t=self.training_config.get('median_ksize_t', 3),
                padding_mode=self.training_config.get('pre_smooth_padding_mode', 'reflect'),
                wavelet_name=self.training_config.get('wavelet_name', 'sym8'),
                wavelet_levels=self.training_config.get('wavelet_levels', 'auto'),
                wavelet_threshold_mode=self.training_config.get('wavelet_threshold_mode', 'bayes'),
                wavelet_threshold_type=self.training_config.get('wavelet_threshold_type', 'soft'),
                wavelet_sigma_estimation=self.training_config.get('wavelet_sigma_estimation', 'mad'),
                wavelet_post_temporal_sg=self.training_config.get('wavelet_post_temporal_sg', False),
                wavelet_post_temporal_window=self.training_config.get('wavelet_post_temporal_window', 7),
                wavelet_post_temporal_poly=self.training_config.get('wavelet_post_temporal_poly', 2),
                temporal_only_smoothing=self.training_config.get('temporal_only_smoothing', False),
                temporal_only_method=self.training_config.get('temporal_only_method', 'savgol'),
                temporal_only_window=self.training_config.get('temporal_only_window', 7),
                temporal_only_poly=self.training_config.get('temporal_only_poly', 2),
                temporal_only_sigma_t=self.training_config.get('temporal_only_sigma_t', 1.0),
                temporal_only_sigma_px=self.training_config.get('temporal_only_sigma_px', 0.3),
                post_savgol_after_presmooth=self.training_config.get('post_savgol_after_presmooth', False),
                post_savgol_window=self.training_config.get('post_savgol_window', 7),
                post_savgol_poly=self.training_config.get('post_savgol_poly', 2),
                anisotropic_n_iter=self.training_config.get('anisotropic_n_iter', 10),
                anisotropic_kappa=self.training_config.get('anisotropic_kappa', 50.0),
                anisotropic_gamma=self.training_config.get('anisotropic_gamma', 0.1),
                bilateral_sigma_color=self.training_config.get('bilateral_sigma_color', 0.1),
                bilateral_sigma_space=self.training_config.get('bilateral_sigma_space', 1.0),
                bilateral_ksize=self.training_config.get('bilateral_ksize', 5),
                derivative_aware_presmooth=self.training_config.get('derivative_aware_presmooth', False),
                derivative_max_order=self.training_config.get('derivative_max_order', 4),
                derivative_base_cutoff_ratio=self.training_config.get('derivative_base_cutoff_ratio', 0.4),
                derivative_spectral_dims=self.training_config.get('derivative_spectral_dims', 'xt'),
                noise_seed=noise_seed,
                noise_distribution=noise_distribution,
                random_patches=bool(self.training_config.get('random_patches', False)),
                patch_size_range=patch_size_range
            )
            val_dataset_full = DenoiserPatchDataset(
                normalized_coords, normalized_u, grid_shape,
                patch_size=self.training_config.get('patch_size'),
                noise_level=noise_level, is_validation=True,
                pre_smooth=self.training_config.get('pre_smooth_targets', False),
                smooth_sigma_px=self.training_config.get('pre_smooth_sigma_space', 1.0),
                smooth_sigma_t=self.training_config.get('pre_smooth_sigma_time', 1.0),
                pre_smooth_method=self.training_config.get('pre_smooth_method', 'gaussian'),
                preclip_outliers=self.training_config.get('preclip_outliers', False),
                preclip_k=self.training_config.get('preclip_k', 3.0),
                tv_backend=self.training_config.get('tv_backend', 'torch'),
                tv_weight=self.training_config.get('tv_weight', 0.08),
                tv_iterations=self.training_config.get('tv_iterations', 50),
                median_ksize_x=self.training_config.get('median_ksize_x', 3),
                median_ksize_t=self.training_config.get('median_ksize_t', 3),
                padding_mode=self.training_config.get('pre_smooth_padding_mode', 'reflect'),
                wavelet_name=self.training_config.get('wavelet_name', 'sym8'),
                wavelet_levels=self.training_config.get('wavelet_levels', 'auto'),
                wavelet_threshold_mode=self.training_config.get('wavelet_threshold_mode', 'bayes'),
                wavelet_threshold_type=self.training_config.get('wavelet_threshold_type', 'soft'),
                wavelet_sigma_estimation=self.training_config.get('wavelet_sigma_estimation', 'mad'),
                wavelet_post_temporal_sg=self.training_config.get('wavelet_post_temporal_sg', False),
                wavelet_post_temporal_window=self.training_config.get('wavelet_post_temporal_window', 7),
                wavelet_post_temporal_poly=self.training_config.get('wavelet_post_temporal_poly', 2),
                temporal_only_smoothing=self.training_config.get('temporal_only_smoothing', False),
                temporal_only_method=self.training_config.get('temporal_only_method', 'savgol'),
                temporal_only_window=self.training_config.get('temporal_only_window', 7),
                temporal_only_poly=self.training_config.get('temporal_only_poly', 2),
                temporal_only_sigma_t=self.training_config.get('temporal_only_sigma_t', 1.0),
                temporal_only_sigma_px=self.training_config.get('temporal_only_sigma_px', 0.3),
                post_savgol_after_presmooth=self.training_config.get('post_savgol_after_presmooth', False),
                post_savgol_window=self.training_config.get('post_savgol_window', 7),
                post_savgol_poly=self.training_config.get('post_savgol_poly', 2),
                anisotropic_n_iter=self.training_config.get('anisotropic_n_iter', 10),
                anisotropic_kappa=self.training_config.get('anisotropic_kappa', 50.0),
                anisotropic_gamma=self.training_config.get('anisotropic_gamma', 0.1),
                bilateral_sigma_color=self.training_config.get('bilateral_sigma_color', 0.1),
                bilateral_sigma_space=self.training_config.get('bilateral_sigma_space', 1.0),
                bilateral_ksize=self.training_config.get('bilateral_ksize', 5),
                derivative_aware_presmooth=self.training_config.get('derivative_aware_presmooth', False),
                derivative_max_order=self.training_config.get('derivative_max_order', 4),
                derivative_base_cutoff_ratio=self.training_config.get('derivative_base_cutoff_ratio', 0.4),
                derivative_spectral_dims=self.training_config.get('derivative_spectral_dims', 'xt'),
                noise_seed=noise_seed,
                noise_distribution=noise_distribution,
                random_patches=False,
                patch_size_range=None
            )

            try:
                pass
            except Exception as e:
                print(f"Warning: could not create pre-smoothing preview: {e}")

            try:
                pass
            except Exception as e:
                print(f"Warning: could not compute pre-smoothing diagnostics: {e}")

            temp_dataset = DenoiserDataset(
                normalized_coords, normalized_u, noise_level, is_validation=False,
                noise_seed=noise_seed, noise_distribution=noise_distribution
            )
            self.training_noisy_u = temp_dataset.u_noisy.numpy().flatten()
            self.training_clean_u = temp_dataset.u_clean.numpy().flatten()

            total_patches = len(train_dataset_full)
            split_gen = torch.Generator().manual_seed(noise_seed if noise_seed is not None else 42)
            patch_indices = torch.randperm(total_patches, generator=split_gen)
            train_patch_size = int((1 - validation_split) * total_patches)

            train_indices = patch_indices[:train_patch_size]
            val_indices = patch_indices[train_patch_size:]

            train_dataset = torch.utils.data.Subset(train_dataset_full, train_indices)
            val_dataset = torch.utils.data.Subset(val_dataset_full, val_indices)

            def patch_collate_fn(batch):
                coords, targets, patch_shape = batch[0]
                return coords, targets, patch_shape

            train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=patch_collate_fn)
            val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=patch_collate_fn)

            print(f"   Generated {total_patches} patches, training on {len(train_indices)}")

            coords_all_tensor = torch.tensor(normalized_coords, dtype=torch.float32).to(device)
            targets_all_tensor = train_dataset_full.target_grid.reshape(-1, 1).to(torch.float32).to(device)

        else:
            if use_full_spectral:
                print("🔧 SPECTRAL SMOOTHING ENABLED: Using full-field spectral loss (mode=full)")
                print(f"   Grid shape: {grid_shape}")
                print(f"   Spectral weight: {self.spectral_config['spectral_weight']}")
                print(f"   Full spectral every N steps: {full_spectral_every_n_steps}")
            else:
                print("🔧 TRADITIONAL TRAINING: Using point-based sampling (no spectral smoothing)")

            slim_cpu = bool(self.training_config.get('force_cpu', False))
            train_dataset_full = DenoiserDataset(
                normalized_coords, normalized_u, noise_level, is_validation=False,
                noise_seed=noise_seed, noise_distribution=noise_distribution
            )
            if slim_cpu and float(noise_level or 0.0) <= 0.0:
                val_dataset_full = train_dataset_full
            else:
                val_dataset_full = DenoiserDataset(
                    normalized_coords, normalized_u, noise_level, is_validation=True,
                    noise_seed=noise_seed, noise_distribution=noise_distribution
                )

            if not slim_cpu:
                self.training_noisy_u = train_dataset_full.u_noisy.numpy().flatten()
                self.training_clean_u = train_dataset_full.u_clean.numpy().flatten()

            total_size = len(train_dataset_full)
            split_gen = torch.Generator().manual_seed(noise_seed if noise_seed is not None else 42)
            indices = torch.randperm(total_size, generator=split_gen)
            train_size = int((1 - validation_split) * total_size)

            train_indices = indices[:train_size]
            val_indices = indices[train_size:]

            if bool(self.training_config.get("noisy_denoise_fast_loader")):
                train_loader, val_loader = _make_point_mode_loaders(
                    train_dataset_full,
                    val_dataset_full,
                    train_indices,
                    val_indices,
                    batch_size,
                    device,
                    fast_loader=True,
                )
            else:
                train_dataset = torch.utils.data.Subset(train_dataset_full, train_indices)
                val_dataset = torch.utils.data.Subset(val_dataset_full, val_indices)

                train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
                val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

            if slim_cpu:
                coords_all_tensor = None
                targets_all_tensor = None
            else:
                coords_all_tensor = torch.tensor(normalized_coords, dtype=torch.float32).to(device)
                targets_all_tensor = train_dataset_full.u_noisy.view(-1, 1).to(torch.float32).to(device)

        def _ensure_full_grid_tensors():
            nonlocal coords_all_tensor, targets_all_tensor
            if coords_all_tensor is None:
                coords_all_tensor = torch.tensor(normalized_coords, dtype=torch.float32).to(device)
                targets_all_tensor = train_dataset_full.u_noisy.view(-1, 1).to(torch.float32).to(device)
            return coords_all_tensor, targets_all_tensor


        freeze_epochs = int(self.training_config.get('freeze_activation_params_epochs', 0) or 0)
        freeze_only_when = self.training_config.get('freeze_activation_only_when_activation', 'WeightedSum')
        freeze_verbose = bool(self.training_config.get('freeze_activation_verbose', False))
        activation_name = getattr(self.model, 'activation_name', None)
        should_schedule_freeze = (
            freeze_epochs > 0
            and (freeze_only_when is None or str(freeze_only_when) == str(activation_name))
        )
        scheduled_params = []
        _last_frozen_state = None

        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)


        self.optimizer = optimizer
        criterion = nn.MSELoss()

        lr_schedule = self.training_config.get('lr_schedule', None)

        train_losses = []
        val_losses = []
        spectral_losses = []
        best_val_loss = self.best_val_loss
        patience_counter = 0
        best_state = None
        _tail_raw = self.training_config.get("tail_average_start_epoch", None)
        _tail_on = _tail_raw is not None and int(_tail_raw) > 0
        _tail_start = int(_tail_raw) if _tail_on else 0
        _tail_n = 0
        _tail_acc = None
        self.best_epoch = None
        if not _tail_on and hasattr(self, "tail_state"):
            del self.tail_state

        chunk_start_time = time.time()
        epochs_since_checkpoint = 0

        start_epoch = self.total_epochs_trained
        actual_total_epochs = start_epoch + epochs
        global_step = 0
        max_train_steps = int(self.training_config.get("max_train_steps", 0) or 0)
        stop_early = False

        for epoch_idx in range(epochs):
            epoch = start_epoch + epoch_idx


            epochs_since_checkpoint += 1
            self.model.train()
            train_loss = 0.0
            train_loss = 0.0
            train_mse_loss = 0.0
            train_spectral_loss = 0.0
            train_weighted_spectral_loss = 0.0
            train_sc_loss = 0.0
            train_weighted_sc_loss = 0.0
            train_decor_loss = 0.0
            train_deriv_spec_loss = 0.0
            train_deriv_decor_loss = 0.0
            train_residual_white_loss = 0.0


            train_full_grid_x_hf_loss = 0.0
            train_deriv_high_order_x_hf_loss = 0.0

            if use_patch_training:
                for coords_batch, targets_batch, patch_shape in train_loader:
                    coords_batch = coords_batch.to(device)
                    targets_batch = targets_batch.to(device)

                    _need_coord_grad = (
                        float(self.training_config.get("derivative_spectral_weight", 0.0) or 0.0) > 0.0
                        or bool(self.training_config.get("use_fd_ad_self_consistency", False))
                        or float(
                            self.training_config.get(
                                "weighted_sum_derivative_decorrelation_weight", 0.0
                            )
                            or 0.0
                        )
                        > 0.0
                    )
                    coords_flat = coords_batch.view(-1, coords_batch.shape[-1])
                    if not (
                        bool(self.training_config.get("force_cpu", False)) and not _need_coord_grad
                    ):
                        coords_flat = coords_flat.detach().requires_grad_(True)
                    targets_flat = targets_batch.view(-1, 1)

                    optimizer.zero_grad()

                    self.model.set_fourier_sigma(epoch, actual_total_epochs)

                    u_pred_patch = self.model(coords_flat)
                    _data_fit = bool(self.spectral_config.get("spectral_data_fit", False))
                    raw_spectral_loss = compute_spectral_smoothing_loss_patch(
                        u_pred_patch,
                        patch_shape,
                        spectral_weight=self.spectral_config['spectral_weight'],
                        frequency_cutoff_ratio=self.spectral_config['frequency_cutoff_ratio'],
                        adaptive_cutoff=self.spectral_config['adaptive_cutoff'],
                        spectral_norm_type=self.spectral_config['spectral_norm_type'],
                        include_spatial_frequency=self.spectral_config['include_spatial_frequency'],
                        include_temporal_frequency=self.spectral_config['include_temporal_frequency'],
                        spatiotemporal_combine=self.spectral_config['spatiotemporal_combine'],
                        use_window=self.spectral_config.get('use_window', False),
                        **_spectral_boundary_kwargs(
                            self.spectral_config, self.training_config
                        ),
                        u_target=targets_flat if _data_fit else None,
                        spectral_data_fit=_data_fit,
                        freq_dcfair_mode=(
                            str(
                                self.spectral_config.get("freq_dcfair_mode", "off")
                                or "off"
                            )
                            if _data_fit
                            else "off"
                        ),
                        freq_wiener_p=float(
                            self.spectral_config.get("freq_wiener_p", 1.0) or 1.0
                        ),
                        freq_wiener_c=float(
                            self.spectral_config.get("freq_wiener_c", 1.0) or 1.0
                        ),
                        freq_wiener_q=float(
                            self.spectral_config.get("freq_wiener_q", 0.0) or 0.0
                        ),
                        freq_erradapt_floor=str(
                            self.spectral_config.get("freq_erradapt_floor", "tail")
                            or "tail"
                        ),
                        freq_erradapt_wmax=float(
                            self.spectral_config.get("freq_erradapt_wmax", 1.0)
                            or 1.0
                        ),
                        freq_dc_anchor_weight=_norm_freq_dc_anchor_weight(
                            self.spectral_config.get("freq_dc_anchor_weight")
                        ),
                        freq_erradapt_gamma=float(
                            self.spectral_config.get("freq_erradapt_gamma", 1.0)
                            or 1.0
                        ),
                        freq_erradapt_renorm=str(
                            self.spectral_config.get(
                                "freq_erradapt_renorm", "none"
                            )
                            or "none"
                        ),
                        freq_patch_vectorize_columns=bool(
                            self.spectral_config.get(
                                "freq_patch_vectorize_columns", False
                            )
                        ),
                        freq_patch_vectorize_2d=bool(
                            self.spectral_config.get(
                                "freq_patch_vectorize_2d", False
                            )
                        ),
                        **_cfg_wiener_floor_kwargs(self.spectral_config),
                    )
                    if _data_fit:
                        self._last_spectral_data_fit_value = float(
                            raw_spectral_loss.detach().item()
                        )
                    current_spectral_weight = self.update_spectral_weight(epoch)
                    weighted_spectral_loss = float(current_spectral_weight) * raw_spectral_loss

                    mse_patch = nn.MSELoss()(u_pred_patch, targets_flat)

                    loss = mse_patch + weighted_spectral_loss

                    raw_res_white_loss = torch.tensor(0.0, device=loss.device)
                    whiteness_weight = float(self.training_config.get('residual_whiteness_weight', 0.0) or 0.0)

                    deriv_spec_weight = float(self.training_config.get('derivative_spectral_weight', 0.0) or 0.0)
                    raw_deriv_spec_loss = torch.tensor(0.0, device=loss.device)

                    raw_sc_loss = torch.tensor(0.0, device=loss.device)
                    weighted_sc_loss = torch.tensor(0.0, device=loss.device)

                    decor_weight = float(self.training_config.get('weighted_sum_decorrelation_weight', 0.0))
                    raw_decor_loss = torch.tensor(0.0, device=loss.device)

                    deriv_decor_weight = float(self.training_config.get('weighted_sum_derivative_decorrelation_weight', 0.0))
                    raw_deriv_decor_loss = torch.tensor(0.0, device=loss.device)

                    raw_full_grid_x_hf_loss = torch.tensor(0.0, device=loss.device)
                    raw_deriv_high_order_x_hf_loss = torch.tensor(0.0, device=loss.device)


                    _fc = bool(self.training_config.get("force_cpu", False))
                    _extras_off = (
                        float(
                            self.training_config.get("derivative_spectral_weight", 0.0)
                            or 0.0
                        )
                        == 0.0
                        and not bool(
                            self.training_config.get("use_fd_ad_self_consistency", False)
                        )
                        and float(
                            self.training_config.get(
                                "weighted_sum_decorrelation_weight", 0.0
                            )
                            or 0.0
                        )
                        == 0.0
                        and float(
                            self.training_config.get(
                                "weighted_sum_derivative_decorrelation_weight",
                                0.0,
                            )
                            or 0.0
                        )
                        == 0.0
                        and float(
                            self.training_config.get("residual_whiteness_weight", 0.0)
                            or 0.0
                        )
                        == 0.0
                        and not use_full_grid_x_hf
                        and not use_deriv_high_order_x_hf
                    )
                    loss.backward()
                    optimizer.step()

                    train_loss += float(loss.item())
                    train_mse_loss += float(mse_patch.item())
                    train_spectral_loss += float(raw_spectral_loss.item())
                    train_weighted_spectral_loss += float(weighted_spectral_loss.item())
                    train_sc_loss += float(raw_sc_loss.item())
                    train_weighted_sc_loss += float(weighted_sc_loss.item())
                    train_decor_loss += float(raw_decor_loss.item())
                    train_deriv_spec_loss += float(raw_deriv_spec_loss.item())
                    train_deriv_decor_loss += float(raw_deriv_decor_loss.item())
                    train_residual_white_loss += float(raw_res_white_loss.item())
                    train_full_grid_x_hf_loss += float(raw_full_grid_x_hf_loss.item())
                    train_deriv_high_order_x_hf_loss += float(raw_deriv_high_order_x_hf_loss.item())
                    global_step += 1
                    if max_train_steps > 0 and global_step >= max_train_steps:
                        stop_early = True
                        break
            else:
                for coords_batch, targets_batch in train_loader:
                    coords_batch = coords_batch.to(device)
                    targets_batch = targets_batch.to(device)
                    optimizer.zero_grad()

                    self.model.set_fourier_sigma(epoch, actual_total_epochs)

                    u_pred = self.model(coords_batch)

                    loss, loss_components = self.compute_composite_loss(
                        u_pred, targets_batch, None, epoch,
                        coords_flat=coords_batch,
                        grid_spacing=(dx, dy, dt)
                    )

                    decor_weight = float(self.training_config.get('weighted_sum_decorrelation_weight', 0.0))
                    raw_decor_loss = torch.tensor(0.0, device=loss.device)

                    deriv_decor_weight = float(self.training_config.get('weighted_sum_derivative_decorrelation_weight', 0.0))
                    raw_deriv_decor_loss = torch.tensor(0.0, device=loss.device)

                    raw_full_spec_loss = torch.tensor(0.0, device=loss.device)
                    raw_full_deriv_spec_loss = torch.tensor(0.0, device=loss.device)
                    raw_full_res_white_loss = torch.tensor(0.0, device=loss.device)
                    raw_full_grid_x_hf_loss = torch.tensor(0.0, device=loss.device)
                    raw_deriv_high_order_x_hf_loss = torch.tensor(0.0, device=loss.device)
                    u_pred_full_for_x_hf = None
                    if use_full_spectral and (global_step % full_spectral_every_n_steps == 0):
                        try:
                            coords_all_tensor, targets_all_tensor = _ensure_full_grid_tensors()
                            whiteness_weight = float(self.training_config.get('residual_whiteness_weight', 0.0) or 0.0)
                            deriv_spec_weight = float(self.training_config.get('derivative_spectral_weight', 0.0) or 0.0)
                            t_chunk_full = self.training_config.get('full_spectral_t_chunk')
                            t_subset_full = self.training_config.get(
                                'full_spectral_t_subset'
                            )
                            _spec_kw = dict(
                                spectral_weight=self.spectral_config['spectral_weight'],
                                frequency_cutoff_ratio=self.spectral_config['frequency_cutoff_ratio'],
                                adaptive_cutoff=self.spectral_config['adaptive_cutoff'],
                                spectral_norm_type=self.spectral_config['spectral_norm_type'],
                                include_spatial_frequency=self.spectral_config['include_spatial_frequency'],
                                include_temporal_frequency=self.spectral_config['include_temporal_frequency'],
                                spatiotemporal_combine=self.spectral_config['spatiotemporal_combine'],
                                use_window=self.spectral_config.get('use_window', False),
                                **_spectral_boundary_kwargs(
                                    self.spectral_config, self.training_config
                                ),
                                spectral_norm_scale=str(
                                    self.spectral_config.get(
                                        "spectral_norm_scale", "raw"
                                    )
                                    or "raw"
                                ),
                            )
                            _spec_kw["freq_patch_vectorize_columns"] = bool(
                                self.spectral_config.get(
                                    "freq_patch_vectorize_columns", False
                                )
                            )
                            _spec_kw["freq_patch_vectorize_2d"] = bool(
                                self.spectral_config.get(
                                    "freq_patch_vectorize_2d", False
                                )
                            )
                            _did_tchunk = (
                                t_chunk_full is not None
                                and grid_shape is not None
                                and len(grid_shape) == 2
                            )
                            _did_tsub = (
                                t_subset_full is not None
                                and grid_shape is not None
                                and len(grid_shape) == 2
                            )
                            if deriv_spec_weight == 0.0 and whiteness_weight == 0.0:
                                coords_full = coords_all_tensor.detach()
                            else:
                                coords_full = coords_all_tensor.detach().requires_grad_(True)
                            u_pred_full = self.model(coords_full)
                            u_pred_full_for_x_hf = u_pred_full

                            if _spec_kw.get("spectral_data_fit"):
                                _spec_kw["u_target"] = targets_all_tensor
                            raw_full_spec_loss = compute_spectral_smoothing_loss_patch(
                                u_pred_full,
                                grid_shape,
                                **_spec_kw,
                            )
                            self._last_raw_full_spec_loss = float(
                                raw_full_spec_loss.detach()
                            )
                            if not getattr(self, "_logged_first_raw_spec", False):
                                print(
                                    "[freq-hf-full] raw_spec="
                                    f"{self._last_raw_full_spec_loss}",
                                    flush=True,
                                )
                                self._logged_first_raw_spec = True


                            current_spectral_weight = self.update_spectral_weight(epoch)
                            loss = loss + float(current_spectral_weight) * (
                                raw_full_spec_loss + deriv_spec_weight * raw_full_deriv_spec_loss
                            )
                            if whiteness_weight > 0.0:
                                loss = loss + whiteness_weight * raw_full_res_white_loss

                        except Exception:
                            raw_full_spec_loss = torch.tensor(0.0, device=loss.device)
                            raw_full_deriv_spec_loss = torch.tensor(0.0, device=loss.device)
                            raw_full_res_white_loss = torch.tensor(0.0, device=loss.device)
                        if use_full_spectral and (
                            global_step % full_spectral_every_n_steps == 0
                        ):
                            _rs = float(
                                getattr(self, "_last_raw_full_spec_loss", 0.0)
                                or 0.0
                            )
                            if _rs <= 0.0:
                                raise RuntimeError(
                                    "full spectral step produced non-positive "
                                    "_last_raw_full_spec_loss "
                                    f"(got {_rs}); silent except may have "
                                    "zeroed it"
                                )


                    loss.backward()
                    optimizer.step()

                    train_loss += float(loss.item())
                    train_mse_loss += loss_components['mse_loss']
                    if use_full_spectral:
                        train_spectral_loss += float(raw_full_spec_loss.item())
                        train_weighted_spectral_loss += float(
                            self.update_spectral_weight(epoch) * raw_full_spec_loss.item()
                        )
                        train_deriv_spec_loss += float(raw_full_deriv_spec_loss.item())
                        train_residual_white_loss += float(raw_full_res_white_loss.item())
                    else:
                        train_spectral_loss += loss_components['spectral_loss']
                        train_weighted_spectral_loss += (loss_components['total_loss'] - loss_components['mse_loss'])
                    train_decor_loss += float(raw_decor_loss.item())
                    train_deriv_decor_loss += float(raw_deriv_decor_loss.item())
                    train_full_grid_x_hf_loss += float(raw_full_grid_x_hf_loss.item())
                    train_deriv_high_order_x_hf_loss += float(raw_deriv_high_order_x_hf_loss.item())

                    global_step += 1
                    if max_train_steps > 0 and global_step >= max_train_steps:
                        stop_early = True
                        break

            if stop_early:
                break

            train_loss /= len(train_loader)
            train_mse_loss /= len(train_loader)
            train_spectral_loss /= len(train_loader)
            train_weighted_spectral_loss /= len(train_loader)
            train_sc_loss /= len(train_loader)
            train_weighted_sc_loss /= len(train_loader)
            train_decor_loss /= len(train_loader)
            train_deriv_spec_loss /= len(train_loader)
            train_residual_white_loss /= len(train_loader)
            train_full_grid_x_hf_loss /= len(train_loader)
            train_deriv_high_order_x_hf_loss /= len(train_loader)

            train_losses.append(train_loss)
            spectral_losses.append(train_spectral_loss)

            self.model.eval()
            val_loss = 0.0
            val_spectral_loss = 0.0
            val_selection_loss = 0.0

            with torch.no_grad():
                if use_patch_training:
                    for coords_batch, targets_batch, patch_shape in val_loader:
                        coords_batch = coords_batch.to(device)
                        targets_batch = targets_batch.to(device)

                        coords_flat = coords_batch.view(-1, coords_batch.shape[-1])
                        targets_flat = targets_batch.view(-1, 1)

                        self.model.set_fourier_sigma(epoch, epochs)

                        u_pred = self.model(coords_flat)
                        loss, loss_components = self.compute_composite_loss(
                            u_pred, targets_flat, patch_shape, epoch,
                            coords_flat=coords_flat,
                            grid_spacing=(dx, dy, dt)
                        )
                        val_loss += loss_components['total_loss']
                        val_spectral_loss += loss_components['spectral_loss']
                        val_selection_loss += (loss_components['mse_loss'] +
                                             final_spectral_weight * loss_components['spectral_loss'])
                else:
                    for coords_batch, targets_batch in val_loader:
                        coords_batch = coords_batch.to(device)
                        targets_batch = targets_batch.to(device)
                        self.model.set_fourier_sigma(epoch, epochs)
                        u_pred = self.model(coords_batch)
                        loss, loss_components = self.compute_composite_loss(
                            u_pred, targets_batch, None, epoch,
                            coords_flat=coords_batch,
                            grid_spacing=(dx, dy, dt)
                        )
                        val_loss += loss_components['total_loss']
                        val_spectral_loss += loss_components['spectral_loss']
                        val_selection_loss += loss_components['total_loss']

            val_loss /= len(val_loader)
            val_spectral_loss /= len(val_loader)
            val_selection_loss /= len(val_loader)
            val_losses.append(val_loss)

            _epoch_hook = self.training_config.get("epoch_eval_hook")

            if val_selection_loss < best_val_loss:
                best_val_loss = val_selection_loss
                self.best_epoch = int(epoch)
                patience_counter = 0
                if use_validation_best:
                    if bool(self.training_config.get("force_cpu", False)):
                        best_state = {
                            k: v.detach().cpu().clone()
                            for k, v in self.model.state_dict().items()
                        }
                    else:
                        torch.save(self.model.state_dict(), 'best_denoiser_model.pth')
            else:
                patience_counter += 1

            log_every = int(self.training_config.get('log_every_n_epochs', 100))
            if log_every <= 0:
                log_every = 100
            if verbose and (epoch % log_every == 0):
                current_spectral_weight = self.update_spectral_weight(epoch)
                print(f"Epoch {epoch}/{actual_total_epochs}, Train Loss: {train_loss:.6e}, Val Selection Loss: {val_selection_loss:.6e}")
                print(f"  Data MSE    : {train_mse_loss:.6e}")
                print(f"  Spectral    : {train_spectral_loss:.6e} (weighted: {train_weighted_spectral_loss:.6e})")
                if self.training_config.get('use_fd_ad_self_consistency', False):
                    print(f"  Consistency : {train_sc_loss:.6e} (weighted: {train_weighted_sc_loss:.6e})")
                if float(self.training_config.get('weighted_sum_decorrelation_weight', 0.0)) > 0:
                    print(f"  Decorrelation: {train_decor_loss:.6e}")
                if float(self.training_config.get('derivative_spectral_weight', 0.0)) > 0:
                    print(f"  DerivSpec   : {train_deriv_spec_loss:.6e} (w={float(self.training_config.get('derivative_spectral_weight', 0.0)):.3g})")
                if float(self.training_config.get('residual_whiteness_weight', 0.0)) > 0:
                    print(f"  ResWhite   : {train_residual_white_loss:.6e} (w={float(self.training_config.get('residual_whiteness_weight', 0.0)):.3g})")
                if use_full_grid_x_hf:
                    print(
                        f"  FullGridXHF: {train_full_grid_x_hf_loss:.6e} "
                        f"(target={self.training_config.get('full_grid_x_hf_target', 'absolute')}, "
                        f"w={full_grid_x_hf_weight:.3g})"
                    )
                if use_deriv_high_order_x_hf:
                    print(
                        f"  DerivHighOrderXHF: {train_deriv_high_order_x_hf_loss:.6e} "
                        f"(target={self.training_config.get('full_grid_x_hf_target', 'absolute')}, "
                        f"w={deriv_high_order_x_hf_weight:.3g}, "
                        f"terms={self.training_config.get('deriv_high_order_x_hf_terms', ('uxx',))})"
                    )
                print(f"  Current Spectral Weight: {current_spectral_weight:.6e} (Target for selection: {final_spectral_weight:.6e})")

                chunk_elapsed = time.time() - chunk_start_time
                avg_per_epoch = chunk_elapsed / max(1, epochs_since_checkpoint)
                print(f"  Time (last {epochs_since_checkpoint} epochs): {chunk_elapsed:.2f}s | Avg/Epoch: {avg_per_epoch:.3f}s")
                chunk_start_time = time.time()
                epochs_since_checkpoint = 0


        if _tail_on:
            self.tail_state = _tail_acc

        if not bool(self.training_config.get("force_cpu", False)):
            torch.save(self.model.state_dict(), 'final_denoiser_model.pth')

        if use_validation_best:
            self.model.load_state_dict(torch.load('best_denoiser_model.pth'))

        self.total_epochs_trained = actual_total_epochs
        self.best_val_loss = best_val_loss
        self.is_trained = True

        if verbose:
            print(f"Training completed. Best validation loss: {best_val_loss:.6f}")
            print(f"Spectral smoothing successfully integrated into training process")

        return train_losses, val_losses, spectral_losses

    def denoise_and_get_derivatives(self, coords, batch_size=5000):
        if not self.is_trained:
            raise ValueError("Model must be trained before denoising")

        if self.normalization_params['strategy'] == 'standard':
            normalized_coords = (coords - self.normalization_params['coords_mean']) / self.normalization_params['coords_std']
        elif self.normalization_params['strategy'] == 'minmax':
            normalized_coords = (coords - self.normalization_params['coords_min']) / self.normalization_params['coords_range']
        elif self.normalization_params['strategy'] in ('rational', 'rational_zscore'):
            normalized_coords = 2.0 * (coords - self.normalization_params['coords_min']) / self.normalization_params['coords_range'] - 1.0

        device = next(self.model.parameters()).device

        num_points = normalized_coords.shape[0]
        all_results = {}

        self.model.eval()
        for i in range(0, num_points, batch_size):
            end_idx = min(i + batch_size, num_points)
            batch_coords = normalized_coords[i:end_idx]
            coords_tensor = torch.tensor(batch_coords, dtype=torch.float32, requires_grad=True).to(device)

            batch_derivatives = compute_derivatives_autodiff(self.model, coords_tensor)

            for key, value in batch_derivatives.items():
                if key not in all_results:
                    all_results[key] = []
                all_results[key].append(value.detach().cpu().numpy())

        derivatives_numpy = {}
        for key, list_of_arrays in all_results.items():
            derivatives_numpy[key] = np.concatenate(list_of_arrays, axis=0)

        denormalized_derivatives = self.denormalize_derivatives(derivatives_numpy)

        result = {}
        for key, value in denormalized_derivatives.items():
            result[key] = value.flatten()

        return result


