"""Dataset of the practical simulation: independent runs, splits and the discovery field."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from experiments.simulation.acquisition import acquire
from experiments.simulation.carrier_transport import CarrierTransportParams, evolve_carrier_transport

CONFIG_FILE = Path(__file__).resolve().parent / "config.json"


def load_config(path: Path = CONFIG_FILE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_index(cfg: dict) -> Dict[str, List[int]]:
    """Run identifiers of the training, validation and test splits."""
    runs = int(cfg["dataset"]["runs"])
    split = cfg["dataset"]["split"]
    train, val, test = int(split["train"]), int(split["val"]), int(split["test"])
    if train + val + test != runs:
        raise ValueError("train + val + test must equal the number of runs")
    ids = list(range(runs))
    return {"train": ids[:train], "val": ids[train : train + val], "test": ids[train + val :]}


def run_path(dataset_dir: Path, run_id: int) -> Path:
    return Path(dataset_dir) / "runs" / f"run_{int(run_id):04d}.npz"


def build_dataset(dataset_dir: Path, cfg: dict) -> Dict[str, List[int]]:
    """Simulate every run and record it through the acquisition model.

    Each run file stores the grid (``x``, ``t``), the hidden clean carrier density ``n_clean``,
    the observed field ``n`` and the hidden fields ``theta`` and ``q``, all shaped ``[T, Nx]``.
    """
    dataset_dir = Path(dataset_dir)
    (dataset_dir / "runs").mkdir(parents=True, exist_ok=True)
    domain, time_cfg = cfg["domain"], cfg["time"]
    params = CarrierTransportParams.from_dict(cfg["dynamics"])
    dt = float(time_cfg["dt"])
    steps = int(time_cfg["steps"])
    record_every = int(time_cfg["record_every"])
    base_seed = int(cfg["dataset"]["base_seed"])

    x = np.linspace(0.0, float(domain["Lx"]), int(domain["Nx"]), endpoint=False, dtype=np.float64).astype(np.float32)
    t = (np.asarray(list(range(0, steps + 1, record_every)), dtype=np.float64) * dt).astype(np.float32)

    index = split_index(cfg)
    for run_id in range(int(cfg["dataset"]["runs"])):
        fields = evolve_carrier_transport(
            x=x.astype(np.float64),
            dt=dt,
            warmup_steps=int(time_cfg["warmup_steps"]),
            steps=steps,
            record_every=record_every,
            params=params,
            seed=base_seed + run_id,
        )
        n_clean = np.asarray(fields["n_clean"], dtype=np.float32)
        acquisition_seed = base_seed + 100000 + run_id
        n_obs, extras = acquire(
            n_clean=n_clean,
            x=x.astype(np.float64),
            acquisition_cfg=cfg["acquisition"],
            seed=acquisition_seed,
        )
        payload = {
            "t": t,
            "x": x,
            "n_clean": n_clean,
            "n": n_obs.astype(np.float32),
            "theta": np.asarray(fields["theta"], dtype=np.float32),
            "q": np.asarray(fields["q"], dtype=np.float32),
            "disorder_profile": np.asarray(fields["disorder_profile"], dtype=np.float32),
        }
        payload.update(extras)
        np.savez_compressed(run_path(dataset_dir, run_id), **payload)

    (dataset_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    (dataset_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return index


def time_window(t: np.ndarray, t_min: float, t_max: float) -> np.ndarray:
    t_arr = np.asarray(t, dtype=np.float64)
    keep = (t_arr >= float(t_min)) & (t_arr <= float(t_max))
    if int(np.count_nonzero(keep)) < 5:
        raise ValueError("The acquisition window must contain at least 5 frames")
    return keep


def build_discovery_field(dataset_dir: Path, cfg: dict, out_npz: Path) -> Dict[str, float]:
    """Cut the acquisition window out of the observed field of the discovery run.

    The field is written in MDBench ``.npz`` layout: ``u[Nx, T, 1]`` is the observed field and
    ``du`` its finite-difference time derivative; no clean-field value enters the file.
    Returns the signal-to-noise ratios of the windowed field.
    """
    disc = cfg["discovery"]
    with np.load(run_path(dataset_dir, int(disc["run"]))) as blob:
        clean = np.asarray(blob["n_clean"])
        observed = np.asarray(blob["n"])
        x = np.asarray(blob["x"], dtype=np.float64).reshape(-1)
        t_full = np.asarray(blob["t"], dtype=np.float64).reshape(-1)
        gain = np.asarray(blob["sensor_sensitivity"], dtype=np.float64).reshape(1, -1)
    keep = time_window(t_full, disc["t_min"], disc["t_max"])
    t = t_full[keep]
    u = np.ascontiguousarray(observed[keep].T[..., None], dtype=np.float32)
    du = np.gradient(u[..., 0].astype(np.float64), t, axis=1)[..., None].astype(np.float32)
    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, u=u, du=du, x=x, t=t)

    win_clean = np.asarray(clean[keep], dtype=np.float64)
    win_obs = np.asarray(observed[keep], dtype=np.float64)

    def decibel(signal: np.ndarray, error: np.ndarray) -> float:
        return float(10.0 * np.log10(np.mean(signal**2) / np.mean(error**2)))

    return {
        "snr_db_shot_and_readout_noise": decibel(gain * win_clean, win_obs - gain * win_clean),
        "snr_db_observed_vs_clean": decibel(win_clean, win_obs - win_clean),
    }
