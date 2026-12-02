"""Helpers shared by the experiment scripts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

REPO_ROOT = Path(__file__).resolve().parents[1]

# Display names used in the paper for the dataset keys of the pipeline.
DISPLAY_NAMES = {
    "advection1d": "Advection",
    "burgers": "Burgers",
    "kdv": "KdV",
    "kuramoto_sivishinky": "KS",
    "heat_soil_uniform_1d_p1": "Heat (Soil) 1D",
    "heat_soil_uniform_2d_p1": "Heat (Soil) 2D",
    "advection_diffusion_2d": "AD 2D",
    "nls": "NLS",
    "reaction_diffusion_2d": "RD",
    "parabolic_double_sine_gordon": "Double sine-Gordon",
    "exponential_reaction_diffusion": "Exponential RD",
}


def base_parser(description: str, default_output: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / default_output,
        help="directory that receives one sub-directory per run",
    )
    parser.add_argument(
        "--e2e-model",
        type=Path,
        default=None,
        help="pre-trained E2E checkpoint (default: $REINSYMPDE_E2E_MODEL or reinsympde/assets/model.pt)",
    )
    return parser


def add_mdbench_arguments(parser: argparse.ArgumentParser, datasets: Iterable[str]) -> None:
    datasets = list(datasets)
    parser.add_argument(
        "--mdbench-root",
        type=Path,
        default=None,
        help="MDBench checkout containing processed/data/pde (default: $MDBENCH_ROOT)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=datasets,
        choices=datasets,
        help="datasets to run (default: all)",
    )


def write_equations(output_dir: Path, rows: List[Dict]) -> Path:
    """Store the discovered equations of one experiment next to its runs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "equations.json"
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return path


def print_equations(rows: List[Dict]) -> None:
    for row in rows:
        label = row.get("label") or row["dataset"]
        for target, expr in row["equations"].items():
            print(f"{label:<28} {target} = {expr}")
