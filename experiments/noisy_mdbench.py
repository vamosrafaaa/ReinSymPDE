"""PDE discovery on MDBench with noisy data.

Each field of the MDBench noise subset is corrupted with Gaussian noise at a signal-to-noise
ratio of 40, 30, 20 or 10 dB. The frequency-aware denoising network is trained on the noisy
observations and automatic differentiation supplies the derivatives used by term selection
and symbolic regression.

    python experiments/noisy_mdbench.py --mdbench-root /path/to/mdbench --snr 30
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import (  # noqa: E402
    DISPLAY_NAMES,
    add_mdbench_arguments,
    base_parser,
    print_equations,
    write_equations,
)
from reinsympde import discover  # noqa: E402

DATASETS = [
    "advection1d",
    "burgers",
    "kdv",
    "kuramoto_sivishinky",
    "heat_soil_uniform_1d_p1",
    "advection_diffusion_2d",
]
SNR_LEVELS = [40, 30, 20, 10]


def noisy_field(dataset: str, snr: int) -> str:
    """Noisy observations of an MDBench dataset, relative to the MDBench checkout."""
    return f"mdbench-main/processed/data/pde/{dataset}/{dataset}_snr_{int(snr)}.npz"


def main() -> int:
    parser = base_parser(__doc__.splitlines()[0], "noisy_mdbench")
    add_mdbench_arguments(parser, DATASETS)
    parser.add_argument(
        "--snr",
        nargs="+",
        type=int,
        default=SNR_LEVELS,
        choices=SNR_LEVELS,
        help="signal-to-noise ratios in dB (default: all four levels)",
    )
    args = parser.parse_args()

    rows = []
    for snr in args.snr:
        for dataset in args.datasets:
            result = discover(
                dataset,
                output_dir=args.output_dir / f"snr_{snr}" / dataset,
                noisy_npz=noisy_field(dataset, snr),
                mdbench_root=args.mdbench_root,
                e2e_model=args.e2e_model,
            )
            rows.append(
                {
                    "dataset": dataset,
                    "label": f"{DISPLAY_NAMES[dataset]} ({snr} dB)",
                    "snr_db": snr,
                    "equations": result.equations,
                    "wall_seconds": result.wall_seconds,
                }
            )
            write_equations(args.output_dir, rows)
    print_equations(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
