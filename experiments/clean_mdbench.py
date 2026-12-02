"""PDE discovery on MDBench with clean data.

Derivatives are obtained by finite differences of the clean field; term selection with
reinforcement learning and symbolic regression with diversity-boosted decoding then recover
one equation per state variable.

    python experiments/clean_mdbench.py --mdbench-root /path/to/mdbench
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
    "advection_diffusion_2d",
    "heat_soil_uniform_1d_p1",
    "heat_soil_uniform_2d_p1",
    "nls",
    "reaction_diffusion_2d",
]


def main() -> int:
    parser = base_parser(__doc__.splitlines()[0], "clean_mdbench")
    add_mdbench_arguments(parser, DATASETS)
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        result = discover(
            dataset,
            output_dir=args.output_dir / dataset,
            mdbench_root=args.mdbench_root,
            e2e_model=args.e2e_model,
        )
        rows.append(
            {
                "dataset": dataset,
                "label": DISPLAY_NAMES[dataset],
                "equations": result.equations,
                "wall_seconds": result.wall_seconds,
            }
        )
        write_equations(args.output_dir, rows)
    print_equations(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
