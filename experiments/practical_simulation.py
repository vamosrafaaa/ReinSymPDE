"""Practical simulation: carrier transport observed through a camera-like acquisition model.

The data come from evolving a physical process forward in time and recording it through a
practical measurement pipeline; the governing equation of the observed field is written
nowhere in the simulator. Discovery runs on the observed field of a single training run,
restricted to the acquisition window, and the discovered equation is scored against the
clean-field oracle on the training, validation and test runs.

    python experiments/practical_simulation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common import base_parser  # noqa: E402
from experiments.simulation.dataset import (  # noqa: E402
    CONFIG_FILE,
    build_dataset,
    build_discovery_field,
    load_config,
)
from experiments.simulation.oracle import score_expression  # noqa: E402
from reinsympde import GENERIC_1D, discover  # noqa: E402


def main() -> int:
    parser = base_parser(__doc__.splitlines()[0], "practical_simulation")
    parser.add_argument("--config", type=Path, default=CONFIG_FILE, help="simulation configuration")
    parser.add_argument("--skip-simulation", action="store_true", help="reuse an existing dataset")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset_dir = args.output_dir / "dataset"
    field_npz = args.output_dir / "discovery_field.npz"
    if not (args.skip_simulation and (dataset_dir / "index.json").is_file()):
        print(f"[simulation] generating {cfg['dataset']['runs']} runs in {dataset_dir}", flush=True)
        build_dataset(dataset_dir, cfg)
    snr = build_discovery_field(dataset_dir, cfg, field_npz)
    print(f"[simulation] discovery field: {field_npz}", flush=True)
    for name, value in snr.items():
        print(f"[simulation] {name} = {value:.1f} dB", flush=True)

    result = discover(
        GENERIC_1D,
        output_dir=args.output_dir / "discovery",
        noisy_npz=field_npz,
        e2e_model=args.e2e_model,
    )
    expression = result.equations.get("ut")
    report = {"equation": expression, "field_snr_db": snr, "wall_seconds": result.wall_seconds}
    if expression:
        disc = cfg["discovery"]
        report["oracle"] = score_expression(dataset_dir, expression, disc["t_min"], disc["t_max"])
        for split, row in report["oracle"].items():
            print(
                f"[oracle] {split:<5} median NMSE = {row['median_nmse']:.3e}  "
                f"complexity = {row['complexity']:.0f}  fitness = {row['median_fitness']:.4f}",
                flush=True,
            )
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"n_t = {expression}   (u denotes the carrier density n)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
