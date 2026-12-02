"""Front end of ReinSymPDE.

``discover`` runs the three stages of the method on one field dataset:

1. derivative estimation: finite differences on a clean field, or the
   frequency-aware denoising network with automatic differentiation on a noisy field;
2. term selection with reinforcement learning;
3. transformer-based symbolic regression with diversity-boosted decoding, the
   term-harvest mechanism, simplification and AIC ranking.

Every experiment uses the single setting stored in ``settings/default.json``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
SETTINGS_FILE = PACKAGE_DIR / "settings" / "default.json"
ASSETS_DIR = PACKAGE_DIR / "assets"
E2E_MODEL_ENV = "REINSYMPDE_E2E_MODEL"
MDBENCH_ENV = "MDBENCH_ROOT"
MDBENCH_DATA_SUBDIR = Path("processed") / "data" / "pde"

# Field layouts known to the pipeline. The key fixes the number of spatial dimensions,
# the state variables and therefore the candidate-term vocabulary; it carries no
# information about the governing equation that is used during discovery.
DATASETS = {
    "advection1d": "1D, one state variable",
    "burgers": "1D, one state variable",
    "kdv": "1D, one state variable",
    "kuramoto_sivishinky": "1D, one state variable",
    "heat_soil_uniform_1d_p1": "1D, one state variable",
    "heat_soil_uniform_2d_p1": "2D, one state variable",
    "advection_diffusion_2d": "2D, one state variable",
    "nls": "1D, two state variables",
    "reaction_diffusion_2d": "2D, two state variables",
    "parabolic_double_sine_gordon": "1D, one state variable",
    "exponential_reaction_diffusion": "1D, one state variable",
}

# Layout key used for a user-supplied field with one spatial dimension and one state variable.
GENERIC_1D = "heat_soil_uniform_1d_p1"

PathLike = Union[str, os.PathLike]

# The pipeline also compares each discovered equation with a reference equation stored for
# the layout key. These comparisons are benchmark diagnostics; they are removed from the
# summary and the log that a run leaves in its output directory.
_REFERENCE_CHECK_KEY = re.compile(
    r"^(success|n_success|ground_truth|gt|pass|missing|extras|fixed_terms)$"
    r"|^gt_|^audit_\d|pass_\d{3}|terms_ok|coeffs_ok|rel_err|expected"
)
_REFERENCE_CHECK_LINE = re.compile(
    r"Ground [Tt]ruth|^\s*GT:|Term validation failed"
    r"|^\s*(Required|Found|Extra terms|Missing terms):"
    r"|\bsuccess=|succeeded|pass_\d{3}|eval-only|rel_err"
)


@dataclass
class DiscoveryResult:
    """Outcome of one discovery run."""

    dataset: str
    equations: Dict[str, Optional[str]]
    wall_seconds: Optional[float]
    summary_json: Path
    log_file: Path
    raw: dict = field(repr=False, default_factory=dict)

    def __str__(self) -> str:
        lines = [f"{target} = {expr}" for target, expr in self.equations.items()]
        return "\n".join(lines)


def load_settings(noisy: bool) -> List[str]:
    """Return the switches of the single setting for the clean or the noisy path."""
    settings = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    return list(settings["noisy" if noisy else "clean"])


def resolve_e2e_model(e2e_model: Optional[PathLike] = None) -> Path:
    """Locate the pre-trained E2E symbolic regression checkpoint (``model.pt``)."""
    candidates = [e2e_model, os.environ.get(E2E_MODEL_ENV), ASSETS_DIR / "model.pt", REPO_ROOT / "model.pt"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate).resolve()
    raise FileNotFoundError(
        "Pre-trained E2E model not found. Download model.pt as described in the README and "
        f"place it in {ASSETS_DIR}, or set {E2E_MODEL_ENV}."
    )


def resolve_mdbench_root(mdbench_root: Optional[PathLike] = None) -> Optional[Path]:
    """Locate the MDBench checkout that holds ``processed/data/pde``."""
    for candidate in (mdbench_root, os.environ.get(MDBENCH_ENV), REPO_ROOT / "mdbench-main"):
        if candidate and (Path(candidate) / MDBENCH_DATA_SUBDIR).is_dir():
            return Path(candidate).resolve()
    return None


def _link(target: Path, link: Path) -> None:
    if link.is_symlink() or link.exists():
        if link.is_symlink() and link.resolve() == target.resolve():
            return
        link.unlink()
    link.symlink_to(target, target_is_directory=target.is_dir())


def _final_equations(summary: dict, noisy: bool) -> Dict[str, Optional[str]]:
    """Read the final equation of each evolution target from the run summary."""
    equations: Dict[str, Optional[str]] = {}
    harvest_rows = summary.get("mech_multinomial_refit_rows") or []
    for row in harvest_rows:
        target = str(row.get("target_key") or "")
        if target and row.get("expression"):
            equations[target] = str(row["expression"])
    if equations:
        return equations
    for job in summary.get("jobs") or []:
        target = str(job.get("target") or job.get("target_key") or "ut")
        check = job.get("audit_015" if noisy else "audit_005") or {}
        expr = check.get("expression") or job.get("expression")
        equations[target] = None if expr is None else str(expr)
    return equations


def _strip_reference_checks(obj):
    """Drop the reference-equation comparisons from a run summary."""
    if isinstance(obj, dict):
        return {
            key: _strip_reference_checks(value)
            for key, value in obj.items()
            if not _REFERENCE_CHECK_KEY.search(str(key))
        }
    if isinstance(obj, list):
        return [_strip_reference_checks(value) for value in obj]
    return obj


def _filter_log(log_file: Path) -> None:
    """Drop the reference-equation comparisons from a run log."""
    if not log_file.is_file():
        return
    lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    kept = [line for line in lines if not _REFERENCE_CHECK_LINE.search(line)]
    log_file.write_text("\n".join(kept) + "\n", encoding="utf-8")


def discover(
    dataset: str,
    *,
    output_dir: PathLike,
    field_npz: Optional[PathLike] = None,
    noisy_npz: Optional[PathLike] = None,
    mdbench_root: Optional[PathLike] = None,
    e2e_model: Optional[PathLike] = None,
    verbose: bool = True,
) -> DiscoveryResult:
    """Discover the governing PDE of one field dataset.

    Parameters
    ----------
    dataset:
        Layout key of the field (see ``DATASETS``). MDBench datasets use their MDBench name.
    output_dir:
        Directory that receives the run summary, the log and the working files.
    field_npz:
        Clean field in MDBench ``.npz`` layout. Leave empty for MDBench datasets, which are
        read from ``mdbench_root``.
    noisy_npz:
        Noisy observations in MDBench ``.npz`` layout. When given, derivatives come from the
        frequency-aware denoising network instead of finite differences. A path relative to
        the MDBench checkout is accepted as ``mdbench-main/processed/data/pde/...``.
    mdbench_root:
        MDBench checkout that contains ``processed/data/pde``. Defaults to ``$MDBENCH_ROOT``.
    e2e_model:
        Pre-trained E2E checkpoint. Defaults to ``$REINSYMPDE_E2E_MODEL`` or
        ``reinsympde/assets/model.pt``.
    """
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}. Known layouts: {sorted(DATASETS)}")
    noisy = noisy_npz is not None
    out_dir = Path(output_dir).resolve()
    work_dir = out_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    summary_json = out_dir / "summary.json"
    log_file = out_dir / "run.log"

    model_path = resolve_e2e_model(e2e_model)
    _link(model_path, work_dir / "model.pt")
    mdbench = resolve_mdbench_root(mdbench_root)
    if mdbench is not None:
        _link(mdbench, work_dir / "mdbench-main")

    if mdbench is None and field_npz is None and not noisy:
        raise FileNotFoundError(
            f"MDBench data not found. Pass mdbench_root or set {MDBENCH_ENV} to the MDBench "
            f"checkout that contains {MDBENCH_DATA_SUBDIR}, or pass field_npz."
        )

    tokens = load_settings(noisy)
    tokens += ["--pde", dataset, "--output-json", str(summary_json)]
    if field_npz is not None:
        tokens += ["--mdbench-npz", str(Path(field_npz).resolve())]
    if noisy:
        noisy_token = str(noisy_npz)
        if noisy_token.startswith("mdbench-main/"):
            if mdbench is None:
                raise FileNotFoundError(
                    f"MDBench data not found. Pass mdbench_root or set {MDBENCH_ENV} to the MDBench "
                    f"checkout that contains {MDBENCH_DATA_SUBDIR}."
                )
        else:
            noisy_token = str(Path(noisy_npz).resolve())
        tokens += [
            "--noisy-npz",
            noisy_token,
            "--denoiser-cache-pkl",
            str(out_dir / "denoiser_cache.pkl"),
        ]

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env[E2E_MODEL_ENV] = str(model_path)
    if summary_json.exists():
        summary_json.unlink()
    launcher = "import sys; from reinsympde.pipeline import main; sys.exit(main(sys.argv[1:]))"
    if verbose:
        print(f"[ReinSymPDE] {dataset}: running ({'noisy' if noisy else 'clean'} path), log: {log_file}", flush=True)
    with open(log_file, "w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, "-u", "-c", launcher] + tokens,
            cwd=str(work_dir),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    _filter_log(log_file)
    if not summary_json.is_file():
        raise RuntimeError(f"Discovery did not finish for {dataset!r}; see {log_file}")

    full_summary = json.loads(summary_json.read_text(encoding="utf-8"))
    equations = _final_equations(full_summary, noisy)
    summary = _strip_reference_checks(full_summary)
    summary["equations"] = equations
    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    jobs = summary.get("jobs") or []
    walls = [j.get("outer_wall_s") for j in jobs if isinstance(j.get("outer_wall_s"), (int, float))]
    result = DiscoveryResult(
        dataset=dataset,
        equations=equations,
        wall_seconds=float(sum(walls)) if walls else None,
        summary_json=summary_json,
        log_file=log_file,
        raw=summary,
    )
    if verbose:
        for target, expr in result.equations.items():
            print(f"[ReinSymPDE] {dataset}: {target} = {expr}", flush=True)
    return result
