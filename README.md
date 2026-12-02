# ReinSymPDE

Code for **"ReinSymPDE: Efficient Free-Form PDE Discovery Method Combining Reinforcement
Learning and Transformer-based Model"**.

ReinSymPDE discovers a free-form partial differential equation

```
u_t = F(u, u_x, u_xx, ..., x)
```

from grid observations of the state variables, without prescribing a library of candidate
terms. One equation is discovered for each state variable; the right-hand side may contain
pointwise nonlinear functions such as `sin`, `exp` and `log`.

The method has three stages:

1. **Frequency-aware denoising.** A coordinate network with a spectral smoothing loss is
   trained on the noisy observations, and automatic differentiation of the denoised field
   yields the spatial and temporal derivatives. For clean data, derivatives are obtained by
   finite differences.
2. **Term selection with reinforcement learning.** An LSTM policy trained with a risk-seeking
   policy gradient samples compact sets of derivative terms. Its reward is the fit of the
   candidate equations produced from the selected terms on randomly sampled sets of grid
   points.
3. **Transformer-based symbolic regression with diversity-boosted decoding and
   simplification.** A pre-trained, frozen symbolic regression transformer (E2E) maps each
   selected term set to candidate equations. When the initial decode is inadequate, beam
   search is restarted and expression structures generated earlier are softly penalized, which
   steers later rounds toward structurally distinct candidates. A term-harvest mechanism
   supports multi-dimensional and multi-state systems, simplification removes insignificant
   terms, and the final equation is selected by the Akaike information criterion (AIC).

A description of each mechanism, with pointers into the code, is given in
[`docs/method.md`](docs/method.md).

## Repository structure

The layout follows the structure of the paper.

| Paper section | Location |
| --- | --- |
| Methods: frequency-aware denoising | `reinsympde/denoising.py`, `reinsympde/rational_network.py` |
| Methods: term selection with reinforcement learning | `reinsympde/term_selection.py` |
| Methods: transformer-based symbolic regression with diversity-boosted decoding | `symbolicregression/`, `reinsympde/term_selection.py` |
| Methods: term harvest, simplification and AIC ranking | `reinsympde/pipeline.py`, `reinsympde/simplification.py` |
| Results: PDE discovery on MDBench with clean data | `experiments/clean_mdbench.py` |
| Results: PDE discovery on MDBench with noisy data | `experiments/noisy_mdbench.py` |
| Results: discovery of PDEs with richer operators | `experiments/richer_operators.py`, `experiments/richer_operator_data.py` |
| Results: practical simulation | `experiments/practical_simulation.py`, `experiments/simulation/` |
| Supplementary Note 1: algorithm | `docs/method.md` |
| Supplementary Note 2: PDE data generation | `experiments/richer_operator_data.py` |

Other files:

- `reinsympde/api.py`: the `discover` front end used by every experiment.
- `reinsympde/settings/default.json`: the single setting shared by all experiments.
- `reinsympde/assets/`: initial states of the term-selection policy (see `docs/method.md`).
- `symbolicregression/`: the E2E symbolic regression model, with the diversity-boosted beam
  search added to its decoder.

## Installation

The code was developed with Python 3.8 and PyTorch 1.13. A GPU is recommended.

```bash
pip install -r requirements.txt
```

### Pre-trained symbolic regression model

ReinSymPDE uses the pre-trained E2E model released with Kamienny et al. (2022). Download the
checkpoint and place it at `reinsympde/assets/model.pt`:

```bash
wget https://dl.fbaipublicfiles.com/symbolicregression/model1.pt -O reinsympde/assets/model.pt
```

Alternatively, point the environment variable `REINSYMPDE_E2E_MODEL` (or the `--e2e-model`
option of the experiment scripts) to the file.

### MDBench data

The clean and noisy MDBench experiments read the field datasets of the MDBench release
(<https://doi.org/10.5281/zenodo.17611099>). Set `MDBENCH_ROOT` (or pass `--mdbench-root`) to
the directory that contains `processed/data/pde/<dataset>/<dataset>.npz` and the noisy variants
`<dataset>_snr_<level>.npz`.

The datasets of the richer-operator experiment and of the practical simulation are generated
by the scripts in this repository.

## Usage

### Python interface

```python
from reinsympde import discover

# Clean MDBench field: finite-difference derivatives.
result = discover("burgers", output_dir="outputs/burgers", mdbench_root="/path/to/mdbench")
print(result.equations)          # {"ut": "..."}

# Noisy observations: frequency-aware denoising and automatic differentiation.
result = discover(
    "burgers",
    output_dir="outputs/burgers_30dB",
    noisy_npz="mdbench-main/processed/data/pde/burgers/burgers_snr_30.npz",
    mdbench_root="/path/to/mdbench",
)

# A field of your own with one spatial dimension and one state variable.
from reinsympde import GENERIC_1D
result = discover(GENERIC_1D, output_dir="outputs/my_field", noisy_npz="my_field.npz")
```

Field files use the MDBench `.npz` layout: `u` with shape `[Nx, T, 1]`, its time derivative
`du` with the same shape, and the coordinate vectors `x` and `t`. The first argument of
`discover` names the layout of the field (number of spatial dimensions and state variables);
`reinsympde.DATASETS` lists the available layouts. Because the pipeline starts worker
processes, call `discover` from a script guarded by `if __name__ == "__main__":`.

Each run writes `summary.json` (final equations and run details) and `run.log` to its output
directory.

### Experiments

All commands are run from the repository root. Outputs go to `outputs/<experiment>/`; each
experiment collects its discovered equations in `equations.json` (`report.json` for the
practical simulation, which also holds the clean-field oracle scores).

```bash
# PDE discovery on MDBench with clean data
python experiments/clean_mdbench.py --mdbench-root /path/to/mdbench

# PDE discovery on MDBench with noisy data (40, 30, 20 and 10 dB)
python experiments/noisy_mdbench.py --mdbench-root /path/to/mdbench
python experiments/noisy_mdbench.py --mdbench-root /path/to/mdbench --snr 30 --datasets burgers kdv

# Discovery of PDEs with richer operators (data are generated first)
python experiments/richer_operators.py

# Practical simulation (simulates the runs, builds the discovery field, discovers, scores)
python experiments/practical_simulation.py
```

| Experiment | Datasets |
| --- | --- |
| Clean MDBench | Advection, Burgers, KdV, KS, AD 2D, Heat (Soil) 1D, Heat (Soil) 2D, NLS, RD |
| Noisy MDBench | Advection, Burgers, KdV, KS, Heat (Soil) 1D, AD 2D at 40, 30, 20 and 10 dB |
| Richer operators | Parabolic double sine-Gordon, exponential reaction-diffusion |
| Practical simulation | Carrier transport in a trap-rich disordered semiconductor, observed through a camera-like acquisition model |

Use `--datasets` to run a subset. Dataset keys follow the MDBench names
(`advection1d`, `burgers`, `kdv`, `kuramoto_sivishinky`, `advection_diffusion_2d`,
`heat_soil_uniform_1d_p1`, `heat_soil_uniform_2d_p1`, `nls`, `reaction_diffusion_2d`).

### Setting

Every experiment uses the same setting, stored in `reinsympde/settings/default.json`. It has
two variants that differ only in how derivatives are obtained and in the noise-related
switches: `clean` (finite differences) and `noisy` (denoising network with automatic
differentiation). No setting is tuned per equation. The code implements this setting only:
the pipeline stops with an error if a switch is given a value other than the one in the file.

## Citation

Citation details will be added once the paper is published.

Please also cite the works this repository builds on: the E2E symbolic regression model
(Kamienny et al., 2022) and, when using the benchmark experiments, MDBench (Ziaei Bideh et
al., 2026). `CITATION.bib` lists these and the further references used by the method and the
experiments.

## License and acknowledgements

This repository is distributed under the license in [`LICENSE`](LICENSE). It contains code
from third parties, listed with their licenses in [`NOTICE`](NOTICE):

- `symbolicregression/` is derived from the E2E symbolic regression code of Kamienny et al.
- `reinsympde/mdbench_metrics.py` is adapted from MDBench.
- `reinsympde/finite_difference.py` and `reinsympde/axes.py` are adapted from PySINDy.
- `reinsympde/rational_network.py` is adapted from the code released with Xu et al. (2025).
