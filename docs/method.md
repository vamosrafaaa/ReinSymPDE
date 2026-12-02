# Method

This document describes the mechanisms of ReinSymPDE in the order of the Methods section of
the paper and points to the code that implements each of them.

## Problem setting

Observations of one or more state variables are given on a space-time grid, for example
$\{u(x_i,t_j)\}$ in one spatial dimension. Partial derivatives are written with subscripts
($u_x$, $u_{xx}$, $u_t$, ...). The target is a free-form PDE

$$u_t = F(u,\,u_x,\,u_{xx},\,\ldots,\,x),$$

where both the structure of $F$ and its coefficients are unknown. For multi-dimensional or
multi-variable systems the arguments of $F$ also include the other coordinates and state
variables with their derivatives, and one equation is discovered for each state variable. No
library of candidate terms is prescribed, and $F$ may contain pointwise nonlinear functions
such as $\sin(\cdot)$, $\exp(\cdot)$ and $\log(\cdot)$.

## Overview

ReinSymPDE has three stages.

1. A frequency-aware denoising network is trained on the noisy observations, and automatic
   differentiation of the denoised field yields the spatial and temporal derivatives. For clean
   data, derivatives are obtained by finite differences.
2. A term-selection network trained with policy gradients identifies a compact, relevant set
   of derivative terms.
3. A pre-trained symbolic regression transformer is applied to the selected terms. A
   diversity-boosting decoding scheme, a term-harvest mechanism and a simplification step turn
   its outputs into candidate equations, and the best equation is selected by the Akaike
   information criterion (AIC).

The symbolic regression model is pre-trained and frozen. The term-selection network is trained
online on each new dataset, using a reward derived from how well the candidate equations
produced from its selected terms fit the temporal derivative.

The front end `reinsympde.discover` (`reinsympde/api.py`) runs the three stages on one field
dataset with the single setting in `reinsympde/settings/default.json`.

## 1. Frequency-aware denoising

Code: `reinsympde/denoising.py` (training and spectral loss), `reinsympde/rational_network.py`
(coordinate network with Rational activations).

Direct finite differences on corrupted measurements amplify noise. The denoising network maps
space-time coordinates to the state variable, and its derivatives are obtained by automatic
differentiation. It is a coordinate-based model with 5 hidden layers of 50 neurons and Rational
activation functions. Input coordinates are mapped to $[-1,1]$. Training uses Adam with
learning rate $10^{-3}$ and batch size 512.

The reconstruction loss is the mean-squared error over coordinates $\mathbf{z}_n=(x_n,t_n)$,

$$\mathcal{L}_{\mathrm{MSE}}=\frac{1}{N}\sum_{n=1}^{N}\big(u_\theta(\mathbf{z}_n)-\tilde{u}(\mathbf{z}_n)\big)^2 .$$

To suppress high-frequency noise, a patch-based spectral smoothing loss penalizes energy above
spatial and temporal cutoffs. Let $\widehat{u_\theta}^{(p)}$ be the discrete Fourier transform
of the network prediction on a patch $p\in\mathcal{P}$ (a contiguous sub-grid of the domain).
With the high-frequency masks

$$\mathcal{H}_x=\{\mathbf{k}:\lVert\mathbf{k}\rVert>\alpha_x f_{N,x}\},\qquad
\mathcal{H}_t=\{\omega:\lvert\omega\rvert>\alpha_t f_{N,t}\},$$

where $f_{N,x}$ and $f_{N,t}$ are the spatial and temporal Nyquist frequencies and
$\alpha_x,\alpha_t\in(0,1)$ are cutoff ratios ($0.7$ in the experiments), the spectral loss is

$$\mathcal{L}_{\mathrm{spec}}=\frac{1}{\lvert\mathcal{P}\rvert}\sum_{p\in\mathcal{P}}\Bigg(
\sum_{t=1}^{T_p}\sum_{\mathbf{k}\in\mathcal{H}_x}\Big\lvert\widehat{u_\theta}^{(p)}(\mathbf{k},t)\Big\rvert^2
+\sum_{x=1}^{X_p}\sum_{\omega\in\mathcal{H}_t}\Big\lvert\widehat{u_\theta}^{(p)}(x,\omega)\Big\rvert^2\Bigg).$$

Averaging over patches makes the penalty local and robust to nonstationarity. The total loss is

$$\mathcal{L}_{\mathrm{total}}=\mathcal{L}_{\mathrm{MSE}}+\lambda_{\mathrm{spec}}\mathcal{L}_{\mathrm{spec}} .$$

After training, $u_x,u_{xx},\ldots,u_t$ are computed at each data point by automatic
differentiation of the network. The network is trained on the noisy data alone, so it is
independent of any assumed PDE family.

## 2. Term selection with reinforcement learning

Code: `reinsympde/term_selection.py` (`TermSequenceGenerator` is the policy network; the same
module contains the episode loop, the reward and the policy update).

The term-selection network selects a compact subset of terms from the vocabulary, for example
$[u,\,u_x,\,u_{xx},\,u_{xxx},\,u_{xxxx},\,x]$ in one spatial dimension. It is a single-layer LSTM
with hidden size 64 and a linear projection with Softmax. At each step it outputs a categorical
distribution over the vocabulary and an explicit STOP token. Sampling is constrained by masking
to forbid repeats, to enforce increasing derivative order and to place coordinates last.
Sequences contain between 2 and 5 terms in one spatial dimension and up to 7 terms otherwise.

Each episode samples a sequence of terms without per-point inputs. The selected terms are then
evaluated on 20 randomly sampled sets of 100 grid points, together with $u_t$ as the target.
Given the selected term set $\mathbf{X}_{\mathrm{sel}}$ and the target $\mathbf{y}=u_t$, the
symbolic regression model returns a pool $\mathcal{C}$ of candidate expressions. Each candidate
is scored by a composite fit measure $S$ that combines an energy-weighted mean-squared error,
the mean-squared error on the points of largest $\lvert u_t\rvert$, and a correlation term. The
reward of a selection trajectory $\tau$ is

$$R(\tau)=-\min_{e\in\mathcal{C}}S\big(f_e(\mathbf{X}_{\mathrm{sel}}),\,\mathbf{y}\big).$$

The policy is trained with a risk-seeking policy gradient. Within each mini-batch of 5
episodes, only trajectories whose reward exceeds the $0.9$ quantile $R_q$ of the batch
contribute to the update, and the loss is

$$\mathcal{L}_{\mathrm{policy}}=-\mathbb{E}_{\tau:\,R(\tau)>R_q}\Big[\sum_t\log\pi_\theta(a_t\mid s_t)\,\big(R(\tau)-R_q\big)\Big]-\beta\,\mathcal{H}(\pi_\theta),$$

with entropy weight $\beta=0.005$. Training uses Adam with learning rate $0.001$ and
gradient-norm clipping at $1.0$.

**Policy initialization.** Before reinforcement learning starts, the policy is fitted to the
uniform distribution over all legal term sequences of its vocabulary (no repeats, increasing
derivative order, coordinates last, admissible length). This step uses no data and no
information about any equation; it only teaches the network the sampling constraints. The
resulting initial states are cached in `reinsympde/assets/term_selection_warmup_*.pt`, one per
vocabulary, and are recomputed when a file is missing.

## 3. Transformer-based symbolic regression with diversity-boosted decoding and simplification

Code: `symbolicregression/` (E2E model; `symbolicregression/model/transformer.py` contains the
restarted beam search with the first-token penalty), `reinsympde/term_selection.py` (decoding
rounds, candidate pool, validation and AIC ranking), `reinsympde/pipeline.py` (term harvest),
`reinsympde/simplification.py` (simplification).

### Pre-trained symbolic regression

The framework uses a pre-trained transformer-based symbolic regression model that maps
numerical data to expressions without external expression search. The model encodes the
numerical input sequence and autoregressively decodes expression tokens. The E2E model of
Kamienny et al. (2022) is adopted and kept frozen. Given the selected term subset, it emits an
expression, in most cases in a single forward pass, which enables free-form discovery with
operators such as $\sin$, $\exp$ and $\log$.

### Diversity-boosted decoding

Because the model is frozen, its decoding is rigid: when the highest-scoring decode commits to
an incorrect dominant structure, repeated decoding tends to reproduce the same structure. The
diversity-boosting decoding scheme addresses this.

Each generated expression $e$ is reduced to a structural skeleton $\sigma(e)$ by abstracting
its numerical constants. When the candidates from the initial decode fail validation, beam
search is restarted from the root for a small number of additional rounds (two in the
experiments). In round $r$, the structures generated in earlier rounds reshape the decoder
logits through a soft penalty rather than a hard constraint. With $s_t(v)$ the decoder score of
vocabulary token $v$ at decoding step $t$ and $\mathcal{B}^{(r)}_{\mathrm{first}}$ the set of
opening tokens of dominant skeletons generated before round $r$, decoding in round $r$ uses

$$\tilde{s}_t(v)=s_t(v)-\lambda_{\mathrm{first}}\,\mathbb{1}\big[t=1,\;v\in\mathcal{B}^{(r)}_{\mathrm{first}}\big],$$

with penalty strength $\lambda_{\mathrm{first}}=5$ in log-probability units. The first-step
penalty redirects the root of the expression tree, while scores of unpenalized tokens are
untouched. After each round, the most frequent skeleton among the finished hypotheses is
recorded as dominant; its opening token joins $\mathcal{B}^{(r+1)}_{\mathrm{first}}$ and any
later hypothesis with that skeleton is discarded. A finished candidate is admitted to the
candidate pool only if its skeleton is new,

$$\mathcal{C}\leftarrow\mathcal{C}\cup\{e\}\quad\text{iff}\quad\sigma(e)\notin\sigma(\mathcal{C}).$$

Rounds accumulate the pool toward a target size of 10 and stop early once the target is
reached. Every pooled candidate is validated on sampled grid points and ranked by an AIC that
combines the validation mean-squared error with a complexity count of the expression; the
candidate with the lowest AIC is retained. The entire pool is drawn from the frozen pre-trained
decoder itself, without external expression search, and because the mechanism is triggered only
when the initial decode is inadequate, discovery mostly completes in a single forward pass.

### Term harvest

For multi-dimensional grids and coupled multi-state systems with many governing terms, a single
decoded expression rarely contains the full governing equation at once, yet the correct terms
recur across the candidates that the decoding rounds produce. The term-harvest mechanism
supports the diversity-boosted decoding on these systems:

- the expressions generated during discovery are recorded, namely the winning candidate of each
  episode and the structurally distinct candidates of the re-decoding rounds;
- their additive terms and the sub-monomials of those terms are collected into a pool of
  candidate terms, and a term enters the pool only if it recurs across decoding episodes;
- the pooled terms are refit linearly against the temporal derivative, and terms whose
  contribution falls below $0.01$ of the target's standard deviation are discarded;
- the refit equation competes with the directly decoded expressions under the same AIC ranking.

When a single-field equation adopted from this refit contains function terms, the constants
inside their arguments are refit jointly with the coefficients and the same contribution and AIC
criteria are applied again, so that a term which only compensates for an inaccurate inner
constant is removed.

For systems with two state variables, the harvests of the two evolution equations share terms.

### Simplification

The raw expressions are expanded and like terms are merged. Terms are then pruned by importance
using statistics of the data. For a term with coefficient $c$,

$$I(\mathrm{term})=\lvert c\rvert\prod_{z\in\mathcal{V}(\mathrm{term})}\big(\max z-\min z\big),$$

where $\mathcal{V}(\mathrm{term})$ is the set of distinct variables in the term and the maximum
and minimum are taken over the data points. A term is pruned if

$$\lvert c\rvert<\tau_{\mathrm{abs}}\quad\text{or}\quad I(\mathrm{term})<\tau_{\mathrm{rel}}\cdot\max_{\mathrm{term}}I(\mathrm{term}).$$

Both thresholds are derived from the data rather than set per equation:
$\tau_{\mathrm{abs}}=\min\big(10^{-5},\,10^{-3}\sigma_{u_t}\big)$, where $\sigma_{u_t}$ is the
standard deviation of $u_t$ on the evaluation points, and $\tau_{\mathrm{rel}}=0.05$.

## Algorithm

Discovery for one target $u_t$ (run once per evolution equation for systems with several state
variables):

```
Inputs: observed field on a space-time grid; frozen SR model f_SR; term vocabulary T with STOP
Hyperparameters: episodes E; batch B = 5; K = 20 point sets of M = 100 points;
                 risk quantile q = 0.9; entropy weight beta

Stage 1: derivatives
  if data are noisy:
      train u_theta by minimizing L_total = L_MSE + lambda_spec * L_spec
      compute u_t and the spatial derivatives in T by automatic differentiation of u_theta
  else:
      compute u_t and the spatial derivatives in T by finite differences

Stages 2 and 3: term selection with reinforcement learning and symbolic regression
  initialize the LSTM policy pi_theta; best expression g <- none; record D <- {}
  for n = 1 .. E / B:
      for b = 1 .. B:
          sample tau_b ~ pi_theta until STOP (no repeats, increasing derivative order,
              coordinates last); X_sel <- selected terms
          for k = 1 .. K:
              sample M grid points; C_k <- Decode(X_sel^(k), y^(k) = u_t^(k))
          C <- union of C_k;  R(tau_b) = - min over e in C of S(f_e(X_sel), y)
          g <- argmin of AIC over C and g;  add the candidates of C to D
      R_q <- q-quantile of the batch rewards
      update theta by Adam on L_policy

Term harvest (multi-dimensional or multi-state systems)
  refit the recurring terms of the candidates in D linearly against u_t to get g_Phi
  g <- argmin of AIC over {g, g_Phi}
return g
```

Diversity-boosted decoding and simplification:

```
Decode(X, y):
  C <- { Simplify(e) } for the initial decode e = f_SR(X, y)
  if no candidate in C passes validation:
      B_first <- {}
      for r = 1, 2:
          add the opening token of the dominant skeleton so far to B_first
          re-decode from the root with s~_t(v) = s_t(v) - lambda_first * 1[t = 1, v in B_first]
          for each finished hypothesis e: C <- C + { Simplify(e) } iff sigma(e) not in sigma(C)
          if |C| >= 10: break
  return C

Simplify(e):
  expand e and merge like terms into sum_j c_j * phi_j
  I(phi_j) = |c_j| * prod over variables z in phi_j of (max z - min z)
  remove phi_j if |c_j| < tau_abs or I(phi_j) < tau_rel * max_i I(phi_i)
  return the remaining expression
```

## Experiments

### MDBench with clean and noisy data

`experiments/clean_mdbench.py` and `experiments/noisy_mdbench.py` run discovery on the MDBench
field datasets. In the noisy protocol each field is corrupted with Gaussian noise at
signal-to-noise ratios of 40, 30, 20 and 10 dB, and the noise subset consists of advection,
Burgers, KdV, Kuramoto-Sivashinsky, Heat (Soil) 1D and advection-diffusion 2D.

### PDEs with richer operators

`experiments/richer_operator_data.py` generates two transcendental PDE datasets by
method-of-lines integration of second-order finite-difference semi-discretisations.

- **Parabolic double sine-Gordon** (periodic boundaries): $u_t=u_{xx}+\sin(u)+0.5\sin(2u)$ on
  $x\in[0,15]$, $t\in[0,3]$ with $(n_x,n_t)=(256,400)$. The initial condition is a bipolar pair
  of Gaussian lobes centred at $L/3$ and $2L/3$ with width $L/12$ and amplitudes $A$ and
  $-0.8A$, $A=3.14$. Time integration uses RK45 (Dormand-Prince 5(4)) with
  $\mathrm{rtol}=10^{-8}$ and $\mathrm{atol}=10^{-10}$.
- **Exponential reaction-diffusion** (Neumann boundaries): $u_t=u_{xx}+\exp(u)$ on
  $x\in[0,2]$, $t\in[0,0.035]$ with $(n_x,n_t)=(200,120)$. The initial condition is
  $u(x,0)=A\cos(2\pi m x/L)+c$ with $m=1$, $A=1.3$, $c=2.275$. Time integration uses Radau IIA
  with $\mathrm{rtol}=10^{-6}$ and $\mathrm{atol}=10^{-8}$.

### Practical simulation

`experiments/simulation/` contains the simulator, the acquisition model, the dataset builder
and the clean-field oracle; `experiments/simulation/config.json` holds all parameters.

- **Simulator** (`carrier_transport.py`). The simulation models post-excitation carrier
  transport in a trap-rich disordered semiconductor. A short excitation pulse deposits a
  localized free-carrier packet, after which the simulator evolves the free-carrier density
  $n(x,t)$ coupled to two hidden fields: the occupancy of a saturable trap population that
  captures and releases carriers, and an ionic screening field that relaxes toward the local
  free and trapped charge and drives carrier drift. The carriers also diffuse and recombine
  through monomolecular and bimolecular channels, and the diffusivity, the trap capacity and
  the monomolecular recombination rate are modulated by smooth static disorder. The governing
  equation of the observed field is written nowhere in the simulator.
- **Acquisition model** (`acquisition.py`). Only the carrier density is exposed, and it is
  recorded through finite exposure over neighbouring frames, Gaussian optical blur, smooth
  spatial sensor-sensitivity variation, signal-dependent shot noise plus readout noise, and
  detector clipping.
- **Dataset** (`dataset.py`). Twelve independent runs on a 256-point spatial grid with 361
  recorded frames are split into eight training, two validation and two test runs. Discovery
  operates on the observed field of a single training run restricted to the acquisition window
  $t\in[0.28,0.90]$, after the initial trap and screening relaxation that follows the pulse.
- **Clean-field oracle** (`oracle.py`). The ground-truth $\partial_t n$ is computed by finite
  differences of the hidden noiseless field, the discovered right-hand side is evaluated on
  that same field for every run of a split, and each split is summarized by the median NMSE,
  the expression complexity and the MDBench fitness
  $\frac{1}{1+\mathrm{NMSE}}+\exp(-\frac{\mathrm{complexity}}{200})$.
