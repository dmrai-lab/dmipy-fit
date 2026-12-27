# dmipy-fit — Agent Guide

**Read this file, not the whole tree.** dmipy-fit is built to be *operated by agents* (any
vendor): this guide is the operational contract — what the package does, the entry points,
the common tasks with copy-paste code, and where to look for the rest.

dmipy-fit is the **analytical inverse** of the dmipy framework: given an acquisition scheme
and a multi-compartment tissue model, it fits parameters voxel-by-voxel and returns
interpretable microstructure maps (volume fractions, diffusivities, axon radius/dispersion,
T2, …). Its forward counterpart is the Monte-Carlo simulator
[dmipy-sim](https://github.com/dmrai-lab/dmipy-sim) (see its `CLAUDE.md`). **You describe the
tissue once**; both engines consume the same `AcquisitionScheme`. The dependency is
one-directional: **fit → sim** (fit may import sim for parity; sim never imports fit); the closed forms of the
signal are in [dmipy-analytic](https://github.com/dmrai-lab/dmipy-analytic), which depends on no dmipy package.

## Mental model

$$S = S_0 \sum_i f_i\, E^{\text{diff}}_i(b)\, e^{-\mathrm{TE}/T_{2,i}}\, \hat B^{\text{surf}}_i$$

A model is a list of **compartments** (sticks, cylinders, spheres, Gaussians/ball-zeppelin,
planes), optionally wrapped in **occupancy-gated factors** (T2, surface relaxivity) that
attach to *any* compartment and compose by listing more factors. Fitting estimates the
`f_i` (partial volumes) and each compartment's parameters. Magnetisation is treated as fully
transverse (ideal instantaneous pulses).

## Environment

```bash
pip install "dmipy-fit[jax]"          # + GPU fitting (solver="jax"); [all] for everything
pytest -q -m "not slow"               # fast suite; drop the filter for the heavy GPU battery
```

GPU: fitting whole slices uses JAX (`solver="jax"`). If a CUDA jaxlib is installed but
`jax.devices()` shows only CPU, export `LD_LIBRARY_PATH` to the venv's `nvidia/*/lib` dirs.
Correctness is defined by the **test suite** — analytical results, dipy/MISST references, and
**analytic ↔ Monte-Carlo parity** against dmipy-sim; keep it green.

## Common tasks (copy-paste)

**Build an acquisition scheme** (shared with dmipy-sim and dmipy-replay; b-values in SI, s/m²):
```python
from dmipy_fit.core.acquisition_scheme import AcquisitionScheme
scheme = AcquisitionScheme.from_pgse(bvalues, gradient_directions, delta=0.01, Delta=0.03)
# also: from_pgste, from_fexi, from_cpmg, from_ogse, from_waveform, from_btensor_{ste,pte,waveform}
```

**Filter-exchange imaging (FEXI)** -- the protocol, the two-site Kärger signal on it, the AXR analysis:
```python
from dmipy_fit.signal_models.filter_exchange import FEXIApparentExchange
scheme = AcquisitionScheme.from_fexi([1, 0, 0], delta=4e-3, Delta=10e-3, t_m=[0.02, 0.05, 0.1, 0.2, 0.4],
                                     b_f=1e9, bvalues=[0, 1e8], dt=1e-4)        # filter off/on x t_m x b_d
fit = FEXIApparentExchange().fit(scheme, data)        # adc_eq, sigma, axr (+ one S0 per series)
```

**Fit a model** → maps:
```python
from dmipy_fit.signal_models.gaussian_models import G1Ball
from dmipy_fit.signal_models.cylinder_models import C1Stick
from dmipy_fit.core.modeling_framework import MultiCompartmentModel

model = MultiCompartmentModel([G1Ball(), C1Stick()])
fit = model.fit(scheme, data, solver="jax")          # whole slice on GPU
f_intra = fit.fitted_parameters["partial_volume_1"]  # per-compartment params by name
```

**Use a named literature model** (don't hand-assemble NODDI etc.):
```python
from dmipy_fit.custom_optimizers.reference_models import noddi, nexi, sandi, verdict, impulsed
fit = noddi().fit(scheme, data, solver="jax")
```
Available: `ball`, `zeppelin`, `ball_and_stick`, `ball_and_zeppelin`, `stick_tortuous_zeppelin`,
`noddi`, `bingham_noddi`, `noddida`, `mcsmt`, `charmed`, `axcaliber`, `active_ax`, `verdict`,
`sandi`, `impulsed`, `nexi`, `ivim`, `free_water_elimination`.

**Myelin-water fraction from a multi-echo T2 decay** (e.g. a dmipy-sim CPMG train):
```python
from dmipy_fit.white_matter.mwf import t2_spectrum_mwf
mwf, T2_grid, spectrum = t2_spectrum_mwf(signal / signal[0], echo_times)   # NNLS T2 spectrum
```

**Canonical white-matter model** (diffusion-only, T2 + surface-relaxivity gated):
```python
from dmipy_fit.white_matter.composition import build_white_matter_model
model = build_white_matter_model(include_csf=False)
```

## Module map (`dmipy_fit/`)

| Path | Role |
|------|------|
| `core/modeling_framework.py` | `MultiCompartmentModel` + `.fit(scheme, data, solver=…, mask=…)` |
| `core/spherical_mean_framework.py`, `core/spherical_harmonics_framework.py` | spherical-mean & SH (CSD/FOD) frameworks |
| `core/fitted_modeling_framework.py` | fit result: `.fitted_parameters`, multi-tissue fractions |
| `core/acquisition_scheme.py` | `AcquisitionScheme(sequence)` -- the analytical shell / SH / rotational-harmonics layer over dmipy-replay's acquisition object (a `ScannerSequence`, or a `Protocol` of them for a multi-TE scheme, interleaved as acquired); every per-measurement quantity a model reads is the object's `Encoding`, `_G`/`_dt` its effective gradient and grid (`waveform_of(m)` when the sequences differ), `.waveform` the object itself (what `dmipy_sim.simulate` reads), `tau_exc`/`tau_180`/`tau_90` the schedule's pulse durations (read-only; a finite-RF sequence is built to a `timing=` budget). `from_*` (PGSE/PGSTE/CPMG/OGSE/waveform/b-tensor) are dmipy-sim's builders plus the shell parameters; `concatenate` is a Protocol, nothing resampled. `PGSEAcquisitionScheme` is the legacy waveform-free analytical scheme |
| `signal_models/` | `cylinder_models` (stick/cylinder/axcaliber), `gaussian_models` (ball/zeppelin), `sphere_models`, `plane_models`, `tissue_response_models`, `exchange_models` (the Kärger pair; on a filter-exchange sequence the generalised Kärger equation along its own waveform), `filter_exchange` (the FEXI AXR analysis: `FEXIApparentExchange`, `fexi_measurements`). Each restricted geometry has a **Gaussian-phase** model (`C4`/`S4`, low-b closed form) and an **exact matrix-method** model (`C5CylinderMatrixMethod`/`S5SphereMatrixMethod`/`P5PlaneMatrixMethod`) that calls the shared eigenmode solver `dmipy_analytic.restricted.matrix_method` (exact for a piecewise-constant waveform, Strang split otherwise) for the *actual waveform* and stays correct at high b / OGSE; `_matrix_adapter.py` holds the model-side glue (the `n_modes` → the matrix method's `(angular, radial)` pair, the scalar-timing/dominant-direction waveform reconstruction). **A model class holds its parameters, ranges, scales, orientation handling and composition; its equation is a form of dmipy-analytic** (`gaussian`, `restricted.{plane,cylinder,sphere}`, `exchange`, `relaxation`) with its JAX twin in `dmipy_analytic.jax`, which the classes and `jax/` call. |
| `signal_models/attenuation.py` | `OccupancyGatedModel` + `TransverseRelaxation`, `IntraPoreSurfaceRelaxivity`, `ExteriorSurfaceRelaxivity` |
| `distributions/` | Watson / Bingham dispersion, Gamma diameter distribution |
| `optimizers/`, `optimizers_fod/` | brute2fine, MIX, multi-tissue NNLS; `multistart_least_squares` (SciPy from a start set, best kept; `exchange_starts` for Karger/NEXI; fixed fractions allowed) and its batched twin `jax/levenberg_marquardt.levenberg_marquardt_fit` (whole images / bootstrap replicates); CSD (Tournier / cvxpy); the batched device versions are `jax/csd_tournier_jax.py` / `torch/csd_tournier_torch.py` (`solver='csd_tournier07_jax'` / `'csd_tournier07_torch'`, the Tournier iteration for a whole image, fixed kernel), `torch/csd_msmt_torch.py` (`solver='csd_msmt_torch'`, multi-tissue CSD with the fractions estimated: an interior-point method for a whole image, cvxpy's problem) and `jax/csd_jax.py` (`solver='csd_jax'`, the QP by OSQP) |
| `custom_optimizers/reference_models.py` | named literature models (NODDI, NEXI, SANDI, VERDICT, IMPULSED, …) |
| `posterior/` | `model.sample(scheme, data, sigma=…, n_samples=…, burn_in=…, thin=…, seed=…)` (`MultiCompartmentModel.sample`): draws of the posterior per voxel, not one best fit — `priors` (Uniform default, Beta, LogNormal, Gamma, Normal; `UniformSphere`; `Dirichlet` / a ratio of fractions), `likelihood` (Rician, Gaussian), `sampler` (adaptive Metropolis, adaptation ends at the burn-in), `diagnostics` (split R-hat, ESS); the forward model is `simulate_signal`, as in `fit`; see `docs/posterior_samples.md` |
| `jax/` | GPU signal models, `vmap_fit`, DTI/CSD/fractions — the `solver="jax"` backend |
| `white_matter/` | `build_white_matter_model()`, `mwf.t2_spectrum_mwf()` |
| `tissue_response/`, `audit/` (citation graph, methods section), `utils/` | responses (`three_tissue_response_dhollander16(scheme, data, mask=...)`, the brain mask required; the tensors on `backend='torch'` (`torch/dti_torch.py`) or `'jax'`), cited constants, helpers, GPU mem cap |

## Where to look for X

- **Posterior samples / uncertainty of a fit** → `model.sample(...)` (`posterior/`, `docs/posterior_samples.md`).
- **Orientation dispersion** → `distributions/` (Watson/Bingham) + SH framework.
- **CSD / fibre ODFs** → `core/spherical_harmonics_framework.py`, `optimizers_fod/`.
- **T2 / surface relaxivity on a compartment** → `signal_models/attenuation.py`
  (`OccupancyGatedModel`).
- **GPU / whole-slice speed** → `solver="jax"`, `jax/`.
- **Exact restricted signal at high b / OGSE / arbitrary waveform** (beyond the Gaussian-phase
  approximation) → the matrix-method compartments `C5`/`S5`/`P5` (`signal_models/cylinder_models.py` /
  `sphere_models.py` / `plane_models.py`, calling `dmipy_analytic.restricted.matrix_method` through
  `signal_models/_matrix_adapter.py`); see `examples/02_signal_models/exact_matrix_method.md`. Use the
  closed-form `C4`/`S4` GPA models when b is low-to-moderate (cheaper).
- **A standard model by name** → `custom_optimizers/reference_models.py`.
- **Cross-checking against ground truth** → build the same tissue in dmipy-sim, fit the MC
  signal; parity tolerance is roughly `max(0.02, 1/√N)`.

## Gotchas

- **SI units.** b-values in s/m², diffusivities in m²/s, lengths in m, times in s.
- **Parameter names** are positional: `partial_volume_0/1/…` and
  `<CompartmentName>_1_<param>` — read them off `model.parameter_names` /
  `fit.fitted_parameters`, don't guess.
- **Spherical-mean vs full**: the spherical-mean framework fits orientation-invariant
  parameters (no dispersion/orientation); use the full or SH framework when you need those.
- **Scheme timing attributes** (`delta`/`Delta` vs `shell_delta`/`shell_Delta`): a model's
  `__call__` runs *per measurement* → use `.delta`/`.Delta` (present on every scheme; derive
  unique-timing groups locally with `np.unique([delta, Delta], axis=1)`). Only *per-shell* code
  paths (`spherical_mean` / `rotational_harmonics_representation` overrides) may use
  `.shell_delta`/`.shell_Delta`. Reaching for `.shell_delta` inside `__call__` is a category
  error — it works on the full/RH scheme but raises on the `SphericalMeanAcquisitionScheme`
  (which is already per-shell: its `.delta`/`.Delta` hold the shell values and it has no
  `.shell_delta`).
- **`solver="jax"` needs the `[jax]` extra**; without a GPU it runs on CPU JAX (slower, still
  correct).
- Don't re-implement NODDI/NEXI/SANDI — call `reference_models`.
