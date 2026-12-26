# dmipy-fit

**Diffusion Microstructure Imaging in Python** — the analytical **inverse** engine: fit
multi-compartment tissue models to diffusion-MRI data, voxel-by-voxel, and recover interpretable
microstructure maps (axon density and dispersion, diffusivities, cell size, volume fractions, T2,
and more).

> One shared `G(t)` + substrate across the whole loop — **design** the sequence, **simulate** the
> signal, **fit** the tissue:
> **[dmipy-design](https://github.com/dmrai-lab/dmipy-design)** · deliverable sequence **design**
> &nbsp;·&nbsp; **[dmipy-sim](https://github.com/dmrai-lab/dmipy-sim)** · Monte-Carlo **forward**
> &nbsp;·&nbsp; **dmipy-fit** · analytical **inverse** *(you are here)* &nbsp;·&nbsp;
> **[dmipy](https://github.com/dmrai-lab/dmipy)** · umbrella + docs.
>
> Docs: **[dmipy.org](https://dmipy.org)** &nbsp;·&nbsp; coming from the 2019 toolbox?
> [What's changed in 2.x](https://dmipy.org/migrating/)

It models the diffusion signal **plus the transverse-relaxation contrasts that ride on it** —
T2 and **surface relaxivity** — as composable, occupancy-gated factors that attach to any
compartment. Every analytical model is validated **effect-by-effect** against the
[dmipy-sim](https://github.com/dmrai-lab/dmipy-sim) Monte-Carlo simulator (the two share one
free-waveform sequence/substrate interface; the dependency is one-directional, fit → sim).

```python
from dmipy_fit.signal_models.gaussian_models import G1Ball
from dmipy_fit.signal_models.cylinder_models import C1Stick
from dmipy_fit.core.modeling_framework import MultiCompartmentModel

ball_stick = MultiCompartmentModel([G1Ball(), C1Stick()])
fit = ball_stick.fit(scheme, data, solver="jax")     # whole slice on GPU
intra_fraction = fit.fitted_parameters["partial_volume_1"]
```

For nonnegative dictionary fits, see the [AMICO guide](docs/amico.md).

For repeated CPU fits on the same acquisition, build a compartment table once.
The axis bounds and fixed parameters are in SI units.

```python
from dmipy_fit.core.signal_table import tabulate_compartment
from dmipy_fit.signal_models.cylinder_models import C5CylinderMatrixMethod

# 1.7e-9 m^2/s is the intra-axonal diffusivity of in vivo white matter at body
# temperature; ex vivo tissue is lower, so state the value your tissue has.
cylinder = tabulate_compartment(
    C5CylinderMatrixMethod(diffusion_perpendicular=1.7e-9), scheme,
    axes={"diameter": (1e-6, 11e-6)},
    fixed={"mu": [0., 0.], "lambda_par": 1.7e-9},
    max_error=1e-4,
)
fit = MultiCompartmentModel([cylinder, G1Ball()]).fit(scheme, data)
print(fit.tabulation_errors)
```

The table uses the original acquisition object. The reported error is the
largest difference from the direct compartment signal at the checked points
between nodes, over all measurements.

Computing the slow responses once for a fixed acquisition is the idea behind AMICO
([Daducci et al. 2015](https://doi.org/10.1016/j.neuroimage.2014.10.026)). AMICO goes
further: it writes the signal as a weighted sum of many precomputed responses and solves
a convex problem for the weights. The table here changes only the cost of the forward
model. The size itself is still fitted, by the same nonlinear solver as without a table.

## The signal model

dmipy-fit models the measured signal as a sum of compartments, each carrying its diffusion
attenuation times its relaxation contrasts:

$$
S \;=\; S_0 \sum_i f_i \;
\underbrace{E^{\mathrm{diff}}_i(b)}_{\text{diffusion}} \;
\underbrace{e^{-\mathrm{TE}/T_{2,i}}}_{T_2} \;
\underbrace{e^{-\mathrm{TM}/T_{1,i}}}_{T_1\ (\text{PGSTE})} \;
\underbrace{\hat B^{\mathrm{surf}}_i(\mathrm{TE})}_{\text{surface relaxivity}}
$$

The transverse factors ($T_2$, surface relaxivity) act over the echo time $\mathrm{TE}$; on a
stimulated-echo (PGSTE) sequence the magnetisation is stored along the field during the mixing
time $\mathrm{TM}$, so those gate off and longitudinal $T_1$ relaxation acts instead. On a plain
spin echo (no $\mathrm{TM}$) the $T_1$ factor is the identity.

Magnetisation is treated as fully transverse (ideal instantaneous pulses). Each non-diffusion
effect is an **occupancy-gated factor** — a multiplicative attenuation that attaches to *any*
compartment via `OccupancyGatedModel`, so any subset composes by listing more factors.

## What's here

- **Signal models** (`signal_models/`) — sticks/cylinders, sphere, Gaussian (ball/zeppelin),
  plane, tissue-response; b-tensor / free-waveform aware.
- **Occupancy-gated factors** (`signal_models/attenuation.py`) — `OccupancyGatedModel` +
  `TransverseRelaxation` ($T_2$), `LongitudinalRelaxation` ($T_1$, PGSTE mixing time),
  `IntraPoreSurfaceRelaxivity`, `ExteriorSurfaceRelaxivity`. Relaxation and surface relaxivity
  as composable add-ons to any compartment.
- **Fitting framework** (`core/`) — `MultiCompartmentModel`, spherical-mean and
  spherical-harmonics frameworks, fitted-model properties.
- **Distributions** (`distributions/`) — Watson / Bingham dispersion, Gamma diameter.
- **Optimizers** — brute2fine, MIX, multi-tissue NNLS; **CSD** (Tournier / cvxpy / OSQP-JAX);
  IVIM / impulsed / 3-tissue custom optimizers.
- **GPU fitting** (`jax/`) — diffusion signal models, multicompartment, CSD, DTI, fractions,
  `vmap_fit`; whole-slice fitting in seconds with `solver="jax"`.
- **White matter** (`white_matter/`):
  - `build_white_matter_model()` — a **decoupled, diffusion-only** canonical WM model
    (stick + zeppelin + stuck-myelin dot + optional CSF ball), each compartment gated with
    T2 + surface-relaxivity. Because the intra-pore and exterior surface factors differ per
    compartment, **surface relaxivity introduces a b-independent signal weighting between
    intra and extra** (true spin fractions ≠ apparent fractions) — a physical effect that
    plain stick+zeppelin models omit.
  - `t2_spectrum_mwf()` — standard regularised NNLS T2-spectrum **myelin-water fraction**
    (Whittall–MacKay / DECAES). Estimate MWF directly from a multi-echo T2 decay, including
    one generated by a dmipy-sim CPMG-style multi-TE series.
- **Rician noise model**, **b-tensor / free-waveform schemes**, and a **Monte-Carlo bridge**
  to dmipy-sim.
- **Flagship example** ([`examples/flagship_canonical_wm/`](examples/flagship_canonical_wm/canonical_wm_parity.md))
  — the canonical WM signal computed both ways (this analytical model **and** the dmipy-sim
  Monte-Carlo), agreeing for diffusion and surface relaxivity; fully reproducible (regenerates
  the cached MC bit-exactly). The clearest entry point to what the two engines are for.

## Installation

```bash
pip install dmipy-fit                    # core only
pip install "dmipy-fit[jax]"             # + JAX GPU fitting
pip install "dmipy-fit[jax,data,viz]"    # + bundled-data loaders + plotting
pip install "dmipy-fit[all]"             # everything
pip install "dmipy-fit[oracle]"          # + dipy, the test oracle and the gradient-table interchange
```

## Myelin water fraction from a Monte-Carlo CPMG decay

`dmipy_sim.simulate_cpmg` returns the full echo train from a single walk; feed it to the
NNLS T2-spectrum estimator:

```python
import numpy as np
import dmipy_replay as dr
import dmipy_sim as ds
from dmipy_fit.white_matter.mwf import t2_spectrum_mwf

geom = ds.MyelinatedCylinder(inner_radius=2.5e-6, outer_radius=3.57e-6, orientation=(0, 0, 1),
    compartments=ds.Compartments(intra=ds.Pool(D=1.7e-9, T2=0.080), myelin=ds.Pool(D=0.3e-9, T2=0.015),
                                 extra=ds.Pool(D=1.7e-9, T2=0.080)))

TE, n_echoes = 8e-3, 32
wf = dr.cpmg(n_echoes, TE, n_t_per_echo=60)                           # a T2 train: no gradient
S = np.asarray(ds.simulate_cpmg(40000, None, wf, geom)).ravel()      # (n_echoes,), one walk
echo_times = np.arange(1, n_echoes + 1) * TE
mwf, T2_grid, spectrum = t2_spectrum_mwf(S / S[0], echo_times)
```

## Testing

```bash
pytest -q                       # analytical + numerical (dipy/MISST references)
pytest -q -m "not slow"         # skip the heavy GPU battery
```

Tests assert against analytical results, MISST/dipy references, or **analytic ↔ Monte-Carlo
parity** against dmipy-sim.

## License

Dual-licensed: **GNU AGPL-3.0** for open-source use, or a **commercial license** for
proprietary/closed use. See [LICENSE](LICENSE) and [LICENSING.md](LICENSING.md)
(commercial: rutger.fick@dmrai-lab.org).
