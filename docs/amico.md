# AMICO compartment-dictionary fitting

AMICO fits the measured signal as a nonnegative combination of precomputed
compartment responses. For each voxel it minimizes

$$
\frac12\lVert Ax-y\rVert_2^2 + \frac\lambda2\lVert x\rVert_2^2 +
\gamma\sum_{j\in T} x_j.
$$

Here $A$ contains the original signal responses, $y$ is the baseline-normalized
signal in a standard diffusion fit, and $T$ selects the blocks subject to L1.
The coefficients are unconstrained in their sum. See Daducci et al. (2015),
Eqs. (3), (5) and (12). [Paper](https://doi.org/10.1016/j.neuroimage.2014.10.026)

```python
from dmipy_fit.custom_optimizers.amico_presets import active_ax_amico
from dmipy_fit.signal_models.cylinder_models import C4CylinderGaussianPhaseApproximation

model, settings = active_ax_amico(
    cylinder=C4CylinderGaussianPhaseApproximation(diffusion_perpendicular=0.6e-9),
    radii=[0.01e-6, 1.5e-6, 3e-6, 4.5e-6, 6e-6, 8e-6, 10e-6],
    hindered_diffusivities=[0.06e-9, 0.12e-9, 0.18e-9, 0.24e-9,
                            0.30e-9, 0.36e-9, 0.42e-9],
    direction="dti",
)
result = model.fit(scheme, data, solver="amico", amico=settings)
diameter_metres = result.indices["diameter"]
```

The example chooses the cylinder implementation and its radial diffusivity.
The ActiveAx dictionary and its ridge weight follow Eq. (4), p. 34,
and Fig. 1. The supplied radius nodes are an example grid. The paper reports
22 radii and seven hindered diffusivities with their ranges on p. 34.

The `noddi_amico` preset requires `intracellular_fractions`, `kappas`,
`direction` and an absolute `support_threshold`. It builds the product grid of
Eq. (11) and uses the Eq. (12) penalties from Fig. 1. The three stages on p. 35
estimate the isotropic weight by NNLS, select tissue atoms with both penalties,
and refit those tissue atoms by NNLS while retaining the isotropic weight. The
paper reports 12 fraction nodes from 0.1 to 1 and 12 concentration nodes from
0 to 20 on p. 35. Supply the actual nodes for the desired grid.
The package's `noddi()` forward averages the extracellular zeppelin signals over
the Watson distribution. Zhang's tensor-averaged extracellular convention
takes the exponential after averaging the tensor, so the two forwards can
produce different weights.

Pass `AMICOConfig` to fit a custom dictionary. Give one block per independent
compartment in model order, with one parameter mapping in SI per atom. Supply
`l2`, `l1`, `l1_compartments` and `direction`. Table-backed compartments use the
same acquisition object as their table. Direct forwards also work. Coupled
parameters within a tissue atom can be expressed by a package distributed
compartment. A pure L1 fit requires `optimality_tolerance`.

Use `direction="dti"` for the largest-eigenvalue axis of an ordinary least-squares
fit of the log signal, as on p. 36. This requires positive signals and a rank-six
tensor design. The fit evaluates responses directly at the estimated axis.
A supplied pair of polar angles in radians uses the same axis across voxels.
Use `None` if all required orientations are already in the grid.

`result.weights` follows the order of atoms in `result.grid`.
`result.fitted_parameters` holds coefficient-weighted means within each block
and raw block weight sums. The preset's `result.indices` contains the paper's
specific summaries, including ActiveAx diameter and NODDI OD from the mean κ.
A block with zero weight has undefined means (NaN). `result.config` records the
grid and regularization used, and `result.predict()` reconstructs the measured
acquisition from the weighted responses.

## Choosing the ridge weight

The ridge spreads weight over atoms with similar responses, so an index that averages over the grid, such as the
ActiveAx diameter, depends on the ridge weight, on the number of measurements and on the grid. The paper chose
$\lambda = 0.1$ for its own protocol. The squared residual is a sum over measurements, so the same $\lambda$ acts more
strongly on a shorter protocol. Set it for your own protocol: scale it with the number of measurements, or sweep it on
simulated signals with known parameters.
