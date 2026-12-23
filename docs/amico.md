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

## Diameter bias in a noiseless example

The signals were generated with the same cylinder, zeppelin and ball as the
fits, using a fixed known axis and fractions 0.55, 0.35 and 0.10. The active
grid fits used the paper's ridge weight (0.1) and the same seven zeppelin nodes.
The nonlinear `brute2fine` fit used the same known axis and fixed diffusivities
for the axial and isotropic terms, while fitting perpendicular diffusivity and
continuous diameter. The listed errors are estimate minus truth in µm and
apply to the acquisition in `test_diameter_bias_against_same_nonlinear_model`.
The coarser radius grid is the example above. The finer grid uses 22 uniformly
spaced radii from 0.01 to 10 µm.

| True diameter (µm) | λ = 0.1, 7 radii | λ = 0.1, 22 radii | λ = 0, 7 radii | λ = 0, 22 radii | Nonlinear |
|---:|---:|---:|---:|---:|---:|
| 1.5 | +1.641 | +2.537 | −1.450 | −1.455 | −0.000189 |
| 3.5 | +0.252 | +1.249 | −0.257 | −0.090 | −0.000013 |
| 5.5 | +0.714 | +1.520 | −0.193 | +0.013 | −0.000004 |
| 7.5 | +2.129 | +2.383 | +0.349 | +0.044 | −0.000002 |
| 10.5 | +2.496 | +2.349 | +0.760 | +0.090 | +0.000001 |

At λ = 0.1, the finer grid increases the positive bias in four of the five
cases. Equation (5) rewards splitting weight among similar signal responses,
since a fixed total weight $w$ split evenly over $k$ atoms contributes only
$w^2/k$ to the squared norm. Equation (7) then averages the resulting cylinder
weights over the corresponding diameters. At 1.5 µm, the effective number of
occupied radii ($1/\sum_j p_j^2$, with $p_j$ the normalized cylinder weights)
is 3.15 on the coarse grid and 8.83 on the finer grid. As λ goes from 0.1
through 0.001 and 0.000001 to zero, the finer grid's signed error for this
diameter changes from +2.537 to +0.030, −0.728 and −1.455 µm.

The test checks the reported index directly against the diameter-weighted
mean at each λ. At zero ridge, both grids put almost all the 1.5 µm case's
cylinder weight at the smallest grid node despite an RMS signal residual of
about $1.55\times10^{-5}$ of baseline. For the other four diameters the
finer unregularized grid reduces the absolute error. These numbers reflect
this acquisition and example grids, which sample both continuous diameter
and perpendicular diffusivity at discrete nodes.
