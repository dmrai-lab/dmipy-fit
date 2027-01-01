# Changelog

## Unreleased
- Fix the sphere in the Gaussian phase approximation (`S4`) on drawn gradient waveforms (OGSE, planar and spherical encoding, mixtures): dmipy-analytic summed the waveform at its samples and not over its steps. The loss of small spheres came out far too large, 22 times at a radius of 0.1 µm and 2.5 times at 0.3 µm under a pulse pair at steps of 50 µs; above 2 µm it moves by less than a per cent. The tested revision of dmipy-analytic moves to its main with this repair. With it the matrix-method cylinder, sphere and plane (`C5`, `S5`, `P5`) take every step of a dense waveform exactly (signals move by 5e-5 at most in the record), and the differentiable plane accepts rows without a gradient. Installing dmipy-analytic from its main brings the repair; version 3.1.0 does not have it.
- Add `MultiCompartmentModel.sample(scheme, data, priors=None, noise="rician", *, sigma, n_samples, burn_in, thin, chains=2, seed)`: samples of the posterior of the model's free parameters, per voxel, instead of one best fit. It uses the forward model, ranges, scales and fixed, linked and equal parameters of `fit`. Priors per parameter (uniform over the range by default, Beta, log-normal, gamma, normal cut to the range; an orientation is uniform on the sphere; the partial volumes are uniform on the simplex by default, with an optional prior on a ratio of two of them). Rician (exact, no overflow of the Bessel function at high SNR) or Gaussian likelihood, with the noise level given or sampled. The sampler is adaptive Metropolis whose adaptation ends with the burn-in. The result holds the draws, the log posterior, the acceptance rate, the split R-hat and the effective sample size, and names the priors, likelihood, sampler and seed. See the [posterior sampling guide](docs/posterior_samples.md).
- Fix the JAX forward (`solver="jax"`) of cylinders with gamma- or Poisson-distributed diameters. It integrated a fixed grid that ended at 25 µm and left out the weight of a cylinder's cross-section, so signals and fits were wrong at every size: across the cylinders at b = 6 ms/µm² a mean diameter of 6 µm gave 0.82 of the unweighted signal where 0.60 is right. Both routes now use one rule for the diameters; fits made with the JAX solver on these models should be made again.
- Fix the JAX forward (`solver="jax"`) of a stick, a zeppelin and a Watson or Bingham bundle of them on planar and spherical tensor encoding: it read every shell as a linear encoding (a Watson stick and zeppelin on STE at b 1 ms/µm² gave 0.471 for 0.446); it now reads the scheme's b-tensor as the NumPy route does. A JAX forward that cannot evaluate a non-linear scheme (the cylinders, `S2`, the planes, the spherical-mean models, the tensor and CSD fits) is refused by name instead of answering as if linear, and so is a compartment whose scalar PGSE timing the scheme lacks. Linear schemes move by less than 1e-12.
- Add AMICO dictionary fitting with ActiveAx and NODDI presets and weighted parameter maps. See the [AMICO guide](docs/amico.md).
- Add the MAP-MRI function basis (`dmipy_fit.utils.mapmri_basis`) with closed forms for the return probabilities, the mean square displacement and the Laplacian norm, and `dmipy_fit.optimizers.mapmri.fit_mapmri`: the Laplacian-regularised fit under E(0) = 1, its weight by generalised cross-validation. DIPY's regularised fit solves without that condition and rescales, so its coefficients differ slightly.
- Fit the MAP-MRI basis over space and time (`fit_mapmri(..., time_order=)`, the Laguerre time factor of Fick et al. 2015, Laplacian over space and time in closed form, RTOP/RTAP/RTPP/MSD as functions of the diffusion time) in place of the `mixed_diffusion_times` refusal where asked for, and add the one-dimensional complex-signal form (`fit_mapmri_1d`: least squares on the complex signal or its magnitude, or the Rician likelihood).
- Fix the Watson and Bingham dispersion of cylinders with a radius at strong diffusion weighting (b above about 7 ms/µm²). The Gaussian-phase cylinder (`C4`) was too high by 8 per cent at b 62 and 31 per cent at b 124 ms/µm² (2 µm, ODI 0.10, gradient across the bundle) because its rotational harmonics came from ten angular samples; they are now the closed form of a zeppelin kernel with `b·lambda_perp` replaced by the exponent across. `C2`, `C3`, `C5` and the replay models take Gauss-Legendre in cos(theta) over as many angles as the kernel is narrow (at least ten) with no limit on b·lambda, and the harmonic order of a pulsed-gradient Watson or Bingham signal follows a stated truncation bound (`sh_tolerance`, 1e-4) up to order 48, with one warning where a kernel outside the declared parameter ranges cannot meet it (a stick in a bundle of concentration 16 gave -0.003 for 0 from b 43; it is now within 1e-4). Below b 7 ms/µm² the signal changes by less than 1e-4. `gaussian_kernel_rh` is correct at every `kappa` (its recurrence lost every digit below |kappa| of about 2, and at order 40 below 30). The coefficients of a narrow Bingham density were aliased above order 30 and are repaired. The jax harmonics of `C4`, stick and zeppelin are the closed form; the jax Watson path keeps the shells' order (at most 14).
- A Bingham spread on a drawn gradient waveform now takes its harmonic order from the same truncation bound as the Watson spread (up to order 48, one warning where it cannot be met), where it kept order 8 whatever the spread; a Bingham without a fan equals the Watson to 1e-4. The warning is kept once per model and scheme by a weak mark, not by `id`; the JAX harmonics route refuses a scheme with waveform rows by name.

### Upgrading from 3.1.0

Use dmipy-replay 0.4 with dmipy-sim 4.0, dmipy-fit 4.0, dmipy-design 4.0, dmipy-tract 0.2 and the umbrella package dmipy 4.0, for the components you install.
Read **What stops a script** first if you import capped cylinders, select echoes, prune gradient waveforms, use custom sequences or load replay packs.
Then read **Numbers that change without an error** before reusing reference signals, in particular for Watson dispersion, echo timing or Monte-Carlo replay.
Read the [dmipy-replay changelog](https://github.com/dmrai-lab/dmipy-replay/blob/main/CHANGELOG.md) if you build acquisitions or read packs, and the [dmipy-sim changelog](https://github.com/dmrai-lab/dmipy-sim/blob/main/CHANGELOG.md) if you simulate walks or build packs.

### What stops a script

- `ModuleNotFoundError: No module named 'dmipy_fit.signal_models.capped_cylinder_models'` — Remove the import and calls to `CC2CappedCylinderStejskalTannerApproximation` and `CC3CappedCylinderCallaghanApproximation`. The old Stejskal–Tanner approximation could give zero signal for a transverse gradient. For a finite cylinder, pass a closed, capped mesh through `dmipy_sim.spec.spec_of`, run `dmipy_sim.walk` and `dmipy_sim.build_replay_pack`, then pass the pack and its lab axis `mu` to `dmipy_fit.signal_models.replay_models.MonteCarloReplay`. See the dmipy-sim changelog for the pack-building changes. `C6MonteCarloReplayCylinder` is for the impermeable cylinder reference family with unrestricted motion along the axis.
- `ValueError: multi_echo_read: an AcquisitionScheme fits one value per measurement` — For CPMG or another sequence with several readouts, build one scheme per echo with `[AcquisitionScheme(dataclasses.replace(seq, readout=(k,))) for k in seq.readout]`.
- `ValueError: a sequence of this scheme has no family` or `the sequence family … is not one the analytical models can tell …` — Use a public `AcquisitionScheme` builder that describes how each row was made. For a custom played gradient, use `AcquisitionScheme.from_waveform`.
- `TypeError: a scheme that carries a gradient waveform must say how each row was built` — Rebuild a custom scheme passed to C4 using `AcquisitionScheme.from_pgse` for PGSE or `AcquisitionScheme.from_waveform` for a sampled gradient.
- `ValueError: cannot prune this acquisition scheme: … rows play a gradient waveform` — Use `seq.select(rows)` on the acquisition sequence, build `AcquisitionScheme` from the selected sequence, and select the same measurement rows from the data.
- `ValueError: a … row needs gradient strength and timing (delta, Delta) for the closed form` — Supply the strength and pulse timings for PGSE or PGSTE rows used with C4. Build a designed sequence with `AcquisitionScheme.from_waveform`.
- `ValueError: … must be non-negative (a diffusivity)` — Fix a negative axial diffusivity passed to C4 or its waveform kernel. If the error says a parameter `is not set` or `must be a finite number`, supply its finite physical value.
- `ValueError: … cannot meet sh_tolerance` or `no l_max up to 40 meets sh_tolerance` — For Watson dispersion, leave `l_max` unset to select the order automatically, or raise it if you set it. If even order 40 cannot meet the tolerance, relax the tolerance or use a smaller Watson concentration `kappa` if physically appropriate.
- `ValueError: … gives an unphysical attenuation` — Check the inputs and the compartment kernel if a Watson-dispersed signal falls outside its physical range. If you overrode `l_max`, leave it unset and retry.
- `ValueError: … has no order to set here`, `l_max must be a non-negative even integer` or `sh_tolerance=… is not finite or is below …` — Leave `l_max` unset for a fixed-order kernel. Where an override is supported, use an even nonnegative order and a finite tolerance at or above the minimum named in the error.
- `ValueError: … has no supported angular band … for dispersed replay` or a diagnostic about inputs, error budget or cylinder resonance — For a phantom with a distribution of orientations, supply any missing physical inputs or use a model with a certified bound for the acquisition. For a pack-backed compartment put the pack itself in the phantom. For a single orientation use a point pose.
- `ValueError: … names a Hub revision. A local family has no revision.` — Omit `revision` when loading a replay family from a local directory, including one set through `SUBSTRATE_COMMONS_DATA`.
- `ValueError: coherence_gate must give … samples through the readout` — If you supply a gate to `MonteCarloReplay`, give one value per gradient sample on the scheme's grid through the selected echo.

### Numbers that change without an error

A scheme that stores a waveform holds the sampled gradient over time. This includes pulsed-gradient spin echo built with `AcquisitionScheme.from_pgse` and schemes for oscillating gradients or tensor-valued encoding. The scalar-timing builder `acquisition_scheme_from_bvalues` stores b-values, directions and timings without a waveform. Both Watson changes in the table apply to every scheme that stores a waveform, including ordinary PGSE.

| What you do | Direction and size in an example | Why the new value is right | To reproduce the old value |
| --- | --- | --- | --- |
| Average measured directions on a shell or fit a spherical-mean model to them | Even directions spread by electrostatic repulsion could give wrong averages when the shell had fewer directions than, or only about as many as, the harmonic terms requested by its b-value. In stick tests the old absolute error reached about 0.03 with 64 directions at b = 3000 s/mm² and 0.23 with 30 at b = 6000 s/mm². The well-spread 90-direction shells at b = 1000–3000 s/mm², as in HCP protocols, were already accurate in these tests. The bundled MGH b = 3000 s/mm² shell improved (0.0054 to 0.0012), and its b = 5000 s/mm² shell got slightly worse (0.0013 to 0.0028). | The average integrates a constant and uses the highest even order up to the requested order for which there are enough directions and the harmonic basis has condition number at most 3. | Run the earlier version with the same directions and data to reproduce the old values. |
| Simulate a Watson-dispersed Gaussian-phase cylinder (`C4`) on a scheme that stores a waveform | On `from_pgse` with 12/32 ms nominal pulse duration/separation and b = 1–2 × 10⁹ s/m², a 5 µm cylinder plus ball rose by 0.00025–0.00058 in one comparison. In a separate check at Watson concentration 0.1, with 80% cylinder (diffusivity 1.7 × 10⁻⁹ m²/s) and 20% ball (3 × 10⁻⁹ m²/s), the transverse signal at b = 2 × 10⁹ s/m² rose from 0.378687 to 0.379291. For a 5 µm cylinder at diffusivity 1.7 × 10⁻⁹ m²/s and Watson concentration 16 on trapezoidal oscillating gradients at 300 mT/m, the old signal was too low by about 0.019 for one lobe in 13 ms and 0.045 for four lobes in 29 ms. | The radial exponent integrates the held gradient at the cylinder's finite diffusion times. Independent quadrature over the fibre orientations gives 0.379291 for that transverse PGSE measurement. | No way back, keep 3.1.0. No argument restores the old values. |
| Simulate a Watson-dispersed stick and zeppelin on a scheme that stores a waveform | On the same nominal 12/32 ms PGSE at b = 1–2 × 10⁹ s/m², the stick + zeppelin + ball example moved in both directions by up to 0.0000031, e.g. 0.23480589 → 0.23480894. In a separate check on the same timings and b-values at Watson concentration 0.1, an 80% dispersed stick–zeppelin mixture (60:40) with 20% ball rose from 0.288933 to 0.288958 along the mean axis at b = 2 × 10⁹ s/m². The axial diffusivity was 1.7 × 10⁻⁹ m²/s, the zeppelin radial diffusivity 0.5 × 10⁻⁹ m²/s and the ball diffusivity 3 × 10⁻⁹ m²/s. The shift is present even at harmonic order 8. | Direct quadrature over the Watson density gives 0.288958 for that axial PGSE measurement. The Watson coefficients are now integrated directly for numerical stability. | No way back, keep 3.1.0. No argument restores the old values. |
| Evaluate undispersed `C4` on oscillating or rotating gradients, or use its `signal_lm` coefficients | For a 5 µm cylinder along z at diffusivity 1.7 × 10⁻⁹ m²/s, a refocused three-axis gradient lasting 40 ms with 0.2 ms steps and a 250 mT/m peak x gradient gave 0.799273 → 0.584155. With the one-lobe oscillating gradient in the first row and the cylinder transverse to the gradient, the signal rose from 0.800985 to 0.801010. Direct C4 on PGSE still uses the Van Gelderen solution. | The direct waveform call and harmonic kernel integrate the same held gradient. Axial diffusion uses the full b-tensor. | No way back for the default signal, keep 3.1.0. `signal_from_gamma_lm` still exposes the explicit fast-mode approximation. |
| Read an existing pack with `MonteCarloReplay` at its default `estimator="auto"` | The signal change depends on the pack and encoding. For the same 96-walker pack of a 6 µm sphere (32 bands, intrinsic diffusivity 2 × 10⁻⁹ m²/s), a 10/30 ms PGSE at b = 2 × 10⁹ s/m² gave 0.975538 → 0.974036 with the new default. The `naive` result was 0.975538. The original sphere benchmark (1,500 walkers, 48 stored frequency bands, nine measurements, one CPU thread, median of five batches of 30 warmed calls) took 28.5 ms with `naive` and 86.9 ms with `auto`. | Replay uses the reader's rotational or axial averaging where the pack and encoding permit it. The rotational average removes pose dependence for eligible spheres. All stored bands are used and transverse surface relaxivity is passed through. The returned attenuation excludes RF-pathway amplitude and voxel dephasing, as for other fit compartments. | Pass `estimator="naive"` on the same pack and acquisition to use the previous compiled estimator. |
| Select one echo on a sequence whose sampled time grid extends beyond it | For a CPMG train with three echoes 20 ms apart and b = 300 s/mm² over the train, 3.1.0 used b = 300 s/mm² and TE = 60 ms for the train. Selecting the first echo gives b ≈ 100 s/mm² and TE = 20 ms. | b-value, b-tensor, gradients and relaxation times describe the sequence through the selected echo. | Keep 3.1.0 to reproduce the whole-train values. |
| Build a sequence with preparation time, including when you select one echo of a train | For a CPMG train with 2 ms of preparation and a selected first echo 20 ms after excitation, the excitation-time correction reduces TE from 22 ms in the earlier release candidate to 20 ms. The transverse time is 20 ms in that example. | Both times start at the centre of excitation, where the magnetisation becomes transverse. | No way back, keep 3.1.0. |
| Upgrade dmipy-replay from 0.3.1–0.3.3 along with fit | A nominal 12/32 ms pulse measured 11.937/31.982 ms on one sampled grid. Restricted, time-dependent and exchange signals and their mixtures shifted by up to 0.0034. The largest shift in the parity record was 0.299138 → 0.302541 for the Gaussian-phase plane model (`P4`, `diameter=18e-6` m) at b = 2 × 10⁹ s/m², TE = 75 ms and a gradient normal to the planes. See the dmipy-replay changelog for the pulse-timing change. With replay 0.3.4 or later already installed, this timing correction is already present. | Pulse duration and separation describe the pulse actually built, including the timing reported on b = 0 rows. The shell grouping and order are preserved. | Keep the old stack to reproduce signals that used the nominal timings for built pulses. For a scalar-timing calculation with explicitly nominal timings, use `acquisition_scheme_from_bvalues`. |
| Evaluate a scheme with NaN timings on b = 0 rows, as produced by dmipy-replay 0.3.2 | A NaN-contaminated forward now returns its physical b = 0 signal (attenuation 1 for the diffusion term) for the temporal zeppelin, C4, Kärger and NEXI, in NumPy and JAX and in mixtures. The nonzero-b calculation is preserved. | A measurement with no diffusion weighting needs no diffusion time. | No way back, keep 3.1.0 and the reader that supplied NaN timings to reproduce the old behavior. |
| Fit a thin cylinder plus ball with the default `brute2fine` solver | On 128 measurements (delta 2.5 ms, Delta 10–80 ms in 8 steps, gradient strength 0–1.2 T/m in 16 steps, gradient across the cylinder axis), a noise-free signal of a 2.0 µm cylinder with fraction 0.65 and ball diffusivity 0.35 × 10⁻⁹ m²/s fitted 0.01 µm before and 2.0000 µm now; true diameters of 1.0, 1.4, 2.6 and 3.0 µm moved the same way, while 4.0 µm and above were already recovered and are unchanged. A fit that still ends on a bound now warns once per fit, naming the parameter and the voxel count. | The signal holds the diameter: the residual at the old 0.01 µm answer was 6.4 × 10⁻⁶ mean squared, not zero, and the refinement from the next grid diameter reaches 2.0000 µm. Near zero diameter the signal barely changes with the diameter, so the coarse grid ranked that flat region first and the single refinement stopped at the bound; the solver now also refines from the best grid point of the next untried slice of the most-discriminated parameter while the best answer lies on a bound -- one start per slice of the coarse grid, best slice first, at most `Ns` starts in all -- and keeps the lower residual; a fit whose first refinement ends inside its range is unchanged. | No way back, keep 3.1.0. A complete initial guess (`set_initial_guess_parameter` for every parameter) still refines from that guess alone. |

For diffusion shells, the requested orders are 2, 4, 6, 8, 10, 12 and 14, with
6, 15, 28, 45, 66, 91 and 120 terms, respectively. In s/mm², the first six
orders have exclusive upper limits of 202.020202, 707.070707, 1212.12121,
2525.25253, 3131.31313 and 5353.53535, respectively. At each limit the
requested order increases, with order 14 used as the request from 5353.53535
s/mm² onward. The b0 measurements are averaged directly.

Recompute measured shell means for shells flagged by the reduced-order warning,
including any undersampled shells with well-spread directions. Rerun
spherical-mean fits and isotropic tissue-response estimates that used those
shells.

### Added

- Replay a phantom with an orientation distribution using `ModelSubstrate` for sticks, zeppelins, temporal zeppelins with PGSE timings and Gaussian-phase cylinders. It reports the highest angular polynomial degree needed for a bounded signal error, including for tensor-valued encoding. Compartments independent of orientation use degree zero. The short-pulse, long-time cylinder, the Callaghan cylinder away from resonances, and the matrix-method cylinder where the sign of the echo can be verified also supply bounds. Point poses and the dmipy-replay 0.3.4 interface remain supported.
- Set `sh_tolerance` on `SD1WatsonDistributed` to bound the absolute attenuation error from truncating the spherical harmonic expansion (default `1e-4`). It selects the first order from 8, 12, …, 40 that meets the tolerance for every measurement. Use `signal_lm(scheme, l_max=...)` to request the coefficients through a particular order. A kernel that cannot set its order or supply the integrated squared signal, and the Bingham path, keep their fixed order.
- Inspect `MonteCarloReplay.last_estimator` and `last_estimator_reason` to see how a pack was averaged, including when dmipy-replay 0.3.4 provides a plain walker mean. For an eligible cylinder with declared axial diffusivity the reader can average over its axis separately, or average over rotations about that axis for a precisely transverse gradient.
- Tabulate a slow compartment on one acquisition to speed up repeated NumPy fits. The fit reports the largest interpolation error measured between nodes.

### Fixed

- Fit with the default `brute2fine` solver from up to `Ns` points of the coarse grid -- one start per slice of the most-discriminated parameter, best slice first -- refining from the next untried slice while the best answer so far lies on a bound of an optimized scalar parameter, and keep the lowest residual, and warn once per fit, naming the parameter and the number of voxels, when a fitted parameter ends on a bound of its range. On a coarse grid the single best point can sit in a flat region of the objective -- near zero cylinder diameter the signal barely changes with the diameter -- where the refinement stops at the bound without moving; a noise-free cylinder-plus-ball fit now recovers the diameters that previously returned the bound. See "Numbers that change without an error".
- Evaluate Gaussian-phase cylinders on gradients that begin at rest. The rotation check uses a nonzero sample as its reference direction.
- Read the manifest and lazily loaded packs of a replay family from the same Hub commit, so updating a branch during a fit cannot mix revisions.

### Internal

- Fourteen timing tests now use the acquisition's stated timings. The frozen exchange-fit reference still uses a waveform-free scheme with its original timings.
- Updated the parity records for the built-pulse timings and Watson and cylinder signals, checked against independent orientation averages and gradient integrals for the changed waveform cases.
- The citation audit reads simulator constants through the public resolver.
- Wheels contain the library and runtime data. The test suite and fixtures are available from the source checkout.

## 3.1.0 - 2026-12-07

In plain words: dmipy-fit can now fit water exchange between compartments the way the published permeability analyses do. Three things that were on main but not released come out together: the NEXI model with exchange (`X1NEXI`), filter-exchange imaging (`FEXIApparentExchange`, the apparent exchange rate from a FEXI acquisition), and two solvers for exchange fits, a multi-start SciPy least-squares fit and a batched Levenberg-Marquardt fit, each keeping the best of a fixed set of starts. The JAX forward models now handle fixed volume fractions and chained parameter links. dmipy-fit 3.1.0 accepts dmipy-replay 0.3 (the bound is now `>=0.2,<0.4`).

The details, newest first:

- **Restricted-diffusion signals move by up to 4.4e-3 (absolute) with dmipy-replay 0.3.** The pulsed-gradient q-value that
  dmipy-replay 0.3 states is now the area of the built first lobe, while its delta, Delta and b stay as declared. For a
  12 ms pulse sampled at the reader's step, q falls by 0.53 % (21379 -> 21267 m^-1 in the parity inputs). The
  cylinder, sphere and plane forwards at pgse/pgse2 (C2, C3, CC2, CC3, P2, P3, S2, S3, the C4/S4 trapezoid
  ogse, and every composite built on them) therefore differ from 3.0.0's by up to 4.4e-3 in the signal. dmipy-fit's
  own code is unchanged here: its parity record is re-baselined for these 134 outputs under the 3.1.0 stack, with the
  stack named in the record. A later dmipy-replay release states every pulse scalar from the built waveform, so that
  q, delta, Delta and b agree again.

- **Reading packs you built yourself: `allow_uncertified`.** dmipy-replay 0.3 refuses a replay pack that states no
  certified fidelity. `load_replay_family`, the Monte-Carlo replay compartments (`C6MonteCarloReplayCylinder`,
  `S6MonteCarloReplaySphere`, `P6MonteCarloReplayPlane`, `MonteCarloReplay`) and the new `mc_replay.read_rpk` take
  `allow_uncertified=False`. The default stays strict: a published, certified pack reads as before and an uncertified
  one is refused with the reader's own message. Pass `True` only for a pack you built yourself (for example with
  dmipy-sim), which states no certificate.

- **Requires** dmipy-replay >= 0.3.1, dmipy-sim >= 3.0.1 and dmipy-analytic >= 3.1 (the filter-exchange form
  `dmipy_analytic.exchange.fexi_signal` is new in dmipy-analytic 3.1).

- **Multi-start exchange fits, SciPy and batched Levenberg-Marquardt.** Two solvers that fit a model voxel by voxel
  from a start set and keep the start of least sum of squares, on the model's own forward signal, honouring fixed
  and linked parameters (fixed volume fractions included, where `solver="brute2fine"` refuses):
  - `dmipy_fit.optimizers.multistart_least_squares.multistart_least_squares(model, scheme, data, starts=None,
    n_random=6, seed=0, extra_starts=None)`: SciPy `least_squares` (bounded, `x_scale="jac"`) from every start.
  - `dmipy_fit.jax.levenberg_marquardt.levenberg_marquardt_fit(...)`, same arguments plus `iterations=400`: a
    projected Levenberg-Marquardt (Levenberg 1944, Marquardt 1963) vectorised over starts and voxels with
    `jax.vmap`, in float64, on the model's JAX forward (`build_mc_forward_fn`, or `build_mc_sm_forward_fn` for a
    spherical-mean model); its pieces (`projected_levenberg_marquardt`, `best_of_starts`, `run_chunked`) are public
    for a residual of one's own.
  - `exchange_starts(model)`: the deterministic start set of an `X0GeneralizedKarger` or `X1NEXI` model (six
    log-spaced exchange rates 0.3-150 s^-1 by exchanging fraction 0.2 and 0.5; extracellular diffusivity 0.8 um^2/ms;
    a `*_fraction` parameter 0.05; the rest mid-range); `free_parameters(model)`; both results are a `MultiStartFit`.
  - Tests: recovery on the models' own signals (two-site Karger + non-exchanging Ball over diffusion times;
    spherical-mean X1NEXI + Stick and Karger(Stick, Zeppelin) + Stick; FEXI AXR), and equivalence with fits frozen
    from an independent reference implementation (not distributed;
    `dmipy_fit/optimizers/tests/fixtures/exchange_fit_reference.json`): sums of squares equal to ~1e-14, parameters
    to ~2e-7 of their range.
- **JAX forwards: fixed volume fractions, chained links, the Karger spherical mean.** `build_mc_forward_fn` and
  `build_mc_sm_forward_fn` failed on a model with a fixed volume fraction (`ValueError: None is not in list`) and
  dropped a parameter defined by a chained link (a parameter equal to one that is itself a fraction of a third).
  Both are now resolved in the NumPy model's order (`_build_chained_resolver`); models that worked before take the
  same path as before. `X0GeneralizedKarger` gains a JAX spherical mean (C1Stick with G2Zeppelin: the 32-node
  Gauss-Legendre average of the NumPy model's rotational harmonics; G1Ball with G1Ball). Each agrees with
  `simulate_signal` to 1e-12.

- **Reference catalogue, batch 3** (seven entries audited in `docs/catalog_audit.md`).
  - `sandix()` now cites Olesen et al. 2022 and exchanges neurites with extracellular water, leaving soma
    non-exchanging. It is a spherical-mean sphere + exchanging Stick/Ball + immobile Dot model, with soma D0=2e-9
    m^2/s (was 1.58e-9), free neurite diffusivity (was fixed 1.7e-9), and no orientation. Fractions 0/1/2 now mean
    soma/pair/immobile; `X1NEXI_1_f` is the neurite fraction within the pair. Old nested sphere/ball, kappa and
    stick-orientation names are removed without aliases. `X1NEXI_1_t_ex` is seconds, 1/(r_n+r_e), with bounds
    0.001-0.5 s (old soma-efflux kappa bounds: 0.1-200 s^-1; these are not equivalent). Fitted fractions and
    exchange values from the old topology have no direct counterpart. Finite-pulse exchange still uses the effective-time narrow-pulse approximation, covered
    by strict xfail G4-finite-pulse; the factory does not claim the full finite-pulse SANDIX equation.
  - `exchange_impulsed()` fixes Din to 1.56e-9 m^2/s, as in Shi 2025 Sec. 2.2 (was 1.58e-9). At d=14 um,
    f=0.55, zero exchange, delta/Delta=12/74 ms and b=0.25-1.8 ms/um^2, total signal changes by up to 3.88e-4
    of S0; recovered diameter/fraction can consequently shift. The parity midpoint moves by 1.60e-4. The factory
    still lacks Shi's two-mode intracellular diffusion, edge-enhancement correction, T=Delta+delta propagation
    and high-frequency extracellular slope; strict xfail G5-EXCHANGE retains the published PGSE equations.
    Its kappa is not the paper's corrected molecular exchange rate. No EXCHANGE clinical-validation claim remains.
  - `mte_sandi()` uses the direction-averaged SANDI base: no `OccupancyGatedModel_2_mu`, free
    `OccupancyGatedModel_2_lambda_par` (was fixed at 1.7e-9), soma D=3e-9 m^2/s (was 1.58e-9). Fits can now
    estimate neurite diffusivity and cannot fit an irrelevant fibre orientation. At 12 um and b=6 ms/um^2,
    delta/Delta=6/20 ms, the unweighted soma attenuation changes from 0.197 to 0.274 (F2); its contribution is
    further scaled by f_soma^0 exp(-TE/T2_soma). Fractions remain TE=0 signal fractions. The correct abstract
    authors are Gong, Tax, Mancini, Jones, Zhang and Palombo (#0766, 2023). This is a joint forward model of
    its relaxation law, not its staged estimator.
  - JAX spherical means gain Dot and compartments gated by one TransverseRelaxation factor, including the
    weighted b0 relaxation sum. Forcing b0=1 would mis-estimate T2 and TE=0 fractions; the new path agrees with
    NumPy including b0. Existing diffusion-only spherical means are unchanged. Unsupported factor combinations
    raise explicitly. No new compartment class was introduced.
  - Descriptions only (signals/fitted values unchanged): G2 specifies the efflux convention and source-access
    limit; H1 describes its perpendicular log-time asymptote and fixed CSF Ball, not longitudinal 1/sqrt(t) or
    the full Standard Model. No source was found defining H1's exact composition or I1's generic multi-TE
    Stick/Ball composition; both are retained. I2 keeps C1's documented signal-averaged
    extracellular formulation (strict xfail I2-EA), and states joint-fitting versus Gong's staged algorithm.
  - Parity entries were changed only with `harness.py rebaseline --only`: SANDIX's two old JAX full-forward
    entries are removed, eight spherical-mean forwards are added (SANDIX and MTE-SANDI, shell/measurement,
    float32/64), and the SANDIX NumPy and three EXCHANGE entries are rewritten. End-to-end recovery of the
    changed factories was not tested; forward equations, inventories and JAX/NumPy agreement were checked.

- **Reference catalogue: `two_fascicle_noddi()` and `noddida_mte()` removed.** Neither composition has a published
  source (Behrens 2007 is a ball-and-sticks paper; no paper defines NODDIDA with a T2 per compartment). Build either
  from the compartments if needed; there is no alias. The parity record loses only the three `ref.two_fascicle_noddi`
  cases; every other key is unchanged.

- **Reference catalogue, batch 2: the obvious mistakes fixed** (audit in `docs/catalog_audit.md`, "Batch 2"; documented
  design choices stay).
  - `active_ax()` is the minimal model of white matter diffusion: the Callaghan cylinder and the Zeppelin share one
    orientation and one parallel diffusivity, and the Zeppelin's perpendicular diffusivity is the tortuosity
    D_par v_ec / (v_ic + v_ec). Parameters `G2Zeppelin_1_mu`, `G2Zeppelin_1_lambda_par` and
    `G2Zeppelin_1_lambda_perp` are gone (two free scalars and one orientation fewer). At the parity harness's
    midpoint parameters the signal moves by up to 9.0e-2 of S0 (25 % relative); a fit that used the free Zeppelin
    returned a hindered tensor unrelated to the axon direction and its own diffusivities.
  - `sandi()` is the direction-averaged model of Palombo et al. 2020, Eq. 10: a spherical-mean model (no
    `C1Stick_1_mu`), with the soma diffusivity fixed at the free-water value 3e-9 m^2/s (was 1.58e-9) and the neurite
    diffusivity `C1Stick_1_lambda_par` free (was fixed at 1.7e-9; five free scalars). At soma diameter 8-16 um and
    b = 0.5-6 ms/um^2 the soma signal moves by up to 0.12 of S0 (0.59 to 0.71 at 8 um, b = 6) from the diffusivity
    alone. The spherical-mean JAX forward gains the Gaussian-phase sphere, so `solver="jax"` still works; the parity
    record's `ref.sandi` JAX cases move to `sm_forward/sandi`.
  - `noddida_mte()` is `noddida()` with a T2 per compartment (stick, zeppelin): the Ball and its diffusivity and T2 are
    gone, the model is Watson-dispersed (`odi`), the diffusivities are free in [0, 4] um^2/ms, and there is no
    tortuosity or equality link. Fitted values of the former aligned Stick + Zeppelin + Ball model have no
    counterpart. No paper defines the combination; the docstring says so.
  - Docstrings only: `two_fascicle_noddi()` is not defined by Behrens 2007 (a ball-and-sticks paper); `axcaliber()`'s
    and `DD1Gamma`'s Gamma is on the radius (the mean diameter is 2 alpha beta), as in Assaf 2008 Eq. 5, not on the
    diameter as the docstring said; `charmed()`, `verdict()` and `impulsed()` state what could and could not be
    verified.
  - Parity harness: `rebaseline --only` also drops a matching recorded case that is no longer registered.

- **Reference catalogue, batch 1: the obvious mistakes fixed** (audit in `docs/catalog_audit.md`; documented design
  choices stay).
  - `ball_and_stick()` has one diffusivity shared by stick and ball (Behrens 2003 Eqs. 12-13): the parameter
    `G1Ball_1_lambda_iso` is gone and `C1Stick_1_lambda_par` is d. Fits had two free diffusivities; the ball can no
    longer be slower or faster than the stick.
  - `noddida()` is NODDIDA (Jelescu, Veraart, Fieremans & Novikov 2016, Eqs. 2-5): a Watson-dispersed Stick + Zeppelin
    with free D_a, D_e,par and D_e,perp in [0, 4] um^2/ms, no tortuosity link, no Ball. Its parameter names, count and
    meaning change (`SD1WatsonDistributed_1_*`, plus `odi` and `mu`); fitted values of the former aligned
    Stick + Zeppelin + Ball model have no counterpart (no dispersion, no CSF fraction, tied diffusivities).
  - `bingham_noddi()`: kappa is bounded by 64 (Tariq 2016), the odi lower bound is 0.00994 instead of 0.02.
    Voxels of coherent tissue (kappa between 31.8 and 64) can now fit; elsewhere the signal is unchanged.
  - Docstrings only: `stick_tortuous_zeppelin()` is the dispersion-free, tortuosity-constrained special case of the
    Standard Model, not the Standard Model; `free_water_elimination()` states that its tissue is a Zeppelin, not the
    full tensor of Pasternak 2009 (no full-tensor Gaussian compartment exists in the package); `noddi()`,
    `bingham_noddi()` and `noddida()` state that their dispersed extracellular signal is the ODF average of zeppelin
    signals, which differs from the exponential of the averaged tensor (Zhang 2012 Eq. 4) by 4.5e-3 to 7.3e-3 of S0
    (NODDI), 7.3e-3 to 7.4e-3 (Bingham-NODDI) and 6.0e-3 to 9.8e-3 (NODDIDA) in the tested cases. No fitted value of
    `noddi()` changes.
  - Citations: Le Bihan 1988 is Radiology 168; Kaden, Kelm, Carson, Does & Alexander 2016; NODDIDA is Jelescu,
    Veraart, Fieremans & Novikov, NMR Biomed 29 (2016).
  - Parity record: re-baselined with `rebaseline --only`: `ref.bingham_noddi` (pgse, legacy; the default parameter
    vector moves with the new odi lower bound; max abs 2.9e-4 NumPy, 3.9e-4 JAX) and `ref.noddida` (pgse; a different
    model; max abs 2.7e-1 NumPy, 2.2e-1 JAX). `ref.ball_and_stick` keys are unchanged.

- **Parity harness: `rebaseline --only KEY...` and `rename-case OLD NEW`.** `rebaseline PREFIX...` refused whenever any
  unnamed key differed, which on a machine with another Python, NumPy or JAX than the record's is dozens of keys of
  environment drift. `rebaseline --only` takes case ids or `fnmatch` patterns (each must match a registered case),
  evaluates and rewrites only those, ignores the drift of every other key, leaves the manifest's `environment` block
  as it was and records the written keys under the environment they were written in (`rewrites`). `rename-case`
  renames a case's keys in the manifest and the `.npz` files, array bytes untouched, and verifies each digest under
  the new name. No effect on any model or recorded value.

- **`T1_tortuosity` normalises both fractions (wrong lambda_perp with a third compartment).** Called with two
  explicit fractions, the link divided the intra fraction by `vf_intra + vf_extra` but used the raw extra fraction, so
  whenever the two did not sum to one it returned the wrong perpendicular diffusivity; it now uses the intra fraction of
  the intra+extra bundle, `vf_intra / (vf_intra + vf_extra)` (Szafer et al. 1995), with the S0 weighting unchanged.
  Affected: the NumPy path of any model with a compartment besides the linked intra and extra pair, i.e. `noddida()`
  and `noddida_mte()` (their Ball takes part of the volume); at fractions (0.4, 0.35, 0.25) `noddida()` set
  lambda_perp = 0.396 D_a instead of 0.467 D_a (18 % low), moving the signal by up to 2e-2. Two-compartment models
  (`stick_tortuous_zeppelin()`, `charmed()`, `mcsmt()`, `wmti()`, NODDI) have fractions that sum to one and are
  unchanged; the JAX forward already computed the correct value, so the two paths now agree. The unit test compared
  values of order 1e-9 at 7 decimals and could not fail; it now uses a relative tolerance, fractions summing below one,
  and unequal S0 responses.

- **`reference_models.stick_zeppelin_karger()` removed.** The reference factory holds published models only, each
  faithful to its paper. This one was the former `nexi()`: an orientation-resolved Stick plus a tortuous Zeppelin with
  a one-way Karger rate. No paper defines that composition (Karger et al. 1988 covers the exchange equation, not
  the pairing), so it leaves the factory, with no alias. Tests of the generic Karger machinery build
  `X0GeneralizedKarger(C1Stick(), G2Zeppelin(), parameter_links=[...])` themselves; the parity case is now
  `karger.stick_zeppelin_tortuous`, a rename with the recorded values and hashes unchanged.

- **Published NEXI.** `reference_models.nexi()` is a fittable spherical-mean Stick + isotropic Ball with Karger
  exchange (Jelescu et al. 2022, Eqs. 3--6), with free f, Di, De and t_ex in seconds, no orientation or tortuosity,
  and a JAX twin. The PGSE effective-time
  approximation and compartment-signal floor are unchanged.

- **`brute2fine` local stage runs to convergence.** `Brute2FineOptimizer` refines the coarse stage's best grid point
  with L-BFGS-B on the objective divided by its value there, with both stopping thresholds at the double-precision
  epsilon. L-BFGS-B's thresholds are absolute for an objective below one, so on the mean squared residual of a signal
  attenuation (order 1e-3) with an exchange rate in s^-1 the refinement stopped at the first iterate: a Stick + Zeppelin Karger composition on a
  multi-Delta PGSE protocol returned the nearest grid rate (kappa 50 for a true 20) instead of the global minimum.

- **Filter-exchange imaging.** `AcquisitionScheme.from_fexi` (dmipy-replay's `fexi_protocol`: filter off/on x mixing
  times x detection b-values, one sequence per mixing time); `signal_models.filter_exchange.FEXIApparentExchange`, the
  AXR analysis (`ADC_eq`, `sigma`, `AXR`, one unweighted signal per series, the series eliminated in closed form) whose
  equation is `dmipy_analytic.exchange.fexi_signal`, every row's filter and detection b-value and mixing time read off
  the sequences (`fexi_measurements`). The Kärger models (`X0GeneralizedKarger`, `fexi`) evaluate a FEXI
  sequence by the generalised Kärger equation along its own effective gradient
  (`dmipy_analytic.exchange.karger_waveform`), each pool's diffusivity along the row's direction; a scheme mixing FEXI
  sequences with others is refused. On the two-site signal the AXR fit converges to `k_12 + k_21` at first order in the
  detection b.

## 3.0.0 - 2026-11-02

dmipy-fit fits multi-compartment diffusion-MRI models to data, voxel by voxel, and returns interpretable
microstructure maps. It is the analytical inverse of the dmipy ecosystem: the equations are
[dmipy-analytic](https://github.com/dmrai-lab/dmipy-analytic)'s, the signal side
[dmipy-replay](https://github.com/dmrai-lab/dmipy-replay), the forward engine
[dmipy-sim](https://github.com/dmrai-lab/dmipy-sim).

- **Models.** Sticks, cylinders, spheres, planes, Gaussian compartments and tissue responses, with Watson and Bingham
  dispersion and gamma diameter distributions.
- **The equations are dmipy-analytic's.** The signal models keep their parameters, ranges, orientation handling and
  composition and call dmipy-analytic's forms (`gaussian`, `restricted`, `exchange`, `relaxation`, `orientation`,
  `harmonics`, `constants`); the JAX optimisers call its twins. No equation is left in dmipy-fit, and no re-export stands in for one.
- **Restricted diffusion for any waveform.** The exact matrix-method compartments `P5PlaneMatrixMethod`,
  `C5CylinderMatrixMethod` and `S5SphereMatrixMethod` (the Callaghan 1997 / Grebenkov 2007 multiple-correlation-function
  solution) are exact for an arbitrary gradient waveform (PGSE, OGSE, fixed direction) up to eigenmode truncation; the
  eigenmode solver is dmipy-analytic's (`dmipy_analytic.restricted.matrix_method`), once. The Gaussian-phase compartments
  `P4PlaneGaussianPhaseApproximation` (the finite-pulse approximation for a 1-D slab, Balinov et al. 1993), `C4`
  (Van Gelderen) and `S4` (Murday-Cotts) are their approximations where the Gaussian-phase assumption holds, and depart
  at high b and short pulses. `use_jax=True` on `C5`/`S5`/`P5` evaluates a differentiable `jax.lax.scan` Strang
  propagator, so gradients flow with respect to diameter, orientation and diffusivity and a whole slice fits with
  `solver="jax"` (it needs the `jax` extra and a stored waveform; a scalar-timing scheme falls back to NumPy).
- **Relaxation.** T2, T1 (PGSTE mixing time) and surface relaxivity are occupancy-gated factors that attach to any
  compartment.
- **Replay compartments.** `C6MonteCarloReplayCylinder`, `S6MonteCarloReplaySphere` and `P6MonteCarloReplayPlane` are
  the generalized pore: the signal is the replay of a stored Monte-Carlo walk (a replay pack from
  [SubstrateCommons](https://huggingface.co/SubstrateCommons)), exact to the walk's floor for any gradient waveform,
  with the fit parameters of the analytic cylinders and spheres (`mu`, `diameter`; `diameter` interpolates across the
  family's packs). `MonteCarloReplay(pack)` poses any one pack as a compartment by the lab direction of its axis. A pack
  is its walk as bands on one basis (continuous sines over each storage window); the acquisition is compiled onto the
  bands once, with dmipy-replay's kernel, so each replay is a single matmul. A pack written on a save grid or by an older
  producer is refused by name: re-walk it. Surface relaxivity is exact, not an `exp(-TE rho S/V)` tag-on: a
  `surface_relaxivity` factor activates the pack's boundary-local-time replay knob, optionally gated by a transverse
  gate on the acquisition's own grid.
- **Signal look-up form.** For single-diffusion-encoding PGSE at fixed timing, `build_pgse_kernel` lowers a replay family
  once to a KB-scale kernel of `E(diameter, b, cos_theta[, rho])` (`ReplayKernel`), and fitting interpolates it per
  measurement. It is a fit accelerator, interpolation-grade (the signed signal is interpolated so that diffraction zeros
  do not inflate); the replay compartments stay exact, and other waveforms use them.
- **Fixes.** The capped cylinders (`CC2`, `CC3`) attenuate along the axis alike for a gradient and its reverse: the
  signed projection of the wave-vector reaches the forms, which are even in it, where a gradient against the axis read the
  cross-section's attenuation alone. The JAX forward of the Stick + Zeppelin Karger composition reads the parameters the model exposes (it raised a
  `KeyError`), and a pair the closed form is not wired for is refused by name. `S3` and `S4` sum over dmipy-analytic's shared
  Neumann roots, with no private copy of a root left (their values move by at most 2e-10).
- **Deleted.** `white_matter.surface.b_hat_ea_short`, whose exponent was not dimensionless and which nothing called, and
  with it the module `white_matter.surface`, which held nothing else.
- **Fitting on the device.** `solver="jax"` fits a whole slice on the GPU; batched DTI, Tournier 2007 CSD and
  multi-shell multi-tissue CSD run on JAX or PyTorch. The JAX spherical mean of the zeppelin covers the full range of its
  diffusivities, prolate, spherical and oblate tensors alike (the oblate average is dmipy-analytic's Gauss-Legendre twin).
  dipy is not a runtime dependency (the `oracle` extra only).
- **Acquisition.** `AcquisitionScheme` reads a `ScannerSequence` (dmipy-replay's acquisition object, built by the
  `pgse`, `pgste`, `ogse`, `cpmg`, `ste` and `pte` builders) or a `Protocol` of them.
- **Pairs with** dmipy-analytic `>=3,<4` (`[special]`, and `[jax]` in the `jax` and `jax-gpu` extras), dmipy-sim `>=3,<4` and
  dmipy-replay `>=0.2,<0.3`. Python >= 3.10, NumPy >= 2.0, SciPy >= 1.11;
  extras `jax`, `jax-gpu`, `torch`, `speed`, `data`, `hub`, `viz`, `legacy`, `oracle` and `all`.
- **Licence** AGPL-3.0-only or commercial.

## 2.3.0

**Relaxation–exchange on GPU, b-tensor encoding for restricted models, and a full-spectrum
compatibility test.** Relaxation and surface relaxivity are now consistently opt-in
`OccupancyGatedModel` factors across the whole model zoo, and a registry-driven stress test
exercises every compartment × scheme × framework × wrapper combination.

### Added
- **Coupled compartment-wise T2/T1 relaxation–exchange** in `X0GeneralizedKarger` on the JAX
  backend — a dimension-agnostic (N-pool-ready) matrix-exponential SE/STE propagator; relaxation is
  supplied per compartment via `OccupancyGatedModel`. Fast scalar path retained for the
  no-relaxation case; finite-RF combinations are refused rather than silently approximated.
- **Gaussian-phase models on multidimensional b-tensor encoding** — `S4SphereGaussianPhaseApproximation`
  (per-Cartesian-component GPA, validated to the analytic PGSE colinear limit) and
  `C4CylinderGaussianPhaseApproximation` (existing gamma_lm path, unblocked) now evaluate STE/PTE and
  arbitrary waveforms on both the NumPy and JAX engines.
- **Gamma-averaged sphere surface relaxivity** `IntraSphereSurfaceRelaxivity` (+ `white_matter.surface.b_hat_sphere`),
  the sphere sibling of `IntraPoreSurfaceRelaxivity`.
- **Geometry-aware `SurfaceRelaxivity`** — S/V follows the base compartment (sphere 6/d, cylinder 4/d,
  plane 2/d), auto-bound via `OccupancyGatedModel`; `exterior_surface_to_volume` now takes a required
  `geometry`.
- **Robust multi-modal scheme concatenation** — `AcquisitionScheme.concatenate` resamples every
  waveform onto a common `dt`, so PGSE + PGSTE + OGSE + b-tensor STE/PTE combine without corrupting
  the b-tensor blocks.
- **Fittable capped-cylinder `length`**; `tau` on the spherical-mean scheme; full-spectrum
  initialization + nesting stress tests (`core/tests/test_full_spectrum_*`).

### Fixed
- Spherical-mean crashes for isotropic restricted models: `S4`/`S3` (missing `shell_delta`/`tau`) and
  `DD1Gamma`/`DD2Poisson` around a sphere/dot (`mu_param`); latent `shell_delta` reach in `C4`.
- `CC3CappedCylinderCallaghanApproximation` construction (stale `n_roots` kwarg); zero-parameter models
  (e.g. a lone `S1Dot`) now simulate.
- `AcquisitionScheme.btensor()` uses the exact analytic rank-1 b for colinear PGSE/PGSTE (removes an
  O(1/n_t) quadrature error that mis-scaled anisotropic Gaussian models).

### Changed (breaking)
- **Relaxation/relaxivity are opt-in factors only.** `surface_relaxivity` (and `T2`/`T1`) are no longer
  baked into bare compartments (`S2/S3/S4`, `C2/C3/C4`) or `X0GeneralizedKarger`; add them via
  `OccupancyGatedModel([... , TransverseRelaxation()/SurfaceRelaxivity()])`.
- `_S3SphereCallaghanApproximation` → **`S3SphereCallaghanApproximation`** (underscore dropped).
- `DD2Poisson` mean-diameter parameter renamed `mu` → **`mean_diameter`** (avoids colliding with the
  fibre orientation, so Poisson distributions work on anisotropic compartments).
- `SurfaceRelaxivity` with neither a base `diameter` nor an explicit `surface_to_volume` now raises
  (was a silent no-op).

## 2.2.0

**Compartment-wise T1 (gated longitudinal relaxation) + PGSTE** — the analytical, occupancy-gated
sibling of `TransverseRelaxation`, coordinated with dmipy-sim 2.2.0.

### Added
- **`LongitudinalRelaxation`** factor (`signal_models/attenuation.py`, + pure-JAX builder) —
  `exp(−τ∥/T1)` with `τ∥ = scheme.TM`, and the identity on a plain spin echo (no TM). During a
  stimulated-echo mixing time the magnetisation is stored along the field, so T2 and surface
  relaxivity gate off and only T1 acts. T1 range 1e-2…10 s.
- **`AcquisitionScheme.from_pgste`** — stimulated-echo scheme constructor (`Δ = δ + TM`, transverse
  `TE` default `2·δ`, hard pulses only); the spherical-mean scheme carries per-shell `TM` so the
  factor flows through like `TE` does for the transverse factors.
- **Per-compartment T1** in `white_matter/composition.py` (`OccupancyGatedModel_<n>_T1`).

Magnetisation is treated as fully transverse on a spin echo (ideal instantaneous pulses); the fit
path applies no constant stimulated-echo amplitude (degenerate with `S0`).

## 2.1.0

Coordinated release alongside dmipy-sim 2.1.0 (mesh substrates). Fit-side changes are model
corrections and agent ergonomics.

### Fixed
- **`_S3SphereCallaghanApproximation`** — corrected sphere Neumann roots and the finite-time
  short-gradient-pulse (SGP) series.
- **Multi-TE models** — expose per-compartment T2 in the `mte_*` models; dropped the redundant
  `X2NEXIModel`.

### Added
- **Agent guide** (`CLAUDE.md`) — how to drive the analytical inverse engine efficiently.

## 2.0.0

First coordinated public release of the dmrai ecosystem: dmipy-fit, dmipy-sim, and the
`dmipy` umbrella version in lockstep (shipped as `2.0.0`; tag `v2.0.0`).

Public-release overhaul focused on the white-matter physics and real-data ergonomics.

### Added
- **Bundled HCP 3T/7T example slice.** A matched coronal slice of HCP subject 191841 at
  both field strengths, loadable in one line:
  `dmipy_fit.data.saved_data.hcp_191841_coronal_slice(field="3T"|"7T")`. The returned scheme
  carries per-measurement `TE`, `b0_direction` and `B0_magnitude`, ready for the relaxation /
  susceptibility factors. Includes brain masks and T1w underlays. See the HCP acknowledgement
  in `dmipy_fit/data/hcp_191841/NOTICE`.
- **Cached Monte Carlo reference arrays** (`dmipy_fit.data.saved_data.mc_reference(...)`) for
  surface relaxivity, the `sin⁴θ` susceptibility law and the cross-term, so the parity figures
  reproduce with no simulation (GPU-generated from dmipy-sim, shipped as cached arrays).
- **Sequence-agnostic forward modelling**: tutorial `01.3` showing `AcquisitionScheme`
  factories (`from_pgse/pgste/gre/cpmg/ogse/waveform/btensor_*`) composed into one scheme
  with `+`, one forward model over mixed sequence families, and the EPG lowering — the same
  scheme object drives both dmipy-fit and dmipy-sim.
- **Susceptibility-aware CPMG / myelin water fraction** (`dmipy_fit.white_matter.cpmg`):
  inject a diffusion FOD into a multi-echo $T_2$ fit to remove the orientation-dependent
  ($\sin^4\theta$) extra-axonal susceptibility bias in MWF; Monte Carlo ground truth
  `dmipy_sim...UnifiedWhiteMatterModel.simulate_cpmg_susceptibility`. Tutorial `08.6`.
- **New tutorial sections**:
  - `08_white_matter_pathways/` — occupancy-gated models, the unified white-matter model,
    surface relaxivity, the susceptibility `sin⁴θ`/B0² law, the diffusion×susceptibility
    cross-term, and susceptibility-aware MWF.
  - `09_real_data_3T_7T/` — a tour of the bundled slices and susceptibility-aware fitting in
    vivo (the cross-field test).
  - `10_reproductions/` — reproducing the Monte Carlo parity figures from the cached arrays.
- **Documentation site.** Jupyter Book config (`_config.yml`, `_toc.yml`) deployed to GitHub
  Pages by `.github/workflows/docs.yml`; lightweight notebooks are re-executed in CI (nbmake).

### Changed
- README overhauled around the coherence-pathway signal model (six physical effects) with a
  10-line quick-start on the bundled slice and a hero figure.
- `pyproject.toml` now ships `data/hcp_191841/*` and `data/mc_reference/*`.
- Slimmed the bundled data to real in-vivo examples only. Removed the cat spinal-cord
  histology (`tanguy_cat_spinal_cord`), the ISBI-2015 and de Santis challenge data, and the
  **Camino synthetic signals** (+ the Monte-Carlo equivalence test) — dmipy-sim is the
  toolbox's own, superior simulator. Dropped the b=10000 shell from the MGH-1010 slice
  (27 → 14.5 MB; shells 0/1000/3000/5000 retained). Kept `sos_constraints` (CSD optimizer)
  and `gradient_tables` (scheme helpers). External datasets are documented in the README rather than bundled.

### Removed
- The broken `wu_minn_hcp_coronal_slice()` stub (it pointed at data that was never bundled and
  required AWS credentials). Replaced by `hcp_191841_coronal_slice`.

## 2.0.0

- GPU fitting via JAX, Rician noise model, b-tensor / free-waveform schemes, T2/T1 relaxation,
  Monte Carlo integration, lighter install. See the README.
