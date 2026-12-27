# Samples of the posterior: `model.sample`

`fit` returns one best answer per voxel. `model.sample` returns draws from the posterior of the same model,
`p(parameters | data) ∝ p(data | model(parameters), σ) · p(parameters)`, so that an interval, a correlation or a
bimodality can be read off the draws.

```python
from dmipy_fit.core.modeling_framework import MultiCompartmentModel
from dmipy_fit.signal_models.gaussian_models import G1Ball
from dmipy_fit.signal_models.cylinder_models import C1Stick
from dmipy_fit.posterior import Beta, LogNormal

model = MultiCompartmentModel([G1Ball(), C1Stick()])
post = model.sample(scheme, data, noise="rician", sigma=0.05,            # sigma = 1 / SNR0, in units of S0
                    priors={"G1Ball_1_lambda_iso": Beta(2, 3), "partial_volume_0/partial_volume_1": LogNormal(1.0, 0.5)},
                    n_samples=1000, burn_in=1000, thin=2, chains=2, seed=1)
post.samples["partial_volume_0"]          # (voxels..., chains, n_samples), the model's names and SI units
post.credible_interval("G1Ball_1_lambda_iso", 0.9)
post.rhat, post.ess, post.acceptance_rate, post.log_posterior
print(post.describe())                    # the priors, likelihood, sampler and seed in words
```

## What is the same as `fit`

The forward model is `model.simulate_signal` (SI units); the free, fixed, linked, equal and tortuous parameters are
read from the model, and the data are divided by the same `S0` (or the `S0` given). Nothing is re-implemented. A
parameter that `fit` leaves fixed or linked is not sampled and has no prior.

## Priors

Every prior is a density in the parameter's own SI units **cut to its range**
(`model.parameter_ranges × model.parameter_scales`), known up to a constant.

| Prior | Meaning |
|---|---|
| `Uniform()` (default), `Uniform(low, high)` | uniform over the range, or a narrower interval inside it |
| `Beta(a, b)` | Beta of `(x − lo) / (hi − lo)` |
| `LogNormal(median, sigma_log)` | `ln x` normal, `median` in SI units |
| `Gamma(shape, scale)` | gamma, `scale` in SI units |
| `Normal(mean, std)` | normal, cut to the range |
| `UniformSphere()` | the only prior of an orientation `mu`: uniform **on the sphere**, `sin θ dθ dφ`, not uniform in the angles |
| `Dirichlet(alpha)` under key `"fractions"` | the partial volumes; default `Dirichlet(1)` = **uniform measure on the simplex** (each fraction then has marginal Beta(1, N−1), not uniform) |
| a scalar prior under key `"partial_volume_i/partial_volume_j"` | a prior on the **ratio** `r = f_i / f_j`; the remaining directions are uniform on the simplex. The density of the fractions is `p(r)(1+r)²` with respect to Lebesgue measure on N−1 of them; `p(r) = (1+r)⁻²` gives the uniform simplex back |

A fraction cannot have a prior of its own: they are bound to sum to 1 (use `"fractions"` or a ratio). All partial
volumes must be free or all fixed.

## Likelihood and noise

`noise="rician"` is the exact Rician density, with `log I0(x)` written as `|x| + log(i0e(x))` so that nothing
overflows at high SNR (`I0` overflows a float64 above `x ≈ 700`; `x = rν/σ²` reaches 10⁶ at SNR 1000).
`noise="gaussian"` is the Gaussian density. `sigma` is a number (the noise standard deviation in units of `S0`, i.e.
`1/SNR0`) or a scalar prior, which is sampled with the parameters (`post.samples["sigma"]`, cut to `sigma_range`).
Like `fit`, `S0` is treated as known: the mean of the b = 0 measurements unless `S0=` is given.

## Sampler

Adaptive Metropolis (Haario, Saksman & Tamminen 2001), the proposal covariance learnt from the chains and its scale
tuned to the acceptance rate 0.234 (0.44 in one dimension; Roberts & Rosenthal 2009), **only during the burn-in**:
from its end the kernel is fixed, so the kept draws are a plain Markov chain with a stationary target. It needs no
tuning from the user, the chains are independent (each its own start and random numbers), which the R-hat needs, and
one model call per chain and step is all it costs. Every fifth iteration, for an orientation, is a flip `z → −z` of
its 3-vector (an involution, so valid): it lets a chain cross between the two antipodal modes of a stick or a
cylinder. The parameters are moved in unconstrained coordinates (a logit of the range for scalars; a Gaussian
3-vector for an orientation, whose direction is uniform on the sphere; a softmax for the fractions, with its Jacobian).

Convergence: split R-hat and the effective sample size per parameter and voxel (Gelman et al., *Bayesian Data
Analysis*, 3rd ed., 2013, ch. 11; Vehtari et al., Bayesian Analysis 16(2):667, 2021, doi 10.1214/20-BA1221; the initial
monotone sequence of Geyer 1992). Read R-hat above 1.01 as "not mixed"; an orientation's numbers are those of its
unit vector's components.

`seed` fixes the samples: voxel `i` uses the `i`-th child of `SeedSequence(seed)`, so a voxel's draws do not depend
on the other voxels. With `data=None` there is no likelihood and the samples follow the priors.

## Limits

- A free parameter that is neither a scalar nor an orientation (e.g. spherical-harmonic coefficients) is refused by
  name; fix it first. Tabulated compartments are not supported. The spherical-mean and SH frameworks have no `sample`.
- Multimodal posteriors other than the antipodal pair are not specifically handled: look at R-hat and the draws.
- The reported `log_posterior` is the log likelihood plus the log prior in the model's own measure, up to an
  additive constant.
