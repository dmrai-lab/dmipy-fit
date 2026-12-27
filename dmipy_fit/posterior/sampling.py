"""Samples of the posterior of a :class:`~dmipy_fit.core.modeling_framework.MultiCompartmentModel`.

``model.sample(scheme, data, ...)`` returns, per voxel, draws of every free parameter from
``p(parameters, sigma | data) ~ p(data | model(parameters), sigma) p(parameters) p(sigma)``, not one best answer.

What is sampled and how it is built
-----------------------------------
- **The model function** is the one ``fit`` uses: ``model.simulate_signal(scheme, vector)`` on the model's parameter
  vector, in SI units, with the parameters ``fit`` leaves free being sampled and the fixed, linked, equal, tortuous
  ones (``set_fixed_parameter``, ``set_equal_parameter``, ...) taken as the model defines them. There is no second
  forward model. Free parameters are scalars (priors on their ``parameter_ranges * parameter_scales``), orientations
  (``mu``) and the partial volumes; a free parameter of another cardinality is refused by name.
- **Data** are divided by ``S0`` exactly as ``fit`` normalises them (the mean of the b0 measurements, per TE for a
  multi-TE scheme; ``1`` when a T2 is fitted; the S0 of the tissue responses), or by the ``S0`` given. Like ``fit``,
  the sampler therefore treats this ``S0`` as known: for a noisy b0 give the true ``S0`` or accept that its error is
  not propagated.
- **Priors** (:mod:`dmipy_fit.posterior.priors`): per parameter, uniform over the range by default. The partial
  volumes are bound to ``sum = 1``: the default is the **uniform measure on the simplex** (``Dirichlet(1)``, key
  ``"fractions"``). A prior on the **ratio** of two fractions, key ``"partial_volume_0/partial_volume_1"``, is a
  scalar prior on ``r = f_i / f_j`` and the remaining directions as under the uniform measure on the simplex; the
  density of the fractions is then ``p(r) (1 + r)^2`` with respect to Lebesgue measure on ``N - 1`` of them (for
  ``N = 2``, ``f_0 = r / (1 + r)`` and ``|dr / df_0| = (1 + r)^2``). ``p(r) = (1 + r)^-2`` is the uniform simplex's
  own ratio marginal, and gives it back. Orientations are uniform on the sphere.
- **Likelihoods** (:mod:`dmipy_fit.posterior.likelihood`): ``"rician"`` (exact; the log Bessel function without
  overflow) or ``"gaussian"``, with ``sigma`` a number (``1 / SNR0``, in units of ``S0``) or a scalar prior,
  sampled with the parameters.
- **Sampler** (:mod:`dmipy_fit.posterior.sampler`): adaptive Metropolis, its adaptation ended with the burn-in.
- **Convergence** (:mod:`dmipy_fit.posterior.diagnostics`): split R-hat and effective sample size, per parameter and
  voxel, from the chains.
- **Reproducibility**: the draws of a voxel are a function of ``seed``, the voxel's index and its data only. Voxel
  ``i`` uses the ``i``-th child of ``numpy.random.SeedSequence(seed)``.
"""
from dataclasses import dataclass, field

import numpy as np

from .diagnostics import effective_sample_size, split_rhat
from .likelihood import LIKELIHOODS
from .priors import Prior
from .sampler import adaptive_metropolis
from .space import ParameterSpace

__all__ = ["PosteriorSamples", "sample_posterior"]

_MAX_START_TRIES = 200
_CHUNK_FLOATS = 2e7     # the random numbers of one batch of voxels: bounds its memory


@dataclass
class PosteriorSamples:
    """The result of ``model.sample``.

    Shapes: ``V`` is the voxel shape of ``data`` (``()`` for one voxel), ``C`` the chains, ``n`` the kept draws.

    samples : ``{name: array}`` the free parameters in the model's own names and units (SI): ``V + (C, n)``; an
        orientation ``V + (C, n, 2)`` (theta, phi); the partial volumes sum to 1; ``'sigma'`` when it is sampled.
    log_posterior : ``V + (C, n)``, ``log p(data | theta) + log p(theta)`` in the native measure, up to an additive
        constant (not the working coordinates of the sampler).
    acceptance_rate : ``V + (C,)``, of the kept phase (after the burn-in).
    rhat, ess : ``{name: V}`` split R-hat and effective sample size (Gelman et al. 2013; Vehtari et al. 2021); for
        an orientation ``V + (3,)``, of the unit vector's components.
    priors, likelihood, sampler, seed : what was used, in words. ``adaptation`` holds the kernel of each voxel
        (``scale``, ``cholesky``) that is fixed from the end of the burn-in on.
    """
    samples: dict
    log_posterior: np.ndarray
    acceptance_rate: np.ndarray
    rhat: dict
    ess: dict
    priors: dict
    likelihood: str
    sampler: str
    seed: int
    parameter_names: list
    orientation_names: list = field(default_factory=list)
    S0: np.ndarray = None
    adaptation: dict = field(default_factory=dict)

    def pooled(self, name):
        """The draws of ``name`` of all chains pooled: ``V + (C * n,)`` (``+ (2,)`` for an orientation)."""
        a = self.samples[name]
        ax = a.ndim - 2 - (name in self.orientation_names)
        return a.reshape(a.shape[:ax] + (a.shape[ax] * a.shape[ax + 1],) + a.shape[ax + 2:])

    def credible_interval(self, name, level=0.9):
        """Central credible interval ``(lower, upper)`` of a scalar parameter, pooled over the chains."""
        p = self.pooled(name)
        q = [(1 - level) / 2, (1 + level) / 2]
        lo, hi = np.quantile(p, q, axis=-1)
        return lo, hi

    def describe(self):
        return (f"priors: {self.priors}\nlikelihood: {self.likelihood}\nsampler: {self.sampler}\nseed: {self.seed}")


def _normalising_S0(model, scheme, data):
    """The ``S0`` ``fit`` divides the data by, ``data`` ``(V, n_meas)``: ``(V, 1)`` or ``(V, n_meas)``."""
    if scheme.TE is not None and any(v for k, v in model.parameter_optimization_flags.items() if k.endswith("_T2")):
        return np.ones_like(data)
    if model.S0_tissue_responses is not None:
        return model.max_S0_response * np.ones((data.shape[0], 1))
    if scheme.TE is None or len(np.unique(scheme.TE)) == 1:
        return data[:, scheme.b0_mask].mean(axis=-1, keepdims=True)
    S0 = np.ones_like(data)
    for te in scheme.shell_TE:
        in_te = scheme.TE == te
        S0[:, in_te] = data[:, scheme.b0_mask & in_te].mean(axis=-1, keepdims=True)
    return S0


def _init_of_voxel(value, i, n_vox, chains, orientation):
    """The start values of voxel ``i``: ``value`` of shape ``(chains,)`` (``(chains, 2)`` for an orientation), the
    same for every voxel, or ``voxel_shape + `` that, or a scalar for all chains."""
    a = np.asarray(value, float)
    tail = (chains, 2) if orientation else (chains,)
    if a.shape == tail:
        return a
    if a.ndim == 0 and not orientation:
        return np.broadcast_to(a, tail)
    if a.size == n_vox * int(np.prod(tail)):
        return a.reshape((n_vox,) + tail)[i]
    raise ValueError(f"init values must have shape {tail} or voxel_shape + {tail}, got {a.shape}")


def _scalar_prior(sigma, sigma_range):
    if isinstance(sigma, Prior):
        lo, hi = sigma_range
        if not 0 < lo < hi:
            raise ValueError(f"sigma_range must be 0 < low < high, got {sigma_range!r}")
        return sigma
    return None


def sample_posterior(model, acquisition_scheme, data, *, priors=None, noise="rician", sigma, n_samples, burn_in, thin,
                     chains=2, seed, sigma_range=(0.001, 0.5), init=None, S0=None):
    """See :meth:`MultiCompartmentModel.sample`."""
    if noise not in LIKELIHOODS:
        raise ValueError(f"noise must be one of {sorted(LIKELIHOODS)}, got {noise!r}")
    if chains < 2:
        raise ValueError("chains >= 2: the convergence numbers compare chains")
    if int(n_samples) < 8 or int(thin) < 1 or int(burn_in) < 0:
        raise ValueError("need n_samples >= 8, thin >= 1, burn_in >= 0")
    n_samples, burn_in, thin, chains = int(n_samples), int(burn_in), int(thin), int(chains)
    if getattr(model, "_tabulated_compartments", None):
        raise ValueError("sample() evaluates the NumPy forward model; a tabulated compartment is not supported")
    model._check_tissue_model_acquisition_scheme(acquisition_scheme)
    model._check_model_params_with_acquisition_params(acquisition_scheme)
    sigma_prior = _scalar_prior(sigma, sigma_range)
    if data is not None:
        if sigma_prior is None and not (np.isscalar(sigma) and np.isfinite(sigma) and sigma > 0):
            raise ValueError(f"sigma must be a positive number or a Prior, got {sigma!r}")
        data = np.asarray(data, float)
        if data.shape[-1] != acquisition_scheme.number_of_measurements:
            raise ValueError("data must have one value per acquisition measurement in its last axis")
        voxel_shape = data.shape[:-1]
        flat = data.reshape(-1, data.shape[-1])
        if S0 is None:
            model._check_acquisition_scheme_has_b0s(acquisition_scheme)
            S0_used = _normalising_S0(model, acquisition_scheme, flat)
        else:
            S0_used = np.broadcast_to(np.asarray(S0, float).reshape(-1, 1), (flat.shape[0], 1)).copy()
        y = flat / S0_used
        n_vox = flat.shape[0]
        x0 = model.parameter_initial_guess_to_parameter_vector(**model.x0_parameters)
        template = np.broadcast_to(x0, (n_vox, x0.shape[-1])) if x0.ndim == 1 else x0.reshape(n_vox, -1)
    else:
        voxel_shape, n_vox, y, S0_used = (), 1, None, None
        template = model.parameter_initial_guess_to_parameter_vector(**model.x0_parameters).reshape(1, -1)
        sigma_prior = None
    space = ParameterSpace(model, priors, sigma_prior, sigma_range)
    loglik = LIKELIHOODS[noise]
    fixed_sigma = None if (sigma_prior is not None or data is None) else float(sigma)
    d = space.d
    seeds = np.random.SeedSequence(seed).spawn(n_vox)
    init = dict(init or {})

    def run_chunk(sl):
        idx = np.arange(n_vox)[sl]
        rngs = [np.random.default_rng(seeds[i]) for i in idx]
        Vn = len(idx)
        tmpl = template[idx]
        yv = None if y is None else y[idx]

        def logp(u):
            values, lp, lj = space.decode(u)
            if yv is None:
                return lp + lj, lp
            vec = space.fill_vector(tmpl[:, None, :], values, u.shape[:-1])
            nu = np.asarray(model.simulate_signal(acquisition_scheme, vec.reshape(-1, vec.shape[-1])))
            nu = nu.reshape(u.shape[:-1] + (-1,))
            sig = values["sigma"][..., None] if fixed_sigma is None else fixed_sigma
            ll = loglik(yv[:, None, :], nu, sig)
            ll = np.where(np.isfinite(ll), ll, -np.inf)
            return ll + lp + lj, ll + lp

        u0 = np.empty((Vn, chains, d))
        for k, g in enumerate(rngs):
            given = {n: _init_of_voxel(v, idx[k], n_vox, chains, n in space.orientation_names)
                     for n, v in init.items()}
            u0[k] = space.encode(g, chains, given)
        bad = ~np.isfinite(logp(u0)[0])
        for _ in range(_MAX_START_TRIES):
            if not bad.any():
                break
            for k, c in zip(*np.nonzero(bad)):
                u0[k, c] = space.encode(rngs[k], 1)[0]
            bad = ~np.isfinite(logp(u0)[0])
        if bad.any():
            raise RuntimeError("no start with a finite posterior found; check the priors and the data")
        return adaptive_metropolis(logp, u0, rngs, n_burn=burn_in, n_draws=n_samples, thin=thin,
                                 flip_blocks=space.sphere_columns)

    per_voxel = (burn_in + n_samples * thin) * chains * (d + 1)
    step = max(1, int(_CHUNK_FLOATS // max(per_voxel, 1)))
    parts = [run_chunk(slice(a, min(a + step, n_vox))) for a in range(0, n_vox, step)]
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    values, _, _ = space.decode(cat["draws"].reshape(-1, d))
    shape = voxel_shape + (chains, n_samples)
    samples = {}
    for name, a in values.items():
        samples[name] = a.reshape(shape + a.shape[1:])
    rhat, ess = {}, {}
    for name, a in samples.items():
        if a.ndim == len(shape) + 1:         # an orientation: the unit vector's components
            th, ph = a[..., 0], a[..., 1]
            comp = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=-1)
            rhat[name] = np.moveaxis(split_rhat(np.moveaxis(comp, -1, 0)), 0, -1)
            ess[name] = np.moveaxis(effective_sample_size(np.moveaxis(comp, -1, 0)), 0, -1)
        else:
            rhat[name], ess[name] = split_rhat(a), effective_sample_size(a)
    logpost = cat["report"].reshape(shape)
    sampler = (f"adaptive Metropolis (Haario et al. 2001), proposal covariance and scale (Roberts & Rosenthal 2009; "
               f"acceptance target {0.44 if d == 1 else 0.234}) adapted during the burn-in of {burn_in} iterations and "
               f"fixed afterwards; {chains} independent chains, {n_samples} draws each, thin {thin}; working "
               "coordinates: logit of the range, Gaussian 3-vector for an orientation, softmax for the fractions")
    if data is None:
        likelihood = "none (no data: the samples follow the priors)"
    else:
        likelihood = noise + (f", sigma = {fixed_sigma}" if fixed_sigma is not None else ", sigma sampled")
    return PosteriorSamples(
        samples=samples, log_posterior=logpost,
        acceptance_rate=cat["acceptance"].reshape(voxel_shape + (chains,)),
        rhat=rhat, ess=ess, priors=space.describe(), likelihood=likelihood, sampler=sampler, seed=seed,
        parameter_names=list(samples), orientation_names=list(space.orientation_names), S0=None if S0_used is None else S0_used.reshape(voxel_shape + S0_used.shape[1:]),
        adaptation={"adapted_until_iteration": burn_in,
                    "kernel_scale": cat["kernel_scale"].reshape(voxel_shape),
                    "kernel_cholesky": cat["kernel_cholesky"].reshape(voxel_shape + (d, d))})
