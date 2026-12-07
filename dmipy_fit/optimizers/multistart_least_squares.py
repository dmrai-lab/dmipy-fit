"""Multi-start bounded least squares of a model's own forward signal, and the start sets for exchange models.

Two solvers fit a model voxel by voxel from a set of starting points and keep the start of lowest sum of squares:

- :func:`multistart_least_squares` (here): SciPy's trust-region-reflective ``least_squares`` on the NumPy forward
  model (``model.simulate_signal``), one start after another. It fits any model the NumPy framework simulates,
  including one whose volume fractions are fixed or linked (where ``solver='brute2fine'`` refuses: it reads the last
  ``N_models`` parameters as the fractions).
- :func:`dmipy_fit.jax.levenberg_marquardt.levenberg_marquardt_fit`: the same problem, every start of every voxel
  in one vectorised bounded Levenberg-Marquardt solve on JAX (whole images, bootstrap replicates).

Both work in the optimiser's units (each free parameter divided by its ``parameter_scales``) within its
``parameter_ranges``, on the signal as given (no normalisation: pass data scaled as the model's signal, b0 = 1).

:func:`exchange_starts` is the deterministic start set for the exchange models (:class:`X0GeneralizedKarger`,
:class:`X1NEXI`): a log-spaced grid of exchange rates times a few exchanging fractions, the extracellular
diffusivity at a typical white-matter value, every other free parameter at the middle of its range. An exchange fit
can have more than one local minimum in the rate; the grid is there so that the best one is found.

The exchange models are those of Karger (the two-pool narrow-pulse signal) and of NEXI, Jelescu IO et al. (2022),
NeuroImage 256, 119277; SciPy's ``least_squares`` is used with its default trust-region-reflective method.
"""
from dataclasses import dataclass

import numpy as np

__all__ = ["free_parameters", "exchange_starts", "random_starts", "multistart_least_squares", "MultiStartFit"]


def free_parameters(model):
    """The free scalar parameters of ``model`` in the optimiser's units: ``(names, lower, upper, scales)``.

    ``names`` are the parameters with ``parameter_optimization_flags`` True, in the model's order; ``lower`` and
    ``upper`` are their ``parameter_ranges`` and ``scales`` their ``parameter_scales`` (a parameter's value in SI is
    ``x * scale``). A free parameter of cardinality above 1 (an orientation) is refused: fix it first
    (``model.set_fixed_parameter``)."""
    names, lo, hi, sc = [], [], [], []
    for n in model.parameter_names:
        if not model.parameter_optimization_flags.get(n, True):
            continue
        if model.parameter_cardinality[n] != 1:
            raise ValueError(f"{n} has cardinality {model.parameter_cardinality[n]}: the multi-start solvers fit "
                             "scalar parameters; fix it first (model.set_fixed_parameter)")
        r = np.asarray(model.parameter_ranges[n], float).ravel()
        names.append(n)
        lo.append(r[0])
        hi.append(r[1])
        sc.append(float(np.ravel(model.parameter_scales[n])[0]))
    return names, np.array(lo), np.array(hi), np.array(sc)


def _exchange_roles(model):
    """``{role: full parameter name}`` of the first exchange model in ``model`` (roles: kappa, f, t_ex, extra_D)."""
    from ..signal_models.exchange_models import X0GeneralizedKarger, X1NEXI
    from ..signal_models.gaussian_models import G1Ball, G2Zeppelin
    models = getattr(model, "models", [model])
    prefixes = getattr(model, "model_names", [""])
    for m, prefix in zip(models, prefixes):
        if isinstance(m, X0GeneralizedKarger):
            roles = {"kappa": prefix + "kappa", "f": prefix + "f"}
            extra_prefix = m.model_names[m.models.index(m.model_extra)]
            if isinstance(m.model_extra, G1Ball):
                roles["extra_D"] = prefix + extra_prefix + "lambda_iso"
            elif isinstance(m.model_extra, G2Zeppelin):
                roles["extra_D"] = prefix + extra_prefix + "lambda_perp"
            return roles
        if isinstance(m, X1NEXI):
            return {"t_ex": prefix + "t_ex", "f": prefix + "f", "extra_D": prefix + "D_e"}
    raise ValueError("exchange_starts needs an X0GeneralizedKarger or X1NEXI compartment in the model")


def exchange_starts(model, rates=tuple(np.geomspace(0.3, 150.0, 6)), fractions=(0.2, 0.5), extra_diffusivity=0.8e-9,
                    diffusivity_fraction=0.05, values=None):
    """The deterministic start set of an exchange model: ``(n_starts, n_free)`` in the optimiser's units.

    One start per exchange rate in ``rates`` (s^-1, intra-to-extra) and, when the exchanging fraction ``f`` is free,
    per value in ``fractions`` (rates outer, fractions inner). In each start:

    - :class:`X0GeneralizedKarger`: ``kappa`` = the rate, ``f`` = the fraction; :class:`X1NEXI`: ``f`` = the
      fraction and ``t_ex = (1 - f) / rate`` (its detailed balance, ``k_ie = (1 - f) / t_ex``);
    - the extracellular diffusivity (the Ball's ``lambda_iso``, the Zeppelin's ``lambda_perp``, NEXI's ``D_e``) =
      ``extra_diffusivity`` (m^2/s);
    - a ``*_fraction`` parameter (``set_fractional_parameter``) = ``diffusivity_fraction``;
    - ``values`` (``{full name: SI value}``) override any of the above;
    - every other free parameter at the middle of its range.

    Values are clipped into the open range (``1e-9`` of the span inside each bound)."""
    names, lo, hi, sc = free_parameters(model)
    roles = _exchange_roles(model)
    values = dict(values or {})
    f_free = roles.get("f") in names
    starts = []
    for rate in rates:
        for f in (fractions if f_free else (None,)):
            x = (lo + hi) / 2.0
            for i, n in enumerate(names):
                if n == roles.get("kappa"):
                    x[i] = rate / sc[i]
                elif n == roles.get("f"):
                    x[i] = f
                elif n == roles.get("t_ex"):
                    f_val = f if f_free else _fixed_value(model, roles["f"])
                    x[i] = (1.0 - f_val) / rate / sc[i]
                elif n == roles.get("extra_D"):
                    x[i] = extra_diffusivity / sc[i]
                elif n.endswith("_fraction"):
                    x[i] = diffusivity_fraction
                if n in values:
                    x[i] = values[n] / sc[i]
            starts.append(x)
    return _clip(np.array(starts), lo, hi)


def _fixed_value(model, name):
    for m, p, fn, args in model.parameter_links:
        if model._inverted_parameter_map[(m, p)] == name and not args:
            return float(fn())
    raise ValueError(f"{name} is neither free nor fixed")


def random_starts(model, n, rng):
    """``n`` starts drawn uniformly within the free parameters' ranges (optimiser's units), ``(n, n_free)``, from
    the generator ``rng`` (``numpy.random.Generator``), one start after another."""
    _, lo, hi, _ = free_parameters(model)
    return np.array([lo + (hi - lo) * rng.random(len(lo)) for _ in range(n)]).reshape(n, len(lo))


def _clip(x, lo, hi):
    return np.clip(x, lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))


@dataclass
class MultiStartFit:
    """The result of :func:`multistart_least_squares` (and of
    :func:`dmipy_fit.jax.levenberg_marquardt.levenberg_marquardt_fit`).

    ``parameter_names``: the free parameters; ``fitted_parameters``: ``{name: array of the data's voxel shape}`` in
    SI, the free parameters and every fixed or linked one; ``x``: ``(..., n_free)`` in the optimiser's units;
    ``sum_of_squares``: ``(...)``, the residual sum of squares of the best start; ``predicted``: ``(..., n_meas)``."""
    parameter_names: list
    fitted_parameters: dict
    x: np.ndarray
    sum_of_squares: np.ndarray
    predicted: np.ndarray


def _signal(model, scheme, names, scales):
    def signal(x):
        p = {n: v * s for n, v, s in zip(names, x, scales)}
        return np.asarray(model.simulate_signal(scheme, model.parameters_to_parameter_vector(**p))).ravel()
    return signal


def _result(model, scheme, names, scales, X, SS, shape):
    signal = _signal(model, scheme, names, scales)
    full = []
    pred = []
    for x in X.reshape(-1, len(names)):
        v = model.parameters_to_parameter_vector(**{n: xx * s for n, xx, s in zip(names, x, scales)})
        full.append(model.add_linked_parameters_to_parameters(model.parameter_vector_to_parameters(v)))
        pred.append(signal(x))
    fitted = {k: np.array([np.asarray(p[k], float) for p in full]).reshape(shape + np.shape(full[0][k]))
              for k in full[0]}
    pred = np.array(pred)
    return MultiStartFit(list(names), fitted, X.reshape(shape + (len(names),)), SS.reshape(shape),
                         pred.reshape(shape + pred.shape[-1:]))


def multistart_least_squares(model, acquisition_scheme, data, starts=None, n_random=6, seed=0, extra_starts=None,
                             max_nfev=2000, tol=1e-12):
    """Fit ``model`` to every voxel of ``data`` by bounded least squares from several starts; keep the best.

    Parameters
    ----------
    model : a NumPy-framework model (``MultiCompartmentModel``, ``MultiCompartmentSphericalMeanModel``) whose free
        parameters are scalars (:func:`free_parameters`). Fixed and linked parameters are honoured as the model
        defines them.
    acquisition_scheme : the scheme of ``data``.
    data : ``(..., n_meas)``, scaled as the model's signal (b0 = 1 for a diffusion-only model).
    starts : ``(n_starts, n_free)`` in the optimiser's units, the same for every voxel; default
        :func:`exchange_starts` (``model`` must then hold an exchange compartment).
    n_random : starts drawn uniformly within the ranges per voxel, after ``starts``, from one
        ``numpy.random.default_rng(seed)`` consumed voxel after voxel.
    extra_starts : ``(..., n_free)`` (optimiser's units), one more start per voxel, tried last (e.g. a point fit as
        the start of its bootstrap replicates).
    max_nfev, tol : SciPy's ``max_nfev`` and ``xtol = ftol = gtol``; ``x_scale='jac'``.

    Returns
    -------
    :class:`MultiStartFit`. Among starts of equal cost the first is kept.
    """
    from scipy.optimize import least_squares
    names, lo, hi, sc = free_parameters(model)
    if starts is None:
        starts = exchange_starts(model)
    starts = np.atleast_2d(np.asarray(starts, float))
    data = np.asarray(data, float)
    shape = data.shape[:-1]
    Y = data.reshape(-1, data.shape[-1])
    extra = None if extra_starts is None else np.asarray(extra_starts, float).reshape(-1, len(names))
    rng = np.random.default_rng(seed)
    signal = _signal(model, acquisition_scheme, names, sc)
    X = np.empty((len(Y), len(names)))
    SS = np.empty(len(Y))
    for v, y in enumerate(Y):
        cand = list(starts) + list(random_starts(model, n_random, rng))
        if extra is not None:
            cand.append(extra[v])
        best = None
        for x0 in cand:
            sol = least_squares(lambda x: signal(x) - y, _clip(np.asarray(x0, float), lo, hi), bounds=(lo, hi),
                                x_scale="jac", xtol=tol, ftol=tol, gtol=tol, max_nfev=max_nfev)
            if best is None or sol.cost < best.cost:
                best = sol
        X[v] = best.x
        SS[v] = 2.0 * best.cost
    return _result(model, acquisition_scheme, names, sc, X, SS, shape)
