"""Named prior distributions for :meth:`MultiCompartmentModel.sample`.

Every scalar prior is a density of the parameter in the model's own (SI) units, **cut to the parameter's range**
(the range of ``model.parameter_ranges`` times ``model.parameter_scales``). Densities are known up to a constant: the
sampler needs no normalisation, and the reported log-posterior is likewise defined up to an additive constant.

======================  ==============================================================================
``Uniform()``           uniform over the parameter's range (the default); ``Uniform(low, high)`` over a
                        narrower interval inside it
``Beta(a, b)``          Beta(a, b) of ``(x - lo) / (hi - lo)``, ``lo, hi`` the range
``LogNormal(median, sigma_log)``
                        ``ln x ~ Normal(ln median, sigma_log**2)``, ``median`` in SI units
``Gamma(shape, scale)`` ``x ~ Gamma(shape, scale)``, ``scale`` in SI units
``Normal(mean, std)``   Normal, cut to the range
======================  ==============================================================================

Two priors are not scalar:

``UniformSphere()``
    the only prior of an orientation parameter (``mu``): uniform on the **sphere** (the density is constant per unit
    solid angle, ``sin(theta) dtheta dphi`` in the angles), not uniform in the two angles.

``Dirichlet(alpha=1.0)``
    the prior of the partial volumes (key ``"fractions"``). They are bound to ``sum = 1``, so the default measure
    must be said: ``Dirichlet(1)`` is the **uniform measure on the simplex** (Lebesgue measure on ``N - 1`` of the
    fractions). Any one fraction then has marginal ``Beta(1, N - 1)``, not uniform. A prior on the ratio of two
    fractions is given through the key ``"partial_volume_i/partial_volume_j"`` (see
    :mod:`dmipy_fit.posterior.sampling`).
"""
import numpy as np

__all__ = ["Prior", "Uniform", "Beta", "LogNormal", "Gamma", "Normal", "UniformSphere", "Dirichlet"]


class Prior:
    """A scalar prior: a density in SI units, cut to ``bounds(lo, hi)``."""

    def bounds(self, lo, hi):
        """The interval the prior lives on, inside the parameter's range ``[lo, hi]`` (SI)."""
        return lo, hi

    def _logpdf(self, x, lo, hi):
        raise NotImplementedError

    def log_density(self, x, lo, hi):
        """Log density at ``x`` (up to a constant), ``-inf`` outside ``bounds(lo, hi)``."""
        lo2, hi2 = self.bounds(lo, hi)
        x = np.asarray(x, float)
        inside = (x >= lo2) & (x <= hi2)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = self._logpdf(np.clip(x, lo2, hi2), lo2, hi2)
        return np.where(inside, out, -np.inf)

    def describe(self):
        return repr(self)


def _positive(**kw):
    for k, v in kw.items():
        if not (np.isfinite(v) and v > 0):
            raise ValueError(f"{k} must be positive and finite, got {v!r}")


class Uniform(Prior):
    """Uniform over the parameter's range, or over ``[low, high]`` inside it."""

    def __init__(self, low=None, high=None):
        self.low, self.high = low, high

    def bounds(self, lo, hi):
        lo2 = lo if self.low is None else self.low
        hi2 = hi if self.high is None else self.high
        if lo2 < lo or hi2 > hi or not lo2 < hi2:
            raise ValueError(f"Uniform({self.low}, {self.high}) must be a non-empty interval inside the range "
                             f"[{lo}, {hi}]")
        if not (np.isfinite(lo2) and np.isfinite(hi2)):
            raise ValueError("a Uniform prior needs finite bounds: give Uniform(low, high)")
        return lo2, hi2

    def _logpdf(self, x, lo, hi):
        return np.full(np.shape(x), -np.log(hi - lo))

    def __repr__(self):
        return f"Uniform(low={self.low}, high={self.high})"


class Beta(Prior):
    """``Beta(a, b)`` of ``(x - lo) / (hi - lo)`` over the parameter's range."""

    def __init__(self, a, b):
        _positive(a=a, b=b)
        self.a, self.b = float(a), float(b)

    def _logpdf(self, x, lo, hi):
        t = (x - lo) / (hi - lo)
        return (self.a - 1.0) * np.log(t) + (self.b - 1.0) * np.log1p(-t)

    def __repr__(self):
        return f"Beta(a={self.a}, b={self.b})"


class LogNormal(Prior):
    """``ln x ~ Normal(ln median, sigma_log**2)``, cut to the range. ``median`` in SI units."""

    def __init__(self, median, sigma_log):
        _positive(median=median, sigma_log=sigma_log)
        self.median, self.sigma_log = float(median), float(sigma_log)

    def _logpdf(self, x, lo, hi):
        return -np.log(x) - 0.5 * ((np.log(x) - np.log(self.median)) / self.sigma_log) ** 2

    def __repr__(self):
        return f"LogNormal(median={self.median}, sigma_log={self.sigma_log})"


class Gamma(Prior):
    """``x ~ Gamma(shape, scale)`` (mean ``shape * scale``), cut to the range. ``scale`` in SI units."""

    def __init__(self, shape, scale):
        _positive(shape=shape, scale=scale)
        self.shape, self.scale = float(shape), float(scale)

    def _logpdf(self, x, lo, hi):
        return (self.shape - 1.0) * np.log(x) - x / self.scale

    def __repr__(self):
        return f"Gamma(shape={self.shape}, scale={self.scale})"


class Normal(Prior):
    """``Normal(mean, std)`` cut to the range (a truncated normal)."""

    def __init__(self, mean, std):
        _positive(std=std)
        if not np.isfinite(mean):
            raise ValueError(f"mean must be finite, got {mean!r}")
        self.mean, self.std = float(mean), float(std)

    def _logpdf(self, x, lo, hi):
        return -0.5 * ((x - self.mean) / self.std) ** 2

    def __repr__(self):
        return f"Normal(mean={self.mean}, std={self.std})"


class UniformSphere:
    """Uniform on the sphere: the prior of an orientation ``mu = (theta, phi)``."""

    def __repr__(self):
        return "UniformSphere()"

    describe = __repr__


class Dirichlet:
    """``Dirichlet(alpha)`` on the partial volumes; ``alpha = 1`` (default) is the uniform measure on the simplex."""

    def __init__(self, alpha=1.0):
        a = np.atleast_1d(np.asarray(alpha, float))
        if not np.all(np.isfinite(a) & (a > 0)):
            raise ValueError(f"alpha must be positive, got {alpha!r}")
        self.alpha = a

    def __repr__(self):
        return f"Dirichlet(alpha={self.alpha.tolist()})"

    describe = __repr__
