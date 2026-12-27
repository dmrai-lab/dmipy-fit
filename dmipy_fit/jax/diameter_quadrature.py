"""The diameter quadrature of the gamma- and Poisson-distributed compartments, inside the compiled function.

NumPy chooses the radii of a distributed compartment in ``dmipy_fit/distributions/distributions.py``: ``Nsteps`` equally
spaced radii between a start and an end point that the distribution reads off the tables it built from the 99.5 per cent
quantiles of the weighted density (``DD1Gamma.start_interpolator`` / ``end_interpolator``, a bivariate quadratic spline of
(alpha, beta); ``DD2Poisson._mu_grid`` / ``_start_pts`` / ``_end_pts``, a linear interpolation of the mean diameter), and
the weights are the density times the normalisation of the parameter, divided by the trapezoid integral.

This module does not state that rule a second time: it evaluates **the tables of the distribution object itself** with
JAX operations (a fixed number of points, their places moving with the parameters), so a fit that moves the parameters
stays differentiable and never compiles anew, and a change of the rule in ``distributions.py`` reaches both routes.
"""
import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import gamma as jgamma

from ..core.constants import BETA_SCALING
from ..distributions.distributions import DD1Gamma, DD2Poisson


def _bspline_basis(knots, degree, x):
    """All B-spline basis functions of ``degree`` on ``knots`` at ``x`` (Cox-de Boor; the right end closes the last span)."""
    knots = np.asarray(knots, dtype=np.float64)
    last = knots[-1]
    left, right = knots[:-1], knots[1:]
    in_span = (x >= left) & (x < right)
    closing = (x == last) & (right == last) & (left < right)
    basis = jnp.where(in_span | closing, 1.0, 0.0)
    for k in range(1, degree + 1):
        n = len(knots) - k - 1
        d1 = knots[k:k + n] - knots[:n]
        d2 = knots[k + 1:k + 1 + n] - knots[1:1 + n]
        safe1 = np.where(d1 > 0, d1, 1.0)
        safe2 = np.where(d2 > 0, d2, 1.0)
        term1 = jnp.where(d1 > 0, (x - knots[:n]) / safe1, 0.0) * basis[:n]
        term2 = jnp.where(d2 > 0, (knots[k + 1:k + 1 + n] - x) / safe2, 0.0) * basis[1:n + 1]
        basis = term1 + term2
    return basis


def bisplev(x, y, tck):
    """``scipy.interpolate.bisplev(x, y, tck)`` for scalars in JAX; outside the knot range the value is that at the edge."""
    tx, ty, coefficients, kx, ky = tck
    x = jnp.clip(x, tx[kx], tx[-kx - 1])
    y = jnp.clip(y, ty[ky], ty[-ky - 1])
    bx = _bspline_basis(tx, kx, x)
    by = _bspline_basis(ty, ky, y)
    c = jnp.asarray(np.asarray(coefficients, dtype=np.float64)).reshape(len(bx), len(by))
    return bx @ c @ by


def _bounds(distribution, alpha, beta):
    """Start and end radius of the quadrature, from the tables of ``distribution`` (as its ``__call__`` reads them)."""
    if isinstance(distribution, DD1Gamma):
        start = jnp.maximum(bisplev(alpha, beta, distribution.start_interpolator), 1e-8)
        end = bisplev(alpha, beta, distribution.end_interpolator)
        return start, end
    if isinstance(distribution, DD2Poisson):
        mean_diameter = alpha * BETA_SCALING
        return (jnp.interp(mean_diameter, distribution._mu_grid, distribution._start_pts),
                jnp.interp(mean_diameter, distribution._mu_grid, distribution._end_pts))
    raise NotImplementedError("no diameter quadrature for {}".format(type(distribution).__name__))


def diameter_quadrature(distribution, alpha, beta):
    """Diameters and weights of the integral over the radius density of ``distribution`` at (alpha, beta).

    Returns ``diameters`` (``2 * radius``, shape ``(Nsteps,)``) and ``weights`` such that the distributed signal is
    ``sum(weights * signal(diameters))``: the trapezoid rule of NumPy's ``np.trapezoid(P * signal, x=radii)`` with
    ``P`` the density times ``distribution.norm_func`` normalised by its own trapezoid integral.
    """
    start, end = _bounds(distribution, alpha, beta)
    radii = start + (end - start) * jnp.asarray(np.linspace(0.0, 1.0, distribution.Nsteps))
    log_pdf = jgamma.logpdf(radii, alpha, scale=beta)
    density = jnp.exp(log_pdf - jnp.max(log_pdf)) * distribution.norm_func(radii)   # the constant cancels below
    step = jnp.diff(radii)
    trapezoid = jnp.zeros_like(radii).at[:-1].add(0.5 * step).at[1:].add(0.5 * step)
    weights = density * trapezoid
    return 2.0 * radii, weights / jnp.sum(weights)
