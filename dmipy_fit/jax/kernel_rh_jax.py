"""The JAX twin of ``utils.sh_analytical.gaussian_kernel_rh`` for a kernel written as its two exponents, and the
across-the-cylinder exponent of a pulsed gradient.

The kernel along the gradient is ``exp(-a t^2 - c (1 - t^2))`` with ``t`` the cosine between the axis and the gradient:
``a = b lambda_par`` along the axis and ``c`` the exponent across it (``b lambda_perp`` for a zeppelin, ``beta`` for the
Gaussian-phase cylinder). Its zonal harmonics are Gauss-Legendre sums with the exponent written whole, so nothing
overflows for ``c > a`` and the value and its derivatives with respect to ``a`` and ``c`` are smooth through ``a = c``
(the recurrence of the numpy function divides by ``a - c``).
"""
import math

import numpy as np
import jax.numpy as jnp
from dmipy_analytic.constants import GAMMA
from dmipy_analytic.jax.restricted import cylinder as jcylinder
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_legendre


def kernel_rh_nodes(max_exponent_difference, n_levels):
    """Static quadrature for :func:`kernel_rh_jax`: ``(t, weights_times_normalisation)`` with the node count
    ``32 + 8 sqrt(max |a - c|)`` of the numpy function (relative error below 1e-9), and the Legendre values
    ``P_{2m}(t)`` times ``2 pi sqrt((4m + 1) / (4 pi))`` and the weights, shape ``(n_levels, n_nodes)``."""
    n_nodes = 32 + int(math.ceil(8.0 * math.sqrt(max(float(max_exponent_difference), 0.0))))
    t, w = leggauss(n_nodes)
    rows = [2.0 * np.pi * math.sqrt((4 * m + 1) / (4.0 * np.pi)) * w * eval_legendre(2 * m, t)
            for m in range(n_levels)]
    return t, np.array(rows)


def kernel_rh_jax(along, across, t, weighted_legendre):
    """Zonal harmonics ``(n_levels,)`` of ``exp(-along t^2 - across (1 - t^2))`` (both exponents scalars, ``>= 0``)
    for the static nodes of :func:`kernel_rh_nodes`."""
    kernel = jnp.exp(-along * jnp.asarray(t) ** 2 - across * (1.0 - jnp.asarray(t) ** 2))
    return jnp.asarray(weighted_legendre) @ kernel


def pgse_exponent_across_jax(gradient, delta, Delta, diameter, diffusivity, gamma=GAMMA):
    """``beta`` with ``E_perp = exp(-beta (g_perp / g)^2)`` of the Van Gelderen pulsed-gradient signal of the
    ``gradient`` ``g`` (T/m) and the pulses ``delta``, ``Delta``: ``g^2 (-log E(g0)) / g0^2``, read at the amplitude
    ``g0`` at which the free exponent is 0.1, so that it neither underflows nor loses its digits (the exponent scales
    exactly as ``g^2``; ``g0`` does not depend on the diameter)."""
    delta = jnp.asarray(delta)
    Delta = jnp.asarray(Delta)
    g0 = jnp.sqrt(0.1 / (gamma ** 2 * delta ** 2 * (Delta - delta / 3.0) * diffusivity))
    exponent_at_g0 = -jnp.log(jcylinder.gaussian_phase(g0, delta, Delta, diameter, diffusivity, gamma=gamma))
    return jnp.asarray(gradient) ** 2 * exponent_at_g0 / g0 ** 2
