# -*- coding: utf-8 -*-
import numpy as np
from scipy.special import eval_legendre

from .sh_basis import optional_module

numba, have_numba = optional_module("numba")

__all__ = [
    'real_sym_rh_basis',
    'sh_convolution',
    'zonal_order',
]


def real_sym_rh_basis(sh_order, theta):
    r"""The real symmetric rotational harmonics ``Y_l^0`` of even degree up to ``sh_order`` at polar angles
    ``theta``: ``(n, sh_order // 2 + 1)``, ``Y_l^0(theta) = sqrt((2l + 1) / (4 pi)) P_l(cos theta)`` with ``P_l``
    the Legendre polynomial (the orthonormal basis; axially symmetric, so the azimuth does not enter).
    """
    x = np.cos(np.reshape(np.asarray(theta, float), [-1]))
    degrees = np.arange(0, int(sh_order) + 1, 2)
    return np.stack([np.sqrt((2 * l + 1) / (4 * np.pi)) * eval_legendre(l, x) for l in degrees], axis=1)


def sh_convolution(f_distribution_sh, kernel_rh):
    r"""Spherical convolution between a fiber distribution (f) in spherical
    harmonics and a kernel in terms of rotational harmonics (oriented along the
    z-axis).

    Parameters
    ----------
    f_distribution_sh : array, shape (sh_coef)
        spherical harmonic coefficients of a fiber distribution.
    kernel_rh : array, shape (sh_coef),
        rotational harmonic coefficients of the convolution kernel. In our case
        this is the spherical signal of one micro-environment at one b-value.

    Returns
    -------
    f_kernel_convolved : array, shape (sh_coef)
        spherical harmonic coefficients of the convolved kernel and
        distribution.
    """
    sh_order_rh = 2 * (len(kernel_rh) - 1)
    number_coef_sh = len(f_distribution_sh)
    sh_order_sh = int(-3 + np.sqrt(9 - 4 * (2 - 2 * number_coef_sh))) // 2

    sh_order_used = min(sh_order_rh, sh_order_sh)
    number_coef_used = int((sh_order_used + 2) * (sh_order_used + 1) // 2)

    f_kernel_convolved = np.zeros(number_coef_used)

    counter = 0
    for n_ in range(0, sh_order_used + 1, 2):
        coef_in_order = 2 * n_ + 1
        f_kernel_convolved[counter: counter + coef_in_order] = (
            f_distribution_sh[counter: counter + coef_in_order] *
            kernel_rh[n_ // 2] * np.sqrt((4 * np.pi) / (2 * n_ + 1))
        )
        counter += coef_in_order
    return f_kernel_convolved


if have_numba:
    sh_convolution = numba.njit()(sh_convolution)


MAX_ZONAL_CONDITION = 30.0
"""Largest condition number of a shell's zonal fit, over the tested fibre directions, at which its order is used."""

_N_FIBRE_DIRECTIONS = 2000


def _fibre_directions():
    """Directions spread evenly over a half sphere, on which a shell's zonal fit is tested."""
    i = np.arange(_N_FIBRE_DIRECTIONS) + 0.5
    z = 1 - i / _N_FIBRE_DIRECTIONS
    phi = np.pi * (1 + np.sqrt(5)) * i
    r = np.sqrt(1 - z**2)
    return np.column_stack((r * np.cos(phi), r * np.sin(phi), z))


def zonal_order(directions, requested):
    """Highest even order up to ``requested`` that a shell determines for an axially symmetric signal.

    The fit about one fibre direction has ``order / 2 + 1`` unknowns, far fewer than a full spherical
    harmonics expansion. The order is used when the fit's condition number is at most
    ``MAX_ZONAL_CONDITION`` for each of 2000 fibre directions spread over the half sphere, about 0.06 rad
    apart, so it depends on the gradient directions alone and not on the data. A fibre direction at which
    the fit is singular lies close enough to a tested one to exceed the limit there: three perpendicular
    gradient directions, which make one angle with the space diagonal, reach 65. Order zero determines
    only the mean.
    """
    cos = np.clip(_fibre_directions() @ np.asarray(directions, float).T, -1., 1.)
    for order in range(int(requested), 0, -2):
        if order // 2 + 1 > cos.shape[1]:
            continue
        basis = real_sym_rh_basis(order, np.arccos(cos)).reshape(cos.shape + (-1,))
        if np.linalg.cond(basis).max() <= MAX_ZONAL_CONDITION:
            return order
    return 0
