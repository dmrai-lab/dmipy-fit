from dataclasses import dataclass
from math import isqrt

import numpy as np

from .sh_basis import real_sh_tournier

__all__ = [
    'MAX_SHELL_MEAN_CONDITION',
    'estimate_spherical_mean_multi_shell',
    'estimate_spherical_mean_shell',
]

# A limit of 3 keeps the noise factor below 1.25 in the four direction-table tests.
MAX_SHELL_MEAN_CONDITION = 3.0
_Y00_INTEGRAL = 2 * np.sqrt(np.pi)


@dataclass(frozen=True)
class ShellMean:
    """Angular integration on a diffusion shell, through the supported even order."""

    order: int
    _inverse: np.ndarray

    @property
    def y00(self):
        """Weights for estimating the constant spherical harmonic coefficient."""
        return self._inverse[0]

    @property
    def weights(self):
        """Dimensionless weights for the angular mean, summing to one."""
        return self.y00 / _Y00_INTEGRAL

    def average(self, signal):
        """Average over the first axis (directions), in the signal's units."""
        # Keep the matrix-vector operation and division to preserve the existing
        # rounding on shells that support the requested order.
        return np.dot(self._inverse, signal)[0] / _Y00_INTEGRAL


def shell_mean_operator(sh_matrix):
    """Build the angular integral from a float64 Tournier even-harmonic basis.

    Rows are directions and columns are complete even degrees in ascending
    order, starting at zero. Select the highest sampled order with at least
    as many rows as columns and condition number at most
    ``MAX_SHELL_MEAN_CONDITION``. Degree zero integrates only constants.
    """
    n_dirs, n_terms = sh_matrix.shape
    order = (isqrt(8 * n_terms + 1) - 3) // 2
    if n_dirs == 0:
        raise ValueError("A shell mean needs at least one direction.")
    if order < 0 or order % 2 or (order + 1) * (order + 2) // 2 != n_terms:
        raise ValueError("A shell mean needs complete even spherical harmonic degrees.")
    for degree in range(order, -1, -2):
        terms = (degree + 1) * (degree + 2) // 2
        if terms <= n_dirs:
            basis = sh_matrix[:, :terms]
            if np.linalg.cond(basis) <= MAX_SHELL_MEAN_CONDITION:
                return ShellMean(degree, np.linalg.pinv(basis))
    raise ValueError("A shell mean needs a nonzero constant spherical harmonic.")


def estimate_spherical_mean_multi_shell(E_attenuation, acquisition_scheme, sh_order=6):
    """Return one angular mean per shell from a vector of measured attenuations.

    Average b0 measurements directly and use each diffusion shell's supported
    even-harmonic order for angular integration. As before, the acquisition
    determines the requested order and the optional ``sh_order`` has no effect.
    """
    operators = acquisition_scheme.shell_mean_operators
    E_mean = np.empty(acquisition_scheme.N_shells)
    for index in acquisition_scheme.unique_shell_indices:
        signal = E_attenuation[acquisition_scheme.shell_indices == index]
        if acquisition_scheme.shell_b0_mask[index]:
            E_mean[index] = np.mean(signal)
        else:
            E_mean[index] = operators[index].average(signal)
    return E_mean


def estimate_spherical_mean_shell(E_shell, bvecs_shell, sh_order=6, sh_mat=None):
    """Return the angular mean of attenuation on one shell.

    The first axis of ``E_shell`` indexes directions. Each optional column is
    an independent signal. ``bvecs_shell`` gives one Cartesian unit vector per
    direction. Pass a
    precomputed even Tournier basis as ``sh_mat`` or build the basis from the
    directions up to the even maximum ``sh_order``. Integration is exact for
    the harmonics through the highest order that the sampling can support
    within ``MAX_SHELL_MEAN_CONDITION``, up to float64 rounding.
    """
    if sh_mat is None:
        sh_mat = real_sh_tournier(sh_order, bvecs_shell)
    else:
        sh_mat = np.asarray(sh_mat, dtype=np.float64)
    return shell_mean_operator(sh_mat).average(E_shell)
