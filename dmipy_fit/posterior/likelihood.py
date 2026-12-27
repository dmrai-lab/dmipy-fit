"""Likelihoods of a magnitude diffusion signal given the model's signal ``nu`` and the noise level ``sigma``.

Data and ``nu`` are in the same normalised units (``S0 = 1``); ``sigma = 1 / SNR0``. Each function returns the log
likelihood summed over the last axis, up to terms that depend on neither ``nu`` nor ``sigma``.

Rician (Gudbjartsson & Patz 1995, Magn Reson Med 34:910, doi:10.1002/mrm.1910340618), per measurement ``r``::

    log p(r | nu, sigma) = log r - 2 log sigma - (r^2 + nu^2) / (2 sigma^2) + log I0(r nu / sigma^2)

(the ``log r`` is dropped: constant). ``log I0`` is written as ``|x| + log(i0e(x))`` with ``i0e(x) = exp(-|x|) I0(x)``
the exponentially scaled Bessel function, so no ``exp`` of a large argument is ever formed: at high SNR
(``x = r nu / sigma^2`` of order ``1e6``) ``I0`` itself overflows a float64 above ``x ~ 700``.
"""
import numpy as np
from scipy.special import i0e

__all__ = ["log_i0", "rician_loglik", "gaussian_loglik", "LIKELIHOODS"]


def log_i0(x):
    """``log I0(x)`` without overflow: ``|x| + log(i0e(x))``."""
    x = np.abs(np.asarray(x, float))
    return x + np.log(i0e(x))


def rician_loglik(data, nu, sigma):
    """Rician log likelihood of ``data`` given the model signal ``nu`` (clipped at 0) and ``sigma``."""
    nu = np.maximum(nu, 0.0)
    s2 = sigma ** 2
    ll = -(data ** 2 + nu ** 2) / (2.0 * s2) + log_i0(data * nu / s2) - 2.0 * np.log(sigma)
    return ll.sum(axis=-1)


def gaussian_loglik(data, nu, sigma):
    """Gaussian log likelihood of ``data`` given ``nu`` and ``sigma``."""
    ll = -0.5 * ((data - nu) / sigma) ** 2 - np.log(sigma)
    return ll.sum(axis=-1)


LIKELIHOODS = {"rician": rician_loglik, "gaussian": gaussian_loglik}
