"""The spherical-harmonic kernel of a model whose signal over the axis direction ``n`` is Gaussian on the sphere,
``E(n) = pre * exp(-n^T M n)`` with ``M`` symmetric and traceless (stick, zeppelin, the cylinder's Gaussian phase).

A model supplies ``_kernel_terms(scheme, **params) -> (M, pre)`` (shapes ``(n_m, 3, 3)`` and ``(n_m,)``); the mixin
turns it into ``signal_lm`` (the harmonic coefficients up to an explicit order) and ``signal_squared_integral``
(``int E^2 dOmega``, the Parseval total the Watson truncation bound reads).
"""
import numpy as np

from ..utils.sh_analytical import gaussian_kernel_squared_integral, gaussian_signal_lm


class GaussianKernelLM:
    """Mixin: ``signal_lm`` and ``signal_squared_integral`` from ``_kernel_terms``."""

    def _require_waveform(self, acquisition_scheme, name):
        if not hasattr(acquisition_scheme, '_G') or acquisition_scheme._G is None:
            raise ValueError(
                f"{name}() requires AcquisitionScheme with stored waveform "
                "(_G). Use AcquisitionScheme.from_waveform().")

    def signal_lm(self, acquisition_scheme, l_max=8, **kwargs):
        """Tournier real-harmonic coefficients ``E_lm`` of ``E(n)`` per measurement, up to even order ``l_max``.

        ``l_max`` is the harmonic order of the expansion, shape ``(n_m, (l_max+1)(l_max+2)/2)``. Its default keeps
        this low-level kernel's earlier behaviour; a dispersed signal needs the order its distribution requires
        (``SD1WatsonDistributed`` derives it from ``kappa`` and a tolerance, and refuses one that cannot meet it).
        """
        self._require_waveform(acquisition_scheme, 'signal_lm')
        l_max = _even_order(l_max)
        M, pre = self._kernel_terms(acquisition_scheme, **kwargs)
        n_coef = (l_max + 1) * (l_max + 2) // 2
        E_lm = np.zeros((len(pre), n_coef), dtype=np.float64)
        for m in range(len(pre)):
            E_lm[m] = gaussian_signal_lm(M[m], pre[m], l_max=l_max)
        return E_lm

    def signal_squared_integral(self, acquisition_scheme, **kwargs):
        """``int E(n)^2 dOmega`` per measurement, shape ``(n_m,)`` (the Parseval total of ``E_lm``)."""
        self._require_waveform(acquisition_scheme, 'signal_squared_integral')
        M, pre = self._kernel_terms(acquisition_scheme, **kwargs)
        return np.array([gaussian_kernel_squared_integral(M[m], pre[m]) for m in range(len(pre))])


def _even_order(l_max):
    if int(l_max) != l_max or l_max < 0 or l_max % 2:
        raise ValueError(f"l_max must be a non-negative even integer, got {l_max!r}")
    return int(l_max)
