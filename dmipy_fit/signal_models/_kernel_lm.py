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

    def _kernel_terms(self, acquisition_scheme, **kwargs):
        """``(M, pre)`` of the model's ``E(n) = pre * exp(-n^T M n)``; the model supplies it."""
        raise NotImplementedError(f"{type(self).__name__} must define _kernel_terms()")

    def _require_waveform(self, acquisition_scheme, name):
        # the public record: an AcquisitionScheme carries its sequence as ``waveform`` and reads one measurement with
        # ``waveform_of`` (the private shared grid is not touched, so it is not built here)
        if getattr(acquisition_scheme, 'waveform', None) is None or not hasattr(acquisition_scheme, 'waveform_of'):
            raise ValueError(
                f"{name}() requires an AcquisitionScheme that holds its waveform "
                "(built with AcquisitionScheme.from_waveform(), from_pgse(), ...).")

    def signal_lm(self, acquisition_scheme, l_max=8, **kwargs):
        """Tournier real-harmonic coefficients ``E_lm`` of ``E(n)`` per measurement, up to even order ``l_max``.

        ``l_max`` is the harmonic order of the expansion, shape ``(n_m, (l_max+1)(l_max+2)/2)``. Its default keeps
        this low-level kernel's earlier behaviour; a dispersed signal needs the order its distribution requires
        (``SD1WatsonDistributed`` derives it from ``kappa`` and a tolerance, and refuses one that cannot meet it).
        """
        self._require_waveform(acquisition_scheme, 'signal_lm')
        l_max = even_order(l_max, 'l_max')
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


def even_order(value, name):
    """``value`` as a non-negative even ``int``; anything else (NaN, infinity, a fraction, an odd or negative number,
    a non-number) is refused by the parameter's ``name``."""
    if isinstance(value, (str, bytes, bool, np.bool_)):
        raise ValueError(f"{name} must be a non-negative even integer, got {value!r}")
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a non-negative even integer, got {value!r}") from None
    if not np.isfinite(x) or x != int(x) or x < 0 or int(x) % 2:
        raise ValueError(f"{name} must be a non-negative even integer, got {value!r}")
    return int(x)


def require_set(value, name, owner):
    """``value`` as a finite float, or a ``ValueError`` naming the parameter ``name`` of ``owner`` that is missing
    (neither given as a keyword nor set at construction) or not a finite number."""
    if value is None:
        raise ValueError(f"{owner}: '{name}' is not set; give it as a keyword or at construction")
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{owner}: '{name}' must be a finite number, got {value!r}") from None
    if not np.isfinite(x):
        raise ValueError(f"{owner}: '{name}' must be a finite number, got {value!r}")
    return x


def require_stated_diffusivity(value, argument, owner, example='1.7e-9'):
    """``value`` in m^2/s, or a ``TypeError`` naming the required constructor ``argument`` of ``owner``.

    A restricted compartment's intra-pore diffusivity is a tissue constant: the model
    takes it only when the caller states it, never from a built-in default, so a script
    that forgets the argument stops with the argument's name instead of silently
    assuming one tissue's diffusivity for another's."""
    if value is None:
        raise TypeError(
            f"{owner} requires {argument} in m^2/s, "
            f"for example {owner}({argument}={example})")
    return value


def require_diffusivity(value, name, owner):
    """``value`` itself (a scalar or an array of diffusivities, m^2/s) once every entry is a finite, non-negative number;
    otherwise a ``ValueError`` naming the parameter ``name`` of ``owner``. A negative diffusivity makes ``exp(-b D)``
    grow with b: outside the fitting range and not a tissue, so a direct call refuses it instead of returning an
    attenuation above 1."""
    if value is None:
        raise ValueError(f"{owner}: '{name}' is not set; give it as a keyword or at construction")
    try:
        x = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{owner}: '{name}' must be a finite number, got {value!r}") from None
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError(f"{owner}: '{name}' must be a finite number, got {value!r}")
    if np.any(x < 0.0):
        raise ValueError(f"{owner}: '{name}' must be non-negative (a diffusivity), got {value!r}")
    return value
