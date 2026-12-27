# -*- coding: utf-8 -*-
"""
Exact analytical spherical harmonics of the Gaussian (Zeppelin/Stick) diffusion kernels.

The Watson and Bingham orientation distributions' coefficients and the harmonic rotation blocks are
``dmipy_analytic.orientation`` and ``dmipy_analytic.harmonics.wigner_blocks``, the ecosystem's one implementation.

Gaussian kernel (Zeppelin / Stick)
-----------------------------------
For E(theta) = exp(-b*lambda_perp) * exp(kappa*cos²θ)  with kappa = -b*(lambda_par - lambda_perp),
the m=0 rotational harmonic coefficient at order l is:

    kernel_rh[l//2] = 2*pi * sqrt((2l+1)/(4*pi)) * exp(-b*lambda_perp) * J_l(kappa)

The kernels use the recurrence for J_l(kappa) = ∫₋₁¹ P_l(t) exp(kappa t²) dt:

    J_0     = sqrt(pi) * erfi(sqrt(kappa)) / sqrt(kappa)  kappa > 0  (Watson)
              sqrt(pi) * erf(sqrt(|kappa|)) / sqrt(|kappa|)  kappa < 0  (Gaussian)
    K_1     = exp(kappa)/kappa - J_0 / (2 kappa)
    J_{l+2} = [(2l+3) K_{l+1} - (l+1) J_l] / (l+2)       l even
    K_{l+3} = K_{l+1} - (2l+5) J_{l+2} / (2 kappa)

O(l_max), numerically stable. For kappa > 700 the asymptotic
r_l ≈ 1 − l(l+1)/(4·kappa) is used to avoid float64 overflow.

References
----------
Kaden E, Knosche TR, Anwander A (2007). Parametric spherical deconvolution.
NeuroImage 37(2):474-488.
"""

import collections
import functools
import math
import threading

import numpy as np
from scipy.special import erfi, erf, ive
from dmipy_analytic.harmonics import wigner_blocks

__all__ = [
    'gaussian_signal_sh',
    'gaussian_signal_lm',
    'gaussian_J_l',
    'gaussian_kernel_rh',
    'gaussian_kernel_squared_integral',
    'watson_tail_energy',
    'watson_zonal_ratios_stable',
    'watson_sh_stable',
    'watson_truncation_bound',
    'truncation_bound',
    'bingham_canonical_sh_stable',
    'bingham_sh_stable',
    'bingham_energy_per_order',
    'DENSITY_TOP_ORDER',
]


def gaussian_signal_sh(kappa, beta, l_max=8):
    r"""Unnormalized SH coefficients of exp(kappa·n_x² + beta·n_y²).

    The canonical Bingham coefficients of ``dmipy_analytic.orientation.bingham_canonical_sh``, not divided by
    the partition function Z.  Used to represent the angular factor of a Gaussian
    diffusion kernel (Zeppelin, Stick, or B-tensor with traceless l=2 part) as
    a set of SH coefficients before rotating to the lab frame.

    Physical parameters (kappa ≥ beta ≥ 0) come from eigendecomposing the
    traceless part of the diffusion phase matrix:

        kappa = a₃ − a₁,  beta = a₃ − a₂   (a₁ ≤ a₂ ≤ a₃)

    where the a_i are eigenvalues of the traceless symmetric phase matrix M.
    The full signal SH is then ``pre_factor · exp(−a₃) · rotate(gaussian_signal_sh(kappa, beta))``.

    Parameters
    ----------
    kappa : float
        Primary Bingham parameter (≥ 0).  kappa = beta for axially symmetric case.
    beta : float
        Secondary Bingham parameter (0 ≤ beta ≤ kappa).
    l_max : int, optional
        Maximum SH order (must be even).  Default 8.

    Returns
    -------
    sh : ndarray, shape ((l_max+1)*(l_max+2)//2,)
        Tournier real SH coefficients.  Non-zero only at even l, even m ≥ 0.
        c_0^0 = Z / (2√π) where Z is the Bingham partition function.
    """
    from numpy.polynomial.legendre import leggauss
    from scipy.special import lpmv, iv as bessel_iv

    kappa = float(np.asarray(kappa).flat[0])
    beta = float(np.asarray(beta).flat[0])

    # Adaptive GL order: the integrand exp((kappa+beta)/2*(1−t²)) is peaked near
    # t=0 with width ~1/√K where K=(kappa+beta)/2.  Accurate integration needs
    # N_GL >> √K nodes.  32 is sufficient for ODF concentrations (kappa < ~50)
    # but signal kernels can have kappa ~ O(100) at high b-values.
    N_GL = max(32, int(6.0 * math.sqrt(kappa + beta)) + 16)
    nodes, weights = leggauss(N_GL)
    s2 = 1.0 - nodes ** 2

    A = (kappa + beta) / 2.0 * s2
    B = (kappa - beta) / 2.0 * s2
    exp_A = np.exp(A)

    n_coef = (l_max + 1) * (l_max + 2) // 2
    sh = np.zeros(n_coef)

    counter = 0
    for l in range(0, l_max + 1, 2):
        n_in_order = 2 * l + 1
        for m_block in range(n_in_order):
            m = m_block - l
            coef_idx = counter + m_block

            if m < 0 or m % 2 != 0:
                sh[coef_idx] = 0.0
                continue

            q = m // 2
            Iq = bessel_iv(q, B)
            Plm = lpmv(m, l, nodes)

            if m == 0:
                N_lm = math.sqrt((2 * l + 1) / (4.0 * math.pi))
            else:
                fact_ratio = (math.factorial(l - m)
                              / float(math.factorial(l + m)))
                N_lm = math.sqrt(2.0 * (2 * l + 1) / (4.0 * math.pi)
                                 * fact_ratio)

            # No division by Z — unnormalized projection
            sh[coef_idx] = (N_lm * 2.0 * np.pi
                            * float(np.dot(weights, exp_A * Iq * Plm)))

        counter += n_in_order

    return sh


def _l2sh_to_matrix(phi2m):
    r"""Convert 5 Tournier l=2 real SH coefficients to a 3×3 traceless matrix.

    Inverts the identity:  n̂ᵀ M n̂ = Σ_{m=-2}^{2} c_m Y₂^m(n̂)

    using the Cartesian forms of the Tournier real SH (legacy=False, no
    Condon-Shortley phase):

        Y₂^{-2} = f15 · 2 n_x n_y
        Y₂^{-1} = f15 · 2 n_y n_z
        Y₂^0    = f5  · (2n_z² − n_x² − n_y²)
        Y₂^{+1} = f15 · 2 n_x n_z
        Y₂^{+2} = f15 · (n_x² − n_y²)

    where f5 = √(5/16π),  f15 = √(15/16π).

    Parameters
    ----------
    phi2m : array_like, shape (5,)
        SH coefficients [c_{-2}, c_{-1}, c_0, c_{+1}, c_{+2}].

    Returns
    -------
    M : ndarray, shape (3, 3)
        Symmetric traceless matrix such that n̂ᵀMn̂ = Σ c_m Y₂^m(n̂).
    """
    phi2m = np.asarray(phi2m, dtype=np.float64).ravel()
    c_m2, c_m1, c_0, c_p1, c_p2 = phi2m

    f5 = math.sqrt(5.0 / (16.0 * math.pi))
    f15 = math.sqrt(15.0 / (16.0 * math.pi))

    M = np.zeros((3, 3), dtype=np.float64)
    M[0, 0] = -f5 * c_0 + f15 * c_p2
    M[1, 1] = -f5 * c_0 - f15 * c_p2
    M[2, 2] = 2.0 * f5 * c_0
    M[0, 1] = M[1, 0] = f15 * c_m2
    M[0, 2] = M[2, 0] = f15 * c_p1
    M[1, 2] = M[2, 1] = f15 * c_m1
    return M


def gaussian_signal_lm(M_l2, pre_factor, l_max=8):
    r"""SH coefficients of a Gaussian signal kernel with arbitrary B-tensor shape.

    Computes the exact SH expansion of ``E(n̂) = pre_factor · exp(−n̂ᵀ M_l2 n̂)``
    where M_l2 is the traceless-symmetric phase matrix (the l=2 component of the
    full diffusion phase φ(n̂)).

    Algorithm:

    1. Eigendecompose M_l2 = R diag(a₁, a₂, a₃) Rᵀ, a₁ ≤ a₂ ≤ a₃.
    2. Set kappa = a₃ − a₁ ≥ 0, beta = a₃ − a₂ ≥ 0.
    3. Compute unnormalized canonical SH = :func:`gaussian_signal_sh(kappa, beta)`.
    4. Scale by ``pre_factor · exp(−a₃)``.
    5. Rotate to lab frame via Wigner-D using R = [ê₁|ê₂|ê₃].

    For a Zeppelin with PGSE (b, g):
        ``M_l2 = (λ_par − λ_perp) · (b·g⊗g − trace(b·g⊗g)/3·I)``
        ``pre_factor = exp(−b·(λ_par + 2λ_perp)/3)``

    For a Stick with PGSE (b, g):
        ``M_l2 = λ_par · (b·g⊗g − trace(b·g⊗g)/3·I)``
        ``pre_factor = exp(−b·λ_par/3)``

    Parameters
    ----------
    M_l2 : ndarray, shape (3, 3)
        Symmetric traceless matrix (the l=2 phase matrix).
    pre_factor : float
        Multiplicative scalar from the l=0 part of the phase (= exp(−φ₀)).
    l_max : int, optional
        Maximum SH order (must be even).  Default 8.

    Returns
    -------
    sh : ndarray, shape ((l_max+1)*(l_max+2)//2,)
        Tournier real SH coefficients of E(n̂).
    """
    M_l2 = np.asarray(M_l2, dtype=np.float64)

    # Eigendecompose: vals ascending, vecs are columns of rotation matrix R
    vals, vecs = np.linalg.eigh(M_l2)   # a₁ ≤ a₂ ≤ a₃
    # Ensure proper rotation (det = +1)
    if np.linalg.det(vecs) < 0:
        vecs[:, 2] = -vecs[:, 2]

    kappa = float(vals[2] - vals[0])    # ≥ 0
    beta = float(vals[2] - vals[1])     # ≥ 0, kappa ≥ beta

    scalar = float(pre_factor) * math.exp(-float(vals[2]))

    sh_canon = gaussian_signal_sh(kappa, beta, l_max)

    D_blocks = wigner_blocks(l_max, vecs[None])

    n_coef = (l_max + 1) * (l_max + 2) // 2
    sh = np.zeros(n_coef)
    counter = 0
    for l_idx, l in enumerate(range(0, l_max + 1, 2)):
        n_in_l = 2 * l + 1
        sh[counter:counter + n_in_l] = D_blocks[l][0] @ sh_canon[counter:counter + n_in_l]
        counter += n_in_l

    return scalar * sh


# ============================================================================
# Gaussian diffusion kernels (Zeppelin, Stick, TemporalZeppelin)
# ============================================================================

def gaussian_J_l(kappa, l_max=8):
    r"""Compute J_l(kappa) = ∫₋₁¹ P_l(t) exp(kappa·t²) dt for even l.

    Works for any real kappa.  For Gaussian diffusion kernels the physical
    range is kappa = −b·(λ_∥ − λ_⊥) ≤ 0 (no overflow risk).  For the Watson
    distribution use kappa > 0 (handled by :func:`watson_zonal_ratios`).

    Parameters
    ----------
    kappa : float
        Exponent coefficient. kappa < 0 uses erf; kappa > 0 uses erfi.
    l_max : int, optional
        Maximum SH order (must be even). Default 8.

    Returns
    -------
    J : ndarray, shape (l_max//2 + 1,)
        J[m] = J_{2m}(kappa) for m = 0, 1, ..., l_max//2.
    """
    kappa = float(np.asarray(kappa).flat[0])
    n_levels = l_max // 2 + 1
    J = np.zeros(n_levels)

    if abs(kappa) < 1e-12:
        J[0] = 2.0   # J_0(0) = int_{-1}^{1} 1 dt = 2; J_l(0) = 0 for l>0
        return J

    if kappa > 0:
        sqrt_abs = np.sqrt(kappa)
        J0 = np.sqrt(np.pi) * erfi(sqrt_abs) / sqrt_abs
    else:
        sqrt_abs = np.sqrt(-kappa)
        J0 = np.sqrt(np.pi) * erf(sqrt_abs) / sqrt_abs

    J[0] = J0
    if n_levels == 1:
        return J

    if abs(kappa) < _recurrence_kappa_min(l_max, kappa > 0):
        # the upward recurrence divides by kappa at every step and loses every digit as kappa -> 0 (it returns
        # numbers of order 1e+30 at kappa = 1e-6) and as the order grows (see _recurrence_kappa_min); there the
        # integrand is smooth and Gauss-Legendre nodes, more with the order and the width, are exact
        return _legendre_moments(kappa, 0.0, n_levels, max(32, int(l_max) // 2 + 16) + int(math.ceil(8.0 * math.sqrt(abs(kappa)))))

    exp_k = np.exp(kappa)    # < 1 for kappa < 0, no overflow
    K_curr = exp_k / kappa - J0 / (2.0 * kappa)   # K_1

    for m in range(n_levels - 1):
        J[m + 1] = ((4 * m + 3) * K_curr - (2 * m + 1) * J[m]) / (2 * m + 2)
        K_curr = K_curr - (4 * m + 5) * J[m + 1] / (2.0 * kappa)

    return J


# below this |kappa| the recurrence of gaussian_J_l is replaced by quadrature: its error grows as kappa^-n_levels towards
# 0 (5e-10 at |kappa| = 1 for order 14) and as the order grows (at order 40: 5e-2 at 6, 1e-5 at 10, 4e-12 at 30)
_RECURRENCE_KAPPA_MIN = 30.0
_KAPPA_OVERFLOW = 600.0   # exp(kappa) is finite to 709


def _recurrence_kappa_min(l_max, positive):
    """The ``|kappa|`` below which :func:`gaussian_J_l` integrates instead of recursing. The recurrence's error grows
    with the order (at order 64 it is 2e-6 of J_0 at kappa = -31 and 2e-4 at +31, at 96 it is 1e-3 at -60; held to
    1e-9 once ``|kappa|`` exceeds ``l_max^2 / 16``); quadrature takes over below it, up to the overflow of ``exp``
    for ``kappa > 0``."""
    bound = max(_RECURRENCE_KAPPA_MIN, int(l_max) ** 2 / 16.0)
    return min(bound, _KAPPA_OVERFLOW) if positive else bound


@functools.lru_cache(maxsize=None)
def gauss_legendre(n_nodes):
    """The ``n_nodes`` Gauss-Legendre nodes and weights on [-1, 1] (read-only; the eigenproblem is solved once)."""
    t, w = np.polynomial.legendre.leggauss(int(n_nodes))
    t.flags.writeable = False
    w.flags.writeable = False
    return t, w


@functools.lru_cache(maxsize=64)
def legendre_table(n_nodes, degrees):
    """``P_l(t)`` at the Gauss-Legendre nodes, shape ``(len(degrees), n_nodes)`` for a tuple of degrees (read-only)."""
    from scipy.special import eval_legendre
    t, _ = gauss_legendre(n_nodes)
    table = np.stack([eval_legendre(l, t) for l in degrees])
    table.flags.writeable = False
    return table


def _legendre_moments(along, across, n_levels, n_nodes):
    r"""``\int P_l(t) exp(along t^2 + across (1 - t^2)) dt`` for ``l = 0, 2, ..., 2 (n_levels - 1)``, by Gauss-Legendre
    on ``t``. With both exponents ``<= 0`` nothing overflows; the integrand is entire, so the error falls
    geometrically once the nodes outnumber about ``8 sqrt(|along - across|)`` (relative error below 1e-9 for
    ``n_nodes >= 32 + 8 sqrt(|along - across|)``, up to 700)."""
    t, w = gauss_legendre(n_nodes)
    weights = w * np.exp(along * t ** 2 + across * (1.0 - t ** 2))
    return legendre_table(n_nodes, tuple(2 * m for m in range(n_levels))) @ weights


def gaussian_kernel_rh(b, lambda_par, lambda_perp, sh_order=8):
    r"""Analytical RH coefficients for a z-aligned Gaussian kernel.

    For the signal E(θ) = exp(−b·λ_⊥) · exp(κ·cos²θ) with κ = −b·(λ_∥ − λ_⊥),
    the m=0 rotational harmonic coefficient at SH order l is

        kernel_rh[l//2] = 2π · √((2l+1)/(4π)) · exp(−b·λ_⊥) · J_l(κ)

    This replaces the 10-point angular-sampling approximation used in
    ``AnisotropicSignalModelProperties.rotational_harmonics_representation``.

    Parameters
    ----------
    b : float
        B-value in s/m².
    lambda_par : float
        Parallel diffusivity in m²/s.
    lambda_perp : float
        Perpendicular diffusivity in m²/s.  Pass 0.0 for C1Stick.
    sh_order : int, optional
        Maximum SH order (even). Default 8.

    Returns
    -------
    rh : ndarray, shape (sh_order//2 + 1,)
        Rotational harmonic coefficients.  Directly usable as
        ``kernel_rh`` in :func:`~dmipy.utils.spherical_convolution.sh_convolution`.
    """
    b = float(np.asarray(b).flat[0])
    lambda_par = float(np.asarray(lambda_par).flat[0])
    lambda_perp = float(np.asarray(lambda_perp).flat[0])
    kappa = -b * (lambda_par - lambda_perp)
    n_levels = sh_order // 2 + 1
    exp_factor = float(np.exp(-b * lambda_perp))
    if kappa > _KAPPA_OVERFLOW:
        # exp(kappa) overflows (the attenuation across is stronger than along, by e^-600 or more): the whole
        # kernel exp(-b lambda_perp) exp(kappa t^2) is formed in one exponent, which stays below 1
        J = _legendre_moments(-b * lambda_par, -b * lambda_perp, n_levels, 32 + int(math.ceil(8.0 * math.sqrt(kappa))))
        exp_factor = 1.0
    else:
        J = gaussian_J_l(kappa, l_max=sh_order)
    l_vals = np.arange(0, 2 * n_levels, 2, dtype=float)     # 0, 2, 4, ...
    rh = (2.0 * np.pi * np.sqrt((2 * l_vals + 1) / (4.0 * np.pi))
          * exp_factor * J)
    return rh


# ============================================================================
# Truncation of the spherical-harmonic inner product of a kernel with a Watson ODF
# ============================================================================

def gaussian_kernel_squared_integral(M_l2, pre_factor):
    r"""``\int E^2 d\Omega`` of the Gaussian kernel ``E(n) = pre_factor * exp(-n^T M_l2 n)``.

    ``E^2`` is the same kind of kernel (``M_l2 -> 2 M_l2``, ``pre_factor -> pre_factor**2``), and its integral is
    ``sqrt(4 pi)`` times its order-0 coefficient.
    """
    return math.sqrt(4.0 * math.pi) * float(
        gaussian_signal_lm(2.0 * np.asarray(M_l2, dtype=np.float64), float(pre_factor) ** 2, l_max=0)[0])


def _watson_zonal_integrals(kappa, orders):
    r"""``r_l = \int P_l(t) e^{kappa t^2} dt / \int e^{kappa t^2} dt`` for each even order in ``orders``, by
    Gauss-Legendre on ``t`` (exact for these entire integrands at the node count used, which grows with ``kappa``).

    ``r_l`` is the zonal coefficient of the Watson density relative to its order 0, so the density's Tournier
    coefficients are ``Y_lm(mu) r_l``. Quadrature has no recurrence to amplify rounding, unlike the upward
    recurrence in ``J_l(kappa) / J_0(kappa)``, which loses every digit above order ~24 at ``kappa`` ~ 1.
    """
    kappa = float(kappa)
    orders = tuple(int(l) for l in np.asarray(orders, dtype=int))
    n_nodes = 64 * math.ceil((400 + 4 * kappa) / 64.0)    # whole multiples of 64: few distinct, cached rules
    t, wt = gauss_legendre(n_nodes)
    e = np.exp(kappa * (t ** 2 - 1.0))               # no overflow at large kappa; the factor cancels in the ratio
    norm = float(np.sum(wt * e))
    return (legendre_table(n_nodes, orders) @ (wt * e)) / norm


def watson_zonal_ratios_stable(kappa, l_max):
    r"""The Watson density's zonal ratios ``r_l`` for ``l = 0, 2, ..., l_max`` (see :func:`watson_sh_stable`)."""
    return _watson_zonal_integrals(kappa, np.arange(0, int(l_max) + 1, 2))


def watson_sh_stable(mu_cart, kappa, l_max=8):
    r"""Tournier real SH coefficients of the Watson density about ``mu_cart``, shape ``((l_max+1)(l_max+2)/2,)``:
    ``Y_lm(mu) r_l`` with ``r_l`` from :func:`watson_zonal_ratios_stable`. The same numbers as
    ``dmipy_analytic.orientation.watson_sh`` where that one is accurate, and accurate at every order, concentration
    and axis, where its recurrence is not."""
    from dmipy_analytic.harmonics import real_sh
    mu_cart = np.asarray(mu_cart, dtype=np.float64)
    Y_mu = real_sh(int(l_max), (mu_cart / np.linalg.norm(mu_cart))[None, :])[0]
    r = watson_zonal_ratios_stable(kappa, l_max)
    return Y_mu * np.repeat(r, [2 * l + 1 for l in range(0, int(l_max) + 1, 2)])


# The orders up to which a Watson or Bingham density's energy is known (by quadrature); beyond it the density's tail is
# below any tolerance the truncation bound admits for the concentrations of the declared range (odi 0.02 and up).
DENSITY_TOP_ORDER = 160


_BINGHAM_CACHE: collections.OrderedDict[tuple[float, float], np.ndarray] = collections.OrderedDict()     # (k1, k2) -> the coefficients to the highest order asked so far
_BINGHAM_CACHE_SIZE = 32
_BINGHAM_LOCK = threading.Lock()


def _bingham_canonical_sh_compute(k1, k2, l_max):
    # the integrand is a polynomial of degree l_max times an entire function of width ~ 1 / sqrt(k1 + k2) in t, even in t:
    # Gauss-Legendre on t > 0 (whole multiples of 32 nodes of the full rule: few distinct, cached rules)
    n_nodes = 32 * int(math.ceil((l_max + 9.0 * math.sqrt(k1 + k2 + 1.0) + 48.0) / 64.0)) * 2
    t, w = gauss_legendre(n_nodes)
    t, w = t[n_nodes // 2:], 2.0 * w[n_nodes // 2:]
    n_nodes = len(t)
    s2 = 1.0 - t ** 2
    a = -0.5 * (k1 + k2) * s2
    b = 0.5 * (k2 - k1) * s2
    absb = np.abs(b)
    ms = np.arange(0, l_max + 1, 2)
    # exp(A) I_q(B) = exp(A + |B|) ive(q, B): A + |B| <= 0, so nothing overflows
    weight = w * np.exp(a + absb)
    bessel = np.stack([ive(int(m) // 2, b) for m in ms])             # (n_m, n_nodes)
    partition = 2.0 * np.pi * float(np.dot(weight, bessel[0]))
    F = bessel * weight * (2.0 * np.pi / partition)
    F[1:] *= math.sqrt(2.0)                                            # the real basis: sqrt(2) cos(m phi) for m > 0
    # normalised associated Legendre lambda_l^m(t) = sqrt((2l+1)/(4 pi) (l-m)!/(l+m)!) P_l^m(t) for every even m at once
    sin_theta = np.sqrt(np.maximum(s2, 0.0))
    diagonal = np.empty((len(ms), n_nodes))
    value = np.full(n_nodes, 1.0 / math.sqrt(4.0 * math.pi))
    cursor = 0
    for m in range(0, l_max + 1):
        if m > 0:
            value = value * math.sqrt((2.0 * m + 1.0) / (2.0 * m)) * sin_theta
        if m % 2 == 0:
            diagonal[cursor] = value
            cursor += 1
    n_coef = (l_max + 1) * (l_max + 2) // 2
    sh = np.zeros(n_coef)
    previous = np.zeros((len(ms), n_nodes))          # lambda_{l-1}^m
    before = np.zeros((len(ms), n_nodes))            # lambda_{l-2}^m
    start = 0
    for l in range(0, l_max + 1):
        current = np.zeros_like(previous)
        k = (l + 1) // 2                              # the even m < l: a prefix of ms, by the recurrence
        if k:
            m = ms[:k].astype(float)
            a_lm = np.sqrt((4.0 * l * l - 1.0) / (l * l - m * m))
            b_lm = np.sqrt(np.maximum((l - 1.0) ** 2 - m * m, 0.0) / (4.0 * (l - 1.0) ** 2 - 1.0)) if l > 1 else 0.0 * m
            current[:k] = a_lm[:, None] * (t * previous[:k] - b_lm[:, None] * before[:k])
        if l % 2 == 0:
            current[l // 2] = diagonal[l // 2]        # m = l
            # the coefficient of (l, m) sits at start + l + m in the Tournier layout of order l
            row = np.sum(F[: l // 2 + 1] * current[: l // 2 + 1], axis=1)
            sh[start + l + ms[: l // 2 + 1]] = row
            start += 2 * l + 1
        before, previous = previous, current
    sh.flags.writeable = False
    return sh


def _natural_top(k1, k2):
    """The even order above which a Bingham density's energy is below 1e-30 (it falls as ``exp(-l^2 / 2 kappa)``, with
    ``kappa`` the larger concentration), at most :data:`DENSITY_TOP_ORDER`."""
    return min(DENSITY_TOP_ORDER, 2 * int(math.ceil((8.0 + 12.0 * math.sqrt(max(float(k1), float(k2), 0.0))) / 2.0)))


def _order_of(n_coef):
    """The ``l_max`` of a coefficient vector of length ``(l_max + 1)(l_max + 2) / 2``."""
    return int(round((math.sqrt(8.0 * n_coef + 1.0) - 3.0) / 2.0))


def bingham_canonical_sh_stable(k1, k2, l_max=8):
    r"""The Tournier real coefficients of the Bingham density ``exp(-k1 x^2 - k2 y^2) / Z`` (pose axis ``z``), as
    ``dmipy_analytic.orientation.bingham_canonical_sh``, accurate at every order.

    The analytic one integrates on 32 Gauss-Legendre nodes: above order ~30 its coefficients are aliased, a tail of
    ``3e-4`` of energy at order 40 where the density has ``3e-10`` (concentration 32). Here the nodes grow with the
    order and the concentration (``2 l_max + 96 + 8 sqrt(k1 + k2 + 1)``, entire integrand), and the normalised
    associated Legendre functions are formed by their recurrence, which neither overflows nor loses digits.
    """
    k1, k2, l_max = float(k1), float(k2), int(l_max)
    n_coef = (l_max + 1) * (l_max + 2) // 2
    key = (k1, k2)
    with _BINGHAM_LOCK:
        held = _BINGHAM_CACHE.get(key)
        if held is not None and len(held) >= n_coef:          # the layout is by increasing order: a prefix is the lower order
            _BINGHAM_CACHE.move_to_end(key)
            return held[:n_coef]
    sh = _bingham_canonical_sh_compute(k1, k2, l_max)
    with _BINGHAM_LOCK:
        _BINGHAM_CACHE[key] = sh
        _BINGHAM_CACHE.move_to_end(key)
        while len(_BINGHAM_CACHE) > _BINGHAM_CACHE_SIZE:
            _BINGHAM_CACHE.popitem(last=False)
    return sh


def bingham_sh_stable(frame, kappa, l_max=8):
    r"""``dmipy_analytic.orientation.bingham_sh`` with :func:`bingham_canonical_sh_stable` (the frame's third column is
    the pose axis; ``kappa = (k1, k2)`` the concentrations about its first two columns)."""
    from dmipy_analytic.harmonics import wigner_blocks
    R = np.asarray(frame, np.float64).reshape(3, 3)
    c = bingham_canonical_sh_stable(float(kappa[0]), float(kappa[1]), l_max)
    blocks = wigner_blocks(int(l_max), R[None])
    out, counter = np.zeros_like(c), 0
    for l in range(0, int(l_max) + 1, 2):
        n_in_order = 2 * l + 1
        out[counter:counter + n_in_order] = blocks[l][0] @ c[counter:counter + n_in_order]
        counter += n_in_order
    return out


def bingham_energy_per_order(k1, k2, l_max=DENSITY_TOP_ORDER):
    r"""The squared norm of each even order ``0, 2, ..., l_max`` of the Bingham density ``exp(-k1 x^2 - k2 y^2) / Z``
    (a rotation leaves it unchanged): the Bingham counterpart of the Watson ``(2l+1) r_l^2 / 4 pi``. Orders above the
    one where the energy is below 1e-30 (:func:`_natural_top`) are exactly 0 here."""
    l_max = int(l_max)
    c = bingham_canonical_sh_stable(k1, k2, min(l_max, _natural_top(k1, k2)))
    energy = np.zeros(l_max // 2 + 1)
    start = 0
    for index, order in enumerate(range(0, _order_of(len(c)) + 1, 2)):
        n = 2 * order + 1
        energy[index] = float(np.sum(c[start:start + n] ** 2))
        start += n
    return energy


def watson_tail_energy(kappa, l_max, l_top=160):
    r"""``W(L) = \sum_{l > L} \sum_m w_{lm}^2``: the squared norm of the part of the Watson density
    ``w = exp(kappa (mu.n)^2) / Z`` (``\int w d\Omega = 1``) above harmonic order ``l_max``.

    A rotation leaves each order's norm unchanged, so with ``mu`` along z only the zonal coefficients count,
    ``w_{l0} = sqrt((2l+1)/(4 pi)) r_l`` (:func:`watson_zonal_ratios_stable`), summed directly over the even orders
    ``L < l <= l_top``. Summing the tail, not subtracting the head from ``\int w^2``, keeps it accurate far below 1e-8.
    """
    orders = np.arange(int(l_max) + 2, l_top + 1, 2)
    if orders.size == 0:
        return 0.0
    r = _watson_zonal_integrals(kappa, orders)
    return float(np.sum((2.0 * orders + 1.0) / (4.0 * math.pi) * r ** 2))


def truncation_bound(E_lm, E_squared_integral, tail_energy, l_max):
    r"""A bound, per measurement, on the error of truncating ``S = \int E w d\Omega = sum_lm E_lm w_lm`` at order
    ``l_max``, for a density ``w`` whose energy above ``l_max`` is ``tail_energy`` (``W(L) = sum_{l > L} sum_m w_lm^2``).

    Cauchy-Schwarz on the orders above ``l_max``: ``|S - S_L| <= sqrt(W(L) R(L))`` with
    ``R(L) = \int E^2 d\Omega - \sum_{l <= L} \sum_m E_lm^2`` (Parseval). It holds for any square-integrable kernel and
    density and needs only ``E_lm`` up to ``l_max`` and ``\int E^2``. This is the one bound of the Watson and the Bingham
    density alike (:func:`watson_truncation_bound` is its Watson form).

    Parameters
    ----------
    E_lm : ndarray, shape (n_m, (l_max + 1) (l_max + 2) / 2)
        The kernel's Tournier coefficients up to ``l_max``.
    E_squared_integral : array_like, shape (n_m,)
        ``\int E^2 d\Omega`` of each measurement.
    tail_energy : float
        ``W(l_max)``, the squared norm of the density above order ``l_max``.

    Returns
    -------
    bound : ndarray, shape (n_m,)

    The remainder ``R`` is a difference of two numbers of order one, so the bound has a floor of about
    ``sqrt(W 64 eps int E^2)`` ~ 1e-7 from round-off; a tolerance below :data:`MIN_TRUNCATION_TOLERANCE` is not resolvable.
    """
    E_lm = np.atleast_2d(np.asarray(E_lm, dtype=np.float64))
    n_coef = (int(l_max) + 1) * (int(l_max) + 2) // 2
    if E_lm.shape[1] != n_coef:
        raise ValueError(f"E_lm has {E_lm.shape[1]} coefficients per measurement, l_max={l_max} needs {n_coef}")
    total = np.asarray(E_squared_integral, dtype=np.float64)
    # the Parseval remainder is a difference of order-one sums: add its float64 rounding allowance
    remainder = np.maximum(total - np.sum(E_lm ** 2, axis=1), 0.0) + 64.0 * np.finfo(np.float64).eps * total
    return np.sqrt(float(tail_energy) * remainder)


def watson_truncation_bound(E_lm, E_squared_integral, kappa, l_max):
    r""":func:`truncation_bound` for a Watson density ``w = exp(kappa (mu.n)^2) / Z`` of concentration ``kappa``, its tail
    energy :func:`watson_tail_energy`."""
    return truncation_bound(E_lm, E_squared_integral, watson_tail_energy(kappa, l_max), l_max)


# the smallest truncation tolerance the Parseval remainder resolves in float64 (a difference of two order-one sums)
MIN_TRUNCATION_TOLERANCE = 1e-7
