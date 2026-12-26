r"""The MAP-MRI function basis of the diffusion signal, its closed-form functionals and its Laplacian matrix.

Everything here is derived from the definitions of Ozarslan et al. 2013 (the basis) and Fick et al. 2016 (the Laplacian
norm as a regulariser) and written out below; a test checks every formula by quadrature of the basis itself.

Conventions (SI: q in 1/m, lengths in m, the signal dimensionless)
-----------------------------------------------------------------
* The signal is the Fourier transform of the mean displacement propagator ``P`` (the average propagator at one diffusion
  time), with the ``2 pi`` in the exponent, so that ``q = gamma G delta / (2 pi)`` is a spatial frequency:

      E(q) = \int P(r) exp(+2 pi i q.r) dr ,      P(r) = \int E(q) exp(-2 pi i q.r) dq .

  ``E(0) = 1`` is the normalisation of ``P``. A Gaussian ``P`` of per-axis standard deviation ``u`` has
  ``E(q) = exp(-2 pi^2 u^2 q^2)``; with ``b = 4 pi^2 q^2 tau`` and ``tau = Delta - delta/3`` this is
  ``exp(-b D)`` for ``u^2 = 2 D tau``.

* The scale ``u = (u_x, u_y, u_z)`` (metres) is the standard deviation of the Gaussian that is the first function; the
  basis is a tensor product, so each axis has its own scale. Isotropic scaling is ``u_x = u_y = u_z``. The axes are
  those of a frame whose columns (``rotation``) are given in the laboratory frame; the third axis, z, is *the axis*
  of RTAP and RTPP (give it the principal diffusion direction, the largest scale).

One axis
--------
With the Hermite polynomials ``H_n`` (physicists') and ``y = 2 pi u q``:

    phi_n(q; u) = i^{-n} / sqrt(2^n n!) * H_n(y) exp(-y^2 / 2)  =  i^{-n} g_n(y) ,

``g_n = H_n e^{-y^2/2} / sqrt(2^n n!) = pi^{1/4} psi_n`` where ``psi_n`` is the orthonormal Hermite function
(``\int psi_n psi_m dy = delta_nm``), which obeys

    psi_{n+1} = sqrt(2/(n+1)) y psi_n - sqrt(n/(n+1)) psi_{n-1}                         (recurrence)
    psi_n'    = sqrt(n/2) psi_{n-1} - sqrt((n+1)/2) psi_{n+1}                           (ladder)

``phi_0 = exp(-2 pi^2 u^2 q^2)`` is the Gaussian. Because the Hermite functions are eigenfunctions of the Fourier
transform, the propagator of ``phi_n`` is

    psi^P_n(r; u) = int phi_n(q) exp(-2 pi i q r) dq = (-1)^n H_n(r/u) exp(-r^2/(2u^2)) / (sqrt(2^n n!) sqrt(2 pi) u) .

Three axes, the order
---------------------
    Phi_{n1 n2 n3}(q) = phi_{n1}(q_x; u_x) phi_{n2}(q_y; u_y) phi_{n3}(q_z; u_z) ,    q_k = e_k . q  in the frame.

``Phi`` is real for ``N = n1 + n2 + n3`` even (the phase is ``i^{-N} = (-1)^{N/2}``) and the signal is even,
``E(-q) = E(q)``, so only even ``N`` enter: the basis of order ``order`` (even) is all ``n`` with ``N <= order``, in
the order of ``N`` and then lexicographic: ``(order+2)(order+4)(2 order+3)/24`` functions (22 at order 4, 50 at order 6).
An odd ``N`` is odd in ``q`` and complex, and is refused.

Values at the origin (used by the constraint E(0) = 1 and by the closed forms). For even ``n``,
``a_n = phi_n(0) = sqrt(n!) / (2^{n/2} (n/2)!) > 0``; ``phi_n(0) = 0`` for odd ``n``; and
``psi^P_n(0; u) = (-1)^{n/2} a_n / (sqrt(2 pi) u)``. A term of the sum is therefore zero unless all three ``n_k`` are even.

Functionals of the coefficients ``c`` (``E = sum_n c_n Phi_n``)
---------------------------------------------------------------
    RTOP = P(0)                 = (2 pi)^{-3/2} / (u_x u_y u_z) * sum c_n  prod_k (-1)^{n_k/2} a_{n_k}
    RTAP = int P(0, 0, z) dz    = (2 pi)^{-1}   / (u_x u_y)     * sum c_n  (-1)^{(n1+n2)/2} a_{n1} a_{n2} a_{n3}
    RTPP = int P(x, y, 0) dx dy = (2 pi)^{-1/2} / u_z           * sum c_n  a_{n1} a_{n2} (-1)^{n3/2} a_{n3}
    MSD  = int r^2 P dr = -(1 / 4 pi^2) Laplacian_q E (0) = sum c_n sum_k u_k^2 m_{n_k} prod_{j != k} a_{n_j}

(sums over the even-``n`` terms), with ``m_n = -(-1)^{n/2} g_n''(0)`` and ``g_n''(0)`` read off the ladder relation.
RTOP is in 1/m^3, RTAP in 1/m^2, RTPP in 1/m, MSD in m^2. For a cylinder of radius R at short pulses and long times
the projected propagator is the uniform disk, so ``RTAP = 1 / (pi R^2)``; an axon radius is ``R = 1 / sqrt(pi RTAP)``.

The Laplacian norm (Fick 2016)
------------------------------
    U(c) = int |Laplacian_q E(q)|^2 dq = c' R c ,        = 16 pi^4 int r^4 P(r)^2 dr  (Parseval)

with ``Laplacian_q = d_x^2 + d_y^2 + d_z^2`` and

    R_{nm} = sum_{a, b in {x,y,z}} prod_k  J^{p_k r_k}_{n_k m_k}(u_k) ,      p_k = 2 [k = a],  r_k = 2 [k = b] ,

``J^{pr}_{nm}(u) = int phi_n^{(p)}(q) phi_m^{(r)}(q) dq`` (derivatives in ``q``, no complex conjugate: ``Phi`` is real).
One axis, with ``s = 2 pi u``, the ladder relation and the orthonormality of ``psi_n`` give, in closed form,

    J^{pr}_{nm}(u) = (-1)^{(n+m)/2} sqrt(pi) s^{p+r-1} * < D^p e_n , D^r e_m >      (n + m even, else 0)

where ``D`` is the matrix of ``d/dy`` on the ``psi`` basis (``D[n-1,n] = sqrt(n/2)``, ``D[n+1,n] = -sqrt((n+1)/2)``)
and ``<,>`` the plain inner product. The scale enters only as a power of ``s``, so
``R = sum_{ab} w_ab(u) B_ab`` with nine matrices ``B_ab`` that depend on the order alone and nine scalars
``w_ab = prod_k s_k^{p_k + r_k - 1}``: ``R`` of any number of voxels costs a weighted sum.

Joining other bases in this package
-----------------------------------
The time dimension of the 2015 framework (an exponential-Laguerre basis over the diffusion time) joins as a second
factor: ``Phi(q, t) = Phi_space(q; u(t)) x T_k(t)``, the columns the product of the two index sets, the Laplacian matrix
``R_space (x) M_time + ...`` (a Kronecker sum of the space matrix of this module with the time matrix). Nothing of it is built here; the fit
below assumes one diffusion time.
"""
import numpy as np
from scipy.special import gammaln

__all__ = ['mapmri_indices', 'mapmri_n_coefficients', 'mapmri_basis', 'mapmri_basis_at_origin',
           'laplacian_matrix', 'laplacian_norm', 'rtop', 'rtap', 'rtpp', 'msd', 'rtap_radius',
           'propagator_1d']


def mapmri_n_coefficients(order):
    """Number of basis functions of an even ``order``."""
    order = _check_order(order)
    return (order + 2) * (order + 4) * (2 * order + 3) // 24


def _check_order(order):
    if int(order) != order or order < 0 or order % 2:
        raise ValueError(f"odd_order: the MAP-MRI order must be an even integer >= 0 (the signal is even in q, so only "
                         f"even N = n1 + n2 + n3 enter); got {order!r}")
    return int(order)


def mapmri_indices(order):
    """``(K, 3)`` integer array of ``(n1, n2, n3)``, every triple with even ``N <= order``, ordered by N, then lexicographic."""
    order = _check_order(order)
    rows = [(i, j, N - i - j) for N in range(0, order + 1, 2) for i in range(N + 1) for j in range(N - i + 1)]
    return np.array(rows, dtype=int)


def _hermite_functions(y, n_max):
    """``g_n(y) = H_n(y) exp(-y^2/2) / sqrt(2^n n!)`` for ``n = 0..n_max``: shape ``y.shape + (n_max+1,)`` (the recurrence)."""
    g = np.empty(y.shape + (n_max + 1,))
    g[..., 0] = np.exp(-0.5 * y * y)
    if n_max >= 1:
        g[..., 1] = np.sqrt(2.0) * y * g[..., 0]
    for n in range(1, n_max):
        g[..., n + 1] = np.sqrt(2.0 / (n + 1)) * y * g[..., n] - np.sqrt(n / (n + 1.0)) * g[..., n - 1]
    return g


def _frame(q, rotation):
    q = np.asarray(q, float)
    if rotation is None:
        return q
    return np.einsum('...mi,...ik->...mk', q, np.asarray(rotation, float))


def mapmri_basis(q, order, scales, rotation=None):
    """The design matrix ``Phi`` of the MAP-MRI basis: ``(..., M, K)``.

    ``q`` (..., M, 3) in 1/m (the laboratory frame); ``scales`` (..., 3) in m; ``rotation`` (..., 3, 3), its columns the
    basis axes in the laboratory frame (None: the identity). The leading dimensions broadcast, so a design per voxel is
    one call."""
    order = _check_order(order)
    scales = np.asarray(scales, float)
    if np.any(~(scales > 0)):
        raise ValueError("scales: every MAP-MRI scale must be positive (metres)")
    idx = mapmri_indices(order)
    qf = _frame(q, rotation)
    y = 2.0 * np.pi * scales[..., None, :] * qf
    g = [_hermite_functions(y[..., k], order) for k in range(3)]          # three (..., M, order+1)
    sign = (-1.0) ** (idx.sum(axis=1) // 2)                               # i^{-N}
    return sign * g[0][..., idx[:, 0]] * g[1][..., idx[:, 1]] * g[2][..., idx[:, 2]]


def _a(n):
    """phi_n(0) for even n (0 for odd n)."""
    n = np.asarray(n)
    out = np.zeros(n.shape)
    even = n % 2 == 0
    ne = n[even].astype(float)
    out[even] = np.exp(0.5 * gammaln(ne + 1) - 0.5 * ne * np.log(2.0) - gammaln(ne / 2 + 1))
    return out


def mapmri_basis_at_origin(order):
    """``Phi(q = 0)``, ``(K,)``: the row that the constraint ``E(0) = 1`` is on (independent of the scales)."""
    idx = mapmri_indices(order)
    return np.prod(_a(idx), axis=1)


def _ladder(size):
    """The matrix of d/dy on the first ``size`` orthonormal Hermite functions (columns are the arguments)."""
    D = np.zeros((size, size))
    for n in range(1, size):
        D[n - 1, n] = np.sqrt(n / 2.0)
    for n in range(size - 1):
        D[n + 1, n] = -np.sqrt((n + 1) / 2.0)
    return D


def _g_at_zero(size):
    g = np.zeros(size)
    g[0] = 1.0
    for n in range(1, size - 1):
        g[n + 1] = -np.sqrt(n / (n + 1.0)) * g[n - 1]
    return g


def _second_moment_table(order):
    """``m_n`` for n = 0..order: the second moment of the propagator of ``phi_n`` in units of u^2 (even n; else 0)."""
    D = _ladder(order + 3)
    D2 = D @ D
    g2 = (_g_at_zero(order + 3) @ D2)[:order + 1]        # g_n''(0) = sum_j D2[j, n] g_j(0)
    n = np.arange(order + 1)
    m = -((-1.0) ** (n // 2)) * g2
    m[n % 2 == 1] = 0.0
    return m


def _origin_weights(order):
    """The u-free coefficient weights of the four functionals: rtop0, rtap0, rtpp0 ``(K,)`` and msd0 ``(3, K)``."""
    idx = mapmri_indices(order)
    a = _a(idx)                                           # (K, 3)
    s = (-1.0) ** (idx // 2) * (idx % 2 == 0)             # (-1)^{n/2}, 0 for odd n (a is already 0 there)
    rtop0 = np.prod(s * a, axis=1)
    rtap0 = s[:, 0] * a[:, 0] * s[:, 1] * a[:, 1] * a[:, 2]
    rtpp0 = a[:, 0] * a[:, 1] * s[:, 2] * a[:, 2]
    m = _second_moment_table(order)[idx]                  # (K, 3)
    msd0 = np.stack([m[:, k] * np.prod(np.delete(a, k, axis=1), axis=1) for k in range(3)])
    return rtop0, rtap0, rtpp0, msd0


def _order_of(coefficients):
    K = np.shape(coefficients)[-1]
    for order in range(0, 40, 2):
        if mapmri_n_coefficients(order) == K:
            return order
    raise ValueError(f"coefficients: {K} is not the number of functions of any even MAP-MRI order")


def _prep(coefficients, scales):
    c = np.asarray(coefficients, float)
    u = np.asarray(scales, float)
    return c, u, _order_of(c)


def rtop(coefficients, scales):
    """Return-to-origin probability P(0), 1/m^3."""
    c, u, order = _prep(coefficients, scales)
    return (c @ _origin_weights(order)[0]) / ((2 * np.pi) ** 1.5 * np.prod(u, axis=-1))


def rtap(coefficients, scales):
    """Return-to-axis probability (the axis is the third basis axis), 1/m^2. Rests on short pulses and long times."""
    c, u, order = _prep(coefficients, scales)
    return (c @ _origin_weights(order)[1]) / (2 * np.pi * u[..., 0] * u[..., 1])


def rtpp(coefficients, scales):
    """Return-to-plane probability (the plane normal is the third basis axis), 1/m."""
    c, u, order = _prep(coefficients, scales)
    return (c @ _origin_weights(order)[2]) / (np.sqrt(2 * np.pi) * u[..., 2])


def msd(coefficients, scales):
    """Mean square displacement, m^2."""
    c, u, order = _prep(coefficients, scales)
    w = _origin_weights(order)[3]                         # (3, K)
    return sum(u[..., k] ** 2 * (c @ w[k]) for k in range(3))


def rtap_radius(rtap_value):
    """Cylinder radius (m) from RTAP: ``R = 1 / sqrt(pi RTAP)``; NaN where RTAP is not positive."""
    r = np.asarray(rtap_value, float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(r > 0, 1.0 / np.sqrt(np.pi * np.where(r > 0, r, 1.0)), np.nan)


def propagator_1d(n, r, u):
    """The propagator of one axis function: ``(-1)^n H_n(r/u) exp(-r^2/(2u^2)) / (sqrt(2^n n!) sqrt(2 pi) u)`` (for checks)."""
    r = np.asarray(r, float)
    g = _hermite_functions(r / u, int(n))[..., int(n)]
    return (-1.0) ** int(n) * g / (np.sqrt(2 * np.pi) * u)


def _laplacian_templates(order):
    """The nine order-only matrices ``B_ab`` (K, K) and the exponents ``e_ab (3,)`` of ``s_k`` in the weight ``w_ab``."""
    idx = mapmri_indices(order)
    D = _ladder(order + 3)
    D2 = D @ D
    sel = slice(0, order + 1)
    # <D^p e_n, D^r e_m> for the four (p, r) pairs, over n, m = 0..order
    I = np.eye(order + 3)[:, sel]
    pair = {(0, 0): I.T @ I, (2, 0): D2[:, sel].T @ I, (0, 2): I.T @ D2[:, sel], (2, 2): D2[:, sel].T @ D2[:, sel]}
    n = np.arange(order + 1)
    parity = (n[:, None] + n[None, :]) % 2 == 0
    phase = np.where(parity, (-1.0) ** ((n[:, None] + n[None, :]) // 2), 0.0)
    one = {k: np.sqrt(np.pi) * phase * v for k, v in pair.items()}        # without the power of s
    B, exps = [], []
    for a in range(3):
        for b in range(3):
            M = np.ones((len(idx), len(idx)))
            e = np.zeros(3)
            for k in range(3):
                p, r = 2 * (k == a), 2 * (k == b)
                M = M * one[(p, r)][np.ix_(idx[:, k], idx[:, k])]
                e[k] = p + r - 1
            B.append(M)
            exps.append(e)
    return np.array(B), np.array(exps)


_TEMPLATES: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def laplacian_matrix(order, scales):
    """The regularisation matrix ``R`` of ``U(c) = c' R c`` (see the module docstring): ``(..., K, K)`` for ``scales`` ``(..., 3)`` in m."""
    order = _check_order(order)
    if order not in _TEMPLATES:
        _TEMPLATES[order] = _laplacian_templates(order)
    B, exps = _TEMPLATES[order]
    s = 2 * np.pi * np.asarray(scales, float)
    w = np.prod(s[..., None, :] ** exps, axis=-1)                         # (..., 9)
    return np.einsum('...t,tij->...ij', w, B)


def laplacian_norm(coefficients, scales):
    """``U = int |Laplacian_q E|^2 dq = c' R c`` (m), per leading index of ``coefficients``."""
    c, u, order = _prep(coefficients, scales)
    R = laplacian_matrix(order, u)
    return np.einsum('...i,...ij,...j->...', c, R, c)
