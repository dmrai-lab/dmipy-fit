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

Space and time in one basis (Fick et al. 2015, 2018)
-----------------------------------------------------
The signal over q *and* the diffusion time ``tau`` is the product of the spatial functions above, **at one fixed scale
u** (the time dependence of the width is carried by the time factor, not by ``u``), with a Laguerre function of ``tau``:

    T_k(tau; u_t) = exp(-u_t tau / 2) L_k(u_t tau) ,       E(q, tau) = sum_{i, k} c_{ik} Phi_i(q; u) T_k(tau) ,

``L_k`` the Laguerre polynomials. With ``x = u_t tau`` the functions ``f_k = e^{-x/2} L_k`` are orthonormal on (0, inf),
``int f_j f_k dx = delta_jk`` (so ``int T_j T_k dtau = delta_jk / u_t``), and ``L_k' = -sum_{j<k} L_j`` gives the
derivative **inside the span**, exactly:

    f_k' = -f_k / 2 - sum_{j<k} f_j        i.e.  D[j, k] = -1/2 (j = k),  -1 (j < k),  0 (j > k) ,       d/dtau = u_t D .

``T_k(0) = 1`` for every ``k``. The coefficients are one vector, index ``i * n_t + k`` (space-major, ``n_t = time_order + 1``).

*Time matrices* (closed form, ``p, r`` in {0, 2} the orders of derivative): ``M^{pr}_{jk} = int T_j^{(p)} T_k^{(r)} dtau
= u_t^{p + r - 1} (D^p)' D^r`` -- upper-triangular products of small matrices, no truncation error.

*Space matrices* (the same one-axis integrals as the Laplacian above): the Gram matrix ``G_ij = int Phi_i Phi_j dq``
(``p = r = 0``) and ``C_ij = int Phi_i Laplacian_q Phi_j dq`` (``p = 0, r = 2`` on one axis, summed over the axis).

*The Laplacian over space and time*. The regulariser is the norm of the Laplacian of the 4D function,

    U(c) = int int ( Laplacian_q E + kappa d^2E/dtau^2 )^2 dq dtau = c' R c ,

``kappa`` (m^2 s^2) turning a curvature in time into one in q; the default is ``(2 pi u_bar / u_t)^2`` with ``u_bar`` the
geometric mean of the three scales: one natural unit of each. Expanding the square, the matrix is a sum of Kronecker products

    R = R_space (x) M^{00} + kappa (C' (x) M^{02} + C (x) M^{20}) + kappa^2 G (x) M^{22} ,

``R_space`` the Laplacian matrix of one diffusion time above. Each factor is checked by quadrature in the tests.

*The condition E(q = 0, tau) = 1 for every tau*. At ``q = 0`` the signal is ``E_0(tau) = e^{-u_t tau/2} sum_k g_k L_k(u_t tau)``
with ``g_k = sum_i a_i c_{ik}`` (``a_i = Phi_i(0)``): a polynomial times a decaying exponential. It cannot be 1 for all
``tau``, whatever the coefficients (``1 = e^{-u_t tau/2} p(tau)`` has no polynomial solution), so the condition is **not**
expressible exactly in this basis. What is imposed: ``E_0(tau_p) = 1`` at the measured diffusion times ``tau_p`` as linear
equalities on ``g`` (exact when there are no more times than time functions); with more times than time functions ``g`` is
pinned to the least-squares fit of 1 at the measured times, and the leftover ``max |E_0(tau) - 1|`` over the measured range
is reported by the fit. ``E(q, tau = 0) = 1`` (the propagator is a delta at ``tau = 0``) is likewise a function that is not in the span
(a constant in ``q``, not square integrable), so it is not imposed; the basis gives ``E(q, 0) = sum_i (sum_k c_{ik}) Phi_i(q)``.

*The indices at a time*: the spatial coefficients at ``tau`` are ``c_i(tau) = sum_k c_{ik} T_k(tau)``, and the spatial closed
forms (RTOP, RTAP, RTPP, MSD above) apply to them, giving the indices as functions of ``tau``.

*What free water gives back* (``test_free_water_over_space_and_time_...``: noise-free, b to 11 ms/um^2 at every one of four times
from 20 to 45 ms, time order 2, weight by cross-validation): the signal is reproduced to 0.0023 and the mean square displacement
to 1 per cent, but RTOP is 1.00, 1.08, 1.07, 1.10 of the exact value at order 6 and 1.04, 1.17, 1.22, 1.34 at order 8, so a higher
order makes it worse. That is the method (one scale for all times, and an integral beyond the last measured q), not the code;
the mean square displacement is the safe index here, RTOP is not.

One dimension, complex signal
-----------------------------
The signal of one axis, ``E(q)`` with ``E(-q) = conj E(q)`` for a real propagator, in the functions ``phi_n(q; u)`` above
for every ``n = 0..N`` (odd ``n`` too): ``phi_n`` is real for even ``n`` and imaginary for odd ``n``, and the coefficients are real
(the propagator ``sum c_n psi^P_n`` is real). The design matrix is therefore complex, the real part is the even columns and the
imaginary part the odd ones, and least squares on the complex signal with real coefficients separates into an even and an odd problem.

"""
import numpy as np
from scipy.special import gammaln

__all__ = ['mapmri_indices', 'mapmri_n_coefficients', 'mapmri_basis', 'mapmri_basis_at_origin',
           'laplacian_matrix', 'laplacian_norm', 'rtop', 'rtap', 'rtpp', 'msd', 'rtap_radius',
           'propagator_1d', 'gram_matrix', 'laplacian_cross_matrix', 'time_functions', 'time_matrices',
           'time_n_functions', 'default_kappa', 'spacetime_basis', 'spacetime_basis_at_origin', 'spacetime_laplacian_matrix',
           'spacetime_laplacian_norm', 'spacetime_coefficients_at', 'spacetime_indices', 'spacetime_origin_constraint',
           'origin_signal_at', 'basis_1d', 'propagator_1d_sum', 'rtop_1d', 'msd_1d']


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


def _axis_pairs(order):
    """The one-axis tables ``one[(p, r)][n, m] = J^{pr}_{nm}`` without its power of ``s`` (n, m = 0..order)."""
    D = _ladder(order + 3)
    D2 = D @ D
    sel = slice(0, order + 1)
    # <D^p e_n, D^r e_m> for the four (p, r) pairs, over n, m = 0..order
    I = np.eye(order + 3)[:, sel]
    pair = {(0, 0): I.T @ I, (2, 0): D2[:, sel].T @ I, (0, 2): I.T @ D2[:, sel], (2, 2): D2[:, sel].T @ D2[:, sel]}
    n = np.arange(order + 1)
    parity = (n[:, None] + n[None, :]) % 2 == 0
    phase = np.where(parity, (-1.0) ** ((n[:, None] + n[None, :]) // 2), 0.0)
    return {k: np.sqrt(np.pi) * phase * v for k, v in pair.items()}


def _templates_of(order, terms):
    """For ``terms`` a list of ``(p, r)`` triples (one pair per axis): the matrices ``prod_k one[(p_k, r_k)]`` over the
    index set, ``(T, K, K)``, and the exponents ``p_k + r_k - 1`` of ``s_k`` in the weight, ``(T, 3)``."""
    idx = mapmri_indices(order)
    one = _axis_pairs(order)
    B, exps = [], []
    for pr in terms:
        M = np.ones((len(idx), len(idx)))
        for k in range(3):
            M = M * one[pr[k]][np.ix_(idx[:, k], idx[:, k])]
        B.append(M)
        exps.append([p + r - 1 for p, r in pr])
    return np.array(B), np.array(exps, float)


def _laplacian_templates(order):
    """The nine order-only matrices ``B_ab`` (K, K) and the exponents ``e_ab (3,)`` of ``s_k`` in the weight ``w_ab``."""
    return _templates_of(order, [tuple((2 * (k == a), 2 * (k == b)) for k in range(3)) for a in range(3) for b in range(3)])


def _gram_templates(order):
    return _templates_of(order, [((0, 0),) * 3])


def _cross_templates(order):
    """``C_ij = int Phi_i Laplacian Phi_j``: the Laplacian on the second function, summed over the axis."""
    return _templates_of(order, [tuple((0, 2 * (k == b)) for k in range(3)) for b in range(3)])


_TEMPLATES: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
_MAKERS = {'laplacian': _laplacian_templates, 'gram': _gram_templates, 'cross': _cross_templates}


def _weighted(kind, order, scales):
    order = _check_order(order)
    if (kind, order) not in _TEMPLATES:
        _TEMPLATES[(kind, order)] = _MAKERS[kind](order)
    B, exps = _TEMPLATES[(kind, order)]
    s = 2 * np.pi * np.asarray(scales, float)
    w = np.prod(s[..., None, :] ** exps, axis=-1)                         # (..., T)
    return np.einsum('...t,tij->...ij', w, B)


def laplacian_matrix(order, scales):
    """The regularisation matrix ``R`` of ``U(c) = c' R c`` (see the module docstring): ``(..., K, K)`` for ``scales`` ``(..., 3)`` in m."""
    return _weighted('laplacian', order, scales)


def gram_matrix(order, scales):
    """``G_ij = int Phi_i Phi_j dq`` (units m^-3), ``(..., K, K)``."""
    return _weighted('gram', order, scales)


def laplacian_cross_matrix(order, scales):
    """``C_ij = int Phi_i Laplacian_q Phi_j dq``, ``(..., K, K)`` (symmetric: the Laplacian is self-adjoint)."""
    return _weighted('cross', order, scales)


def laplacian_norm(coefficients, scales):
    """``U = int |Laplacian_q E|^2 dq = c' R c`` (m), per leading index of ``coefficients``."""
    c, u, order = _prep(coefficients, scales)
    R = laplacian_matrix(order, u)
    return np.einsum('...i,...ij,...j->...', c, R, c)


# ---------------------------------------------------------------- space and time: the Laguerre factor over tau

def time_n_functions(time_order):
    """Number of time functions ``time_order + 1`` (``time_order`` an integer >= 0)."""
    if int(time_order) != time_order or time_order < 0:
        raise ValueError(f"time_order: must be an integer >= 0, got {time_order!r}")
    return int(time_order) + 1


def time_functions(tau, time_order, time_scale):
    """``T_k(tau) = exp(-u_t tau / 2) L_k(u_t tau)`` for ``k = 0..time_order``: ``tau.shape + (time_order + 1,)``.

    ``tau`` in s, ``time_scale`` ``u_t`` in 1/s (positive). The three-term recurrence of the Laguerre polynomials,
    ``(k+1) L_{k+1} = (2k + 1 - x) L_k - k L_{k-1}``, is run on the functions with the exponential in them."""
    n_t = time_n_functions(time_order)
    if not time_scale > 0:
        raise ValueError(f"time_scale: must be positive (1/s), got {time_scale!r}")
    x = float(time_scale) * np.asarray(tau, float)
    f = np.empty(x.shape + (n_t,))
    f[..., 0] = np.exp(-0.5 * x)
    if n_t > 1:
        f[..., 1] = (1.0 - x) * f[..., 0]
    for k in range(1, n_t - 1):
        f[..., k + 1] = ((2 * k + 1 - x) * f[..., k] - k * f[..., k - 1]) / (k + 1)
    return f


def _time_ladder(n_t):
    """``D`` with ``f_k' = sum_j D[j, k] f_j`` (``f_k = e^{-x/2} L_k(x)``): -1/2 on the diagonal, -1 above it."""
    return -0.5 * np.eye(n_t) - np.triu(np.ones((n_t, n_t)), 1)


def time_matrices(time_order, time_scale):
    """``M[(p, r)][j, k] = int_0^inf T_j^{(p)}(tau) T_k^{(r)}(tau) dtau`` for ``(p, r)`` in (0,0), (0,2), (2,0), (2,2):
    ``u_t^{p + r - 1} (D^p)' D^r`` (exact: the derivative of a time function stays in the span)."""
    n_t = time_n_functions(time_order)
    if not time_scale > 0:
        raise ValueError(f"time_scale: must be positive (1/s), got {time_scale!r}")
    D = _time_ladder(n_t)
    P = {0: np.eye(n_t), 2: D @ D}
    return {(p, r): float(time_scale) ** (p + r - 1) * P[p].T @ P[r] for p in (0, 2) for r in (0, 2)}


def default_kappa(scales, time_scale):
    """The default ``kappa`` (m^2 s^2) of the space-time Laplacian: ``(2 pi u_bar / u_t)^2``, ``u_bar`` the geometric mean of the scales."""
    ubar = np.prod(np.asarray(scales, float), axis=-1) ** (1.0 / 3.0)
    return (2 * np.pi * ubar / float(time_scale)) ** 2


def spacetime_basis(q, tau, order, scales, time_order, time_scale, rotation=None):
    """The design matrix of the product basis, ``(..., M, K * n_t)``, columns ``i * n_t + k``: ``Phi_i(q_m; u) T_k(tau_m)``.

    ``q`` (..., M, 3) in 1/m, ``tau`` (..., M) in s (one per measurement), the rest as in :func:`mapmri_basis`."""
    Phi = mapmri_basis(q, order, scales, rotation)
    T = time_functions(tau, time_order, time_scale)
    return (Phi[..., :, None] * T[..., None, :]).reshape(Phi.shape[:-1] + (-1,))


def spacetime_basis_at_origin(order, time_order, time_scale, tau):
    """``Phi(q = 0, tau)``: ``(n_tau, K * n_t)``, the rows of the condition ``E(0, tau) = 1`` at the times ``tau`` (1D array)."""
    a = mapmri_basis_at_origin(order)
    T = time_functions(np.atleast_1d(np.asarray(tau, float)), time_order, time_scale)
    return (T[:, None, :] * a[None, :, None]).reshape(T.shape[0], -1)


def spacetime_origin_constraint(order, time_order, time_scale, taus):
    """The linear equalities ``A c = b`` that stand for ``E(0, tau) = 1`` at the measured times ``taus`` (see the module docstring).

    ``E_0(tau_p) = sum_k g_k T_k(tau_p)`` with ``g_k = sum_i a_i c_ik``. With ``T`` the ``(n_tau, n_t)`` matrix of time functions
    at the times, ``g_ls = pinv(T) 1`` and ``V`` an orthonormal basis of the row space of ``T``: the equalities ``V g = V g_ls``.
    They are ``T g = 1`` itself when the times are no more numerous than the time functions, and ``g = g_ls`` (the least-squares
    approximation of 1 at the times) when they are more. Returns ``A (P, K n_t)``, ``b (P,)`` and ``exact`` (bool: the
    equalities are ``E_0(tau_p) = 1`` at every time)."""
    taus = np.atleast_1d(np.asarray(taus, float))
    a = mapmri_basis_at_origin(order)
    T = time_functions(taus, time_order, time_scale)                      # (n_tau, n_t)
    U, sv, Vt = np.linalg.svd(T, full_matrices=False)
    rank = int(np.sum(sv > 1e-10 * sv[0]))
    V = Vt[:rank]
    g_ls = np.linalg.pinv(T, rcond=1e-10) @ np.ones(len(taus))
    A = (a[None, :, None] * V[:, None, :]).reshape(rank, -1)
    exact = bool(np.allclose(T @ g_ls, 1.0, atol=1e-9))
    return A, V @ g_ls, exact


def origin_signal_at(coefficients, order, time_order, time_scale, tau):
    """``E(q = 0, tau) = sum_{ik} c_ik a_i T_k(tau)``: ``(..., n_tau)`` for coefficients ``(..., K n_t)`` and times ``tau`` (1D)."""
    c = np.asarray(coefficients, float)
    a = mapmri_basis_at_origin(order)
    n_t = time_n_functions(time_order)
    g = np.einsum('...ik,i->...k', c.reshape(c.shape[:-1] + (len(a), n_t)), a)
    return g @ time_functions(np.atleast_1d(np.asarray(tau, float)), time_order, time_scale).T


def spacetime_laplacian_matrix(order, scales, time_order, time_scale, kappa=None):
    """``R`` of ``U(c) = int int (Laplacian_q E + kappa d^2E/dtau^2)^2 dq dtau = c' R c``, ``(..., K n_t, K n_t)``:
    ``R_space (x) M00 + kappa (C' (x) M02 + C (x) M20) + kappa^2 G (x) M22`` (module docstring). ``kappa`` None: :func:`default_kappa`."""
    scales = np.asarray(scales, float)
    if kappa is None:
        kappa = default_kappa(scales, time_scale)
    kappa = np.asarray(kappa, float)[..., None, None]
    M = time_matrices(time_order, time_scale)
    Rs, G, C = laplacian_matrix(order, scales), gram_matrix(order, scales), laplacian_cross_matrix(order, scales)

    def kron(S, T):
        out = S[..., :, None, :, None] * T[None, :, None, :]
        return out.reshape(S.shape[:-2] + (S.shape[-2] * T.shape[0], S.shape[-1] * T.shape[1]))

    return (kron(Rs, M[(0, 0)]) + kappa * (kron(np.swapaxes(C, -1, -2), M[(0, 2)]) + kron(C, M[(2, 0)]))
            + kappa ** 2 * kron(G, M[(2, 2)]))


def spacetime_laplacian_norm(coefficients, scales, order, time_order, time_scale, kappa=None):
    """``U = c' R c`` of the space-time Laplacian, per leading index of ``coefficients``."""
    c = np.asarray(coefficients, float)
    R = spacetime_laplacian_matrix(order, scales, time_order, time_scale, kappa)
    return np.einsum('...i,...ij,...j->...', c, R, c)


def spacetime_coefficients_at(coefficients, order, time_order, time_scale, tau):
    """The spatial coefficients at the times ``tau`` (1D): ``c_i(tau) = sum_k c_ik T_k(tau)``, ``(..., n_tau, K)``."""
    c = np.asarray(coefficients, float)
    n_t = time_n_functions(time_order)
    K = mapmri_n_coefficients(order)
    T = time_functions(np.atleast_1d(np.asarray(tau, float)), time_order, time_scale)
    return np.einsum('...ik,tk->...ti', c.reshape(c.shape[:-1] + (K, n_t)), T)


def spacetime_indices(coefficients, scales, order, time_order, time_scale, tau):
    """RTOP, RTAP, RTPP, MSD and the RTAP radius as functions of ``tau`` (1D, s): each ``(..., n_tau)``.

    The spatial closed forms applied to ``c_i(tau)``; ``scales`` (..., 3) are the (fixed) spatial scales."""
    ct = spacetime_coefficients_at(coefficients, order, time_order, time_scale, tau)
    u = np.broadcast_to(np.asarray(scales, float)[..., None, :], ct.shape[:-1] + (3,))
    r = rtap(ct, u)
    return {'rtop': rtop(ct, u), 'rtap': r, 'rtpp': rtpp(ct, u), 'msd': msd(ct, u), 'rtap_radius': rtap_radius(r)}


# ---------------------------------------------------------------- one dimension, complex signal

def basis_1d(q, order, scale):
    """The one-axis design matrix over a list of ``q`` (1/m): complex ``(M, order + 1)``,
    ``phi_n(q; u) = i^{-n} H_n(y) exp(-y^2/2) / sqrt(2^n n!)``, ``y = 2 pi u q``, ``u = scale`` (m, given).

    Even columns are real, odd columns imaginary. Every order ``n <= order`` is in (odd ones too: the signal of an
    asymmetric propagator is complex)."""
    if int(order) != order or order < 0:
        raise ValueError(f"order: must be an integer >= 0, got {order!r}")
    if not scale > 0:
        raise ValueError(f"scale: must be positive (m), got {scale!r}")
    y = 2.0 * np.pi * float(scale) * np.asarray(q, float)
    g = _hermite_functions(y, int(order))
    return g * (-1j) ** np.arange(int(order) + 1)


def propagator_1d_sum(coefficients, r, scale):
    """``P(r) = sum_n c_n psi^P_n(r; u)`` for real coefficients (``n = 0..N``): the propagator of the fitted complex signal."""
    c = np.asarray(coefficients, float)
    return sum(c[..., n, None] * propagator_1d(n, r, scale) for n in range(c.shape[-1]))


def rtop_1d(coefficients, scale):
    """``P(0)`` of the one-axis expansion (1/m); only even orders contribute."""
    c = np.asarray(coefficients, float)
    n = np.arange(c.shape[-1])
    a = _a(n)
    return (c @ ((-1.0) ** (n // 2) * a)) / (np.sqrt(2 * np.pi) * scale)


def msd_1d(coefficients, scale):
    """``int r^2 P(r) dr`` of the one-axis expansion (m^2)."""
    c = np.asarray(coefficients, float)
    return scale ** 2 * (c @ _second_moment_table(c.shape[-1] - 1))
