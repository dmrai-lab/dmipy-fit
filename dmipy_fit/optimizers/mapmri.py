r"""Laplacian-regularised MAP-MRI fit (MAPL, Fick et al. 2016) with ``E(0) = 1`` and a cross-validated weight.

For every voxel the coefficients ``c`` of the basis of :mod:`dmipy_fit.utils.mapmri_basis` solve

    minimise  |E - Phi c|^2 + lambda c' R c      subject to   Phi(0) . c = 1 ,

``E = S / S0`` the normalised signal, ``R`` the closed-form Laplacian matrix of the basis. It is a quadratic problem
with one equality (no inequality), so it is solved exactly, not iterated: this is the same ``A'A + lambda R`` normal
matrix that the Laplace-Beltrami and positivity fits of the spherical-deconvolution optimisers
(``optimizers_fod``) build, with the unity row of their ``unity_constraint`` as the equality; there is no second solver
class, only the closed-form solution of that problem.

Solution. With ``Q = Phi'Phi + lambda R`` and ``a = Phi(0)``:
``c = Q^{-1}(Phi'E - mu a)``, ``mu = (a'Q^{-1}Phi'E - 1) / (a'Q^{-1}a)``. In the coordinates ``c = W d`` of the generalised
eigenproblem ``Phi'Phi W = R W Lambda`` (``W'RW = I``, ``W'Phi'Phi W = Lambda``) ``Q`` is diagonal, ``Lambda + lambda I``, and the
solution, the residual and the trace of the (affine) hat matrix are sums over the ``K`` coefficients, so a whole grid
of ``lambda`` costs ``O(K)`` each. The weight is chosen by generalised cross-validation,

    GCV(lambda) = M |E - E_hat|^2 / (M - tr H_lambda)^2 ,

on a logarithmic grid of ``lambda / Lambda_max`` (``weight='gcv'``), or is the given number (``weight=<float>``; ``R``
is in m and ``Phi'Phi`` is dimensionless, so ``lambda`` is in 1/m; ``0`` is the unregularised fit).

Scales. The basis needs one scale per axis (and the axes): ``scales`` (3,) or (V, 3) in metres, ``rotation`` (3, 3) or
(V, 3, 3). With one set for the whole volume the design matrix, ``R`` and the eigendecomposition are made **once**; with a
set per voxel (a tensor-derived scale, :func:`scales_from_dti`) they are made per voxel, batched. Without ``scales``
the isotropic scale ``u^2 = 2 D tau`` of each voxel is taken from the lowest non-zero shell, ``D = -mean(ln E)/b``.

What the scheme must be, and what happens when it is not (each refusal begins with its name):

* ``not_pgse``: the basis is in ``q`` at one diffusion time ``tau = Delta - delta/3``; a waveform or oscillating scheme is refused.
* ``mixed_diffusion_times``: more than one ``(delta, Delta)`` and no ``time_order``. One scale cannot serve several times
  unless the basis has a time factor: pass ``time_order=`` (below), the same solver on the product basis.
* ``one_diffusion_time``: ``time_order`` given for a scheme with one diffusion time (the time factor has nothing to be fitted to).
* ``no_b0``: without a ``b = 0`` measurement ``S0`` is not measured and ``E(0) = 1`` has nothing to normalise; pass ``s0=``
  (scalar or per voxel) to serve it. Nothing is guessed.
* ``underdetermined``: ``weight=0`` with fewer measurements than coefficients, or a rank-deficient design (one shell).
* One shell only (plus b = 0) and fewer measurements than coefficients are **served** when the weight is not 0: the
  Laplacian matrix is positive definite, so the regularised problem has a unique solution; the result's ``conditions`` names
  ``single_shell`` / ``fewer_measurements_than_coefficients`` and a ``UserWarning`` is issued. They are not silent.
* ``gcv_at_edge`` (per voxel, in the result): the GCV minimum is at an end of the grid of weights.

Space and time (``time_order=``). The basis of the product of the spatial functions (one scale for all times) with the Laguerre
functions of the diffusion time (:mod:`dmipy_fit.utils.mapmri_basis`, "Space and time in one basis"), the Laplacian over
space and time as the matrix, the weight by the same cross-validation. ``E(0, tau) = 1`` is imposed as linear equalities at the
measured times (the module of the basis says what it can and cannot express); the result's ``e0_deviation`` is what
is left over. ``fewer_times_than_time_functions`` (the times are fewer than ``time_order + 1``: served by the regularised
solution, refused at ``weight=0`` as ``underdetermined``) and ``e0_least_squares_in_time`` (more times than time functions:
the condition is the least-squares approximation of 1 at the times) are named in the result's ``conditions`` and warned.
An unweighted image has no diffusion time: its rows serve ``S0`` and enter the space-time design only when their time is one
of the weighted rows' times (to the rounding of the timings, 1 ns); the others are left out and the result's ``conditions``
names ``b0_at_unmeasured_time_left_out`` (warned), else ``E(0, tau) = 1`` would be pulled at a time nothing else measures.

One dimension (:func:`fit_mapmri_1d`): the complex signal over a list of ``q`` in the Hermite basis of one axis, by least
squares on the complex signal, on its magnitude, or by the Rician likelihood of the magnitude.

RTAP, and the radius ``1 / sqrt(pi RTAP)`` from it, rest on short pulses and long times; the result carries
``rtap_assumption``, one sentence with the scheme's own ``delta`` and ``Delta``.
"""
import warnings
from dataclasses import dataclass

import numpy as np

from ..utils import mapmri_basis as basis

__all__ = ['MapMriFit', 'fit_mapmri', 'scales_from_dti', 'fit_mapmri_1d']

_GCV_GRID = np.logspace(-9, 1, 31)      # lambda / Lambda_max
_CHUNK = 500                             # voxels per batch (memory: the per-weight arrays are chunk x grid x K)


@dataclass
class MapMriFit:
    """The fitted voxels (flattened leading shape ``shape``).

    coefficients (V, K); scales (V, 3) m; rotation (V, 3, 3) or None; weight (V,): lambda used; gcv (V,): the GCV value at that weight; gcv_at_edge (V,) bool;
    rtop 1/m^3, rtap 1/m^2, rtpp 1/m, msd m^2, laplacian_norm m (each (V,)); rtap_radius (V,) m;
    conditions: tuple of names of the conditions served (never silent); rtap_assumption: one sentence, the scheme's own
    pulse timings; tau s (None for a space-time fit); s0 (V,); e0_deviation (V,): ``max |E(0, tau) - 1|`` of the fitted
    coefficients (one time: ``|Phi(0) c - 1|``; space-time: over the measured range of times, what the condition leaves).

    A space-time fit (``time_order`` given) has the coefficients ``(V, K * n_t)`` (index ``i * n_t + k``) and the indices
    rtop, rtap, rtpp, msd, rtap_radius with a trailing axis over ``taus`` (the distinct measured diffusion times, s);
    ``time_scale`` (1/s) and ``kappa`` (m^2 s^2) are the time scale and the space/time weight of the regulariser. The
    indices at any other time: :func:`dmipy_fit.utils.mapmri_basis.spacetime_indices`."""
    order: int
    shape: tuple
    coefficients: np.ndarray
    scales: np.ndarray
    rotation: object
    weight: np.ndarray
    gcv: np.ndarray
    gcv_at_edge: np.ndarray
    rtop: np.ndarray
    rtap: np.ndarray
    rtpp: np.ndarray
    msd: np.ndarray
    laplacian_norm: np.ndarray
    rtap_radius: np.ndarray
    s0: np.ndarray
    tau: object
    conditions: tuple
    rtap_assumption: str
    e0_deviation: object = None
    time_order: object = None
    time_scale: object = None
    kappa: object = None
    taus: object = None


def scales_from_dti(evals, evecs, tau):
    """Anisotropic scales and axes from a diffusion tensor: ``u_k^2 = 2 lambda_k tau`` (m^2/s, s), the axes the
    eigenvectors, ordered so that the third (the axis of RTAP/RTPP) is the principal one.

    ``evals`` (V, 3) descending (as the DTI fitters here return), ``evecs`` (V, 3, 3) with ``evecs[:, :, k]`` the eigenvector
    of ``evals[:, k]``. Returns ``scales (V, 3)``, ``rotation (V, 3, 3)``."""
    evals = np.asarray(evals, float)
    if np.any(~(evals > 0)):
        raise ValueError("scales_from_dti: the eigenvalues must be positive (m^2/s)")
    return np.sqrt(2.0 * tau * evals[..., ::-1]), np.asarray(evecs, float)[..., ::-1]


def _scheme_q(scheme, spacetime=False):
    """``q (M, 3)`` in 1/m from the b-values and ``tau = Delta - delta/3`` (``b = 4 pi^2 q^2 tau``), and ``tau`` per measurement ``(M,)``.

    One diffusion time unless ``spacetime``: then every measurement has its own ``tau``."""
    families = set(getattr(scheme, 'row_family', [getattr(scheme, 'sequence_type', None)]))
    if not families <= {'pgse', 'pgste'} or np.any(getattr(scheme, 'is_ogse', False)):
        raise ValueError(f"not_pgse: the MAP-MRI basis is a function of q at one diffusion time and needs a PGSE scheme "
                         f"(got {sorted(map(str, families))})")
    if spacetime:
        tau = np.asarray(scheme.Delta, float) - np.asarray(scheme.delta, float) / 3.0
    else:
        timings = np.unique(np.round(np.stack([scheme.delta, scheme.Delta]), 12), axis=1)
        if timings.shape[1] != 1:
            raise ValueError(f"mixed_diffusion_times: {timings.shape[1]} distinct (delta, Delta) in the scheme; one MAP-MRI "
                             "scale serves one diffusion time. Pass time_order= to fit the basis over space and time")
        tau = np.full(len(scheme.bvalues), float(scheme.Delta[0] - scheme.delta[0] / 3.0))
    bv = np.maximum(np.asarray(scheme.bvalues, float), 0.0)
    if np.any((bv > 0) & ~(tau > 0)):
        raise ValueError("diffusion_time: a diffusion-weighted measurement has Delta - delta/3 <= 0")
    qmag = np.sqrt(bv / np.where(tau > 0, tau, 1.0)) / (2.0 * np.pi)
    return qmag[:, None] * np.asarray(scheme.gradient_directions, float), tau


def _spectral(Phi, R, A):
    """The generalised eigenproblem ``Phi'Phi W = R W Lambda``, ``W'RW = I``, per design: ``W (G, K, K)``, ``Lam (G, K)``,
    ``A_t = A W (G, P, K)`` for ``Phi (G, M, K)``, ``R (G, K, K)``, the equality rows ``A (P, K)`` (R is scaled to a unit
    diagonal first)."""
    S = 1.0 / np.sqrt(np.einsum('gii->gi', R))
    Rs = S[:, :, None] * R * S[:, None, :]
    Gs = S[:, :, None] * (np.swapaxes(Phi, 1, 2) @ Phi) * S[:, None, :]
    L = np.linalg.cholesky(Rs)
    Linv = np.linalg.solve(L, np.broadcast_to(np.eye(L.shape[-1]), L.shape))      # one triangular inverse, then products
    B = Linv @ Gs @ np.swapaxes(Linv, 1, 2)                                       # L^{-1} Gs L^{-T}
    lam, V = np.linalg.eigh(0.5 * (B + np.swapaxes(B, 1, 2)))
    W = S[:, :, None] * (np.swapaxes(Linv, 1, 2) @ V)                             # S L^{-T} V
    return W, np.maximum(lam, 0.0), np.einsum('gki,pk->gpi', W, A)


_BUDGET = 6_000_000                      # elements of the largest per-weight array of one batch


def _solve(Phi, R, E, A, b, weight, constrain):
    """Fit ``E (G, P, M)`` with the designs ``Phi (G, M, K)``, ``R (G, K, K)``: ``P`` voxels share each design.
    The equalities are ``A c = b`` (``A (Q, K)``; one row, ``Phi(0) c = 1``, for one diffusion time; several rows for the
    space-time basis). Returns ``c (G, P, K)``, the weights, the grid-edge flags and the GCV values at the weights, each ``(G, P)``.

    With ``Q^{-1} = (Lambda + lambda)^{-1}`` and ``S = A_t Q^{-1} A_t'`` the constrained solution in the W coordinates is
    ``d = Q^{-1}(s - A_t' mu)``, ``S mu = A_t Q^{-1} s - b``, and the trace of the hat matrix
    ``sum Q^{-1} Lambda - tr(S^{-1} A_t Q^{-1} Lambda Q^{-1} A_t')``. ``S`` and the trace term depend on the design and the
    weight only, not on the data: they are made once per design and weight (a ``Q x Q`` inverse each), not per voxel."""
    M, K = Phi.shape[1], Phi.shape[2]
    W, Lam, At = _spectral(Phi, R, A)
    G = Phi.shape[0]
    nl = len(_GCV_GRID) if weight == 'gcv' else 1
    lams = (Lam.max(axis=1)[:, None] * _GCV_GRID) if weight == 'gcv' else np.full((G, 1), float(weight))   # (G, nl)
    qinv = 1.0 / (Lam[:, None, :] + lams[:, :, None])             # (G, nl, K)
    Lm = Lam[:, None, :]
    if constrain:
        Aq = At[:, None, :, :] * qinv[:, :, None, :]              # A_t Q^-1, (G, nl, Q, K)
        Atr = np.swapaxes(At, 1, 2)[:, None, :, :]                # A_t'  (G, 1, K, Q)
        S = Aq @ Atr                                              # (G, nl, Q, Q)
        Sinv = np.linalg.inv(S)
        Z = (Aq * (Lm * qinv)[:, :, None, :]) @ Atr               # A_t Q^-1 Lambda Q^-1 A_t'
        corr = np.trace(Sinv @ Z, axis1=-2, axis2=-1)             # (G, nl)
        trH = np.sum(qinv * Lm, axis=-1) - corr
    else:
        trH = np.sum(qinv * Lm, axis=-1)
    PW = Phi @ W
    step = int(max(1, min(_CHUNK, _BUDGET // (G * nl * K * 3))))
    out_c, out_l, out_e, out_g = [], [], [], []
    for lo in range(0, E.shape[1], step):
        Ec = E[:, lo:lo + step]
        sv = np.einsum('gmk,gpm->gpk', PW, Ec)                    # W' Phi' E
        yy = np.einsum('gpm,gpm->gp', Ec, Ec)
        s = sv[:, :, None, :]
        if constrain:
            t = np.einsum('glqk,gpk->gplq', Aq, sv)               # A_t Q^-1 Phi'E  (G, P, nl, Q)
            mu = np.einsum('glqr,gplr->gplq', Sinv, t - b)        # (G, P, nl, Q)
            d = qinv[:, None] * (s - np.einsum('gqk,gplq->gplk', At, mu))   # the constrained solution in the W coordinates
        else:
            d = qinv[:, None] * s
        resid = yy[:, :, None] - 2.0 * np.sum(d * s, axis=-1) + np.sum(d * d * Lm[:, None], axis=-1)
        den = M - trH[:, None, :]
        ok = den > 1e-8 * M
        gcv = np.where(ok, M * resid / np.where(ok, den, 1.0) ** 2, np.inf)
        j = np.argmin(gcv, axis=-1)                               # (G, P)
        dj = np.take_along_axis(d, j[:, :, None, None], axis=2)[:, :, 0, :]
        out_c.append(np.einsum('gik,gpk->gpi', W, dj))
        out_l.append(np.take_along_axis(np.broadcast_to(lams[:, None], gcv.shape), j[..., None], axis=2)[..., 0])
        out_g.append(np.take_along_axis(gcv, j[..., None], axis=2)[..., 0])
        out_e.append(((j == 0) | (j == nl - 1)) if nl > 1 else np.zeros(j.shape, bool))
    return tuple(np.concatenate(x, axis=1) for x in (out_c, out_l, out_e, out_g))


def _per_voxel(x, n_all, vox, trailing, name):
    """A scale/rotation argument as ``(V,) + trailing`` for the fitted voxels: one set broadcast, or one per voxel (of
    the whole volume, or of the fitted voxels only)."""
    x = np.asarray(x, float)
    if x.shape == trailing:
        return np.broadcast_to(x, (len(vox),) + trailing), True
    x = x.reshape((-1,) + trailing)
    if len(x) == n_all:
        return x[vox], False
    if len(x) == len(vox):
        return x, False
    raise ValueError(f"{name}: shape {x.shape} is neither {trailing}, nor one per voxel")


_TAU_ROUNDING = 1e-9                           # s: the rounding of the timings (taus are rounded to 1e-9 s)


def _span(x):
    """``x`` (s) in ms: one number, or ``min-max``."""
    lo, hi = float(np.min(x)) * 1e3, float(np.max(x)) * 1e3
    return f"{lo:.3g}" if f"{lo:.3g}" == f"{hi:.3g}" else f"{lo:.3g}-{hi:.3g}"


def fit_mapmri(scheme, data, order=6, *, scales=None, rotation=None, weight='gcv', s0=None, mask=None,
               constrain_e0=True, time_order=None, time_scale=None, kappa=None):
    """Fit the Laplacian-regularised MAP-MRI basis voxel by voxel. See the module docstring for the refusals.

    ``data`` (..., M); ``order`` even; ``scales`` (3,) or one (3,) per voxel, in m (None: isotropic, from the data);
    ``rotation`` (3, 3) or one per voxel; ``weight`` ``'gcv'``, ``0`` (unregularised) or a positive number; ``s0`` (scalar
    or one per voxel), required if the scheme has no b = 0. ``mask`` (...) bool: only those voxels are fitted (NaN elsewhere).
    ``constrain_e0=False`` drops the equality ``E(0) = 1`` (the plain regularised least squares, the form other
    implementations solve; the b = 0 rows then carry the normalisation).

    ``time_order`` (integer >= 0) fits the basis over space *and* the diffusion time (several ``(delta, Delta)`` allowed; the
    spatial scale is one for all times, the time factor is the Laguerre basis with ``time_order + 1`` functions of scale
    ``time_scale`` (1/s; None: ``2 / tau_max``, the exponential is ``e^{-1}`` at the longest time)); ``kappa`` (m^2 s^2) weighs
    time curvature against space curvature in the regulariser (None: one natural unit of each,
    :func:`dmipy_fit.utils.mapmri_basis.default_kappa`)."""
    order = basis._check_order(order)
    if not (isinstance(weight, str) and weight == 'gcv'):
        if isinstance(weight, str) or not float(weight) >= 0:
            raise ValueError(f"weight: 'gcv' or a number >= 0, got {weight!r}")
        weight = float(weight)
    spacetime = time_order is not None
    if not spacetime and (time_scale is not None or kappa is not None):
        raise ValueError("time_scale / kappa: given without time_order; they belong to the space-time fit (pass time_order=)")
    q, tau_m = _scheme_q(scheme, spacetime)
    data = np.asarray(data, float)
    M = q.shape[0]
    if data.shape[-1] != M:
        raise ValueError(f"data: last axis is {data.shape[-1]}, the scheme has {M} measurements")
    shape = data.shape[:-1]
    flat = data.reshape(-1, M)
    vox = np.arange(len(flat)) if mask is None else np.flatnonzero(np.asarray(mask, bool).reshape(-1))
    if not np.all(np.isfinite(flat[vox])):
        raise ValueError("data: non-finite values in the fitted voxels; mask them")
    bvals = np.asarray(scheme.bvalues, float)
    b0 = bvals <= scheme.b0_threshold
    if s0 is None:
        if not b0.any():
            raise ValueError("no_b0: the scheme has no b = 0 measurement, so S0 is not measured and E(0) = 1 has nothing to "
                             "normalise; pass s0= (scalar or per voxel) to fit with a known S0")
        S0 = flat[vox][:, b0].mean(axis=1)
    else:
        S0 = _per_voxel(s0, len(flat), vox, (), 's0')[0]
    if np.any(~(S0 > 0)):
        raise ValueError("s0: S0 must be positive in every fitted voxel")
    E = flat[vox] / S0[:, None]

    K = basis.mapmri_n_coefficients(order)
    taus, n_t, u_t = np.zeros(0), 1, 0.0
    if spacetime:
        n_t = basis.time_n_functions(time_order)
        taus = np.unique(np.round(tau_m[~b0], 9))
        if len(taus) < 2:
            raise ValueError("one_diffusion_time: time_order was given but the scheme has one diffusion time; "
                             "the time basis has nothing to be fitted to. Fit without time_order (one time)")
        u_t = 2.0 / taus.max() if time_scale is None else float(time_scale)
        if not u_t > 0:
            raise ValueError(f"time_scale: must be positive (1/s), got {time_scale!r}")
    b0_all = b0                                 # the unweighted rows of the scheme (the notes below read the weighted ones)
    left_out = np.zeros(M, bool)
    if spacetime:
        # an unweighted image has no diffusion time: it serves S0 and enters the design only at a time a weighted row measures
        left_out = b0 & ~np.any(np.abs(tau_m[:, None] - taus[None, :]) <= _TAU_ROUNDING, axis=1)
        if left_out.any():
            use = ~left_out
            q, tau_m, E, bvals, b0, M = q[use], tau_m[use], E[:, use], bvals[use], b0[use], int(use.sum())
    Kt = K * n_t
    shell_key = np.round(bvals[~b0] / np.where(tau_m[~b0] > 0, tau_m[~b0], 1.0) / 1.5e9)      # the q shells
    shells = np.unique(shell_key)
    conditions = []
    if len(shells) == 1:
        conditions.append('single_shell')
    if M < Kt:
        conditions.append('fewer_measurements_than_coefficients')
    if spacetime and len(taus) < n_t:
        conditions.append('fewer_times_than_time_functions')
    if left_out.any():
        conditions.append('b0_at_unmeasured_time_left_out')
    if weight == 0.0 and (M < Kt or len(shells) < 2 or (spacetime and len(taus) < n_t)):
        raise ValueError(f"underdetermined: weight=0 with {M} measurements, {Kt} coefficients, {len(shells)} q shell(s)"
                         + (f" and {len(taus)} diffusion times for {n_t} time functions" if spacetime else "")
                         + ": the unregularised design is rank deficient. Use the Laplacian weight ('gcv' or > 0)")
    if spacetime:
        A, bvec, exact = basis.spacetime_origin_constraint(order, time_order, u_t, taus)
        if not exact:
            conditions.append('e0_least_squares_in_time')
    else:
        A, bvec = basis.mapmri_basis_at_origin(order)[None], np.ones(1)
    notes = {'b0_at_unmeasured_time_left_out': f"{int(left_out.sum())} unweighted rows at a diffusion time no weighted row measures "
                                               "serve S0 only and are not in the design",
             'single_shell': "the data do not determine all coefficients",
             'fewer_measurements_than_coefficients': "the data do not determine all coefficients",
             'fewer_times_than_time_functions': "the data do not determine all coefficients",
             'e0_least_squares_in_time': f"{len(taus) if spacetime else 0} diffusion times for {n_t} time functions: "
                                         "E(0, tau) = 1 cannot hold at every measured time, it is imposed as the "
                                         "least-squares approximation of 1 over them (see e0_deviation)"}
    for name in conditions:
        warnings.warn(f"{name}: served by the Laplacian-regularised solution (unique, but {notes[name]})", UserWarning,
                      stacklevel=2)

    if scales is None:
        sel = (~b0) & (bvals <= 1.5 * bvals[~b0].min())
        with np.errstate(invalid='ignore'):
            Dm = -np.log(np.clip(E[:, sel], 1e-6, None)).mean(axis=1) / bvals[sel].mean()
        if not np.all(Dm > 0):
            raise ValueError("scales: the isotropic scale could not be estimated (no signal decay at the lowest shell); "
                             "pass scales=")
        tau_ref = float(np.exp(np.log(taus).mean())) if spacetime else float(tau_m[0])
        U, shared = np.sqrt(2.0 * tau_ref * Dm)[:, None] * np.ones((1, 3)), False
    else:
        U, shared = _per_voxel(scales, len(flat), vox, (3,), 'scales')
    rot = None
    if rotation is not None:
        rot, shared_rot = _per_voxel(rotation, len(flat), vox, (3, 3), 'rotation')
        shared = shared and shared_rot

    def design(Us, rots):
        """The design(s) for the scales ``Us`` (n, 3): one per row."""
        n = len(Us)
        if spacetime:
            return basis.spacetime_basis(np.broadcast_to(q, (n,) + q.shape), np.broadcast_to(tau_m, (n, M)), order, Us,
                                         time_order, u_t, rots)
        return basis.mapmri_basis(np.broadcast_to(q, (n,) + q.shape), order, Us, rots)

    def regulariser(Us):
        if spacetime:
            return basis.spacetime_laplacian_matrix(order, Us, time_order, u_t, kappa)
        return basis.laplacian_matrix(order, Us)

    if shared:                              # one scale and frame for the volume: the design and R are made once
        r0 = None if rot is None else rot[0]
        if spacetime:
            Phi = basis.spacetime_basis(q, tau_m, order, U[0], time_order, u_t, r0)[None]
        else:
            Phi = basis.mapmri_basis(q, order, U[0], r0)[None]
        R = regulariser(U[:1])
        if weight == 0.0:
            ev = np.linalg.eigvalsh(Phi[0].T @ Phi[0])
            if ev[0] <= 1e-12 * ev[-1]:
                raise ValueError("underdetermined: the unregularised design is rank deficient for this scheme and scale")
        C, lam, edge, gcv = (x[0] for x in _solve(Phi, R, E[None], A, bvec, weight, constrain_e0))
    else:                                   # a scale per voxel: a design per voxel, batched
        Cs, Ls, Es, Gs = [], [], [], []
        for lo in range(0, len(vox), _CHUNK):
            sl = slice(lo, lo + _CHUNK)
            Phi = design(U[sl], None if rot is None else rot[sl])
            if weight == 0.0:
                ev = np.linalg.eigvalsh(np.swapaxes(Phi, 1, 2) @ Phi)
                if np.any(ev[:, 0] <= 1e-12 * ev[:, -1]):
                    raise ValueError("underdetermined: the unregularised design is rank deficient for a voxel's scale")
            c, l, e, g = _solve(Phi, regulariser(U[sl]), E[sl][:, None, :], A, bvec, weight, constrain_e0)
            Cs.append(c[:, 0])
            Ls.append(l[:, 0])
            Es.append(e[:, 0])
            Gs.append(g[:, 0])
        C, lam, edge, gcv = (np.concatenate(x) for x in (Cs, Ls, Es, Gs))

    def volume(x):
        out = np.full((len(flat),) + x.shape[1:], False if x.dtype == bool else np.nan, dtype=x.dtype)
        out[vox] = x
        return out.reshape(shape + x.shape[1:])

    if spacetime:
        ind = basis.spacetime_indices(C, U, order, time_order, u_t, taus)
        grid = np.union1d(np.linspace(taus.min(), taus.max(), 101), taus)
        dev = np.max(np.abs(basis.origin_signal_at(C, order, time_order, u_t, grid) - 1.0), axis=-1)
        if shared:                                      # one matrix for the volume
            norm = np.einsum('vi,ij,vj->v', C, regulariser(U[:1])[0], C)
        else:
            norm = np.concatenate([basis.spacetime_laplacian_norm(C[lo:lo + _CHUNK], U[lo:lo + _CHUNK], order, time_order, u_t,
                                                                  kappa) for lo in range(0, len(vox), _CHUNK)])
        kap = basis.default_kappa(U, u_t) if kappa is None else np.broadcast_to(float(kappa), (len(vox),))
        note = ("RTAP and the radius 1/sqrt(pi RTAP) assume short pulses and long diffusion times (delta << R^2/D << Delta); "
                f"this scheme has delta = {_span(np.asarray(scheme.delta)[~b0_all])} ms and "
                f"Delta = {_span(np.asarray(scheme.Delta)[~b0_all])} ms")
        extra = dict(tau=None, time_order=int(time_order), time_scale=u_t, kappa=volume(np.asarray(kap, float)), taus=taus)
    else:
        ind = dict(rtop=basis.rtop(C, U), rtap=basis.rtap(C, U), rtpp=basis.rtpp(C, U), msd=basis.msd(C, U))
        ind['rtap_radius'] = basis.rtap_radius(ind['rtap'])
        dev = np.abs(C @ A[0] - 1.0)
        norm = basis.laplacian_norm(C, U)
        delta, Delta = float(scheme.delta[0]), float(scheme.Delta[0])
        note = ("RTAP and the radius 1/sqrt(pi RTAP) assume short pulses and long diffusion times (delta << R^2/D << Delta); "
                f"this scheme has delta = {delta * 1e3:.3g} ms and Delta = {Delta * 1e3:.3g} ms")
        extra = dict(tau=float(tau_m[0]))
    return MapMriFit(
        order=order, shape=shape, coefficients=volume(C), scales=volume(U), rotation=None if rot is None else volume(rot),
        weight=volume(lam), gcv=volume(gcv), gcv_at_edge=volume(edge), rtop=volume(ind['rtop']), rtap=volume(ind['rtap']),
        rtpp=volume(ind['rtpp']), msd=volume(ind['msd']), laplacian_norm=volume(norm),
        rtap_radius=volume(ind['rtap_radius']), s0=volume(S0), conditions=tuple(conditions), rtap_assumption=note,
        e0_deviation=volume(dev), **extra)



def _check_1d(q, signal, order, scale):
    q = np.asarray(q, float)
    if q.ndim != 1:
        raise ValueError(f"q: a list of q (1/m), shape (M,), got {q.shape}")
    S = np.asarray(signal)
    if S.shape[-1] != len(q):
        raise ValueError(f"signal: last axis is {S.shape[-1]}, q has {len(q)} values")
    if not np.all(np.isfinite(S)):
        raise ValueError("signal: non-finite values")
    Phi = basis.basis_1d(q, order, scale)
    return Phi, S.astype(complex).reshape(-1, len(q)), S.shape[:-1]


def fit_mapmri_1d(q, signal, order, scale, *, method='complex', sigma=None, parity='all'):
    """Fit the one-axis Hermite basis (:func:`dmipy_fit.utils.mapmri_basis.basis_1d`) to a signal over ``q`` (1/m).

    ``signal`` (..., M), complex (or real: the imaginary part is then zero and the odd orders cannot be determined);
    ``scale`` the Gaussian scale ``u`` in m, given; ``order`` the highest ``n``. The coefficients are real (the propagator
    is). ``method``:

    * ``'complex'`` -- least squares on the complex signal, ``|S - Phi c|^2``; the even orders are fitted to the real part and
      the odd to the imaginary part (two independent linear problems), solved once for all voxels.
    * ``'magnitude'`` -- least squares on the magnitude, ``(|S| - |Phi c|)^2``, from the complex solution (SciPy).
    * ``'rician'`` -- the negative log-likelihood of Rician noise of standard deviation ``sigma`` on the magnitude, with the
      loss ``dmipy_fit.jax.losses_jax.rician_nll`` of this package (needs the ``[jax]`` extra), by L-BFGS from the
      magnitude solution. ``sigma`` is in the units of ``signal`` (normalised data: ``1 / SNR0``) and is required.

    ``parity='even'`` keeps only the even orders (a symmetric propagator: a real signal). The magnitude of a complex signal
    does not determine the sign of its phase, so with the odd orders free (``parity='all'``) a magnitude fit trades the
    imaginary part against the even part (``|Phi c|^2 = (even part)^2 + (odd part)^2``) and is poorly determined; use
    ``parity='even'`` for the magnitude fits of a symmetric (real, positive) signal, the case in which they are well posed.

    Returns a dict: ``coefficients`` (..., N+1), ``rtop`` (1/m, the return probability P(0)), ``msd`` (m^2), ``method``, and
    ``objective`` (...,) the value minimised (the sum of squares, or the mean Rician NLL)."""
    if method not in ('complex', 'magnitude', 'rician'):
        raise ValueError(f"method: 'complex', 'magnitude' or 'rician', got {method!r}")
    if method == 'rician' and not (sigma is not None and sigma > 0):
        raise ValueError("sigma: the Rician likelihood needs the noise standard deviation sigma > 0, in the units of the signal")
    if method != 'rician' and sigma is not None:
        raise ValueError(f"sigma: given with method={method!r}; only the Rician likelihood uses it")
    if parity not in ('all', 'even'):
        raise ValueError(f"parity: 'all' or 'even', got {parity!r}")
    Phi, S, lead = _check_1d(q, signal, order, scale)
    keep = np.arange(Phi.shape[1]) % 2 == 0 if parity == 'even' else np.ones(Phi.shape[1], bool)
    Phi = Phi[:, keep]
    X = np.concatenate([Phi.real, Phi.imag])                               # (2M, N+1): the real unknowns
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError(f"underdetermined: {X.shape[1]} functions (orders 0..{order}, parity {parity!r}) are not determined by these "
                         f"{len(Phi)} values of q (the rank of the real design is {np.linalg.matrix_rank(X)}); lower the order or add q")
    Y = np.concatenate([S.real, S.imag], axis=1)                           # (V, 2M)
    C = np.linalg.lstsq(X, Y.T, rcond=None)[0].T                           # the complex least squares, all voxels at once
    if method == 'complex':
        obj = np.sum((Y - C @ X.T) ** 2, axis=1)
    else:
        mag = np.abs(S)
        C = np.array([_magnitude_fit(Phi, m, c, method, sigma) for m, c in zip(mag, C)])
        obj = np.array([_magnitude_objective(Phi, m, c, method, sigma) for m, c in zip(mag, C)])
    full = np.zeros((len(C), len(keep)))
    full[:, keep] = C
    return {'coefficients': full.reshape(lead + (-1,)), 'rtop': basis.rtop_1d(full, scale).reshape(lead),
            'msd': basis.msd_1d(full, scale).reshape(lead), 'method': method, 'objective': obj.reshape(lead)}


def _model_magnitude(Phi, c):
    re, im = Phi.real @ c, Phi.imag @ c
    return np.sqrt(re * re + im * im)


def _magnitude_objective(Phi, mag, c, method, sigma):
    if method == 'magnitude':
        return float(np.sum((mag - _model_magnitude(Phi, c)) ** 2))
    return float(_rician_value_and_grad(Phi, mag, sigma)(c)[0])


_RICIAN_VG: list = []                          # the jitted value-and-gradient, made once (compiled once per shape)


def _rician_value_and_grad(Phi, mag, sigma):
    """``c -> (mean Rician NLL, gradient)`` of the magnitude ``|Phi c|`` against ``mag``, by the package's own JAX loss."""
    try:
        import jax
        import jax.numpy as jnp
        from ..jax.losses_jax import rician_nll_fittable
    except ImportError as err:
        raise ImportError("rician: the Rician likelihood of this package is a JAX loss; install the [jax] extra") from err
    if not _RICIAN_VG:
        loss = rician_nll_fittable()          # sigma as an argument: one compilation serves every voxel

        def value(c, Pre, Pim, m, sig):
            re, im = Pre @ c, Pim @ c
            return loss(jnp.sqrt(re * re + im * im + 1e-300), m, sig)

        _RICIAN_VG.append(jax.jit(jax.value_and_grad(value)))

    def value_and_grad(c):
        with jax.enable_x64(True):
            v, g = _RICIAN_VG[0](np.asarray(c, float), Phi.real, Phi.imag, np.asarray(mag, float), float(sigma))
            return float(v), np.asarray(g, float)

    return value_and_grad


def _magnitude_fit(Phi, mag, c0, method, sigma):
    from scipy.optimize import least_squares, minimize
    if method == 'magnitude':
        fun = lambda c: _model_magnitude(Phi, c) - mag
        return least_squares(fun, c0, xtol=1e-14, ftol=1e-14, gtol=1e-14).x
    vg = _rician_value_and_grad(Phi, mag, sigma)
    start = least_squares(lambda c: _model_magnitude(Phi, c) - mag, c0, xtol=1e-12, ftol=1e-12, gtol=1e-12).x
    return minimize(vg, start, jac=True, method='L-BFGS-B', options={'maxiter': 2000, 'ftol': 1e-15, 'gtol': 1e-10}).x
