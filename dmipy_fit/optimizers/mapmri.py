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
* ``mixed_diffusion_times``: more than one ``(delta, Delta)``. One scale cannot serve several times (this is where the
  time basis of the 2015 framework would join; not built here).
* ``no_b0``: without a ``b = 0`` measurement ``S0`` is not measured and ``E(0) = 1`` has nothing to normalise; pass ``s0=``
  (scalar or per voxel) to serve it. Nothing is guessed.
* ``underdetermined``: ``weight=0`` with fewer measurements than coefficients, or a rank-deficient design (one shell).
* One shell only (plus b = 0) and fewer measurements than coefficients are **served** when the weight is not 0: the
  Laplacian matrix is positive definite, so the regularised problem has a unique solution; the result's ``conditions`` names
  ``single_shell`` / ``fewer_measurements_than_coefficients`` and a ``UserWarning`` is issued. They are not silent.
* ``gcv_at_edge`` (per voxel, in the result): the GCV minimum is at an end of the grid of weights.

RTAP, and the radius ``1 / sqrt(pi RTAP)`` from it, rest on short pulses and long times; the result carries
``rtap_assumption``, one sentence with the scheme's own ``delta`` and ``Delta``.
"""
import warnings
from dataclasses import dataclass

import numpy as np

from ..utils import mapmri_basis as basis

__all__ = ['MapMriFit', 'fit_mapmri', 'scales_from_dti']

_GCV_GRID = np.logspace(-9, 1, 31)      # lambda / Lambda_max
_CHUNK = 500                             # voxels per batch (memory: the per-weight arrays are chunk x grid x K)


@dataclass
class MapMriFit:
    """The fitted voxels (flattened leading shape ``shape``).

    coefficients (V, K); scales (V, 3) m; rotation (V, 3, 3) or None; weight (V,): lambda used; gcv (V,): the GCV value at that weight; gcv_at_edge (V,) bool;
    rtop 1/m^3, rtap 1/m^2, rtpp 1/m, msd m^2, laplacian_norm m (each (V,)); rtap_radius (V,) m;
    conditions: tuple of names of the conditions served (never silent); rtap_assumption: one sentence, the scheme's own
    pulse timings; tau s; s0 (V,)."""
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
    tau: float
    conditions: tuple
    rtap_assumption: str


def scales_from_dti(evals, evecs, tau):
    """Anisotropic scales and axes from a diffusion tensor: ``u_k^2 = 2 lambda_k tau`` (m^2/s, s), the axes the
    eigenvectors, ordered so that the third (the axis of RTAP/RTPP) is the principal one.

    ``evals`` (V, 3) descending (as the DTI fitters here return), ``evecs`` (V, 3, 3) with ``evecs[:, :, k]`` the eigenvector
    of ``evals[:, k]``. Returns ``scales (V, 3)``, ``rotation (V, 3, 3)``."""
    evals = np.asarray(evals, float)
    if np.any(~(evals > 0)):
        raise ValueError("scales_from_dti: the eigenvalues must be positive (m^2/s)")
    return np.sqrt(2.0 * tau * evals[..., ::-1]), np.asarray(evecs, float)[..., ::-1]


def _scheme_q(scheme):
    """``q (M, 3)`` in 1/m from the b-values and ``tau = Delta - delta/3`` (``b = 4 pi^2 q^2 tau``), and ``tau``."""
    families = set(getattr(scheme, 'row_family', [getattr(scheme, 'sequence_type', None)]))
    if not families <= {'pgse', 'pgste'} or np.any(getattr(scheme, 'is_ogse', False)):
        raise ValueError(f"not_pgse: the MAP-MRI basis is a function of q at one diffusion time and needs a PGSE scheme "
                         f"(got {sorted(map(str, families))})")
    timings = np.unique(np.round(np.stack([scheme.delta, scheme.Delta]), 12), axis=1)
    if timings.shape[1] != 1:
        raise ValueError(f"mixed_diffusion_times: {timings.shape[1]} distinct (delta, Delta) in the scheme; one MAP-MRI "
                         "scale serves one diffusion time (a time basis is needed for several)")
    tau = float(scheme.Delta[0] - scheme.delta[0] / 3.0)
    qmag = np.sqrt(np.maximum(np.asarray(scheme.bvalues, float), 0.0) / tau) / (2.0 * np.pi)
    return qmag[:, None] * np.asarray(scheme.gradient_directions, float), tau


def _spectral(Phi, R, a):
    """The generalised eigenproblem ``Phi'Phi W = R W Lambda``, ``W'RW = I``, per design: ``W (G, K, K)``, ``Lam (G, K)``,
    ``a_t = W'a (G, K)`` for ``Phi (G, M, K)``, ``R (G, K, K)`` (R is scaled to a unit diagonal first)."""
    S = 1.0 / np.sqrt(np.einsum('gii->gi', R))
    Rs = S[:, :, None] * R * S[:, None, :]
    Gs = S[:, :, None] * (np.swapaxes(Phi, 1, 2) @ Phi) * S[:, None, :]
    L = np.linalg.cholesky(Rs)
    Linv = np.linalg.solve(L, np.broadcast_to(np.eye(L.shape[-1]), L.shape))      # one triangular inverse, then products
    B = Linv @ Gs @ np.swapaxes(Linv, 1, 2)                                       # L^{-1} Gs L^{-T}
    lam, V = np.linalg.eigh(0.5 * (B + np.swapaxes(B, 1, 2)))
    W = S[:, :, None] * (np.swapaxes(Linv, 1, 2) @ V)                             # S L^{-T} V
    return W, np.maximum(lam, 0.0), np.einsum('gki,k->gi', W, a)


def _solve(Phi, R, E, a, weight, constrain):
    """Fit ``E (G, P, M)`` with the designs ``Phi (G, M, K)``, ``R (G, K, K)``: ``P`` voxels share each design.
    Returns ``c (G, P, K)``, the weights, the grid-edge flags and the GCV values at the weights, each ``(G, P)``."""
    M = Phi.shape[1]
    W, Lam, at = _spectral(Phi, R, a)
    PW = Phi @ W
    out_c, out_l, out_e, out_g = [], [], [], []
    for lo in range(0, E.shape[1], _CHUNK):
        Ec = E[:, lo:lo + _CHUNK]
        sv = np.einsum('gmk,gpm->gpk', PW, Ec)                    # W' Phi' E
        yy = np.einsum('gpm,gpm->gp', Ec, Ec)
        if weight == 'gcv':
            lams = Lam.max(axis=1)[:, None, None] * _GCV_GRID     # (G, 1, nl)
        else:
            lams = np.full((Lam.shape[0], 1, 1), float(weight))
        lams = np.broadcast_to(lams, Ec.shape[:2] + (lams.shape[-1],))
        qinv = 1.0 / (Lam[:, None, None, :] + lams[..., None])    # (G, P, nl, K)
        s = sv[:, :, None, :]
        ab = at[:, None, None, :]
        Lm = Lam[:, None, None, :]
        if constrain:
            v = np.sum(ab * ab * qinv, axis=-1)                   # a'Q^-1 a
            t = np.sum(ab * qinv * s, axis=-1)                    # a'Q^-1 Phi'E
            d = qinv * (s + ab * ((1.0 - t) / v)[..., None])      # the constrained solution in the W coordinates
            trH = np.sum(qinv * Lm, axis=-1) - np.sum(ab ** 2 * qinv ** 2 * Lm, axis=-1) / v
        else:
            d = qinv * s
            trH = np.sum(qinv * Lm, axis=-1)
        resid = yy[:, :, None] - 2.0 * np.sum(d * s, axis=-1) + np.sum(d * d * Lm, axis=-1)
        den = M - trH
        ok = den > 1e-8 * M
        gcv = np.where(ok, M * resid / np.where(ok, den, 1.0) ** 2, np.inf)
        j = np.argmin(gcv, axis=-1)                               # (G, P)
        dj = np.take_along_axis(d, j[:, :, None, None], axis=2)[:, :, 0, :]
        out_c.append(np.einsum('gik,gpk->gpi', W, dj))
        out_l.append(np.take_along_axis(lams, j[..., None], axis=2)[..., 0])
        out_g.append(np.take_along_axis(gcv, j[..., None], axis=2)[..., 0])
        out_e.append(((j == 0) | (j == lams.shape[-1] - 1)) if lams.shape[-1] > 1 else np.zeros(j.shape, bool))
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


def fit_mapmri(scheme, data, order=6, *, scales=None, rotation=None, weight='gcv', s0=None, mask=None,
               constrain_e0=True):
    """Fit the Laplacian-regularised MAP-MRI basis voxel by voxel. See the module docstring for the refusals.

    ``data`` (..., M); ``order`` even; ``scales`` (3,) or one (3,) per voxel, in m (None: isotropic, from the data);
    ``rotation`` (3, 3) or one per voxel; ``weight`` ``'gcv'``, ``0`` (unregularised) or a positive number; ``s0`` (scalar
    or one per voxel), required if the scheme has no b = 0. ``mask`` (...) bool: only those voxels are fitted (NaN elsewhere).
    ``constrain_e0=False`` drops the equality ``E(0) = 1`` (the plain regularised least squares, the form other
    implementations solve; the b = 0 rows then carry the normalisation)."""
    order = basis._check_order(order)
    if not (isinstance(weight, str) and weight == 'gcv'):
        if isinstance(weight, str) or not float(weight) >= 0:
            raise ValueError(f"weight: 'gcv' or a number >= 0, got {weight!r}")
        weight = float(weight)
    q, tau = _scheme_q(scheme)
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
    shells = np.unique(np.round(bvals[~b0] / 50e6))
    conditions = []
    if len(shells) == 1:
        conditions.append('single_shell')
    if M < K:
        conditions.append('fewer_measurements_than_coefficients')
    if weight == 0.0 and (M < K or len(shells) < 2):
        raise ValueError(f"underdetermined: weight=0 with {M} measurements, {K} coefficients and {len(shells)} non-zero "
                         "shell(s): the unregularised design is rank deficient. Use the Laplacian weight ('gcv' or > 0)")
    for name in conditions:
        warnings.warn(f"{name}: served by the Laplacian-regularised solution (unique, but the data do not determine all "
                      "coefficients)", UserWarning, stacklevel=2)

    if scales is None:
        sel = (~b0) & (bvals <= 1.5 * bvals[~b0].min())
        with np.errstate(invalid='ignore'):
            Dm = -np.log(np.clip(E[:, sel], 1e-6, None)).mean(axis=1) / bvals[sel].mean()
        if not np.all(Dm > 0):
            raise ValueError("scales: the isotropic scale could not be estimated (no signal decay at the lowest shell); "
                             "pass scales=")
        U, shared = np.sqrt(2.0 * tau * Dm)[:, None] * np.ones((1, 3)), False
    else:
        U, shared = _per_voxel(scales, len(flat), vox, (3,), 'scales')
    rot = None
    if rotation is not None:
        rot, shared_rot = _per_voxel(rotation, len(flat), vox, (3, 3), 'rotation')
        shared = shared and shared_rot
    a = basis.mapmri_basis_at_origin(order)

    if shared:                              # one scale and frame for the volume: the design and R are made once
        r0 = None if rot is None else rot[0]
        Phi = basis.mapmri_basis(q, order, U[0], r0)[None]
        R = basis.laplacian_matrix(order, U[0])[None]
        if weight == 0.0:
            ev = np.linalg.eigvalsh(Phi[0].T @ Phi[0])
            if ev[0] <= 1e-12 * ev[-1]:
                raise ValueError("underdetermined: the unregularised design is rank deficient for this scheme and scale")
        C, lam, edge, gcv = (x[0] for x in _solve(Phi, R, E[None], a, weight, constrain_e0))
    else:                                   # a scale per voxel: a design per voxel, batched
        Cs, Ls, Es, Gs = [], [], [], []
        for lo in range(0, len(vox), _CHUNK):
            sl = slice(lo, lo + _CHUNK)
            n = len(U[sl])
            Phi = basis.mapmri_basis(np.broadcast_to(q, (n,) + q.shape), order, U[sl], None if rot is None else rot[sl])
            if weight == 0.0:
                ev = np.linalg.eigvalsh(np.swapaxes(Phi, 1, 2) @ Phi)
                if np.any(ev[:, 0] <= 1e-12 * ev[:, -1]):
                    raise ValueError("underdetermined: the unregularised design is rank deficient for a voxel's scale")
            c, l, e, g = _solve(Phi, basis.laplacian_matrix(order, U[sl]), E[sl][:, None, :], a, weight, constrain_e0)
            Cs.append(c[:, 0])
            Ls.append(l[:, 0])
            Es.append(e[:, 0])
            Gs.append(g[:, 0])
        C, lam, edge, gcv = (np.concatenate(x) for x in (Cs, Ls, Es, Gs))

    def volume(x):
        out = np.full((len(flat),) + x.shape[1:], False if x.dtype == bool else np.nan, dtype=x.dtype)
        out[vox] = x
        return out.reshape(shape + x.shape[1:])

    ra = basis.rtap(C, U)
    delta, Delta = float(scheme.delta[0]), float(scheme.Delta[0])
    note = ("RTAP and the radius 1/sqrt(pi RTAP) assume short pulses and long diffusion times (delta << R^2/D << Delta); "
            f"this scheme has delta = {delta * 1e3:.3g} ms and Delta = {Delta * 1e3:.3g} ms")
    return MapMriFit(
        order=order, shape=shape, coefficients=volume(C), scales=volume(U), rotation=None if rot is None else volume(rot),
        weight=volume(lam), gcv=volume(gcv), gcv_at_edge=volume(edge), rtop=volume(basis.rtop(C, U)), rtap=volume(ra),
        rtpp=volume(basis.rtpp(C, U)), msd=volume(basis.msd(C, U)), laplacian_norm=volume(basis.laplacian_norm(C, U)),
        rtap_radius=volume(basis.rtap_radius(ra)), s0=volume(S0), tau=tau, conditions=tuple(conditions),
        rtap_assumption=note)
