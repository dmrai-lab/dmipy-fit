"""The MAP-MRI basis, its closed forms and the Laplacian-regularised fit.

(a) a Gaussian is the first function alone; (b) the RTAP of an exact cylinder is 1 / (pi R^2); (c) every closed form and
the Laplacian norm are checked by quadrature of the basis itself; (d) a second program (DIPY) -- from a stored reference
made by ``tests/data/mapmri/make_dipy_reference.py`` (its sha256 checked), and live when DIPY is installed.
The refusals and the served conditions of the fit are named and tested one by one."""
import hashlib
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.special import eval_hermite, j1

from dmipy_fit.core.acquisition_scheme import AcquisitionScheme
from dmipy_fit.optimizers import mapmri as fit_module
from dmipy_fit.optimizers.mapmri import fit_mapmri, scales_from_dti
from dmipy_fit.utils import mapmri_basis as mb

DATA = Path(__file__).resolve().parents[3] / 'tests' / 'data' / 'mapmri'


def _directions(n, rng):
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _scheme(shells=(1e9, 2e9, 3e9, 4e9, 5e9), n_dir=30, n_b0=4, seed=0, delta=0.01, Delta=0.03):
    rng = np.random.default_rng(seed)
    b = np.r_[[0.0] * n_b0, np.repeat(shells, n_dir)]
    d = np.r_[[[1.0, 0, 0]] * n_b0, np.concatenate([_directions(n_dir, rng) for _ in shells])]
    return AcquisitionScheme.from_pgse(b, d, delta, Delta)


def _q_of(scheme):
    tau = scheme.Delta[0] - scheme.delta[0] / 3
    return (np.sqrt(scheme.bvalues / tau) / (2 * np.pi))[:, None] * scheme.gradient_directions


def _frame(seed=3):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return Q * np.sign(np.linalg.det(Q))


# ---------------------------------------------------------------- the basis: its index set, its functions

def test_index_set_counts_and_even_parity():
    assert mb.mapmri_n_coefficients(4) == 22 and mb.mapmri_n_coefficients(6) == 50
    for order in (0, 2, 4, 6, 8):
        idx = mb.mapmri_indices(order)
        assert len(idx) == mb.mapmri_n_coefficients(order)
        assert np.all(idx.sum(axis=1) % 2 == 0) and idx.sum(axis=1).max() == order
        assert len({tuple(r) for r in idx}) == len(idx)


@pytest.mark.parametrize('order', [1, 3, 5, -2, 2.5])
def test_odd_order_is_refused_by_name(order):
    with pytest.raises(ValueError, match='odd_order'):
        mb.mapmri_indices(order)


def test_basis_function_is_the_hermite_function_with_phase_and_two_pi():
    """One axis, from the definition with scipy's Hermite polynomials (not the recurrence of the module):
    phi_n = i^-n H_n(2 pi u q) exp(-2 pi^2 u^2 q^2) / sqrt(2^n n!); three axes at even N the product, real."""
    u = np.array([3e-6, 4.5e-6, 6e-6])
    q = np.random.default_rng(0).normal(size=(40, 3)) * 1.5e5
    Phi = mb.mapmri_basis(q, 6, u)
    idx = mb.mapmri_indices(6)
    from math import factorial
    for col in (0, 3, 7, 20, 49):
        n = idx[col]
        ref = np.ones(len(q), complex)
        for k in range(3):
            y = 2 * np.pi * u[k] * q[:, k]
            ref = ref * (1j) ** (-int(n[k])) * eval_hermite(int(n[k]), y) * np.exp(-y * y / 2) / np.sqrt(2.0 ** n[k] * factorial(int(n[k])))
        assert np.max(np.abs(ref.imag)) < 1e-12 * max(1, np.abs(ref).max())
        np.testing.assert_allclose(Phi[:, col], ref.real, rtol=1e-10, atol=1e-12)


def test_origin_row_is_the_basis_at_zero():
    for order in (2, 6):
        np.testing.assert_allclose(mb.mapmri_basis(np.zeros((1, 3)), order, [4e-6, 5e-6, 7e-6])[0],
                                   mb.mapmri_basis_at_origin(order), atol=1e-14)


# ---------------------------------------------------------------- (a) a Gaussian is the first function

@pytest.mark.parametrize('rotated', [False, True])
def test_a_gaussian_signal_is_the_first_function_alone(rotated):
    scheme = _scheme()
    u = np.array([3.5e-6, 5e-6, 8e-6])
    R = _frame() if rotated else np.eye(3)
    q = _q_of(scheme)
    qf = q @ R
    E = np.exp(-2 * np.pi ** 2 * np.sum((u * qf) ** 2, axis=1))          # written out, not through the basis
    fit = fit_mapmri(scheme, E, 6, scales=u, rotation=R if rotated else None, weight=0)
    c = fit.coefficients
    assert abs(c[0] - 1) < 1e-8
    assert np.max(np.abs(c[1:])) < 1e-8
    assert np.isclose(fit.rtop, (2 * np.pi) ** -1.5 / np.prod(u), rtol=1e-8)       # the determinant's own value
    assert np.isclose(fit.msd, np.sum(u ** 2), rtol=1e-8)


# ---------------------------------------------------------------- (c) closed forms by quadrature of the basis

def _quadrature(order, u, c, n_q=96, n_r=61):
    """The propagator of ``E = sum c Phi`` on a grid by numerical Fourier transform of E *samples* (no closed form),
    then the functionals by sums over it."""
    Y = 9.0
    qk = [np.linspace(-Y, Y, n_q, endpoint=False) / (2 * np.pi * uk) for uk in u]
    Q = np.stack(np.meshgrid(*qk, indexing='ij'), -1).reshape(-1, 3)
    E = (mb.mapmri_basis(Q, order, u) @ c).reshape(n_q, n_q, n_q)
    dq = [x[1] - x[0] for x in qk]
    rk = [np.linspace(-7 * uk, 7 * uk, n_r) for uk in u]
    F = [np.exp(-2j * np.pi * rk[k][:, None] * qk[k][None, :]) * dq[k] for k in range(3)]
    P = np.einsum('ia,jb,kc,abc->ijk', F[0], F[1], F[2], E, optimize=True).real
    dr = [x[1] - x[0] for x in rk]
    mid = n_r // 2
    X, Yg, Z = np.meshgrid(*rk, indexing='ij')
    r2 = X ** 2 + Yg ** 2 + Z ** 2
    dV = np.prod(dr)
    return dict(
        e0=P.sum() * dV,
        rtop=P[mid, mid, mid],
        rtap=P[mid, mid, :].sum() * dr[2],
        rtpp=P[:, :, mid].sum() * dr[0] * dr[1],
        msd=(r2 * P).sum() * dV,
        U=16 * np.pi ** 4 * (r2 ** 2 * P ** 2).sum() * dV)


@pytest.mark.parametrize('u', [np.array([4e-6, 4e-6, 4e-6]), np.array([3e-6, 4.5e-6, 7e-6])], ids=['isotropic', 'anisotropic'])
def test_c_closed_forms_equal_quadrature_of_the_basis(u):
    order = 4
    rng = np.random.default_rng(5)
    c = rng.normal(size=mb.mapmri_n_coefficients(order)) * 0.4
    c[0] = 1.0
    ref = _quadrature(order, u, c)
    np.testing.assert_allclose(c @ mb.mapmri_basis_at_origin(order), ref['e0'], rtol=1e-6)
    np.testing.assert_allclose(mb.rtop(c, u), ref['rtop'], rtol=1e-6)
    np.testing.assert_allclose(mb.rtap(c, u), ref['rtap'], rtol=1e-6)
    np.testing.assert_allclose(mb.rtpp(c, u), ref['rtpp'], rtol=1e-6)
    np.testing.assert_allclose(mb.msd(c, u), ref['msd'], rtol=1e-6)
    np.testing.assert_allclose(mb.laplacian_norm(c, u), ref['U'], rtol=1e-5)


def test_c_laplacian_matrix_by_finite_differences_of_the_basis():
    """R[n, m] = int Lap(Phi_n) Lap(Phi_m) dq, the Laplacian by a fine central difference of the *basis itself*, in 3D
    on a grid; the finite difference converges as h^2, so Richardson over two spacings is compared at 1e-3."""
    order, u = 2, np.array([4e-6, 5e-6, 6e-6])
    K = mb.mapmri_n_coefficients(order)

    def U_matrix(n, Y=8.0):
        qk = [np.linspace(-Y, Y, n) / (2 * np.pi * uk) for uk in u]
        h = [x[1] - x[0] for x in qk]
        Q = np.stack(np.meshgrid(*qk, indexing='ij'), -1).reshape(-1, 3)
        Phi = mb.mapmri_basis(Q, order, u).reshape(n, n, n, K)
        lap = sum((np.roll(Phi, 1, k) - 2 * Phi + np.roll(Phi, -1, k)) / h[k] ** 2 for k in range(3))
        lap = lap[1:-1, 1:-1, 1:-1].reshape(-1, K)
        return lap.T @ lap * np.prod(h)

    a, b = U_matrix(41), U_matrix(81)
    # h2 = h1/2 (grids 41 and 81 share the span): R = (4 b - a) / 3
    rich = (4 * b - a) / 3
    R = mb.laplacian_matrix(order, u)
    np.testing.assert_allclose(rich, R, rtol=0, atol=2e-3 * np.abs(R).max())


def test_laplacian_matrix_is_symmetric_positive_definite_and_scales_with_the_voxel_scales():
    u = np.array([[3e-6, 4e-6, 5e-6], [5e-6, 5e-6, 5e-6]])
    R = mb.laplacian_matrix(6, u)
    assert R.shape == (2, 50, 50)
    np.testing.assert_allclose(R, np.swapaxes(R, -1, -2), rtol=1e-12, atol=0)
    assert np.all(np.linalg.eigvalsh(R) > 0)
    np.testing.assert_allclose(R[1], mb.laplacian_matrix(6, u[1]), rtol=1e-13)


# ---------------------------------------------------------------- (b) an exact cylinder

def test_b_rtap_of_an_exact_cylinder_is_one_over_pi_r_squared():
    """Short pulses, long time: E(q) = [2 J1(x)/x]^2 e^{-4 pi^2 tau D q_par^2}, x = 2 pi q_perp R. The disk is not smooth,
    so the truncated series is within a few per cent at order 6."""
    R, Dpar = 4e-6, 1e-9
    n = 60
    i = np.arange(n) + 0.5
    z = 1 - i / n
    phi = np.pi * (1 + 5 ** 0.5) * i
    dirs = np.stack([np.sqrt(1 - z ** 2) * np.cos(phi), np.sqrt(1 - z ** 2) * np.sin(phi), z], 1)
    qs = np.linspace(0.12, 1.0, 10) * 14 / (2 * np.pi * R)
    b = np.r_[0, np.repeat(4 * np.pi ** 2 * qs ** 2 * 0.0267, n)]
    d = np.r_[[[0, 0, 1.0]], np.tile(dirs, (10, 1))]
    scheme = AcquisitionScheme.from_pgse(b, d, 0.01, 0.03)
    tau = scheme.Delta[0] - scheme.delta[0] / 3
    q = _q_of(scheme)
    x = 2 * np.pi * np.hypot(q[:, 0], q[:, 1]) * R
    xs = np.maximum(x, 1e-9)
    E = np.where(x > 1e-9, (2 * j1(xs) / xs) ** 2, 1.0) * np.exp(-4 * np.pi ** 2 * tau * Dpar * q[:, 2] ** 2)
    fit = fit_mapmri(scheme, E, 6, scales=[R / 2, R / 2, np.sqrt(2 * Dpar * tau)])
    assert np.isclose(fit.rtap * np.pi * R ** 2, 1.0, atol=0.08), fit.rtap * np.pi * R ** 2
    assert np.isclose(fit.rtap_radius, R, rtol=0.05)


# ---------------------------------------------------------------- (d) a second program

def _reference():
    path = DATA / 'dipy_reference.npz'
    want = (DATA / 'dipy_reference.sha256').read_text().split()[0]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == want, 'the DIPY reference does not match its sha256'
    return np.load(path)


def _dipy_to_ours(ref):
    """Our basis axes in DIPY's: DIPY's special axis (RTAP/RTPP) is its first, the largest scale; ours is the third.
    Returns ``scales (m)``, ``rotation``, and the DIPY coefficients re-ordered to our index set."""
    p = [1, 2, 0]
    u = ref['mu_mm'] * 1e-3
    idx_d = [tuple(r) for r in ref['index']]
    order = [idx_d.index(tuple(np.asarray(r)[np.argsort(p)])) for r in mb.mapmri_indices(6)]
    return u[p], ref['frame'][:, p], order


def _scheme_of(ref):
    """A scheme with the reference's q-values. Versions of the acquisition package differ in the third digit of the pulse
    timings they give this scheme (10 ms or 9.97 ms), so the b-values are scaled to its own diffusion time."""
    def tau(delta, Delta):
        return Delta - delta / 3
    probe = AcquisitionScheme.from_pgse(ref['bvalues'], ref['directions'], 0.01, 0.03)
    b = ref['bvalues'] * tau(probe.delta[0], probe.Delta[0]) / tau(ref['delta'], ref['Delta'])
    scheme = AcquisitionScheme.from_pgse(b, ref['directions'], 0.01, 0.03)
    q = np.sqrt(ref['bvalues'] / tau(ref['delta'], ref['Delta'])) / (2 * np.pi)
    np.testing.assert_allclose(np.linalg.norm(_q_of(scheme), axis=1), q, rtol=1e-9)
    return scheme


def test_d_dipy_reference_basis_closed_forms_and_fit():
    ref = _reference()
    scheme = _scheme_of(ref)
    u, rot, order = _dipy_to_ours(ref)
    c = ref['coefficients'][order]
    # the basis: DIPY's own coefficients on our design reproduce DIPY's fitted signal
    Phi = mb.mapmri_basis(_q_of(scheme), 6, u, rot)
    np.testing.assert_allclose(Phi @ c, ref['fitted_signal'], rtol=0, atol=1e-12)
    # the closed forms on DIPY's coefficients: DIPY's units are mm
    np.testing.assert_allclose(mb.rtop(c, u) * 1e-9, ref['rtop'], rtol=1e-10)
    np.testing.assert_allclose(mb.rtap(c, u) * 1e-6, ref['rtap'], rtol=1e-10)
    np.testing.assert_allclose(mb.rtpp(c, u) * 1e-3, ref['rtpp'], rtol=1e-10)
    np.testing.assert_allclose(mb.msd(c, u) * 1e6, ref['msd'], rtol=1e-10)
    np.testing.assert_allclose(mb.laplacian_norm(c, u) * 1e3, ref['laplacian_norm'], rtol=1e-10)
    # the fit: the same constrained least squares; DIPY's solver lands within 2e-4 of the exact optimum
    ours = fit_mapmri(scheme, ref['signal'], 6, scales=u, rotation=rot, weight=0).coefficients
    np.testing.assert_allclose(ours, c, rtol=0, atol=5e-4)
    assert abs(ours @ mb.mapmri_basis_at_origin(6) - 1) < 1e-12


def test_d_dipy_regularised_fit_is_a_free_fit_rescaled():
    """DIPY's Laplacian-regularised coefficients are those of a fit without the condition E(0) = 1, divided by the E(0) it
    returns; ours are the optimum under the condition. The two agree where the weight is small and part as it grows."""
    ref = _reference()
    u, rot, order = _dipy_to_ours(ref)
    theirs = ref['coefficients_laplacian'][order]
    Phi, a = mb.mapmri_basis(_q_of(_scheme_of(ref)), 6, u, rot), mb.mapmri_basis_at_origin(6)
    R, weight = mb.laplacian_matrix(6, u), 0.05 * 1e3                # DIPY's norm is in mm: 1e3 of ours
    free = np.linalg.solve(Phi.T @ Phi + weight * R, Phi.T @ ref['signal'])
    np.testing.assert_allclose(free / (a @ free), theirs, rtol=0, atol=1e-12)
    ours = fit_mapmri(_scheme_of(ref), ref['signal'], 6, scales=u, rotation=rot, weight=weight).coefficients
    assert np.abs(ours - theirs).max() > 1e-3

    def objective(c):
        return np.sum((ref['signal'] - Phi @ c) ** 2) + weight * c @ R @ c
    assert abs(a @ ours - 1) < 1e-12 and objective(ours) < objective(theirs)


def test_d_dipy_live_when_installed():
    pytest.importorskip('dipy')
    from dipy.core.gradients import gradient_table
    from dipy.reconst.mapmri import MapmriModel
    ref = _reference()
    scheme = _scheme_of(ref)
    gtab = gradient_table(ref['bvalues'] / 1e6, bvecs=ref['directions'], big_delta=float(ref['Delta']),
                          small_delta=float(ref['delta']), b0_threshold=0)
    fit = MapmriModel(gtab, radial_order=6, laplacian_regularization=False, positivity_constraint=False,
                      anisotropic_scaling=True, bval_threshold=1e4).fit(ref['signal'])
    u, rot, order = _dipy_to_ours({**{k: ref[k] for k in ref.files}, 'mu_mm': fit.mu, 'frame': fit.R})
    c = fit.mapmri_coeff[order]
    np.testing.assert_allclose(mb.mapmri_basis(_q_of(scheme), 6, u, rot) @ c, fit.fitted_signal(), atol=1e-12)
    np.testing.assert_allclose(mb.rtap(c, u) * 1e-6, fit.rtap(), rtol=1e-10)
    np.testing.assert_allclose(mb.laplacian_norm(c, u) * 1e3, fit.norm_of_laplacian_signal(), rtol=1e-10)


# ---------------------------------------------------------------- the fit: constraint, weight, refusals

def _noisy(scheme, u, n_vox, noise, seed=1):
    rng = np.random.default_rng(seed)
    q = _q_of(scheme)
    E = np.exp(-2 * np.pi ** 2 * np.sum((u * q) ** 2, axis=1)) * 0.8 + 0.2 * np.exp(-2 * np.pi ** 2 * np.sum(q ** 2, axis=1) * 3e-11 * 0.0267)
    E = E / E[0]
    return E, np.broadcast_to(E, (n_vox, len(E))) + noise * rng.normal(size=(n_vox, len(E)))


def test_constraint_E0_is_exact_and_gcv_beats_the_unregularised_fit():
    scheme = _scheme()
    u = np.array([5e-6, 5e-6, 5e-6])
    truth, data = _noisy(scheme, u, 40, 0.03)
    data[:, :4] = 1.0
    fit = fit_mapmri(scheme, data, 6, scales=u)
    a = mb.mapmri_basis_at_origin(6)
    np.testing.assert_allclose(fit.coefficients @ a, 1.0, atol=1e-10)
    assert np.all(fit.weight > 0)
    Phi = mb.mapmri_basis(_q_of(scheme), 6, u)
    free = fit_mapmri(scheme, data, 6, scales=u, weight=0)
    err_gcv = np.linalg.norm(fit.coefficients @ Phi.T - truth, axis=1).mean()
    err_free = np.linalg.norm(free.coefficients @ Phi.T - truth, axis=1).mean()
    assert err_gcv < 0.8 * err_free, (err_gcv, err_free)
    # a very large weight: the smoothest signal with E(0) = 1 -- still exact at the origin, not the data
    big = fit_mapmri(scheme, data, 6, scales=u, weight=1e12)
    np.testing.assert_allclose(big.coefficients @ a, 1.0, atol=1e-10)


def test_gcv_weight_is_the_minimum_of_the_dense_gcv_curve():
    """The weight GCV picks, against GCV computed with dense algebra: the hat matrix of the affine constrained fit is
    got column by column from the KKT system (not from the spectral formulas of the module)."""
    from scipy.linalg import eigh
    scheme = _scheme(shells=(1e9, 3e9), n_dir=30)          # 64 measurements, 50 coefficients: one degree of freedom matters
    u = np.array([4e-6, 5e-6, 6e-6])
    _, data = _noisy(scheme, u, 1, 0.03, seed=7)
    data[:, :4] = 1.0
    y = data[0]
    fit = fit_mapmri(scheme, y, 6, scales=u)
    Phi = mb.mapmri_basis(_q_of(scheme), 6, u)
    R = mb.laplacian_matrix(6, u)
    a = mb.mapmri_basis_at_origin(6)
    M = len(y)
    lam_max = eigh(Phi.T @ Phi, R, eigvals_only=True).max()

    def gcv(lam):
        KKT = np.block([[Phi.T @ Phi + lam * R, a[:, None]], [a[None], np.zeros((1, 1))]])
        rhs = np.vstack([Phi.T, np.zeros((1, M))])
        Hc = np.linalg.solve(KKT, rhs)[:50]                         # c = Hc y + g
        g = np.linalg.solve(KKT, np.r_[np.zeros(50), 1.0])[:50]
        resid = y - Phi @ (Hc @ y + g)
        return M * resid @ resid / (M - np.trace(Phi @ Hc)) ** 2

    grid = lam_max * fit_module._GCV_GRID
    curve = [gcv(l) for l in grid]
    best = grid[np.argmin(curve)]
    assert np.isclose(fit.weight, best, rtol=1e-9), (fit.weight, best)
    assert np.isclose(fit.gcv, min(curve), rtol=1e-8), (fit.gcv, min(curve))


def test_fixed_weight_matches_a_direct_kkt_solution():
    scheme = _scheme()
    u = np.array([4e-6, 5e-6, 6e-6])
    _, data = _noisy(scheme, u, 1, 0.02)
    data[:, :4] = 1.0                                     # S0 = 1 exactly, so the fit's normalisation is the identity
    lam = 3.0
    fit = fit_mapmri(scheme, data[0], 6, scales=u, weight=lam)
    Phi = mb.mapmri_basis(_q_of(scheme), 6, u)
    R = mb.laplacian_matrix(6, u)
    a = mb.mapmri_basis_at_origin(6)
    KKT = np.block([[Phi.T @ Phi + lam * R, a[:, None]], [a[None], np.zeros((1, 1))]])
    sol = np.linalg.solve(KKT, np.r_[Phi.T @ data[0], 1.0])[:50]
    np.testing.assert_allclose(fit.coefficients, sol, rtol=1e-6, atol=1e-8)


def test_no_b0_is_refused_by_name_and_served_with_s0():
    scheme = _scheme()
    keep = scheme.bvalues > 1e7
    E = np.exp(-scheme.bvalues * 1e-9)
    # a scheme without b = 0: the diffusion-weighted rows only, built without the b = 0 requirement
    from dmipy_replay.sequences import pgse
    seq = pgse(scheme.gradient_directions[keep], 0.01, 0.03, bvalues=scheme.bvalues[keep], TE=None, n_t=1000,
               slew_rate=np.inf, timing=None)
    dwi = AcquisitionScheme(seq, require_b0=False)
    assert dwi.number_of_b0s == 0
    with pytest.raises(ValueError, match='no_b0'):
        fit_mapmri(dwi, E[keep], 6, scales=[5e-6] * 3)
    served = fit_mapmri(dwi, E[keep], 6, scales=[5e-6] * 3, s0=1.0)
    assert np.all(np.isfinite(served.coefficients)) and served.s0 == 1.0


def test_one_shell_and_fewer_measurements_than_coefficients_are_served_by_name_not_silently():
    one_shell = _scheme(shells=(3e9,), n_dir=60)
    E = np.exp(-one_shell.bvalues * 1e-9)
    with pytest.warns(UserWarning, match='single_shell'):
        fit = fit_mapmri(one_shell, E, 6, scales=[5e-6] * 3)
    assert 'single_shell' in fit.conditions and np.all(np.isfinite(fit.coefficients))
    few = _scheme(shells=(1e9, 3e9), n_dir=10)
    assert len(few.bvalues) < 50
    E = np.exp(-few.bvalues * 1e-9)
    with pytest.warns(UserWarning, match='fewer_measurements_than_coefficients'):
        fit = fit_mapmri(few, E, 6, scales=[5e-6] * 3)
    assert 'fewer_measurements_than_coefficients' in fit.conditions
    assert abs(fit.coefficients @ mb.mapmri_basis_at_origin(6) - 1) < 1e-10
    # the unregularised problem is not solvable there: refused, never answered
    with pytest.raises(ValueError, match='underdetermined'):
        fit_mapmri(few, E, 6, scales=[5e-6] * 3, weight=0)
    with pytest.raises(ValueError, match='underdetermined'):
        fit_mapmri(one_shell, np.exp(-one_shell.bvalues * 1e-9), 6, scales=[5e-6] * 3, weight=0)


def test_several_diffusion_times_and_waveforms_are_refused_by_name():
    a = _scheme(delta=0.01, Delta=0.03)
    b = _scheme(delta=0.01, Delta=0.05, seed=2)
    both = AcquisitionScheme.concatenate([a, b])
    with pytest.raises(ValueError, match='mixed_diffusion_times'):
        fit_mapmri(both, np.exp(-both.bvalues * 1e-9), 6, scales=[5e-6] * 3)
    ogse = AcquisitionScheme.from_ogse(a.bvalues, a.gradient_directions, 100.0, 0.02, TE=0.08)
    with pytest.raises(ValueError, match='not_pgse|mixed_diffusion_times'):
        fit_mapmri(ogse, np.exp(-ogse.bvalues * 1e-9), 6, scales=[5e-6] * 3)


def test_rtap_assumption_names_the_schemes_own_pulse_timings():
    scheme = _scheme(delta=0.0125, Delta=0.0425)
    fit = fit_mapmri(scheme, np.exp(-scheme.bvalues * 1e-9), 6, scales=[5e-6] * 3)
    note = fit.rtap_assumption
    assert f'delta = {scheme.delta[0] * 1e3:.3g} ms' in note and f'Delta = {scheme.Delta[0] * 1e3:.3g} ms' in note
    assert 'short pulses' in note and 'long' in note


def test_scales_from_dti_puts_the_principal_axis_third():
    evals = np.array([[2e-9, 1e-9, 0.5e-9]])
    evecs = np.eye(3)[None]
    u, R = scales_from_dti(evals, evecs, 0.03)
    np.testing.assert_allclose(u[0], np.sqrt(2 * 0.03 * np.array([0.5e-9, 1e-9, 2e-9])))
    np.testing.assert_array_equal(R[0, :, 2], [1, 0, 0])


def test_isotropic_scale_is_estimated_per_voxel_when_none_is_given():
    scheme = _scheme()
    tau = scheme.Delta[0] - scheme.delta[0] / 3
    D = np.array([0.7e-9, 1.4e-9])
    data = np.exp(-scheme.bvalues[None, :] * D[:, None])
    fit = fit_mapmri(scheme, data, 6)
    np.testing.assert_allclose(fit.scales[:, 0], np.sqrt(2 * tau * D), rtol=1e-9)
    assert fit.scales.shape == (2, 3)


# ---------------------------------------------------------------- time: the design once per scale

def test_the_design_is_made_once_for_a_shared_scale_and_per_chunk_otherwise(monkeypatch):
    scheme = _scheme()
    calls = []
    real = mb.mapmri_basis

    def counting(q, order, scales, rotation=None):
        calls.append(np.shape(scales))
        return real(q, order, scales, rotation)

    monkeypatch.setattr(fit_module.basis, 'mapmri_basis', counting)
    data = np.broadcast_to(np.exp(-scheme.bvalues * 1e-9), (800, len(scheme.bvalues))).copy()
    fit_mapmri(scheme, data, 6, scales=[5e-6] * 3)
    assert calls == [(3,)], calls                       # one design for 800 voxels
    calls.clear()
    fit_mapmri(scheme, data, 6, scales=np.tile([5e-6, 5e-6, 6e-6], (800, 1)))
    assert len(calls) == 2 and calls[0] == (fit_module._CHUNK, 3)      # batched: a design per voxel, chunked


def _counting(monkeypatch):
    """Count the designs made (``mapmri_basis`` calls, with the number of scales each) and the eigenproblems solved
    (``_spectral``, with the number of designs each) by the fit."""
    designs, eigen = [], []
    real_basis, real_spectral = mb.mapmri_basis, fit_module._spectral

    def counting_basis(q, order, scales, rotation=None):
        designs.append(int(np.prod(np.shape(scales)[:-1])))
        return real_basis(q, order, scales, rotation)

    def counting_spectral(Phi, R, A):
        eigen.append(Phi.shape[0])
        return real_spectral(Phi, R, A)

    monkeypatch.setattr(fit_module.basis, 'mapmri_basis', counting_basis)
    monkeypatch.setattr(fit_module, '_spectral', counting_spectral)
    return designs, eigen


def test_ten_thousand_voxels_at_order_six_with_a_shared_scale_take_seconds(monkeypatch):
    """The name keeps its history; the test is judged by the COUNT of designs and eigenproblems made (one of each for the
    volume), the time is printed, not judged (it depends on the machine)."""
    scheme = _scheme()
    rng = np.random.default_rng(0)
    E = np.exp(-scheme.bvalues * 1e-9)
    data = E + 0.01 * rng.normal(size=(10000, len(E)))
    designs, eigen = _counting(monkeypatch)
    t = time.perf_counter()
    fit = fit_mapmri(scheme, data, 6, scales=[5e-6, 5e-6, 7e-6])
    print(f"10000 voxels, order 6, one scale: {time.perf_counter() - t:.1f} s")
    assert np.all(np.isfinite(fit.coefficients))
    assert designs == [1] and eigen == [1], (designs, eigen)


@pytest.mark.slow
def test_ten_thousand_voxels_at_order_six_with_a_scale_per_voxel_take_under_a_minute(monkeypatch):
    """Anisotropic scales per voxel mean a design, a Laplacian matrix and a 50 x 50 eigendecomposition per voxel: counted in
    batches of ``_CHUNK`` (the name keeps its history); the time is printed, not judged."""
    scheme = _scheme()
    rng = np.random.default_rng(0)
    E = np.exp(-scheme.bvalues * 1e-9)
    data = E + 0.01 * rng.normal(size=(10000, len(E)))
    designs, eigen = _counting(monkeypatch)
    t = time.perf_counter()
    fit = fit_mapmri(scheme, data, 6)
    print(f"10000 voxels, order 6, a scale per voxel: {time.perf_counter() - t:.1f} s")
    assert np.all(np.isfinite(fit.coefficients))
    batches = [fit_module._CHUNK] * 20
    assert designs == batches and eigen == batches, (designs, eigen)
