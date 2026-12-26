"""The MAP-MRI basis over space and time, and the one-dimensional form.

Closed forms are checked by quadrature (the time matrices by Gauss-Laguerre with Laguerre polynomials from SciPy, the space
matrices and the space-time Laplacian norm on grids); the fit by a Gaussian of free diffusion over several times and by an
exact restricted signal over q and time (the cylinder at short pulses, in its spectral form), the found RTAP(tau) beside the
exact one; a second program (DIPY's ``qtdmri``) from a stored reference. The one-dimensional form: the complex design, the
fits of the complex signal, of its magnitude and by the Rician likelihood. Wall-clock times are printed, not judged: the
tests count the designs and eigenproblems made instead."""
import hashlib
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.special import eval_genlaguerre, eval_hermite, eval_laguerre, ive, j1, jnp_zeros, jv, jvp, roots_laguerre

from dmipy_fit.core.acquisition_scheme import AcquisitionScheme
from dmipy_fit.optimizers import mapmri as fit_module
from dmipy_fit.optimizers.mapmri import fit_mapmri, fit_mapmri_1d
from dmipy_fit.utils import mapmri_basis as mb

DATA = Path(__file__).resolve().parents[3] / 'tests' / 'data' / 'mapmri'


def _multi_time_scheme(Deltas, qs, delta=0.004, n_dir=20, n_b0=2, seed=0, dirs=None, b0_dir=(1.0, 0, 0)):
    """One PGSE scheme per Delta (b-values for the same q at every time), concatenated; returns the scheme, q (M, 3) in 1/m
    and tau (M,) *as the scheme has them* (versions of the acquisition package round the timings differently)."""
    rng = np.random.default_rng(seed)
    parts = []
    for Dl in Deltas:
        tau = Dl - delta / 3
        if dirs is None:
            d = rng.normal(size=(n_dir, 3))
            d = d / np.linalg.norm(d, axis=1, keepdims=True)
        else:
            d = dirs
        b = np.r_[[0.0] * n_b0, np.repeat(4 * np.pi ** 2 * np.asarray(qs) ** 2 * tau, len(d))]
        g = np.r_[[b0_dir] * n_b0, np.tile(d, (len(qs), 1)) if dirs is not None else np.concatenate([d] * len(qs))]
        parts.append(AcquisitionScheme.from_pgse(b, g, delta, Dl))
    scheme = AcquisitionScheme.concatenate(parts)
    tau = np.asarray(scheme.Delta) - np.asarray(scheme.delta) / 3
    q = (np.sqrt(scheme.bvalues / tau) / (2 * np.pi))[:, None] * np.asarray(scheme.gradient_directions)
    return scheme, q, tau


def _gaussian_case(D=1e-9, Deltas=(0.02, 0.027, 0.035, 0.045)):
    scheme, q, tau = _multi_time_scheme(Deltas, np.linspace(0.1, 1, 6) * 2.4e5)
    E = np.exp(-4 * np.pi ** 2 * D * tau * np.sum(q ** 2, axis=1))
    taus = np.unique(np.round(tau[scheme.bvalues > 0], 9))
    return scheme, q, tau, E, taus


# ---------------------------------------------------------------- the time factor

def _tilde(k, p, x):
    """exp(x/2) d^p/dx^p [exp(-x/2) L_k(x)] for p = 0, 2 from SciPy's Laguerre polynomials (not the recurrence of the module)."""
    L = eval_laguerre(k, x)
    if p == 0:
        return L
    d1 = -eval_genlaguerre(k - 1, 1, x) if k >= 1 else 0 * x
    d2 = eval_genlaguerre(k - 2, 2, x) if k >= 2 else 0 * x
    return d2 - d1 + L / 4


def test_time_functions_are_the_laguerre_functions_orthonormal_and_one_at_zero():
    ut, n = 70.0, 5
    x, w = roots_laguerre(40)
    T = mb.time_functions(x / ut, n - 1, ut)
    for k in range(n):
        np.testing.assert_allclose(T[:, k] * np.exp(x / 2), eval_laguerre(k, x), rtol=1e-11, atol=1e-12)
    gram = np.einsum('i,ij,ik->jk', w, T * np.exp(x / 2)[:, None], T * np.exp(x / 2)[:, None]) / ut      # int T_j T_k dtau
    np.testing.assert_allclose(gram, np.eye(n) / ut, atol=1e-10 / ut)
    np.testing.assert_allclose(mb.time_functions(np.array([0.0]), n - 1, ut), np.ones((1, n)), atol=1e-15)


@pytest.mark.parametrize('bad', [-1, 1.5])
def test_time_order_must_be_a_non_negative_integer(bad):
    with pytest.raises(ValueError, match='time_order'):
        mb.time_functions(np.array([0.01]), bad, 50.0)


def test_time_matrices_equal_quadrature_term_by_term():
    """Every M^{pr} (p, r in 0, 2) against Gauss-Laguerre of the SciPy Laguerre polynomials and their derivatives."""
    ut, n = 70.0, 5
    x, w = roots_laguerre(40)
    M = mb.time_matrices(n - 1, ut)
    assert set(M) == {(0, 0), (0, 2), (2, 0), (2, 2)}
    for (p, r), got in M.items():
        want = np.array([[np.sum(w * _tilde(j, p, x) * _tilde(k, r, x)) for k in range(n)] for j in range(n)]) * ut ** (p + r - 1)
        np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11 * np.abs(want).max())
    assert not np.allclose(M[(0, 2)], M[(2, 0)])            # the cross term is not symmetric: the layout matters


# ---------------------------------------------------------------- the space matrices and the space-time Laplacian

def _grid(order, u, n, Y=8.0):
    qk = [np.linspace(-Y, Y, n) / (2 * np.pi * uk) for uk in u]
    h = [x[1] - x[0] for x in qk]
    Q = np.stack(np.meshgrid(*qk, indexing='ij'), -1).reshape(-1, 3)
    Phi = mb.mapmri_basis(Q, order, u).reshape(n, n, n, -1)
    lap = sum((np.roll(Phi, 1, k) - 2 * Phi + np.roll(Phi, -1, k)) / h[k] ** 2 for k in range(3))
    return Phi[1:-1, 1:-1, 1:-1].reshape(-1, Phi.shape[-1]), lap[1:-1, 1:-1, 1:-1].reshape(-1, Phi.shape[-1]), np.prod(h)


def test_gram_and_cross_matrices_equal_quadrature_of_the_basis():
    """G = int Phi Phi and C = int Phi Laplacian(Phi) on a 3D grid (the Laplacian by a central difference of the basis
    itself, Richardson over two spacings as for R)."""
    order, u = 2, np.array([4e-6, 5e-6, 6e-6])
    P1, L1, d1 = _grid(order, u, 41)
    P2, L2, d2 = _grid(order, u, 81)
    G = mb.gram_matrix(order, u)
    np.testing.assert_allclose(P2.T @ P2 * d2, G, rtol=0, atol=1e-6 * np.abs(G).max())
    C = mb.laplacian_cross_matrix(order, u)
    rich = (4 * (P2.T @ L2 * d2) - P1.T @ L1 * d1) / 3
    np.testing.assert_allclose(rich, C, rtol=0, atol=2e-3 * np.abs(C).max())
    np.testing.assert_allclose(C, C.T, rtol=1e-12, atol=1e-12 * np.abs(C).max())


def _spacetime_norm_by_quadrature(order, to, u, ut, kappa, c, n):
    """U = int int (Lap_q E + kappa E_tautau)^2 dq dtau: the space on an n^3 grid (the Laplacian of Phi by a central
    difference), the time by Gauss-Laguerre of the SciPy polynomials; E = sum c_ik Phi_i(q) T_k(tau)."""
    K, nt = mb.mapmri_n_coefficients(order), to + 1
    P, L, dq = _grid(order, u, n)
    x, w = roots_laguerre(30)
    c = c.reshape(K, nt)
    total = 0.0
    for xi, wi in zip(x, w):
        lap_t = L @ (c @ np.array([_tilde(k, 0, xi) for k in range(nt)]))                 # e^{x/2} * Lap E
        tt = P @ (c @ np.array([_tilde(k, 2, xi) for k in range(nt)])) * ut ** 2           # e^{x/2} * E_tautau
        total += wi * np.sum((lap_t + kappa * tt) ** 2) * dq / ut
    return total


def test_spacetime_laplacian_norm_equals_quadrature_over_space_and_time():
    order, to, ut = 2, 2, 60.0
    u = np.array([4e-6, 5e-6, 6e-6])
    kappa = mb.default_kappa(u, ut)
    c = np.random.default_rng(4).normal(size=mb.mapmri_n_coefficients(order) * (to + 1))
    a, b = (_spacetime_norm_by_quadrature(order, to, u, ut, kappa, c, n) for n in (41, 81))
    rich = (4 * b - a) / 3
    got = mb.spacetime_laplacian_norm(c, u, order, to, ut)
    np.testing.assert_allclose(got, rich, rtol=3e-3)
    # a non-default kappa goes through the same formula
    np.testing.assert_allclose(mb.spacetime_laplacian_norm(c, u, order, to, ut, kappa=2 * kappa),
                               (4 * _spacetime_norm_by_quadrature(order, to, u, ut, 2 * kappa, c, 81)
                                - _spacetime_norm_by_quadrature(order, to, u, ut, 2 * kappa, c, 41)) / 3, rtol=3e-3)


@pytest.mark.parametrize('order,to', [(2, 1), (4, 3), (6, 4)])
def test_spacetime_laplacian_matrix_is_symmetric_positive_definite(order, to):
    u = np.array([[3e-6, 4e-6, 5e-6], [5e-6, 5e-6, 5e-6]])
    R = mb.spacetime_laplacian_matrix(order, u, to, 55.0)
    K = mb.mapmri_n_coefficients(order) * (to + 1)
    assert R.shape == (2, K, K)
    np.testing.assert_allclose(R, np.swapaxes(R, -1, -2), rtol=1e-12, atol=1e-12 * np.abs(R).max())
    assert np.all(np.linalg.eigvalsh(R) > 0)
    np.testing.assert_allclose(R[0], mb.spacetime_laplacian_matrix(order, u[0], to, 55.0), rtol=1e-13)


def test_spacetime_laplacian_reduces_to_the_space_matrix_when_kappa_is_zero():
    u = np.array([4e-6, 5e-6, 6e-6])
    R = mb.spacetime_laplacian_matrix(4, u, 2, 50.0, kappa=0.0)
    np.testing.assert_allclose(R, np.kron(mb.laplacian_matrix(4, u), np.eye(3) / 50.0), rtol=1e-12)


# ---------------------------------------------------------------- E(0, tau) = 1 and the indices at a time

def test_origin_condition_is_exact_at_the_measured_times_when_the_time_functions_suffice():
    taus, ut = np.array([0.01, 0.02, 0.035]), 80.0
    A, b, exact = mb.spacetime_origin_constraint(4, 3, ut, taus)         # 3 times, 4 time functions
    assert exact and A.shape == (3, mb.mapmri_n_coefficients(4) * 4)
    c = np.linalg.lstsq(A, b, rcond=None)[0]                              # any solution of A c = b
    np.testing.assert_allclose(mb.origin_signal_at(c, 4, 3, ut, taus), 1.0, atol=1e-10)
    # ... and it cannot hold at every time: E(0, tau) -> 0 as tau -> infinity for any coefficients
    assert abs(mb.origin_signal_at(c, 4, 3, ut, np.array([20.0]))[0]) < 1e-6


def test_origin_condition_with_more_times_than_functions_is_the_least_squares_fit_of_one():
    taus, ut, to = np.array([0.01, 0.02, 0.035, 0.05]), 80.0, 1
    A, b, exact = mb.spacetime_origin_constraint(2, to, ut, taus)
    assert not exact
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    x = ut * taus
    T = np.stack([np.exp(-x / 2) * eval_laguerre(k, x) for k in range(to + 1)], 1)      # independent of the module
    g_ls = np.linalg.lstsq(T, np.ones(4), rcond=None)[0]
    np.testing.assert_allclose(mb.origin_signal_at(c, 2, to, ut, taus), T @ g_ls, atol=1e-10)
    assert np.abs(T @ g_ls - 1).max() > 1e-3                                              # what is left over


def test_indices_at_a_time_are_the_spatial_closed_forms_of_the_time_summed_coefficients():
    order, to, ut = 4, 2, 70.0
    u = np.array([3e-6, 4.5e-6, 7e-6])
    K, nt = mb.mapmri_n_coefficients(order), to + 1
    rng = np.random.default_rng(2)
    cs, h = rng.normal(size=K), rng.normal(size=nt)
    cs[0] = 1.0
    c = np.outer(cs, h).reshape(-1)                                        # c_ik = c_i h_k: every index is (h . T(tau)) x spatial
    taus = np.array([0.0, 0.01, 0.03])
    ind = mb.spacetime_indices(c, u, order, to, ut, taus)
    x = ut * taus
    ht = np.array([np.exp(-x / 2) * eval_laguerre(k, x) for k in range(nt)]).T @ h
    for name, fn in (('rtop', mb.rtop), ('rtap', mb.rtap), ('rtpp', mb.rtpp), ('msd', mb.msd)):
        np.testing.assert_allclose(ind[name], ht * fn(cs, u), rtol=1e-11)
    assert ind['rtop'].shape == (3,)


# ---------------------------------------------------------------- a Gaussian of free diffusion over several times

def test_a_gaussian_of_free_diffusion_over_several_times():
    D = 1e-9
    scheme, q, tau, E, taus = _gaussian_case(D)
    tm = np.exp(np.log(taus).mean())
    fit = fit_mapmri(scheme, E, 4, time_order=3, scales=[np.sqrt(2 * D * tm)] * 3)
    assert fit.conditions == () and fit.tau is None and fit.coefficients.shape == (mb.mapmri_n_coefficients(4) * 4,)
    np.testing.assert_allclose(fit.taus, taus)
    # the signal over q and time
    Phi = mb.spacetime_basis(q, tau, 4, fit.scales, 3, fit.time_scale)
    assert np.abs(Phi @ fit.coefficients - E).max() < 2e-3
    # E(0, tau) = 1: exact at the measured times (4 times, 4 time functions), what is left between them is reported
    np.testing.assert_allclose(mb.origin_signal_at(fit.coefficients, 4, 3, fit.time_scale, taus), 1.0, atol=1e-9)
    assert fit.e0_deviation < 2e-3
    # the indices as functions of tau against the exact ones of a Gaussian: a fixed scale carries the growth of the width
    # through the time factor, which a four-function basis follows to a few per cent
    rtop_exact, msd_exact = (4 * np.pi * D * taus) ** -1.5, 6 * D * taus
    print('RTOP/exact', np.round(fit.rtop / rtop_exact, 3), 'MSD/exact', np.round(fit.msd / msd_exact, 3))
    np.testing.assert_allclose(fit.rtop, rtop_exact, rtol=0.07)
    np.testing.assert_allclose(fit.msd, msd_exact, rtol=0.08)
    # ... and the same numbers from the closed forms at other times than the measured ones
    mid = 0.5 * (taus[1] + taus[2])
    ind = mb.spacetime_indices(fit.coefficients, fit.scales, 4, 3, fit.time_scale, np.array([mid]))
    np.testing.assert_allclose(ind['rtop'], (4 * np.pi * D * mid) ** -1.5, rtol=0.05)
    assert fit.laplacian_norm > 0 and fit.kappa == pytest.approx(mb.default_kappa(fit.scales, fit.time_scale))


def _free_water_scheme(extra_b0=(), n_b0=2):
    """Free water, b to 11 ms/um^2 *at every time* (8 shells, linear in q), 4 times from 20 to 45 ms, 20 directions, 2 b = 0
    rows per time (``n_b0``); ``extra_b0``: (delta, Delta) of further single b = 0 rows appended at the end."""
    delta, Deltas, nsh = 0.004, (0.02, 0.0275, 0.035, 0.045), 8
    rng = np.random.default_rng(0)
    d = rng.normal(size=(20, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    bs = 1.1e10 * (np.arange(1, nsh + 1) / nsh) ** 2                           # linear in q, the same b at every time
    parts = [AcquisitionScheme.from_pgse(np.r_[[0.0] * n_b0, np.repeat(bs, 20)], np.vstack([np.tile([1.0, 0, 0], (n_b0, 1)), np.concatenate([d] * nsh)]),
                                         delta, Dl) for Dl in Deltas]
    parts += [AcquisitionScheme.from_pgse([0.0], [[1.0, 0, 0]], dl, Dl) for dl, Dl in extra_b0]
    scheme = AcquisitionScheme.concatenate(parts)
    tau = np.asarray(scheme.Delta) - np.asarray(scheme.delta) / 3
    q = (np.sqrt(scheme.bvalues / np.where(tau > 0, tau, 1.0)) / (2 * np.pi))[:, None] * np.asarray(scheme.gradient_directions)
    return scheme, q, tau


def test_free_water_over_space_and_time_signal_and_msd_are_right_rtop_is_not_and_a_higher_order_is_worse():
    """Noise-free free water, weight by cross-validation: the signal and the mean square displacement are reproduced, RTOP
    is up to 10 % (order 6) or 34 % (order 8) too high at the longer times. The limit is the method (one scale for all
    times, an integral beyond the last measured q), not the code; the numbers are the ones in the docstring of the basis."""
    D = 1e-9
    scheme, q, tau = _free_water_scheme()
    E = np.exp(-4 * np.pi ** 2 * D * tau * np.sum(q ** 2, axis=1))
    ratios = {}
    for order in (6, 8):
        with pytest.warns(UserWarning, match='e0_least_squares_in_time'):
            fit = fit_mapmri(scheme, E, order, time_order=2)
        Phi = mb.spacetime_basis(q, tau, order, fit.scales, 2, fit.time_scale)
        assert np.abs(Phi @ fit.coefficients - E).max() < 0.0025
        np.testing.assert_allclose(fit.msd, 6 * D * fit.taus, rtol=0.01)
        ratios[order] = fit.rtop / (4 * np.pi * D * fit.taus) ** -1.5
    print('RTOP/exact order 6', np.round(ratios[6], 2), 'order 8', np.round(ratios[8], 2))
    assert np.all(np.abs(ratios[6] - 1) < 0.12) and ratios[6].max() > 1.08 and np.isclose(ratios[6][0], 1.0, atol=0.02)
    assert np.all(ratios[8] > 1.0) and ratios[8][-1] > 1.3 and ratios[8].max() < 1.4
    assert ratios[8][-1] > ratios[6][-1] + 0.15 and ratios[8][1:].min() > ratios[6][1:].max() - 0.01   # higher order: worse


def test_unweighted_rows_at_a_time_no_weighted_row_measures_serve_s0_and_are_left_out_of_the_design():
    """b = 0 rows whose table states a diffusion time of 0 or 300 ms: not in the design, named; the fit equals the one without
    those rows (the b = 0 rows at the measured times stay, they carry the same time as weighted rows)."""
    D = 1e-9
    base, qb, taub = _free_water_scheme()
    scheme, q, tau = _free_water_scheme(extra_b0=[(0.004, 0.004 + 1e-9), (0.004, 0.3)])
    assert len(tau) == len(taub) + 2 and tau[-1] == pytest.approx(0.3 - 0.004 / 3) and tau[-2] < 1e-2
    E = np.exp(-4 * np.pi ** 2 * D * tau * np.sum(q ** 2, axis=1))
    Eb = E[:-2]
    ref = fit_mapmri(base, Eb, 6, time_order=2)
    assert 'b0_at_unmeasured_time_left_out' not in ref.conditions
    with pytest.warns(UserWarning, match='b0_at_unmeasured_time_left_out'):
        fit = fit_mapmri(scheme, E, 6, time_order=2)
    assert 'b0_at_unmeasured_time_left_out' in fit.conditions
    assert set(fit.conditions) - {'b0_at_unmeasured_time_left_out'} == set(ref.conditions)
    for name in ('coefficients', 'rtop', 'msd', 'weight', 's0', 'e0_deviation'):
        np.testing.assert_array_equal(getattr(fit, name), getattr(ref, name))
    np.testing.assert_array_equal(fit.taus, ref.taus)
    # S0 is still the mean over all the unweighted rows: a bright row at 300 ms moves it
    Eh = E.copy()
    Eh[-1] = 1.2
    with pytest.warns(UserWarning, match='b0_at_unmeasured_time_left_out'):
        fit_h = fit_mapmri(scheme, Eh, 6, time_order=2)
    assert fit_h.s0 == pytest.approx(np.mean(Eh[scheme.bvalues <= scheme.b0_threshold]), rel=1e-12)


def test_unweighted_rows_at_measured_times_stay_in_the_design(monkeypatch):
    """Dropping *all* unweighted rows is not the repair: the b = 0 rows at the measured times are rows of the design (counted
    through the design function), the two at unmeasured times are not."""
    D = 1e-9
    rows = []
    real = fit_module.basis.spacetime_basis

    def counted(q, *a, **k):
        rows.append(np.shape(q)[-2])
        return real(q, *a, **k)

    monkeypatch.setattr(fit_module.basis, 'spacetime_basis', counted)
    for extra in ((), [(0.004, 0.004 + 1e-9), (0.004, 0.3)]):
        scheme, q, tau = _free_water_scheme(extra_b0=extra)
        E = np.exp(-4 * np.pi ** 2 * D * tau * np.sum(q ** 2, axis=1))
        del rows[:]
        fit_mapmri(scheme, E, 4, time_order=2)
        n_weighted = int(np.sum(scheme.bvalues > scheme.b0_threshold))
        assert rows == [n_weighted + 8], (len(extra), rows)                    # 4 times x 2 unweighted rows at measured times


# ---------------------------------------------------------------- an exact restricted signal over q and time

def _cylinder_modes(R, m_max, s_max):
    """The Neumann modes of the disk: ``(m, k, g)`` with ``k = j'_{ms} / R`` and the degeneracy ``g`` (2 for m > 0), and k = 0."""
    out = [(0, 0.0, 1)]
    for m in range(m_max + 1):
        out += [(m, k, 1 if m == 0 else 2) for k in jnp_zeros(m, s_max) / R]
    return out


def _cylinder_signal(q_perp, tau, R, D, modes):
    """Transverse signal of the cylinder at short pulses, uniform start: (1/V) sum_modes exp(-k^2 D tau) |<phi, e^{i q x}>|^2,
    the overlap by the Lommel integral of Bessel functions (the spectral form of Callaghan's series)."""
    kap = 2 * np.pi * np.asarray(q_perp, float)
    V, E = np.pi * R ** 2, np.zeros(np.shape(kap))
    for m, k, g in modes:
        if k == 0.0:
            x = np.maximum(kap * R, 1e-12)
            E = E + (2 * j1(x) / x) ** 2
            continue
        A2 = 1.0 / (2 * np.pi * (R ** 2 / 2) * jv(m, k * R) ** 2 * (1 - m ** 2 / (k * R) ** 2))
        Ir = R * kap * jv(m, k * R) * jvp(m, kap * R) / (k ** 2 - kap ** 2)
        E = E + g * np.exp(-k ** 2 * D * np.asarray(tau)) * A2 * (2 * np.pi) ** 2 * Ir ** 2 / V
    return E


def _cylinder_rtap(tau, R, D, modes):
    """RTAP(tau) = (1/V) tr exp(tau D Laplacian) over the disk = (1/V) sum_modes g exp(-k^2 D tau)."""
    return sum(g * np.exp(-k ** 2 * D * np.asarray(tau)) for m, k, g in modes) / (np.pi * R ** 2)


def test_the_exact_cylinder_helpers_agree_with_their_limits():
    R, D = 4e-6, 1e-9
    modes = _cylinder_modes(R, 40, 40)
    # long time: the signal is the disk's, (2 J1(x)/x)^2; short time: free diffusion with the perimeter correction
    qp = np.array([3e4, 8e4, 1.5e5])
    x = 2 * np.pi * qp * R
    np.testing.assert_allclose(_cylinder_signal(qp, 5.0, R, D, modes), (2 * j1(x) / x) ** 2, rtol=1e-9)
    assert np.isclose(_cylinder_rtap(5.0, R, D, modes) * np.pi * R ** 2, 1.0, rtol=1e-12)
    tau = 1e-4
    free = np.pi * R ** 2 / (4 * np.pi * D * tau) * (1 + (2 / R) * np.sqrt(np.pi * D * tau) / 2)
    assert np.isclose(_cylinder_rtap(tau, R, D, modes) * np.pi * R ** 2, free, rtol=0.015)
    # the Lommel overlap by direct quadrature
    from scipy.integrate import quad
    m, k, _ = modes[5]
    kq = 3.1e5
    num = quad(lambda r: jv(m, k * r) * jv(m, kq * r) * r, 0, R)[0]
    np.testing.assert_allclose(R * kq * jv(m, k * R) * jvp(m, kq * R) / (k ** 2 - kq ** 2), num, rtol=1e-8)


@pytest.fixture(scope='module')
def cylinder_fit():
    R, Dp, D = 4e-6, 1e-9, 1e-9
    modes = _cylinder_modes(R, 14, 14)
    n = 48
    i = np.arange(n) + 0.5
    z = 1 - i / n
    phi = np.pi * (1 + 5 ** 0.5) * i
    dirs = np.stack([np.sqrt(1 - z ** 2) * np.cos(phi), np.sqrt(1 - z ** 2) * np.sin(phi), z], 1)
    qs = np.linspace(0.12, 1.0, 8) * 14 / (2 * np.pi * R)
    scheme, q, tau = _multi_time_scheme([0.012, 0.022, 0.042, 0.082], qs, delta=0.002, dirs=dirs, b0_dir=(0, 0, 1.0))
    E = _cylinder_signal(np.hypot(q[:, 0], q[:, 1]), tau, R, D, modes) * np.exp(-4 * np.pi ** 2 * tau * Dp * q[:, 2] ** 2)
    tg = np.exp(np.log(np.unique(np.round(tau[scheme.bvalues > 0], 9))).mean())
    t0 = time.perf_counter()
    fit = fit_mapmri(scheme, E, 6, time_order=3, scales=[0.6 * R, 0.6 * R, np.sqrt(2 * Dp * tg)])
    print(f"cylinder space-time fit: {len(E)} measurements, {fit.coefficients.shape[-1]} coefficients, "
          f"{time.perf_counter() - t0:.1f} s")
    return fit, R, D, modes, (scheme, q, tau, E)


def test_exact_cylinder_over_q_and_time_rtap_of_tau_beside_the_exact_one(cylinder_fit):
    """An exact restricted signal over q and time; the truncated series (order 6, four time functions) cannot follow
    the disk's edge or the short times, and the test says how far it does: within 16 % over 10-80 ms, and the radius from
    the longest time to 5 %."""
    fit, R, D, modes, _ = cylinder_fit
    exact = _cylinder_rtap(fit.taus, R, D, modes)
    ratio = fit.rtap / exact
    print('tau (ms)', np.round(fit.taus * 1e3, 1), '\nRTAP pi R^2 found', np.round(fit.rtap * np.pi * R ** 2, 3),
          '\nRTAP pi R^2 exact', np.round(exact * np.pi * R ** 2, 3), '\nratio', np.round(ratio, 3))
    assert np.all(np.abs(ratio - 1) < 0.16)
    assert np.isclose(fit.rtap_radius[-1], R, rtol=0.05)
    assert fit.rtap[0] > 1.03 * fit.rtap[-1]                  # the shortest time returns more than the longest (exact: 1.18)
    # between the measured times, from the coefficients: the same closed forms
    mid = np.array([0.5 * (fit.taus[1] + fit.taus[2])])
    ind = mb.spacetime_indices(fit.coefficients, fit.scales, 6, 3, fit.time_scale, mid)
    assert abs(ind['rtap'][0] / _cylinder_rtap(mid[0], R, D, modes) - 1) < 0.16


def test_exact_cylinder_signal_is_reproduced_and_e0_is_exact_at_the_times(cylinder_fit):
    fit, R, D, modes, (scheme, q, tau, E) = cylinder_fit
    Phi = mb.spacetime_basis(q, tau, 6, fit.scales, 3, fit.time_scale)
    assert np.sqrt(np.mean((Phi @ fit.coefficients - E) ** 2)) < 0.01
    np.testing.assert_allclose(mb.origin_signal_at(fit.coefficients, 6, 3, fit.time_scale, fit.taus), 1.0, atol=1e-9)
    assert fit.conditions == () and np.all(np.isfinite(fit.coefficients))


# ---------------------------------------------------------------- a second program: DIPY's qtdmri

def _dipy_reference():
    path = DATA / 'dipy_qtdmri_reference.npz'
    want = (DATA / 'dipy_qtdmri_reference.sha256').read_text().split()[0]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == want, 'the qtdmri reference does not match its sha256'
    return np.load(path)


def _dipy_scheme(ref):
    """A scheme with the reference's q at each of its times: the b-values of every time group are scaled to the scheme's own
    tau (versions of the acquisition package round the timings differently), so that q is the stored one."""
    delta, Delta = ref['delta'], ref['Delta']
    parts, rows = [], []
    for Dl in np.unique(Delta):
        sel = np.flatnonzero(Delta == Dl)
        probe = AcquisitionScheme.from_pgse(ref['bvalues'][sel], ref['directions'][sel], float(delta[sel[0]]), float(Dl))
        tau_p, tau_s = probe.Delta[0] - probe.delta[0] / 3, Dl - delta[sel[0]] / 3
        b = ref['bvalues'][sel] * tau_p / tau_s
        parts.append(AcquisitionScheme.from_pgse(b, ref['directions'][sel], float(delta[sel[0]]), float(Dl)))
        rows.append(sel)
    return AcquisitionScheme.concatenate(parts), np.concatenate(rows)


def test_d_dipy_qtdmri_reference_against_ours_and_the_exact_indices():
    """The same signal, the same orders (radial 4, time 2 against our 4, time_order 2): both programs' indices against the
    exact ones of free diffusion. DIPY's stored indices are off by up to 30 %
    (its scales, and its division by the fit's value at one time, see the next test), ours within 9 %."""
    ref = _dipy_reference()
    scheme, rows = _dipy_scheme(ref)
    D = ref['D']
    taus = ref['taus']
    exact_rtop = 1e-9 * (4 * np.pi * taus) ** -1.5 / np.sqrt(np.prod(D))              # DIPY's units: 1/mm^3
    exact_msd = 1e6 * 2 * np.sum(D) * taus
    dipy_err = max(np.abs(ref['rtop'] / exact_rtop - 1).max(), np.abs(ref['msd'] / exact_msd - 1).max())
    assert 0.2 < dipy_err < 0.4, dipy_err                                              # the stored program's own accuracy
    tm = np.exp(np.log(taus).mean())
    fit = fit_mapmri(scheme, ref['signal'][rows], 4, time_order=2, scales=np.sqrt(2 * D * tm))
    ours = max(np.abs(fit.rtop * 1e-9 / exact_rtop - 1).max(), np.abs(fit.msd * 1e6 / exact_msd - 1).max())
    print(f"worst deviation from exact over the four times: ours {ours:.3f}, DIPY's {dipy_err:.3f}")
    assert ours < 0.09


def test_d_dipy_qtdmri_is_our_least_squares_divided_by_its_value_at_the_first_time():
    """DIPY's unregularised fit, to rounding, from our product basis: its rate per second is ``ut * tau_scaling`` (it scales
    the diffusion times before it fits ``ut``), its coefficients are the least squares of the signal in our span, and the
    whole fit is then divided by its own value at q = 0 and the SHORTEST diffusion time. So its E(q=0) is 1 at that time and
    at no other: 0.92, 1.17 and 0.78 here. Signal and indices at every time follow."""
    ref = _dipy_reference()
    scheme, rows = _dipy_scheme(ref)
    tau = np.asarray(scheme.Delta) - np.asarray(scheme.delta) / 3
    q = (np.sqrt(scheme.bvalues / tau) / (2 * np.pi))[:, None] * np.asarray(scheme.gradient_directions)
    tau = (ref['Delta'] - ref['delta'] / 3)[rows]                                       # the times DIPY was given
    u, frame = ref['us_mm'][::-1] * 1e-3, ref['frame'][:, ::-1]                         # its main axis is the first, ours the last
    u_t = float(ref['ut'] * ref['tau_scaling'])
    Phi = mb.spacetime_basis(q, tau, 4, u, 2, u_t, frame)
    c = np.linalg.lstsq(Phi, ref['signal'][rows], rcond=None)[0]
    b0 = np.asarray(scheme.bvalues) == 0
    first = np.flatnonzero(b0 & (tau == tau.min()))[0]
    origin = Phi[first] @ c
    assert abs(origin - 1) > 0.01                                                       # the division is seen here
    np.testing.assert_allclose(Phi @ c / origin, ref['fitted_signal'][rows], atol=1e-10)
    later = ref['fitted_signal'][rows][b0 & (tau > tau.min())]
    assert np.abs(later - 1).min() > 0.05                                               # 1 at the first time only
    ours = mb.spacetime_indices(c / origin, u, 4, 2, u_t, ref['taus'])
    for name, unit in (('rtop', 1e-9), ('rtap', 1e-6), ('rtpp', 1e-3), ('msd', 1e6)):   # 1/m^3, 1/m^2, 1/m and m^2 into mm
        np.testing.assert_allclose(ours[name] * unit, ref[name], rtol=1e-8, err_msg=name)


def test_d_dipy_qtdmri_live_when_installed():
    pytest.importorskip('dipy')
    from dipy.core.gradients import gradient_table
    from dipy.reconst.qtdmri import QtdmriModel
    ref = _dipy_reference()
    gtab = gradient_table(ref['bvalues'] / 1e6, bvecs=ref['directions'], big_delta=ref['Delta'], small_delta=ref['delta'],
                          b0_threshold=0)
    fit = QtdmriModel(gtab, radial_order=4, time_order=2, laplacian_regularization=False, constrain_q0=False,
                      bval_threshold=1e10).fit(ref['signal'])
    np.testing.assert_allclose([fit.rtop(t) for t in ref['taus']], ref['rtop'], rtol=1e-6)
    np.testing.assert_allclose([fit.msd(t) for t in ref['taus']], ref['msd'], rtol=1e-6)


# ---------------------------------------------------------------- refusals and served conditions, by name

def _gauss_fit(**kw):
    scheme, q, tau, E, taus = _gaussian_case()
    kw.setdefault('scales', [5e-6] * 3)
    return scheme, E, fit_mapmri(scheme, E, kw.pop('order', 2), **kw)


def test_one_diffusion_time_is_refused_by_name_with_a_time_order():
    scheme = _multi_time_scheme([0.03], np.linspace(0.1, 1, 4) * 2e5)[0]
    with pytest.raises(ValueError, match='one_diffusion_time'):
        fit_mapmri(scheme, np.exp(-scheme.bvalues * 1e-9), 2, time_order=2, scales=[5e-6] * 3)


def test_several_times_without_a_time_order_still_refuse_and_say_what_serves_them():
    scheme, q, tau, E, taus = _gaussian_case()
    with pytest.raises(ValueError, match='mixed_diffusion_times.*time_order'):
        fit_mapmri(scheme, E, 2, scales=[5e-6] * 3)


def test_time_scale_and_kappa_without_a_time_order_are_refused():
    scheme, q, tau, E, taus = _gaussian_case()
    with pytest.raises(ValueError, match='time_order'):
        fit_mapmri(_multi_time_scheme([0.03], [1e5, 2e5])[0], np.ones(42), 2, scales=[5e-6] * 3, kappa=1.0)


def test_fewer_times_than_time_functions_is_served_by_name_and_refused_without_weight():
    scheme, q, tau, E, taus = _gaussian_case(Deltas=(0.02, 0.03))
    with pytest.warns(UserWarning, match='fewer_times_than_time_functions'):
        fit = fit_mapmri(scheme, E, 2, time_order=3, scales=[5e-6] * 3)
    assert 'fewer_times_than_time_functions' in fit.conditions and np.all(np.isfinite(fit.coefficients))
    with pytest.raises(ValueError, match='underdetermined.*2 diffusion times for 4 time functions'):
        fit_mapmri(scheme, E, 2, time_order=3, scales=[5e-6] * 3, weight=0)


def test_more_times_than_time_functions_names_the_condition_and_reports_what_is_left():
    scheme, q, tau, E, taus = _gaussian_case()
    with pytest.warns(UserWarning, match='e0_least_squares_in_time'):
        fit = fit_mapmri(scheme, E, 2, time_order=1, scales=[5e-6] * 3)
    assert 'e0_least_squares_in_time' in fit.conditions
    assert fit.e0_deviation > 1e-3                      # 4 times, 2 functions: 1 is not in the span
    assert fit.time_order == 1


def test_more_functions_than_measurements_is_served_by_name_not_silently():
    scheme, q, tau, _ = _multi_time_scheme([0.02, 0.03, 0.04], [1e5, 2e5], n_dir=6, n_b0=1)[0:1] + (None, None, None)
    E = np.exp(-np.asarray(scheme.bvalues) * 1e-9)
    K = mb.mapmri_n_coefficients(4) * 3
    assert len(E) < K                                                         # 39 measurements, 66 functions
    with pytest.warns(UserWarning, match='fewer_measurements_than_coefficients'):
        fit = fit_mapmri(scheme, E, 4, time_order=2, scales=[5e-6] * 3)
    assert 'fewer_measurements_than_coefficients' in fit.conditions and np.all(np.isfinite(fit.coefficients))
    with pytest.raises(ValueError, match='underdetermined'):
        fit_mapmri(scheme, E, 4, time_order=2, scales=[5e-6] * 3, weight=0)


# ---------------------------------------------------------------- counts, and the time (printed, not judged)

def test_spacetime_designs_and_eigenproblems_are_counted(monkeypatch):
    scheme, q, tau, E, taus = _gaussian_case()
    designs, eigen = [], []
    real_basis, real_spectral = mb.mapmri_basis, fit_module._spectral

    def counting_basis(*a, **k):
        designs.append(np.shape(a[2]))
        return real_basis(*a, **k)

    def counting_spectral(Phi, R, A):
        eigen.append(Phi.shape[0])
        return real_spectral(Phi, R, A)

    monkeypatch.setattr(fit_module.basis, 'mapmri_basis', counting_basis)
    monkeypatch.setattr(fit_module, '_spectral', counting_spectral)
    data = np.broadcast_to(E, (800, len(E))).copy()
    t = time.perf_counter()
    fit_mapmri(scheme, data, 2, time_order=2, scales=[5e-6] * 3)
    print(f"800 voxels, one scale: {time.perf_counter() - t:.2f} s")
    assert designs == [(3,)] and eigen == [1], (designs, eigen)       # one design, one eigenproblem for 800 voxels
    designs.clear()
    eigen.clear()
    fit_mapmri(scheme, data, 2, time_order=2, scales=np.tile([5e-6, 5e-6, 6e-6], (800, 1)))
    assert designs == [(fit_module._CHUNK, 3), (800 - fit_module._CHUNK, 3)]
    assert eigen == [fit_module._CHUNK, 800 - fit_module._CHUNK]       # one per voxel, in two batches


def test_ten_thousand_voxels_on_a_common_scheme_cost_one_design_and_one_eigenproblem(monkeypatch):
    scheme, q, tau, E, taus = _gaussian_case()
    designs, eigen = [], []
    real_basis, real_spectral = mb.mapmri_basis, fit_module._spectral

    def counting_basis(*a, **k):
        designs.append(1)
        return real_basis(*a, **k)

    def counting_spectral(Phi, R, A):
        eigen.append(Phi.shape)
        return real_spectral(Phi, R, A)

    monkeypatch.setattr(fit_module.basis, 'mapmri_basis', counting_basis)
    monkeypatch.setattr(fit_module, '_spectral', counting_spectral)
    rng = np.random.default_rng(0)
    data = E + 0.01 * rng.normal(size=(10000, len(E)))
    t = time.perf_counter()
    fit = fit_mapmri(scheme, data, 4, time_order=2, scales=[5e-6, 5e-6, 6e-6])
    print(f"10000 voxels, order 4, time_order 2 ({fit.coefficients.shape[-1]} coefficients, {len(E)} measurements), "
          f"one scale: {time.perf_counter() - t:.1f} s")
    assert len(designs) == 1 and len(eigen) == 1 and eigen[0][0] == 1
    assert np.all(np.isfinite(fit.coefficients)) and fit.coefficients.shape == (10000, 66)


# ---------------------------------------------------------------- one dimension

def test_1d_design_is_hermite_with_even_columns_real_and_odd_imaginary():
    u, q = 3e-6, np.linspace(-2, 2, 23) * 1.5e5
    Phi = mb.basis_1d(q, 10, u)
    assert Phi.shape == (23, 11) and np.iscomplexobj(Phi)
    from math import factorial
    y = 2 * np.pi * u * q
    for n in range(11):
        ref = (1j) ** (-n) * eval_hermite(n, y) * np.exp(-y * y / 2) / np.sqrt(2.0 ** n * factorial(n))
        np.testing.assert_allclose(Phi[:, n], ref, rtol=1e-10, atol=1e-12)
    assert np.all(Phi[:, 0::2].imag == 0) or np.abs(Phi[:, 0::2].imag).max() < 1e-12
    assert np.abs(Phi[:, 1::2].real).max() < 1e-12


def test_1d_columns_are_the_fourier_transforms_of_their_propagators_even_and_odd():
    """E(q) = int P(r) exp(+2 pi i q r) dr: the propagator of every column (odd ones included) by numerical transform."""
    u, N = 4e-6, 7
    q = np.linspace(-10, 10, 4001) / (2 * np.pi * u)
    dq = q[1] - q[0]
    Phi = mb.basis_1d(q, N, u)
    r = np.linspace(-5 * u, 5 * u, 9)
    for n in range(N + 1):
        P = (Phi[:, n][None, :] * np.exp(-2j * np.pi * r[:, None] * q[None, :])).sum(1) * dq
        assert np.abs(P.imag).max() < 1e-9 * np.abs(P).max()
        np.testing.assert_allclose(P.real, mb.propagator_1d(n, r, u), rtol=0, atol=1e-9 * np.abs(P).max())


def _asymmetric_signal(q):
    """Two shifted Gaussians of the propagator: E(q) = sum w exp(-2 pi^2 s^2 q^2 + 2 pi i q r0): complex."""
    return (0.7 * np.exp(-2 * np.pi ** 2 * (2.5e-6) ** 2 * q ** 2 + 2j * np.pi * q * 2e-6)
            + 0.3 * np.exp(-2 * np.pi ** 2 * (3.5e-6) ** 2 * q ** 2 - 2j * np.pi * q * 2e-6))


@pytest.mark.parametrize('order', [6, 10])
def test_1d_complex_least_squares_recovers_a_signal_in_the_span_and_the_propagator(order):
    u = 3e-6
    q = np.linspace(-1, 1, 41) * 2.2e5
    rng = np.random.default_rng(0)
    c0 = rng.normal(size=order + 1) * 0.3
    c0[0] = 1.0
    E = mb.basis_1d(q, order, u) @ c0                                       # complex, in the span, odd orders present
    fit = fit_mapmri_1d(q, E, order, u)
    np.testing.assert_allclose(fit['coefficients'], c0, rtol=0, atol=1e-9)
    assert fit['objective'] < 1e-18
    # the closed forms by quadrature of the propagator of the coefficients
    r = np.linspace(-9 * u, 9 * u, 6001)
    P = mb.propagator_1d_sum(fit['coefficients'], r, u)
    dr = r[1] - r[0]
    np.testing.assert_allclose(fit['rtop'], mb.propagator_1d_sum(fit['coefficients'], np.array([0.0]), u)[0], rtol=1e-10)
    np.testing.assert_allclose(fit['msd'], np.sum(r ** 2 * P) * dr, rtol=1e-6, atol=1e-6 * u ** 2)


def test_1d_complex_fit_of_an_asymmetric_propagator_follows_its_exact_propagator():
    u, N = 3e-6, 10
    q = np.linspace(-1, 1, 61) * 2.2e5
    fit = fit_mapmri_1d(q, _asymmetric_signal(q), N, u)
    r = np.linspace(-1.2e-5, 1.2e-5, 25)
    exact = (0.7 * np.exp(-(r - 2e-6) ** 2 / (2 * 2.5e-6 ** 2)) / (np.sqrt(2 * np.pi) * 2.5e-6)
             + 0.3 * np.exp(-(r + 2e-6) ** 2 / (2 * 3.5e-6 ** 2)) / (np.sqrt(2 * np.pi) * 3.5e-6))
    P = mb.propagator_1d_sum(fit['coefficients'], r, u)
    assert np.abs(P - exact).max() < 2e-3 * exact.max()
    # the odd orders carry the asymmetry: without them the real part alone cannot make the propagator lean
    even = fit_mapmri_1d(q, _asymmetric_signal(q), N, u, parity='even')
    assert np.abs(mb.propagator_1d_sum(even['coefficients'], r, u) - exact).max() > 0.05 * exact.max()
    assert np.all(even['coefficients'][1::2] == 0)


def test_1d_even_orders_are_fitted_to_the_real_part_and_odd_to_the_imaginary_part():
    u, N = 3e-6, 8
    q = np.linspace(-1, 1, 41) * 2.2e5
    S = _asymmetric_signal(q) + 0.02 * np.random.default_rng(1).normal(size=q.shape)
    full = fit_mapmri_1d(q, S, N, u)['coefficients']
    re = fit_mapmri_1d(q, S.real + 0j, N, u)['coefficients']
    im = fit_mapmri_1d(q, 1j * S.imag, N, u)['coefficients']
    np.testing.assert_allclose(full[0::2], re[0::2], atol=1e-10)
    np.testing.assert_allclose(full[1::2], im[1::2], atol=1e-10)


def test_1d_refusals_are_named():
    q = np.linspace(0, 1, 4) * 1e5
    S = np.exp(-2 * np.pi ** 2 * (3e-6 * q) ** 2) + 0j
    with pytest.raises(ValueError, match='underdetermined'):
        fit_mapmri_1d(q, S, 10, 3e-6)                                       # 6 even functions, 4 one-sided values of q
    with pytest.raises(ValueError, match='sigma'):
        fit_mapmri_1d(q, S, 4, 3e-6, method='rician')
    with pytest.raises(ValueError, match='sigma'):
        fit_mapmri_1d(q, S, 4, 3e-6, method='magnitude', sigma=0.1)
    with pytest.raises(ValueError, match='method'):
        fit_mapmri_1d(q, S, 4, 3e-6, method='cauchy')
    with pytest.raises(ValueError, match='scale'):
        fit_mapmri_1d(q, S, 4, -1.0)


def _gauss_mixture(q):
    s = 2.5e-6
    return 0.6 * np.exp(-2 * np.pi ** 2 * s ** 2 * q ** 2) + 0.4 * np.exp(-2 * np.pi ** 2 * (0.6 * s) ** 2 * q ** 2)


def _rician_nll_independent(nu, r, sigma):
    """Mean Rician NLL from the density with SciPy's exponentially scaled Bessel function (not the package's loss)."""
    x = nu * r / sigma ** 2
    log_pdf = np.log(r / sigma ** 2) - (r ** 2 + nu ** 2) / (2 * sigma ** 2) + np.log(ive(0, x)) + x
    return float(np.mean(-log_pdf))


def test_1d_rician_fit_minimises_the_rician_likelihood_of_the_magnitude():
    u, N, sigma = 3e-6, 6, 0.1
    q = np.linspace(0, 1, 24) * 2.6e5
    rng = np.random.default_rng(3)
    S = _gauss_mixture(q) + sigma * (rng.normal(size=q.shape) + 1j * rng.normal(size=q.shape))
    ric = fit_mapmri_1d(q, S, N, u, method='rician', sigma=sigma, parity='even')
    mag = np.abs(S)
    Phi = mb.basis_1d(q, N, u)[:, 0::2]
    nll = lambda c: _rician_nll_independent(np.abs(Phi.real @ c), mag, sigma)
    c = ric['coefficients'][0::2]
    # the package's loss and the independent density agree, up to the term of the density the loss drops (log r of the data)
    assert np.isclose(ric['objective'], nll(c) + np.mean(np.log(mag)), rtol=1e-6, atol=1e-8)
    # it is a minimum: no coordinate step of a few per cent lowers the independent likelihood
    base = nll(c)
    for k in range(len(c)):
        for step in (-0.02, 0.02):
            d = c.copy()
            d[k] += step * max(abs(c[k]), 0.05)
            assert nll(d) >= base - 1e-9
    # and the least-squares magnitude fit is NOT at that minimum (it is a different estimator)
    lsq = fit_mapmri_1d(q, S, N, u, method='magnitude', parity='even')['coefficients'][0::2]
    assert nll(lsq) > base + 1e-6


def test_1d_rician_beats_the_magnitude_least_squares_at_low_snr():
    """At sigma = 0.3 the magnitude of a signal that decays to zero sits on the noise floor, and least squares on the
    magnitude is biased there; the complex fit (the phase kept) is the unbiased reference, the Rician fit follows it."""
    u, N, sigma = 3e-6, 6, 0.3
    q = np.linspace(0, 1, 24) * 2.6e5
    rng = np.random.default_rng(1)
    reps = 30
    S = _gauss_mixture(q) + sigma * (rng.normal(size=(reps, 24)) + 1j * rng.normal(size=(reps, 24)))
    out = {m: fit_mapmri_1d(q, S, N, u, method=m, sigma=sigma if m == 'rician' else None, parity='even')['rtop'].mean()
           for m in ('complex', 'magnitude', 'rician')}
    print('mean RTOP (1/m) by estimator:', {k: f"{v:.4g}" for k, v in out.items()})
    assert abs(out['rician'] - out['complex']) < 0.5 * abs(out['magnitude'] - out['complex'])


def test_1d_ten_thousand_voxels_cost_one_design_and_one_solve(monkeypatch):
    u, N = 3e-6, 6
    q = np.linspace(-1, 1, 41) * 2.2e5
    calls, solves = [], []
    real, real_lstsq = mb.basis_1d, np.linalg.lstsq

    def counting_design(*a, **k):
        calls.append(1)
        return real(*a, **k)

    def counting_lstsq(*a, **k):
        solves.append(np.shape(a[1]))
        return real_lstsq(*a, **k)

    monkeypatch.setattr(fit_module.basis, 'basis_1d', counting_design)
    monkeypatch.setattr(fit_module.np.linalg, 'lstsq', counting_lstsq)
    rng = np.random.default_rng(0)
    S = _asymmetric_signal(q) + 0.01 * (rng.normal(size=(10000, 41)) + 1j * rng.normal(size=(10000, 41)))
    t = time.perf_counter()
    fit = fit_mapmri_1d(q, S, N, u)
    print(f"10000 one-dimensional complex fits, order {N}: {time.perf_counter() - t:.2f} s")
    assert calls == [1] and solves == [(82, 10000)]
    assert fit['coefficients'].shape == (10000, 7) and np.all(np.isfinite(fit['rtop']))
