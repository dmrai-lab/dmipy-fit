"""The pieces of the harmonic expansion of a spread cylinder, held against plain quadrature at the top order the
adaptive path takes (the ceiling, 48) and above it (the densities' 160): the Gaussian kernel's ``gaussian_J_l``, the Watson
ratios, the Bingham coefficients and their energy, and the observation matrix.
"""
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import eval_legendre

from dmipy_fit.distributions.distribute_models import DistributedModel
from dmipy_fit.distributions.distributions import _bingham_sh, odi2kappa
from dmipy_fit.utils.sh_basis import real_sh_tournier
from dmipy_fit.utils.sh_analytical import (
    DENSITY_TOP_ORDER, bingham_canonical_sh_stable, bingham_energy_per_order, gaussian_J_l, gaussian_kernel_rh,
    watson_zonal_ratios_stable)

CEILING = DistributedModel._WAVEFORM_L_MAX_CEILING      # 48


def _j_by_quad(kappa, order):
    """``int_{-1}^{1} P_l(t) exp(kappa t^2) dt`` by scipy.integrate.quad (the kernel's scale kept in the exponent)."""
    shift = max(kappa, 0.0)
    value, _ = quad(lambda t: eval_legendre(order, t) * math.exp(kappa * t * t - shift), 0.0, 1.0, epsabs=1e-14,
                    epsrel=1e-13, limit=400)
    return 2.0 * value * math.exp(shift)


@pytest.mark.parametrize('top', [CEILING, 160])
@pytest.mark.parametrize('kappa', [-0.5, -5.0, -31.0, -100.0, -450.0, -3000.0, 5.0, 31.0, 300.0])
def test_gaussian_J_l_holds_to_the_top_order_against_quadrature(kappa, top):
    """Every even order up to ``top``, to 1e-9 of J_0 (the recurrence alone was off by 2e-6 at order 64, kappa -31)."""
    J = gaussian_J_l(kappa, top)
    expected = np.array([_j_by_quad(kappa, order) for order in range(0, top + 1, 2)])
    assert np.max(np.abs(J - expected)) <= 1e-9 * abs(expected[0])


@pytest.mark.parametrize('kappa', [0.0157, 1.0, 31.8])
def test_the_watson_ratios_hold_at_the_top_orders_against_quadrature(kappa):
    orders = [40, 44, 48, 100, 160]
    r = watson_zonal_ratios_stable(kappa, 160)
    norm = _j_by_quad(kappa, 0)
    for order in orders:
        assert r[order // 2] == pytest.approx(_j_by_quad(kappa, order) / norm, abs=1e-11)


def test_the_observation_matrix_is_orthonormal_at_the_top_order():
    """The Tournier basis the shells' observation matrices are built from, at order 48: the Gram matrix on a product
    rule (56 Gauss-Legendre nodes in cos(theta), 100 in phi: exact to degree 111 in each) is the identity."""
    t, w = np.polynomial.legendre.leggauss(56)
    phi = (np.arange(100) + 0.5) * 2.0 * np.pi / 100
    st = np.sqrt(1.0 - t ** 2)
    dirs = np.stack([np.outer(st, np.cos(phi)), np.outer(st, np.sin(phi)), np.repeat(t[:, None], 100, axis=1)],
                    axis=-1).reshape(-1, 3)
    weights = np.repeat(w[:, None], 100, axis=1).reshape(-1) * (2.0 * np.pi / 100)
    Y = real_sh_tournier(CEILING, dirs)
    assert Y.shape[1] == (CEILING + 1) * (CEILING + 2) // 2
    gram = (Y * weights[:, None]).T @ Y
    assert np.max(np.abs(gram - np.eye(gram.shape[0]))) < 1e-12


def _bingham_by_sphere_quadrature(k1, k2, order):
    """Tournier coefficients of ``exp(-k1 x^2 - k2 y^2) / Z`` on a product rule over the sphere (written here, none
    of the code under test): 140 Gauss-Legendre nodes in z, 260 in phi."""
    t, w = np.polynomial.legendre.leggauss(140)
    phi = (np.arange(260) + 0.5) * 2.0 * np.pi / 260
    n_coef = (order + 1) * (order + 2) // 2
    sh = np.zeros(n_coef)
    z_total = 0.0
    for start in range(0, len(t), 14):
        tt, ww = t[start:start + 14], w[start:start + 14]
        st = np.sqrt(1.0 - tt ** 2)
        x, y = np.outer(st, np.cos(phi)), np.outer(st, np.sin(phi))
        density = np.exp(-k1 * x ** 2 - k2 * y ** 2) * (ww[:, None] * (2.0 * np.pi / 260))
        dirs = np.stack([x, y, np.repeat(tt[:, None], 260, axis=1)], axis=-1).reshape(-1, 3)
        sh += density.reshape(-1) @ real_sh_tournier(order, dirs)
        z_total += density.sum()
    return sh / z_total


@pytest.mark.parametrize('k1, k2', [(31.8, 31.8), (31.8, 15.9), (31.8, 0.0), (4.0, 1.0)])
def test_the_bingham_coefficients_match_the_sphere_quadrature_at_the_ceiling(k1, k2):
    stable = bingham_canonical_sh_stable(k1, k2, CEILING)
    expected = _bingham_by_sphere_quadrature(k1, k2, CEILING)
    assert np.max(np.abs(stable - expected)) < 1e-10


@pytest.mark.parametrize('odi, beta_fraction', [(0.02, 0.0), (0.02, 0.5), (0.02, 1.0), (0.1, 1.0)])
def test_the_energy_per_order_is_what_a_rotated_density_carries(odi, beta_fraction):
    """The density's norm at each order does not depend on its pose: the rotated coefficients of ``_bingham_sh`` (the
    Wigner blocks at order 48) carry the energy of ``bingham_energy_per_order``, to the order where it is below 1e-30."""
    kappa = float(odi2kappa(odi))
    k1, k2 = kappa, kappa * (1.0 - beta_fraction)
    mu = np.array([0.3, -0.5, 0.8])
    mu /= np.linalg.norm(mu)
    rotated = _bingham_sh(mu, 0.7, kappa, beta_fraction * kappa, l_max=CEILING)
    energy = DistributedModel._energy_per_order(rotated, CEILING)
    expected = bingham_energy_per_order(k1, k2, CEILING)
    np.testing.assert_allclose(energy, expected, rtol=1e-8, atol=1e-26)
    assert bingham_energy_per_order(k1, k2, DENSITY_TOP_ORDER).shape == (DENSITY_TOP_ORDER // 2 + 1,)


def test_the_bingham_tail_above_order_40_is_what_the_density_has_not_what_the_32_node_rule_aliases():
    """Concentration 31.8: above order 40 the density has 3e-10 of its energy; the coefficients of the 32-node rule gave
    3e-4 at order 40 alone (the 'truncation bound' the evaluation was refused for)."""
    energy = bingham_energy_per_order(31.8, 31.8, DENSITY_TOP_ORDER)
    assert 1e-12 < energy[20] < 1e-9          # order 40: there, and small
    assert energy[21:].sum() < 1e-9


def test_a_kernel_of_the_declared_range_has_nothing_left_above_the_ceiling_in_its_bound():
    """The scan behind the ceiling: odi 0.02 to 0.99, beta_fraction 0 to 1, a stick at b lambda 450 (150 ms/um2 at 3
    um2/ms), the bound sqrt(W R) is within 1e-7 (the lowest tolerance admitted) from order 44 on."""
    tops = []
    for odi in (0.02, 0.03, 0.05, 0.1, 0.3, 0.99):
        kappa = float(odi2kappa(odi))
        for beta_fraction in (0.0, 0.5, 1.0):
            density = bingham_energy_per_order(kappa, kappa * (1.0 - beta_fraction), DENSITY_TOP_ORDER)
            kernel = gaussian_kernel_rh(1.5e11, 3e-9, 0.0, sh_order=DENSITY_TOP_ORDER) ** 2
            above_w = np.cumsum(density[::-1])[::-1]
            above_r = np.cumsum(kernel[::-1])[::-1]
            ok = [order for order in range(0, DENSITY_TOP_ORDER, 2)
                  if math.sqrt(above_w[order // 2 + 1] * above_r[order // 2 + 1]) <= 1e-7]
            tops.append(ok[0])
    assert max(tops) <= 44 <= CEILING     # the ceiling carries the declared range, to the lowest tolerance
    assert max(tops) > 40                 # the old ceiling (40) did not
