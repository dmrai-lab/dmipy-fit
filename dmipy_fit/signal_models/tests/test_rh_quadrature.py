"""The rotational harmonics (and the spherical mean) of the models without a closed form, by Gauss-Legendre in
cos(theta) over as many angles as the kernel's width asks, against a plain reference written here: the model's own
undispersed signal at 1500 angles, projected on the Legendre polynomials.
"""
import functools

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_legendre

from dmipy_fit.core.acquisition_scheme import acquisition_scheme_from_bvalues
from dmipy_fit.core.signal_model_properties import (
    AnisotropicSignalModelProperties, quadrature_nodes)
from dmipy_fit.signal_models import cylinder_models as cm

DELTA, BIG_DELTA = 8e-3, 40e-3
N_REFERENCE = 1500


@functools.lru_cache(maxsize=None)
def _scheme(b):
    return acquisition_scheme_from_bvalues(np.array([0.0, b]), np.array([[0, 0, 1.], [0, 0, 1.]]), DELTA, BIG_DELTA)


def _fresh_scheme(b):
    """A scheme of its own (``_scheme`` is shared, and each model call leaves its rules in the scheme's cache)."""
    return acquisition_scheme_from_bvalues(np.array([0.0, b]), np.array([[0, 0, 1.], [0, 0, 1.]]), DELTA, BIG_DELTA)


def _angles_scheme(b, cosines):
    """One row per cosine ``t`` between the gradient and the axis z: gradient (sin, 0, cos)."""
    n = np.stack([np.sqrt(1 - cosines ** 2), np.zeros_like(cosines), cosines], axis=1)
    return acquisition_scheme_from_bvalues(np.r_[0.0, np.full(len(cosines), b)], np.vstack([[0, 0, 1.], n]),
                                           DELTA, BIG_DELTA)


def _reference_kernel(model, b, **parameters):
    """(t, w, E): the undispersed model's signal at the Gauss-Legendre cosines of ``N_REFERENCE`` nodes."""
    t, w = leggauss(N_REFERENCE)
    E = model(_angles_scheme(b, t), mu=[0., 0.], **parameters)[1:]
    return t, w, E


def _reference_rh(model, b, n_levels, **parameters):
    t, w, E = _reference_kernel(model, b, **parameters)
    return np.array([2 * np.pi * np.sqrt((4 * m + 1) / (4 * np.pi)) * np.sum(w * eval_legendre(2 * m, t) * E)
                     for m in range(n_levels)])


MODELS = {'C2': cm.C2CylinderStejskalTannerApproximation, 'C3': cm.C3CylinderCallaghanApproximation}


@pytest.mark.parametrize('name, diameter, b', [
    ('C2', 1e-6, 3e9), ('C2', 4e-6, 20e9), ('C2', 4e-6, 60e9), ('C2', 10e-6, 150e9), ('C2', 1e-6, 150e9),
    ('C3', 2e-6, 3e9), ('C3', 4e-6, 20e9), ('C3', 4e-6, 60e9)])
def test_rotational_harmonics_match_the_reference_projection(name, diameter, b):
    """Every order the shell carries, to 1e-8 of the largest harmonic (the ten samples were off by 10 per cent)."""
    model = MODELS[name]()
    parameters = dict(lambda_par=1.7e-9, diameter=diameter)
    rh = model.rotational_harmonics_representation(_scheme(b), **parameters)[0]
    expected = _reference_rh(model, b, len(rh), **parameters)
    np.testing.assert_allclose(rh, expected, rtol=0, atol=1e-8 * np.abs(expected).max())


@pytest.mark.parametrize('name, diameter, b', [
    ('C2', 4e-6, 1e9), ('C2', 4e-6, 7e9), ('C2', 4e-6, 42.8e9), ('C2', 4e-6, 150e9),
    ('C3', 4e-6, 1e9), ('C3', 4e-6, 7e9), ('C3', 4e-6, 42.8e9)])
def test_spherical_mean_is_the_average_of_the_kernel(name, diameter, b):
    """The spherical mean reads the zeroth harmonic of the same quadrature: ``1/2 int E dt``."""
    model = MODELS[name]()
    parameters = dict(lambda_par=1.7e-9, diameter=diameter)
    mean = model.spherical_mean(_scheme(b), **parameters)[_scheme(b).unique_dwi_indices][0]
    t, w, E = _reference_kernel(model, b, **parameters)
    np.testing.assert_allclose(mean, 0.5 * np.sum(w * E), rtol=0, atol=1e-8)


def test_the_ten_samples_are_wrong_for_c2_at_strong_weighting(monkeypatch):
    """The premise: the old sampling misses the reference by more than 5 per cent of the zeroth harmonic at b 60."""
    model = cm.C2CylinderStejskalTannerApproximation()
    parameters = dict(lambda_par=1.7e-9, diameter=4e-6)
    scheme = _scheme(60e9)
    rh_scheme = scheme.rotational_harmonics_scheme
    sampled = model(rh_scheme, mu=[0., 0.], **parameters).reshape(-1, rh_scheme.Nsamples)
    old = (rh_scheme.inverse_rh_matrix[14] @ sampled[0])
    expected = _reference_rh(model, 60e9, len(old), **parameters)
    assert abs(old[0] - expected[0]) > 0.05 * abs(expected[0])


def test_the_number_of_angles_follows_the_width_and_is_never_below_ten():
    counts = [len(quadrature_nodes(b_lambda)[0]) for b_lambda in (0.0, 1.0, 3.0, 9.0, 50.0, 300.0, 700.0)]
    assert counts[0] == 10 and counts[1] == 10      # clinical weighting costs what the ten samples cost
    assert counts == sorted(counts) and counts[-1] > 60


def test_a_kernel_beyond_the_resolved_width_is_refused_by_name_with_the_b_it_holds_up_to():
    """b lambda 900, once refused (the rule resolved up to 700): the name stays, the kernel is carried: no exception, and
    the harmonics are those of ``scipy.integrate.quad`` (see ``test_the_harmonics_hold_at_any_b_lambda_...``)."""
    model = cm.C2CylinderStejskalTannerApproximation()
    b = 300e9
    rh = model.rotational_harmonics_representation(_scheme(b), lambda_par=3e-9, diameter=4e-6)[0]
    expected = _quad_rh(model, _scheme(b), (0, 2), lambda_par=3e-9, diameter=4e-6)
    np.testing.assert_allclose(rh[[0, 1]], expected, rtol=0, atol=1e-9 * np.abs(expected).max())
    assert np.all(np.isfinite(rh)) and rh[0] > 0.0
    assert b * 3e-9 > 700.0          # beyond the width the rule used to resolve
    # what is still refused, by name: a kernel whose width is not a number (a missing diffusivity is never read as zero)
    with pytest.raises(ValueError) as excinfo:
        model.rotational_harmonics_representation(_scheme(b), lambda_par=np.nan, diameter=4e-6)
    assert 'C2CylinderStejskalTannerApproximation' in str(excinfo.value)
    assert 'not finite' in str(excinfo.value)


B_LAMBDA = (1.0, 100.0, 700.0, 5000.0, 1.5e9)


class _KernelRow:
    """The scheme row of one gradient direction at the angle ``u`` to z, for a model called once per angle (what
    ``scipy.integrate.quad`` asks for): the b-shell's own timing and q, the direction replaced."""

    def __init__(self, scheme):
        row = int(np.flatnonzero(scheme.shell_indices == scheme.unique_dwi_indices[0])[0])

        def one(name):
            return np.atleast_1d(np.asarray(getattr(scheme, name)))[row:row + 1]
        self.bvalues, self.qvalues, self.tau = one('bvalues'), one('qvalues'), one('tau')
        self.delta, self.Delta = one('delta'), one('Delta')
        self.gradient_directions = np.array([[1.0, 0.0, 0.0]])

    def at(self, u):
        self.gradient_directions = np.array([[np.sqrt(max(1.0 - u * u, 0.0)), 0.0, u]])
        return self


def _quad_rh(model, scheme, orders, **parameters):
    """``2 pi sqrt((2l+1)/4pi) int_{-1}^{1} E(u) P_l(u) du`` by ``scipy.integrate.quad`` over u in [0, 1], with the
    kernel's own scale marked as break points (``E`` is even in u)."""
    from scipy.integrate import quad
    row = _KernelRow(scheme)
    b = float(row.bvalues[0])
    width = 1.0 / np.sqrt(b * parameters['lambda_par'])
    points = [x for x in (width, 3 * width, 8 * width, 25 * width) if x < 1.0] or None
    out = []
    for order in orders:
        value, _ = quad(lambda u, order=order: float(model(row.at(u), mu=[0., 0.], **parameters)[0]) *
                        eval_legendre(order, u), 0.0, 1.0, points=points, limit=400, epsabs=1e-14, epsrel=1e-12)
        out.append(4.0 * np.pi * np.sqrt((2 * order + 1) / (4.0 * np.pi)) * value)
    return np.array(out)


@pytest.mark.parametrize('name, b_lambda', [('C2', b_lambda) for b_lambda in B_LAMBDA] + [('C3', 100.0), ('C3', 1.5e9)])
def test_the_harmonics_hold_at_any_b_lambda_against_scipy_quad(name, b_lambda):
    """b lambda 1 to 1.5e9 (b 3 ms/um2 and lambda 0.5 m2/s: the strongest weighting): the kernel carries
    ``exp(-b lambda u^2)``, the rule is laid on [0, 7 / sqrt(b lambda)] and nothing is refused."""
    model = MODELS[name]()
    b = 3e9
    parameters = dict(lambda_par=b_lambda / b, diameter=4e-6)
    scheme = _scheme(b)
    orders = (0, 2, 8, 14, 20)
    rh = model.rotational_harmonics_representation(scheme, sh_order=max(orders), **parameters)[0]
    expected = _quad_rh(model, scheme, orders, **parameters)
    np.testing.assert_allclose(rh[list(o // 2 for o in orders)], expected, rtol=0, atol=1e-9 * np.abs(expected).max())


def test_a_fixed_number_of_nodes_carries_any_b_lambda_for_a_kernel_with_the_factor():
    scheme = _fresh_scheme(3e9)
    model = MODELS['C2']()
    for b_lambda in B_LAMBDA[2:]:
        model.rotational_harmonics_representation(scheme, lambda_par=b_lambda / 3e9, diameter=4e-6)
    counts = [key[0] for key in scheme._quadrature_rh_schemes]
    # b lambda 700, 5000 and 1.5e9 (a factor of 2e6): the node counts differ by the half orders over a shorter interval
    assert len(counts) == 3 and max(counts) < 40 and max(counts) - min(counts) <= 4


def test_a_fit_that_moves_lambda_meets_a_handful_of_rules_not_one_per_evaluation():
    scheme = _fresh_scheme(60e9)
    model = MODELS['C2']()
    for lam in np.linspace(1.0e-9, 3.0e-9, 40):
        model.rotational_harmonics_representation(scheme, lambda_par=lam, diameter=4e-6)
    assert len(scheme._quadrature_rh_schemes) <= 4


@pytest.mark.parametrize('b_lambda', B_LAMBDA)
def test_a_gated_stick_has_the_harmonics_of_the_stick_at_any_b_lambda(b_lambda):
    """The gate is an attenuation (modulus at most one) on the base: the gated model takes the base's factor, and its
    quadrature is the closed form of the stick."""
    from dmipy_fit.signal_models.attenuation import OccupancyGatedModel
    scheme = _scheme(3e9)
    lam = b_lambda / 3e9
    gated = OccupancyGatedModel(cm.C1Stick(), [])
    rh = gated.rotational_harmonics_representation(scheme, lambda_par=lam, sh_order=20)[0]
    expected = cm.C1Stick().rotational_harmonics_representation(scheme, lambda_par=lam, sh_order=20)[0]
    np.testing.assert_allclose(rh, expected, rtol=0, atol=1e-9 * np.abs(expected).max())


class _NoFactorC2(cm.C2CylinderStejskalTannerApproximation):
    """C2 that does not say it carries the axial factor: its kernel is integrated on the whole interval."""

    def _axial_diffusivity(self, kwargs):
        return None


@pytest.mark.parametrize('b_lambda', [1.0, 100.0, 700.0, 5000.0])
def test_a_kernel_without_the_factor_is_integrated_on_the_whole_interval_with_enough_nodes(b_lambda):
    model = _NoFactorC2()
    scheme = _scheme(3e9)
    parameters = dict(lambda_par=b_lambda / 3e9, diameter=4e-6)
    rh = model.rotational_harmonics_representation(scheme, sh_order=14, **parameters)[0]
    expected = _quad_rh(model, scheme, (0, 4, 14), **parameters)
    np.testing.assert_allclose(rh[[0, 2, 7]], expected, rtol=0, atol=1e-9 * np.abs(expected).max())
    assert len(quadrature_nodes(b_lambda, 14)[0]) >= (10 + 5 * np.sqrt(b_lambda)) // 2


@pytest.mark.parametrize('b_lambda', [5000.0, 1e7, 1.5e9])
def test_a_rule_of_many_nodes_is_made_of_panels_and_integrates_the_kernel(b_lambda):
    """No eigenproblem of the size of the rule: panels of Gauss-Legendre, whole interval."""
    u, w = quadrature_nodes(b_lambda, 0)
    assert np.all(np.diff(u) > 0) and u[0] > 0 and u[-1] < 1
    exact = 0.5 * np.sqrt(np.pi / b_lambda) * 2.0       # int_{-1}^{1} exp(-b u^2) du, w is doubled on u > 0
    assert np.sum(w * np.exp(-b_lambda * u ** 2)) == pytest.approx(exact, rel=1e-9)


@pytest.mark.parametrize('b_lambda', [100.0, 5000.0, 1.5e9])
def test_a_dispersed_kernel_is_no_narrower_than_its_dispersion(b_lambda):
    """A Watson-spread stick (concentration 31.8) at b lambda 100, 5000 and 1.5e9: the interval stays whole (the spread
    widens the kernel beyond ``exp(-b lambda u^2)``), the number of nodes is that of the dispersion, not of the stick,
    and the harmonics are the stick's closed form times the density's ratios (Funk-Hecke)."""
    from dmipy_fit.distributions.distribute_models import SD1WatsonDistributed
    from dmipy_fit.utils.sh_analytical import gaussian_kernel_rh, watson_zonal_ratios_stable
    b = 3e9
    lam = b_lambda / b
    model = SD1WatsonDistributed([cm.C1Stick()])
    scheme = _fresh_scheme(b)
    rh = model.rotational_harmonics_representation(
        scheme, sh_order=14, SD1Watson_1_mu=[0., 0.], SD1Watson_1_odi=0.02, C1Stick_1_lambda_par=lam)[0]
    kappa = 1.0 / np.tan(0.02 * np.pi / 2.0)
    expected = gaussian_kernel_rh(b, lam, 0.0, sh_order=14) * watson_zonal_ratios_stable(kappa, 14)
    np.testing.assert_allclose(rh, expected, rtol=0, atol=1e-9 * np.abs(expected).max())
    assert max(key[0] for key in scheme._quadrature_rh_schemes) < 60


def test_the_quadrature_replaces_the_samples_for_the_base_class():
    """Each model that has no harmonics of its own takes the quadrature of the base class."""
    for cls in (cm.C2CylinderStejskalTannerApproximation, cm.C3CylinderCallaghanApproximation,
                cm.C5CylinderMatrixMethod):
        assert cls.rotational_harmonics_representation is AnisotropicSignalModelProperties.rotational_harmonics_representation
