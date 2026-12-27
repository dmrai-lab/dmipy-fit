"""A Watson- or Bingham-spread cylinder at strong weighting: no refusal inside a parameter's own range.

A fit visits every value a parameter's declared range allows (odi 0.02 to 0.99, beta_fraction 0 to 1, b up to
150 ms/um2, lambda up to 3 um2/ms); an evaluation there never raises. Where the harmonic order the ceiling allows cannot
meet the tolerance (outside the range, or a fixed ``l_max`` the user chose, or a kernel whose harmonics stop at an order
of its own) the order taken is warned about, once per model and scheme, with the bound that is left.
"""
import warnings

import numpy as np
import pytest

from dmipy_fit.distributions import distributions
from dmipy_fit.distributions.distribute_models import SD1WatsonDistributed, SD2BinghamDistributed
from dmipy_fit.signal_models import cylinder_models as cm
from dmipy_fit.signal_models import gaussian_models as gm
from dmipy_fit.signal_models.tests.test_c4_dispersion_closed_form import GRADIENTS, _scheme

BINGHAM = 'SD2Bingham_1_'
WATSON = 'SD1Watson_1_'


def _grid():
    """Gauss-Legendre in cos(theta) x uniform phi over the sphere: (directions, weights)."""
    t, w = np.polynomial.legendre.leggauss(220)
    phi = (np.arange(440) + 0.5) * 2.0 * np.pi / 440
    st = np.sqrt(1.0 - t ** 2)
    dirs = np.stack([np.outer(st, np.cos(phi)), np.outer(st, np.sin(phi)), np.repeat(t[:, None], 440, axis=1)],
                    axis=-1).reshape(-1, 3)
    return dirs, np.repeat(w[:, None], 440, axis=1).reshape(-1)


def _reference(distribution, parameters, b, lam, gradient):
    """``int exp(-b lambda (g.n)^2) w(n) dOmega`` of a stick, the density being the package's own ``distribution``
    called on the grid and normalised by it."""
    dirs, weights = _grid()
    density = np.asarray(distribution(dirs, **parameters)) * weights
    g = np.asarray(gradient, float) / np.linalg.norm(gradient)
    return float(np.sum(density * np.exp(-b * lam * (dirs @ g) ** 2)) / np.sum(density))


def _needle_reference(distribution, parameters, b, lam, gradient):
    """The same integral where ``b lambda`` is so large (above 1e6) that the kernel is a needle on the great circle
    perpendicular to the gradient: ``sqrt(pi / (b lambda))`` times the density's line integral along that circle (its
    relative error is of the order ``1 / (b lambda)``)."""
    dirs, weights = _grid()
    density = np.asarray(distribution(dirs, **parameters))
    z = float(np.sum(density * weights)) * 2.0 * np.pi / 440      # the phi nodes of the grid: 440, uniform
    g = np.asarray(gradient, float) / np.linalg.norm(gradient)
    e1 = np.cross(g, [0.3, 0.5, 0.8])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(g, e1)
    phi = (np.arange(20000) + 0.5) * 2.0 * np.pi / 20000
    circle = np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2
    return float(np.sqrt(np.pi / (b * lam)) * np.sum(np.asarray(distribution(circle, **parameters))) / z
                 * 2.0 * np.pi / 20000)


def _evaluate(model, scheme, parameters):
    return model(scheme, **parameters)[1:]


def _no_warning():
    ctx = warnings.catch_warnings()
    ctx.__enter__()
    warnings.simplefilter('error')
    return ctx


@pytest.mark.parametrize('beta_fraction', [0.0, 0.5, 1.0])
@pytest.mark.parametrize('lam', [1.7e-9, 3e-9, 1e-7, 0.234])
def test_a_bingham_stick_at_the_lower_end_of_the_range_is_evaluated_not_refused(beta_fraction, lam):
    """Concentration 31.8 (odi 0.02), b 1 ms/um2: the true truncation error is far below 1e-4 (3e-10 of the density's
    energy is above order 40), the bound was read off aliased coefficients and refused it. ``lam`` 0.234 m2/s is the
    value the fit of the spherical-mean model hands over unscaled (b lambda 2.3e8, a needle); the refusal was
    'harmonic order 40 leaves a truncation bound of 0.000424' there, and from lambda 1e-7 on."""
    scheme = _scheme([1e9], list(GRADIENTS.values()))
    parameters = {BINGHAM + 'mu': [0., 0.], BINGHAM + 'odi': 0.02, BINGHAM + 'beta_fraction': beta_fraction,
                  BINGHAM + 'psi': 0.0, 'C1Stick_1_lambda_par': lam}
    density_parameters = {'mu': [0., 0.], 'odi': 0.02, 'beta_fraction': beta_fraction, 'psi': 0.0}
    reference = _needle_reference if 1e9 * lam > 1e6 else _reference
    expected = [reference(distributions.SD2Bingham(), density_parameters, 1e9, lam, g) for g in GRADIENTS.values()]
    for tolerance in (1e-4, 1e-6):        # the default, and a tighter one: the coefficients, not only the bound, are right
        model = SD2BinghamDistributed([cm.C1Stick()])
        model.sh_tolerance = tolerance
        ctx = _no_warning()
        try:
            E = _evaluate(model, scheme, parameters)
        finally:
            ctx.__exit__(None, None, None)
        np.testing.assert_allclose(E, expected, rtol=0, atol=tolerance)


@pytest.mark.parametrize('beta_fraction', [0.0, 1.0])
def test_the_ceiling_carries_the_declared_range_to_the_lowest_tolerance(beta_fraction):
    """odi 0.02, a stick of 3 um2/ms at b 150 ms/um2 (b lambda 450), sh_tolerance 1e-7 (the lowest admitted): the bound
    needs order 44, above the old ceiling of 40: evaluated, within the tolerance of the quadrature, with no warning."""
    scheme = _scheme([150e9], [GRADIENTS['across'], GRADIENTS['45 degrees']])
    density_parameters = {'mu': [0., 0.], 'odi': 0.02, 'beta_fraction': beta_fraction, 'psi': 0.0}
    parameters = {BINGHAM + 'mu': [0., 0.], BINGHAM + 'odi': 0.02, BINGHAM + 'beta_fraction': beta_fraction,
                  BINGHAM + 'psi': 0.0, 'C1Stick_1_lambda_par': 3e-9}
    model = SD2BinghamDistributed([cm.C1Stick()])
    model.sh_tolerance = 1e-7
    ctx = _no_warning()
    try:
        E = _evaluate(model, scheme, parameters)
    finally:
        ctx.__exit__(None, None, None)
    expected = [_reference(distributions.SD2Bingham(), density_parameters, 150e9, 3e-9, g)
                for g in (GRADIENTS['across'], GRADIENTS['45 degrees'])]
    np.testing.assert_allclose(E, expected, rtol=0, atol=5e-7)


def test_the_watson_ceiling_carries_the_declared_range_to_the_lowest_tolerance():
    scheme = _scheme([150e9], [GRADIENTS['across']])
    model = SD1WatsonDistributed([cm.C1Stick()])
    model.sh_tolerance = 1e-7
    ctx = _no_warning()
    try:
        E = _evaluate(model, scheme, {WATSON + 'mu': [0., 0.], WATSON + 'odi': 0.02, 'C1Stick_1_lambda_par': 3e-9})
    finally:
        ctx.__exit__(None, None, None)
    expected = _reference(distributions.SD1Watson(), {'mu': [0., 0.], 'odi': 0.02}, 150e9, 3e-9, GRADIENTS['across'])
    assert E[0] == pytest.approx(expected, abs=5e-7)


def _warnings_of(model, scheme, parameters, evaluations=2):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for _ in range(evaluations):
            E = _evaluate(model, scheme, parameters)
    return E, [w for w in caught if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize('model_class, prefix, extra', [
    (SD1WatsonDistributed, WATSON, {}),
    (SD2BinghamDistributed, BINGHAM, {BINGHAM + 'beta_fraction': 0.5, BINGHAM + 'psi': 0.3})])
def test_beyond_the_range_the_ceiling_order_is_taken_and_one_warning_names_the_bound_left(model_class, prefix, extra):
    """odi 0.002 (concentration 318) at b 150 ms/um2: no order up to the ceiling meets 1e-4. No exception; one
    UserWarning per model and scheme however often it is evaluated; a second scheme warns again."""
    parameters = {prefix + 'mu': [0., 0.], prefix + 'odi': 0.002, 'C1Stick_1_lambda_par': 3e-9, **extra}
    model = model_class([cm.C1Stick()])
    scheme = _scheme([150e9], [GRADIENTS['across']])
    E, caught = _warnings_of(model, scheme, parameters)
    assert len(caught) == 1
    message = str(caught[0].message)
    assert model_class.__name__ in message and "'C1Stick_1_'" in message
    assert 'truncation bound of' in message and 'sh_tolerance=0.0001' in message and 'no order up to 48' in message
    assert 'b = 1.5e+11' in message
    assert np.all(np.isfinite(E)) and np.all((E >= 0.0) & (E <= 1.0))
    _, again = _warnings_of(model, _scheme([150e9], [GRADIENTS['across']]), parameters, evaluations=1)
    assert len(again) == 1


def test_a_fixed_l_max_the_user_chose_and_cannot_meet_the_tolerance_warns_with_the_same_words():
    scheme = _scheme([60e9], [GRADIENTS['across']])
    model = SD1WatsonDistributed([cm.C1Stick()], l_max=8)
    E, caught = _warnings_of(model, scheme, {WATSON + 'mu': [0., 0.], WATSON + 'odi': 0.02, 'C1Stick_1_lambda_par': 1.7e-9})
    assert len(caught) == 1
    message = str(caught[0].message)
    assert 'l_max=8 was chosen' in message and 'harmonic order 8 leaves a truncation bound of' in message
    assert np.all(np.isfinite(E))


class _ShortKernelStick(cm.C1Stick):
    """A stick whose harmonics stop at order 4 whatever order is asked (a stored response does the same)."""

    def rotational_harmonics_representation(self, acquisition_scheme, **kwargs):
        kwargs.pop('sh_order', None)
        return super().rotational_harmonics_representation(acquisition_scheme, **kwargs)[:, :3]


class _PaddedStick(cm.C1Stick):
    """The same stick with its harmonics above order 4 given as zeros, asked for the order requested."""

    def rotational_harmonics_representation(self, acquisition_scheme, **kwargs):
        rh = super().rotational_harmonics_representation(acquisition_scheme, **kwargs)
        rh[:, 3:] = 0.0
        return rh


def _mixed(stick):
    return SD1WatsonDistributed([stick, gm.G2Zeppelin()])


def _mixed_parameters(stick, odi):
    return {WATSON + 'mu': [0., 0.], WATSON + 'odi': odi, type(stick).__name__ + '_1_lambda_par': 1.7e-9,
            'G2Zeppelin_1_lambda_par': 1.7e-9, 'G2Zeppelin_1_lambda_perp': 0.6e-9, 'partial_volume_0': 0.4}


def test_a_kernel_that_gives_fewer_columns_than_asked_is_padded_and_warned_about():
    """The columns it gives are what it has: zeros above (not its order-0 term broadcast over the missing columns), and a
    warning where the bound of what it does give is not met."""
    scheme = _scheme([3e9], [GRADIENTS['across'], GRADIENTS['along']])
    short_stick, padded_stick = _ShortKernelStick(), _PaddedStick()
    E_short, caught = _warnings_of(_mixed(short_stick), scheme, _mixed_parameters(short_stick, 0.02))
    E_padded, others = _warnings_of(_mixed(padded_stick), scheme, _mixed_parameters(padded_stick, 0.02))
    np.testing.assert_allclose(E_short, E_padded, rtol=0, atol=1e-12)
    assert len(caught) == 1 and 'stop at order 4' in str(caught[0].message)
    assert 'truncation bound of' in str(caught[0].message)
    assert all('stop at' not in str(w.message) for w in others)


def test_a_short_kernel_whose_bound_is_met_does_not_warn():
    scheme = _scheme([1e9], [GRADIENTS['across']])
    stick = _ShortKernelStick()
    _, caught = _warnings_of(_mixed(stick), scheme, _mixed_parameters(stick, 0.99))
    assert caught == []


def test_the_karger_kernel_takes_the_requested_order():
    """X0GeneralizedKarger used to ignore ``sh_order`` (the shells' own, 32 nodes): it now gives the order asked, the
    columns it gave before unchanged and the higher ones converged in the nodes."""
    from dmipy_fit.signal_models.exchange_models import X0GeneralizedKarger
    model = X0GeneralizedKarger(cm.C1Stick(), gm.G2Zeppelin())
    scheme = _scheme([1e9, 3e9], [GRADIENTS['across']])
    parameters = dict(C1Stick_1_lambda_par=1.7e-9, G2Zeppelin_1_lambda_par=1.7e-9, G2Zeppelin_1_lambda_perp=0.6e-9,
                      f=0.5, kappa=20.0)
    default = model.rotational_harmonics_representation(scheme, **parameters)
    asked = model.rotational_harmonics_representation(scheme, sh_order=40, **parameters)
    more_nodes = model.rotational_harmonics_representation(scheme, sh_order=60, **parameters)[:, :21]
    assert asked.shape[1] == 21 > default.shape[1]
    given = default != 0.0              # a shell of a lower order than the largest has zeros above its own
    np.testing.assert_allclose(asked[:, :default.shape[1]][given], default[given], rtol=0, atol=1e-9)
    np.testing.assert_allclose(asked, more_nodes, rtol=0, atol=1e-10)


def test_a_stored_tissue_response_gives_the_order_asked_as_far_as_it_stores():
    """The anisotropic response model gives its stored harmonics up to the order asked, and no more than it has: where
    it has fewer columns than asked, its dispersion's bound is checked against the ones it gives."""
    from dmipy_fit.data.saved_acquisition_schemes import wu_minn_hcp_acquisition_scheme
    from dmipy_fit.signal_models.tissue_response_models import estimate_TR2_anisotropic_tissue_response_model
    hcp = wu_minn_hcp_acquisition_scheme()
    zeppelin = gm.G2Zeppelin(lambda_par=1.7e-9, lambda_perp=1e-9, mu=[np.pi / 2, np.pi / 2])
    _, response = estimate_TR2_anisotropic_tissue_response_model(
        hcp, np.atleast_2d(zeppelin(hcp)), backend='jax')
    stored = np.asarray(response._rotational_harmonics).shape[1]
    default = response.rotational_harmonics_representation(hcp)
    assert stored >= 3
    np.testing.assert_array_equal(response.rotational_harmonics_representation(hcp, sh_order=4), default[:, :3])
    beyond = response.rotational_harmonics_representation(hcp, sh_order=2 * stored + 20)
    assert beyond.shape[1] == stored
    np.testing.assert_array_equal(beyond[:, :default.shape[1]], default)


def test_a_diameter_distribution_takes_the_requested_order():
    """Gamma-distributed C4 gave the shells' own columns whatever was asked; it hands the order on to its inner models."""
    from dmipy_fit.distributions.distribute_models import DD1GammaDistributed
    model = DD1GammaDistributed([cm.C4CylinderGaussianPhaseApproximation()])
    scheme = _scheme([1e9, 3e9], [GRADIENTS['across']])
    parameters = {'DD1Gamma_1_alpha': 4.0, 'DD1Gamma_1_beta': 0.5e-6,
                  'C4CylinderGaussianPhaseApproximation_1_lambda_par': 1.7e-9}
    default = model.rotational_harmonics_representation(scheme, **parameters)
    asked = model.rotational_harmonics_representation(scheme, sh_order=40, **parameters)
    assert asked.shape[1] == 21 > default.shape[1]
    given = default != 0.0
    np.testing.assert_allclose(asked[:, :default.shape[1]][given], default[given], rtol=0, atol=1e-9)
