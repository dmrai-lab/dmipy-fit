"""Tests for the brute2fine coarse-grid starts and the bound warning.

The default solver refines from the best few points of its coarse grid and
keeps the lowest residual, so a flat region of the objective near a parameter
bound cannot trap the fit: near zero cylinder diameter the signal barely
changes with the diameter, and the single best grid point can sit at the
lower bound while the refinement from the next diameter value reaches the
true minimum. A fit that does end on a bound of a parameter's range says so
once per fit, naming the parameter and the number of voxels.
"""
import warnings

import numpy as np
import pytest

from dmipy_fit.core.acquisition_scheme import (
    acquisition_scheme_from_gradient_strengths)
from dmipy_fit.core.modeling_framework import MultiCompartmentModel
from dmipy_fit.optimizers.brute2fine import (GlobalBruteOptimizer,
                                             bound_parameter_counts)
from dmipy_fit.signal_models.cylinder_models import (
    C1Stick, C4CylinderGaussianPhaseApproximation)
from dmipy_fit.signal_models.gaussian_models import G1Ball

DIAMETER = 'C4CylinderGaussianPhaseApproximation_1_diameter'
LAMBDA_ISO = 'G1Ball_1_lambda_iso'
LAMBDA_PAR = 1.7e-9
D_PERP = 1.7e-9  # the transverse diffusivity the cylinder defaulted to before it became required
FRACTION = 0.65
BOUND_WARNING = 'bound of the parameter range'

# The ticket acquisition: 128 measurements, delta 2.5 ms, Delta 10 to 80 ms
# (8), gradient strength 0 to 1.2 T/m (16), gradient across the cylinder axis.
# The eight diameters are split into two tests so that each stays under the
# slow-test threshold and the regression test runs in the fast lane.
THIN_DIAMETERS_UM = (1.0, 1.4, 2.0, 2.6)
LARGER_DIAMETERS_UM = (3.0, 4.0, 4.6, 5.4)


@pytest.fixture(scope='module')
def scheme():
    delta = 2.5e-3
    deltas = np.linspace(10e-3, 80e-3, 8)
    strengths = np.linspace(0., 1.2, 16)
    grid_g, grid_D = np.meshgrid(strengths, deltas, indexing='ij')
    gradient_strengths = grid_g.reshape(-1)
    n = len(gradient_strengths)
    return acquisition_scheme_from_gradient_strengths(
        gradient_strengths, np.tile([1., 0., 0.], (n, 1)),
        np.full(n, delta), grid_D.reshape(-1))


@pytest.fixture()
def model():
    cylinder = C4CylinderGaussianPhaseApproximation(diffusion_perpendicular=D_PERP)
    ball = G1Ball()
    model = MultiCompartmentModel([cylinder, ball])
    model.set_fixed_parameter(
        'C4CylinderGaussianPhaseApproximation_1_mu', [0., 0.])
    model.set_fixed_parameter(
        'C4CylinderGaussianPhaseApproximation_1_lambda_par', LAMBDA_PAR)
    return model


def _signal(model, scheme, diameter_um, fraction=FRACTION,
            lambda_iso=0.35e-9):
    "The noise-free signal of the model itself at one diameter."
    return np.asarray(model.simulate_signal(scheme, {
        DIAMETER: diameter_um * 1e-6,
        LAMBDA_ISO: lambda_iso,
        'partial_volume_0': fraction,
        'partial_volume_1': 1. - fraction})).ravel()


def _fit_diameters_um(fit):
    return np.ravel(fit.fitted_parameters[DIAMETER]) * 1e6


def _check_diameters_recovered(model, scheme, diameters_um):
    data = np.array([_signal(model, scheme, d) for d in diameters_um])
    fit = model.fit(scheme, data)
    fitted = _fit_diameters_um(fit)
    for d_true, d_fit in zip(diameters_um, fitted):
        assert abs(d_fit - d_true) <= 0.005 * d_true, (
            'true diameter {} um fitted as {} um'.format(d_true, d_fit))
    fractions = np.ravel(fit.fitted_parameters['partial_volume_0'])
    assert np.all(np.abs(fractions - FRACTION) <= 0.01)


def test_thin_cylinder_diameters_recovered_with_default_solver(model, scheme):
    "The thin diameters within 0.5 % with the default solver and default Ns."
    _check_diameters_recovered(model, scheme, THIN_DIAMETERS_UM)


def test_larger_cylinder_diameters_recovered_with_default_solver(model, scheme):
    "The larger diameters within 0.5 % with the default solver and default Ns."
    _check_diameters_recovered(model, scheme, LARGER_DIAMETERS_UM)


def test_diameter_near_upper_bound_is_not_pulled_to_it(model, scheme):
    "A diameter near the top of the range is recovered, not pulled to 20 um."
    diameters = (18.0, 19.0)
    data = np.array([_signal(model, scheme, d) for d in diameters])
    fit = model.fit(scheme, data)
    fitted = _fit_diameters_um(fit)
    for d_true, d_fit in zip(diameters, fitted):
        assert abs(d_fit - d_true) <= 0.005 * d_true
        assert d_fit < 20.0


def test_refinement_starts_leave_the_flat_valley(model, scheme):
    "The starts of a thin-cylinder signal do not all share one diameter value."
    optimizer = GlobalBruteOptimizer(
        model, scheme,
        np.full(len(model.bounds_for_optimization), np.nan), 5, 30)
    starts = optimizer.refinement_starts(_signal(model, scheme, 2.0))
    assert starts.shape[0] == 2
    diameter_column = list(model.parameter_cardinality).index(DIAMETER)
    assert starts[0, diameter_column] != starts[1, diameter_column]


def test_bound_warning_names_parameter_and_counts_voxels_once(model, scheme):
    "A fit ending on a bound warns once per fit, by name, with the voxel count."
    data = np.array([_signal(model, scheme, d) for d in (20.0, 2.0, 5.4)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit = model.fit(scheme, data)
    bound_warnings = [w for w in caught if BOUND_WARNING in str(w.message)]
    assert len(bound_warnings) == 1
    message = str(bound_warnings[0].message)
    assert DIAMETER in message
    assert '1 of 3 voxels' in message
    fitted = _fit_diameters_um(fit)
    assert fitted[0] == 20.0  # the value on the bound is kept
    assert abs(fitted[1] - 2.0) <= 0.005 * 2.0
    assert abs(fitted[2] - 5.4) <= 0.005 * 5.4


def test_no_bound_warning_when_parameters_are_interior(model, scheme):
    "A fit whose parameters end inside their ranges does not warn."
    data = np.array([_signal(model, scheme, d) for d in (1.0, 2.0, 5.4)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(scheme, data)
    assert not [w for w in caught if BOUND_WARNING in str(w.message)]


def test_bound_counts_check_scalars_and_skip_orientations():
    "Only scalar optimized parameters are checked; a pole coordinate is not a bound hit."
    model = MultiCompartmentModel([C1Stick(), G1Ball()])
    # normalized units: mu (theta, phi), lambda_par, lambda_iso, pv0, pv1
    at_pole = np.array([[0.0, 0.0, 1.7, 0.85, 0.5, 0.5]])
    assert bound_parameter_counts(model, at_pole) == {}
    on_bound = np.array([[0.7, 0.4, 3.0, 0.85, 0.01, 0.99]])
    assert bound_parameter_counts(model, on_bound) == {
        'C1Stick_1_lambda_par': 1, 'partial_volume_0': 1, 'partial_volume_1': 1}
