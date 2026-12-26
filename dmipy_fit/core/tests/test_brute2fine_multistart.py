"""Tests for the brute2fine coarse-grid starts and the bound warning.

The default solver refines from the best few points of its coarse grid and
keeps the lowest residual, so a flat region of the objective near a parameter
bound cannot trap the fit: near zero cylinder diameter the signal barely
changes with the diameter, and the single best grid point can sit at the
lower bound while the refinement from the next diameter value reaches the
true minimum. While the best answer so far lies on a bound of an optimised
scalar parameter, the solver refines from the next untried slice of the coarse
grid, best slice first, at most `Ns` starts in all; a fit whose first
refinement ends inside its range is unchanged and runs one refinement, and an
answer that truly lies on the bound is still returned, with the warning, after
the slices are used up. A fit that does end on a bound of a parameter's range
says so once per fit, naming the parameter and the number of voxels.
"""
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pytest

from dmipy_fit.core.acquisition_scheme import (
    acquisition_scheme_from_gradient_strengths)
from dmipy_fit.core.modeling_framework import MultiCompartmentModel
from dmipy_fit.core.signal_table import tabulate_compartment
from dmipy_fit.optimizers.brute2fine import (Brute2FineOptimizer,
                                             GlobalBruteOptimizer,
                                             bound_parameter_counts)
from dmipy_fit.signal_models.cylinder_models import (
    C1Stick, C4CylinderGaussianPhaseApproximation, C5CylinderMatrixMethod)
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
    "The starts of a thin-cylinder signal span the diameter slices, one per slice."
    optimizer = GlobalBruteOptimizer(
        model, scheme,
        np.full(len(model.bounds_for_optimization), np.nan), 5, 30)
    starts = optimizer.refinement_starts(_signal(model, scheme, 2.0))
    assert starts.shape[0] == optimizer.Ns
    diameter_column = list(model.parameter_cardinality).index(DIAMETER)
    values = starts[:, diameter_column]
    assert len(np.unique(values)) == len(values)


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


# A real signal whose model does not hold exactly: a 5.0 um cylinder of the
# packed-cylinder simulation with permeable walls of Zheng et al. (2026,
# doi:10.1002/mrm.70378; source and license beside the file), perpendicular
# PGSE (delta 2.5 ms, separations 10 to 80 ms in 8 rows, 16 strengths from 0
# to 1.2 T/m, gradient across the axis), fitted with the exact cylinder as a
# table over diameters 0.1 to 14 um plus a ball. The least-squares answer is
# diameter 4.22 um and fraction 0.278 -- not the simulated 5.0 um -- and the
# single-start solver used to stop at the 14 um upper bound there.
REAL_SIGNAL_FILE = (Path(__file__).parent / 'fixtures'
                    / 'cylinder5um_perpendicular_signal.txt')
REAL_SIGNAL_SHA256 = (
    '648529c2267300d1e14c70eeabf29f8b2af65fc6edb1e2492871d5c45cc96eac')


@pytest.fixture(scope='module')
def table_model():
    "The real-signal model: the exact cylinder as a table plus a ball."
    strengths = np.tile(np.linspace(0.0, 1.2, 16), 8)
    separations = np.repeat(np.array([10, 15, 20, 30, 40, 50, 60, 80]) * 1e-3, 16)
    n = len(strengths)
    scheme = acquisition_scheme_from_gradient_strengths(
        strengths, np.tile([1., 0., 0.], (n, 1)), 2.5e-3, separations,
        b0_threshold=0.)
    # n_modes=8, not the default 16: the table needs ~250 forwards to meet
    # max_error over 0.1-14 um, and a forward costs one matrix exponential per
    # measurement per mode pair, so the default would put the build in the
    # slow lane. At this acquisition the mode series is converged well below
    # 8: 6 and 8 give the same least-squares objective and the same fitted
    # answer, and 8 reproduces the expected values below to three decimals.
    cylinder = C5CylinderMatrixMethod(diffusion_perpendicular=2.3e-9, n_modes=8)
    table = tabulate_compartment(
        cylinder, scheme, axes={'diameter': (0.1e-6, 14e-6)},
        fixed={'mu': [0., 0.], 'lambda_par': LAMBDA_PAR}, max_error=1e-4)
    return scheme, MultiCompartmentModel([table, G1Ball()])


def _real_signal():
    "The committed real signal, sha256-checked against its recorded digest."
    raw = REAL_SIGNAL_FILE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == REAL_SIGNAL_SHA256
    return np.loadtxt(REAL_SIGNAL_FILE, dtype=float).reshape(-1)


def test_real_signal_recovers_the_least_squares_answer(table_model):
    "The 5.0 um signal fits to the least-squares answer, not the bound, with both Ns."
    scheme, model = table_model
    data = _real_signal()
    diam_name = next(name for name in model.parameter_names
                     if name.endswith('_diameter'))
    fraction_name = model.partial_volume_names[0]
    for Ns in (5, 12):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fit = model.fit(scheme, data[None, :], Ns=Ns,
                            use_parallel_processing=False)
        diameter_um = np.ravel(fit.fitted_parameters[diam_name])[0] * 1e6
        fraction = np.ravel(fit.fitted_parameters[fraction_name])[0]
        assert abs(diameter_um - 4.22) <= 0.02, (
            'Ns={}: diameter {} um'.format(Ns, diameter_um))
        assert abs(fraction - 0.278) <= 0.005, (
            'Ns={}: fraction {}'.format(Ns, fraction))
        assert not [w for w in caught if BOUND_WARNING in str(w.message)]
        assert 1 <= model.optimizer.n_refinements <= Ns
        if Ns == 5:
            # the first start alone ends on the 14 um bound here; the loop
            # must have refined further starts to reach the answer above
            assert model.optimizer.n_refinements >= 2


def test_fit_ending_inside_after_the_first_start_is_unchanged(model, scheme):
    "One refinement, and bit for bit the answer of the first start alone."
    data = _signal(model, scheme, 4.0)
    fit = model.fit(scheme, data[None, :], use_parallel_processing=False)
    assert model.optimizer.n_refinements == 1
    brute = GlobalBruteOptimizer(
        model, scheme, np.full(len(model.bounds_for_optimization), np.nan), 5, 30)
    first_start = brute.refinement_starts(data)[:1]
    alone = Brute2FineOptimizer(model, scheme, 5)(data, first_start)
    position = 0
    for name, card in model.parameter_cardinality.items():
        fitted = np.ravel(fit.fitted_parameters[name])
        expected = (alone[position:position + card]
                    * model.scales_for_optimization[position:position + card])
        np.testing.assert_array_equal(fitted, expected)
        position += card


def test_truth_at_the_bound_is_kept_with_the_warning(model, scheme):
    "A noise-free truth on the bound is found and warned after the slices are used up."
    data = _signal(model, scheme, 20.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit = model.fit(scheme, data[None, :], use_parallel_processing=False)
    bound_warnings = [w for w in caught if BOUND_WARNING in str(w.message)]
    assert len(bound_warnings) == 1
    assert DIAMETER in str(bound_warnings[0].message)
    assert np.ravel(fit.fitted_parameters[DIAMETER])[0] * 1e6 == 20.0
    assert 2 <= model.optimizer.n_refinements <= 5
