"""A fit that visits the edge of a parameter's range ends without an exception and without a warning.

The optimiser tries every value inside a parameter's declared range, the lower end of the orientation dispersion
index (0.02, concentration 31.8) included; an evaluation there must neither raise nor warn that a bound is left.
Bingham(stick, zeppelin) and Watson(C4) are fitted from a start at spread index 0.02.
"""
import warnings

import numpy as np

from dmipy_fit.core.acquisition_scheme import acquisition_scheme_from_bvalues
from dmipy_fit.core.modeling_framework import MultiCompartmentModel
from dmipy_fit.distributions.distribute_models import SD1WatsonDistributed, SD2BinghamDistributed
from dmipy_fit.signal_models import cylinder_models as cm
from dmipy_fit.signal_models import gaussian_models as gm


def _scheme():
    rng = np.random.default_rng(7)
    directions = rng.normal(size=(24, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    bvalues = np.r_[0.0, np.full(8, 1e9), np.full(8, 10e9), np.full(7, 30e9)]       # b up to 30 ms/um2: order 26 at odi 0.02
    return acquisition_scheme_from_bvalues(bvalues, directions, 0.01, 0.03)


def _fit_without_a_warning_about_the_bound(model, scheme, truth):
    data = np.stack([model.simulate_signal(scheme, model.parameters_to_parameter_vector(**t)) for t in truth])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit = model.fit(scheme, data, solver='brute2fine', maxiter=40)
    bound_warnings = [str(w.message) for w in caught if 'truncation bound' in str(w.message)]
    assert bound_warnings == []
    return fit


BINGHAM = 'SD2BinghamDistributed_1_'
WATSON = 'SD1WatsonDistributed_1_'


def test_bingham_stick_zeppelin_fits_from_a_start_at_spread_index_0_02():
    scheme = _scheme()
    model = MultiCompartmentModel([SD2BinghamDistributed([cm.C1Stick(), gm.G2Zeppelin()])])
    fixed = {BINGHAM + 'C1Stick_1_lambda_par': 1.7e-9, BINGHAM + 'G2Zeppelin_1_lambda_par': 1.7e-9,
             BINGHAM + 'G2Zeppelin_1_lambda_perp': 0.6e-9}
    for name, pinned in fixed.items():
        model.set_fixed_parameter(name, pinned)
    start = {BINGHAM + 'SD2Bingham_1_odi': 0.02, BINGHAM + 'SD2Bingham_1_beta_fraction': 0.5,
             BINGHAM + 'SD2Bingham_1_psi': 0.2, BINGHAM + 'SD2Bingham_1_mu': [0.4, 0.3],
             BINGHAM + 'partial_volume_0': 0.5}
    for name, guess in start.items():
        model.set_initial_guess_parameter(name, guess)
    truth = [dict(start, **fixed, **{BINGHAM + 'SD2Bingham_1_odi': odi, BINGHAM + 'SD2Bingham_1_beta_fraction': bf,
                                     BINGHAM + 'partial_volume_0': pv})
             for odi, bf, pv in ((0.3, 0.2, 0.6), (0.05, 0.9, 0.4))]
    fit = _fit_without_a_warning_about_the_bound(model, scheme, truth)
    for name in (BINGHAM + 'SD2Bingham_1_odi', BINGHAM + 'partial_volume_0'):
        assert np.all(np.isfinite(fit.fitted_parameters[name]))


def test_watson_c4_fits_from_a_start_at_spread_index_0_02():
    scheme = _scheme()
    model = MultiCompartmentModel([SD1WatsonDistributed([cm.C4CylinderGaussianPhaseApproximation()])])
    fixed = {WATSON + 'C4CylinderGaussianPhaseApproximation_1_lambda_par': 1.7e-9,
             WATSON + 'C4CylinderGaussianPhaseApproximation_1_diameter': 3e-6}
    for name, pinned in fixed.items():
        model.set_fixed_parameter(name, pinned)
    start = {WATSON + 'SD1Watson_1_odi': 0.02, WATSON + 'SD1Watson_1_mu': [0.4, 0.3]}
    for name, guess in start.items():
        model.set_initial_guess_parameter(name, guess)
    truth = [dict(start, **fixed, **{WATSON + 'SD1Watson_1_odi': odi}) for odi in (0.3, 0.08)]
    fit = _fit_without_a_warning_about_the_bound(model, scheme, truth)
    assert np.all(np.isfinite(fit.fitted_parameters[WATSON + 'SD1Watson_1_odi']))
