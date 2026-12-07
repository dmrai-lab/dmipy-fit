"""The multi-start exchange solvers: recovery on the models' own signals, and equivalence with a frozen reference.

Reference: ``fixtures/exchange_fit_reference.json``, frozen from an independent reference implementation of the
same fits (not distributed; regenerating needs that implementation), on a small fixed synthetic dataset with
noise. The library must find the same minimum. That data was synthesized on the DECLARED timing constants
(``delta = 0.009``, ``Delta = 0.02 / 0.029 / 0.039 / 0.049`` s) with the analytic (waveform-free) model, so the
equivalence fits in (b) below use the waveform-free scheme :func:`acquisition_scheme_from_bvalues`, which states
those declared timings as given; the recovery fits in (a) generate their signal from the scheme they fit and take
its timings from it.

Tolerances
----------
- Equivalence, same solver family (SciPy vs SciPy, LM vs LM, FEXI vs FEXI): parameters within 1e-5 of the
  reference relative to each parameter's range, sums of squares within 1e-10 relative. The sums of squares agree to
  ~1e-14 (the same minimum); the parameters agree to ~1e-8 (LM) and ~2e-7 (SciPy) of their range, because near
  the minimum the cost is flat along the exchange rate and a stopping rule lands a little differently when the
  forward's floating-point sums are ordered differently (the library's LM also carries the b0 row, whose residual
  and Jacobian are zero). 1e-5 is 50 times the largest seen and still two orders below the noise-driven spread of
  these fits (bootstrap sd of kappa ~ 1 s^-1 on a 200 s^-1 range).
- Recovery on noiseless signals: every free parameter within 1e-4 relative of the truth. The model's own signal
  has zero residual at the truth; the solvers stop at ``xtol = 1e-12`` (SciPy) or after 400 LM steps, which leaves
  ~1e-8; 1e-4 allows for the flat valley of the exchange rate when exchange is slow compared with the diffusion
  times, and fails any solver that stops at another local minimum (they lie at > 1e-2 in kappa).
"""
import json
import os

import numpy as np
import pytest

from dmipy_fit.optimizers.multistart_least_squares import (exchange_starts, free_parameters,
                                                           multistart_least_squares)

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "exchange_fit_reference.json")
REF = json.load(open(FIX))
SETUP = REF["setup"]
SEALED = SETUP["sealed_fraction"]
K = "X0GeneralizedKarger_1_"


def nexi_scheme():
    from dmipy_fit.core.acquisition_scheme import AcquisitionScheme
    n = SETUP["nexi"]
    b = np.r_[0.0, [bb for _ in n["Delta"] for bb in n["bvalues"]]]
    Dl = np.r_[n["Delta"][0], [d for d in n["Delta"] for _ in n["bvalues"]]]
    return AcquisitionScheme.from_pgse(b, np.tile([1.0, 0, 0], (len(b), 1)), n["delta"], Dl)


def nexi_reference_scheme():
    """The waveform-free scheme the frozen reference was synthesized on: it states the DECLARED ``delta``/``Delta``
    as given (``scheme.delta``, ``scheme.Delta``), not the lobes a built pulse would play."""
    from dmipy_fit.core.acquisition_scheme import acquisition_scheme_from_bvalues
    n = SETUP["nexi"]
    b = np.r_[0.0, [bb for _ in n["Delta"] for bb in n["bvalues"]]]
    Dl = np.r_[n["Delta"][0], [d for d in n["Delta"] for _ in n["bvalues"]]]
    return acquisition_scheme_from_bvalues(b, np.tile([1.0, 0, 0], (len(b), 1)), n["delta"], Dl)


def fexi_scheme():
    from dmipy_replay.sequences import fexi
    from dmipy_replay.sequences.builders import Protocol
    from dmipy_fit.core.acquisition_scheme import AcquisitionScheme
    F = SETUP["fexi"]
    x = np.tile([1.0, 0, 0], (2, 1))
    seqs = []
    for tm in F["t_m"]:
        seqs.append(fexi(x, F["delta"], F["Delta"], tm, b_f=[0.0, 0.0], bvalues=list(F["b_det"]), dt=1e-4))
        seqs.append(fexi(x, F["delta"], F["Delta"], tm, b_f=[F["b_f"]] * 2, bvalues=list(F["b_det"]), dt=1e-4))
    return AcquisitionScheme(Protocol(seqs), 50e6, 10e6, require_b0=False)


def two_site_model():
    from dmipy_fit.signal_models.gaussian_models import G1Ball
    from dmipy_fit.signal_models.exchange_models import X0GeneralizedKarger
    from dmipy_fit.core.modeling_framework import MultiCompartmentModel
    m = MultiCompartmentModel([X0GeneralizedKarger(G1Ball(), G1Ball()), G1Ball()])
    m.set_parameter_optimization_bounds(K + "G1Ball_2_lambda_iso", [0.0, 3e-9])
    m.set_equal_parameter(K + "G1Ball_1_lambda_iso", "G1Ball_1_lambda_iso")
    m.set_fractional_parameter(K + "G1Ball_1_lambda_iso", K + "G1Ball_2_lambda_iso")
    m.set_fixed_parameter("partial_volume_0", 1.0 - SEALED)
    m.set_fixed_parameter("partial_volume_1", SEALED)
    return m


def sm_karger_model():
    from dmipy_fit.signal_models.exchange_models import X0GeneralizedKarger
    from dmipy_fit.signal_models.cylinder_models import C1Stick
    from dmipy_fit.signal_models.gaussian_models import G2Zeppelin
    from dmipy_fit.core.modeling_framework import MultiCompartmentSphericalMeanModel
    m = MultiCompartmentSphericalMeanModel([X0GeneralizedKarger(C1Stick(), G2Zeppelin()), C1Stick()])
    m.set_equal_parameter(K + "C1Stick_1_lambda_par", "C1Stick_1_lambda_par")
    m.set_fixed_parameter("partial_volume_0", 1.0 - SEALED)
    m.set_fixed_parameter("partial_volume_1", SEALED)
    return m


def sm_nexi_model():
    from dmipy_fit.signal_models.exchange_models import X1NEXI
    from dmipy_fit.signal_models.cylinder_models import C1Stick
    from dmipy_fit.core.modeling_framework import MultiCompartmentSphericalMeanModel
    m = MultiCompartmentSphericalMeanModel([X1NEXI(), C1Stick()])
    m.set_equal_parameter("X1NEXI_1_D_i", "C1Stick_1_lambda_par")
    m.set_fixed_parameter("partial_volume_0", 1.0 - SEALED)
    m.set_fixed_parameter("partial_volume_1", SEALED)
    return m


MODELS = {"two_site": two_site_model, "sm_karger": sm_karger_model, "sm_nexi": sm_nexi_model}


def signal(m, sch, x):
    names, _, _, sc = free_parameters(m)
    return np.ravel(m.simulate_signal(sch, m.parameters_to_parameter_vector(**dict(zip(names, np.asarray(x) * sc)))))


def assert_same(m, x, x_ref, ss, ss_ref):
    _, lo, hi, _ = free_parameters(m)
    err = np.abs(np.asarray(x) - np.asarray(x_ref)) / (hi - lo)
    assert err.max() < 1e-5, f"parameters differ from the reference by {err.max():.2e} of their range"
    rel = np.abs(np.asarray(ss) / np.asarray(ss_ref) - 1)
    assert rel.max() < 1e-10, f"sums of squares differ by {rel.max():.2e} relative"


# ---------------------------------------------------------------- the start set

def test_exchange_starts_two_site_is_the_rate_by_fraction_grid():
    m = two_site_model()
    S = exchange_starts(m)
    names, lo, hi, sc = free_parameters(m)
    assert names == [K + "G1Ball_1_lambda_iso_fraction", K + "G1Ball_2_lambda_iso", K + "f", K + "kappa"]
    assert S.shape == (12, 4)
    np.testing.assert_allclose(S[:, 3], np.repeat(np.geomspace(0.3, 150, 6), 2))
    np.testing.assert_allclose(S[:, 2], np.tile([0.2, 0.5], 6))
    np.testing.assert_allclose(S[:, 1], 0.8e-9 / 3e-9)
    np.testing.assert_allclose(S[:, 0], 0.05)


def test_exchange_starts_nexi_uses_detailed_balance():
    m = sm_nexi_model()
    S = exchange_starts(m)
    f, t_ex = S[:, 0], S[:, 3] * 1e-3
    rate = np.repeat(np.geomspace(0.3, 150, 6), 2)
    want = np.clip((1 - f) / rate, 1e-3, 0.5)             # t_ex = (1 - f) / k_ie, within X1NEXI's 1..500 ms
    np.testing.assert_allclose(t_ex, want, rtol=1e-6)
    assert np.sum(t_ex < 0.5 * (1 - 1e-6)) == 9           # the three slowest starts sit at the bound


# ---------------------------------------------------------------- (a) recovery on the model's own signal

@pytest.mark.parametrize("k", range(3))
def test_multistart_least_squares_recovers_two_site(k):
    m, sch = two_site_model(), nexi_scheme()
    x = np.array(SETUP["truth"]["two_site"][k])
    fit = multistart_least_squares(m, sch, signal(m, sch, x)[None])
    np.testing.assert_allclose(fit.x[0], x, rtol=1e-4)
    assert fit.sum_of_squares[0] < 1e-20
    np.testing.assert_allclose(fit.fitted_parameters["G1Ball_1_lambda_iso"][0], x[0] * x[1] * 3e-9, rtol=1e-4)


@pytest.mark.parametrize("key", ["two_site", "sm_karger", "sm_nexi"])
def test_levenberg_marquardt_recovers(key):
    pytest.importorskip("jax")
    from dmipy_fit.jax.levenberg_marquardt import levenberg_marquardt_fit
    m, sch = MODELS[key](), nexi_scheme()
    X = np.array(SETUP["truth"][key])
    Y = np.array([signal(m, sch, x) for x in X])
    fit = levenberg_marquardt_fit(m, sch, Y)
    np.testing.assert_allclose(fit.x, X, rtol=1e-4)
    np.testing.assert_allclose(fit.predicted, Y, atol=1e-9)


def test_fexi_recovers():
    from dmipy_fit.signal_models.filter_exchange import FEXIApparentExchange, fexi_measurements
    sch = fexi_scheme()
    fm = FEXIApparentExchange()
    S0 = np.linspace(1.0, 0.8, fexi_measurements(sch).n_series)
    for adc, sig, axr in SETUP["truth"]["fexi"]:
        f = fm.fit(sch, fm.predict(sch, adc, sig, axr, S0)[None])
        got = [float(np.ravel(f.fitted_parameters[n])[0]) for n in fm.parameter_names]
        np.testing.assert_allclose(got, [adc, sig, axr], rtol=1e-4)


# ---------------------------------------------------------------- (b) equivalence with the reference

def test_multistart_least_squares_equals_reference():
    r = REF["two_site_lsq"]
    m = two_site_model()
    fit = multistart_least_squares(m, nexi_reference_scheme(), np.array(r["data"]))
    assert fit.parameter_names == r["names"]
    assert_same(m, fit.x, r["x"], fit.sum_of_squares, r["ss"])


@pytest.mark.parametrize("key", ["two_site", "sm_karger", "sm_nexi"])
def test_levenberg_marquardt_equals_reference(key):
    pytest.importorskip("jax")
    from dmipy_fit.jax.levenberg_marquardt import levenberg_marquardt_fit
    r = REF[key + "_lm"]
    m = MODELS[key]()
    fit = levenberg_marquardt_fit(m, nexi_reference_scheme(), np.array(r["data"]), iterations=r["iterations"])
    assert_same(m, fit.x, r["x"], fit.sum_of_squares, r["ss"])


def test_scipy_and_levenberg_marquardt_agree_on_two_site():
    """The two solvers of the same problem find the same minimum (the reference's two runs do too)."""
    pytest.importorskip("jax")
    from dmipy_fit.jax.levenberg_marquardt import levenberg_marquardt_fit
    r = REF["two_site_lsq"]
    m, sch, Y = two_site_model(), nexi_scheme(), np.array(r["data"])
    a = multistart_least_squares(m, sch, Y)
    b = levenberg_marquardt_fit(m, sch, Y)
    assert_same(m, b.x, a.x, b.sum_of_squares, a.sum_of_squares)


def test_fexi_equals_reference():
    from dmipy_fit.signal_models.filter_exchange import FEXIApparentExchange
    r = REF["fexi"]
    fm = FEXIApparentExchange()
    f = fm.fit(fexi_scheme(), np.array(r["data"]))
    P = np.stack([np.ravel(f.fitted_parameters[n]) for n in fm.parameter_names], -1)
    lo = np.array([fm.parameter_ranges[n][0] for n in fm.parameter_names])
    hi = np.array([fm.parameter_ranges[n][1] for n in fm.parameter_names])
    assert (np.abs(P - np.array(r["params"])) / (hi - lo)).max() < 1e-5
    np.testing.assert_allclose(f.S0, r["S0"], rtol=1e-6)
    np.testing.assert_allclose(np.ravel(f.cost), r["cost"], rtol=1e-10)


# ---------------------------------------------------------------- best-of-starts selection

@pytest.mark.parametrize("solver", ["scipy", "lm"])
def test_the_start_of_least_cost_is_kept(solver):
    """With a budget too small to converge, a far start ends worse than a near one: the near one must be kept,
    whichever comes first (the noisy fixtures above cannot show this: there every start reaches the same minimum)."""
    m, sch = two_site_model(), nexi_scheme()
    x = np.array(SETUP["truth"]["two_site"][0])
    y = signal(m, sch, x)[None]
    far = np.array([0.9, 0.9, 0.9, 190.0])
    if solver == "scipy":
        run = lambda s: multistart_least_squares(m, sch, y, starts=s, n_random=0, max_nfev=2)
    else:
        pytest.importorskip("jax")
        from dmipy_fit.jax.levenberg_marquardt import levenberg_marquardt_fit
        run = lambda s: levenberg_marquardt_fit(m, sch, y, starts=s, n_random=0, iterations=2)
    alone_far, alone_near = run([far]), run([x * 1.01])
    assert alone_near.sum_of_squares[0] < 1e-3 * alone_far.sum_of_squares[0]
    for order in ([far, x * 1.01], [x * 1.01, far]):
        both = run(order)
        np.testing.assert_allclose(both.x, alone_near.x, rtol=1e-12)
