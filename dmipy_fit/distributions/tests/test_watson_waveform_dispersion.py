"""Watson-dispersed cylinder (Gaussian phase) on a trapezoidal OGSE waveform against the DIRECT orientation average.

The oracle is the model's own undispersed signal, ``C4CylinderGaussianPhaseApproximation.__call__`` (the Stepisnik
double integral of the played waveform, no harmonic expansion), averaged over the Watson density by quadrature in the
test. ``SD1WatsonDistributed`` expands the same signal in spherical harmonics, so any difference is the expansion's.

Setup (Drobnjak-type trapezoid train, one block of ``N`` lobes of total duration ``delta`` on each side of the 180,
slew limit 200 T/m/s, a 5 ms gap beyond the block for the refocusing window): cylinder of diameter 5 um,
D = 1.7e-9 m^2/s along and across, Watson kappa = 16 about z, gradient along x.

Oracle. The cylinder's signal depends on the axis ``n`` only through ``s = |n . x|`` (the gradient axis), and
``dOmega = ds dpsi`` (``psi`` the azimuth about x), so
``S = int_{-1}^{1} E(|s|) K(s) ds`` with ``K(s) = (1/Z) int_0^{2 pi} exp(kappa (1 - s^2) sin^2 psi) dpsi``, in closed form
``K(s) = (1/2) ive(0, a/2) exp(-kappa s^2) sqrt(kappa) / dawsn(sqrt(kappa))``, ``a = kappa (1 - s^2)``. ``E(s)`` is the
direct model at Gauss-Legendre nodes ``s_i`` (a fibre along z, gradient ``(sqrt(1 - s^2), 0, s)``). The quadrature
is shown to converge: ``K`` integrates to 1 and the value at ``n`` and ``2 n`` nodes agree.

Tolerance, derived (nothing typed in per case): ``tol = sh_tolerance + quadrature error``. ``sh_tolerance`` is the
bound the model's ``l_max`` rule enforces on the truncation of the harmonic expansion (Cauchy-Schwarz on the orders
above ``l_max``); the quadrature error is the difference of the oracle at ``n`` and ``2 n`` nodes. The exponent's
expansion adds none: it is exactly of order two (see the single-fibre tests), equal to the direct exponent to round-off.
"""
import numpy as np
import pytest
from dmipy_analytic.orientation import watson_sh
from dmipy_replay.sequences import ogse
from scipy.special import dawsn, eval_legendre, ive

from dmipy_fit.core.acquisition_scheme import AcquisitionScheme
from dmipy_fit.distributions.distribute_models import SD1WatsonDistributed, SD2BinghamDistributed
from dmipy_fit.signal_models.cylinder_models import (
    C4CylinderGaussianPhaseApproximation as C4, perpendicular_exponent_tensor)
from dmipy_fit.signal_models.cylinder_models import C1Stick
from dmipy_fit.signal_models.gaussian_models import G2Zeppelin
from dmipy_fit.utils import utils
from dmipy_fit.utils.sh_analytical import (
    MIN_TRUNCATION_TOLERANCE, gaussian_kernel_squared_integral, gaussian_signal_lm, watson_sh_stable,
    watson_truncation_bound)
from dmipy_fit.distributions import distributions

DIAMETER = 5e-6
D = 1.7e-9
KAPPA = 16.0
ODI = 2.0 / np.pi * np.arctan(1.0 / KAPPA)
REFOCUSING_GAP = 5e-3
# the reported cases: (lobes N per block, block duration delta [ms], gradient G [mT/m])
CASES = [(1, 23, 60), (1, 13, 300), (4, 29, 300)]


def _scheme(directions, n_lobes, delta_ms, g_mT):
    delta = delta_ms * 1e-3
    directions = np.atleast_2d(np.asarray(directions, dtype=float))
    m = len(directions)
    seq = ogse(directions, np.full(m, n_lobes / (2.0 * delta)), np.full(m, delta), shape="trapezoid",
               Delta=delta + REFOCUSING_GAP, gradient_strengths=np.full(m, g_mT * 1e-3))
    return AcquisitionScheme(seq, require_b0=False)


def _watson_weight(s, kappa=KAPPA):
    """``K(s)``: the Watson density integrated over the circle ``n . x = s`` (``int_{-1}^{1} K ds = 1``)."""
    a = kappa * (1.0 - s ** 2)
    return 0.5 * ive(0, a / 2.0) * np.exp(-kappa * s ** 2) * np.sqrt(kappa) / dawsn(np.sqrt(kappa))


def _direct_average(case, n_nodes):
    """The direct orientation average of C4 and the quadrature's own normalisation, on ``n_nodes`` nodes in |s|."""
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    s, w = (x + 1.0) / 2.0, w / 2.0
    gradient = np.c_[np.sqrt(1.0 - s ** 2), np.zeros_like(s), s]
    E = C4()(_scheme(gradient, *case), mu=[0.0, 0.0], lambda_par=D, diameter=DIAMETER)
    return 2.0 * np.sum(w * E * _watson_weight(s)), 2.0 * np.sum(w * _watson_weight(s))


def _dispersed(case, **model_kwargs):
    model = SD1WatsonDistributed([C4()], **model_kwargs)
    kw = {name: ([0.0, 0.0] if name.endswith('mu') else ODI if name.endswith('odi')
                 else DIAMETER if 'diameter' in name else D) for name in model.parameter_names}
    return float(model(_scheme([[1.0, 0.0, 0.0]], *case), **kw)[0])


@pytest.fixture(scope='module')
def oracles():
    """case -> (oracle on 2n nodes, quadrature error = |Q(2n) - Q(n)|, normalisation error of Q(2n))."""
    out = {}
    for case in CASES:
        q, norm = _direct_average(case, 24)
        q_half, _ = _direct_average(case, 12)
        out[case] = (q, abs(q - q_half), abs(norm - 1.0))
    return out


def test_oracle_quadrature_converged(oracles):
    """The oracle's own convergence: the Watson weight integrates to one and the average no longer moves."""
    for case, (_, quadrature_error, norm_error) in oracles.items():
        assert norm_error < 1e-10, (case, norm_error)
        assert quadrature_error < 1e-5, (case, quadrature_error)


@pytest.mark.parametrize("case", CASES, ids=lambda c: "N{}_delta{}_G{}".format(*c))
def test_watson_distributed_matches_direct_average(case, oracles):
    """SD1WatsonDistributed(C4) equals the direct orientation average within sh_tolerance + quadrature error."""
    oracle, quadrature_error, norm_error = oracles[case]
    model = SD1WatsonDistributed([C4()])
    tolerance = model.sh_tolerance + quadrature_error + norm_error
    assert abs(_dispersed(case) - oracle) <= tolerance, (
        "dispersed {:.6f} direct {:.6f} tolerance {:.2e}".format(_dispersed(case), oracle, tolerance))


def test_l_max_8_is_refused_at_kappa_16():
    """The order 8 that signal_lm once hard-coded cannot meet the tolerance at kappa = 16: warned, by name, with the bound
    left (an order the user chose is never an exception from inside an evaluation)."""
    with pytest.warns(UserWarning, match=r"l_max=8 was chosen; harmonic order 8 leaves a truncation bound of"):
        _dispersed(CASES[1], l_max=8)
    with pytest.raises(ValueError, match="even"):          # what is still refused, at construction
        SD1WatsonDistributed([C4()], l_max=7)


def test_explicit_l_max_that_meets_the_tolerance_is_accepted(oracles):
    model = SD1WatsonDistributed([C4()])
    oracle, quadrature_error, _ = oracles[CASES[1]]
    assert abs(_dispersed(CASES[1], l_max=24) - oracle) <= model.sh_tolerance + quadrature_error


def test_tolerance_below_the_resolvable_floor_is_refused():
    with pytest.raises(ValueError, match="below"):
        SD1WatsonDistributed([C4()], sh_tolerance=MIN_TRUNCATION_TOLERANCE / 10)
    with pytest.raises(ValueError, match="even"):
        SD1WatsonDistributed([C4()], l_max=7)


def test_unreachable_tolerance_is_refused_not_truncated():
    """Where no order up to the ceiling meets the tolerance (here a ceiling of 8 at kappa = 16) the ceiling's order is taken
    and one warning says what bound is left."""
    model = SD1WatsonDistributed([C4()])
    model._WAVEFORM_L_MAX_CEILING = 8
    kw = {n: ([0.0, 0.0] if n.endswith('mu') else ODI if n.endswith('odi') else DIAMETER if 'diameter' in n else D)
          for n in model.parameter_names}
    with pytest.warns(UserWarning, match="no order up to 8 meets it; harmonic order 8 leaves a truncation bound of"):
        E = model(_scheme([[1.0, 0.0, 0.0]], *CASES[1]), **kw)
    assert np.all(np.isfinite(E))
    with pytest.raises(ValueError, match="below"):         # what is still refused, at construction
        SD1WatsonDistributed([C4()], sh_tolerance=MIN_TRUNCATION_TOLERANCE / 10)


# ----------------------------------------------------------------------------------------------------------
# The l_max rule: the bound holds against the converged value, and it is what picks the order
# ----------------------------------------------------------------------------------------------------------

def _tournier_count(l_max):
    return (l_max + 1) * (l_max + 2) // 2


def _zonal_watson(kappa, l_max):
    """Tournier coefficients of the Watson density about z, by Gauss-Legendre quadrature of the zonal integrals
    (independent of ``watson_sh``, whose upward recurrence loses accuracy at high order and small kappa)."""
    t, wt = np.polynomial.legendre.leggauss(400)
    z_scaled = 4.0 * np.pi * dawsn(np.sqrt(kappa)) / np.sqrt(kappa)          # Z exp(-kappa)
    w = np.zeros(_tournier_count(l_max))
    for l in range(0, l_max + 1, 2):
        start = sum(2 * j + 1 for j in range(0, l, 2))
        w[start + l] = (np.sqrt((2 * l + 1) / (4 * np.pi)) * 2 * np.pi
                        * np.sum(wt * eval_legendre(l, t) * np.exp(kappa * (t ** 2 - 1.0))) / z_scaled)
    return w


@pytest.mark.parametrize("kappa", [1.0, 4.0, 16.0, 32.0])
def test_truncation_bound_holds_against_converged_value(kappa):
    """|S_L - S_converged| <= bound(L) for a strong Gaussian kernel (so, the rule is a bound, not a guess)."""
    M = np.diag([-0.9, 0.3, 0.6])
    pre = np.exp(-0.5)
    L_ref = 36
    E_ref = gaussian_signal_lm(M, pre, l_max=L_ref)
    w_ref = _zonal_watson(kappa, L_ref)
    S_ref = E_ref @ w_ref
    sq = gaussian_kernel_squared_integral(M, pre)
    assert abs(np.sum(E_ref ** 2) - sq) < 1e-10          # Parseval: the total the bound subtracts from
    for L in (4, 8, 12, 16, 20):
        n = _tournier_count(L)
        error = abs(S_ref - E_ref[:n] @ w_ref[:n])
        bound = watson_truncation_bound(E_ref[None, :n], [sq], kappa, L)[0]
        assert error <= bound + 1e-12, (kappa, L, error, bound)


@pytest.mark.parametrize("kappa", [0.3, 1.0, 4.0, 16.0, 32.0])
def test_stable_watson_coefficients_are_accurate_at_every_order(kappa):
    """The zonal ratios against a quadrature of five times the nodes (order 60, where the upward recurrence of
    ``watson_sh`` has lost every digit at small kappa); the integrands are entire, so both are converged."""
    from dmipy_fit.utils.sh_analytical import watson_zonal_ratios_stable
    t, wt = np.polynomial.legendre.leggauss(2000)
    e = np.exp(kappa * (t * t - 1.0))
    expected = np.array([np.sum(wt * eval_legendre(order, t) * e) for order in range(0, 61, 2)]) / np.sum(wt * e)
    np.testing.assert_allclose(watson_zonal_ratios_stable(kappa, 60), expected, rtol=0, atol=5e-11)    # the rounding of a 2000-node sum of order-60 Legendre values is ~1e-11


def test_stable_watson_sh_equals_watson_sh_where_that_is_accurate():
    from dmipy_fit.utils.sh_analytical import watson_sh_stable
    mu = np.array([0.3, -0.4, 0.8])
    np.testing.assert_allclose(watson_sh_stable(mu, 2.5, 8), watson_sh(mu, 2.5, l_max=8), atol=1e-13)


def _observe_orders(monkeypatch):
    """The harmonic orders the model actually expands at: every call that turns a kernel into a dispersed signal."""
    from dmipy_fit.distributions import distribute_models
    orders = []
    real = distribute_models.watson_sh_stable

    def spy(mu, kappa, l_max):
        orders.append(int(l_max))
        return real(mu, kappa, l_max)
    monkeypatch.setattr(distribute_models, 'watson_sh_stable', spy)
    return orders


def _per_row_first_order(scheme, kappa, tolerance):
    """For each measurement, the smallest of 8, 12, ..., 40 whose bound is within ``tolerance`` (none: 0)."""
    c4 = C4()
    sq = c4.signal_squared_integral(scheme, diameter=DIAMETER, lambda_par=D)
    first = np.zeros(scheme.number_of_measurements, dtype=int)
    for L in range(40, 7, -4):
        bound = watson_truncation_bound(c4.signal_lm(scheme, l_max=L, diameter=DIAMETER, lambda_par=D), sq, kappa, L)
        first[bound <= tolerance] = L
    return first


def _multi_scheme():
    """Four measurements: a rest row (no gradient), x, an oblique and a y gradient, at different amplitudes."""
    delta = 13e-3
    directions = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.6, 0.0, 0.8], [0.0, 1.0, 0.0]])
    amplitude = np.array([0.0, 0.3, 0.3, 0.12])
    seq = ogse(directions, np.full(4, 1 / (2.0 * delta)), np.full(4, delta), shape="trapezoid",
               Delta=delta + REFOCUSING_GAP, gradient_strengths=amplitude)
    return AcquisitionScheme(seq, require_b0=False)


def _kw(model, kappa, diameter=DIAMETER, mu=(0.4, 0.3)):
    odi = 2.0 / np.pi * np.arctan(1.0 / kappa)
    return {n: (list(mu) if n.endswith('mu') else odi if n.endswith('odi') else diameter if 'diameter' in n else D)
            for n in model.parameter_names}


@pytest.mark.parametrize("kappa", [4.0, 16.0])
def test_model_expands_at_the_largest_row_requirement(kappa, monkeypatch):
    """Observed, not recomputed: the order the model expands at is the smallest whose bound holds for EVERY row (the
    rows need different orders here, so a bound taken over the wrong rows, or an order stepped past the first
    acceptable one, changes it)."""
    scheme = _multi_scheme()
    model = SD1WatsonDistributed([C4()])
    per_row = _per_row_first_order(scheme, kappa, model.sh_tolerance)
    assert per_row.min() < per_row.max() and per_row.min() > 0, per_row    # the rows disagree: masking would show
    orders = _observe_orders(monkeypatch)
    model(scheme, **_kw(model, kappa))
    assert orders == [per_row.max()]


def test_explicit_order_is_refused_if_any_row_fails_it(monkeypatch):
    scheme = _multi_scheme()
    model = SD1WatsonDistributed([C4()], l_max=8)
    per_row = _per_row_first_order(scheme, KAPPA, model.sh_tolerance)
    assert per_row.min() <= 8 < per_row.max()             # the rest row meets order 8, the others do not
    with pytest.warns(UserWarning, match=r"l_max=8 was chosen; harmonic order 8 leaves a truncation bound of"):
        model(scheme, **_kw(model, KAPPA))
    with pytest.raises(ValueError, match="even"):          # what is still refused, at construction
        SD1WatsonDistributed([C4()], l_max=7)


# ----------------------------------------------------------------------------------------------------------
# an order that passes the check is physical and within tolerance (small kappa, high order)
# ----------------------------------------------------------------------------------------------------------

def _held_tensor_dense(G, dt):
    from dmipy_fit.signal_models.tests.test_c4_waveform_exponent import dense_held_tensor
    return dense_held_tensor(G, dt)


def _sphere_grid(n):
    z, w = np.polynomial.legendre.leggauss(n)
    phi = np.arange(2 * n) * np.pi / n
    x = np.sqrt(1 - z ** 2)[:, None] * np.cos(phi)
    y = np.sqrt(1 - z ** 2)[:, None] * np.sin(phi)
    pts = np.stack((x, y, np.broadcast_to(z[:, None], x.shape)), axis=-1).reshape(-1, 3)
    return pts, np.repeat(w * np.pi / n, 2 * n)


def _brute_force_dispersed(scheme, kappa):
    """Watson average about z of the dense held-bin exponent, by quadrature on the sphere (no harmonics)."""
    G, dt = scheme.waveform_of(0)
    gam = _held_tensor_dense(G, dt)
    B = scheme.btensor()[0]
    u, w = _sphere_grid(96)
    E = np.exp(-np.trace(gam) - np.einsum('ni,ij,nj->n', u, D * B - gam, u))
    W = np.exp(kappa * u[:, 2] ** 2)
    return float((w * W) @ E / (w @ W))


@pytest.mark.parametrize("kappa", [1.0, 4.0])
@pytest.mark.parametrize("l_max", [None, 16, 24, 32, 40, 42])
def test_accepted_order_is_physical_and_within_tolerance(kappa, l_max):
    """A 5 um cylinder, one-lobe 13 ms, 300 mT/m: the converged attenuation at kappa = 1 is 0.18628. With
    ``sh_tolerance=1e-7`` every order that passes the bound must give that within 1e-7, not a value that the included
    coefficients' round-off has made negative (the analytic Watson coefficients gave -0.87 at order 32, -1.1e5 at 40).
    The expected value is a brute-force sphere quadrature of the dense held-bin exponent."""
    scheme = _scheme([[1.0, 0.0, 0.0]], *CASES[1])
    model = SD1WatsonDistributed([C4()], l_max=l_max, sh_tolerance=1e-7)
    got = float(model(scheme, **_kw(model, kappa, mu=(0.0, 0.0)))[0])
    assert 0.0 <= got <= 1.0
    assert abs(got - _brute_force_dispersed(scheme, kappa)) <= model.sh_tolerance


def test_an_unphysical_dispersed_attenuation_is_refused_not_returned(monkeypatch):
    """Where the included coefficients are wrong (here: scaled by 1e6) the check on the result refuses by name."""
    from dmipy_fit.distributions import distribute_models
    real = distribute_models.watson_sh_stable
    monkeypatch.setattr(distribute_models, 'watson_sh_stable', lambda mu, kappa, l_max: 1e6 * real(mu, kappa, l_max))
    model = SD1WatsonDistributed([C4()], l_max=16)
    with pytest.raises(ValueError, match=r"l_max=16 gives an unphysical attenuation"):
        model(_scheme([[1.0, 0.0, 0.0]], *CASES[1]), **_kw(model, 4.0))


# ----------------------------------------------------------------------------------------------------------
# kernels with an order of their own keep it (the call signature that worked before)
# ----------------------------------------------------------------------------------------------------------

def _fixed_order_stick():
    """A stick whose ``signal_lm`` was written for the fixed-order call: explicit compartment keywords, no ``l_max``."""
    stick = C1Stick()
    kernel = C1Stick.signal_lm

    def signal_lm(acquisition_scheme, *, mu, lambda_par):
        return kernel(stick, acquisition_scheme, lambda_par=lambda_par)
    setattr(stick, 'signal_lm', signal_lm)
    return stick


def _bingham_kw(model):
    given = dict(mu=[0., 0.], lambda_par=D, odi=.5, beta_fraction=.2, psi=.1)
    return {name: given[next(k for k in given if name.endswith('_' + k))] for name in model.parameter_names}


def test_bingham_accepts_a_fixed_order_kernel():
    scheme = _scheme([[1.0, 0.0, 0.0]], *CASES[1])
    got = SD2BinghamDistributed([_fixed_order_stick()])
    ref = SD2BinghamDistributed([C1Stick()])
    with pytest.warns(UserWarning, match="'.*' has no truncation bound"):
        value = got(scheme, **_bingham_kw(got))
    assert value.shape == (1,) and 0 < value[0] <= 1
    # the kernel's order 8 against the order the bound asks for: within the truncation of 8 (as the Watson one below)
    np.testing.assert_allclose(value, ref(scheme, **_bingham_kw(ref)), rtol=0, atol=1e-3)


def test_watson_keeps_the_fixed_order_of_a_kernel_that_takes_none():
    """No ``l_max`` argument: the kernel's own order is used, as before; asking for one is refused, by name."""
    scheme = _scheme([[1.0, 0.0, 0.0]], *CASES[1])
    model = SD1WatsonDistributed([_fixed_order_stick()])
    kw = _kw(model, 4.0)
    value = model(scheme, **kw)
    assert value.shape == (1,) and 0 < value[0] <= 1
    ref = SD1WatsonDistributed([C1Stick()], l_max=8, sh_tolerance=1.0)(scheme, **_kw(
        SD1WatsonDistributed([C1Stick()]), 4.0))
    assert abs(value[0] - ref[0]) < 1e-3          # the order-8 expansion at kappa 4, up to the truncation of 8
    with pytest.raises(ValueError, match="l_max=8 was requested"):
        SD1WatsonDistributed([_fixed_order_stick()], l_max=8)(scheme, **kw)


# ----------------------------------------------------------------------------------------------------------
# refusals name the argument
# ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("given", [np.nan, np.inf, -np.inf, 7, -2, 2.5, "8", True])
def test_bad_order_is_refused_by_parameter_name(given):
    with pytest.raises(ValueError, match="l_max"):
        SD1WatsonDistributed([C4()], l_max=given)
    with pytest.raises(ValueError, match="l_max"):
        C4().signal_lm(_scheme([[1.0, 0.0, 0.0]], *CASES[1]), l_max=given, diameter=DIAMETER, lambda_par=D)


@pytest.mark.parametrize("given", [np.nan, -1.0, 0.0])
def test_bad_tolerance_is_refused_by_parameter_name(given):
    with pytest.raises(ValueError, match="sh_tolerance"):
        SD1WatsonDistributed([C4()], sh_tolerance=given)


def test_waveform_kernels_read_the_public_waveform_record_only():
    """``signal_lm`` / ``signal_squared_integral`` need the scheme's waveform, read through ``waveform`` and
    ``waveform_of``; the private shared grid ``_G`` is never probed (reading it builds it)."""
    base = _scheme([[1.0, 0.0, 0.0]], *CASES[1])

    class PublicOnly:
        waveform = object()
        waveform_of = staticmethod(base.waveform_of)
        btensor = staticmethod(base.btensor)

        @property
        def _G(self):
            raise AssertionError("the private grid was read")
    scheme = PublicOnly()
    G2Zeppelin().signal_lm(scheme, lambda_par=D, lambda_perp=0.5 * D)
    G2Zeppelin().signal_squared_integral(scheme, lambda_par=D, lambda_perp=0.5 * D)

    class NoWaveform:
        waveform = None
    with pytest.raises(ValueError, match="signal_lm"):
        G2Zeppelin().signal_lm(NoWaveform(), lambda_par=D, lambda_perp=0.5 * D)


# ----------------------------------------------------------------------------------------------------------
# The expanded exponent against the direct Gaussian phase, for one fibre
# ----------------------------------------------------------------------------------------------------------

def _direct_exponent(scheme, axis):
    mu = [np.arccos(axis[2]), np.arctan2(axis[1], axis[0])]
    return -np.log(C4()(scheme, mu=mu, lambda_par=D, diameter=DIAMETER)[0])


def _expanded_exponent(scheme, axis):
    """-ln E(n) of the kernel signal_lm expands: phi0 + n^T M n (E = pre exp(-n^T M n))."""
    M, pre = C4()._kernel_terms(scheme, diameter=DIAMETER, lambda_par=D)
    return -np.log(pre[0]) + axis @ M[0] @ axis


@pytest.mark.parametrize("angle_deg", [0, 10])
@pytest.mark.parametrize("case", CASES[1:], ids=lambda c: "N{}_delta{}_G{}".format(*c))
def test_expanded_exponent_equals_direct_gaussian_phase_single_fibre(case, angle_deg):
    """One fibre at 0 and 10 degrees out of the plane across the gradient: the expanded exponent is the direct one.

    The tolerance is derived. Across the axis both sides are the same causal recursion over the same modes: they
    differ by float64 round-off, 64 eps times the exponent. Along it the direct model reads the scheme's declared b
    and the expansion the b-tensor integrated from the waveform: the term ``D (n.g)^2 |b - tr B|`` is added."""
    scheme = _scheme([[1.0, 0.0, 0.0]], *case)
    t = np.deg2rad(angle_deg)
    axis = np.array([np.sin(t), 0.0, np.cos(t)])
    direct = _direct_exponent(scheme, axis)
    b_mismatch = abs(float(scheme.bvalues[0]) - float(np.trace(scheme.btensor()[0])))
    tolerance = 64 * np.finfo(float).eps * max(1.0, direct) + D * axis[0] ** 2 * b_mismatch
    assert abs(_expanded_exponent(scheme, axis) - direct) <= tolerance


def test_exponent_is_exactly_order_two_in_the_axis():
    """The cause is not the order: -ln E(n) of the direct signal is affine in n n^T for any axis (order two), so
    l = 0 and 2 carry it exactly and a higher order has nothing to add. Residual of an affine fit over 24 axes."""
    scheme = _scheme([[1.0, 0.0, 0.0]], *CASES[1])
    rng = np.random.default_rng(0)
    axes = rng.normal(size=(24, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    phi = np.array([_direct_exponent(scheme, a) for a in axes])
    design = np.c_[np.ones(len(axes)), axes[:, 0] ** 2, axes[:, 1] ** 2, axes[:, 2] ** 2,
                   axes[:, 0] * axes[:, 1], axes[:, 0] * axes[:, 2], axes[:, 1] * axes[:, 2]]
    coef, *_ = np.linalg.lstsq(design[:, 1:], phi, rcond=None)      # n^T n = 1 absorbs the constant
    assert np.max(np.abs(design[:, 1:] @ coef - phi)) < 64 * np.finfo(float).eps * phi.max()


def test_gamma_lm_has_no_order_to_truncate():
    """gamma_lm(l_max=4) is the same array for any l_max: it holds l = 0 and 2 only, which the exponent needs."""
    scheme = _scheme([[1.0, 0.0, 0.0]], *CASES[1])
    assert np.array_equal(scheme.gamma_lm(l_max=4), scheme.gamma_lm(l_max=12))
    assert scheme.gamma_lm(l_max=4).shape[1] == 6


def test_fast_eigenmode_exponent_is_a_relaxation_limit_not_a_coefficient_error():
    """The exponent the old path expanded, ``C int G^2`` (fast-eigenmode), differs from the direct one by the finite
    relaxation of the cylinder's modes. Expanding the kernel ``2 alpha / (alpha^2 + omega^2) = (2/alpha)(1 - omega^2 /
    alpha^2 + ...)`` the relative difference goes as ``1/alpha^2`` ~ ``1/D^2``: doubling D divides it by 4 (from
    below, with the next order). A coefficient error would not vanish with D. Waveform sampled at 8000 points so the
    sampling step stays well under 1/alpha."""
    from dmipy_analytic.restricted import cylinder
    delta = CASES[1][1] * 1e-3
    seq = ogse(np.array([[1.0, 0.0, 0.0]]), np.array([CASES[1][0] / (2.0 * delta)]), np.array([delta]),
               shape="trapezoid", Delta=delta + REFOCUSING_GAP, gradient_strengths=np.array([CASES[1][2] * 1e-3]),
               n_t=8000)
    G, dt = AcquisitionScheme(seq, require_b0=False).waveform_of(0)
    err = []
    for factor in (1, 2, 4, 8):
        fast = cylinder.geometry_factor(DIAMETER, factor * D) * float(np.sum(G ** 2) * dt)
        exact = float(np.trace(perpendicular_exponent_tensor(G, dt, DIAMETER, factor * D)))
        err.append(abs(fast - exact) / exact)
    ratios = [err[i] / err[i + 1] for i in range(3)]
    assert err[0] > 0.05                                      # the ~7 % of the exponent of the report, and more
    assert all(2.5 < r < 4.5 for r in ratios) and ratios[2] > 3.5, ratios


def test_zeppelin_dispersed_waveform_signal_meets_tolerance():
    """The same rule serves the Gaussian compartments: the dispersed zeppelin against a brute-force quadrature."""
    scheme = _scheme([[1.0, 0.0, 0.0]], *CASES[1])
    model = SD1WatsonDistributed([G2Zeppelin()])
    kw = {n: ([0.0, 0.0] if n.endswith('mu') else ODI if n.endswith('odi') else (D if 'par' in n else 0.4 * D))
          for n in model.parameter_names}
    S = float(model(scheme, **kw)[0])
    B = scheme.btensor()[0]
    x, w = np.polynomial.legendre.leggauss(200)
    ph = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    t, p = np.meshgrid(x, ph, indexing='ij')
    n = np.stack([np.sqrt(1 - t ** 2) * np.cos(p), np.sqrt(1 - t ** 2) * np.sin(p), t], -1)
    nBn = np.einsum('...i,ij,...j', n, B, n)
    E = np.exp(-(0.4 * D * np.trace(B) + (D - 0.4 * D) * nBn))
    W = np.exp(KAPPA * t ** 2)
    ref = np.sum(w[:, None] * W * E) / np.sum(w[:, None] * W * np.ones_like(E))
    assert abs(S - ref) <= model.sh_tolerance


# ------------------------------------------------------------------------------------------------------------
# the physical range of the dispersed attenuation, and the tolerance that defines it
# ------------------------------------------------------------------------------------------------------------

STICK_D = 2.5e-9
STICK_ODI = 0.027
STICK_B = 4.9e9         # 4,900 s/mm^2
STICK_ANGLE = 0.194     # rad between the fibre and the gradient


def _linear_scheme(b_target, delta=0.02):
    """One trapezoid-OGSE row along x, its amplitude set to give ``b_target`` (b scales with G^2)."""
    def build(g):
        seq = ogse(np.array([[1.0, 0.0, 0.0]]), np.array([1.0 / (2.0 * delta)]), np.array([delta]),
                   shape="trapezoid", Delta=delta + REFOCUSING_GAP, gradient_strengths=np.array([g]))
        return AcquisitionScheme(seq, require_b0=False)
    g0 = 0.1
    return build(g0 * np.sqrt(b_target / build(g0).bvalues[0]))


def _stick_dispersed(scheme, angle, odi=STICK_ODI):
    """The Watson-dispersed stick for a fibre ``angle`` away from the gradient (along x)."""
    model = SD1WatsonDistributed([C1Stick()])
    kw = {n: ([np.pi / 2.0 - angle, 0.0] if n.endswith('mu') else odi if n.endswith('odi') else STICK_D)
          for n in model.parameter_names}
    return float(model(scheme, **kw)[0])


def test_dispersed_attenuation_is_inside_the_physical_range():
    """At a high b and a narrow dispersion the stick's signal is of order 1e-6 and the truncated expansion rings below
    zero, by less than ``sh_tolerance``. An attenuation is in [0, 1]: the value is returned clipped into it."""
    scheme = _linear_scheme(STICK_B)
    values = np.array([_stick_dispersed(scheme, a) for a in np.linspace(0.0, 0.5, 51)])
    assert np.all(values >= 0.0) and np.all(values <= 1.0), values.min()
    reported = _stick_dispersed(scheme, STICK_ANGLE)
    assert 0.0 <= reported <= SD1WatsonDistributed([C1Stick()]).sh_tolerance


class _OffsetStick(C1Stick):
    """A stick whose harmonic kernel is wrong by a constant factor, so the expansion leaves [0, 1] by more than the
    tolerance (the bound on the omitted orders alone does not see it)."""
    factor = 1.0

    def signal_lm(self, acquisition_scheme, l_max=8, **kwargs):
        return self.factor * super().signal_lm(acquisition_scheme, l_max=l_max, **kwargs)

    def signal_squared_integral(self, acquisition_scheme, **kwargs):
        return self.factor ** 2 * super().signal_squared_integral(acquisition_scheme, **kwargs)


def test_attenuation_beyond_the_tolerance_is_refused_not_clipped():
    stick = _OffsetStick()
    stick.factor = 3.0
    model = SD1WatsonDistributed([stick])
    kw = {n: ([0.0, 0.0] if n.endswith('mu') else STICK_ODI if n.endswith('odi') else D)
          for n in model.parameter_names}
    with pytest.raises(ValueError, match="unphysical attenuation"):
        model(_linear_scheme(1e9), **kw)


@pytest.mark.parametrize("given", [np.inf, -np.inf])
def test_infinite_tolerance_is_refused_by_parameter_name(given):
    with pytest.raises(ValueError, match="sh_tolerance"):
        SD1WatsonDistributed([C4()], sh_tolerance=given)


# ----------------------------------------------------------------------------------------------------------
# the clip is for the expansion's ringing only: a faulty kernel or an invalid input is refused, by name
# ----------------------------------------------------------------------------------------------------------

def _pgse_row(b):
    return AcquisitionScheme.from_pgse([b], [[1.0, 0.0, 0.0]], delta=0.01, Delta=0.03)


def _gain_stick_model(gain):
    stick = _OffsetStick()
    stick.factor = gain
    return SD1WatsonDistributed([stick])


def _stick_kw(model, lambda_par=STICK_D, angle=0.0):
    return {n: ([np.pi / 2.0 - angle, 0.0] if n.endswith('mu') else STICK_ODI if n.endswith('odi') else lambda_par)
            for n in model.parameter_names}


def test_a_kernel_gain_at_b0_is_refused_not_clipped_to_one():
    """A kernel 1.00005 too large gives 1.00005 at b = 0 (order-8 bound 2e-7): not the ringing the clip is for."""
    model = _gain_stick_model(1.00005)
    with pytest.raises(ValueError, match=r"unphysical attenuation.*b = 0, normalisation"):
        model(_pgse_row(0.0), **_stick_kw(model))


def test_a_kernel_gain_at_a_low_positive_b_is_refused_not_clipped_to_one():
    """The same gain at 0.01 s/mm^2 (raw 1.000027, bound 2e-7) is above what the row's bound explains."""
    model = _gain_stick_model(1.00005)
    with pytest.raises(ValueError, match=r"unphysical attenuation.*physical range"):
        model(_pgse_row(1e4), **_stick_kw(model))


def test_exact_b0_is_normalised_and_returned_unclipped():
    """An exact b = 0 row of the honest stick is 1 within rounding, and is not passed through ``clip``."""
    model = SD1WatsonDistributed([C1Stick()])
    value = float(model(_pgse_row(0.0), **_stick_kw(model))[0])
    assert abs(value - 1.0) < 1e-12


def test_exact_b0_beside_a_positive_row_is_normalised():
    scheme = AcquisitionScheme.from_pgse([0.0, 1e9], [[1.0, 0.0, 0.0]] * 2, delta=0.01, Delta=0.03)
    model = SD1WatsonDistributed([C1Stick()])
    value = model(scheme, **_stick_kw(model))
    assert abs(value[0] - 1.0) < 1e-12 and 0.0 < value[1] < 1.0


@pytest.mark.parametrize("gain", [1.0 + 1e-3, 3.0])
def test_a_gain_far_above_the_row_bound_is_refused_at_a_positive_b(gain):
    model = _gain_stick_model(gain)
    with pytest.raises(ValueError, match="unphysical attenuation"):
        model(_pgse_row(1e4), **_stick_kw(model))


def test_negative_axial_diffusivity_is_refused_by_name_at_the_direct_call():
    scheme = _linear_scheme(STICK_B)
    with pytest.raises(ValueError, match="lambda_par"):
        C1Stick()(scheme, mu=[np.pi / 2.0, 0.0], lambda_par=-1e-14)
    with pytest.raises(ValueError, match="lambda_par"):
        C1Stick().signal_lm(scheme, mu=[np.pi / 2.0, 0.0], lambda_par=-1e-14)


def test_negative_axial_diffusivity_is_not_clipped_to_one_through_the_watson_stick():
    """b = 4,900 s/mm^2 OGSE row, fibre 0.194 rad from x, lambda_par = -1e-14: the raw value is 1.000045 and was clipped
    to 1; the stick now refuses the diffusivity by name."""
    scheme = _linear_scheme(STICK_B)
    model = SD1WatsonDistributed([C1Stick()])
    with pytest.raises(ValueError, match="lambda_par"):
        model(scheme, **_stick_kw(model, lambda_par=-1e-14, angle=STICK_ANGLE))


def test_genuine_ringing_is_clipped_to_zero_within_the_rows_own_bound():
    """The same acquisition with the physical 2.5e-9 m^2/s: at 0.194 rad the order-16 expansion is -5.4e-6, inside its
    own truncation bound (9.5e-5): it is ringing, and the returned value is exactly 0."""
    scheme = _linear_scheme(STICK_B)
    model = SD1WatsonDistributed([C1Stick()])
    kappa = float(np.asarray(distributions.odi2kappa(STICK_ODI)).flat[0])
    kw = _stick_kw(model, angle=STICK_ANGLE)
    params = {'mu': kw[[n for n in kw if n.endswith('mu')][0]], 'lambda_par': STICK_D}
    stick = C1Stick()
    E_lm = stick.signal_lm(scheme, l_max=16, **params)
    raw = float((E_lm @ watson_sh_stable(utils.unitsphere2cart_1d(params['mu']), kappa, 16))[0])
    bound = float(watson_truncation_bound(E_lm, stick.signal_squared_integral(scheme, **params), kappa, 16)[0])
    assert -2e-5 < raw < 0.0 and -raw < bound < 1e-4
    assert float(model(scheme, **kw)[0]) == 0.0


def test_exact_b0_within_rounding_is_returned_as_computed_never_clipped():
    """A gain of 4e-14 (inside the coefficient rounding allowance) is accepted at b = 0 and the value is the computed
    one, above 1: a b = 0 row is checked for normalisation, not clipped."""
    model = _gain_stick_model(1.0 + 4e-14)
    value = float(model(_pgse_row(0.0), **_stick_kw(model))[0])
    assert value > 1.0 and abs(value - 1.0) < 1e-12
