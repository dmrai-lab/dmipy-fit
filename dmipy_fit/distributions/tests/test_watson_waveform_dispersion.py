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
from dmipy_fit.distributions.distribute_models import SD1WatsonDistributed
from dmipy_fit.signal_models.cylinder_models import (
    C4CylinderGaussianPhaseApproximation as C4, perpendicular_exponent_tensor)
from dmipy_fit.signal_models.gaussian_models import G2Zeppelin
from dmipy_fit.utils.sh_analytical import (
    MIN_TRUNCATION_TOLERANCE, gaussian_kernel_squared_integral, gaussian_signal_lm, watson_tail_energy,
    watson_truncation_bound)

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
    """The order 8 that signal_lm once hard-coded cannot meet the tolerance at kappa = 16: refused, by name."""
    with pytest.raises(ValueError, match=r"l_max=8 cannot meet sh_tolerance"):
        _dispersed(CASES[1], l_max=8)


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
    """Where no order up to the ceiling meets the tolerance (here a ceiling of 8 at kappa = 16) the model raises."""
    model = SD1WatsonDistributed([C4()])
    model._WAVEFORM_L_MAX_CEILING = 8
    kw = {n: ([0.0, 0.0] if n.endswith('mu') else ODI if n.endswith('odi') else DIAMETER if 'diameter' in n else D)
          for n in model.parameter_names}
    with pytest.raises(ValueError, match="no l_max up to 8"):
        model(_scheme([[1.0, 0.0, 0.0]], *CASES[1]), **kw)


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


@pytest.mark.parametrize("kappa", [0.3, 1.0, 4.0, 8.0, 16.0, 31.8])
@pytest.mark.parametrize("tolerance", [1e-4, 1e-7])
def test_watson_coefficients_are_accurate_at_the_derived_order(kappa, tolerance):
    """The order the rule reaches (from the Watson side alone, an upper bound on the model's) is one where
    ``watson_sh`` is still accurate: a coefficient error ``e`` moves the signal by at most ``sqrt(4 pi) e`` (``|E| <= 1``,
    Cauchy-Schwarz), so it must stay under the tolerance divided by that."""
    L = next((L for L in range(4, 41, 4) if np.sqrt(4 * np.pi * watson_tail_energy(kappa, L)) <= tolerance), None)
    if L is None:
        pytest.skip("beyond the ceiling of 40: the model refuses it (see the refusal test)")
    got = np.asarray(watson_sh(np.array([0.0, 0.0, 1.0]), kappa, l_max=L))
    assert np.max(np.abs(got - _zonal_watson(kappa, L))) < tolerance / np.sqrt(4 * np.pi)


def test_derived_l_max_at_kappa_16_is_above_8_and_meets_the_tolerance():
    """The rule's order for kappa = 16 at the default tolerance: the smallest of 4, 8, ... whose bound is within it."""
    model = SD1WatsonDistributed([C4()])
    scheme = _scheme([[1.0, 0.0, 0.0]], *CASES[1])
    c4 = C4()
    sq = c4.signal_squared_integral(scheme, diameter=DIAMETER, lambda_par=D)
    bounds = {L: float(np.max(watson_truncation_bound(
        c4.signal_lm(scheme, l_max=L, diameter=DIAMETER, lambda_par=D), sq, KAPPA, L))) for L in range(4, 41, 4)}
    chosen = min(L for L, b in bounds.items() if b <= model.sh_tolerance)
    assert chosen > 8 and bounds[8] > model.sh_tolerance
    assert watson_tail_energy(KAPPA, 8) > watson_tail_energy(KAPPA, chosen)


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
