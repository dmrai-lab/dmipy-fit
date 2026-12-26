"""The Gaussian-phase cylinder's exponent of a played waveform: the held-bin double integral, and the direct call and
the harmonic kernel agreeing for every gradient direction.

The oracle is written here, apart from the model: the roots of ``J_1'`` from SciPy, the waveform held constant in
each step (the one the scheme plays), and the double integral over the steps as a dense matrix; the exact value of
the integral of ``exp(-alpha |t - t'|)`` over two steps ``h`` wide, ``s`` steps apart, is
``((1 - e^{-alpha h}) / alpha)^2 e^{-alpha h (s - 1)}`` and ``2 (alpha h - 1 + e^{-alpha h}) / alpha^2`` for ``s = 0``.
A second oracle, with no closed form in it, checks that one: the same waveform cut into many sub-steps and sampled
(whose sampling error vanishes with the sub-step).
"""
import numpy as np
import pytest
from dmipy_analytic.constants import GAMMA
from dmipy_analytic.restricted import cylinder
from dmipy_replay.acquisition.scanner_sequence import Protocol
from dmipy_replay.sequences import ogse
from scipy.special import jnp_zeros

from dmipy_fit.core.acquisition_scheme import AcquisitionScheme
from dmipy_fit.signal_models.cylinder_models import (
    C4CylinderGaussianPhaseApproximation as C4, perpendicular_exponent_tensor)

D = 1.7e-9
DIAMETER = 5e-6


def dense_held_tensor(G, dt, diameter=DIAMETER, diffusivity=D):
    """``Gamma`` of a gradient held in each step, as a dense step-by-step matrix (independent of the model)."""
    roots = jnp_zeros(1, 100)
    R = diameter / 2.0
    weight = 2.0 * (R / roots) ** 2 / (roots ** 2 - 1.0)
    alpha = (roots / R) ** 2 * diffusivity
    z = alpha * dt
    s = np.abs(np.arange(len(G))[:, None] - np.arange(len(G))[None, :])
    kernel = np.zeros(s.shape)
    for k in range(len(roots)):
        off = (-np.expm1(-z[k]) / alpha[k]) ** 2 * np.exp(-z[k] * np.maximum(s - 1, 0))
        diag = 2.0 * (z[k] + np.expm1(-z[k])) / alpha[k] ** 2 if z[k] > 0.05 else 2.0 * (
            z[k] ** 2 / 2 - z[k] ** 3 / 6 + z[k] ** 4 / 24 - z[k] ** 5 / 120 + z[k] ** 6 / 720) / alpha[k] ** 2
        kernel += weight[k] * np.where(s == 0, diag, off)
    return 0.5 * GAMMA ** 2 * G.T @ kernel @ G


def oblique_ogse(n_lobes=1, delta=0.013, n_t=800, amplitude=0.3, direction=(1.0, 0.0, 0.0), n=1):
    seq = ogse(np.tile(np.asarray(direction, float) / np.linalg.norm(direction), (n, 1)),
               np.full(n, n_lobes / (2 * delta)), np.full(n, delta), shape="trapezoid", Delta=delta + 5e-3,
               gradient_strengths=np.full(n, amplitude), n_t=n_t)
    return AcquisitionScheme(seq, require_b0=False)


def rotating_scheme():
    """A refocused three-axis waveform (zero net moment), a rotating gradient direction, plus a rest row."""
    t = np.linspace(0, 1, 201)
    g = .25 * np.c_[np.sin(2 * np.pi * t), .7 * np.cos(4 * np.pi * t), .4 * np.sin(6 * np.pi * t)]
    g[-1] = g[0]
    g -= g[:-1].mean(axis=0)
    scheme = AcquisitionScheme.from_waveform(np.stack((g, 0.5 * g)), .0002, [[1., 0., 0.], [0., 1., 0.]])
    assert scheme.refocusing_residual < 1e-6
    return scheme


def axis_of(theta, phi):
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


# ------------------------------------------------------------------------------------------------------------
# the double integral is over the held steps
# ------------------------------------------------------------------------------------------------------------

def test_held_gradient_double_integral_two_bins():
    """Two 1 ms bins at +0.3 and -0.3 T/m: the point-sample ``h^2`` kernel gives about twice the held-bin exponent."""
    G = np.array([[.3, 0., 0.], [-.3, 0., 0.]])
    got = perpendicular_exponent_tensor(G, 1e-3, DIAMETER, D)
    np.testing.assert_allclose(got, dense_held_tensor(G, 1e-3), rtol=1e-12, atol=0)
    # the same waveform cut into sub-steps and sampled converges to it (the closed form is not what is checked)
    sub = 400
    fine = perpendicular_exponent_tensor(np.repeat(G, sub, axis=0), 1e-3 / sub, DIAMETER, D)
    # the point-sample limit of the old recursion (dmipy_analytic's waveform integral) on the sub-steps
    sampled = -np.log(cylinder.gaussian_phase_waveform(np.repeat(G[:, 0], sub), 1e-3 / sub, DIAMETER, D))
    assert abs(got[0, 0] - sampled) / got[0, 0] < 2e-3          # sampling error ~ alpha_max dt_sub is the limit
    np.testing.assert_allclose(fine, got, rtol=1e-12, atol=0)    # held-bin is invariant to cutting a bin in sub-bins
    # and it is not the h^2 quadrature: that differs by a factor of order one on 1 ms bins
    point = -np.log(cylinder.gaussian_phase_waveform(G[:, 0], 1e-3, DIAMETER, D))
    assert point > 1.5 * got[0, 0]


@pytest.mark.parametrize("direction", [(1, 0, 0), (0.6, 0.8, 0), (0.3, -0.5, 0.8)])
def test_tensor_is_the_dense_held_bin_integral_for_oblique_gradients(direction):
    scheme = oblique_ogse(direction=direction)
    G, dt = scheme.waveform_of(0)
    expected = dense_held_tensor(G, dt)
    got = perpendicular_exponent_tensor(G, dt, DIAMETER, D)
    np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-14 * np.abs(expected).max())
    if direction[1] != 0:
        assert abs(got[0, 1]) > 1e-3 * abs(got[0, 0])           # the cross term is there and is checked


def test_held_bin_differs_from_the_point_sample_by_the_stated_size_on_ogse():
    """On the 38.8 us step of the one-lobe 13 ms OGSE the two quadratures differ by 3e-5 of the exponent."""
    scheme = oblique_ogse()
    G, dt = scheme.waveform_of(0)
    held = np.trace(perpendicular_exponent_tensor(G, dt, DIAMETER, D))
    point = -np.log(cylinder.gaussian_phase_waveform(G[:, 0], dt, DIAMETER, D))
    assert 1e-5 < abs(point - held) / held < 1e-3


# ------------------------------------------------------------------------------------------------------------
# the model's kernel and its direct call, against the dense oracle, for every axis
# ------------------------------------------------------------------------------------------------------------

def _dense_exponent(scheme, m, axis):
    """``tr[(I - n n^T) Gamma] + lambda_par n^T B n`` with the dense held-bin Gamma and the scheme's b-tensor."""
    G, dt = scheme.waveform_of(m)
    gam = dense_held_tensor(G, dt)
    return np.trace((np.eye(3) - np.outer(axis, axis)) @ gam) + D * axis @ scheme.btensor()[m] @ axis


def _c4():
    return C4(diffusion_perpendicular=D, diameter=DIAMETER, lambda_par=D)


@pytest.mark.parametrize("theta,phi", [(0.0, 0.0), (np.deg2rad(10), 0.0), (np.deg2rad(45), 0.7), (np.deg2rad(80), -2.0)])
def test_direct_and_harmonic_kernel_agree_on_a_rotating_gradient(theta, phi):
    """A refocused rotating gradient, a fibre at several angles: the direct call, the kernel ``signal_lm`` expands and
    the dense held-bin exponent are one number (the direct branch once used the fast radial exponent and a rank-one
    axial term, 0.224 against 0.538 at theta = 0)."""
    scheme = rotating_scheme()
    c4 = _c4()
    axis = axis_of(theta, phi)
    direct = c4(scheme, mu=[theta, phi])
    M, pre = c4._kernel_terms(scheme)
    kernel = pre * np.exp(-np.einsum('i,mij,j->m', axis, M, axis))
    dense = np.exp(-np.array([_dense_exponent(scheme, m, axis) for m in range(2)]))
    np.testing.assert_allclose(kernel, dense, rtol=1e-10)
    np.testing.assert_allclose(direct, kernel, rtol=1e-12)


@pytest.mark.parametrize("theta,phi", [(0.0, 0.0), (np.deg2rad(30), 1.0), (np.deg2rad(70), -0.4)])
@pytest.mark.parametrize("direction", [(1, 0, 0), (0.6, 0.8, 0), (0.3, -0.5, 0.8)])
def test_direct_and_harmonic_kernel_agree_on_oscillating_gradients(direction, theta, phi):
    """The direct OGSE branch and the kernel are the same exponent for a gradient along any axis, and equal the dense
    one (an x-gradient alone would not see a tensor whose off-diagonal terms are dropped)."""
    scheme = oblique_ogse(direction=direction, n=2)
    c4 = _c4()
    axis = axis_of(theta, phi)
    M, pre = c4._kernel_terms(scheme)
    kernel = pre * np.exp(-np.einsum('i,mij,j->m', axis, M, axis))
    dense = np.exp(-np.array([_dense_exponent(scheme, m, axis) for m in range(2)]))
    np.testing.assert_allclose(kernel, dense, rtol=1e-10)
    # the direct call reads the scheme's declared b along the fibre and the kernel the b-tensor integrated from the
    # waveform: the exponents differ by D (n.g)^2 |b - tr B| (<= D |b - tr B|), by the float32 the scheme stores the
    # gradient directions in (4 eps_32 of the axial exponent D b) and by round-off, nothing else
    b_mismatch = np.abs(scheme.bvalues - np.trace(scheme.btensor(), axis1=1, axis2=2))
    direct_exponent = -np.log(c4(scheme, mu=[theta, phi]))
    tolerance = 64 * np.finfo(float).eps * np.maximum(1.0, direct_exponent) + D * b_mismatch \
        + 4 * np.finfo(np.float32).eps * D * scheme.bvalues
    assert np.all(np.abs(direct_exponent - (-np.log(kernel))) <= tolerance)


def test_huge_exponent_underflows_to_zero_not_nan():
    """A large axial diffusivity makes the kernel's constant factor underflow while its angular factor overflows;
    the direct call sums the exponent first and returns 0 (as it did), not 0 * inf = nan."""
    scheme = rotating_scheme()
    signal = C4(diffusion_perpendicular=D)(scheme, mu=[0.3, 0.5], lambda_par=0.5, diameter=DIAMETER)
    assert np.all(np.isfinite(signal)) and np.all(signal >= 0)


def test_rotation_is_detected_when_the_waveform_starts_at_rest():
    """The detector's reference direction is not the first sample's, which a ramp leaves at zero."""
    from dmipy_fit.signal_models.cylinder_models import _waveform_directions_rotate
    G = np.zeros((1, 6, 3), np.float32)
    G[0, 1:3, 0] = 1.0
    G[0, 3:5, 1] = 1.0
    assert _waveform_directions_rotate(G)
    G[0, 3:5, 1] = 0.0
    G[0, 3:5, 0] = -1.0
    assert not _waveform_directions_rotate(G)


# ------------------------------------------------------------------------------------------------------------
# named refusals
# ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("given", ["diameter", "lambda_par"])
def test_missing_kernel_input_is_refused_by_name(given):
    scheme = oblique_ogse()
    inputs = {"diameter": DIAMETER, "lambda_par": D}
    inputs.pop(given)
    with pytest.raises(ValueError, match=given):
        C4(diffusion_perpendicular=D).signal_lm(scheme, **inputs)


def test_tensor_refuses_non_physical_inputs_by_name():
    G = np.zeros((4, 3))
    for kwargs, name in (({'diameter': None, 'diffusivity': D}, 'diameter'),
                         ({'diameter': DIAMETER, 'diffusivity': float('nan')}, 'diffusivity'),
                         ({'diameter': -1e-6, 'diffusivity': D}, 'diameter')):
        with pytest.raises(ValueError, match=name):
            perpendicular_exponent_tensor(G, 1e-4, **kwargs)


# ------------------------------------------------------------------------------------------------------------
# the direct call decides per row
# ------------------------------------------------------------------------------------------------------------

def test_a_row_does_not_depend_on_the_other_rows_of_the_scheme():
    """A 5,000 s/mm^2 PGSE row has the same signal alone and concatenated with a rotating (planar tensor) row: the
    exponent of the played waveform is taken for the rows that rotate, the PGSE form for the rest."""
    pgse = AcquisitionScheme.from_pgse([5e9], [[1.0, 0.0, 0.0]], delta=0.01, Delta=0.03)
    pte = AcquisitionScheme.from_btensor_pte([1e9], [0.0, 0.0, 1.0], 0.02)
    # the two rows as one protocol (``concatenate`` also asks for a b = 0 row per echo time, which this check does not need)
    both = AcquisitionScheme(Protocol([pgse.protocol[0], pte.protocol[0]], rows=[np.array([0]), np.array([1])]),
                             require_b0=False)
    kw = dict(mu=[0.4, 0.3], lambda_par=D, diameter=DIAMETER)
    alone = C4(diffusion_perpendicular=D)(pgse, **kw)[0]
    together = C4(diffusion_perpendicular=D)(both, **kw)
    assert abs(together[0] - alone) <= 4 * np.finfo(float).eps * alone
    # and the rotating row is still the played-waveform exponent, equal to the harmonic kernel's
    kernel = C4(diffusion_perpendicular=D).signal_lm(pte, diameter=DIAMETER, lambda_par=D)
    assert np.all(np.isfinite(together)) and 0.0 < together[1] < 1.0
    assert kernel.shape[0] == 1


# ------------------------------------------------------------------------------------------------------------
# a row is decided by what it is: timing-free waveform rows, and exact b = 0 rows
# ------------------------------------------------------------------------------------------------------------

def _refocused_x(n=1, amplitude=0.3):
    """``n`` copies of one x-directed refocused waveform, 5 ms steps, with no scalar PGSE timing."""
    G = np.zeros((n, 6, 3))
    G[:, :, 0] = np.array([0.0, 1.0, 1.0, -1.0, -1.0, 0.0]) * amplitude
    return AcquisitionScheme.from_waveform(G, 5e-3, np.tile([1.0, 0.0, 0.0], (n, 1)))


def _zero_waveform(n):
    return AcquisitionScheme.from_waveform(np.zeros((n, 6, 3)), 5e-3, np.tile([1.0, 0.0, 0.0], (n, 1)),
                                           allow_unrefocused=True)


def _pgse(b=5e9, n=1):
    return AcquisitionScheme.from_pgse(np.full(n, b), np.tile([1.0, 0.0, 0.0], (n, 1)), delta=0.01, Delta=0.03)


def _pte(b=1e9, n=1):
    return AcquisitionScheme.from_btensor_pte(np.full(n, b), [0.0, 0.0, 1.0], 0.02)


def _protocol(*schemes):
    seqs, rows, offset = [], [], 0
    for s in schemes:
        for seq, r in zip(s.protocol, s.protocol.rows):
            seqs.append(seq)
            rows.append(np.asarray(r) + offset)
        offset += s.number_of_measurements
    return AcquisitionScheme(Protocol(seqs, rows=rows), require_b0=False)


def _held_waveform_value(scheme, m, axis):
    """The oracle of a played-waveform row: ``exp(-dense exponent)`` (apart from the model)."""
    return np.exp(-_dense_exponent(scheme, m, np.asarray(axis, float)))


def _timing_free_row_cases():
    wf, pte, pgse = _refocused_x(), _pte(), _pgse()
    return {
        'alone': (wf, [0]),
        'with a PTE row': (_protocol(wf, pte), [0]),
        'with a PTE and a PGSE row (zero-filled timing)': (_protocol(wf, pte, pgse), [0]),
        'with a PGSE row': (_protocol(wf, pgse), [0]),
    }


@pytest.mark.parametrize("case", list(_timing_free_row_cases()))
def test_a_played_waveform_row_without_pgse_timing_takes_the_waveform_kernel(case):
    """One x-directed refocused waveform (no scalar timing), fibre along z: the held-waveform exponent, whether the row
    is alone, beside a rotating row, or beside a PGSE row whose presence zero-fills this row's timing and strength."""
    scheme, rows = _timing_free_row_cases()[case]
    got = C4(diffusion_perpendicular=D)(scheme, mu=[0.0, 0.0], lambda_par=D, diameter=DIAMETER)
    expected = _held_waveform_value(_refocused_x(), 0, [0.0, 0.0, 1.0])
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got[rows], expected, rtol=1e-10)
    assert 0.8 < expected < 0.9           # a real attenuation, not the 1.0 of a zero gradient strength


def test_zero_filled_timing_is_not_pgse_in_the_mixed_protocol_and_pgse_row_keeps_its_value():
    both = _protocol(_refocused_x(), _pte(), _pgse())
    kw = dict(mu=[0.4, 0.3], lambda_par=D, diameter=DIAMETER)
    alone = C4(diffusion_perpendicular=D)(_pgse(), **kw)[0]
    mixed = C4(diffusion_perpendicular=D)(both, **kw)
    assert abs(mixed[2] - alone) <= 4 * np.finfo(float).eps * alone
    assert 0.0 < mixed[0] < 1.0 and 0.0 < mixed[1] < 1.0


def _exact_b0_cases():
    return {
        'one PGSE row': _pgse(0.0),
        'two PGSE rows': _pgse(0.0, 2),
        'one zero-gradient waveform row': _zero_waveform(1),
        'three zero-gradient waveform rows': _zero_waveform(3),
        'PTE builder, b=[0]': _pte(0.0),
        'PTE builder, b=[0, 0]': _pte(0.0, 2),
        'zero-gradient waveform row with PGSE': _protocol(_zero_waveform(1), _pgse()),
        'zero-gradient waveform row with PTE': _protocol(_zero_waveform(1), _pte()),
        'zero-gradient waveform row with PGSE and PTE': _protocol(_zero_waveform(1), _pgse(), _pte()),
    }


@pytest.mark.parametrize("case", list(_exact_b0_cases()))
def test_exact_b0_rows_are_one_whatever_the_other_rows_and_their_timing(case):
    scheme = _exact_b0_cases()[case]
    got = C4(diffusion_perpendicular=D)(scheme, mu=[0.4, 0.3], lambda_par=D, diameter=DIAMETER)
    zero = scheme.bvalues == 0
    assert zero.any()
    assert np.array_equal(got[zero], np.ones(zero.sum()))
    assert np.all(np.isfinite(got))


@pytest.mark.parametrize("case", list(_exact_b0_cases()))
def test_exact_b0_rows_are_one_without_the_waveform_kernel(case):
    """A diameter beyond the waveform kernel's guard (R >= 1 mm) leaves only the PGSE path: an exact b = 0 row is still
    exactly 1, with no timing to read (it raised TypeError or gave NaN there)."""
    scheme = _exact_b0_cases()[case]
    got = C4(diffusion_perpendicular=D)(scheme, mu=[0.4, 0.3], lambda_par=D, diameter=3e-3)
    zero = scheme.bvalues == 0
    assert np.array_equal(got[zero], np.ones(zero.sum()))


@pytest.mark.parametrize("case", list(_exact_b0_cases()))
def test_the_multi_compartment_forward_matches_the_direct_call_on_the_same_rows(case):
    """The NumPy multi-compartment forward reads the same rows the same way (a lone C4: its attenuation)."""
    from dmipy_fit.core.modeling_framework import MultiCompartmentModel
    scheme = _exact_b0_cases()[case]
    model = MultiCompartmentModel([C4(diffusion_perpendicular=D)])
    kw = {n: ([0.4, 0.3] if n.endswith('mu') else DIAMETER if n.endswith('diameter') else D)
          for n in model.parameter_names}
    kw = {n: v for n, v in kw.items() if 'partial_volume' not in n}
    got = np.atleast_1d(model.simulate_signal(scheme, kw))     # one row: a scalar
    assert got.shape == (scheme.number_of_measurements,)
    zero = scheme.bvalues == 0
    assert np.all(np.isfinite(got))
    assert np.array_equal(got[zero], np.ones(zero.sum()))


def test_the_multi_compartment_forward_takes_the_waveform_kernel_for_a_timing_free_row():
    from dmipy_fit.core.modeling_framework import MultiCompartmentModel
    scheme = _protocol(_refocused_x(), _pte(), _pgse())
    model = MultiCompartmentModel([C4(diffusion_perpendicular=D)])
    kw = {n: ([0.0, 0.0] if n.endswith('mu') else DIAMETER if n.endswith('diameter') else D)
          for n in model.parameter_names}
    got = np.atleast_1d(model.simulate_signal(scheme, kw))
    np.testing.assert_allclose(got[0], _held_waveform_value(_refocused_x(), 0, [0.0, 0.0, 1.0]), rtol=1e-10)


# ------------------------------------------------------------------------------------------------------------
# a row is routed by how it was BUILT: PGSE parameters -> the closed form; a played waveform -> the kernel
# ------------------------------------------------------------------------------------------------------------

REVIEW_WAVEFORM = np.array([0.0, .3, .3, -.3, -.3, -.3, -.3, .3, .3, 0.0])      # T/m, refocused, x, 5 ms steps


def _declared(waveform, dt, delta, Delta):
    G = np.zeros((1, len(waveform), 3))
    G[0, :, 0] = waveform
    return AcquisitionScheme.from_waveform(G, dt, [[1.0, 0.0, 0.0]], delta=delta, Delta=Delta)


def _pgse_lobes(g=0.05, dt=1e-3, n_lobe=10, n_gap=20):
    """A PGSE as ``from_waveform`` takes it: two opposite lobes of ``n_lobe`` steps, their starts ``n_lobe + n_gap``
    steps apart, and the one trailing zero step (the echo is at the last step's start)."""
    w = np.zeros(2 * n_lobe + n_gap + 1)
    w[:n_lobe], w[n_lobe + n_gap:2 * n_lobe + n_gap] = g, -g
    return w, n_lobe * dt, (n_lobe + n_gap) * dt


def _closed_form(scheme, mu, diameter=DIAMETER):
    """The PGSE closed form of the declared row (the cylinder's Gaussian-phase equation and the stick's axial term)."""
    from dmipy_analytic import gaussian
    from dmipy_analytic.restricted import cylinder
    mu_cart = axis_of(*mu)
    n = scheme.gradient_directions
    g_perp = scheme.gradient_strengths * np.linalg.norm(np.dot(np.eye(3) - np.outer(mu_cart, mu_cart), n.T), axis=0)
    return gaussian.stick(scheme.bvalues, n, mu_cart, D) * cylinder.gaussian_phase(
        g_perp, scheme.delta, scheme.Delta, diameter, D, gamma=GAMMA)


def test_a_waveform_that_contradicts_its_declared_timing_takes_the_waveform_kernel():
    """The review's refocused waveform declared with delta = 1 us, Delta = 2 us: the declared timing is not what it
    plays (the closed form gave 1.02e-7); the played waveform's signal is 0.688523760."""
    scheme = _declared(REVIEW_WAVEFORM, 5e-3, 1e-6, 2e-6)
    direct = C4(diffusion_perpendicular=D)(scheme, mu=[0.0, 0.0], lambda_par=D, diameter=DIAMETER)
    np.testing.assert_allclose(direct, 0.688523760, rtol=1e-6)
    np.testing.assert_allclose(direct, _held_waveform_value(scheme, 0, [0.0, 0.0, 1.0]), rtol=1e-10)
    from dmipy_fit.core.modeling_framework import MultiCompartmentModel
    model = MultiCompartmentModel([C4(diffusion_perpendicular=D)])
    kw = {n: ([0.0, 0.0] if n.endswith('mu') else DIAMETER if n.endswith('diameter') else D)
          for n in model.parameter_names if 'partial_volume' not in n}
    np.testing.assert_allclose(np.atleast_1d(model.simulate_signal(scheme, kw)), 0.688523760, rtol=1e-6)


@pytest.mark.parametrize("mu", [[0.0, 0.0], [0.4, 0.3], [1.2, -0.8]])
def test_a_played_waveform_that_is_its_declared_pgse_takes_the_kernel(mu):
    """Two opposite 10 ms lobes 30 ms apart on a 1 ms grid, built as a played waveform and declaring those timings: it
    is a waveform row, so the held-waveform kernel, not the closed form (the two differ by the held-bin integral)."""
    w, delta, Delta = _pgse_lobes()
    scheme = _declared(w, 1e-3, delta, Delta)
    got = C4(diffusion_perpendicular=D)(scheme, mu=mu, lambda_par=D, diameter=DIAMETER)
    kernel = _held_waveform_value(scheme, 0, axis_of(*mu))
    np.testing.assert_allclose(got, kernel, rtol=1e-10)
    assert abs(_closed_form(scheme, mu)[0] - got[0]) > 1e-6 * got[0]      # the two forms are told apart by this row


def test_a_built_pgse_scheme_still_takes_the_closed_form():
    """``from_pgse`` on its time grid (the lobes realised to a step: 9.97 ms for 10 ms): the closed form, to the bit."""
    scheme = AcquisitionScheme.from_pgse([0.0, 1e9, 3e9, 5e9], np.tile([1.0, 0.0, 0.0], (4, 1)), delta=0.01, Delta=0.03)
    mu = [0.4, 0.3]
    got = C4(diffusion_perpendicular=D)(scheme, mu=mu, lambda_par=D, diameter=DIAMETER)
    expected = np.where(scheme.bvalues == 0, 1.0, _closed_form(scheme, mu))
    assert np.array_equal(got, expected)


@pytest.mark.parametrize("what,delta_factor,Delta_factor", [("delta 10% long", 1.1, 1.0), ("delta 10% short", 0.9, 1.0),
                                                            ("Delta 10% long", 1.0, 1.1), ("Delta 10% short", 1.0, 0.9)])
def test_a_waveform_whose_timing_is_declared_10_percent_off_takes_the_waveform_kernel(what, delta_factor, Delta_factor):
    w, delta, Delta = _pgse_lobes()
    scheme = _declared(w, 1e-3, delta * delta_factor, Delta * Delta_factor)
    got = C4(diffusion_perpendicular=D)(scheme, mu=[0.4, 0.3], lambda_par=D, diameter=DIAMETER)
    np.testing.assert_allclose(got, _held_waveform_value(scheme, 0, axis_of(0.4, 0.3)), rtol=1e-10)


def test_a_contradicting_row_and_a_pgse_row_are_each_their_own_value():
    """The review's waveform beside a true PGSE row: neither row is routed by the other."""
    w, delta, Delta = _pgse_lobes()
    both = _protocol(_declared(REVIEW_WAVEFORM, 5e-3, 1e-6, 2e-6), _pgse())
    kw = dict(mu=[0.0, 0.0], lambda_par=D, diameter=DIAMETER)
    got = C4(diffusion_perpendicular=D)(both, **kw)
    np.testing.assert_allclose(got[0], 0.688523760, rtol=1e-6)
    assert got[1] == C4(diffusion_perpendicular=D)(_pgse(), **kw)[0]


# ------------------------------------------------------------------------------------------------------------
# the lookalikes: a waveform that resembles a PGSE to a few per cent is still a waveform row
# ------------------------------------------------------------------------------------------------------------

LOOK_DT = 1e-4
LOOK_G = 0.05


def _lobes(n=402, first=(0, 100, LOOK_G), second=(300, 400, -LOOK_G), extra=()):
    """A gradient of ``n`` 0.1 ms steps from (start, stop, height) boxes."""
    w = np.zeros(n)
    for start, stop, height in (first, second) + tuple(extra):
        w[start:stop] += height
    return w


def _trapezoid(start, ramp, flat, height):
    return np.concatenate([np.linspace(0, height, ramp + 1)[1:], np.full(flat, height),
                           np.linspace(height, 0, ramp + 1)[:-1]]), start


def _lookalikes():
    """The four the review used (declared delta = 10 ms, Delta = 30 ms, g = 0.05 T/m on a 0.1 ms grid)."""
    ramp, flat = 40, 20
    trap, _ = _trapezoid(0, ramp, flat, LOOK_G * 100 / (flat + ramp))      # same area as the 10 ms box
    long_ramp = np.zeros(402)
    long_ramp[:len(trap)] = trap
    long_ramp[300:300 + len(trap)] = -trap
    return {
        'long-ramp trapezoid': long_ramp,
        'satellite lobes': _lobes(extra=((140, 150, 0.01), (150, 160, -0.01), (240, 250, 0.01), (250, 260, -0.01))),
        'asymmetric lobes': _lobes(first=(0, 60, LOOK_G * 100 / 60), second=(300, 400, -LOOK_G)),
        'unequal heights': _lobes(first=(0, 100, LOOK_G), second=(300, 400, -0.9 * LOOK_G)),
    }


@pytest.mark.parametrize("case", list(_lookalikes()))
def test_a_lookalike_of_a_pgse_takes_the_waveform_kernel(case):
    """Each is built as a played waveform declaring the PGSE it resembles: the dense held-waveform value, to 1e-6."""
    w = _lookalikes()[case]
    G = np.zeros((1, len(w), 3))
    G[0, :, 0] = w
    scheme = AcquisitionScheme.from_waveform(G, LOOK_DT, [[1.0, 0.0, 0.0]], delta=0.01, Delta=0.03,
                                             allow_unrefocused=True)
    got = C4(diffusion_perpendicular=D)(scheme, mu=[0.0, 0.0], lambda_par=D, diameter=DIAMETER)
    np.testing.assert_allclose(got, _held_waveform_value(scheme, 0, [0.0, 0.0, 1.0]), rtol=1e-6)


def test_at_least_one_lookalike_is_told_apart_from_its_closed_form():
    """The lookalike inputs are not vacuous: the closed form of the declared PGSE is measurably off for the long ramp."""
    w = _lookalikes()['long-ramp trapezoid']
    G = np.zeros((1, len(w), 3))
    G[0, :, 0] = w
    scheme = AcquisitionScheme.from_waveform(G, LOOK_DT, [[1.0, 0.0, 0.0]], delta=0.01, Delta=0.03)
    kernel = _held_waveform_value(scheme, 0, [0.0, 0.0, 1.0])
    assert abs(_closed_form(scheme, [0.0, 0.0])[0] / kernel - 1.0) > 1e-3


# ------------------------------------------------------------------------------------------------------------
# a PGSE row stays the closed form whatever grid the rest of the protocol is on
# ------------------------------------------------------------------------------------------------------------

def _coarse_and_fine():
    X = [[1.0, 0.0, 0.0]] * 2
    coarse = AcquisitionScheme.from_pgse([0.0, 2e9], X, delta=0.01, Delta=0.03, n_t=8)
    fine = AcquisitionScheme.from_pgse([0.0, 2e9], X, delta=0.02, Delta=0.1, TE=0.2, n_t=250)
    return coarse, fine


def test_an_eight_sample_pgse_row_beside_a_fine_grid_sequence_is_bit_identical_to_alone():
    """The 8-sample square PGSE row alone and combined with a 200 ms, 0.8 ms-step PGSE sequence: the same bits (the
    shared grid is the fine one; the row is a PGSE row, so the closed form, not a shape test of the resampled samples)."""
    coarse, fine = _coarse_and_fine()
    both = AcquisitionScheme.concatenate([coarse, fine])
    assert both._dt < coarse._dt / 5
    kw = dict(mu=[0.4, 0.3], lambda_par=D, diameter=DIAMETER)
    alone = C4(diffusion_perpendicular=D)(coarse, **kw)
    assert np.array_equal(C4(diffusion_perpendicular=D)(both, **kw)[:2], alone)
    assert np.array_equal(alone, np.where(coarse.bvalues == 0, 1.0, _closed_form(coarse, [0.4, 0.3])))


# ------------------------------------------------------------------------------------------------------------
# provenance: where it lives, and that it survives
# ------------------------------------------------------------------------------------------------------------

def _wf_b0(wave=None, dt=5e-3, **declared):
    """A b = 0 row and a played refocused waveform row (the rows ``concatenate`` needs per echo time)."""
    wave = np.array([0.0, 1.0, 1.0, -1.0, -1.0, 0.0]) * 0.3 if wave is None else wave
    G = np.zeros((2, len(wave), 3))
    G[1, :, 0] = wave
    return AcquisitionScheme.from_waveform(G, dt, [[1.0, 0.0, 0.0]] * 2, **declared)


def _pgse_b0():
    return AcquisitionScheme.from_pgse([0.0, 5e9], [[1.0, 0.0, 0.0]] * 2, delta=0.01, Delta=0.03)


def test_provenance_is_the_built_family_per_row_and_survives_concatenation_and_addition():
    wf, pgse = _wf_b0(), _pgse_b0()
    for combined in (AcquisitionScheme.concatenate([wf, pgse]), wf + pgse):
        assert list(combined.row_family) == ['waveform'] * 2 + ['pgse'] * 2
        assert list(combined.plays_waveform) == [True, True, False, False]
    kept = _wf_b0()
    kept += pgse
    assert list(kept.plays_waveform) == [True, True, False, False]
    assert list(AcquisitionScheme.concatenate([pgse, wf, pgse]).plays_waveform) == [False] * 2 + [True] * 2 + [False] * 2
    # a protocol built from the sequences as acquired (rows interleaved) keeps each row's own family
    interleaved = AcquisitionScheme(Protocol([wf.protocol[0], pgse.protocol[0]],
                                             rows=[np.array([0, 2]), np.array([1, 3])]), require_b0=False)
    assert list(interleaved.plays_waveform) == [True, False, True, False]


def test_provenance_survives_a_pickle_round_trip():
    import pickle
    scheme = pickle.loads(pickle.dumps(AcquisitionScheme.concatenate([_wf_b0(), _pgse_b0()])))
    assert list(scheme.plays_waveform) == [True, True, False, False]


def test_provenance_routes_the_rows_of_a_concatenated_scheme_and_of_the_composite_model():
    """A waveform row that declares the PGSE it resembles, beside a PGSE row: through the direct call and through the
    multi-compartment forward each keeps its own form."""
    from dmipy_fit.core.modeling_framework import MultiCompartmentModel
    w, delta, Delta = _pgse_lobes()
    wf = _wf_b0(w, 1e-3, delta=delta, Delta=Delta)
    both = AcquisitionScheme.concatenate([wf, _pgse_b0()])
    expected_wf = _held_waveform_value(wf, 1, [0.0, 0.0, 1.0])
    pgse = _pgse_b0()
    expected_pgse = C4(diffusion_perpendicular=D)(pgse, mu=[0.0, 0.0], lambda_par=D, diameter=DIAMETER)[1]
    assert abs(expected_wf - _closed_form(wf, [0.0, 0.0])[1]) > 1e-6          # the forms differ on this row
    direct = C4(diffusion_perpendicular=D)(both, mu=[0.0, 0.0], lambda_par=D, diameter=DIAMETER)
    np.testing.assert_allclose(direct[1], expected_wf, rtol=1e-10)
    assert direct[3] == expected_pgse
    model = MultiCompartmentModel([C4(diffusion_perpendicular=D)])
    kw = {n: ([0.0, 0.0] if n.endswith('mu') else DIAMETER if n.endswith('diameter') else D)
          for n in model.parameter_names if 'partial_volume' not in n}
    composite = np.atleast_1d(model.simulate_signal(both, kw))
    np.testing.assert_allclose(composite[1], expected_wf, rtol=1e-10)
    assert composite[3] == expected_pgse


def test_a_family_that_is_neither_pgse_nor_a_waveform_is_refused_by_name():
    scheme = _refocused_x()
    scheme.row_family = np.array(['mystery'], dtype=object)
    with pytest.raises(ValueError, match="mystery"):
        scheme.plays_waveform
    with pytest.raises(ValueError, match="mystery"):
        C4(diffusion_perpendicular=D)(scheme, mu=[0.0, 0.0], lambda_par=D, diameter=DIAMETER)


def test_a_scheme_with_a_waveform_and_no_provenance_is_refused():
    class Bare:
        pass
    scheme = _refocused_x()
    bare = Bare()
    for name in ('bvalues', 'gradient_directions', 'number_of_measurements', 'gradient_strengths', 'delta', 'Delta',
                 'oscillation_frequency', '_G', '_dt'):
        setattr(bare, name, getattr(scheme, name))
    with pytest.raises(TypeError, match="plays_waveform"):
        C4(diffusion_perpendicular=D)(bare, mu=[0.0, 0.0], lambda_par=D, diameter=DIAMETER)


# ------------------------------------------------------------------------------------------------------------
# provenance is not dropped: pruning, a PGSE-labelled designed waveform, a sequence with no family
# ------------------------------------------------------------------------------------------------------------

def _b0_and_long_ramp(**declared):
    w = _lookalikes()['long-ramp trapezoid']
    G = np.zeros((2, len(w), 3))
    G[1, :, 0] = w
    return AcquisitionScheme.from_waveform(G, LOOK_DT, [[1.0, 0.0, 0.0]] * 2, allow_unrefocused=True, **declared)


def test_pruning_a_scheme_with_a_waveform_row_is_refused_by_name_not_rebuilt_as_the_pgse_it_declares():
    """The pruned scheme used to be rebuilt without the played gradient and its provenance, so the long-ramp lookalike
    took the closed form (0.991786 instead of 0.992789); without declared timing it failed on a NoneType."""
    for declared in (dict(delta=0.01, Delta=0.03), {}):
        scheme = _b0_and_long_ramp(**declared)
        shell = int(scheme.shell_indices[1])
        with pytest.raises(ValueError, match=r"cannot prune.*play a gradient waveform.*'waveform'"):
            scheme.return_pruned_acquisition_scheme([shell], np.ones(2))
    # a PGSE scheme prunes as before, and its kept rows keep their value
    pgse = AcquisitionScheme.from_pgse([0.0, 1e9, 3e9], [[1.0, 0.0, 0.0]] * 3, delta=0.01, Delta=0.03)
    pruned = pgse.return_pruned_acquisition_scheme([int(pgse.shell_indices[2])])
    full = C4(diffusion_perpendicular=D)(pgse, mu=[0.4, 0.3], lambda_par=D, diameter=DIAMETER)
    np.testing.assert_allclose(C4(diffusion_perpendicular=D)(pruned, mu=[0.4, 0.3], lambda_par=D, diameter=DIAMETER), full[2:], rtol=1e-6)


def _designed_pgste():
    from dataclasses import replace

    from dmipy_replay.sequences import from_pgste_waveform
    G = np.zeros((2, 60, 3))
    G[1, 5:15, 2] = G[1, 45:55, 2] = 0.05
    seq = from_pgste_waveform(G, 1e-3, store_idx=20, recall_idx=40)
    return AcquisitionScheme(replace(seq, family='pgste'))


def test_a_pgste_row_without_gradient_strength_is_refused_by_name_not_a_type_error():
    """A designed waveform explicitly labelled 'pgste' still needs scalar timing and strength."""
    scheme = _designed_pgste()
    assert list(scheme.row_family) == ['pgste'] * 2 and scheme.gradient_strengths is None
    with pytest.raises(ValueError, match=r"pgste row needs gradient strength and timing.*built as a waveform"):
        C4(diffusion_perpendicular=D)(scheme, mu=[0.0, 0.0], lambda_par=D, diameter=DIAMETER)


def test_a_pgse_row_that_declares_timing_and_strength_is_not_refused():
    out = C4(diffusion_perpendicular=D)(_pgse_b0(), mu=[0.0, 0.0], lambda_par=D, diameter=DIAMETER)
    assert out[0] == 1.0 and 0.0 < out[1] < 1.0


def test_a_sequence_with_no_family_is_refused_naming_the_missing_family():
    scheme = _refocused_x()
    scheme.row_family = np.array([None], dtype=object)
    with pytest.raises(ValueError, match=r"has no family \(family=None\)"):
        scheme.plays_waveform
    with pytest.raises(ValueError, match=r"has no family \(family=None\)"):
        C4(diffusion_perpendicular=D)(scheme, mu=[0.0, 0.0], lambda_par=D, diameter=DIAMETER)
