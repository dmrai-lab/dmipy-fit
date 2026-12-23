"""``ModelSubstrate``: a compartment model as an analytic substrate of a replay phantom (dmipy-fit#28)."""
import numpy as np
import numpy.testing as npt
import pytest

from dmipy_fit.core.constants import DIFFUSIVITY_SCALING
from dmipy_fit.phantom import ModelSubstrate, analytic_substrate
from dmipy_fit.signal_models.capped_cylinder_models import (
    CC2CappedCylinderStejskalTannerApproximation, CC3CappedCylinderCallaghanApproximation,
)
from dmipy_fit.signal_models.cylinder_models import (
    C1Stick, C2CylinderStejskalTannerApproximation, C3CylinderCallaghanApproximation,
    C4CylinderGaussianPhaseApproximation, C5CylinderMatrixMethod, C6MonteCarloReplayCylinder,
)
from dmipy_fit.signal_models.gaussian_models import G1Ball, G2Zeppelin, G3TemporalZeppelin

from dmipy_replay import sequences                                     # noqa: E402
from dmipy_replay.phantom import Grid                              # noqa: E402
from dmipy_replay.phantom import Peaks, Phantom, Watson  # noqa: E402
from dmipy_replay.replay import so3  # noqa: E402


def _seq():
    dirs = np.array([[1, 0, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 1, 1]], float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return sequences.pgse(dirs, 5e-3, 15e-3, bvalues=[1e9, 1e9, 2e9, 2e9, 3e9], TE=25e-3)


def _grid():
    return Grid(shape=(1, 1, 1), voxel_size_m=(2e-3, 2e-3, 2e-3))


def test_the_adapter_validates_and_refuses_dispersed_models():
    from dmipy_fit.distributions.distribute_models import SD1WatsonDistributed
    with pytest.raises(ValueError, match="disperse it twice"):
        ModelSubstrate(SD1WatsonDistributed([C1Stick()]), m0=1.0)
    with pytest.raises(ValueError, match="missing"):
        ModelSubstrate(C1Stick(), m0=1.0)
    with pytest.raises(ValueError, match="outside"):
        ModelSubstrate(C1Stick(), m0=1.0, lambda_par=9e-9)
    s = ModelSubstrate(C1Stick(), m0=0.7, lambda_par=1.7e-9)
    assert s.oriented and s.to_meta()["model"] == "dmipy_fit:C1Stick" and s.to_meta()["oriented"]
    b = ModelSubstrate(G1Ball(), m0=1.0, lambda_iso=3e-9)
    assert not b.oriented and "oriented" not in b.to_meta()


def test_a_peak_evaluates_the_model_at_that_pose():
    seq = _seq(); stick = ModelSubstrate(C1Stick(), m0=1.0, lambda_par=1.7e-9)
    axis = np.array([1.0, 2.0, 0.5]); axis /= np.linalg.norm(axis)
    ph = Phantom.compose(_grid(), fractions={stick: np.ones((1, 1, 1))},
                         orientation=Peaks(np.broadcast_to(axis, (1, 1, 1, 1, 3)).copy()))
    S = ph.replay(seq)[0, 0, 0]
    b = np.asarray(seq.encoding.bvalues); g = np.asarray(seq.encoding.gradient_directions)
    npt.assert_allclose(S, np.exp(-b * 1.7e-9 * (g @ axis) ** 2), atol=5e-4)


def test_a_watson_field_on_a_stick_is_fits_own_watson_stick():
    """One Watson, stated by the phantom, equals fit's SD1Watson-distributed stick at the same concentration:
    the two spellings of one integral agree, which is why only one is offered."""
    from dmipy_fit.core.acquisition_scheme import AcquisitionScheme
    from dmipy_fit.distributions.distribute_models import SD1WatsonDistributed
    from dmipy_analytic.harmonics import cart2sphere
    from dmipy_fit.distributions.distributions import kappa2odi
    seq = _seq(); stick = ModelSubstrate(C1Stick(), m0=1.0, lambda_par=1.7e-9)
    mu = np.array([0.3, 0.2, 1.0]); mu /= np.linalg.norm(mu); kappa = 4.0
    ph = Phantom.compose(_grid(), fractions={stick: np.ones((1, 1, 1))},
                         orientation=Watson(mu=np.broadcast_to(mu, (1, 1, 1, 3)).copy(), kappa=np.full((1, 1, 1), kappa), lmax=12))
    S = ph.replay(seq)[0, 0, 0]
    wd = SD1WatsonDistributed([C1Stick()])
    E = wd(AcquisitionScheme(seq, require_b0=False), SD1Watson_1_mu=cart2sphere(mu)[1:], SD1Watson_1_odi=kappa2odi(kappa), C1Stick_1_lambda_par=1.7e-9)
    npt.assert_allclose(S, np.asarray(E).reshape(-1), atol=5e-3)


def test_round_trip_and_refusal_without_dmipy_fit(tmp_path):
    seq = _seq(); stick = ModelSubstrate(C1Stick(), m0=0.8, lambda_par=1.7e-9, T2_s=0.08)
    ball = ModelSubstrate(G1Ball(), m0=1.0, lambda_iso=3e-9, T2_s=2.0)      # every substrate relaxes, or none (dmipy-sim#238)
    axis = np.array([0.0, 1.0, 1.0]) / np.sqrt(2)
    ph = Phantom.compose(_grid(), fractions={stick: np.full((1, 1, 1), 0.6)}, remainder=ball,
                         orientation=Peaks(np.broadcast_to(axis, (1, 1, 1, 1, 3)).copy()))
    ph.write(tmp_path / "models.rph", id="test/models", license="CC0", citation="test")
    back = Phantom.read(tmp_path / "models.rph")
    npt.assert_allclose(back.replay(seq), ph.replay(seq), rtol=1e-6)
    assert back.substrates[0].to_meta() == stick.to_meta()
    m = analytic_substrate(stick.to_meta()); assert m.params == stick.params and m.T2_s == 0.08
    import subprocess, sys, os
    code = ("import sys; sys.modules['dmipy_fit'] = None\n"
            "from dmipy_replay.phantom import Phantom\n"
            "try:\n    Phantom.read(sys.argv[1]); print('READ')\nexcept ValueError as e:\n    print('REFUSED', str(e))\n")
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path / "models.rph")], capture_output=True, text=True,
                         env={**os.environ, "JAX_PLATFORMS": "cpu"})
    assert "REFUSED" in out.stdout and "'dmipy_fit'" in out.stdout, out.stdout + out.stderr


def test_a_model_is_full_tier_with_zeros():
    """A compartment model has no susceptibility source: at any B0 its field is zero, the signal is unchanged and
    nothing is said (RPH.md 3.1: the zeros are the physics)."""
    import warnings
    seq = _seq(); stick = ModelSubstrate(C1Stick(), m0=1.0, lambda_par=1.7e-9)
    ph = Phantom.compose(_grid(), fractions={stick: np.ones((1, 1, 1))},
                         orientation=Peaks(np.zeros((1, 1, 1, 1, 3)) + [0, 0, 1.0]))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        S1 = ph.replay(seq, scanner=3.0)
    assert not [w for w in rec if "closed form" in str(w.message)]         # fit's own b0 notice is not about this
    npt.assert_allclose(S1, ph.replay(seq))


def _absolute_legendre_tail(axial, transverse, degree):
    """Sum |c_l| above degree, using shifted Rodrigues and Euler's 1F1 integral.

    With y = x², P_(2k)(sqrt(y)) is the shifted Jacobi polynomial with
    weight y^(-1/2). Integration by parts k times transfers the derivatives
    to the exponential. Odd coefficients vanish by symmetry.
    """
    from scipy.special import betaln, gammaln, hyp1f1

    k = np.arange(degree // 2 + 1, 161)[:, None]
    a = np.abs(axial - transverse)
    with np.errstate(divide="ignore"):
        prefactor = np.exp(k * np.log(a) + betaln(k + 0.5, k + 1) - gammaln(k + 1))
    # Kummer's transformation keeps the argument nonpositive for both signs.
    first = np.where(axial >= transverse, k + 0.5, k + 1)
    peak = np.exp(-np.minimum(axial, transverse))
    coeffs = (4 * k + 1) / 2 * prefactor * hyp1f1(first, 2 * k + 1.5, -a) * peak
    # Each new beta integral inserts y(1-y) <= 1/4. The resulting ratio
    # bound decreases with k and bounds the rest by a geometric series.
    last = k[-1, 0]
    ratio = (4 * last + 5) / (4 * last + 1) * a / (4 * (last + 1))
    return coeffs.sum(axis=0) + coeffs[-1] * ratio / (1 - ratio)


@pytest.mark.parametrize("diffusivity", DIFFUSIVITY_SCALING * np.array([0.1, 0.5, 1.7, 3.]))
@pytest.mark.parametrize("radius", [None, 0.05e-6, 0.5e-6, 2.5e-6, 5e-6])
def test_declared_band_bounds_exact_legendre_tail(diffusivity, radius):
    from dmipy_analytic.restricted import cylinder
    from dmipy_fit.core.acquisition_scheme import AcquisitionScheme

    b = 1e9 * np.array([0, 0.01, 0.1, 1, 4, 10, 20, 40])
    seq = sequences.pgse(
        np.tile([0., 0., 1.], (b.size, 1)), 5e-3, 15e-3, bvalues=b, TE=25e-3, slew_rate=np.inf)
    if radius is None:
        form = ModelSubstrate(C1Stick(), m0=1., lambda_par=diffusivity)
        across = np.zeros_like(b)
    else:
        model = C4CylinderGaussianPhaseApproximation(diffusion_perpendicular=diffusivity)
        form = ModelSubstrate(model, m0=1., lambda_par=diffusivity, diameter=2 * radius)
        scheme = AcquisitionScheme(seq, require_b0=False)
        across = -np.log(cylinder.gaussian_phase(
            scheme.gradient_strengths, scheme.delta, scheme.Delta, 2 * radius, diffusivity))
    along = np.asarray(seq.encoding.bvalues) * diffusivity
    degree, eps = form.angular_band(seq)
    assert 0 < eps <= 1e-12
    assert np.max(_absolute_legendre_tail(along, across, degree)) <= eps
    # In the stick limit the maximum spreads are 120 and 30. Substituting
    # these in the ellipse bound at half the error budget gives 122 and 66.
    assert degree <= 122
    seq_b10 = sequences.pgse([[0., 0., 1.]], 5e-3, 15e-3, bvalues=[1e10], TE=25e-3, slew_rate=np.inf)
    assert form.angular_band(seq_b10)[0] <= 66


def test_zeppelin_bands_cover_both_signs_of_the_quadratic():
    seq = _seq()
    b = np.asarray(seq.encoding.bvalues)
    lower = 0.1 * DIFFUSIVITY_SCALING
    for parallel, perpendicular in ((lower, 3e-9), (3e-9, lower), (1e-9, 1e-9)):
        form = ModelSubstrate(G2Zeppelin(), m0=1., lambda_par=parallel, lambda_perp=perpendicular)
        degree, eps = form.angular_band(seq)
        assert np.max(_absolute_legendre_tail(b * parallel, b * perpendicular, degree)) <= eps
        if parallel == perpendicular:
            assert (degree, eps) == (0, 0.)
    model = G3TemporalZeppelin()
    form = ModelSubstrate(model, m0=1., lambda_par=1.7e-9, lambda_inf=lower, A=2e-12)
    delta, Delta = np.asarray(seq.encoding.delta), np.asarray(seq.encoding.Delta)
    transverse = lower + 2e-12 * (np.log(Delta / delta) + 1.5) / (Delta - delta / 3)
    degree, eps = form.angular_band(seq)
    assert np.max(_absolute_legendre_tail(b * 1.7e-9, b * transverse, degree)) <= eps


def test_temporal_zeppelin_refuses_missing_pgse_timing():
    from dmipy_fit.core.acquisition_scheme import AcquisitionScheme

    scheme = AcquisitionScheme.from_btensor_pte([1e9], [0., 0., 1.], 0.02)
    model = G3TemporalZeppelin()
    form = ModelSubstrate(model, m0=1., lambda_par=1.7e-9, lambda_inf=1e-9, A=2e-12)
    with pytest.raises(ValueError, match="G3TemporalZeppelin requires PGSE timing"):
        model(scheme)
    with pytest.raises(ValueError, match="G3TemporalZeppelin requires PGSE timing"):
        form.angular_band(scheme.sequence)


@pytest.mark.parametrize("encoding", ["pte", "ogse", "pgse"])
def test_cylinder_angular_exponent_matches_response(encoding):
    from dmipy_fit.core.acquisition_scheme import AcquisitionScheme

    if encoding == "pte":
        scheme = AcquisitionScheme.from_btensor_pte([1e10], [0., 0., 1.], 0.02)
    elif encoding == "ogse":
        scheme = AcquisitionScheme.from_ogse([1e9], [[1., 0., 0.]], 50., 0.02)
    else:
        direction = np.array([[1., 1., 0.]]) / np.sqrt(2)
        seq = sequences.pgse(direction, 5e-3, 15e-3, bvalues=[2e9], TE=25e-3, slew_rate=np.inf)
        scheme = AcquisitionScheme(seq, require_b0=False)
    model = C4CylinderGaussianPhaseApproximation()
    params = dict(lambda_par=3e-9, diameter=10e-6)
    form = ModelSubstrate(model, m0=1., T2_s=0.08, **params)
    matrix, offset, _ = model.angular_exponent(scheme, **params)
    seq = scheme.sequence
    degree, eps = form.angular_band(seq)
    assert degree > 0
    tensor = matrix[0]
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    min_exp = offset[0] + eigenvalues[0]
    max_exp = offset[0] + eigenvalues[-1]
    assert _absolute_legendre_tail(np.array([max_exp]), np.array([min_exp]), degree)[0] <= eps
    # All Rayleigh quotients between the extreme eigenvalues occur on this
    # great circle, including the endpoints.
    for t in (0., 0.2, 0.5, 0.9, 1.):
        axis = eigenvectors[:, 0] * np.sqrt(1 - t) + eigenvectors[:, -1] * np.sqrt(t)
        expected = np.exp(-min_exp - t * (max_exp - min_exp) - float(np.max(seq.encoding.TE)) / 0.08)
        npt.assert_allclose(form.response(seq, pose=so3.rotation_of(axis)), expected, atol=eps / 4, rtol=0.)


def test_isotropic_band_is_exact_and_unknown_oriented_band_names_the_model():
    class OtherOrientedModel(C1Stick):
        pass

    ball = ModelSubstrate(G1Ball(), m0=1., lambda_iso=3e-9)
    assert ball.angular_band(_seq()) == (0, 0.)
    other = ModelSubstrate(OtherOrientedModel(), m0=1., lambda_par=1.7e-9)
    with pytest.raises(ValueError, match="OtherOrientedModel.*angular band"):
        other.angular_band(_seq())


def _restricted_form(kind, diffusivity, radius):
    diameter = 2 * radius
    params = dict(m0=1., diameter=diameter, lambda_par=diffusivity)
    model: C2CylinderStejskalTannerApproximation | C3CylinderCallaghanApproximation | C5CylinderMatrixMethod
    if kind == "C2":
        model = C2CylinderStejskalTannerApproximation()
    elif kind == "C3":
        model = C3CylinderCallaghanApproximation(
            diffusion_perpendicular=diffusivity, number_of_roots=4, number_of_functions=4)
    else:
        assert kind == "C5"
        model = C5CylinderMatrixMethod(diffusion_perpendicular=diffusivity, n_modes=2)
    return ModelSubstrate(model, **params)


def _legendre_rule(order, max_degree):
    """Refine the GL nodes and weights in extended precision for small tails."""
    from scipy.special import roots_legendre

    nodes = roots_legendre(order)[0].astype(np.longdouble)
    nodes = nodes[order // 2:]
    for _ in range(3):
        P = np.polynomial.legendre.legvander(nodes, order)
        deriv = order * (P[:, -2] - nodes * P[:, -1]) / (1 - nodes ** 2)
        nodes -= P[:, -1] / deriv
    P = np.polynomial.legendre.legvander(nodes, order)
    deriv = order * (P[:, -2] - nodes * P[:, -1]) / (1 - nodes ** 2)
    weights = 4 / ((1 - nodes ** 2) * deriv ** 2)
    degrees = np.arange(0, max_degree + 1, 2)
    transform = P[:, degrees].T * (2 * degrees[:, None] + 1) * weights / 2
    return nodes, transform


def _restricted_legendre_coefficients(form, seq, order):
    from dmipy_fit.core.acquisition_scheme import AcquisitionScheme

    scheme = AcquisitionScheme(seq, require_b0=False)
    nodes, transform = _legendre_rule(order, 144)
    values = np.stack([form.model(scheme, mu=[angle, 0.], **form.params)
                       for angle in np.arccos(nodes).astype(float)])
    return transform @ values


@pytest.mark.parametrize("kind", ["C2", "C3", "C5"])
@pytest.mark.parametrize("diffusivity", DIFFUSIVITY_SCALING * np.array([0.1, 1.7, 3.]))
@pytest.mark.parametrize("radius", [0.5e-6, 2.5e-6, 5e-6])
def test_restricted_band_covers_converged_legendre_tail(kind, diffusivity, radius):
    form = _restricted_form(kind, diffusivity, radius)
    b = 1e9 * np.array([0, .01, .1, 1, 4, 10, 20, 40])
    # The long separation keeps the Callaghan argument away from the
    # quotient poles at every radius in this sweep. A separate test checks
    # that the unsupported short-separation rows are refused.
    Delta = .02 * (radius / .5e-6) ** 2 if kind == "C3" else .015
    n_t = 2000 if kind == "C3" else 200
    seq = sequences.pgse(
        np.tile([0., 0., 1.], (b.size, 1)), .005, Delta, bvalues=b,
        TE=Delta + .01, n_t=n_t, slew_rate=np.inf)
    coarse = _restricted_legendre_coefficients(form, seq, 160)
    fine = _restricted_legendre_coefficients(form, seq, 192)
    for row in range(1, b.size):
        single = sequences.pgse([[0., 0., 1.]], .005, Delta, bvalues=[b[row]],
                                TE=Delta + .01, n_t=n_t, slew_rate=np.inf)
        degree, eps = form.angular_band(single)
        assert degree % 2 == 0 and eps >= 1e-12
        if kind != "C5":
            assert eps == 1e-12
        assert degree < 144
        tail = np.cumsum(np.abs(fine[:0:-1, row]))[::-1]
        # Bound sensitivity of the summed tail to changing the rule by the
        # l1 difference in coefficients beyond the claimed order. The tail
        # and this uncertainty together must stay inside the stated error.
        diff = np.abs(fine[degree // 2 + 1:, row] - coarse[degree // 2 + 1:, row]).sum()
        assert tail[degree // 2] + diff <= eps
        needed = 2 * int(np.flatnonzero(tail <= eps)[0])
        assert degree <= 2 * needed, (kind, b[row], degree, needed)


@pytest.mark.parametrize("kind", ["C2", "C3", "C5"])
def test_watson_phantom_matches_the_distributed_cylinder(kind):
    from dmipy_analytic.harmonics import cart2sphere
    from dmipy_fit.core.acquisition_scheme import PGSEAcquisitionScheme
    from dmipy_fit.distributions.distribute_models import SD1WatsonDistributed
    from dmipy_fit.distributions.distributions import kappa2odi

    form = _restricted_form(kind, 1.7e-9, 0.5e-6)
    seq = sequences.pgse([[0., 0., 1.], [1., 0., 0.]], .005, .015,
                         bvalues=[1e9, 1e9], TE=.025, n_t=200, slew_rate=np.inf)
    mu = np.array([1., 2., 3.]) / np.sqrt(14.)
    kappa = 2.
    ph = Phantom.compose(
        _grid(), fractions={form: np.ones((1, 1, 1))},
        orientation=Watson(mu=mu.reshape(1, 1, 1, 3), kappa=np.full((1, 1, 1), kappa), lmax=12))
    wd = SD1WatsonDistributed([form.model])
    params = {name: form.params[key] for name in wd.parameter_names
              for key in form.params if name == f"{type(form.model).__name__}_1_{key}"}
    params.update(SD1Watson_1_mu=cart2sphere(mu)[1:], SD1Watson_1_odi=kappa2odi(kappa))
    enc = seq.encoding
    scheme = PGSEAcquisitionScheme(enc.bvalues, enc.gradient_directions, enc.qvalues,
                                   enc.gradient_strengths, enc.delta, enc.Delta, enc.TE,
                                   min_b_shell_distance=50e6, b0_threshold=50e6, require_b0=False)
    expected = wd(scheme, **params)
    npt.assert_allclose(ph.replay(seq)[0, 0, 0], np.asarray(expected).reshape(-1), atol=5e-4, rtol=0.)


def test_uncertifiable_cylinder_bands_name_the_forward_limitation():
    seq = sequences.pgse([[0., 0., 1.]], .005, .015, bvalues=[40e9], TE=.025, slew_rate=np.inf)
    with pytest.raises(ValueError, match="Callaghan resonance"):
        _restricted_form("C3", 1.7e-9, 5e-6).angular_band(seq)
    capped = ModelSubstrate(CC2CappedCylinderStejskalTannerApproximation(),
                            m0=1., diameter=2e-6, length=2e-6, lambda_par=1.7e-9)
    with pytest.raises(ValueError, match="CC2CappedCylinderStejskalTannerApproximation.*1 - cos"):
        capped.angular_band(seq)
    # For x encoding, theta=0 is exactly transverse. An arbitrarily small
    # nonzero theta makes the slab evaluate its cancellation-prone formula.
    x_seq = sequences.pgse([[1., 0., 0.]], .005, .015, bvalues=[1e9], TE=.025, slew_rate=np.inf)
    assert capped.response(x_seq)[0] > .9
    assert capped.response(x_seq, so3.rotation_of([1e-10, 1e-4, 1.]))[0] == 0.
    # Here the slab's ground-mode denominator underflows, so its update
    # is dropped even though the entire q interval is below the first pole.
    callaghan = ModelSubstrate(CC3CappedCylinderCallaghanApproximation(),
                               m0=1., diameter=1e-6, length=1e-6, lambda_par=1.7e-9)
    y_seq = sequences.pgse([[0., 1., 0.]], .005, .015, bvalues=[1e9], TE=.025, slew_rate=np.inf)
    with pytest.raises(ValueError, match="CC3CappedCylinderCallaghanApproximation.*ground mode"):
        callaghan.angular_band(y_seq)
    assert callaghan.response(y_seq, so3.rotation_of([1., 0., 0.]))[0].real > .9
    assert abs(callaghan.response(y_seq, so3.rotation_of([1., 1e-100, 0.]))[0]) < 1e-12


def test_matrix_band_follows_the_projected_waveform_and_certifies_the_split():
    from dmipy_fit.core.acquisition_scheme import AcquisitionScheme

    t = np.linspace(0.1, 1., 80)
    lobe = np.column_stack((0.3 * t ** 2, np.zeros_like(t), 0.3 * t))
    zero = np.zeros(3)
    G = np.vstack((zero, lobe, -lobe[::-1], zero))[None, :, :]
    scheme = AcquisitionScheme.from_waveform(G, 1e-4, [[0., 0., 1.]])
    seq = scheme.sequence
    form = _restricted_form("C5", 1.7e-9, 5e-6)
    degree, eps = form.angular_band(seq)
    coeffs = _restricted_legendre_coefficients(form, seq, 160)
    assert 0 < degree < 144
    assert np.abs(coeffs[degree // 2 + 1:]).sum() <= eps
    with pytest.raises(ValueError, match="C2CylinderStejskalTannerApproximation requires qvalues"):
        _restricted_form("C2", 1.7e-9, 5e-6).angular_band(seq)

    # Reordering one lobe keeps the waveform balanced while losing the
    # real-echo sign proof. A small version is covered by the phase bound.
    G = np.vstack((zero, lobe, -lobe, zero))[None, :, :]
    asymmetric = AcquisitionScheme.from_waveform(G, 1e-4, [[0., 0., 1.]]).sequence
    with pytest.raises(ValueError, match="cannot certify the sign"):
        form.angular_band(asymmetric)
    weak = AcquisitionScheme.from_waveform(G / 20, 1e-4, [[0., 0., 1.]]).sequence
    degree, eps = form.angular_band(weak)
    coeffs = _restricted_legendre_coefficients(form, weak, 160)
    assert np.abs(coeffs[degree // 2 + 1:]).sum() <= eps


def test_pack_based_cylinder_and_wrappers_direct_replay_to_the_pack():
    from dmipy_replay import ReplayPack
    from dmipy_fit.signal_models.attenuation import OccupancyGatedModel
    from dmipy_fit.signal_models.plane_models import P6MonteCarloReplayPlane
    from dmipy_fit.signal_models.replay_models import MonteCarloReplay

    for model, params in (
        (C6MonteCarloReplayCylinder(), dict(diameter=2e-6)),
        (P6MonteCarloReplayPlane(), dict(diameter=2e-6)),
        (MonteCarloReplay(ReplayPack({}, {})), {}),
        (OccupancyGatedModel(G1Ball()), dict(lambda_iso=1.7e-9)),
    ):
        form = ModelSubstrate(model, m0=1., **params)
        with pytest.raises(ValueError, match="pack itself in the phantom"):
            form.angular_band(_seq())


def test_analytic_substrate_relaxation_ends_at_the_named_echo():
    from dmipy_replay.acquisition.scanner_sequence import Encoding, ScannerSequence

    dt = 1e-3
    echo = 5
    encoding = Encoding(
        bvalues=np.array([0.0]),
        gradient_directions=np.array([[1.0, 0, 0]]),
        TE=np.array([7 * dt]),
    )
    sequence = ScannerSequence(np.zeros((1, 8, 3)), dt, encoding=encoding, readout=(echo,))
    T2 = 31e-3
    ball = ModelSubstrate(G1Ball(), m0=1.0, lambda_iso=2e-9, T2_s=T2)
    npt.assert_allclose(ball.response(sequence), np.exp(-echo * dt / T2), rtol=1e-14)
