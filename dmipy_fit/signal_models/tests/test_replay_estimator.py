"""Parity with the installed reader at one pose, using all stored bands."""
import inspect

import numpy as np
import numpy.testing as npt
import pytest

from dmipy_fit.core.acquisition_scheme import AcquisitionScheme
from dmipy_fit.signal_models.replay_models import MonteCarloReplay
from dmipy_fit.utils import utils
from ._replay_packs import build_public_pack

D0 = 2.0e-9
ATOL = 2e-6          # the same tolerance the model's own replay tests keep against the reader


def _reader_takes_estimator():
    from dmipy_replay.replay.replay import ReplayPack
    return "estimator" in inspect.signature(ReplayPack.replay).parameters


def _read(pack, scheme, *, orientation=None, tissue=None, estimator=None):
    """The reader's read of the scheme, pinning ``estimator`` where the reader takes one (a reader without the
    keyword has only the plain mean, which is what ``estimator="naive"`` names)."""
    kw = dict(tissue=tissue, tol=None)
    if orientation is not None:
        kw["orientation"] = orientation
    if estimator is not None and _reader_takes_estimator():
        kw["estimator"] = estimator
    return pack.replay(scheme.sequence, **kw)


@pytest.fixture(scope="module")
def cylinder():
    return build_public_pack("cylinder", 6e-6, D0, n_walkers=600, seed=3, K=32, blt_temporal_K=16)


@pytest.fixture(scope="module")
def axial_cylinder():
    return build_public_pack("cylinder", 6e-6, D0, n_walkers=600, seed=3, K=32, blt_temporal_K=16,
                             axial_diffusion=True)


@pytest.fixture(scope="module")
def plane():
    return build_public_pack("plane", 6e-6, D0, n_walkers=600, seed=3, K=32, blt_temporal_K=16)


@pytest.fixture(scope="module")
def sphere():
    return build_public_pack("sphere", 6e-6, D0, n_walkers=600, seed=3, K=32, blt_temporal_K=16)


def _scheme():
    b = [0.0, 1e9, 2e9]
    dirs = np.array([[1, 0, 0], [0, 0, 1], [1, 1, 0]], float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    bvals = np.repeat(b, len(dirs))
    gd = np.tile(dirs, (len(b), 1))
    return AcquisitionScheme.from_pgse(bvals, gd, 10e-3, 30e-3)


def _unbalanced_scheme():
    """A played gradient that does not refocus at the readout: an unbalanced encoding."""
    dt, n = 1e-4, 200
    t = np.arange(n) * dt
    lobe = np.exp(-((t - 5e-3) ** 2) / (2 * (1e-3) ** 2))
    G = np.zeros((2, n, 3))
    G[0, :, 0] = 0.05 * lobe
    G[1, :, 2] = 0.05 * lobe
    with pytest.warns(UserWarning, match="not refocused"):
        return AcquisitionScheme.from_waveform(G, dt, np.array([[1.0, 0, 0], [0, 0, 1.0]]),
                                                allow_unrefocused=True)


def _axis_lab(mu):
    return tuple(float(x) for x in utils.unitsphere2cart_1d(np.asarray(mu, float)))


def test_naive_is_the_plain_walker_mean(cylinder):
    sch = _scheme()
    m = MonteCarloReplay(cylinder, estimator="naive")
    for mu in ([0.0, 0.0], [np.pi / 2, 0.0], [0.7, 1.3]):
        got = m(sch, mu=mu)
        ref = _read(cylinder, sch, orientation=_axis_lab(mu), estimator="naive")
        npt.assert_allclose(got, np.asarray(ref), atol=ATOL)
        assert m.last_estimator == "naive"


def _assert_same_bits(got, ref):
    expected = np.asarray(ref)
    assert got.dtype == expected.dtype == np.float64
    npt.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))


def _assert_estimator(model, ref, expected):
    if _reader_takes_estimator():
        assert ref.estimator == expected
        assert model.last_estimator == expected
    else:
        assert model.last_estimator == "naive"
        assert "no symmetry estimator" in model.last_estimator_reason


@pytest.mark.parametrize(("pack_name", "expected"), [
    ("sphere", "full-orbit"), ("axial_cylinder", "axial"), ("cylinder", "axial-orbit"),
])
def test_auto_matches_the_readers_default_read_at_three_poses(request, pack_name, expected):
    pack = request.getfixturevalue(pack_name)
    sch = _scheme()
    m = MonteCarloReplay(pack)
    signals = []
    for mu in ([0.0, 0.0], [np.pi / 2, 0.0], [0.7, 1.3]):
        got = m(sch, mu=mu)
        ref = _read(pack, sch, orientation=_axis_lab(mu))
        _assert_same_bits(got, ref)
        _assert_estimator(m, ref, expected)
        signals.append(got)
    if expected == "full-orbit" and _reader_takes_estimator():
        # Rotating G before the reader recovers its scalar time profile introduces float64 roundoff.
        npt.assert_allclose(signals, np.broadcast_to(signals[0], (3, sch.number_of_measurements)),
                            rtol=0, atol=8 * np.finfo(np.float64).eps)


@pytest.mark.parametrize(("pack_name", "expected"), [("sphere", "full-orbit"), ("axial_cylinder", "axial")])
def test_auto_with_surface_relaxivity_matches_the_readers_default_read(request, pack_name, expected):
    from dmipy_replay.spec.tissue import Tissue

    pack = request.getfixturevalue(pack_name)
    sch = _scheme()
    mu = [0.7, 1.3]
    rho = 2e-5
    m = MonteCarloReplay(pack)
    got = m(sch, mu=mu, surface_relaxivity=rho)
    ref = _read(pack, sch, orientation=_axis_lab(mu), tissue=Tissue(rho2=rho))
    _assert_same_bits(got, ref)
    _assert_estimator(m, ref, expected)
    assert got[0] < 1.0  # Surface contact attenuates b=0, too.


def test_auto_on_a_pack_without_declared_symmetry_stays_naive(plane):
    sch = _scheme()
    mu = [0.0, 0.0]
    m = MonteCarloReplay(plane)
    got = m(sch, mu=mu)
    ref = _read(plane, sch, orientation=_axis_lab(mu))
    _assert_same_bits(got, ref)
    _assert_estimator(m, ref, "naive")


def test_a_sphere_with_noncollinear_encoding_uses_the_readers_naive_replay(sphere):
    sch = AcquisitionScheme.from_btensor_pte([0.0, 1e9], (0, 0, 1), 40e-3)
    mu = [0.7, 1.3]
    m = MonteCarloReplay(sphere)
    got = m(sch, mu=mu)
    ref = _read(sphere, sch, orientation=_axis_lab(mu))
    _assert_same_bits(got, ref)
    # A row-wise read can average the zero-gradient row. Its phase is zero
    # for every walker and direction, so either estimator gives unity there.
    if isinstance(m.last_estimator, tuple):
        _assert_estimator(m, ref, ("full-orbit", "naive"))
        row = sch.sequence.select([1])
        naive = sphere.replay(row, orientation=_axis_lab(mu), tol=None, estimator="naive")[0]
    else:
        _assert_estimator(m, ref, "naive")
        naive = _read(sphere, sch, orientation=_axis_lab(mu), estimator="naive")[1]
    rounding = 8 * np.finfo(np.float64).eps
    npt.assert_allclose(got[0], 1, rtol=0, atol=rounding)
    npt.assert_array_equal(got[1], naive)


def test_a_declared_axial_pack_uses_the_orbit_for_exactly_transverse_gradients(axial_cylinder):
    sch = AcquisitionScheme.from_pgse([0.0, 1e9], [[1, 0, 0], [1, 0, 0]], 10e-3, 30e-3)
    mu = [0.0, 0.0]
    m = MonteCarloReplay(axial_cylinder)
    got = m(sch, mu=mu)
    ref = _read(axial_cylinder, sch, orientation=_axis_lab(mu))
    _assert_same_bits(got, ref)
    _assert_estimator(m, ref, "axial-orbit")


def test_a_custom_surface_gate_uses_the_compiled_mean(sphere):
    sch = _scheme()
    mu = [0.7, 1.3]
    rho = 2e-5
    gate = np.zeros(sch.sequence.n_t)
    auto = MonteCarloReplay(sphere)
    naive = MonteCarloReplay(sphere, estimator="naive")
    for rate in (0.0, rho):
        got = auto(sch, mu=mu, surface_relaxivity=rate, coherence_gate=gate)
        _assert_same_bits(got, naive(sch, mu=mu, surface_relaxivity=rate, coherence_gate=gate))
        assert auto.last_estimator == "naive"
        assert "custom coherence gate" in auto.last_estimator_reason
        assert auto.resolve_estimator(sch, mu, surface_relaxivity=rate, coherence_gate=gate) == (
            auto.last_estimator, auto.last_estimator_reason)


def test_auto_on_an_unbalanced_encoding_stays_naive(cylinder):
    """An unbalanced encoding: the reader refuses the orbit average there, so auto is the plain mean and says so.
    (The reader refuses the whole read without a declared voxel, so the model is held to its own naive read.)"""
    sch = _unbalanced_scheme()
    assert sch.sequence.unbalanced
    m = MonteCarloReplay(cylinder)
    got = m(sch, mu=[0.0, 0.0])
    npt.assert_allclose(got, MonteCarloReplay(cylinder, estimator="naive")(sch, mu=[0.0, 0.0]), atol=ATOL)
    assert m.last_estimator == "naive"
    assert "unbalanced" in m.last_estimator_reason


def test_the_orbit_term_poses_with_mu(cylinder):
    """The posed read: at every pose the model's default equals the reader's posed default read, so the mu
    dependence sits in the same term on both sides."""
    sch = _scheme()
    m = MonteCarloReplay(cylinder)
    for mu in ([0.0, 0.0], [np.pi / 2, 0.0], [np.pi / 2, np.pi / 2], [0.7, 1.3], [1.9, 0.4]):
        got = m(sch, mu=mu)
        ref = _read(cylinder, sch, orientation=_axis_lab(mu))
        npt.assert_allclose(got, np.asarray(ref), atol=ATOL)
    assert not np.allclose(m(sch, mu=[0.0, 0.0]), m(sch, mu=[np.pi / 2, 0.0]))     # the pose matters


@pytest.mark.parametrize("pack_name", ["cylinder", "axial_cylinder", "sphere"])
def test_the_signal_is_smooth_in_mu_and_surface_relaxivity(request, pack_name):
    """Gradients against finite differences: central differences at h and h/2 converge (O(h^2)), and the model's
    finite-difference gradient in mu agrees with the reader's own posed default read differentiated the same way —
    two independent evaluations of one smooth function."""
    cylinder = request.getfixturevalue(pack_name)
    sch = _scheme()
    m = MonteCarloReplay(cylinder)
    mu0 = np.array([0.7, 1.3])

    def model_at(mu, rho=None):
        kw = {} if rho is None else {"surface_relaxivity": rho}
        return m(sch, mu=list(mu), **kw)

    def reader_at(mu):
        return np.asarray(_read(cylinder, sch, orientation=_axis_lab(mu)))

    for k in (0, 1):
        grads = {}
        for h in (1e-4, 5e-5):
            d = np.zeros(2)
            d[k] = h
            g_model = (model_at(mu0 + d) - model_at(mu0 - d)) / (2 * h)
            g_reader = (reader_at(mu0 + d) - reader_at(mu0 - d)) / (2 * h)
            npt.assert_allclose(g_model, g_reader, atol=2e-4)
            grads[h] = (g_model, g_reader)
        (g_model_h, g_reader_h), (g_model_h2, g_reader_h2) = grads[1e-4], grads[5e-5]
        npt.assert_allclose(g_model_h2, g_model_h, atol=2e-4)     # O(h^2): the two steps agree
        npt.assert_allclose(g_reader_h2, g_reader_h, atol=2e-4)
        if k == 0 and pack_name != "sphere":
            assert np.any(np.abs(g_model_h) > 1e-3)                # the pose genuinely moves the signal

    rho0, hr = 2e-5, 1e-6
    g_rho = (model_at(mu0, rho0 + hr) - model_at(mu0, rho0 - hr)) / (2 * hr)
    g_rho2 = (model_at(mu0, rho0 + hr / 2) - model_at(mu0, rho0 - hr / 2)) / hr
    npt.assert_allclose(g_rho, g_rho2, atol=1e-3 * np.max(np.abs(g_rho)) + 1e-9)
    assert np.all(g_rho <= 1e-9)                                       # surface relaxivity only attenuates


def test_the_estimator_is_validated_and_stated(cylinder):
    sch = _scheme()
    with pytest.raises(ValueError, match="estimator"):
        MonteCarloReplay(cylinder, estimator="bogus")
    m = MonteCarloReplay(cylinder, estimator="naive")
    name, reason = m.resolve_estimator(sch, [0.0, 0.0])
    assert name == "naive" and "naive" in reason
    m(sch, mu=[0.0, 0.0])
    assert m.last_estimator == name and m.last_estimator_reason == reason
    auto = MonteCarloReplay(cylinder)
    name, reason = auto.resolve_estimator(sch, [0.0, 0.0])
    auto(sch, mu=[0.0, 0.0])
    assert auto.last_estimator == name and auto.last_estimator_reason == reason
    assert name in ("naive", "axial-orbit")


def test_auto_on_a_windowed_pack_matches_the_readers_default_read():
    """A pack stored in two windows: the orbit read contracts each window's bands and sums them, as the reader
    does (RPK.md 4.3), at several poses."""
    import dmipy_sim as d
    from dmipy_sim.replay.bank import build_replay_pack
    from ._replay_packs import stated_envelope, walk_envelope
    walk = d.walk(d.spec.spec_of(d.Cylinder(radius=3e-6, orientation=(0, 0, 1))), 600, 60e-3, diffusivity=D0,
                  seed=11, K=24, window_T=30e-3, require_gpu=False, envelope=walk_envelope())
    pack = build_replay_pack(walk, id="test/cylinder/windowed", license="CC0", citation="test", K=24,
                             blt_temporal_K=16, window_T=30e-3, envelope=stated_envelope())
    assert pack.n_windows == 2
    sch = _scheme()                                                     # 40 ms: reaches the second window
    m = MonteCarloReplay(pack)
    for mu in ([0.0, 0.0], [0.7, 1.3]):
        got = m(sch, mu=mu)
        ref = _read(pack, sch, orientation=_axis_lab(mu))
        npt.assert_allclose(got, np.asarray(ref), atol=ATOL)
        if hasattr(ref, "estimator"):
            assert m.last_estimator == ref.estimator


@pytest.mark.parametrize("estimator", ["auto", "naive"])
def test_a_stimulated_echo_starts_at_one_as_every_other_compartment(sphere, estimator):
    """The pathway amplitude (1/2) is common to all compartments and left out by all of them; with it in one of them
    alone, a mixed fit would shift its volume fractions."""
    from dmipy_replay import sequences
    from dmipy_fit.signal_models.gaussian_models import G1Ball

    sequence = sequences.pgste([[1, 0, 0]] * 3, 5e-3, 30e-3, bvalues=[0.0, 1e9, 2e9])
    scheme = AcquisitionScheme.from_sequence(sequence)
    signal = MonteCarloReplay(sphere, estimator=estimator, allow_uncertified=True)(scheme, mu=[0.0, 0.0])
    npt.assert_allclose(signal[0], 1.0, atol=ATOL)
    npt.assert_allclose(signal[0], G1Ball(lambda_iso=D0)(scheme)[0], atol=ATOL)
    reader = _read(sphere, scheme, orientation=(0.0, 0.0, 1.0), estimator="naive" if estimator == "naive" else None)
    npt.assert_allclose(signal, 2 * np.asarray(reader), atol=ATOL)


def test_a_protocol_divides_each_sequence_by_its_own_amplitude(sphere):
    from dmipy_replay import sequences
    from dmipy_replay.acquisition.scanner_sequence import Protocol

    spin = sequences.pgse([[1, 0, 0]] * 2, 5e-3, 20e-3, bvalues=[0.0, 1e9], TE=40e-3)
    stimulated = sequences.pgste([[1, 0, 0]] * 2, 5e-3, 30e-3, bvalues=[0.0, 1e9])
    scheme = AcquisitionScheme.from_sequence(Protocol([spin, stimulated]))
    signal = MonteCarloReplay(sphere, allow_uncertified=True)(scheme, mu=[0.0, 0.0])
    npt.assert_allclose(signal[[0, 2]], 1.0, atol=ATOL)


def test_a_voxel_prescription_does_not_dephase_this_compartment_alone(sphere):
    """The voxel's dephasing on an unbalanced encoding is common to all compartments and left out by all of them."""
    from dmipy_replay.acquisition.prescription import Prescription
    from dmipy_fit.signal_models.gaussian_models import G1Ball

    plain = _unbalanced_scheme()
    sequence = plain.sequence.with_prescription(Prescription(voxel_size_m=(2e-3,) * 3, matrix=(64,) * 3))
    assert np.max(np.abs(sequence.voxel_factor())) < 0.5                  # a strong spoiler, or the test says nothing
    scheme = AcquisitionScheme.from_sequence(sequence)
    model = MonteCarloReplay(sphere, allow_uncertified=True)
    signal = model(scheme, mu=[0.0, 0.0])
    npt.assert_allclose(signal, model(plain, mu=[0.0, 0.0]), atol=ATOL)
    assert np.min(signal / G1Ball(lambda_iso=D0)(scheme)) > 0.9
    assert model.last_estimator == "naive" and "unbalanced" in model.last_estimator_reason


def test_a_model_given_another_pack_reads_that_pack(sphere, cylinder):
    model = MonteCarloReplay(sphere, estimator="naive", allow_uncertified=True)
    scheme = _scheme()
    model(scheme, mu=[0.0, 0.0])
    model.pack = cylinder
    fresh = MonteCarloReplay(cylinder, estimator="naive", allow_uncertified=True)
    npt.assert_array_equal(model(scheme, mu=[0.0, 0.0]), fresh(scheme, mu=[0.0, 0.0]))
