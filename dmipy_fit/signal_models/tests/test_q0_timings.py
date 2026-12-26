"""A b = 0 (q = 0) row has no diffusion time: no forward may read the delta / Delta / tau it states.

An acquisition reader can state NaN (or any value) for the timing of a b = 0 row. Every forward that reads a timing
per row -- the temporal zeppelin, the Gaussian-phase cylinder, the Karger exchange models and NEXI, in NumPy and in
JAX, alone and composed -- must give, on a scheme whose b = 0 rows carry NaN, 0 or 1e3 s for delta / Delta, finite
outputs equal bit for bit to those of the same scheme with sane timings on those rows.

The plant tests put the unmasked code back (the stand-in substitution replaced by the identity) and require the NaN
scheme to give non-finite outputs there: the main tests fail on the code they guard against.
"""
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from dmipy_fit.core.acquisition_scheme import AcquisitionScheme, acquisition_scheme_from_bvalues
from dmipy_fit.core.modeling_framework import MultiCompartmentModel
from dmipy_fit.signal_models import _q0
from dmipy_fit.signal_models import cylinder_models as cm
from dmipy_fit.signal_models import exchange_models as em
from dmipy_fit.signal_models import gaussian_models as gm
from dmipy_fit.signal_models import sphere_models as sm

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from dmipy_fit.jax import exchange_models_jax as exj  # noqa: E402
from dmipy_fit.jax import signal_models_jax as smj  # noqa: E402
from dmipy_fit.jax.jax_compat import scheme_to_jax  # noqa: E402
from dmipy_fit.jax.multicompartment_jax import build_mc_forward_fn  # noqa: E402

POISONS = [np.nan, 0.0, 1e3]

# two b = 0 rows and three shells, on two PGSE timings alternating row by row (each b = 0 row has its own)
B = np.array([0., 0., 1e9, 1e9, 1e9, 2e9, 2e9, 2e9, 3e9, 3e9])
_rng = np.random.default_rng(7)
DIRS = _rng.normal(size=(len(B), 3))
DIRS[2], DIRS[3] = [0., 0., 1.], [1., 0., 0.]
DIRS /= np.linalg.norm(DIRS, axis=1)[:, None]
_EVEN = np.arange(len(B)) % 2 == 0
DELTA, BIG_DELTA = np.where(_EVEN, 0.010, 0.016), np.where(_EVEN, 0.030, 0.040)


def _scheme(kind):
    if kind == "waveform":
        return AcquisitionScheme.from_pgse(B, DIRS, DELTA, BIG_DELTA, TE=0.09)
    return acquisition_scheme_from_bvalues(B, DIRS, DELTA, BIG_DELTA, TE=0.09)


def _poison(scheme, value):
    """The timings of the b = 0 rows (and b = 0 shells) of ``scheme`` set to ``value``, in place: what a reader that
    states that value on those rows hands the forwards. The shells are those of the sane timings."""
    q0 = scheme.bvalues == 0
    assert q0.sum() == 2
    for name in ("delta", "Delta"):
        a = np.array(getattr(scheme, name), float)
        a[q0] = value
        setattr(scheme, name, a)
    scheme.tau = scheme.Delta - scheme.delta / 3.
    shell_q0 = scheme.shell_bvalues == 0
    for name in ("shell_delta", "shell_Delta"):
        a = np.array(getattr(scheme, name), float)
        a[shell_q0] = value
        setattr(scheme, name, a)
    sms = scheme.spherical_mean_scheme
    sms.delta, sms.Delta = scheme.shell_delta, scheme.shell_Delta
    sms.tau = sms.Delta - sms.delta / 3.
    return scheme


MU = [0.7, 1.1]


def _mcm(*models):
    return MultiCompartmentModel(list(models))


def _vector(model, frac=0.37):
    """The parameter vector at ``frac`` of every parameter's range (SI)."""
    out = {}
    for name in model.parameter_names:
        rng = np.atleast_2d(np.array(model.parameter_ranges[name], dtype=float))
        val = (rng[:, 0] + frac * (rng[:, 1] - rng[:, 0])) * np.atleast_1d(model.parameter_scales[name])
        out[name] = val if model.parameter_cardinality[name] > 1 else val[0]
    return model.parameters_to_parameter_vector(**out)


def _simulate(build):
    def forward(scheme):
        model = build()
        return model.simulate_signal(scheme, _vector(model))
    return forward


def _jax_forward(build):
    def forward(scheme):
        model = build()
        return np.asarray(build_mc_forward_fn(model, scheme)(jnp.asarray(_vector(model))))
    return forward


def _karger(a, b):
    return lambda: _mcm(em.X0GeneralizedKarger(a(), b()))


# forward id -> (forward(scheme) -> array, scheme kinds). Every family whose forward reads a timing per row.
FORWARDS = {
    # NumPy, the compartments
    "G3.__call__": (lambda s: gm.G3TemporalZeppelin()(s, mu=MU, lambda_par=1.7e-9, lambda_inf=0.6e-9, A=2e-12),
                    ["waveform", "legacy"]),
    "C4.__call__": (lambda s: cm.C4CylinderGaussianPhaseApproximation(diffusion_perpendicular=1.7e-9)(s, mu=MU, lambda_par=1.7e-9,
                                                                        diameter=4e-6), ["waveform", "legacy"]),
    "C4.__call__(use_jax)": (lambda s: cm.C4CylinderGaussianPhaseApproximation(diffusion_perpendicular=1.7e-9)(
        s, mu=MU, lambda_par=1.7e-9, diameter=4e-6, use_jax=True), ["waveform", "legacy"]),
    "X1NEXI.__call__": (lambda s: em.X1NEXI()(s, f=0.6, D_i=2e-9, D_e=1e-9, t_ex=0.05), ["legacy"]),
    # NumPy, the composites
    "mcm.G3": (_simulate(lambda: _mcm(gm.G3TemporalZeppelin())), ["waveform", "legacy"]),
    "mcm.G3+ball": (_simulate(lambda: _mcm(gm.G3TemporalZeppelin(), gm.G1Ball())), ["waveform"]),
    "mcm.C4": (_simulate(lambda: _mcm(cm.C4CylinderGaussianPhaseApproximation(diffusion_perpendicular=1.7e-9))), ["waveform", "legacy"]),
    "karger.ball_ball": (_simulate(_karger(gm.G1Ball, gm.G1Ball)), ["waveform", "legacy"]),
    "karger.stick_zeppelin": (_simulate(_karger(cm.C1Stick, gm.G2Zeppelin)), ["waveform", "legacy"]),
    "karger.sphere_ball": (_simulate(_karger(lambda: sm.S4SphereGaussianPhaseApproximation(diffusion_constant=1.7e-9), gm.G1Ball)), ["waveform"]),
    "karger.g3_ball": (_simulate(_karger(gm.G3TemporalZeppelin, gm.G1Ball)), ["waveform"]),
    # JAX, the forwards build_mc_forward_fn compiles
    "jax.G3": (_jax_forward(lambda: _mcm(gm.G3TemporalZeppelin())), ["waveform", "legacy"]),
    "jax.C4": (_jax_forward(lambda: _mcm(cm.C4CylinderGaussianPhaseApproximation(diffusion_perpendicular=1.7e-9))), ["waveform", "legacy"]),
    "jax.S4(pgse)": (_jax_forward(lambda: _mcm(sm.S4SphereGaussianPhaseApproximation(diffusion_constant=1.7e-9))), ["legacy"]),
    "jax.karger.ball_ball": (_jax_forward(_karger(gm.G1Ball, gm.G1Ball)), ["waveform", "legacy"]),
    "jax.karger.stick_zeppelin": (_jax_forward(_karger(cm.C1Stick, gm.G2Zeppelin)), ["waveform", "legacy"]),
    "jax.karger.sphere_ball": (_jax_forward(_karger(lambda: sm.S4SphereGaussianPhaseApproximation(diffusion_constant=1.7e-9), gm.G1Ball)),
                               ["legacy"]),
}


def _standalone_jax(name, delta, Delta):
    """The array-level JAX forms, called on the scheme's arrays as a caller would."""
    b, n = jnp.asarray(B), jnp.asarray(DIRS)
    d, D = jnp.asarray(delta), jnp.asarray(Delta)
    mu = jnp.asarray([0.6, 0.0, 0.8])
    if name == "c4cylinder_signal":
        g = jnp.asarray(np.sqrt(B / np.maximum(1., BIG_DELTA - DELTA / 3.)) / (2.675e8 * DELTA))
        return smj.c4cylinder_signal(b, n, g, d, D, mu, 1.7e-9, 4e-6, 1.7e-9, 2.675e8)
    if name == "karger_signal":
        return exj.karger_signal(b, d, D, n, mu, 2e-9, 1.8e-9, 0.6e-9, 0.5, 20.)
    if name == "karger_isotropic_signal":
        return exj.karger_isotropic_signal(b, d, D, 2e-9, 0.8e-9, 0.5, 20.)
    if name == "nexi_spherical_mean":
        nodes, weights = np.polynomial.legendre.leggauss(16)
        return exj.nexi_spherical_mean(b, d, D, 2e-9, 1e-9, 0.6, 0.05, jnp.asarray((nodes + 1.) / 2.),
                                       jnp.asarray(weights / 2.))
    raise KeyError(name)


STANDALONE = ["c4cylinder_signal", "karger_signal", "karger_isotropic_signal", "nexi_spherical_mean"]
CASES = [(fid, kind) for fid, (_, kinds) in FORWARDS.items() for kind in kinds]


def _outputs(fid, kind, value):
    forward = FORWARDS[fid][0]
    with np.errstate(all="ignore"):
        return np.asarray(forward(_scheme(kind))), np.asarray(forward(_poison(_scheme(kind), value)))


@pytest.mark.parametrize("value", POISONS, ids=["nan", "zero", "1e3"])
@pytest.mark.parametrize("fid,kind", CASES, ids=[f"{f}-{k}" for f, k in CASES])
def test_q0_rows_do_not_read_their_timing(fid, kind, value):
    sane, poisoned = _outputs(fid, kind, value)
    assert np.isfinite(sane).all()
    assert np.isfinite(poisoned).all(), f"{fid} on {kind}: the timing of a b = 0 row reached the signal"
    assert_array_equal(poisoned, sane)
    q0 = B == 0
    if "__call__" in fid:                           # a compartment's attenuation: 1 on the b = 0 rows
        assert_array_equal(poisoned[q0], 1.0)


@pytest.mark.parametrize("value", POISONS, ids=["nan", "zero", "1e3"])
@pytest.mark.parametrize("name", STANDALONE)
def test_standalone_jax_forms_do_not_read_q0_timing(name, value):
    q0 = B == 0
    sane = np.asarray(_standalone_jax(name, DELTA, BIG_DELTA))
    poisoned = np.asarray(_standalone_jax(name, np.where(q0, value, DELTA), np.where(q0, value, BIG_DELTA)))
    assert np.isfinite(poisoned).all()
    assert_array_equal(poisoned, sane)
    jitted = jax.jit(lambda d, D: _standalone_jax(name, d, D))   # jit-safe: no data-dependent shape
    assert_array_equal(np.asarray(jitted(np.where(q0, value, DELTA), np.where(q0, value, BIG_DELTA))),
                       np.asarray(jitted(DELTA, BIG_DELTA)))         # (a compiled program rounds as itself)


@pytest.mark.parametrize("value", POISONS, ids=["nan", "zero", "1e3"])
def test_scheme_to_jax_hands_the_stand_in_timing_on_q0_rows(value):
    s = _poison(_scheme("waveform"), value)
    out = scheme_to_jax(s)
    q0 = B == 0
    for key, stand_in in (("delta", _q0.Q0_DELTA), ("Delta", _q0.Q0_BIG_DELTA), ("tau", _q0.Q0_TAU)):
        a = np.asarray(out[key])
        assert_array_equal(a[q0], np.asarray(stand_in, a.dtype))
        assert_array_equal(a[~q0], np.asarray(getattr(s, key)[~q0], a.dtype))      # the q > 0 rows untouched


def test_q0_rows_are_exact_zero_b_only():
    """A b0 *shell* of small nonzero b (q > 0) keeps its stated timing; a scalar timing passes through."""
    b = np.array([0., 5e6, 1e9])
    d = np.array([np.nan, 0.02, 0.03])
    assert_array_equal(_q0.q0_safe(b, d, 0.5), [0.5, 0.02, 0.03])
    assert _q0.q0_safe(b, 0.02, 0.5) == 0.02
    assert _q0.q0_safe(b, None, 0.5) is None


# --- the plant: the unmasked code ---------------------------------------------------------------------------------

def _identity_pgse(bvalues, delta, Delta):
    return delta, Delta


@pytest.fixture
def unmasked(monkeypatch):
    """The forwards as they were before the q = 0 masking: every stand-in substitution is the identity."""
    for module in (gm, cm, em):
        monkeypatch.setattr(module, "q0_safe_pgse", _identity_pgse)
    monkeypatch.setattr(_q0, "q0_safe_pgse", _identity_pgse)               # scheme_to_jax imports these on call
    monkeypatch.setattr(_q0, "q0_safe", lambda bvalues, timing, stand_in: timing)
    for module in (smj, exj):
        monkeypatch.setattr(module, "q0_safe_pgse_jax", _identity_pgse)


# the forwards whose unmasked form turns a NaN b = 0 timing into a non-finite output (the others' q = 0 limit
# already held, e.g. through the analytic form's own guard, and they are covered by the test above)
# (the NumPy C4 forward is not listed: it takes its exact b = 0 rows as 1 before it reads any timing, so the masking has
# nothing left to do there; ``test_c4_waveform_exponent`` holds that, with b = 0 rows whose timing is absent)
PLANTED = [("G3.__call__", "waveform"), ("C4.__call__(use_jax)", "waveform"),
           ("X1NEXI.__call__", "legacy"), ("mcm.G3", "legacy"),
           ("karger.ball_ball", "waveform"), ("karger.stick_zeppelin", "legacy"), ("karger.sphere_ball", "waveform"),
           ("jax.G3", "waveform"), ("jax.C4", "legacy"), ("jax.S4(pgse)", "legacy"),
           ("jax.karger.ball_ball", "legacy"), ("jax.karger.stick_zeppelin", "waveform"),
           ("jax.karger.sphere_ball", "legacy")]


@pytest.mark.parametrize("fid,kind", PLANTED, ids=[f"{f}-{k}" for f, k in PLANTED])
def test_plant_unmasked_forward_fails(unmasked, fid, kind):
    """The unmasked forward turns the NaN timing into a non-finite output (or a compartment-domain error, where a
    Karger composite checks its exponents), so the test above fails on it."""
    try:
        _, poisoned = _outputs(fid, kind, np.nan)
    except Exception as exc:                        # the NaN reached a domain check: the forward fails
        assert "requires finite E > 0" in str(exc), exc
    else:
        assert not np.isfinite(poisoned).all(), f"{fid}: the plant did not reach the signal; the test has no teeth"
    with pytest.raises(Exception):
        test_q0_rows_do_not_read_their_timing(fid, kind, np.nan)


@pytest.mark.parametrize("name", STANDALONE)
def test_plant_unmasked_standalone_jax_fails(unmasked, name):
    q0 = B == 0
    poisoned = np.asarray(_standalone_jax(name, np.where(q0, np.nan, DELTA), np.where(q0, np.nan, BIG_DELTA)))
    assert not np.isfinite(poisoned).all()
