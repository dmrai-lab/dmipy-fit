"""JAX-compiled multi-compartment forward model factory.

Usage
-----
    forward_fn = build_mc_forward_fn(model, acquisition_scheme)
    signal = forward_fn(params_scaled)   # params_scaled in SI units

The factory runs at Python level once per (model, scheme) pair and returns a
jax.jit-compiled function with no Python overhead at evaluation time.
"""

import numpy as np
import jax
import jax.numpy as jnp

from dmipy_analytic.jax import exchange as jexchange
from dmipy_analytic.jax import gaussian as jgaussian
from dmipy_analytic.jax import relaxation as jrelaxation
from dmipy_analytic.jax.restricted import plane as jplane
from dmipy_analytic.jax.restricted import sphere as jsphere

from .encoding_shape import is_linear_encoding, require_encoding_shape, require_scheme_parameters
from .jax_compat import scheme_to_jax, unitsphere2cart_1d_jax
from .signal_models_jax import (
    c2cylinder_signal,
    c4cylinder_signal,
    build_c3cylinder_jax_fn,
)
from .exchange_models_jax import karger_signal, karger_isotropic_signal, nexi_spherical_mean
from ..signal_models.gaussian_models import G1Ball, G2Zeppelin, G3TemporalZeppelin
from ..signal_models.exchange_models import X0GeneralizedKarger, X1NEXI
# Backward-compat alias: X1KargerModel was renamed to X0GeneralizedKarger
X1KargerModel = X0GeneralizedKarger
from ..signal_models.cylinder_models import (
    C1Stick,
    C2CylinderStejskalTannerApproximation,
    C3CylinderCallaghanApproximation,
    C4CylinderGaussianPhaseApproximation,
)
from ..signal_models.sphere_models import (
    S1Dot,
    S2SphereStejskalTannerApproximation,
    S4SphereGaussianPhaseApproximation,
)
from ..signal_models.plane_models import (
    P2PlaneStejskalTannerApproximation,
    P3PlaneCallaghanApproximation,
)
from ..distributions.distribute_models import (
    SD1WatsonDistributed,
    SD2BinghamDistributed,
    DD1GammaDistributed,
    DD2PoissonDistributed,
)
from .distributed_models_jax import (
    build_watson_distributed_jax_fn,
    encoding_shape_rule,
    build_bingham_distributed_jax_fn,
    build_watson_sh_jax_fn,
    build_bingham_sh_jax_fn,
    _all_inner_models_have_rh,
)
from ..signal_models.attenuation import OccupancyGatedModel, TransverseRelaxation
from .attenuation_jax import build_jax_factor


# ---------------------------------------------------------------------------
# Dispatch table: model class → JAX evaluation function
#
# Each entry is a callable:
#   fn(scheme_jax, params_scaled_slice) -> jnp.array signal attenuation
#
# The params_scaled_slice dict contains the model's own parameters already
# in SI units (orientation as 2-element array [theta, phi]).
# ---------------------------------------------------------------------------

def _apply_t2_weighting(E, scheme_jax, params):
    """Apply exp(-TE/T2) if T2 is present and finite in params."""
    T2 = params.get('T2')
    TE = scheme_jax.get('TE')
    if T2 is not None and TE is not None:
        t2_factor = jnp.where(jnp.isfinite(T2), jrelaxation.transverse_decay(TE, T2), 1.0)
        return E * t2_factor
    return E


def _g1ball_jax_fn(scheme_jax, params):
    E = jgaussian.ball(scheme_jax['bvalues'], params['lambda_iso'])
    return _apply_t2_weighting(E, scheme_jax, params)


def _c1stick_jax_fn(scheme_jax, params):
    mu_cart = unitsphere2cart_1d_jax(params['mu'])
    # the b-tensor of the scheme (the declared b g g^T of a linear row): right for a linear, planar or spherical encoding
    E = jgaussian.stick_btensor(scheme_jax['btensor_declared'], mu_cart, params['lambda_par'])
    return _apply_t2_weighting(E, scheme_jax, params)


def _g2zeppelin_jax_fn(scheme_jax, params):
    mu_cart = unitsphere2cart_1d_jax(params['mu'])
    E = jgaussian.zeppelin_btensor(
        scheme_jax['btensor_declared'], mu_cart, params['lambda_par'], params['lambda_perp'])
    return _apply_t2_weighting(E, scheme_jax, params)


def _g3temporal_zeppelin_jax_fn(scheme_jax, params):
    """G3TemporalZeppelin: Zeppelin with D_perp(δ,Δ) = λ_inf + A*(ln(Δ/δ)+3/2)/(Δ-δ/3).

    Requires 'delta' and 'Delta' in scheme_jax (PGSE timing).
    Signal: E = exp(-b * (D_perp + (λ_par - D_perp) * (n·μ)²))
    """
    mu_cart = unitsphere2cart_1d_jax(params['mu'])
    E = jgaussian.temporal_zeppelin(
        scheme_jax['bvalues'], scheme_jax['gradient_directions'], mu_cart,
        params['lambda_par'], params['lambda_inf'], params['A'],
        scheme_jax['delta'], scheme_jax['Delta'])
    return _apply_t2_weighting(E, scheme_jax, params)


def _s2sphere_jax_fn(scheme_jax, params):
    E = jsphere.sgp_long_time(scheme_jax['qvalues'], params['diameter'])
    return _apply_t2_weighting(E, scheme_jax, params)


def _c2cylinder_jax_fn(scheme_jax, params):
    mu_cart = unitsphere2cart_1d_jax(params['mu'])
    E = c2cylinder_signal(
        scheme_jax['bvalues'],
        scheme_jax['gradient_directions'],
        scheme_jax['qvalues'],
        mu_cart,
        params['lambda_par'],
        params['diameter'],
    )
    return _apply_t2_weighting(E, scheme_jax, params)


def _make_c4cylinder_jax_fn(model_obj, acquisition_scheme=None):
    """Factory: creates a C4 dispatch fn closed over this instance's constants."""
    D = float(model_obj.diffusion_perpendicular)
    gamma = float(model_obj.gyromagnetic_ratio)

    def _c4cylinder_jax_fn(scheme_jax, params):
        mu_cart = unitsphere2cart_1d_jax(params['mu'])
        E = c4cylinder_signal(
            scheme_jax['bvalues'],
            scheme_jax['gradient_directions'],
            scheme_jax['gradient_strengths'],
            scheme_jax['delta'],
            scheme_jax['Delta'],
            mu_cart,
            params['lambda_par'],
            params['diameter'],
            D,
            gamma,
        )
        return _apply_t2_weighting(E, scheme_jax, params)
    return _c4cylinder_jax_fn


def _make_s4sphere_ogse_jax_fn(model_obj, acquisition_scheme=None):
    """Factory: creates an S4 dispatch fn for JAX GPA sphere signal.

    Dispatch logic (chosen once at factory time):
      - If the scheme has a stored G(t) waveform (_G is not None): use the
        numerical Stepisnik / causal-IIR path (OGSE-compatible).
      - Otherwise: use the closed-form PGSE formula (Balinov/Stepisnik) from
        gradient_strengths + delta + Delta.  This is the common path for
        schemes built with acquisition_scheme_from_bvalues().

    Parameters
    ----------
    model_obj : S4SphereGaussianPhaseApproximation instance
    acquisition_scheme : AcquisitionScheme (optional waveform)

    Returns
    -------
    fn : callable (scheme_jax, params) -> jnp.array (n_m,)
    """
    D     = float(model_obj.diffusion_constant)
    gamma = float(model_obj.gyromagnetic_ratio)

    # Decide path at factory time (Python-level, not inside JIT)
    has_waveform = (acquisition_scheme is not None
                    and hasattr(acquisition_scheme, '_G')
                    and acquisition_scheme._G is not None)

    if has_waveform:
        # Numerical waveform path (OGSE or any G(t))
        def _s4sphere_ogse_jax_fn(scheme_jax, params):
            diameter   = params['diameter']
            G_waveform = scheme_jax['G_waveform']  # (n_m, n_t, 3)
            dt         = scheme_jax['dt']

            def _single_measurement(G_m):
                return jsphere.gaussian_phase_waveform(
                    G_m, dt, diameter, D, gamma=gamma)

            E = jax.vmap(_single_measurement)(G_waveform)  # (n_m,)
            return _apply_t2_weighting(E, scheme_jax, params)

        return _s4sphere_ogse_jax_fn

    else:
        # Closed-form PGSE path (gradient_strengths + delta + Delta)
        def _s4sphere_pgse_jax_fn(scheme_jax, params):
            diameter          = params['diameter']
            gradient_strengths = scheme_jax['gradient_strengths']  # (n_m,)
            delta              = scheme_jax['delta']                # (n_m,)
            Delta              = scheme_jax['Delta']                # (n_m,)

            def _single_meas(g, d, D_big):
                return jsphere.gaussian_phase(
                    g, d, D_big, diameter, D, gamma=gamma)

            E = jax.vmap(_single_meas)(gradient_strengths, delta, Delta)
            return _apply_t2_weighting(E, scheme_jax, params)

        return _s4sphere_pgse_jax_fn


def _make_c3cylinder_jax_fn(model_obj, acquisition_scheme=None):
    """Factory: creates a C3 dispatch fn closed over this instance's alpha table."""
    inner_fn = build_c3cylinder_jax_fn(
        model_obj.number_of_roots,
        model_obj.number_of_functions,
        model_obj.diffusion_perpendicular,
    )

    def _c3cylinder_jax_fn(scheme_jax, params):
        mu_cart = unitsphere2cart_1d_jax(params['mu'])
        E = inner_fn(
            scheme_jax['bvalues'],
            scheme_jax['gradient_directions'],
            scheme_jax['qvalues'],
            scheme_jax['tau'],
            mu_cart,
            params['lambda_par'],
            params['diameter'],
        )
        return _apply_t2_weighting(E, scheme_jax, params)
    return _c3cylinder_jax_fn


def _refuse_waveform_in_sh_route(model_obj, acquisition_scheme):
    """The JAX harmonics route of a Watson or Bingham spread reads each shell's b, delta and Delta (a pulsed gradient's
    scalar description) at the shells' own order (at most 14). A row that plays a gradient waveform is not that signal,
    and its harmonic order (``SD1WatsonDistributed`` and ``SD2BinghamDistributed`` take it from the same truncation
    bound on the NumPy waveform path) is not what this route takes: refused by name."""
    plays = getattr(acquisition_scheme, 'plays_waveform', None)
    if plays is not None and np.any(plays):
        raise NotImplementedError(
            "{}: no JAX route for a scheme with rows that play a gradient waveform ({} of {}): the harmonics route "
            "evaluates a pulsed gradient at its shell's order, not the waveform at the order the truncation bound "
            "asks. Evaluate it on the NumPy path (solver other than 'jax').".format(
                type(model_obj).__name__, int(np.sum(plays)), len(plays)))


def _make_watson_jax_fn(model_obj, acquisition_scheme=None):
    """Factory for SD1WatsonDistributed.

    Uses SH convolution when acquisition_scheme is provided and all inner
    models have JAX RH functions (G1Ball, C1Stick, G2Zeppelin).
    Falls back to numerical hemisphere integration otherwise.
    """
    # the rotational-harmonics route reads every shell as a linear encoding: a scheme with another shape takes the
    # orientation integral over the b-tensor (the inner stick / zeppelin forwards read it)
    linear = acquisition_scheme is None or is_linear_encoding(acquisition_scheme)
    if acquisition_scheme is not None and linear and _all_inner_models_have_rh(model_obj):
        _refuse_waveform_in_sh_route(model_obj, acquisition_scheme)
        return build_watson_sh_jax_fn(model_obj, acquisition_scheme)

    # Numerical fallback
    inner_jax_fns_dict = {}
    for inner_model in model_obj.models:
        model_type = type(inner_model)
        if model_type in _JAX_MODEL_FACTORIES:
            inner_jax_fns_dict[inner_model] = _JAX_MODEL_FACTORIES[model_type](inner_model)
        elif model_type in _JAX_MODEL_FNS:
            inner_jax_fns_dict[inner_model] = _JAX_MODEL_FNS[model_type]
        else:
            raise NotImplementedError(
                "No JAX implementation for inner model {} inside "
                "SD1WatsonDistributed.".format(model_type.__name__)
            )
    rule = None if linear else encoding_shape_rule(model_obj, acquisition_scheme)
    return build_watson_distributed_jax_fn(model_obj, inner_jax_fns_dict, rule)


def _make_bingham_jax_fn(model_obj, acquisition_scheme=None):
    """Factory for SD2BinghamDistributed.

    Uses SH convolution when acquisition_scheme is provided and all inner
    models have JAX RH functions.  Falls back to numerical integration.
    """
    linear = acquisition_scheme is None or is_linear_encoding(acquisition_scheme)
    if acquisition_scheme is not None and linear and _all_inner_models_have_rh(model_obj):
        _refuse_waveform_in_sh_route(model_obj, acquisition_scheme)
        return build_bingham_sh_jax_fn(model_obj, acquisition_scheme)

    inner_jax_fns_dict = {}
    for inner_model in model_obj.models:
        model_type = type(inner_model)
        if model_type in _JAX_MODEL_FACTORIES:
            inner_jax_fns_dict[inner_model] = _JAX_MODEL_FACTORIES[model_type](inner_model)
        elif model_type in _JAX_MODEL_FNS:
            inner_jax_fns_dict[inner_model] = _JAX_MODEL_FNS[model_type]
        else:
            raise NotImplementedError(
                "No JAX implementation for inner model {} inside "
                "SD2BinghamDistributed.".format(model_type.__name__)
            )
    rule = None if linear else encoding_shape_rule(model_obj, acquisition_scheme)
    return build_bingham_distributed_jax_fn(model_obj, inner_jax_fns_dict, rule)


def _s1dot_jax_fn(scheme_jax, params):
    """S1Dot: stationary (non-diffusing) compartment, E = 1."""
    E = jnp.ones_like(scheme_jax['bvalues'])
    return _apply_t2_weighting(E, scheme_jax, params)


def _p2plane_jax_fn(scheme_jax, params):
    """P2 plane (Balinov SGP): 2(1-cos(2 pi q d)) / (2 pi q d)^2, 1 at q=0."""
    E = jplane.sgp_long_time(scheme_jax['qvalues'], params['diameter'])
    return _apply_t2_weighting(E, scheme_jax, params)


def _make_p3plane_jax_fn(model_obj, acquisition_scheme=None):
    """P3 plane (finite-time Callaghan): root sum over xi (cos) and zeta (sin)."""
    D = float(model_obj.Dintra)
    n_roots = model_obj.number_of_roots

    def fn(scheme_jax, params):
        E = jplane.sgp(scheme_jax['qvalues'], scheme_jax['tau'], params['diameter'], D, n_roots)
        return _apply_t2_weighting(E, scheme_jax, params)

    return fn


def _make_occupancy_gated_jax_fn(model_obj, acquisition_scheme=None):
    """Factory for OccupancyGatedModel: base diffusion JAX fn x factor product.

    The gated compartment's signal is the base model's JAX forward multiplied by
    each occupancy-gated factor (transverse relaxation, surface relaxivity).
    Factor-owned parameters (e.g. T2) are withheld from the base call so the base
    does not double-apply them. Factors receive ``mu`` so an orientation-coupled
    factor is applied per micro-orientation inside a dispersed bundle.
    """
    base = model_obj.model
    base_type = type(base)
    if base_type in _JAX_MODEL_FNS:
        base_fn = _JAX_MODEL_FNS[base_type]
    elif base_type in _JAX_MODEL_FACTORIES:
        base_fn = _JAX_MODEL_FACTORIES[base_type](base, acquisition_scheme)
    else:
        raise NotImplementedError(
            "No JAX implementation for base model {} inside "
            "OccupancyGatedModel.".format(base_type.__name__))

    factor_fns = [build_jax_factor(f) for f in model_obj.factors]
    base_names = list(model_obj._base_names)   # base params NOT owned by factors

    def occupancy_gated_fn(scheme_jax, params):
        base_params = {k: params.get(k) for k in base_names}
        E = base_fn(scheme_jax, base_params)
        mu = params.get('mu', getattr(base, 'mu', None))
        mu_cart = unitsphere2cart_1d_jax(mu) if mu is not None else None
        for ffn in factor_fns:
            E = E * ffn(scheme_jax, mu_cart, params)
        return E

    return occupancy_gated_fn


def _make_dd1gamma_jax_fn(model_obj, acquisition_scheme=None):
    """Factory for DD1GammaDistributed(C3 or C4 Cylinder).

    Integrates the cylinder signal over a gamma distribution of diameters
    using a fixed N_QUAD-point quadrature grid.  Gamma PDF weights are
    computed dynamically from (alpha, beta) at each forward call.

    Dispatches on the inner cylinder type:
      C3CylinderCallaghanApproximation  — needs qvalues, tau
      C4CylinderGaussianPhaseApproximation — needs gradient_strengths, delta, Delta
    """
    # Detect inner cylinder type
    inner_c3 = next(
        (m for m in model_obj.models
         if isinstance(m, C3CylinderCallaghanApproximation)), None)
    inner_c4 = next(
        (m for m in model_obj.models
         if isinstance(m, C4CylinderGaussianPhaseApproximation)), None)

    if inner_c3 is None and inner_c4 is None:
        raise NotImplementedError(
            "_make_dd1gamma_jax_fn: no C3 or C4 cylinder found inside "
            "DD1GammaDistributed. models={}".format(
                [type(m).__name__ for m in model_obj.models]))

    # Static quadrature grid over cylinder diameter (compile-time constants)
    _N_QUAD = 64
    _D_MIN, _D_MAX = 0.2e-6, 25.0e-6        # 0.2 µm – 25 µm (diameter, metres)
    _quad_d = jnp.array(
        np.linspace(_D_MIN, _D_MAX, _N_QUAD), dtype=np.float64)

    if inner_c3 is not None:
        # ── C3 Callaghan path ──────────────────────────────────────────────
        _cyl_param_prefix = 'C3CylinderCallaghanApproximation_1_'
        c3_fn = build_c3cylinder_jax_fn(
            inner_c3.number_of_roots,
            inner_c3.number_of_functions,
            inner_c3.diffusion_perpendicular,
        )

        def dd1gamma_jax_fn(scheme_jax, params):
            alpha      = params['DD1Gamma_1_alpha']
            beta       = params['DD1Gamma_1_beta']
            mu_cart    = unitsphere2cart_1d_jax(
                params[_cyl_param_prefix + 'mu'])
            lambda_par = params[_cyl_param_prefix + 'lambda_par']

            _quad_r = _quad_d / 2.0
            log_w = (alpha - 1.0) * jnp.log(_quad_r) - _quad_r / beta
            log_w = log_w - jnp.max(log_w)
            w = jnp.exp(log_w)
            w = w / jnp.sum(w)

            def cyl_at_d(d):
                return c3_fn(
                    scheme_jax['bvalues'],
                    scheme_jax['gradient_directions'],
                    scheme_jax['qvalues'],
                    scheme_jax['tau'],
                    mu_cart, lambda_par, d,
                )

            signals = jax.vmap(cyl_at_d)(_quad_d)
            E = jnp.sum(signals * w[:, None], axis=0)
            T2 = params.get(_cyl_param_prefix + 'T2')
            TE = scheme_jax.get('TE')
            if T2 is not None and TE is not None:
                t2_factor = jnp.where(jnp.isfinite(T2), jrelaxation.transverse_decay(TE, T2), 1.0)
                E = E * t2_factor
            return E

    else:
        # ── C4 Gaussian Phase path ─────────────────────────────────────────
        _cyl_param_prefix = 'C4CylinderGaussianPhaseApproximation_1_'
        _D_perp = float(inner_c4.diffusion_perpendicular)
        _gamma  = float(inner_c4.gyromagnetic_ratio)

        def dd1gamma_jax_fn(scheme_jax, params):
            alpha      = params['DD1Gamma_1_alpha']
            beta       = params['DD1Gamma_1_beta']
            mu_cart    = unitsphere2cart_1d_jax(
                params[_cyl_param_prefix + 'mu'])
            lambda_par = params[_cyl_param_prefix + 'lambda_par']

            _quad_r = _quad_d / 2.0
            log_w = (alpha - 1.0) * jnp.log(_quad_r) - _quad_r / beta
            log_w = log_w - jnp.max(log_w)
            w = jnp.exp(log_w)
            w = w / jnp.sum(w)

            def cyl_at_d(d):
                return c4cylinder_signal(
                    scheme_jax['bvalues'],
                    scheme_jax['gradient_directions'],
                    scheme_jax['gradient_strengths'],
                    scheme_jax['delta'],
                    scheme_jax['Delta'],
                    mu_cart, lambda_par, d,
                    _D_perp, _gamma,
                )

            signals = jax.vmap(cyl_at_d)(_quad_d)
            E = jnp.sum(signals * w[:, None], axis=0)
            T2 = params.get(_cyl_param_prefix + 'T2')
            TE = scheme_jax.get('TE')
            if T2 is not None and TE is not None:
                t2_factor = jnp.where(jnp.isfinite(T2), jrelaxation.transverse_decay(TE, T2), 1.0)
                E = E * t2_factor
            return E

    return dd1gamma_jax_fn


def _make_dd2poisson_jax_fn(model_obj, acquisition_scheme=None):
    """Factory for DD2PoissonDistributed(C3CylinderCallaghanApproximation).

    DD2Poisson is Gamma(alpha=mu/BETA_SCALING, scale=BETA_SCALING) where
    BETA_SCALING = 1 µm.  Single free parameter: mu = mean diameter (metres).

    params keys expected (local names, SI units):
        'C3CylinderCallaghanApproximation_1_mu'        — [theta, phi] rad
        'C3CylinderCallaghanApproximation_1_lambda_par' — m²/s
        'DD2Poisson_1_mean_diameter'                   — mean diameter, metres
    """
    inner_c3 = next((m for m in model_obj.models
                     if isinstance(m, C3CylinderCallaghanApproximation)), None)
    if inner_c3 is None:
        raise NotImplementedError(
            "_make_dd2poisson_jax_fn: no C3 cylinder found inside DD2PoissonDistributed (the Poisson diameter "
            "integral has the C3 cylinder only). models={}".format([type(m).__name__ for m in model_obj.models]))
    c3_fn = build_c3cylinder_jax_fn(
        inner_c3.number_of_roots,
        inner_c3.number_of_functions,
        inner_c3.diffusion_perpendicular,
    )

    _N_QUAD = 64
    _D_MIN, _D_MAX = 0.2e-6, 25.0e-6
    _quad_d = jnp.array(
        np.linspace(_D_MIN, _D_MAX, _N_QUAD), dtype=np.float64)
    _BETA = np.float64(1e-6)   # fixed scale = 1 µm (Poisson parameterization)

    def dd2poisson_jax_fn(scheme_jax, params):
        mu_diam    = params['DD2Poisson_1_mean_diameter']   # mean diameter (m)
        mu_cart    = unitsphere2cart_1d_jax(
            params['C3CylinderCallaghanApproximation_1_mu'])
        lambda_par = params[
            'C3CylinderCallaghanApproximation_1_lambda_par']

        # Gamma(alpha=mu/BETA, scale=BETA) PDF weights — over RADII r = d/2.
        # Analytical model: stats.gamma(alpha, scale=BETA) over radii,
        # diameter = 2*r.  Evaluate PDF at r = _quad_d / 2.
        alpha = mu_diam / _BETA
        _quad_r = _quad_d / 2.0
        log_w = (alpha - 1.0) * jnp.log(_quad_r) - _quad_r / _BETA
        log_w = log_w - jnp.max(log_w)
        w = jnp.exp(log_w)
        w = w / jnp.sum(w)

        def c3_at_d(d):
            return c3_fn(
                scheme_jax['bvalues'],
                scheme_jax['gradient_directions'],
                scheme_jax['qvalues'],
                scheme_jax['tau'],
                mu_cart, lambda_par, d,
            )

        signals = jax.vmap(c3_at_d)(_quad_d)  # (N_QUAD, N_meas)
        E = jnp.sum(signals * w[:, None], axis=0)
        # T2 is diameter-independent: apply AFTER the diameter integral.
        T2 = params.get('C3CylinderCallaghanApproximation_1_T2')
        TE = scheme_jax.get('TE')
        if T2 is not None and TE is not None:
            t2_factor = jnp.where(jnp.isfinite(T2), jrelaxation.transverse_decay(TE, T2), 1.0)
            E = E * t2_factor
        return E

    return dd2poisson_jax_fn


def checked_compartment_exponent(signal, name):
    """Real effective-medium -log(E), checked also under JIT on CPU/GPU.

    A runtime callback raises CompartmentSignalDomainError for underflowed,
    negative or nonfinite restricted signals. Gaussian pools use exponents
    directly, so valid high attenuation never enters this domain check.
    """
    from ..signal_models.exchange_models import CompartmentSignalDomainError
    def raise_domain():
        raise CompartmentSignalDomainError(
            f'{name}: effective-medium -log(E) requires finite E > 0')
    def fail(_):
        jax.debug.callback(raise_domain)
        return jnp.zeros_like(signal)
    return jax.lax.cond(jnp.all(jnp.isfinite(signal) & (signal > 0)),
                        lambda _: -jnp.log(signal), fail, operand=None)


def _resolve_karger_diffusion_fn(sub_model, karger_model, acquisition_scheme):
    """Diffusion-only JAX fn + relaxation keys for one Karger sub-model.

    Returns ``(diff_fn, T2_key, T1_key)`` where ``diff_fn(scheme_jax, params)``
    is the sub-model's diffusion-only signal. Mirrors NumPy ``_sub_kwargs``: an
    OccupancyGatedModel is unwrapped to its *base* diffusion model (so no
    relaxation factor is applied), and the base's diffusion params are mapped
    from the Karger combined namespace via ``_inverted_parameter_map``. The
    per-pool ``…_T2`` / ``…_T1`` combined keys are returned for the propagator
    (None when the pool has no such parameter).
    """
    from ..signal_models.attenuation import OccupancyGatedModel
    inv = karger_model._inverted_parameter_map
    if isinstance(sub_model, OccupancyGatedModel):
        base = sub_model.model
        diff_param_names = list(sub_model._base_names)
    else:
        base = sub_model
        diff_param_names = [p for p in sub_model.parameter_ranges
                            if p not in ('T2', 'T1')]
    base_type = type(base)
    if base_type in _JAX_MODEL_FNS:
        base_fn = _JAX_MODEL_FNS[base_type]
    elif base_type in _JAX_MODEL_FACTORIES:
        base_fn = _JAX_MODEL_FACTORIES[base_type](base, acquisition_scheme)
    else:
        raise NotImplementedError(
            "No JAX implementation for Karger sub-model base {}.".format(
                base_type.__name__))
    key_map = {p: inv[(sub_model, p)] for p in diff_param_names}
    T2_key = inv.get((sub_model, 'T2'))
    T1_key = inv.get((sub_model, 'T1'))

    def exponent_fn(scheme_jax, params):
        p = {name: params[key] for name, key in key_map.items()}
        if base_type is G1Ball:
            return scheme_jax['bvalues'] * p['lambda_iso']
        if base_type in (C1Stick, G2Zeppelin):
            axis = unitsphere2cart_1d_jax(p['mu'])
            B = scheme_jax['btensor']
            along = jnp.einsum('i,mij,j->m', axis, B, axis)
            if base_type is C1Stick:
                return p['lambda_par'] * along
            return (p['lambda_perp'] * jnp.trace(B, axis1=-2, axis2=-1)
                    + (p['lambda_par'] - p['lambda_perp']) * along)
        return checked_compartment_exponent(base_fn(scheme_jax, p), base_type.__name__)
    return exponent_fn, T2_key, T1_key


def _make_karger_matrix_jax_fn(model_obj, acquisition_scheme):
    """Relaxation-coupled (and finite-RF) Kärger via the dimension-agnostic
    matrix-exponential propagator — the general path.

    Model is two-pool (matching NumPy X0GeneralizedKarger); the propagator is
    N-agnostic (issue #7 / the N-pool model issue). Each sub-model is evaluated
    diffusion-only (R_i = -log E_i -> D_i_eff = R_i / b); per-compartment T2/T1
    are read from the namespace and folded into the SE/STE propagator, which is
    vmapped over measurements. b0 measurements are normalised to 1.
    """
    # Physics guard: the JAX propagator assumes instantaneous RF (tau=0). No
    # standard scheme constructor sets finite RF durations, but if one is present
    # the NumPy propagator models it and JAX would silently ignore it -> refuse
    # rather than misrepresent. (See NumPy X0GeneralizedKarger.__call__.)
    for _tau in ('tau_exc', 'tau_180', 'tau_90'):
        _v = getattr(acquisition_scheme, _tau, None)
        if _v is not None and np.any(np.asarray(_v, dtype=float) > 0):
            raise NotImplementedError(
                "solver='jax' Karger relaxation path assumes instantaneous RF, "
                "but the scheme has finite {} > 0 (modelled only by the NumPy "
                "propagator). Use solver='brute2fine'.".format(_tau))

    intra_fn, intra_T2k, intra_T1k = _resolve_karger_diffusion_fn(
        model_obj.model_intra, model_obj, acquisition_scheme)
    extra_fn, extra_T2k, extra_T1k = _resolve_karger_diffusion_fn(
        model_obj.model_extra, model_obj, acquisition_scheme)
    has_TM = getattr(acquisition_scheme, 'TM', None) is not None
    INF = 1e10
    B0_THRESH = 1e3   # b < this -> b0, signal normalised to 1 (NumPy convention)

    def _T(params, key):
        if key is None:
            return INF
        v = params.get(key)
        if v is None:
            return INF
        return jnp.where(jnp.isfinite(v), v, INF)

    def fn(scheme_jax, params):
        b = scheme_jax['bvalues']
        Delta = scheme_jax['Delta']
        f = params['f']
        K = jexchange.exchange_matrix(params['kappa'], f)
        M0 = jnp.array([f, 1.0 - f])

        Ri = intra_fn(scheme_jax, params)
        Re = extra_fn(scheme_jax, params)
        bpos = jnp.maximum(b, 1.0)
        D = jnp.stack([Ri / bpos, Re / bpos], axis=-1)         # (n_m, 2)
        T2 = jnp.array([_T(params, intra_T2k), _T(params, extra_T2k)])
        T1 = jnp.array([_T(params, intra_T1k), _T(params, extra_T1k)])

        if has_TM:
            TM = scheme_jax['tau_par']                          # per-measurement
            delta = scheme_jax['delta']
            E = jax.vmap(lambda Dm, bm, dm, tm: jexchange.stimulated_echo_signal(
                K, M0, Dm, T2, T1, bm, dm, tm, dm))(D, b, delta, TM)
        else:
            te = scheme_jax.get('TE')
            te = (2.0 * Delta) if te is None else te            # fallback 2*Delta
            dt = te / 2.0                                       # instantaneous RF
            E = jax.vmap(lambda Dm, bm, dtm: jexchange.spin_echo_signal(
                K, M0, Dm, T2, T1, bm, dtm, dtm))(D, b, dt)
        return jnp.where(b < B0_THRESH, 1.0, E)
    return fn


def _make_karger_waveform_jax_fn(model_obj, acquisition_scheme, double):
    """The JAX twin of the NumPy model's filter-exchange route (``exchange_models._waveform_signal``): each row of each
    filter-exchange sequence by :func:`dmipy_analytic.jax.exchange.karger_waveform` along the row's effective gradient,
    the pools' diffusivities along the row's direction from the sub-models' dephasing exponents, any per-pool T2 / T1
    from the namespace, the pathway amplitude left out."""
    intra_fn, intra_T2k, intra_T1k = _resolve_karger_diffusion_fn(model_obj.model_intra, model_obj, acquisition_scheme)
    extra_fn, extra_T2k, extra_T1k = _resolve_karger_diffusion_fn(model_obj.model_extra, model_obj, acquisition_scheme)
    blocks = []
    for seq, rows in double:
        stored = ~np.asarray(seq.rf.transverse_gate(seq.n_t, seq.dt), dtype=bool)
        blocks.append((jnp.asarray(np.asarray(seq.G_eff, np.float64)), float(seq.dt), stored, np.asarray(rows)))

    def _T(params, key):
        v = None if key is None else params.get(key)
        return jnp.inf if v is None else v

    def fn(scheme_jax, params):
        params = model_obj.add_linked_parameters_to_parameters(params)
        b = scheme_jax['bvalues']
        f = params['f']
        K = jexchange.exchange_matrix(params['kappa'], f)
        M0 = jnp.stack([f, 1.0 - f])
        Ri = intra_fn(scheme_jax, params)
        Re = extra_fn(scheme_jax, params)
        D = jnp.where((b > 0)[:, None], jnp.stack([Ri, Re], axis=-1) / jnp.maximum(b, 1e-300)[:, None], 0.0)
        T2 = jnp.stack([_T(params, intra_T2k), _T(params, extra_T2k)])
        T1 = jnp.stack([_T(params, intra_T1k), _T(params, extra_T1k)])
        E = jnp.zeros(b.shape[0], dtype=D.dtype)
        for G, dt, stored, rows in blocks:
            sig = jax.vmap(lambda g, d: jexchange.karger_waveform(g, dt, d, K, M0, stored=stored, T2=T2, T1=T1))(
                G, D[rows])
            E = E.at[rows].set(sig)
        return E
    return fn


def _make_x1karger_jax_fn(model_obj, acquisition_scheme=None):
    """Factory for X0GeneralizedKarger.

    No relaxation / instantaneous RF -> fast scalar Kärger eigenvalue formula,
    dispatched on the sub-model pair (Ball+Ball, S4Sphere+Ball, oriented
    Stick/Zeppelin). With a compartment-wise T2/T1 add-on (via
    OccupancyGatedModel), relaxation and exchange do not factor -> route to the
    general matrix-exponential propagator (``_make_karger_matrix_jax_fn``), which
    handles arbitrary JAX-supported sub-models. See issue #7.
    """
    from ..signal_models.attenuation import OccupancyGatedModel
    from ..signal_models.exchange_models import _double_encodings

    double = _double_encodings(acquisition_scheme) if acquisition_scheme is not None else []
    if double:
        return _make_karger_waveform_jax_fn(model_obj, acquisition_scheme, double)

    has_relaxation_addon = (
        isinstance(model_obj.model_intra, OccupancyGatedModel)
        or isinstance(model_obj.model_extra, OccupancyGatedModel)
        or any(k == 'T2' or k == 'T1' or k.endswith('_T2') or k.endswith('_T1')
               for k in model_obj.parameter_ranges)
    )
    if has_relaxation_addon:
        return _make_karger_matrix_jax_fn(model_obj, acquisition_scheme)

    intra_type = type(model_obj.model_intra)
    extra_type = type(model_obj.model_extra)

    # ── Variant 1: Ball + Ball ──────────────────────────────────────────────
    if intra_type is G1Ball and extra_type is G1Ball:
        def _ball_ball_jax_fn(scheme_jax, params):
            E = karger_isotropic_signal(
                scheme_jax['bvalues'],
                scheme_jax['delta'],
                scheme_jax['Delta'],
                params['G1Ball_1_lambda_iso'],
                params['G1Ball_2_lambda_iso'],
                params['f'],
                params['kappa'],
            )
            # Pure diffusion+exchange fast path (no relaxation). Coupled
            # relaxation-exchange is only available on the NumPy propagator.
            return E
        return _ball_ball_jax_fn

    # ── Variant 2: S4Sphere + G1Ball (SANDIX / EXCHANGE-IMPULSED) ──────────
    if intra_type is S4SphereGaussianPhaseApproximation and extra_type is G1Ball:
        # Build S4 closure with precomputed roots; T2 handled by parent.
        s4_jax_fn = _make_s4sphere_ogse_jax_fn(model_obj.model_intra, acquisition_scheme)
        sphere_param = [k for k in model_obj.parameter_ranges
                        if 'diameter' in k][0]
        ball_param   = [k for k in model_obj.parameter_ranges
                        if 'lambda_iso' in k][0]

        def _sphere_ball_jax_fn(scheme_jax, params):
            # Sub-model signals (no T2 — parent applies it)
            E_intra = s4_jax_fn(scheme_jax, {'diameter': params[sphere_param]})
            Ri = checked_compartment_exponent(E_intra, 'S4SphereGaussianPhaseApproximation')
            Re = scheme_jax['bvalues'] * params[ball_param]
            t_d = jexchange.diffusion_time(scheme_jax['delta'], scheme_jax['Delta'])
            E = jexchange.karger(Ri, Re, params['kappa'], params['f'], t_d)
            return E
        return _sphere_ball_jax_fn

    # ── Variant 3: oriented Stick + Zeppelin ────────────────────────────────
    if not (intra_type is C1Stick and extra_type is G2Zeppelin):
        raise NotImplementedError(
            f"No JAX route for X0GeneralizedKarger of {intra_type.__name__} and {extra_type.__name__}: the closed "
            "Karger form is wired for G1Ball with G1Ball, S4SphereGaussianPhaseApproximation with G1Ball, and "
            "C1Stick with G2Zeppelin.")
    names = {(m, p): prefix + p
             for prefix, m in zip(model_obj.model_names, model_obj.models)
             for p in m.parameter_ranges}
    stick_parallel = names[(model_obj.model_intra, 'lambda_par')]
    zeppelin_parallel = names[(model_obj.model_extra, 'lambda_par')]
    zeppelin_perpendicular = names[(model_obj.model_extra, 'lambda_perp')]

    def _anisotropic_jax_fn(scheme_jax, params):
        # The tortuosity link sets the zeppelin's perpendicular diffusivity from its parallel one.
        params = model_obj.add_linked_parameters_to_parameters(params)
        mu_cart = unitsphere2cart_1d_jax(params['mu'])
        E = karger_signal(
            scheme_jax['bvalues'],
            scheme_jax['delta'],
            scheme_jax['Delta'],
            scheme_jax['gradient_directions'],
            mu_cart,
            params[stick_parallel],
            params[zeppelin_parallel],
            params[zeppelin_perpendicular],
            params['f'],
            params['kappa'],
        )
        return E
    return _anisotropic_jax_fn


# Simple models: no per-instance constants needed
_JAX_MODEL_FNS = {
    G1Ball: _g1ball_jax_fn,
    C1Stick: _c1stick_jax_fn,
    G2Zeppelin: _g2zeppelin_jax_fn,
    G3TemporalZeppelin: _g3temporal_zeppelin_jax_fn,
    S2SphereStejskalTannerApproximation: _s2sphere_jax_fn,
    C2CylinderStejskalTannerApproximation: _c2cylinder_jax_fn,
    S1Dot: _s1dot_jax_fn,
    P2PlaneStejskalTannerApproximation: _p2plane_jax_fn,
}

# Models that need a per-instance factory (have instance-level constants)
_JAX_MODEL_FACTORIES = {
    C3CylinderCallaghanApproximation: _make_c3cylinder_jax_fn,
    C4CylinderGaussianPhaseApproximation: _make_c4cylinder_jax_fn,
    S4SphereGaussianPhaseApproximation: _make_s4sphere_ogse_jax_fn,
    X1KargerModel: _make_x1karger_jax_fn,
    SD1WatsonDistributed: _make_watson_jax_fn,
    SD2BinghamDistributed: _make_bingham_jax_fn,
    DD1GammaDistributed: _make_dd1gamma_jax_fn,
    DD2PoissonDistributed: _make_dd2poisson_jax_fn,
    OccupancyGatedModel: _make_occupancy_gated_jax_fn,
    P3PlaneCallaghanApproximation: _make_p3plane_jax_fn,
    # SD1WatsonDistributed / SD2BinghamDistributed (mapped above) auto-detect a
    # gated EA compartment: its inner model lacks a JAX RH fn, so the watson/
    # bingham factories fall to the numerical per-orientation path that applies
    # the occupancy-gated factors per micro-orientation.
}


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Spherical-mean dispatch (for MultiCompartmentSphericalMeanModel)
# ---------------------------------------------------------------------------

def _g1ball_sm_fn(shell_bvals_jax, params):
    """G1Ball spherical mean: same as signal (isotropic)."""
    return jgaussian.ball(shell_bvals_jax, params['lambda_iso'])


def _c1stick_sm_fn(shell_bvals_jax, params):
    """C1Stick spherical mean (analytical)."""
    return jgaussian.stick_powder_average(shell_bvals_jax, params['lambda_par'])


def _g2zeppelin_sm_fn(shell_bvals_jax, params):
    """G2Zeppelin spherical mean (analytical)."""
    return jgaussian.zeppelin_powder_average(
        shell_bvals_jax, params['lambda_par'], params['lambda_perp'])


def _dot_sm_fn(shell_bvals_jax, params):
    return jnp.ones_like(shell_bvals_jax)


# Spherical mean models indexed by class; no orientation params needed.
_JAX_SM_MODEL_FNS = {
    G1Ball:     _g1ball_sm_fn,
    C1Stick:    _c1stick_sm_fn,
    G2Zeppelin: _g2zeppelin_sm_fn,
    S1Dot:     _dot_sm_fn,
}


def _make_nexi_sm_jax_fn(model, acquisition_scheme):
    if acquisition_scheme.shell_delta is None or acquisition_scheme.shell_Delta is None:
        raise ValueError('NEXI requires PGSE delta and Delta')
    mask = ~acquisition_scheme.shell_b0_mask
    delta = jnp.asarray(acquisition_scheme.shell_delta[mask])
    big_delta = jnp.asarray(acquisition_scheme.shell_Delta[mask])
    nodes = jnp.asarray(model.cos_theta)
    weights = jnp.asarray(model.quadrature_weights)

    def forward(bvalues, params):
        return nexi_spherical_mean(bvalues, delta, big_delta,
                                   params['D_i'], params['D_e'], params['f'],
                                   params['t_ex'], nodes, weights)

    return forward


def _make_s4sphere_sm_jax_fn(model, acquisition_scheme):
    """S4 spherical mean: the sphere is isotropic, so its spherical mean is its
    Gaussian-phase signal on the shell's PGSE (gradient strength, delta, Delta)."""
    if (acquisition_scheme.shell_gradient_strengths is None
            or acquisition_scheme.shell_delta is None
            or acquisition_scheme.shell_Delta is None):
        raise ValueError('The spherical-mean sphere requires a PGSE scheme '
                         '(gradient strength, delta and Delta per shell)')
    mask = ~acquisition_scheme.shell_b0_mask
    g = jnp.asarray(acquisition_scheme.shell_gradient_strengths[mask])
    delta = jnp.asarray(acquisition_scheme.shell_delta[mask])
    big_delta = jnp.asarray(acquisition_scheme.shell_Delta[mask])
    D = float(model.diffusion_constant)
    gamma = float(model.gyromagnetic_ratio)

    def forward(bvalues, params):
        return jax.vmap(lambda g_, d_, D_: jsphere.gaussian_phase(
            g_, d_, D_, params['diameter'], D, gamma=gamma))(
                g, delta, big_delta)

    return forward


def _make_transverse_sm_jax_fn(model, acquisition_scheme):
    """A base spherical mean times one transverse-relaxation factor.

    Other factor combinations require their own spherical-mean lowering;
    refuse them explicitly rather than ignoring a factor.
    """
    if (len(model.factors) != 1
            or type(model.factors[0]) is not TransverseRelaxation):
        raise NotImplementedError('JAX gated spherical mean requires exactly '
                                  'one TransverseRelaxation factor')
    if acquisition_scheme.TE is None:
        raise ValueError('T2 spherical mean requires TE')
    base = model.model
    base_type = type(base)
    if base_type in _JAX_SM_MODEL_FACTORIES:
        base_fn = _JAX_SM_MODEL_FACTORIES[base_type](base, acquisition_scheme)
    elif base_type in _JAX_SM_MODEL_FNS:
        base_fn = _JAX_SM_MODEL_FNS[base_type]
    else:
        raise NotImplementedError(f'No JAX spherical mean for {base_type.__name__}')
    sms = acquisition_scheme.spherical_mean_scheme
    # Preserve transverse occupancy for stimulated echoes as well as PGSE TE.
    tau = sms.tau_perp if sms.tau_perp is not None else sms.TE
    transverse_time = jnp.asarray(tau)[~acquisition_scheme.shell_b0_mask]
    base_names = [p for p in base.parameter_ranges if p != 'mu']

    def forward(bvalues, params):
        base_params = {p: params[p] for p in base_names}
        return base_fn(bvalues, base_params) * jnp.exp(-transverse_time / params['T2'])

    return forward


def _make_karger_sm_jax_fn(model, acquisition_scheme):
    """Spherical mean of :class:`X0GeneralizedKarger` (the Karger exchange of
    a Stick with a Zeppelin, or of two Balls): the narrow-pulse Karger signal
    averaged over the angle between gradient and fibre by the same 32-point
    Gauss-Legendre rule in ``u = cos(theta)`` on ``[0, 1]`` as the NumPy
    model's ``rotational_harmonics_representation`` (its l = 0 coefficient
    over ``2 sqrt(pi)``), at each shell's own delta and Delta.

    The kernel is the narrow-pulse two-pool Karger form of Jelescu et al.
    (2022), NeuroImage 256, 119277, Eqs. 3-5 (= Olesen et al. 2022, NeuroImage
    251, 118976, Eqs. 4-6), with ``t = Delta - delta/3``. With a Zeppelin as
    the extra-neurite pool it is the anisotropic extension that Olesen et al.
    name (Sec. 2.1.1) but do not publish (``docs/exchange_model_audit.md``,
    section 7); it equals published NEXI/SMEX only when the Zeppelin is
    isotropic. Pulse-timing and relaxation variants of the model (finite
    pulses on a waveform, OccupancyGatedModel sub-models) have no
    spherical-mean JAX route and are refused.
    """
    if acquisition_scheme.shell_delta is None or acquisition_scheme.shell_Delta is None:
        raise ValueError('The Karger spherical mean requires PGSE delta and Delta per shell')
    intra_type = type(model.model_intra)
    extra_type = type(model.model_extra)
    mask = ~acquisition_scheme.shell_b0_mask
    delta = jnp.asarray(acquisition_scheme.shell_delta[mask])
    big_delta = jnp.asarray(acquisition_scheme.shell_Delta[mask])
    if intra_type is G1Ball and extra_type is G1Ball:
        def ball_ball(bvalues, params):
            return karger_isotropic_signal(
                bvalues, delta, big_delta, params['G1Ball_1_lambda_iso'],
                params['G1Ball_2_lambda_iso'], params['f'], params['kappa'])
        return ball_ball
    if not (intra_type is C1Stick and extra_type is G2Zeppelin):
        raise NotImplementedError(
            f"No JAX spherical mean for X0GeneralizedKarger of {intra_type.__name__} and "
            f"{extra_type.__name__}: wired for C1Stick with G2Zeppelin and G1Ball with G1Ball.")
    names = {(m, p): prefix + p
             for prefix, m in zip(model.model_names, model.models)
             for p in m.parameter_ranges}
    stick_parallel = names[(model.model_intra, 'lambda_par')]
    zeppelin_parallel = names[(model.model_extra, 'lambda_par')]
    zeppelin_perpendicular = names[(model.model_extra, 'lambda_perp')]
    n_quad = 32
    xi, omega = np.polynomial.legendre.leggauss(n_quad)
    u = (xi + 1.0) / 2.0
    weights = jnp.asarray(omega / 2.0)
    directions = jnp.asarray(np.column_stack(
        [np.sqrt(np.maximum(1.0 - u ** 2, 0.0)), np.zeros(n_quad), u]))
    z_axis = jnp.asarray([0.0, 0.0, 1.0])
    n_shells = int(np.sum(mask))

    def stick_zeppelin(bvalues, params):
        params = model.add_linked_parameters_to_parameters(params)
        E = karger_signal(
            jnp.repeat(bvalues, n_quad), jnp.repeat(delta, n_quad),
            jnp.repeat(big_delta, n_quad), jnp.tile(directions, (n_shells, 1)),
            z_axis, params[stick_parallel], params[zeppelin_parallel],
            params[zeppelin_perpendicular], params['f'], params['kappa'])
        return E.reshape(n_shells, n_quad) @ weights
    return stick_zeppelin


_JAX_SM_MODEL_FACTORIES = {X1NEXI: _make_nexi_sm_jax_fn,
                           X0GeneralizedKarger: _make_karger_sm_jax_fn,
                           OccupancyGatedModel: _make_transverse_sm_jax_fn,
                           S4SphereGaussianPhaseApproximation:
                               _make_s4sphere_sm_jax_fn}


def build_mc_sm_forward_fn(model, acquisition_scheme, broadcast=True):
    """Build a jax.jit-compiled forward function for
    MultiCompartmentSphericalMeanModel.

    Parameters
    ----------
    model : MultiCompartmentSphericalMeanModel
    acquisition_scheme : DmipyAcquisitionScheme
    broadcast : bool
        If True (default) the per-shell signal is broadcast to all measurements,
        giving shape (N_meas,) for comparison against full-measurement data.
        If False, returns the per-shell signal (N_shells,) -- which is what the
        spherical-mean FIT needs, since it reduces the data to per-shell means
        (estimate_spherical_mean_multi_shell).  Broadcasting the model to N_meas
        while the data is (N_shells,) is a shape mismatch in the loss.

    Returns
    -------
    forward_fn : callable
        forward_fn(params_scaled) -> jnp.array, shape (N_meas,) if broadcast
        else (N_shells,).
    """
    for m in model.models:
        if type(m) not in set(_JAX_SM_MODEL_FNS) | set(_JAX_SM_MODEL_FACTORIES):
            raise NotImplementedError(
                "No JAX spherical mean implementation for model {} ({}). "
                "Add it to _JAX_SM_MODEL_FNS or _JAX_SM_MODEL_FACTORIES in "
                "multicompartment_jax.py.".format(m.__class__.__name__, type(m))
            )

    dispatch = _build_dispatch(model, acquisition_scheme, spherical_mean=True)
    N_shells   = acquisition_scheme.N_shells
    b0_mask    = acquisition_scheme.shell_b0_mask
    non_b0_idx = np.where(~b0_mask)[0]           # static indices into shell array
    shell_bvals_non_b0 = jnp.array(
        acquisition_scheme.shell_bvalues[~b0_mask])   # (N_non_b0,), static
    is_multi   = model.N_models > 1
    # Static mapping from measurement → shell index for broadcasting
    shell_indices_jax = jnp.array(acquisition_scheme.shell_indices)  # (N_meas,)
    b0_idx = np.where(b0_mask)[0]
    has_relaxation = any(type(m) is OccupancyGatedModel for m in model.models)
    if has_relaxation:
        sms = acquisition_scheme.spherical_mean_scheme
        tau = sms.tau_perp if sms.tau_perp is not None else sms.TE
        b0_transverse_time = jnp.asarray(tau)[b0_idx]

    def sm_forward_fn(params_scaled):
        non_b0_signal = jnp.zeros(len(non_b0_idx))
        b0_signal = jnp.zeros(len(b0_idx))
        for entry in dispatch:
            model_params  = _extract_params_jax(params_scaled, entry['param_slices'])
            # Call the SM function (uses shell bvalues, no orientation)
            compartment_sm = entry['jax_fn'](shell_bvals_non_b0, model_params)
            vf = entry['vf'](params_scaled) if is_multi else jnp.array(1.0)
            non_b0_signal = non_b0_signal + vf * compartment_sm
            if has_relaxation:
                b0_decay = (jnp.exp(-b0_transverse_time / model_params['T2'])
                            if entry['model_type'] is OccupancyGatedModel
                            else jnp.ones(len(b0_idx)))
                b0_signal = b0_signal + vf * b0_decay

        # Diffusion-only b0 is unity; gated b0 carries its compartmental decay.
        signal_shells = jnp.ones(N_shells)
        signal_shells = signal_shells.at[non_b0_idx].set(non_b0_signal)
        if has_relaxation:
            signal_shells = signal_shells.at[b0_idx].set(b0_signal)
        # (N_meas,) broadcast for full-data comparison, or (N_shells,) for the
        # spherical-mean fit (data is per-shell means).
        return signal_shells[shell_indices_jax] if broadcast else signal_shells

    return jax.jit(sm_forward_fn)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_mc_forward_fn(model, acquisition_scheme):
    """Build a jax.jit-compiled forward function for a MultiCompartmentModel.

    Parameters
    ----------
    model : MultiCompartmentModel
        Must only contain models present in _JAX_MODEL_FNS. Raises
        NotImplementedError otherwise.
    acquisition_scheme : DmipyAcquisitionScheme

    Returns
    -------
    forward_fn : callable
        Signature: forward_fn(params_scaled) -> jnp.array, shape (N_meas,)
        where params_scaled is a 1-D jnp.array in SI units (same layout as
        model.scales_for_optimization * normalized_params).
    """
    from ..core.modeling_framework import MultiCompartmentSphericalMeanModel
    if isinstance(model, MultiCompartmentSphericalMeanModel):
        raise NotImplementedError(
            "build_mc_forward_fn: {} is a spherical-mean model (it fits the per-shell mean, not the "
            "per-measurement signal); use build_mc_sm_forward_fn.".format(type(model).__name__))
    # Cylinder models use bessel_jn / Van Gelderen sums that overflow float32.
    # Enable x64 globally when any cylinder model is present so that the JIT
    # function is compiled in float64 mode. Ball/Stick/Zeppelin/CSD models
    # don't trigger this path and continue to run in the default precision.
    _FLOAT64_REQUIRED = {
        C2CylinderStejskalTannerApproximation,
        C3CylinderCallaghanApproximation,
        C4CylinderGaussianPhaseApproximation,
        DD1GammaDistributed,   # wraps C3 internally via vmap
        DD2PoissonDistributed,  # wraps C3 internally via vmap
    }
    if any(type(m) in _FLOAT64_REQUIRED for m in model.models):
        jax.config.update("jax_enable_x64", True)

    # Validate all models have JAX implementations
    _all_jax_models = set(_JAX_MODEL_FNS) | set(_JAX_MODEL_FACTORIES)
    for m in model.models:
        if type(m) not in _all_jax_models:
            raise NotImplementedError(
                "No JAX implementation for model {} ({}). "
                "Port it in Phase 5 by adding a JAX function to "
                "dmipy/jax/signal_models_jax.py and registering it in "
                "_JAX_MODEL_FNS.".format(m.__class__.__name__, type(m))
            )

    # --- Pre-compute static dispatch table at factory time (Python, not JAX) --
    # Build slice info: for each compartment, which indices in params_scaled
    # correspond to its parameters and (if multi-compartment) its vf.
    dispatch = _build_dispatch(model, acquisition_scheme)
    scheme_jax = scheme_to_jax(acquisition_scheme)
    N_meas = acquisition_scheme.number_of_measurements
    is_multi = model.N_models > 1

    # Per-compartment S0 scale factors (baked into closure as compile-time constants)
    if hasattr(model, 'S0_responses'):
        rho_list = [float(r) for r in model.S0_responses]
    else:
        rho_list = [1.0] * model.N_models

    # --- Static indices for global parameters (T1, eta) ---------------------
    name_to_start = {}
    idx = 0
    for param_name, card in model.parameter_cardinality.items():
        name_to_start[param_name] = idx
        idx += card

    has_eta = 'eta' in model.parameter_cardinality
    has_S0_global = 'S0_global' in model.parameter_cardinality
    eta_idx = name_to_start.get('eta')
    S0_global_idx = name_to_start.get('S0_global')

    # --- single-TE b0 normalisation of the MODEL --------------------------
    # The fit normalises the DATA by its measured b0 when (single TE, no
    # S0_tissue, no T2 fit); see MultiCompartmentModel.fit. Standard diffusion
    # models satisfy E(b0)=1 by construction, so for them this is a no-op. But a
    # b-INDEPENDENT attenuation factor (e.g. the extra-axonal surface-relaxivity
    # weight W = exp(-rho (S/V) . TE)) makes E(b0) = f + (1-f)W != 1, so the
    # un-normalised model would be compared against b0-normalised data on a
    # different scale -- biasing the recovered microstructure. In a single-TE
    # experiment the b-independent amplitude is degenerate with S0 and only the
    # b0-normalised (relative IA<->EA) reshaping is identifiable, so we divide
    # the model by its own b0 here to match the data convention exactly.
    has_T2 = any(p.endswith('_T2') for p in model.parameter_cardinality)
    _TE = getattr(acquisition_scheme, 'TE', None)
    _single_TE = _TE is None or len(np.unique(np.atleast_1d(_TE))) == 1
    _has_S0_tissue = getattr(model, 'S0_tissue_responses', None) is not None
    normalize_b0 = (_single_TE and not has_S0_global and not has_eta
                    and not has_T2 and not _has_S0_tissue)
    b0_idx_jax = jnp.array(np.where(acquisition_scheme.b0_mask)[0]) \
        if normalize_b0 else None

    # Capture dispatch and scheme_jax in closure; they are Python-level static.
    def forward_fn(params_scaled):
        """params_scaled : 1-D jnp.array, SI units, layout matching
        model.scales_for_optimization."""
        signal = jnp.zeros(N_meas)
        for i, entry in enumerate(dispatch):
            # Extract this compartment's parameter dict from the flat vector.
            model_params = _extract_params_jax(params_scaled, entry['param_slices'])
            compartment_signal = entry['jax_fn'](scheme_jax, model_params)
            if is_multi:
                vf = entry['vf'](params_scaled)
            else:
                vf = jnp.array(1.0)
            rho = jnp.array(rho_list[i])
            signal = signal + rho * vf * compartment_signal

        # Single-TE b0 normalisation (no-op for standard models, E(b0)=1;
        # divides out the b-independent surface-relaxivity amplitude otherwise).
        if normalize_b0:
            signal = signal / jnp.mean(signal[b0_idx_jax])

        # Global S0: absorbs absolute per-voxel signal scale.
        if has_S0_global:
            S0_g = params_scaled[S0_global_idx]
            signal = signal * S0_g

        # Rician noise floor: sqrt(S^2 + eta^2).
        if has_eta:
            eta = params_scaled[eta_idx]
            signal = jnp.sqrt(signal ** 2 + eta ** 2)

        return signal

    return jax.jit(forward_fn)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_link_resolvers(model, name_to_start):
    """Build JAX resolver closures for parameters removed from the flat vector.

    A parameter is absent from ``name_to_start`` when it was removed by:
      - ``set_fixed_parameter``  → ReturnFixedValue link (no dependencies)
      - ``set_equal_parameter``  → parameter_equality link (one dependency)
      - ``set_tortuous_parameter`` → T1_tortuosity link (lambda_par + vf deps)

    Returns
    -------
    resolvers : dict  {full_param_name: callable(params_scaled) -> jnp scalar/array}
    """
    from ..utils.utils import T1_tortuosity, parameter_equality
    from ..core.model_properties import ReturnFixedValue

    resolvers = {}
    for link in model.parameter_links:
        dep_model, local_param, fn, deps = link

        # Reconstruct full name for this dependent parameter (a global
        # parameter, e.g. a partial volume, has no model)
        if dep_model is None:
            full_name = local_param
        else:
            dep_model_idx = model.models.index(dep_model)
            dep_model_name = model.model_names[dep_model_idx]
            full_name = dep_model_name + local_param

        if full_name in name_to_start:
            continue   # parameter is free — no resolver needed

        if isinstance(fn, ReturnFixedValue):
            # Fixed constant — cast to the parameter vector's dtype at call time
            # so it matches the computation precision (float32 or, under x64,
            # float64). Forcing float32 here silently corrupts a float64 forward
            # under jit (eager promotion hides it, XLA does not).
            resolvers[full_name] = (
                lambda _vec, _v=fn.value: jnp.asarray(_v, dtype=_vec.dtype))

        elif fn is parameter_equality:
            # Equality link: dep = master
            master_model_obj, master_local = deps[0]
            if master_model_obj is None:
                # Global parameter (e.g. partial volume) — find by local name
                master_full = master_local
            else:
                master_model_idx = model.models.index(master_model_obj)
                master_model_name = model.model_names[master_model_idx]
                master_full = master_model_name + master_local
            if master_full not in name_to_start:
                continue   # master is also absent (chained link) — skip for now
            master_start = name_to_start[master_full]
            master_card = model.parameter_cardinality[master_full]
            if master_card == 1:
                resolvers[full_name] = lambda vec, s=master_start: vec[s]
            else:
                resolvers[full_name] = (
                    lambda vec, s=master_start, c=master_card: vec[s:s + c])

        elif isinstance(fn, T1_tortuosity):
            # Tortuosity: lambda_perp = (1 - f) * lambda_par
            # deps: [(model_lpar, 'lambda_par'), (None, 'partial_volume_X'), ...]
            lpar_model_obj, lpar_local = deps[0]
            lpar_model_idx = model.models.index(lpar_model_obj)
            lpar_model_name = model.model_names[lpar_model_idx]
            lpar_full = lpar_model_name + lpar_local

            # Resolve lambda_par — may itself be a free param or an equality link
            if lpar_full in name_to_start:
                lpar_start = name_to_start[lpar_full]
                lpar_card = model.parameter_cardinality[lpar_full]
                get_lpar = (lambda vec, s=lpar_start: vec[s])
            elif lpar_full in resolvers:
                get_lpar = resolvers[lpar_full]
            else:
                continue   # can't resolve lambda_par — skip

            # Volume fraction deps (partial_volume_X entries)
            vf_getters = []
            for vf_model_obj, vf_local in deps[1:]:
                if vf_model_obj is None:
                    vf_full = vf_local   # e.g. 'partial_volume_0'
                else:
                    vf_model_idx = model.models.index(vf_model_obj)
                    vf_full = model.model_names[vf_model_idx] + vf_local
                if vf_full in name_to_start:
                    s = name_to_start[vf_full]
                    vf_getters.append(lambda vec, _s=s: vec[_s])

            S0_intra = fn.S0_intra
            S0_extra = fn.S0_extra

            def _tortuosity_resolver(vec, _get_lpar=get_lpar,
                                     _vf_getters=vf_getters,
                                     _s0i=S0_intra, _s0e=S0_extra):
                lpar = _get_lpar(vec)
                if len(_vf_getters) == 1:
                    # nested fraction: vf_intra + (1 - vf_intra) = 1
                    vf_intra = _vf_getters[0](vec)
                    vf_extra = 1.0 - vf_intra
                else:
                    vf_intra = _vf_getters[0](vec)
                    vf_extra = _vf_getters[1](vec)
                f = ((vf_intra * _s0e) /
                     (vf_intra * _s0e + vf_extra * _s0i + 1e-12))
                return (1.0 - f) * lpar

            resolvers[full_name] = _tortuosity_resolver

    return resolvers


def _build_chained_resolver(model, name_to_start, link_resolvers):
    """Every parameter of ``model`` by full name, from the flat vector, with
    the links evaluated in the order the NumPy model evaluates them
    (:func:`dmipy_fit.utils.utils.add_linked_parameters`: last link first).

    This covers what the per-link resolvers of :func:`_build_link_resolvers`
    leave out: a link whose argument is itself linked (a parameter equal to
    one that is a fraction of a third) and a fractional link. A link with a
    per-link resolver is evaluated by it; any other link function is called on
    the JAX values of its arguments, so it must be JAX-traceable arithmetic
    (``fractional_parameter`` and ``parameter_equality`` are).

    Returns ``(resolve, linked_names)``: ``resolve(vec) -> dict`` and the set
    of full names the links define.
    """
    from ..core.model_properties import ReturnFixedValue

    inverted = model._inverted_parameter_map
    starts = {n: (s, model.parameter_cardinality[n])
              for n, s in name_to_start.items()}
    links = [(inverted[(m, p)], fn, [inverted[a] for a in args])
             for m, p, fn, args in model.parameter_links[::-1]]
    linked_names = {name for name, _, _ in links}

    def resolve(vec):
        values = {n: (vec[s] if c == 1 else vec[s:s + c])
                  for n, (s, c) in starts.items()}
        for name, fn, args in links:
            if name in values:
                continue
            if name in link_resolvers:
                values[name] = link_resolvers[name](vec)
            elif isinstance(fn, ReturnFixedValue):
                values[name] = jnp.asarray(fn.value, dtype=vec.dtype)
            else:
                values[name] = fn(*[values.get(a) for a in args])
        return values

    return resolve, linked_names


def _build_dispatch(model, acquisition_scheme=None, *, spherical_mean=False):
    """Build the static per-compartment dispatch table.

    Returns a list of dicts, one per model, containing:
      - 'jax_fn'      : callable (scheme_jax, params_dict) -> signal
      - 'param_slices': list of param entries, each one of:
            ('direct',   local_name, start, card)  — read from flat vector
            ('computed', local_name, resolver_fn)  — resolver_fn(vec) -> value
      - 'vf_idx'      : int index of this compartment's volume fraction
                        in the flat parameter vector (None if single model,
                        or if the volume fraction is fixed or linked)
      - 'vf'          : callable(params_scaled) -> this compartment's volume
                        fraction (None if single model)

    acquisition_scheme is forwarded to Watson/Bingham factories so they can
    use SH convolution instead of numerical integration.
    spherical_mean selects the shell-level registry, including factories
    that capture per-shell timing (NEXI).
    """
    # Walk parameter_cardinality (ordered) to compute flat vector indices
    name_to_start = {}
    idx = 0
    for param_name, card in model.parameter_cardinality.items():
        name_to_start[param_name] = idx
        idx += card

    # Build resolvers for all linked/fixed parameters once
    link_resolvers = _build_link_resolvers(model, name_to_start)
    resolve_all, linked_names = _build_chained_resolver(
        model, name_to_start, link_resolvers)

    if acquisition_scheme is not None:
        require_encoding_shape(
            model, acquisition_scheme,
            'solver="jax" forward of the {}model'.format('spherical-mean ' if spherical_mean else ''),
            spherical_mean=spherical_mean)
        if not spherical_mean:
            require_scheme_parameters(model, acquisition_scheme, 'solver="jax" forward of the model')
    dispatch = []
    for model_obj, model_name in zip(model.models, model.model_names):
        # Collect this model's param slices (full MC name → local name → slice)
        param_slices = []
        for local_param in model_obj.parameter_ranges:
            full_name = model_name + local_param
            if full_name in name_to_start:
                card = model.parameter_cardinality[full_name]
                start = name_to_start[full_name]
                param_slices.append(('direct', local_param, start, card))
            elif full_name in link_resolvers:
                # Linked or fixed — evaluated via JAX closure at call time
                param_slices.append(('computed', local_param,
                                     link_resolvers[full_name]))
            elif full_name in linked_names:
                # A chained link (e.g. a parameter equal to one that is
                # itself a fraction of a third): resolved in the NumPy order
                param_slices.append(('computed', local_param,
                                     lambda vec, n=full_name: resolve_all(vec)[n]))
            # else: parameter genuinely absent — leave it out; the JAX fn
            # will raise a clear KeyError if it truly needs it.

        # Volume fraction: read from the vector, or resolved when fixed/linked
        vf_idx = None
        vf = None
        if model.N_models > 1:
            # partial_volume_i corresponds to position i in partial_volume_names
            pv_idx = model.model_names.index(model_name)
            pv_name = model.partial_volume_names[pv_idx]
            if pv_name in name_to_start:
                vf_idx = name_to_start[pv_name]
                vf = (lambda vec, i=vf_idx: vec[i])
            elif pv_name in link_resolvers:
                vf = link_resolvers[pv_name]
            else:
                vf = (lambda vec, n=pv_name: resolve_all(vec)[n])

        # Resolve per-instance JAX function (factory models take priority)
        model_type = type(model_obj)
        if spherical_mean and model_type in _JAX_SM_MODEL_FACTORIES:
            jax_fn = _JAX_SM_MODEL_FACTORIES[model_type](model_obj, acquisition_scheme)
        elif spherical_mean:
            jax_fn = _JAX_SM_MODEL_FNS[model_type]
        elif model_type in _JAX_MODEL_FACTORIES:
            jax_fn = _JAX_MODEL_FACTORIES[model_type](model_obj, acquisition_scheme)
        else:
            jax_fn = _JAX_MODEL_FNS[model_type]

        dispatch.append({
            'jax_fn':     jax_fn,
            'model_type': model_type,      # needed by SM dispatch
            'param_slices': param_slices,
            'vf_idx':     vf_idx,
            'vf':         vf,
        })

    return dispatch


def _extract_params_jax(params_scaled, param_slices):
    """Extract a model's parameters from the flat scaled vector into a dict.

    param_slices entries are either:
      ('direct',   local_name, start, card)  — slice from flat vector
      ('computed', local_name, resolver_fn)  — call resolver_fn(params_scaled)

    Orientation parameters (cardinality 2) are returned as a 2-element array.
    Scalar parameters (cardinality 1) are returned as 0-d arrays (scalars).
    """
    out = {}
    for entry in param_slices:
        if entry[0] == 'direct':
            _, local_name, start, card = entry
            if card == 1:
                out[local_name] = params_scaled[start]
            else:
                out[local_name] = params_scaled[start:start + card]
        else:  # 'computed'
            _, local_name, resolver_fn = entry
            out[local_name] = resolver_fn(params_scaled)
    return out
