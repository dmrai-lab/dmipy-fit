r"""Composable, occupancy-gated attenuation factors for compartment models.

The physical attenuations that ride on top of the diffusion signal --- transverse
($T_2$) relaxation and surface relaxivity --- are multiplicative factors gated by the
transverse occupancy $\tau_\perp$ (``tau_perp`` from the acquisition scheme, or TE
when unset: a spin echo is transverse throughout). They are
not diffusion models and not compartment-specific, so they are expressed here as
composable *factors* that attach to any compartment via :class:`OccupancyGatedModel`,
rather than baked into each compartment (which makes them opt-*out*) or multiplied out
as a class per effect-combination (which explodes combinatorially)::

    from dmipy_fit.signal_models.gaussian_models import G2Zeppelin
    from dmipy_fit.signal_models.attenuation import (
        OccupancyGatedModel, TransverseRelaxation, SurfaceRelaxivity)

    ea = OccupancyGatedModel(G2Zeppelin(),
                             [TransverseRelaxation(), SurfaceRelaxivity()])

``OccupancyGatedModel`` is itself a ``ModelProperties`` compartment: it re-exposes
the base model's diffusion parameters plus each factor's parameter, and returns
``base(scheme) * prod(factor_i)``.  It therefore plugs into ``MultiCompartmentModel``
/ CSD with no framework changes, and **any subset of effects composes by listing
more factors**.

Opt-in is at the *compartment* level (the dmipy idiom): the base compartments are
untouched, so existing models keep their exact parameter set.  A factor that also
exists as a baked-in base parameter (``T2``) is *bypassed* on the base when its
factor is present, so it is never double-counted.
"""
from collections import OrderedDict
import numpy as np
from dmipy_analytic import relaxation

from ..utils import utils
from ..core.modeling_framework import ModelProperties
from ..core.signal_model_properties import AnisotropicSignalModelProperties

__all__ = [
    'OccupancyGatedModel', 'TransverseRelaxation', 'LongitudinalRelaxation',
    'SurfaceRelaxivity',
    'IntraPoreSurfaceRelaxivity', 'IntraSphereSurfaceRelaxivity',
    'ExteriorSurfaceRelaxivity',
]


def _tau_perp(scheme):
    """Transverse occupancy time -- the window over which magnetisation is transverse
    and thus subject to $T_2$ / surface relaxivity.

    A plain spin echo keeps the magnetisation transverse for the whole echo, so the
    transverse time equals the echo time TE (``tau_perp`` is unset). A stimulated
    echo stores the magnetisation longitudinally during the mixing time, so its
    transverse occupancy (the two encoding lobes, ``2*delta``) is shorter than TE;
    such schemes carry an explicit ``tau_perp``. Falls back to TE when unset."""
    tau_perp = getattr(scheme, 'tau_perp', None)
    if tau_perp is not None:
        return tau_perp
    return scheme.TE


def _tau_par(scheme):
    """Longitudinal (storage) occupancy time.

    During a stimulated-echo mixing time TM the magnetisation is stored along the
    field, so only longitudinal ($T_1$) relaxation accrues. A plain spin echo has
    no mixing time (``TM`` unset) and returns ``None`` -> the factor is identity."""
    return getattr(scheme, 'TM', None)


def _is_set(x):
    return x is not None and not np.isnan(np.asarray(x, dtype=float).flat[0])


class AttenuationFactor(object):
    """Base class: a named, occupancy-gated multiplicative factor.

    Subclasses declare ``parameter_ranges``/``parameter_scales``/``parameter_types``
    (dicts of the parameter(s) they add) and implement ``factor(scheme, mu_cart,
    base_params, **params)`` returning the multiplicative attenuation (scalar or
    per-measurement array).  Return ``1.0`` when the factor is inactive."""
    parameter_ranges = {}
    parameter_scales = {}
    parameter_types = {}
    # Orientation-INDEPENDENT factors (T2, surface relaxivity) are a scalar per
    # shell, so they factor straight through the angular spherical mean. An
    # orientation-DEPENDENT factor would set this False and be handled via the
    # rotational-harmonics path instead of a scalar multiply in spherical_mean.
    spherical_mean_separable = True

    def factor(self, acquisition_scheme, mu_cart, base_params, **params):
        raise NotImplementedError


class TransverseRelaxation(AttenuationFactor):
    r"""Transverse relaxation $\exp(-\tau_\perp/T_2)$ (gated by transverse occupancy)."""
    parameter_ranges = {'T2': (1e-3, 10.)}
    parameter_scales = {'T2': 1.}
    parameter_types = {'T2': 'normal'}

    def factor(self, acquisition_scheme, mu_cart, base_params, T2=None):
        if not _is_set(T2) or getattr(acquisition_scheme, 'TE', None) is None:
            return 1.0
        return relaxation.transverse_decay(_tau_perp(acquisition_scheme), T2)


class LongitudinalRelaxation(AttenuationFactor):
    r"""Longitudinal relaxation $\exp(-\tau_\parallel/T_1)$ (gated by longitudinal storage).

    The longitudinal sibling of :class:`TransverseRelaxation`.  During a
    stimulated-echo mixing time the magnetisation is parked along the field, so
    transverse effects ($T_2$, surface relaxivity) are switched off and only $T_1$
    acts over the storage time $\tau_\parallel = \mathrm{TM}$.  A plain spin echo has
    no mixing time (``TM`` unset -> ``_tau_par`` is None), so the factor is the
    identity 1.0."""
    parameter_ranges = {'T1': (1e-2, 10.)}
    parameter_scales = {'T1': 1.}
    parameter_types = {'T1': 'normal'}

    def factor(self, acquisition_scheme, mu_cart, base_params, T1=None):
        tau_par = _tau_par(acquisition_scheme)
        if not _is_set(T1) or tau_par is None:
            return 1.0
        return relaxation.longitudinal_decay(tau_par, T1)


class SurfaceRelaxivity(AttenuationFactor):
    r"""Surface relaxivity $\exp(-\rho\,(S/V)\,\tau_\perp)$ (transverse-gated).

    ``S/V`` is taken from ``surface_to_volume`` (1/m) if given. Otherwise it is
    derived from the base compartment's ``diameter`` parameter as ``coeff / d``,
    where ``coeff`` depends on the pore geometry: 6 for a sphere, 4 for a
    cylinder, 2 for a plane. When this factor is attached via
    :class:`OccupancyGatedModel`, the geometry is read automatically from the
    base compartment's ``diameter`` parameter type; pass ``geometry`` explicitly
    to override, or ``surface_to_volume`` to bypass the diameter entirely.
    Defaults to cylinder (``4/d``) when the geometry is unknown."""
    parameter_ranges = {'surface_relaxivity': (0., 50e-6)}
    parameter_scales = {'surface_relaxivity': 1e-6}
    parameter_types = {'surface_relaxivity': 'normal'}

    def __init__(self, surface_to_volume=None, geometry=None):
        self.surface_to_volume = surface_to_volume
        self.geometry = geometry

    def factor(self, acquisition_scheme, mu_cart, base_params, surface_relaxivity=None):
        if not _is_set(surface_relaxivity) \
                or getattr(acquisition_scheme, 'TE', None) is None:
            return 1.0
        sv = self.surface_to_volume
        if sv is None:
            d = base_params.get('diameter')
            if not _is_set(d):
                return 1.0
            sv = relaxation.surface_to_volume(d, self.geometry or 'cylinder')
        return relaxation.surface_relaxation(surface_relaxivity, sv, _tau_perp(acquisition_scheme))


class IntraPoreSurfaceRelaxivity(AttenuationFactor):
    r"""Intra-pore surface relaxivity for an axon modelled as a Gamma distribution of
    myelinated cylinders (eq:b_hat_int_dist, Brownstein-Tarr, Gamma-averaged).

    The backend substrate is parameterized by the *outer* (myelin) diameter
    distribution and the g-ratio; the lumen the water actually relaxes against has
    *inner* diameter ``d_in = g * d_out``.  So a Stick (zero-radius) intra-axonal
    compartment still carries a real geometry: the Gamma scale used here is
    ``g * gamma_scale_outer_diameter`` and ``g_ratio`` is exposed as a fittable
    (and linkable) parameter, derived inner radius = g x outer radius."""
    parameter_ranges = {'surface_relaxivity': (0., 50e-6), 'g_ratio': (0.5, 0.95)}
    parameter_scales = {'surface_relaxivity': 1e-6, 'g_ratio': 1.}
    parameter_types = {'surface_relaxivity': 'normal', 'g_ratio': 'normal'}

    def __init__(self, gamma_shape=2.0, gamma_scale_outer_diameter=0.304e-6,
                 volume_weighted=True):
        self.gamma_shape = gamma_shape
        self.gamma_scale_outer_diameter = gamma_scale_outer_diameter
        self.volume_weighted = volume_weighted

    def factor(self, acquisition_scheme, mu_cart, base_params,
               surface_relaxivity=None, g_ratio=None):
        if not _is_set(surface_relaxivity) \
                or getattr(acquisition_scheme, 'TE', None) is None:
            return 1.0
        g = float(g_ratio) if _is_set(g_ratio) else 1.0
        inner_scale = g * self.gamma_scale_outer_diameter      # inner = g x outer
        return relaxation.surface_relaxation_gamma_cylinders(
            self.gamma_shape, inner_scale, float(surface_relaxivity), _tau_perp(acquisition_scheme),
            self.volume_weighted)


class IntraSphereSurfaceRelaxivity(AttenuationFactor):
    r"""Intra-sphere surface relaxivity for a compartment modelled as a Gamma
    distribution of spheres (e.g. a soma / cell-body pool) -- the sphere analog
    of :class:`IntraPoreSurfaceRelaxivity`.

    Returns the Gamma-averaged surface attenuation
    ``B = E_d[exp(-rho (6/d) tau_perp)]`` for a sphere diameter
    ``d ~ Gamma(gamma_shape, gamma_scale_diameter)`` in closed form
    (:func:`dmipy_analytic.relaxation.surface_relaxation_gamma_spheres`): a sphere has ``S/V = 6/d`` and
    its water content ~ volume ``d^3`` (volume weighting -> shape ``alpha+3``).

    Like :class:`IntraPoreSurfaceRelaxivity`, the Gamma parameters are fixed
    substrate constants supplied at construction; ``surface_relaxivity`` is the
    fittable parameter.  Being a scalar per shell, it is spherical-mean
    separable.  (No g-ratio: spheres carry no myelin sheath.)"""
    parameter_ranges = {'surface_relaxivity': (0., 50e-6)}
    parameter_scales = {'surface_relaxivity': 1e-6}
    parameter_types = {'surface_relaxivity': 'normal'}

    def __init__(self, gamma_shape=2.0, gamma_scale_diameter=1.0e-6,
                 volume_weighted=True):
        self.gamma_shape = gamma_shape
        self.gamma_scale_diameter = gamma_scale_diameter
        self.volume_weighted = volume_weighted

    def factor(self, acquisition_scheme, mu_cart, base_params,
               surface_relaxivity=None):
        if not _is_set(surface_relaxivity) \
                or getattr(acquisition_scheme, 'TE', None) is None:
            return 1.0
        return relaxation.surface_relaxation_gamma_spheres(
            self.gamma_shape, self.gamma_scale_diameter, float(surface_relaxivity), _tau_perp(acquisition_scheme),
            self.volume_weighted)


class ExteriorSurfaceRelaxivity(AttenuationFactor):
    r"""Extra-axonal long-time surface relaxivity $\exp(-\rho_{ext}(S_{ext}/V)\tau_\perp)$
    (eq:b_hat_ext_long).  ``S_ext_over_V`` (1/m) is the exterior surface-to-EA-volume
    ratio of the substrate, supplied at construction."""
    parameter_ranges = {'surface_relaxivity': (0., 50e-6)}
    parameter_scales = {'surface_relaxivity': 1e-6}
    parameter_types = {'surface_relaxivity': 'normal'}

    def __init__(self, S_ext_over_V):
        self.S_ext_over_V = S_ext_over_V

    def factor(self, acquisition_scheme, mu_cart, base_params, surface_relaxivity=None):
        if not _is_set(surface_relaxivity) \
                or getattr(acquisition_scheme, 'TE', None) is None:
            return 1.0
        return relaxation.surface_relaxation(float(surface_relaxivity), self.S_ext_over_V,
                                             _tau_perp(acquisition_scheme))


class OccupancyGatedModel(ModelProperties, AnisotropicSignalModelProperties):
    """A compartment = a base diffusion model x composable attenuation factors.

    Parameters
    ----------
    model : ModelProperties
        The base diffusion compartment (e.g. G2Zeppelin, G3TemporalZeppelin, C1Stick).
    factors : list of AttenuationFactor
        Occupancy-gated factors to layer on top, in any combination.
    """
    _model_type = 'CompartmentModel'

    def __init__(self, model, factors=None):
        self.model = model
        self.factors = list(factors or [])

        # delegate acquisition requirements to the base diffusion model
        self._required_acquisition_parameters = list(getattr(
            model, '_required_acquisition_parameters', []))

        # Bind the base compartment's pore geometry onto a SurfaceRelaxivity
        # factor that didn't specify one, so its S/V = coeff/d uses the right
        # coefficient (sphere 6, cylinder 4, plane 2) for THIS compartment. A
        # user-set geometry or explicit surface_to_volume is left untouched.
        base_diameter_geometry = getattr(
            model, 'parameter_types', {}).get('diameter')
        if base_diameter_geometry is not None:
            for f in self.factors:
                if (type(f) is SurfaceRelaxivity and f.geometry is None
                        and f.surface_to_volume is None):
                    f.geometry = base_diameter_geometry

        # Guard: a SurfaceRelaxivity that can resolve neither a diameter (from
        # the base) nor an explicit surface_to_volume silently evaluates to 1.0
        # (no relaxivity) -- a footgun for a user who added it expecting an
        # effect. Refuse at construction.
        for f in self.factors:
            if (type(f) is SurfaceRelaxivity and f.surface_to_volume is None
                    and base_diameter_geometry is None):
                raise ValueError(
                    "SurfaceRelaxivity needs a surface-to-volume ratio: the "
                    "base compartment {} has no 'diameter' parameter and no "
                    "surface_to_volume was given, so the factor would be a "
                    "silent no-op. Pass SurfaceRelaxivity(surface_to_volume=...)."
                    .format(type(model).__name__))

        fr, fs, ft = OrderedDict(), OrderedDict(), OrderedDict()
        for f in self.factors:
            fr.update(f.parameter_ranges)
            fs.update(f.parameter_scales)
            ft.update(f.parameter_types)

        base_r = model.parameter_ranges
        base_s = model.parameter_scales
        base_t = model.parameter_types
        # base diffusion params that a factor does NOT own (factors own T2/T1/...);
        # the rest are exposed by the factor and bypassed on the base to avoid
        # double-counting (e.g. T2 when a TransverseRelaxation factor is present).
        self._base_names = [k for k in base_r if k not in fr]
        self._base_bypass = [k for k in base_r if k in fr]

        self._parameter_ranges = OrderedDict(
            [(k, base_r[k]) for k in self._base_names] + list(fr.items()))
        self._parameter_scales = OrderedDict(
            [(k, base_s[k]) for k in self._base_names] + list(fs.items()))
        self._parameter_types = OrderedDict(
            [(k, base_t[k]) for k in self._base_names] + list(ft.items()))

    def _axial_diffusivity(self, kwargs):
        """The base compartment's: every factor of a gate is an attenuation (relaxation, surface relaxivity: modulus at
        most one), so ``|E| <= |E_base| <= exp(-b lambda_ax u^2)`` wherever the base carries that factor."""
        base = getattr(self.model, '_axial_diffusivity', None)
        return None if base is None else base({k: kwargs.get(k) for k in self._base_names})

    def __call__(self, acquisition_scheme, use_jax=False, **kwargs):
        base_params = {k: kwargs.get(k) for k in self._base_names}
        for k in self._base_bypass:
            base_params[k] = None          # factor owns it; don't let the base apply it
        E = self.model(acquisition_scheme, use_jax=use_jax, **base_params)

        mu = kwargs.get('mu', getattr(self.model, 'mu', None))
        mu_cart = utils.unitsphere2cart_1d(mu) if mu is not None else None
        for f in self.factors:
            fp = {k: kwargs.get(k) for k in f.parameter_ranges}
            E = E * f.factor(acquisition_scheme, mu_cart, base_params, **fp)
        return E

    def spherical_mean(self, acquisition_scheme, **kwargs):
        # The diffusion angular structure and any orientation-DEPENDENT factors go
        # through the rotational-harmonics spherical mean (base-class behaviour).
        # Orientation-INDEPENDENT factors (T2 / surface relaxivity) are a scalar per
        # shell, so they factor straight through the angular mean -- applied here on
        # every shell (b0 included) at the shell TE, which the rotational-harmonics
        # scheme (no TE) drops. This gives spherical-mean <-> full-model parity for
        # the separable factors.
        E_mean = super(OccupancyGatedModel, self).spherical_mean(
            acquisition_scheme, **kwargs)
        base_params = {k: kwargs.get(k) for k in self._base_names}
        for k in self._base_bypass:
            base_params[k] = None
        sms = acquisition_scheme.spherical_mean_scheme
        mu = kwargs.get('mu', getattr(self.model, 'mu', None))
        mu_cart = utils.unitsphere2cart_1d(mu) if mu is not None else None
        for f in self.factors:
            if not getattr(f, 'spherical_mean_separable', True):
                continue        # orientation-dependent -> already in the rh mean
            fp = {k: kwargs.get(k) for k in f.parameter_ranges}
            E_mean = E_mean * f.factor(sms, mu_cart, base_params, **fp)
        return E_mean
