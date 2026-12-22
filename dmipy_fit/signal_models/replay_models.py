"""A walked substrate as a compartment: any replay pack (``.rpk``), evaluated at a pose.

The canonical families (``C6`` / ``S6`` / ``P6``) interpolate a *dataset* over diameter; this model cites ONE
pack -- a CACTUS bundle, a mesh, a canonical pore at a fixed diameter -- and gives its replay as a compartment
signal, so "fit a pack" is one line: the pack's own axis (its declared substrate frame, RPK.md 4.2) is the
orientation parameter ``mu``, the acquisition is projected onto the pack's stored bands (dmipy-sim's compiled
replay, window by window), and surface relaxivity is the pack's boundary-local-time replay knob.
"""
import os

import numpy as np

from ..core.model_properties import ModelProperties
from ..core.signal_model_properties import AnisotropicSignalModelProperties
from ..utils import utils

__all__ = ["MonteCarloReplay"]


class MonteCarloReplay(ModelProperties, AnisotropicSignalModelProperties):
    """One replay pack as a compartment model, posed by ``mu``.

    ``mu`` is the lab direction of the pack's own structural axis (column 3 of its ``substrate_frame``: the fibre
    bundle, the cylinder axis); the acquisition is rotated into the pack's stored coordinates by
    ``ReplayPack.pose_rotation``, exact by pose covariance, and compiled onto the pack's bands
    (:class:`~dmipy_fit.data.mc_replay.PackCoefficients`). An isotropic pack (a sphere, a free walk) is the same at every
    ``mu``. ``surface_relaxivity`` (m/s) is the pack's exact C2 replay knob, with the pack's walk diffusivity;
    relaxation is a compartment ``eta`` model's business, as for every other compartment. ``coherence_gate`` is
    the transverse gate on the acquisition's own grid (``(n_wf,)``, its last sample the readout), 1 over the
    acquisition by default.

    **Estimator.** ``estimator="auto"`` (the default) reads the pack the way the reader's own default read does:
    where the reader's rules (:mod:`dmipy_replay.replay.orbit`) allow its axial-orbit read — the pack declares axial
    symmetry, the encoding is balanced, the pack carries no subtractive dither, and the read carries no active
    varying field — each walker's term becomes ``exp(i phi_parallel) * J0(|phi_perp|)`` instead of the plain
    ``exp(i phi)``, the same expectation with the orbit's variance integrated out. The rules and the kernel are the
    reader's own functions, never a copy. Where they do not allow it, or where the reader's default is a read this
    model does not implement (its axial-diffusion closed form, the full-symmetry orbit), ``auto`` falls back to the
    plain walker mean and says so. ``estimator="naive"`` is always the plain walker mean, the reader's
    ``estimator="naive"``. What a call used is stated in :attr:`last_estimator` and :attr:`last_estimator_reason`
    (:meth:`resolve_estimator` answers before the call). A reader without the symmetry read (dmipy-replay 0.3.4)
    has only the plain mean, and ``auto`` says so.

    Parameters
    ----------
    pack : ReplayPack or path        the walked substrate (``dmipy_replay.replay.read_rpk``).
    mu : array, shape (2)            angles [theta, phi] of the pack's axis on the sphere.
    allow_uncertified : bool         when ``pack`` is a path: pass True only for a pack you built yourself (e.g. with
                                     dmipy-sim) that states no certificate; a reader from dmipy-replay 0.3 on refuses
                                     such a pack by default (``dmipy_fit.data.mc_replay.read_rpk``). Default False.
    estimator : {"auto", "naive"}    "auto" (default): the reader's own default read where this model implements it,
                                     else the plain walker mean, stated. "naive": always the plain walker mean.
    """
    _citations = {
        'definition': [
            {'key': 'fick2026replay', 'authors': 'Fick RHJ', 'title': 'One walk, every acquisition: replay packs',
             'journal': 'dmrai-lab', 'year': 2026}
        ],
        'default_parameters': {},
    }
    _validity_constraints = [
        {'id': 'fixed_substrate', 'name': 'Fixed substrate',
         'condition_human': 'The pack is walked once: its geometry and diffusivity are fixed at walk time, not fitted.',
         'severity': 'info'},
        {'id': 'acquisition_inside_walk', 'name': 'Acquisition inside the walk',
         'condition_human': "The acquisition must end within the pack's stored duration and stay within its certified envelope.",
         'severity': 'warning'},
    ]
    _required_acquisition_parameters = ['gradient_directions']
    _supports_waveform_scheme = True
    _parameter_ranges = {'mu': ([0, np.pi], [-np.pi, np.pi])}
    _parameter_scales = {'mu': np.r_[1., 1.]}
    _parameter_types = {'mu': 'orientation'}
    _model_type = 'CompartmentModel'

    def __init__(self, pack, *, mu=None, allow_uncertified=False, estimator="auto"):
        from dmipy_replay.replay.replay import ReplayPack
        from ..data.mc_replay import read_rpk
        if isinstance(pack, (str, os.PathLike)):
            pack = read_rpk(os.fspath(pack), allow_uncertified=allow_uncertified)
        if not isinstance(pack, ReplayPack):
            raise TypeError(f"pack must be a dmipy_replay.replay.ReplayPack or a path to one, got {type(pack).__name__}")
        if estimator not in ("auto", "naive"):
            raise ValueError(f"estimator must be 'auto' or 'naive', got {estimator!r}")
        self.pack = pack
        self.mu = mu
        self.estimator = estimator
        self._coeffs = None
        self._decided = {}                     # id(scheme) -> (scheme, name, axis, reason, axial_provenance)
        self.last_estimator = None             # what the last call used ...
        self.last_estimator_reason = None      # ... and why

    @property
    def diffusivity(self):
        """The pack's walk diffusivity (m^2/s): fixed at walk time."""
        return self.pack.diffusivity

    def _coefficients(self):
        """The pack's coefficients as the fit contracts them (:class:`~dmipy_fit.data.mc_replay.PackCoefficients`),
        read once."""
        if self._coeffs is None:
            from ..data.mc_replay import PackCoefficients
            self._coeffs = PackCoefficients(self.pack)
        return self._coeffs

    def _stored_gradient(self, acquisition_scheme, mu):
        """The lab waveform in the pack's stored coordinates at pose ``mu``: ``G_lab @ R`` with ``R`` the pack's
        pose rotation (stored -> lab), exact by pose covariance."""
        G = getattr(acquisition_scheme, '_G', None)
        if G is None:
            raise ValueError("MonteCarloReplay needs a waveform-first AcquisitionScheme "
                             "(build with AcquisitionScheme.from_pgse/from_waveform) -- no ._G on this scheme.")
        R = self.pack.pose_rotation(utils.unitsphere2cart_1d(np.asarray(mu, float)))     # stored -> lab
        return np.asarray(G, np.float64) @ R                                              # lab -> stored coordinates

    def resolve_estimator(self, acquisition_scheme, mu):
        """The estimator a call at ``mu`` on this scheme uses, and why: ``(name, reason)`` — the same decision
        :meth:`__call__` makes and records in :attr:`last_estimator` / :attr:`last_estimator_reason`."""
        name, _, reason = self._decision(acquisition_scheme, self._stored_gradient(acquisition_scheme, mu))
        return name, reason

    def _scheme_decision(self, acquisition_scheme):
        """The scheme-level part of the estimator decision, evaluated once per scheme and cached: ``(name, axis,
        reason, axial_provenance)``. ``axis`` is the declared axis in the stored frame (None unless the axial-orbit
        read applies); ``axial_provenance`` whether the pack declares the reader's axial-diffusion closed form,
        whose preferring rule is pose-dependent and checked per call in :meth:`_decision`."""
        hit = self._decided.get(id(acquisition_scheme))
        if hit is not None and hit[0] is acquisition_scheme:
            return hit[1:]
        decision = self._decide(acquisition_scheme)
        self._decided[id(acquisition_scheme)] = (acquisition_scheme,) + decision
        return decision

    def _decide(self, acquisition_scheme):
        """The reader's own rules for its automatic read, taken from its functions (:mod:`dmipy_replay.replay.orbit`,
        :mod:`dmipy_replay.replay.host_dither`, the sequence's ``unbalanced``), restricted to the reads this model
        implements. Any refusal falls back to the plain walker mean with the refusal as the reason, as the reader's
        own automatic read does."""
        if self.estimator == "naive":
            return ("naive", None,
                    "estimator='naive': the plain walker mean, the reader's estimator=\"naive\"", False)
        try:
            from dmipy_replay.replay import host_dither, orbit
        except ImportError:
            return ("naive", None,
                    "estimator='auto': the installed dmipy-replay carries no symmetry read (its replay takes no "
                    "estimator), so the plain walker mean is its only read", False)
        try:
            sym = orbit.symmetry(self.pack)
            if sym is None:
                raise ValueError("the pack declares no rotational symmetry (the reader's symmetry() is None), so no "
                                 "orientation average is allowed")
            if sym[0] != "axial":
                raise ValueError("the pack declares full rotational symmetry, and this model implements the reader's "
                                 "axial orbit read only")
            if host_dither.has_dither(self.pack.meta):
                raise ValueError("the pack carries subtractive dither, which the reader's orbit average refuses")
            seq = getattr(acquisition_scheme, "sequence", None)
            unbalanced = getattr(seq, "unbalanced", None)
            if unbalanced is None:
                raise ValueError("the scheme holds no single ScannerSequence to judge the encoding's balance from")
            if unbalanced:
                raise ValueError("the encoding is unbalanced, and the reader refuses the orbit average there (an "
                                 "unbalanced encoding retains phase from the substrate's position)")
            # the reader's one field-scope gate: served when the read carries no active field term. This model has
            # no tissue / scanner / chi input, so no read it makes carries one; the gate is still the reader's, run
            # once per scheme.
            orbit.check_field_scope(self.pack, seq, compartment=None, what="MonteCarloReplay")
        except ValueError as exc:
            return "naive", None, f"estimator='auto': {exc}; the plain walker mean", False
        axis = np.asarray(orbit.read_axis(self.pack, sym[1]), np.float64)
        provenance = (self.pack.meta.get("provenance") or {}).get("axial_diffusion") is not None
        reason = (f"estimator='auto': declared axial symmetry about {tuple(float(x) for x in axis)} in the stored "
                  "frame, a balanced encoding, no subtractive dither and no active field term (the reader's rules), "
                  "so the reader's axial orbit read: per walker exp(i phi_parallel) * J0(|phi_perp|)")
        return "axial-orbit", axis, reason, provenance

    def _decision(self, acquisition_scheme, G_stored):
        """The estimator this call uses: the scheme-level decision, plus the reader's pose-dependent rule — its
        automatic read prefers the axial-diffusion closed form where the pack declares it, the stored axis is
        parallel to z and the stored gradient has a z component. That closed form is not implemented here, so the
        call falls back to the plain walker mean and says so."""
        name, axis, reason, provenance = self._scheme_decision(acquisition_scheme)
        if name == "axial-orbit" and provenance:
            if (np.allclose(np.abs(axis), [0.0, 0.0, 1.0], rtol=0.0, atol=1e-12)
                    and np.any(G_stored[..., 2])):
                return ("naive", None,
                        "estimator='auto': the pack declares the reader's axial-diffusion closed form and this "
                        "pose's stored gradient has a z component, so the reader's default here is that closed "
                        "form, which this model does not implement; the plain walker mean")
        return name, axis, reason

    def __call__(self, acquisition_scheme, **kwargs):
        mu = kwargs.get('mu', self.mu)
        if mu is None:
            raise ValueError("MonteCarloReplay needs mu, the lab direction of the pack's axis")
        from ..data.mc_replay import surface_relaxivity_of
        rho = surface_relaxivity_of(kwargs)
        chi = kwargs.get('coherence_gate', None)                    # the gate on the acquisition's own grid
        G_stored = self._stored_gradient(acquisition_scheme, mu)
        dt = float(acquisition_scheme._dt)
        pk = self._coefficients()
        rho_over_D = 0.0
        if rho:
            D = self.diffusivity
            if D is None:
                raise ValueError("surface relaxivity needs the walk's diffusivity, which this pack did not record")
            rho_over_D = rho / float(D)
        gate = np.ones(G_stored.shape[1]) if chi is None else chi
        name, axis, reason = self._decision(acquisition_scheme, G_stored)
        self.last_estimator, self.last_estimator_reason = name, reason
        if name == "axial-orbit":
            W = pk.compile_contrasts(G_stored, dt, axis)
            S = pk.axial_orbit_signal(W, rho_over_D=rho_over_D, gate=gate, dt_gate=dt)
        else:
            S = pk.signal(pk.compile(G_stored, dt), rho_over_D=rho_over_D, gate=gate, dt_gate=dt)
        return np.abs(S)
