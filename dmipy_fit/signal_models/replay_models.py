"""A walked substrate as a compartment: any replay pack (``.rpk``), evaluated at a pose.

The canonical families (``C6`` / ``S6`` / ``P6``) interpolate a *dataset* over diameter; this model cites ONE
pack -- a CACTUS bundle, a mesh, a canonical pore at a fixed diameter -- and gives its replay as a compartment
signal, so "fit a pack" is one line: the pack's own axis (its declared substrate frame, RPK.md 4.2) is the
orientation parameter ``mu``, the acquisition is projected onto the pack's stored bands by dmipy-replay, and surface relaxivity is the pack's boundary-local-time replay knob.
"""
import os

import numpy as np

from ..core.model_properties import ModelProperties
from ..core.signal_model_properties import AnisotropicSignalModelProperties
from ..utils import utils

__all__ = ["MonteCarloReplay"]


class MonteCarloReplay(ModelProperties, AnisotropicSignalModelProperties):
    """One replay pack as a compartment model, posed by ``mu``.

    ``mu`` gives the lab direction of the pack's structural axis as angles in radians.
    ``surface_relaxivity`` (m/s) uses the boundary-local-time channel at the pack's
    walk diffusivity. Bulk relaxation belongs in the model's relaxation factors.

    ``estimator="auto"`` calls the reader's scalar replay at that pose with every
    stored band (``tol=None``). Use the same setting when comparing to a direct
    reader call. The reader chooses the full rotational average,
    axial orbit, conditional axial diffusion or its naive read. A full rotational
    average is independent of ``mu`` to floating-point precision. For a pack that
    declares axial diffusion, the reader can switch between axial diffusion and
    the axial orbit at an exactly transverse encoding. Those two estimates can
    differ for a finite set of walkers, so the switch can be discontinuous in ``mu``.

    The reader supplies the transverse gate. Its amplitude of the echo's RF pathway
    (1/2 for a stimulated echo) is divided out: every compartment of this package
    leaves that common factor out, so volume fractions keep their meaning.
    A custom ``coherence_gate`` (one value per
    sample on the scheme's shared grid, with its last sample at readout) that
    overrides the reader's gate or uses a multi-sequence shared grid selects
    the compiled walker mean. An unbalanced
    encoding also uses the compiled, substrate-only mean, with or without a voxel
    prescription: the voxel's dephasing multiplies every compartment alike, and
    this package leaves it out of all of them. The model exposes one pose and transverse surface relaxivity. Other
    tissue and scanner terms and the reader's pose distributions are outside
    its interface.

    ``estimator="naive"`` takes the fast compiled walker mean, with no voxel or dither correction, and an all-transverse gate unless
    overridden. :attr:`last_estimator` and :attr:`last_estimator_reason` describe
    the completed read, including the reader's tuple of names for sequences
    or rows that use different estimators. :meth:`resolve_estimator` reports the same choice without
    changing those attributes. An older reader such as dmipy-replay 0.3.4
    reports ``"naive"`` because it has no automatic symmetry estimator.

    Parameters
    ----------
    pack : ReplayPack or path        the walked substrate (``dmipy_replay.replay.read_rpk``).
    mu : array, shape (2)            angles [theta, phi] of the pack's axis on the sphere.
    allow_uncertified : bool         when ``pack`` is a path: pass True only for a pack you built yourself (e.g. with
                                     dmipy-sim) that states no certificate; a reader from dmipy-replay 0.3 on refuses
                                     such a pack by default (``dmipy_replay.read_rpk``). Default False.
    estimator : {"auto", "naive"}    Use the reader's estimator or the fast compiled mean.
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
        from dmipy_replay.replay.replay import ReplayPack, read_rpk
        if isinstance(pack, (str, os.PathLike)):
            pack = read_rpk(os.fspath(pack), allow_uncertified=allow_uncertified)
        if not isinstance(pack, ReplayPack):
            raise TypeError(f"pack must be a dmipy_replay.replay.ReplayPack or a path to one, got {type(pack).__name__}")
        if estimator not in ("auto", "naive"):
            raise ValueError(f"estimator must be 'auto' or 'naive', got {estimator!r}")
        self.pack = pack
        self.mu = mu
        self.estimator = estimator
        self._coeffs = self._coeffs_of = None
        self.last_estimator = None
        self.last_estimator_reason = None

    @property
    def diffusivity(self):
        """The pack's walk diffusivity (m^2/s): fixed at walk time."""
        return self.pack.diffusivity

    def _coefficients(self):
        """The pack's coefficients as the fit contracts them (:class:`~dmipy_fit.data.mc_replay.PackCoefficients`),
        read once."""
        if self._coeffs is None or self._coeffs_of is not self.pack:
            from ..data.mc_replay import PackCoefficients
            self._coeffs, self._coeffs_of = PackCoefficients(self.pack), self.pack
        return self._coeffs

    def _read_options(self, scheme, mu, gate):
        if mu is None:
            raise ValueError("MonteCarloReplay needs mu, the lab direction of the pack's axis")
        sequence = getattr(scheme, "sequence", None)
        if sequence is None:
            raise ValueError("MonteCarloReplay needs a waveform-first AcquisitionScheme "
                             "(build with AcquisitionScheme.from_pgse/from_waveform)")
        orientation = tuple(utils.unitsphere2cart_1d(np.asarray(mu, np.float64)))
        if self.estimator == "naive":
            return sequence, orientation, "estimator='naive': the compiled walker mean"

        if gate is not None:
            from dmipy_replay.acquisition.scanner_sequence import Protocol

            if isinstance(sequence, Protocol):
                return sequence, orientation, "a custom coherence gate on the shared grid uses the compiled walker mean"
            reader_gate = sequence.chi_perp
            n_samples = sequence.echo_idx + 1
            reader_gate = np.ones(n_samples) if reader_gate is None else reader_gate[:n_samples]
            if not np.array_equal(np.asarray(gate).reshape(-1), reader_gate):
                return sequence, orientation, "a custom coherence gate overrides the reader's gate; the compiled walker mean"

        for seq in scheme.protocol:
            if seq.unbalanced and not seq.voxel_declared:
                return sequence, orientation, ("unbalanced encoding: the voxel's own dephasing is common to every compartment "
                                               "and left out by all; the compiled substrate mean")
        return sequence, orientation, None

    def _reader_replay(self, scheme, orientation, rho, with_standard_error=False):
        from dmipy_replay.acquisition.epg import pathway_weight
        from dmipy_replay.spec.tissue import Tissue

        tissue = Tissue(rho2=rho) if rho else None
        signal = self.pack.replay(scheme.sequence, orientation=orientation, tissue=tissue, tol=None)
        name = getattr(signal, "estimator", None)
        amplitude = np.empty(len(signal))
        for sequence, rows in zip(scheme.protocol, scheme.protocol.rows):
            amplitude[rows] = pathway_weight(sequence)
        if with_standard_error:
            se = getattr(signal, "se", None)
            if se is None:
                raise ValueError("walk standard error is unavailable from the reader's replay estimator")
            return np.asarray(signal) / amplitude, np.asarray(se) / np.abs(amplitude)
        signal = np.asarray(signal) / amplitude
        if name is None:
            return signal, "naive", "the installed dmipy-replay has no symmetry estimator; its plain walker mean"
        return signal, name, f"the reader selected {name!r} with every stored band"

    def resolve_estimator(self, acquisition_scheme, mu, *, surface_relaxivity=None, coherence_gate=None):
        """Return the estimator and reason at pose ``mu`` (radians), without recording a call.

        Pass the same surface relaxivity (m/s) and coherence gate as for the model
        call. The reader determines its estimator during replay, so this method
        evaluates the reader when its automatic choice applies.
        """
        from ..data.mc_replay import surface_relaxivity_of

        rho = surface_relaxivity_of({"surface_relaxivity": surface_relaxivity})
        sequence, orientation, reason = self._read_options(acquisition_scheme, mu, coherence_gate)
        if reason is not None:
            return "naive", reason
        _, name, reason = self._reader_replay(acquisition_scheme, orientation, rho)
        return name, reason

    def _compiled_signal(self, scheme, orientation, rho, gate, with_standard_error=False):
        gradient, dt = scheme.waveform_on_shared_grid()
        G_stored = np.asarray(gradient, np.float64) @ self.pack.pose_rotation(orientation)
        pk = self._coefficients()
        rho_over_D = 0.0
        if rho:
            D = self.diffusivity
            if D is None:
                raise ValueError("surface relaxivity needs the walk's diffusivity, which this pack did not record")
            rho_over_D = rho / float(D)
        if gate is None:
            gate = np.ones(G_stored.shape[1])
        elif np.size(gate) != G_stored.shape[1]:
            raise ValueError(f"coherence_gate must give {G_stored.shape[1]} samples through the readout "
                             f"on the scheme's shared grid, got {np.size(gate)}")
        return pk.signal(pk.compile(G_stored, dt), rho_over_D=rho_over_D, gate=gate, dt_gate=dt,
                         complex_signal=False, with_standard_error=with_standard_error)

    def __call__(self, acquisition_scheme, **kwargs):
        return self._evaluate(acquisition_scheme, kwargs)

    def signal_with_standard_error(self, acquisition_scheme, **kwargs):
        """Return attenuation and the estimator's per-measurement walk standard error."""
        return self._evaluate(acquisition_scheme, kwargs, with_standard_error=True)

    def _evaluate(self, acquisition_scheme, kwargs, with_standard_error=False):
        from ..data.mc_replay import surface_relaxivity_of

        mu = kwargs.get("mu", self.mu)
        rho = surface_relaxivity_of(kwargs)
        gate = kwargs.get("coherence_gate")
        sequence, orientation, reason = self._read_options(acquisition_scheme, mu, gate)
        if reason is None:
            if with_standard_error:
                return self._reader_replay(acquisition_scheme, orientation, rho, with_standard_error=True)
            signal, name, reason = self._reader_replay(acquisition_scheme, orientation, rho)
        else:
            signal = self._compiled_signal(acquisition_scheme, orientation, rho, gate,
                                           with_standard_error=with_standard_error)
            if with_standard_error:
                return signal
            name = "naive"
        self.last_estimator, self.last_estimator_reason = name, reason
        return np.asarray(signal)
