"""A dmipy-fit compartment model as an **analytic substrate** of a replay phantom (dmipy-sim RPH.md 3.1).

A voxel of a phantom may hold a closed form next to a walked pack: ``ModelSubstrate(C1Stick(), lambda_par=1.7e-9,
m0=0.7)`` is a stick evaluated at the phantom's pose on the phantom's ``ScannerSequence``, composed through the
same SO(3) expansion a pack gets. Orientation belongs to the phantom, never to the model: a model that carries its
own dispersion (``SD1WatsonDistributed``, ``SD2BinghamDistributed``, any ``DistributedModel``) is refused, since a
phantom field on it would disperse twice. The file names the model in this package's namespace
(``"dmipy_fit:C1Stick"``); a reader without dmipy-fit refuses it by name. A model is full-tier with zeros: no
susceptibility source, so a field of zero at any B0; no wall; a static spin's RF response; its bulk relaxation
``exp(-TE / T2_s)`` when declared (RPH.md 3.1).
"""
import numpy as np

__all__ = ["ModelSubstrate", "analytic_substrate"]


class ModelSubstrate:
    """One compartment model, with its parameters fixed, as a substrate a phantom composes.

    Parameters
    ----------
    model : a dmipy-fit compartment model instance (``C1Stick()``, ``C4CylinderGaussianPhaseApproximation()``,
        ``G1Ball()``, ...). A ``DistributedModel`` is refused.
    m0 : float               proton density of the substrate, required as on a pack.
    T2_s, T1_s : float       optional scalar relaxation weights ``exp(-TE / T2)`` and ``exp(-TM / T1)`` of a
                             sequence's echo and mixing times: what fit's ``eta`` models carry.
    name : str               the substrate id in the file (default ``"model/<Name>"``).
    **params                 every parameter of the model except its orientation ``mu``, by the model's own
                             names and units (``lambda_par=1.7e-9``), validated against ``parameter_ranges``.
    """
    kind = "analytic"

    def __init__(self, model, *, m0, T2_s=None, T1_s=None, name=None, **params):
        from .distributions.distribute_models import DistributedModel
        if isinstance(model, DistributedModel):
            raise ValueError(f"{type(model).__name__} carries its own orientation dispersion and is not citable as a "
                             f"substrate: orientation belongs to the phantom, and a phantom field on a dispersed "
                             f"model would disperse it twice. Cite the undispersed model and give the phantom the "
                             f"Watson / Bingham field.")
        if getattr(model, "_model_type", None) != "CompartmentModel":
            raise TypeError(f"{type(model).__name__} is not a compartment model")
        self.model = model
        self.m0 = float(m0)
        self.T2_s = None if T2_s is None else float(T2_s)
        self.T1_s = None if T1_s is None else float(T1_s)
        self.name = name or f"model/{type(model).__name__}"
        names = list(model.parameter_names)
        self.oriented = "mu" in names
        wanted = [n for n in names if n != "mu"]
        missing = [n for n in wanted if n not in params]
        extra = [n for n in params if n not in wanted]
        if missing or extra:
            raise ValueError(f"{type(model).__name__} takes {wanted}; " + (f"missing {missing}" if missing else "") +
                             (f"; unknown {extra}" if extra else ""))
        for n in wanted:
            lo, hi = model.parameter_ranges[n]
            scale = model.parameter_scales[n]
            v = np.asarray(params[n], float)
            if np.any(v / scale < np.asarray(lo)) or np.any(v / scale > np.asarray(hi)):
                raise ValueError(f"{n} = {params[n]} is outside {type(model).__name__}'s range "
                                 f"[{np.asarray(lo) * scale}, {np.asarray(hi) * scale}] (its own units)")
        self.params = {n: (float(params[n]) if np.ndim(params[n]) == 0 else np.asarray(params[n], float).tolist())
                       for n in wanted}
        self._schemes = {}

    @property
    def model_name(self):
        return f"dmipy_fit:{type(self.model).__name__}"

    @property
    def tissue(self):
        """The :class:`~dmipy_replay.spec.tissue.Tissue` this form replays at: its one pool's ``T2`` / ``T1`` when declared,
        else ``None`` (what a phantom reads from every substrate to refuse an inconsistent readout)."""
        if self.T2_s is None and self.T1_s is None:
            return None
        from dmipy_replay.spec.tissue import Tissue
        return Tissue(T2=self.T2_s, T1=self.T1_s)

    def _scheme(self, seq):
        from .core.acquisition_scheme import AcquisitionScheme
        key = id(seq)
        if key not in self._schemes:
            self._schemes = {key: (seq, AcquisitionScheme(seq, require_b0=False))}   # one cached scheme: the current sequence
        return self._schemes[key][1]

    def response(self, seq, pose=None):
        """The model's signal at ``pose`` on ``seq``: complex ``(n_meas,)``. The model's axis is the third column
        of the pose (identity: along z); an isotropic model ignores it. Relaxation weights apply when declared."""
        from dmipy_analytic.harmonics import cart2sphere
        scheme = self._scheme(seq)
        kw = dict(self.params)
        if self.oriented:
            axis = (np.eye(3) if pose is None else np.asarray(pose, float).reshape(3, 3))[:, 2]
            kw["mu"] = cart2sphere(axis)[1:]
        E = np.asarray(self.model(scheme, **kw), np.float64).reshape(-1).astype(np.complex128)
        for exponent in self._relaxation_exponents(seq):
            E = E * np.exp(exponent)
        return E

    def _relaxation_exponents(self, seq):
        if self.T2_s is not None:
            yield -_echo_time(seq) / self.T2_s
        if self.T1_s is not None:
            TM = getattr(seq, "TM", None)
            if TM is not None:
                yield -float(TM) / self.T1_s

    def angular_band(self, seq):
        """Return (L, eps), a degree and absolute sup-norm error for response on seq.

        For E(u) = exp(-a - uᵀMu), write E = exp(-min exponent) exp(-h(1+y)), where h is half the eigenvalue spread and y ∈ [-1,1].
        On the Bernstein ellipse y = -(z+z⁻¹)/2, |z| = exp(t), the Laurent coefficients of exp(h(z+z⁻¹)/2) are nonnegative and symmetric.
        Discarding |j| ≥ k costs at most 2 exp(-min exponent + h(cosh(t)-1) - kt); the retained terms are Chebyshev polynomials in y of axis degree ≤ 2(k-1).

        Restricted cylinders use a separate even Chebyshev expansion in the
        axis cosine. The bound is uniform across measurements and uses float64.
        A model or encoding without a supported bound is refused by name.
        """
        from .signal_models.attenuation import OccupancyGatedModel
        from .signal_models.capped_cylinder_models import (
            CC2CappedCylinderStejskalTannerApproximation, CC3CappedCylinderCallaghanApproximation,
        )
        from .signal_models.cylinder_models import (
            C1Stick, C2CylinderStejskalTannerApproximation, C3CylinderCallaghanApproximation,
            C4CylinderGaussianPhaseApproximation, C5CylinderMatrixMethod, C6MonteCarloReplayCylinder,
        )
        from .signal_models.gaussian_models import G2Zeppelin, G3TemporalZeppelin
        from .signal_models.plane_models import P6MonteCarloReplayPlane
        from .signal_models.replay_models import MonteCarloReplay

        if isinstance(self.model, (C6MonteCarloReplayCylinder, P6MonteCarloReplayPlane,
                                   MonteCarloReplay, OccupancyGatedModel)):
            raise ValueError(f"{self.model_name} has no supported angular band for dispersed replay. "
                             "Put the replay pack itself in the phantom as a substrate "
                             "and let the reader apply the orientation field.")
        if not self.oriented:
            return 0, 0.0
        model = self.model
        model_class = type(model)
        if model_class is CC2CappedCylinderStejskalTannerApproximation:
            raise ValueError(f"{self.model_name} has no supported angular band: "
                             "the slab's 1 - cos formula loses attenuation near the transverse axis")
        if model_class is CC3CappedCylinderCallaghanApproximation:
            raise ValueError(f"{self.model_name} has no supported angular band: "
                             "the finite slab sum can drop its ground mode near the transverse axis")
        if model_class in (C2CylinderStejskalTannerApproximation, C3CylinderCallaghanApproximation,
                           C5CylinderMatrixMethod):
            return self._restricted_cylinder_band(
                seq, matrix_method=model_class is C5CylinderMatrixMethod,
                callaghan=model_class is C3CylinderCallaghanApproximation)
        if model_class not in (C1Stick, C4CylinderGaussianPhaseApproximation, G2Zeppelin, G3TemporalZeppelin):
            raise ValueError(f"{self.model_name} has no supported angular band bound for dispersed replay")

        scheme = self._scheme(seq)
        params = self.params
        if model_class is C4CylinderGaussianPhaseApproximation:
            matrix, offset, residual = model.angular_exponent(scheme, **params)
        else:
            if model_class is C1Stick:
                perpendicular = np.zeros_like(scheme.bvalues)
            elif model_class is G2Zeppelin:
                perpendicular = np.full_like(scheme.bvalues, params["lambda_perp"])
            else:
                perpendicular = model.perpendicular_diffusivity(
                    scheme, lambda_inf=params["lambda_inf"], A=params["A"])
            tensor = scheme.btensor()
            matrix = (params["lambda_par"] - perpendicular)[:, None, None] * tensor
            offset = perpendicular * np.trace(tensor, axis1=1, axis2=2)
            residual = np.zeros_like(offset)

        relaxation = tuple(self._relaxation_exponents(seq))
        if not (np.isfinite(matrix).all() and np.isfinite(offset).all() and np.isfinite(relaxation).all()):
            raise ValueError(f"{self.model_name} has a non-finite exponent in its angular band")

        eigenvalues = np.linalg.eigvalsh(matrix)
        spread = eigenvalues[:, -1] - eigenvalues[:, 0]
        log_relaxation = sum(relaxation)
        log_peak = log_relaxation - offset - eigenvalues[:, 0]
        if not (np.isfinite(spread).all() and np.isfinite(log_peak).all()):
            raise ValueError(f"{self.model_name} has a non-finite exponent range in its angular band")
        if np.all(spread == 0) and np.all(residual == 0):
            return 0, 0.0

        # Half the signal budget covers truncation. Half covers float64
        # evaluation and the cylinder's aligned-axis shortcut. The reader
        # can amplify this residual by (lmax + 1)^2 + 1 in its projection.
        eps = 1e-12
        with np.errstate(divide="ignore"):
            if not np.all(np.log(residual) + log_relaxation <= np.log(eps / 4)):
                raise ValueError(f"{self.model_name} has an aligned-axis shortcut outside its angular error budget")
            varies = log_peak + np.log(-np.expm1(-spread)) > np.log(eps / 2)
        if not varies.any():
            return 0, eps

        # Take h(cosh(t)-1) = budget and solve the tail inequality for k.
        # Using cosh(t)-1 = 2 sinh(t/2)^2 also works for small ellipses.
        budget = log_peak[varies] + np.log(4 / eps)
        t = 2 * np.arcsinh(np.sqrt(budget) / np.sqrt(spread[varies]))
        degree = 2 * (int(np.ceil(np.max(2 * budget / t))) - 1)
        return degree, eps

    def _restricted_cylinder_band(self, seq, *, matrix_method, callaghan):
        """Uniform band on the scheme's nominal axis, with SI phase scales.

        For C2 the squared disk form factor is the characteristic function
        of the difference of two independent uniform disk positions. That
        displacement is bounded by the diameter. The Callaghan disk sum
        has the same phase bound by mode projection. The C5
        forward instead projects the played waveform onto the nominal axis.
        """
        scheme = self._scheme(seq)
        params = self.params
        directions = scheme.gradient_directions
        norm2 = np.einsum("ij,ij->i", directions, directions)
        axial = scheme.bvalues * norm2 * params["lambda_par"]
        log_relaxation = sum(self._relaxation_exponents(seq))
        residual = np.zeros_like(axial)
        roundoff = np.zeros_like(axial)
        name = self.model_name
        if matrix_method:
            transverse, residual, roundoff = _matrix_phase_bound(
                self.model, scheme, params["diameter"], norm2, name)
        else:
            for sub in scheme.protocol:
                if sub.encoding is None or sub.encoding.qvalues is None:
                    raise ValueError(f"{name} requires qvalues for its angular band")
                if callaghan and (
                    sub.encoding.delta is None or sub.encoding.Delta is None
                ):
                    raise ValueError(f"{name} requires diffusion timing for its angular band")
            wave_number = 2 * np.pi * np.abs(scheme.qvalues) * np.sqrt(norm2)
            transverse = wave_number * params["diameter"]
            if callaghan:
                _check_callaghan_band(self.model, scheme.tau, transverse / 2, name)
        if not (np.isfinite(axial).all() and np.isfinite(transverse).all()
                and np.isfinite(log_relaxation)
                and np.isfinite(residual).all() and np.all(axial >= 0)):
            raise ValueError(f"{name} has non-finite or invalid angular band inputs")
        if not (axial.any() or transverse.any()):
            return 0, 0.0
        # Match the Gaussian band's floor. The stiff matrix propagator
        # additionally budgets float64 backward error in its generators.
        floor = 1e-12
        with np.errstate(divide="ignore"):
            if np.any(np.log(residual) + log_relaxation > np.log(floor / 4)):
                raise ValueError(f"{name} exceeds its angular band error budget on the real axis")
        eps = max(floor, 4 * float(np.max(roundoff)) * np.exp(log_relaxation))
        if not np.isfinite(eps):
            raise ValueError(f"{name} has a non-finite float64 angular band budget")
        degree = _restricted_chebyshev_degree(axial, transverse, log_relaxation, eps / 2)
        return degree, eps

    def to_meta(self):
        m = {"id": self.name, "kind": "analytic", "m0": self.m0, "model": self.model_name, "params": dict(self.params)}
        if self.oriented:
            m["oriented"] = True
        if self.T2_s is not None:
            m["T2_s"] = self.T2_s
        if self.T1_s is not None:
            m["T1_s"] = self.T1_s
        return m

    @classmethod
    def from_meta(cls, meta):
        name = str(meta["model"]).split(":", 1)[1]
        model = _model_class(name)()
        return cls(model, m0=meta["m0"], T2_s=meta.get("T2_s"), T1_s=meta.get("T1_s"), name=meta.get("id"),
                   **dict(meta.get("params") or {}))

    def __repr__(self):
        p = ", ".join(f"{k}={v:g}" if np.ndim(v) == 0 else f"{k}={v}" for k, v in self.params.items())
        return f"ModelSubstrate({type(self.model).__name__}(), m0={self.m0:g}{', ' + p if p else ''})"


def analytic_substrate(meta):
    """The reader dmipy-sim calls for a ``"dmipy_fit:<Name>"`` model entry (RPH.md 3.1)."""
    return ModelSubstrate.from_meta(meta)


def _restricted_chebyshev_degree(axial, transverse, log_weight, tolerance):
    """Even Chebyshev degree from ellipse bounds on the restricted kernels.

    On c = cos(theta + it), take s = sin(theta + it). The bounded
    phase term costs transverse * |Im s|. With free axial diffusion,
    maximize a*sinh(t)^2 - a*cosh(2t)*x^2 + k*sinh(t)*x over
    x = |cos(theta)| in [0, 1].
    """
    t = np.geomspace(2 ** -8, 8, 96)[:, None]
    h = np.sinh(t)
    linear = transverse * h
    quadratic = axial * np.cosh(2 * t)
    x = np.ones_like(linear)
    np.divide(linear, 2 * quadratic, out=x, where=quadratic > 0)
    x = np.minimum(x, 1.)
    log_peak = axial * h ** 2 + x * (linear - quadratic * x)
    # Cauchy's coefficient bound is 2 M exp(-j*t). Evenness leaves
    # a geometric tail from degree L+2, with common ratio exp(-2*t).
    required = (log_peak + log_weight + np.log(2 / tolerance)
                - np.log(-np.expm1(-2 * t))) / (2 * t)
    return 2 * max(0, int(np.ceil(np.max(np.min(required, axis=0)))) - 1)


def _check_callaghan_band(model, tau, disk_argument, name):
    """Guard the evaluated finite sums against their removable poles.

    Each term is an overlap of exp(i*q*x) with one real, orthonormal
    Neumann mode, times the opposite-phase overlap and a decay in [0,1].
    Integrating the radial Bessel equation gives the disk overlap factor
    z*J_m'(z)/(z²-root²). The ground mode gives the disk transform.
    Cauchy–Schwarz and Bessel's inequality bound ANY retained subset by
    exp(2*wall_distance*|Im q|), with q here in radians per metre. Reflection
    gives evenness. The forward evaluates overlap quotients, so their
    removable poles still need clearance in float64. Staying below half
    the first retained nonzero root keeps |z²-root²| >= 3*root²/4.
    """
    from dmipy_analytic.restricted.cylinder import neumann_roots_table

    diffusivity = model.diffusion_perpendicular
    roots, functions = model.number_of_roots, model.number_of_functions
    if (roots < 1 or functions < 1 or tau is None or not np.isfinite(tau).all()
            or np.any(tau < 0) or not np.isfinite(diffusivity) or diffusivity < 0):
        raise ValueError(f"{name} requires positive mode counts and finite nonnegative diffusion timing and diffusivity")
    table = neumann_roots_table(roots, functions)
    positive = table[table > 0]
    if positive.size and np.any(disk_argument > positive.min() / 2):
        raise ValueError(f"{name} disk argument is too close to a Callaghan resonance for its angular band")


def _matrix_phase_bound(model, scheme, diameter, norm2, name):
    """Phase bound, real-axis residual and float64 budget for the finite C5 propagator.

    Use the position matrix assembled by the solver, including its
    quadrature and basis truncation. For complex s the Hermitian part of
    -D Lambda - i gamma g s B has top eigenvalue at most
    gamma |g Im s| ||B||. The same norm bound applies to each precession
    in the Strang split, whose real diffusion factors are contractions.
    Reflection changes the sign of B and fixes the ground mode, so the
    ground-state echo is even in s and real on the real axis.
    """
    from dmipy_analytic.constants import GAMMA
    from dmipy_analytic.restricted.matrix_method import MatrixPore
    from .signal_models._matrix_adapter import modes_for

    G, dt = scheme.waveform_on_shared_grid()
    g = np.einsum("mtc,mc->mt", np.asarray(G, np.float64), scheme.gradient_directions)
    if (not np.isfinite(g).all() or not np.isfinite(dt) or dt <= 0
            or not np.isfinite(model.diffusion_perpendicular) or model.diffusion_perpendicular < 0):
        raise ValueError(f"{name} requires finite gradients, a positive step and nonnegative diffusivity")
    pore = MatrixPore("cylinder", diameter, model.diffusion_perpendicular,
                      n_modes=modes_for("cylinder", model.n_modes))
    # eigh in the split solver uses the lower triangle. Comparing the
    # exact-run generator to that symmetric matrix costs a Duhamel term.
    lower = np.tril(pore.B, -1)
    symmetric = lower + lower.T + np.diag(np.diag(pore.B))
    machine_eps = np.finfo(float).eps
    position_norm = np.max(np.abs(np.linalg.eigvalsh(symmetric))) * (1 + symmetric.shape[0] * machine_eps)
    area = GAMMA * dt * np.sum(np.abs(g), axis=1)
    phase = area * position_norm
    skew = area * np.linalg.norm(pore.B - symmetric, ord="fro")

    for row, bound in zip(g, phase):
        nonzero = np.flatnonzero(row)
        if not nonzero.size:
            continue
        active = row[nonzero[0]:nonzero[-1] + 1]
        # Multiplication by a real transverse fraction must preserve the
        # run partition, so the solver's exact/split choice stays fixed.
        steps = np.abs(np.diff(active))
        scale = np.maximum(np.abs(active[:-1]), np.abs(active[1:]))
        if np.any((steps > 0) & (steps <= 4 * machine_eps * scale)):
            raise ValueError(f"{name} cannot certify the matrix solver's run partition")
        # The solver returns the magnitude. With sign-reversed time
        # symmetry the product is V* V (or V* decay V at the centre).
        # Otherwise |F''| <= phase² by twice differentiating the
        # contractive product on real s, so F(s) >= 1 - phase²/2.
        if bound > np.sqrt(2.) and not np.array_equal(active, -active[::-1]):
            raise ValueError(f"{name} cannot certify the sign of the projected matrix echo for its angular band")
    # The forward clips 1 - (u.n)^2 before taking the square root.
    # Replacing it by 1 - (u.n/|n|)^2 costs at most phase²/2 times
    # the difference in the squared transverse fractions, by the
    # evenness of F and the same second-derivative bound.
    # Exact runs reuse exponentials by amplitude rounded to 18 decimal
    # places. A cache collision perturbs a run by at most one such unit.
    cache_error = GAMMA * dt * g.shape[1] * position_norm * 1e-18
    residual = np.expm1(skew) + phase ** 2 / 2 * np.abs(norm2 - 1) + cache_error
    # A relative perturbation of a run generator changes its exponential
    # on the real axis by at most expm1(the perturbation norm), by
    # Duhamel and contractivity. Sum the generator norms over the active
    # gradient steps. Zero-gradient steps use diagonal decay directly.
    # Reserve eight machine epsilons per unit of generator norm for
    # exponential evaluation. Budget the length of the modal dot products
    # at every active step, which also covers a split with negligible decay.
    steps = np.count_nonzero(g, axis=1)
    action = dt * steps * model.diffusion_perpendicular * np.max(pore.lam) + phase
    roundoff = np.expm1(8 * machine_eps * (1 + action + steps * symmetric.shape[0]))
    return phase, residual, roundoff


def _model_class(name):
    import importlib
    from . import signal_models
    for mod_name in signal_models.__all__:
        mod = importlib.import_module(f"dmipy_fit.signal_models.{mod_name}")
        cls = getattr(mod, name, None)
        if cls is not None and getattr(cls, "_model_type", None) == "CompartmentModel":
            return cls
    raise ValueError(f"dmipy_fit defines no compartment model named {name!r}")


def _echo_time(seq):
    if seq.echo_idx < seq.n_t - 1:
        return seq.echo_idx * seq.dt
    enc = getattr(seq, "encoding", None)
    TE = getattr(enc, "TE", None) if enc is not None else None
    if TE is None:
        TE = getattr(seq, "T", None)
    return float(np.max(np.atleast_1d(TE)))
