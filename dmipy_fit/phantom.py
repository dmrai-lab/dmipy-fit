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

        The bound is uniform across measurements and uses float64. Models
        that need an axis but lack a supported exponent are refused by name.
        """
        from .signal_models.cylinder_models import C1Stick, C4CylinderGaussianPhaseApproximation
        from .signal_models.gaussian_models import G2Zeppelin, G3TemporalZeppelin

        if not self.oriented:
            return 0, 0.0
        model = self.model
        model_class = type(model)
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
    enc = getattr(seq, "encoding", None)
    TE = getattr(enc, "TE", None) if enc is not None else None
    if TE is None:
        TE = getattr(seq, "T", None)
    return float(np.max(np.atleast_1d(TE)))
