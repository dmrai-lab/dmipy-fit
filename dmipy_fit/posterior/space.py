"""The working coordinates of the sampler and the priors on them.

The sampler moves in unconstrained coordinates ``u``; each block maps to the model's own parameters:

- a **scalar** free parameter ``x`` (SI) in ``(lo, hi)``: ``x = lo + (hi - lo) * sigmoid(u)``, Jacobian
  ``(hi - lo) sigmoid(u) sigmoid(-u)``;
- an **orientation** ``mu = (theta, phi)``: three coordinates ``z`` with a standard normal density; the direction
  ``z / |z|`` is uniform on the sphere (the radius is a nuisance variable that the model does not see), and
  ``theta = arccos(z_3 / |z|)``, ``phi = atan2(z_2, z_1)``. There is no pole and no boundary in ``phi``;
- the **partial volumes** (``N``, bound to ``sum = 1``): ``N - 1`` coordinates ``z``, ``f = softmax(z, 0)``, Jacobian
  ``prod_k f_k`` (the density of ``N - 1`` of the fractions with respect to ``z``);
- a sampled noise level ``sigma``, as a scalar.

The model's parameter ranges, scales, free / fixed / linked flags are read from the model (the ones ``fit`` uses);
values go to the model's own forward ``simulate_signal`` in SI. ``native_log_prior`` is the log prior density in the
model's own measure (scalars: per SI unit; orientation: per unit solid angle, a constant; fractions: Lebesgue measure
on ``N - 1`` fractions), and ``working_log_density`` adds the Jacobian terms so that the sampler's target is the
posterior in ``u``.
"""
import numpy as np

from .priors import Beta, Dirichlet, Prior, Uniform, UniformSphere

__all__ = ["ParameterSpace"]

_U_MAX = 20.0   # |u| clip: sigmoid(20) = 1 - 2e-9, far outside any posterior mass


def _log_sigmoid(u):
    return -np.logaddexp(0.0, -u)


class ParameterSpace:
    """The free parameters of ``model``, their priors, and the maps between native and working coordinates.

    ``sigma``: ``None`` (not sampled) or a :class:`Prior` with ``sigma_range`` the bounds it is cut to.
    """

    def __init__(self, model, priors, sigma_prior=None, sigma_range=None):
        priors = dict(priors or {})
        free = [n for n in model.parameter_names if model.parameter_optimization_flags.get(n, True)]
        self.model = model
        offsets, pos = {}, 0
        for n, card in model.parameter_cardinality.items():
            offsets[n] = pos
            pos += card
        self.n_vector = pos
        pv = [n for n in model.partial_volume_names]
        pv_free = [n for n in pv if n in free]
        if pv_free and len(pv_free) != len(pv):
            raise ValueError("the partial volumes must be all free or all fixed: free "
                             f"{pv_free}, fixed {[n for n in pv if n not in pv_free]}")
        self.scalars, self.spheres = [], []
        for n in free:
            if n in pv:
                continue
            card = model.parameter_cardinality[n]
            if model.parameter_types[n] == "orientation" and card == 2:
                self.spheres.append((n, offsets[n]))
            elif card == 1:
                lo, hi = (np.asarray(model.parameter_ranges[n], float).ravel() * float(
                    np.ravel(model.parameter_scales[n])[0]))
                self.scalars.append(self._scalar(n, offsets[n], lo, hi, priors.pop(n, None)))
            else:
                raise ValueError(f"{n} (cardinality {card}, type {model.parameter_types[n]!r}) is neither a scalar "
                                 "nor an orientation: fix it first (model.set_fixed_parameter)")
        for n, _ in self.spheres:
            if not isinstance(priors.pop(n, UniformSphere()), UniformSphere):
                raise ValueError(f"{n}: the only prior of an orientation is UniformSphere()")
        self.orientation_names = [n for n, _ in self.spheres]
        self.sphere_columns = []         # set below, once the layout is known
        self.fractions = [(n, offsets[n]) for n in pv_free]
        self.ratio = None
        self.dirichlet = Dirichlet(1.0)
        ratio_keys = [k for k in priors if "/" in k]
        if len(ratio_keys) > 1:
            raise ValueError(f"one prior on a ratio of fractions at most, got {ratio_keys}")
        if ratio_keys:
            if "fractions" in priors:
                raise ValueError("a prior on a ratio of fractions replaces the Dirichlet prior: give one of them")
            key = ratio_keys[0]
            num, den = (s.strip() for s in key.split("/"))
            names = [n for n, _ in self.fractions]
            if num not in names or den not in names or num == den:
                raise ValueError(f"the ratio {key!r} needs two different free partial volumes of {names}")
            prior = priors.pop(key)
            if not isinstance(prior, Prior):
                raise ValueError(f"the prior of the ratio {key!r} must be a scalar prior")
            if isinstance(prior, Beta):
                raise ValueError("a ratio lives on (0, inf): use Uniform(low, high), LogNormal, Gamma or Normal")
            prior.bounds(0.0, np.inf)    # a Uniform needs its own finite bounds
            self.ratio = (names.index(num), names.index(den), prior, key)
        if "fractions" in priors:
            if not self.fractions:
                raise ValueError("the model has no free partial volumes: no prior on 'fractions'")
            self.dirichlet = priors.pop("fractions")
            if not isinstance(self.dirichlet, Dirichlet):
                raise ValueError("the prior of 'fractions' must be Dirichlet(alpha)")
            if self.dirichlet.alpha.size not in (1, len(self.fractions)):
                raise ValueError(f"Dirichlet alpha needs 1 or {len(self.fractions)} values")
        self.sigma = None
        if sigma_prior is not None:
            self.sigma = self._scalar("sigma", None, sigma_range[0], sigma_range[1], sigma_prior)
        if priors:
            raise ValueError(f"priors for {sorted(priors)}: not free parameters of the model (free: {free}; also "
                             "'fractions', a ratio 'partial_volume_i/partial_volume_j'); a fixed or linked "
                             "parameter has no prior, the noise level is given by sigma=")
        self.d_scalar = len(self.scalars)
        self.d_sphere = 3 * len(self.spheres)
        self.d_simplex = max(len(self.fractions) - 1, 0)
        self.sphere_columns = [slice(self.d_scalar + 3 * i, self.d_scalar + 3 * i + 3) for i in range(len(self.spheres))]
        self.d = self.d_scalar + self.d_sphere + self.d_simplex + (self.sigma is not None)
        if self.d == 0:
            raise ValueError("nothing to sample: the model has no free parameter")

    @staticmethod
    def _scalar(name, index, lo, hi, prior):
        prior = Uniform() if prior is None else prior
        if not isinstance(prior, Prior):
            raise ValueError(f"{name}: expected a scalar prior (Uniform, Beta, LogNormal, Gamma, Normal), got "
                             f"{prior!r}")
        lo2, hi2 = prior.bounds(lo, hi)
        return {"name": name, "index": index, "lo": lo2, "hi": hi2, "range": (lo, hi), "prior": prior}

    # layout of u: scalars | spheres | simplex | sigma
    def _split(self, u):
        a = self.d_scalar
        b = a + self.d_sphere
        c = b + self.d_simplex
        return u[..., :a], u[..., a:b].reshape(u.shape[:-1] + (-1, 3)), u[..., b:c], u[..., c:]

    def _scalar_x(self, spec, u):
        u = np.clip(u, -_U_MAX, _U_MAX)
        x = spec["lo"] + (spec["hi"] - spec["lo"]) * 1.0 / (1.0 + np.exp(-u))
        return x, np.log(spec["hi"] - spec["lo"]) + _log_sigmoid(u) + _log_sigmoid(-u)

    def decode(self, u):
        """Native values of working coordinates ``u`` ``(..., d)``.

        Returns ``(values, native_log_prior, log_jacobian)``: ``values`` maps each free parameter name to its SI
        array (orientation: ``(..., 2)``; ``'sigma'`` if sampled), the two sums are ``(...)``.
        """
        us, uz, uf, usig = self._split(u)
        values, lp, lj = {}, np.zeros(u.shape[:-1]), np.zeros(u.shape[:-1])
        for i, spec in enumerate(self.scalars):
            x, jac = self._scalar_x(spec, us[..., i])
            values[spec["name"]] = x
            lp = lp + spec["prior"].log_density(x, *spec["range"])
            lj = lj + jac
        for i, (name, _) in enumerate(self.spheres):
            z = uz[..., i, :]
            r = np.linalg.norm(z, axis=-1)
            theta = np.arccos(np.clip(z[..., 2] / np.maximum(r, 1e-300), -1.0, 1.0))
            values[name] = np.stack([theta, np.arctan2(z[..., 1], z[..., 0])], axis=-1)
            lj = lj - 0.5 * r ** 2          # the radius: a standard normal density in three dimensions
        if self.fractions:
            ze = np.concatenate([uf, np.zeros(uf.shape[:-1] + (1,))], axis=-1)
            logf = ze - np.logaddexp.reduce(ze, axis=-1, keepdims=True)
            f = np.exp(logf)
            for k, (name, _) in enumerate(self.fractions):
                values[name] = f[..., k]
            lj = lj + logf.sum(axis=-1)
            if self.ratio is not None:
                i, j, prior, _ = self.ratio
                logr = ze[..., i] - ze[..., j]
                lp = lp + prior.log_density(np.exp(np.clip(logr, -700, 700)), 0.0, np.inf) + 2.0 * np.logaddexp(0.0, logr)
            else:
                lp = lp + ((self.dirichlet.alpha - 1.0) * logf).sum(axis=-1)
        if self.sigma is not None:
            x, jac = self._scalar_x(self.sigma, usig[..., 0])
            values["sigma"] = x
            lp = lp + self.sigma["prior"].log_density(x, *self.sigma["range"])
            lj = lj + jac
        return values, lp, lj

    def fill_vector(self, template, values, shape):
        """Full parameter vectors ``shape + (n_vector,)``: ``template`` ``(n_vector,)`` broadcast, free entries set
        from ``values`` (as returned by :meth:`decode`) with leading shape ``shape``."""
        V = np.broadcast_to(template, shape + (self.n_vector,)).copy()
        for spec in self.scalars:
            V[..., spec["index"]] = values[spec["name"]]
        for name, idx in self.spheres:
            V[..., idx:idx + 2] = values[name]
        for name, idx in self.fractions:
            V[..., idx] = values[name]
        return V

    def encode(self, rng, chains, given=None):
        """Starting working coordinates ``(chains, d)``: ``given`` (native, per chain) where a value is supplied,
        else dispersed over the whole support (uniform in the bounds, uniform on the sphere, uniform on the
        simplex, uniform in the bounds for sigma)."""
        given = given or {}
        u = np.empty((chains, self.d))
        cols, col = {}, 0
        for spec in self.scalars:
            cols[spec["name"]] = col
            col += 1
        for name, _ in self.spheres:
            cols[name] = col
            col += 3
        simplex_col = col
        col += self.d_simplex
        if self.sigma is not None:
            cols["sigma"] = col
        for spec in self.scalars + ([self.sigma] if self.sigma is not None else []):
            c = cols[spec["name"]]
            if spec["name"] in given:
                x = np.asarray(given[spec["name"]], float)
                if not np.all((x > spec["lo"]) & (x < spec["hi"])):
                    raise ValueError(f"init for {spec['name']} must lie inside ({spec['lo']}, {spec['hi']})")
                t = (x - spec["lo"]) / (spec["hi"] - spec["lo"])
            else:
                t = rng.uniform(0.02, 0.98, size=chains)
            u[:, c] = np.log(t) - np.log1p(-t)
        for name, _ in self.spheres:
            c = cols[name]
            if name in given:
                th, ph = np.asarray(given[name], float)[..., 0], np.asarray(given[name], float)[..., 1]
                u[:, c:c + 3] = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=-1)
            else:
                z = rng.standard_normal((chains, 3))
                u[:, c:c + 3] = z / np.linalg.norm(z, axis=-1, keepdims=True)
        if self.fractions:
            names = [n for n, _ in self.fractions]
            if any(n in given for n in names):
                if not all(n in given for n in names):
                    raise ValueError(f"init: give all of {names} or none")
                f = np.stack([np.asarray(given[n], float) * np.ones(chains) for n in names], axis=-1)
                f = f / f.sum(axis=-1, keepdims=True)
            else:
                f = rng.dirichlet(np.ones(len(names)), size=chains)
            f = np.maximum(f, 1e-6)
            u[:, simplex_col:simplex_col + self.d_simplex] = np.log(f[:, :-1]) - np.log(f[:, -1:])
        return u

    def describe(self):
        """``{name: description}`` of the priors in force."""
        out = {s["name"]: f"{s['prior'].describe()} on ({s['lo']:.6g}, {s['hi']:.6g})" for s in self.scalars}
        for name, _ in self.spheres:
            out[name] = "UniformSphere() (uniform on the sphere, not in the angles)"
        if self.fractions:
            names = [n for n, _ in self.fractions]
            if self.ratio is not None:
                out["fractions"] = (f"ratio {self.ratio[3]} ~ {self.ratio[2].describe()}, the rest as the uniform "
                                    f"measure on the simplex of {names}")
            else:
                out["fractions"] = f"{self.dirichlet.describe()} on the simplex of {names}"
        if self.sigma is not None:
            out["sigma"] = f"{self.sigma['prior'].describe()} on ({self.sigma['lo']:.6g}, {self.sigma['hi']:.6g})"
        return out

