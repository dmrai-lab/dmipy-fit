from scipy.optimize import brute, minimize
import os as _os
import warnings
from ..utils.utils import cart2mu
import numpy as np
from ..utils.sh_basis import optional_module

numba, have_numba = optional_module("numba")

SPHERES_PATH = _os.path.join(_os.path.dirname(__file__), '..', 'data', 'spheres')

__all__ = [
    'GlobalBruteOptimizer',
    'Brute2FineOptimizer',
    'nested_to_normalized_fractions',
    'normalized_to_nested_fractions_array',
    'find_minimum_argument',
    'bound_parameter_counts',
    'warn_if_parameters_on_bounds'
]


class GlobalBruteOptimizer:
    r"""
    Brute-Force optimizer. Given a model and an acquisition scheme, first
    computes a global grid of parameters and corresponding signal attenuations.
    All parameters except the spherical orientation parameter 'mu' are
    sampled between their corresponding parameter_ranges in 'Ns' equal steps.
    For 'mu' a spherical grid of 'N_sphere_samples" points is used, which were
    generated using the work of Caruyer et al. [1].

    When calling the function with measured data, the closest parameters are
    return based on the sum-squared error between the signal grid and the data.

    Parameters
    ----------
    model: dmipy MultiCompartmentModel instance,
        Can be composed of any model combination.
    acquisition_scheme: PGSEAcquisitionScheme instance,
        acquisition scheme of the to-be-fitted data.
    x0_vector: array of size (Nparameters,)
        optional initial guess parameters. As long as the initial guess does
        not vary voxel-by-voxel the parameter grid will be estimated, only
        including the initial guess value for the parameters that were included
        in x0_vector.
    Ns: integer,
        number of equally spaced sampling points for regular parameters.
    N_sphere_sampled: integer,
        number of sampled sphere points to sample orientation 'mu'.

    References
    ----------
    .. [1] Caruyer, Emmanuel, et al. "Design of multishell sampling schemes
        with uniform coverage in diffusion MRI." Magnetic resonance in medicine
        69.6 (2013): 1534-1540.
    """
    _citations = {
        'definition': [
            {'key': 'caruyer2013', 'authors': 'Caruyer E, Lenglet C, Sapiro G, Deriche R',
             'title': 'Design of multishell sampling schemes with uniform coverage in diffusion MRI',
             'journal': 'Magnetic Resonance in Medicine',
             'year': 2013, 'doi': '10.1002/mrm.24736'},
        ],
        'default_parameters': {},
    }
    _validity_constraints = []

    def __init__(self, model, acquisition_scheme,
                 x0_vector=None, Ns=5, N_sphere_samples=30):
        self.model = model
        self.acquisition_scheme = acquisition_scheme
        self.x0_vector = x0_vector
        self.Ns = Ns

        if x0_vector is None:
            self.global_optimization_grid = True
            x0_vector = np.tile(np.nan, len(model.bounds_for_optimization))
            self.precompute_signal_grid(model, x0_vector, Ns, N_sphere_samples)
        elif x0_vector.squeeze().ndim == 1 and np.any(np.isnan(x0_vector)):
            self.global_optimization_grid = True
            self.precompute_signal_grid(
                model, x0_vector.squeeze(), Ns, N_sphere_samples)
        elif np.all(np.isnan(x0_vector.reshape([-1, x0_vector.shape[-1]])[0])):
            x0_vector_ = np.tile(np.nan, len(model.bounds_for_optimization))
            self.global_optimization_grid = True
            self.precompute_signal_grid(
                model, x0_vector_, Ns, N_sphere_samples)
        else:
            self.global_optimization_grid = False
            msg = "Cannot estimate signal grid with voxel-dependent x0_vector."
            print(msg)

    def precompute_signal_grid(self, model, x0_vector, Ns, N_sphere_samples):
        """
        Function that estimates the parameter grid and corresponding signal
        attenuation.

        NOTE: In the current implementation initial guesses for volume
        fractions are still ignored
        """

        # import sphere array mu as (theta, phi)
        sphere_vertices = np.loadtxt(
            SPHERES_PATH + "/01-shells-" + str(N_sphere_samples) + ".txt",
            skiprows=1)[:, 1:]
        mu = cart2mu(sphere_vertices)
        grids_per_mu = []
        N_model_fracts = 0
        parameter_cardinality_items = list(model.parameter_cardinality.items())
        if self.model.N_models > 1:
            N_model_fracts = self.model.N_models
            parameter_cardinality_items = parameter_cardinality_items[
                :-N_model_fracts
            ]

        max_cardinality = np.max(list(model.parameter_cardinality.values()))
        for card_counter in range(max_cardinality):
            per_parameter_vectors = []
            counter = 0
            for name, card in parameter_cardinality_items:
                par_range = model.parameter_ranges[name]
                opt_flag = model.parameter_optimization_flags[name]
                if card == 1:
                    if np.isnan(x0_vector[counter]) and not opt_flag:
                        # passive parameter: use midpoint, don't grid-search
                        midpoint = ((par_range[0] + par_range[1]) / 2. *
                                    model.parameter_scales[name])
                        per_parameter_vectors.append([midpoint])
                    elif np.isnan(x0_vector[counter]):
                        per_parameter_vectors.append(np.linspace(
                            par_range[0], par_range[1], Ns) *
                            model.parameter_scales[name])
                    else:
                        per_parameter_vectors.append([x0_vector[counter]])
                    counter += 1
                if card == 2:
                    if np.isnan(x0_vector[counter]):
                        per_parameter_vectors.append(
                            mu[:, card_counter] *
                            model.parameter_scales[name][0])
                    else:
                        per_parameter_vectors.append(
                            [x0_vector[counter + card_counter]])
                    per_parameter_vectors.append(np.nan)
                    counter += 2
            # append nested volume fractions now.
            if self.model.N_models > 1:
                for _ in range(N_model_fracts - 1):
                    per_parameter_vectors.append(np.linspace(0., 1., Ns))
            grids_per_mu.append(np.meshgrid(*per_parameter_vectors))

        counter = 0
        param_dict = {}
        for name, card in parameter_cardinality_items:
            if card == 1:
                param_dict[name] = grids_per_mu[0][counter].reshape(-1)
                counter += 1
            if card == 2:
                param_dict[name] = np.concatenate(
                    [grids_per_mu[0][counter][..., None],
                     grids_per_mu[1][counter][..., None]], axis=-1).reshape(
                    [-1, 2])
                counter += 2

        # now add nested to regular volume fractions
        if self.model.N_models > 1:
            nested_fractions = grids_per_mu[0][-(N_model_fracts - 1):]
            lin_nested_fractions = [
                fracts.reshape(-1) for fracts in nested_fractions]
            lin_fractions = np.empty(
                (len(lin_nested_fractions[0]), N_model_fracts))
            for i in range(len(lin_nested_fractions[0])):
                lin_fractions[i] = nested_to_normalized_fractions(
                    np.r_[[fract[i] for fract in lin_nested_fractions]])

            counter = 0
            for name, card in list(model.parameter_cardinality.items())[
                    -N_model_fracts:]:
                param_dict[name] = lin_fractions[:, counter]
                counter += 1

        self.parameter_grid = model.parameters_to_parameter_vector(
            **param_dict)
        self.signal_grid = model.simulate_signal(
            self.acquisition_scheme, self.parameter_grid)

    def __call__(self, data, parameter_scale_normalization=True):
        """
        Calculates the closest parameter combination based on the sum-squared
        distances between the measured data and the simulated signal grid.

        Parameters
        ----------
        data: array of size (Ndata,),
            array containing the measured signal attenuation.
        parameter_scale_normalization: bool,
            option whether to return the model parameters in their 'true' scale
            or in the normalized scale where they are all around scale O(1).

        Returns
        -------
        parameters_brute: array of size (Nparameters,),
            estimated closest model parameters in the parameter grid.
        """
        if self.global_optimization_grid is True:
            argmin = find_minimum_argument(self.signal_grid, data)
            parameters_brute = self.parameter_grid[argmin]
            if parameter_scale_normalization:
                return parameters_brute / self.model.scales_for_optimization
            return parameters_brute
        else:
            msg = "Global Parameter Grid could not be set because parameter "
            msg += "initial condition is voxel dependent."
            raise ValueError(msg)

    def _grid_costs(self, data):
        "The sum-squared error of every point of the signal grid to `data`."
        return np.sum((self.signal_grid - np.asarray(data, dtype=float)) ** 2,
                      axis=-1)

    def _slice_ids_per_parameter(self):
        """For every gridded parameter, the grid-slice index of each grid point.

        Returns a list of (name, slice_ids) over the logical parameters in
        `parameter_cardinality` order; `slice_ids` has one entry per grid point
        and identifies the point's value of that parameter (all cardinality
        components together, so an orientation is one slice per sphere point).
        """
        grid = self.parameter_grid
        slices = []
        position = 0
        for name, card in self.model.parameter_cardinality.items():
            block = grid[:, position:position + card]
            position += card
            _, ids = np.unique(block, axis=0, return_inverse=True)
            slices.append((name, ids))
        return slices

    def refinement_starts(self, data, n_starts=None):
        """Up to `n_starts` grid points (by default `Ns`) as starts for the refining stage.

        Returns an array of shape (k, Nparameters) in the optimizer's
        normalized units, with k <= n_starts, for `Brute2FineOptimizer`.

        The first start is the grid point with the lowest sum-squared error to
        `data`, as `__call__` returns. A coarse grid can rank a flat region of
        the objective above the basin that holds the true minimum -- near zero
        cylinder diameter the signal barely changes with the diameter, so the
        best grid point can sit at the lower bound while the refinement from
        the next diameter value reaches the true minimum -- and a local
        refinement started in the flat region stops at the bound without
        moving. The further starts therefore do not take the next-best points,
        which can all sit in that same region: they take the best-scoring
        points of the other grid slices of the parameter whose slices differ
        most in their best score, best slice first, so that no two starts share
        that parameter's grid value and the starts do not all sit in one valley
        of the objective -- one start per slice of that parameter's range, at
        most `Ns` starts in all. `Brute2FineOptimizer` refines from the further
        starts one after another while the best answer so far ends on a bound
        of an optimized scalar parameter, the measured signature of the flat
        region, and keeps the lowest objective.
        """
        if self.global_optimization_grid is not True:
            msg = "Global Parameter Grid could not be set because parameter "
            msg += "initial condition is voxel dependent."
            raise ValueError(msg)
        if n_starts is None:
            n_starts = self.Ns
        costs = self._grid_costs(data)
        first = find_minimum_argument(self.signal_grid, data)
        order = np.argsort(costs, kind='stable')
        chosen = [first]
        if n_starts > 1:
            spread_ids = None
            spread_key = None
            for _name, ids in self._slice_ids_per_parameter():
                n_slices = int(ids.max()) + 1
                if n_slices < 2:
                    continue
                slice_best = np.full(n_slices, np.inf)
                np.minimum.at(slice_best, ids, costs)
                low, high = slice_best.min(), slice_best.max()
                spread = ((high - low) / (high + low)
                          if (high + low) > 0 else 0.)
                key = (spread, high)
                if spread_key is None or key > spread_key:
                    spread_key = key
                    spread_ids = ids
            if spread_ids is not None:
                used = {spread_ids[first]}
                for idx in order:
                    if len(chosen) >= n_starts:
                        break
                    if spread_ids[idx] not in used:
                        used.add(spread_ids[idx])
                        chosen.append(idx)
        return (self.parameter_grid[chosen] /
                self.model.scales_for_optimization)


class Brute2FineOptimizer:
    """
    Brute force optimizer with refining. Essentially this function does both
    the brute force optimization like GlobalBruteOptimizer (without treating
    mu differently, which is currently suboptimal), but then follows it with
    a gradient-descent based refining step [1, 2] to find the local minimum.

    All parameters are optimized within their parameter_bounds. Volume
    fraction are optimized by 'nesting' them, such that given a set of models
    :math:`m_1...m_N`, and the partial volume ratios math:`v_1...v_{N-1}`, the
    partial volume function is

    .. math::
        v_1 m_1 + (1 - v_1) v_2 m_2 + ... + (1 - v_1)...(1-v_{N-1}) m_N

    Parameters
    ----------
    model: dmipy MultiCompartmentModel instance,
        Can be composed of any model combination.
    acquisition_scheme: PGSEAcquisitionScheme instance,
        acquisition scheme of the to-be-fitted data.
    Ns: integer,
        number of equally spaced sampling points for regular parameters.

    References
    ----------
    .. [1] Byrd, R H and P Lu and J. Nocedal. 1995. A Limited Memory Algorithm
        for Bound Constrained Optimization. SIAM Journal on Scientific and
        Statistical Computing 16 (5): 1190-1208.
    .. [2] Zhu, C and R H Byrd and J Nocedal. 1997. L-BFGS-B: Algorithm 778:
        L-BFGS-B, FORTRAN routines for large scale bound constrained
        optimization. ACM Transactions on Mathematical Software 23 (4):
        550-560.
    """
    _citations = {
        'definition': [
            {'key': 'byrd1995', 'authors': 'Byrd RH, Lu P, Nocedal J',
             'title': 'A limited memory algorithm for bound constrained optimization',
             'journal': 'SIAM Journal on Scientific Computing',
             'year': 1995, 'doi': '10.1137/0916069'},
        ],
        'default_parameters': {},
    }
    _validity_constraints = []

    def __init__(self, model, acquisition_scheme, Ns=5):
        self.model = model
        self.acquisition_scheme = acquisition_scheme
        self.Ns = Ns
        # refinements run so far (one per start refined), for inspection
        self.n_refinements = 0
        self._uses_table = bool(getattr(model, 'tabulation_errors', None))
        if model.N_models > 1 and model.volume_fractions_fixed:
            self.obj_func = self.objective_function_vf_fixed
        else:
            self.obj_func = self.objective_function

    def objective_function(self, parameter_vector, data):
        "The objective function for brute-force and gradient-based optimizer."
        _, residual = self._residual(parameter_vector, data)
        return np.dot(residual, residual) / len(data)

    def objective_function_vf_fixed(self, parameter_vector, data, vf):
        "The objective function if the volume fractions have been fixed."
        _, residual = self._residual(parameter_vector, data, vf)
        return np.dot(residual, residual) / len(data)

    def _residual(self, parameter_vector, data, vf=None):
        if vf is not None:
            parameter_vector_ = np.hstack([parameter_vector, vf])
        elif self.model.N_models > 1:
            nested_fractions = parameter_vector[-(self.model.N_models - 1):]
            normalized_fractions = nested_to_normalized_fractions(
                nested_fractions)
            parameter_vector_ = np.r_[
                parameter_vector[:-(self.model.N_models - 1)],
                normalized_fractions]
        else:
            parameter_vector_ = parameter_vector
        parameter_vector_ = (
            parameter_vector_ * self.model.scales_for_optimization)
        parameters = {}
        parameters.update(
            self.model.parameter_vector_to_parameters(parameter_vector_)
        )
        if vf is None:
            E_model = self.model(self.acquisition_scheme, **parameters)
        else:
            E_model_sep = self.model(
                self.acquisition_scheme, quantity="stochastic cost function", **parameters)
            E_model = np.dot(E_model_sep, vf)
        return parameters, E_model - data

    def _tabulated_objective(self, x, bounds, data, vf=None):
        parameters, residual = self._residual(x, data, vf)
        objective = np.dot(residual, residual) / len(data)
        derivatives = self.model.tabulated_signal_derivatives(
            self.acquisition_scheme, parameters, fixed_fractions=vf is not None)
        gradient = np.zeros_like(x)
        names = [name for name, card in self.model.parameter_cardinality.items() for _ in range(card)]
        scales = self.model.scales_for_optimization
        step = np.sqrt(np.finfo(float).eps)
        for i, (name, (lo, hi)) in enumerate(zip(names, bounds)):
            if lo == hi:
                continue
            if name in derivatives:
                gradient[i] = 2 * np.dot(residual, derivatives[name]) * scales[i] / len(data)
            else:
                trial = x.copy()
                if hi - x[i] >= x[i] - lo:
                    trial[i] = min(x[i] + step, hi)
                else:
                    trial[i] = max(x[i] - step, lo)
                _, shifted = self._residual(trial, data, vf)
                gradient[i] = np.dot(shifted - residual, shifted + residual) / (len(data) * (trial[i] - x[i]))
        return objective, gradient

    def _refine(self, x0, fit_args, bounds):
        """The local L-BFGS-B stage, run on the objective in units of its value at ``x0``.

        L-BFGS-B stops when the decrease of the objective, ``(f_k - f_{k+1}) / max(|f_k|, |f_{k+1}|, 1)``, or the
        largest projected gradient component falls below a threshold. Both measures are absolute for an objective
        below one, and the mean squared residual of a signal attenuation is of order ``1e-3``, with a gradient in a
        parameter whose range is large (an exchange rate in s^-1) smaller still: the solver then stops at the
        first iterate, wherever the coarse stage left it. Dividing the objective by its value at ``x0`` makes the
        objective of order one and both measures relative to the residual the coarse stage left; both thresholds
        are set to the double-precision epsilon, i.e. the solver runs until no further representable decrease
        remains. An objective that is zero at ``x0`` is already at its minimum.
        """
        f0 = self.obj_func(x0, *fit_args)
        if f0 == 0.0:
            return np.asarray(x0, dtype=float)
        eps = np.finfo(float).eps

        if self._uses_table:
            def relative_value_and_gradient(x, *args):
                value, gradient = self._tabulated_objective(x, bounds, *args)
                return value / f0, gradient / f0

            return minimize(relative_value_and_gradient, x0, args=fit_args, jac=True, bounds=bounds,
                            method='L-BFGS-B', options={'ftol': eps, 'gtol': eps}).x

        def relative_objective(x, *args):
            return self.obj_func(x, *args) / f0

        return minimize(relative_objective, x0, args=fit_args, bounds=bounds, method='L-BFGS-B',
                        options={'ftol': eps, 'gtol': eps}).x

    def __call__(self, data, x0_vector):
        """
        Estimates the model parameters given the measured signal attenuation
        and one or more initial parameter guesses. For parameters that are not
        given an initial guess, we find a good first guess using a brute-force
        approach.

        Parameters
        ----------
        data: array of size (Ndata,),
            array containing the measured signal attenuation.
        x0_vector: array of size (Nparameters,) or (Nstarts, Nparameters),
            initial guess array that either contains a float for parameters
            with an initial guess or None for parameters that have no guess.
            With several rows, as returned by
            `GlobalBruteOptimizer.refinement_starts`, the first row is refined
            and, while the best answer so far lies on a bound of an optimized
            scalar parameter -- the signature of a flat region of the objective
            that the coarse grid ranked above the true basin -- the next row is
            refined too, until an answer inside its range has the lowest
            objective or every row is used; the result with the lowest objective
            is returned, and among equal objectives the earlier row is kept.
            With fixed volume fractions only the first row is used, as the rows
            differ only in values that the refinement holds fixed.

        Returns
        -------
        x_fine: array of size (Nparameters,),
            array of the optimized model parameters.
        """
        x0_vector = np.asarray(x0_vector, dtype=float)
        if x0_vector.ndim == 1:
            x0_vector = x0_vector[None, :]
        if self.model.N_models > 1 and self.model.volume_fractions_fixed:
            x0_vector = x0_vector[:1]
        x_fine, objective = self._fit_from_start(data, x0_vector[0])
        self.n_refinements += 1
        # While the best answer so far lies on a bound of an optimized scalar
        # parameter, the coarse grid may have ranked a flat region of the
        # objective above the basin that holds the true minimum: refine from
        # the next start and keep the lowest objective.
        for x0_row in x0_vector[1:]:
            if not bound_parameter_counts(self.model, x_fine[None, :]):
                break
            x_alt, objective_alt = self._fit_from_start(data, x0_row)
            self.n_refinements += 1
            if objective_alt < objective:
                x_fine, objective = x_alt, objective_alt
        return x_fine

    def _fit_from_start(self, data, x0_vector):
        """Refine one start; returns the fitted vector and its objective.

        `x0_vector` is one start of size (Nparameters,), with NaN for
        parameters without an initial guess. The objective is evaluated at the
        refined point in the nested-fraction units the refinement optimized,
        so the objectives of several starts are comparable.
        """
        bounds = self.model.bounds_for_optimization
        bounds_brute = []
        bounds_fine = list(bounds)
        opt_flags = self.model.opt_params_for_optimization
        for i, x0_ in enumerate(x0_vector):
            if np.isnan(x0_) and opt_flags[i] is False:
                # passive parameter: use midpoint, fix fine bounds too
                midpoint = (bounds[i][0] + bounds[i][1]) / 2.
                bounds_brute.append(slice(midpoint, midpoint + 1e-2, None))
                bounds_fine[i] = np.r_[midpoint, midpoint]
            elif np.isnan(x0_):
                bounds_brute.append(
                    slice(bounds[i][0], bounds[i][1],
                          (bounds[i][1] - bounds[i][0]) / float(self.Ns)))
            else:
                bounds_brute.append(slice(x0_, x0_ + 1e-2, None))
                if opt_flags[i] is False:
                    bounds_fine[i] = np.r_[x0_, x0_]

        if self.model.N_models > 1 and not self.model.volume_fractions_fixed:
            # go to nested bounds
            bounds_brute = bounds_brute[:-1]
            bounds_fine = bounds_fine[:-1]
            x0_vector = x0_vector[:-1]
            fit_args: tuple = (data,)
        elif self.model.N_models > 1 and self.model.volume_fractions_fixed:
            # separate nonlinear and linear parameters
            vfs = x0_vector[-self.model.N_models:]
            bounds_brute = bounds_brute[:-self.model.N_models]
            bounds_fine = bounds_fine[:-self.model.N_models]
            x0_vector = x0_vector[:-self.model.N_models]
            fit_args = (data, vfs)
        else:
            fit_args = (data,)

        if np.any(np.isnan(x0_vector)):
            x0_brute = brute(
                self.obj_func, ranges=bounds_brute, args=fit_args,
                finish=None)
        else:
            x0_brute = x0_vector

        x_fine_nested = self._refine(x0_brute, fit_args, bounds_fine)
        objective = self.obj_func(x_fine_nested, *fit_args)
        if self.model.N_models > 1 and not self.model.volume_fractions_fixed:
            nested_fractions = x_fine_nested[-(self.model.N_models - 1):]
            normalized_fractions = nested_to_normalized_fractions(
                nested_fractions)
            x_fine = np.r_[
                x_fine_nested[:-(self.model.N_models - 1)],
                normalized_fractions]
        elif self.model.N_models > 1 and self.model.volume_fractions_fixed:
            x_fine = np.hstack([x_fine_nested, vfs])
        else:
            x_fine = x_fine_nested
        return x_fine, objective


def bound_parameter_counts(model, parameter_vectors, rtol=1e-6):
    """Count, per optimized scalar parameter, the fitted vectors on a bound.

    Parameters
    ----------
    model: dmipy MultiCompartmentModel instance,
        the fitted model; only scalar parameters flagged for optimization are
        checked. Orientations are skipped: a pole coordinate is a singularity
        of the parameterization, not a constraint the data violated (axes are
        compared up to sign and at the poles). Coefficient vectors are skipped:
        they have no per-component physical range. Passive and fixed parameters
        are skipped.
    parameter_vectors: array of size (Nvectors, Nparameters),
        fitted parameter vectors in the optimizer's normalized units, as
        `model.bounds_for_optimization`.
    rtol: float,
        a component counts as on a bound when it lies within `rtol` of its
        range's width from that bound.

    Returns
    -------
    counts: dict,
        {parameter_name: number of vectors on a bound of that parameter's
        range}, only for parameters with at least one such vector.
    """
    vectors = np.atleast_2d(np.asarray(parameter_vectors, dtype=float))
    bounds = model.bounds_for_optimization
    counts = {}
    position = 0
    for name, card in model.parameter_cardinality.items():
        if card != 1 or not model.parameter_optimization_flags[name]:
            position += card
            continue
        low, high = bounds[position]
        tolerance = rtol * (high - low)
        column = vectors[:, position]
        position += 1
        on_bound = (column <= low + tolerance) | (column >= high - tolerance)
        count = int(np.count_nonzero(on_bound))
        if count:
            counts[name] = count
    return counts


def warn_if_parameters_on_bounds(model, parameter_vectors, rtol=1e-6):
    """Warn once when fitted scalar parameters lie on a bound of their range.

    The warning names every optimized scalar parameter that ended on a bound of
    its range and the number of fitted vectors affected; the fitted values
    themselves are kept. See `bound_parameter_counts` for the arguments and for
    which parameters are checked.
    """
    counts = bound_parameter_counts(model, parameter_vectors, rtol)
    if not counts:
        return
    n_vectors = len(np.atleast_2d(parameter_vectors))
    details = ', '.join(
        '{} in {} of {} voxels'.format(name, count, n_vectors)
        for name, count in counts.items())
    warnings.warn(
        'The fit ended on a bound of the parameter range for ' + details +
        '. The fitted values are kept; a parameter on a bound can mean the '
        'data do not constrain it inside its range.',
        UserWarning, stacklevel=2)


def nested_to_normalized_fractions(nested_fractions):
    "Calculates the normal volume fractions from nested ones."
    N = len(nested_fractions)
    normalized_fractions = np.zeros(N + 1)
    remaining_fraction = 1.
    for i in range(N):
        normalized_fractions[i] = remaining_fraction * nested_fractions[i]
        remaining_fraction -= normalized_fractions[i]
    normalized_fractions[-1] = remaining_fraction
    return normalized_fractions


def normalized_to_nested_fractions_array(normalized_fractions):
    "Calculates the nested volume fractions from normal ones."
    norm_fracts = np.atleast_2d(normalized_fractions)
    N = norm_fracts.shape[-1]
    nested_fractions = np.zeros(np.r_[norm_fracts.shape[:-1], N - 1])
    remaining_fraction = np.ones(norm_fracts.shape[:-1])
    for i in range(N - 1):
        nested_fractions[..., i] = normalized_fractions[...,
                                                        i] / remaining_fraction
        remaining_fraction -= normalized_fractions[..., i]
    return nested_fractions


if have_numba:
    @numba.njit()
    def find_minimum_argument(data_grid, signal):
        cost = np.zeros(len(data_grid))
        for i in range(len(data_grid)):
            diff = data_grid[i] - signal
            cost[i] = np.dot(diff, diff)
        return np.argmin(cost)
else:
    def find_minimum_argument(data_grid, signal):
        """
        Finds the index in the simulated data_grid that has the
        lowest sum-squared error to the signal.
        """
        return np.argmin(np.sum((data_grid - signal) ** 2, axis=-1))
