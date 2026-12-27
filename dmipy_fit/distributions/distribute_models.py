import copy
import inspect
import warnings
import weakref
from collections import OrderedDict
from itertools import chain
from typing import Any

import numpy as np
from scipy.special import eval_legendre

from . import distributions
from ..core.signal_model_properties import (
    AnisotropicSignalModelProperties, largest_diffusivity, zonal_harmonics_by_quadrature)
from ..signal_models._kernel_lm import even_order
from ..utils import utils
from ..utils.sh_analytical import (
    DENSITY_TOP_ORDER, MIN_TRUNCATION_TOLERANCE, bingham_energy_per_order, truncation_bound, watson_sh_stable,
    watson_zonal_ratios_stable)
from ..utils.spherical_convolution import sh_convolution
from ..utils.utils import T1_tortuosity, add_linked_parameters, parameter_equality

# (scheme -> kind of warning -> the models already warned about it), weak on both sides: a deleted model or scheme leaves no mark that a
# later object of the same id() could inherit
_WARNED: "weakref.WeakKeyDictionary[Any, dict[str, weakref.WeakSet[Any]]]" = weakref.WeakKeyDictionary()

__all__ = [
    'DistributedModel',
    'SD1WatsonDistributed',
    'SD2BinghamDistributed',
    'DD1GammaDistributed',
    'DD2PoissonDistributed',
    'ReturnFixedValue'
]


# the default tolerance (absolute, on the attenuation) of the Watson truncation bound of a waveform scheme
DEFAULT_SH_TOLERANCE = 1e-4


class DistributedModel:
    "Contains various properties of distributed models."
    _citations = {
        'definition': [
            {'key': 'kaden2007', 'authors': 'Kaden E, Knosche TR, Anwander A',
             'title': 'Parametric spherical deconvolution: inferring anatomical connectivity using diffusion MR imaging',
             'journal': 'NeuroImage',
             'year': 2007, 'doi': '10.1016/j.neuroimage.2007.07.023'},
        ],
        'default_parameters': {},
    }
    _validity_constraints = []
    _spherical_mean = False

    # The distribution itself (its kernel and quadrature) fits in float32; the
    # precision a distributed compartment requires is read from its own models.
    required_precision = 'float32'

    def _check_for_double_model_class_instances(self):
        "Checks if there are no models with the same class instantiation."
        if len(self.models) != len(set(self.models)):
            msg = "Each model in the multi-compartment model must be "
            msg += "instantiated separately. For example, to make a model "
            msg += "with two sticks, the models must be given as "
            msg += "models = [stick1, stick2], not as "
            msg += "models = [stick1, stick1]."
            raise ValueError(msg)

    def _check_for_dispersable_models(self):
        """
        Checks if a model can be dispersed, i.e. has a rotational harmonics
        representation.
        """
        for i, model in enumerate(self.models):
            try:
                callable(model.rotational_harmonics_representation)
            except AttributeError:
                msg = "Cannot disperse models input {}. ".format(i)
                msg += "It has no rotational_harmonics_representation."
                raise AttributeError(msg)

    def _check_for_distributable_models(self):
        "Checks if the to-be distributed parameter is in the input models."
        for i, model in enumerate(self.models):
            if self.target_parameter not in model.parameter_ranges:
                msg = "Cannot distribute models input {}. ".format(i)
                msg += "It has no {} as parameter.".format(
                    self.target_parameter)
                raise AttributeError(msg)

    def _check_for_same_parameter_type(self):
        """
        For gamma distribution, checks if sphere/cylinder models are not
        mixed.
        """
        parameter_types = [model.parameter_types[self.target_parameter]
                           for model in self.models]
        if len(np.unique(parameter_types)) > 1:
            msg = "Cannot mix models with different parameter types. "
            msg += "Current input parameter types are {}.".format(
                parameter_types)
            raise AttributeError(msg)

    def _prepare_parameters(self, models_and_distribution):
        """
        Prepares the DistributedModel parameter properties for both the
        distribution and the distributed models.
        """
        self.model_names = []
        model_counts = {}

        for model in models_and_distribution:
            if model.__class__ not in model_counts:
                model_counts[model.__class__] = 1
            else:
                model_counts[model.__class__] += 1

            self.model_names.append(
                '{}_{:d}_'.format(
                    model.__class__.__name__,
                    model_counts[model.__class__]
                )
            )

        self.parameter_ranges = OrderedDict({
            model_name + k: v
            for model, model_name in zip(models_and_distribution,
                                         self.model_names)
            for k, v in model.parameter_ranges.items()
        })

        self.parameter_scales = OrderedDict({
            model_name + k: v
            for model, model_name in zip(models_and_distribution,
                                         self.model_names)
            for k, v in model.parameter_scales.items()
        })

        self.parameter_types = OrderedDict({
            model_name + k: v
            for model, model_name in zip(models_and_distribution,
                                         self.model_names)
            for k, v in model.parameter_types.items()
        })

        self._parameter_map = {
            model_name + k: (model, k)
            for model, model_name in zip(models_and_distribution,
                                         self.model_names)
            for k in model.parameter_ranges
        }

        self._inverted_parameter_map = {
            v: k for k, v in self._parameter_map.items()
        }

        self.parameter_cardinality = OrderedDict([
            (k, len(np.atleast_2d(self.parameter_ranges[k])))
            for k in self.parameter_ranges
        ])

    def _delete_orientation_from_parameters(self):
        "Removes orientation parameters from input models."
        orientation_counter = 0
        for model in self.models:
            for param_name, param_type in model.parameter_types.items():
                if param_type == 'orientation':
                    appended_param_name = self._inverted_parameter_map[
                        model, param_name]
                    del self.parameter_ranges[appended_param_name]
                    del self.parameter_scales[appended_param_name]
                    del self.parameter_cardinality[appended_param_name]
                    del self.parameter_types[appended_param_name]
                    orientation_counter += 1
        if orientation_counter == 0:
            msg = 'At least one input model must have an orientation '
            msg += 'parameter.'
            raise ValueError(msg)

    def _delete_target_parameter_from_parameters(self):
        "Removes the to-be-distributed parameter from the parameter list."
        for model in self.models:
            parameter_name = self._inverted_parameter_map[
                (model, self.target_parameter)
            ]
            del self.parameter_ranges[parameter_name]
            del self.parameter_scales[parameter_name]
            del self.parameter_cardinality[parameter_name]
            del self.parameter_types[parameter_name]

    def _prepare_partial_volumes(self):
        "Prepares the partial volumes for the DistributedModel."
        if len(self.models) > 1:
            self.partial_volume_names = [
                'partial_volume_{:d}'.format(i)
                for i in range(len(self.models) - 1)
            ]

            for i, partial_volume_name in enumerate(self.partial_volume_names):
                self.parameter_ranges[partial_volume_name] = (0.01, .99)
                self.parameter_scales[partial_volume_name] = 1.
                self._parameter_map[partial_volume_name] = (
                    None, partial_volume_name
                )
                self.parameter_types[partial_volume_name] = 'normal'
                self._inverted_parameter_map[(None, partial_volume_name)] = \
                    partial_volume_name
                self.parameter_cardinality[partial_volume_name] = 1

    def _prepare_parameter_links(self):
        "Prepares the parameter links, if they are given."
        for i, parameter_function in enumerate(self.parameter_links):
            parameter_model, parameter_name, parameter_function, arguments = \
                parameter_function

            if (
                    (parameter_model, parameter_name)
                    not in self._inverted_parameter_map
            ):
                raise ValueError(
                    "Parameter function {} doesn't exist".format(i)
                )

            parameter_name = self._inverted_parameter_map[
                (parameter_model, parameter_name)
            ]

            del self.parameter_ranges[parameter_name]
            del self.parameter_scales[parameter_name]
            del self.parameter_cardinality[parameter_name]
            del self.parameter_types[parameter_name]

    def add_linked_parameters_to_parameters(self, parameters):
        """
        Adds the linked parameters to the optimized parameters.

        Parameters
        ----------
        parameters: dictionary of model parameters,
            contains the optimized parameters.

        Returns
        -------
        parameters: dictionary of model parameters,
            contains the optimzed and linked parameters.
        """
        return add_linked_parameters(self.parameter_links, self._inverted_parameter_map, parameters)

    def set_fixed_parameter(self, parameter_name, value):
        """
        Allows the user to fix an optimization parameter to a static value.
        The fixed parameter will be removed from the optimized parameters and
        added as a linked parameter.

        Parameters
        ----------
        parameter_name: string
            name of the to-be-fixed parameters, see self.parameter_names.
        value: float or list of corresponding parameter_cardinality.
            the value to fix the parameter at in SI units.
        """
        if parameter_name in self.parameter_ranges.keys():
            card = self.parameter_cardinality[parameter_name]
            if card == 1:
                if isinstance(value, int):
                    value = float(value)
                if not isinstance(value, float):
                    msg = '{} can only be fixed to a float value.'.format(
                        parameter_name)
                    raise ValueError(msg)
            elif card == 2:
                value = np.array(value, dtype=float)
                if value.shape != (2,):
                    msg = '{} can only be fixed '.format(parameter_name)
                    msg += 'to an array or list of length 2.'
                    raise ValueError(msg)
            model, name = self._parameter_map[parameter_name]
            parameter_link = (model, name, ReturnFixedValue(value), [])
            self.parameter_links.append(parameter_link)
            del self.parameter_ranges[parameter_name]
            del self.parameter_scales[parameter_name]
            del self.parameter_cardinality[parameter_name]
            del self.parameter_types[parameter_name]
        else:
            msg = '{} does not exist or has already been fixed.'.format(
                parameter_name)
            raise ValueError(msg)

    def set_tortuous_parameter(self, lambda_perp,
                               lambda_par,
                               volume_fraction_intra):
        """
        Allows the user to set a tortuosity constraint on the perpendicular
        diffusivity of the extra-axonal compartment, which depends on the
        intra-axonal volume fraction and parallel diffusivity.

        The perpendicular diffusivity parameter will be removed from the
        optimized parameters and added as a linked parameter.

        Parameters
        ----------
        lambda_perp: string
            name of the perpendicular diffusivity parameter, see
            self.parameter_names.
        lambda_par: string
            name of the parallel diffusivity parameter, see
            self.parameter_names.
        volume_fraction_intra: string
            name of the intra-axonal volume fraction parameter, see
            self.parameter_names.
        """
        params = [lambda_perp, lambda_par, volume_fraction_intra]
        for param in params:
            try:
                self.parameter_ranges[param]
            except KeyError:
                print("{} does not exist or has already been fixed.".format(
                    param))
                return None

        tortuosity = T1_tortuosity()
        model, name = self._parameter_map[lambda_perp]
        self.parameter_links.append([model, name, tortuosity, [
            self._parameter_map[lambda_par],
            self._parameter_map[volume_fraction_intra]]])
        del self.parameter_ranges[lambda_perp]
        del self.parameter_scales[lambda_perp]
        del self.parameter_cardinality[lambda_perp]
        del self.parameter_types[lambda_perp]

        # Attach tortuosity citation and constraint for the citation graph
        if not hasattr(self, '_tortuosity_citations'):
            self._tortuosity_citations = []
        self._tortuosity_citations.append(
            {'key': 'szafer1995', 'authors': 'Szafer A, Zhong J, Gore JC',
             'title': 'Theoretical model for water diffusion in tissues',
             'journal': 'Magnetic Resonance in Medicine',
             'year': 1995, 'doi': '10.1002/mrm.1910330708'})
        if not hasattr(self, '_tortuosity_constraints'):
            self._tortuosity_constraints = []
        self._tortuosity_constraints.append(
            {'id': 'tortuosity_assumption',
             'name': 'Tortuosity constraint',
             'condition_human': 'Extra-neurite perpendicular diffusivity linked '
                                'to parallel diffusivity via D_perp = D_par * '
                                '(1 - f_intra). Assumes well-mixed extra-axonal '
                                'space with tortuosity determined solely by '
                                'intra-neurite volume fraction.',
             'severity': 'warning',
             'source_key': 'szafer1995'})

    def set_equal_parameter(self, parameter_name_in, parameter_name_out):
        """
        Allows the user to set two parameters equal to each other. This is used
        for example in the NODDI model to set the parallel diffusivities of the
        Stick and Zeppelin compartment to the same value.

        The second input parameter will be removed from the optimized
        parameters and added as a linked parameter.

        Parameters
        ----------
        parameter_name_in: string
            the first parameter name, see self.parameter_names.
        parameter_name_out: string,
            the second parameter name, see self.parameter_names. This is the
            parameter that will be removed form the optimzed parameters.
        """
        params = [parameter_name_in, parameter_name_out]
        for param in params:
            try:
                self.parameter_ranges[param]
            except KeyError:
                print("{} does not exist or has already been fixed.".format(
                    param))
                return None
        model, name = self._parameter_map[parameter_name_out]
        self.parameter_links.append([model, name, parameter_equality, [
            self._parameter_map[parameter_name_in]]])
        del self.parameter_ranges[parameter_name_out]
        del self.parameter_scales[parameter_name_out]
        del self.parameter_cardinality[parameter_name_out]
        del self.parameter_types[parameter_name_out]

    def copy(self):
        """
        Retuns a different instantiation of the DistributedModel with the same
        configuration, which can be used together with the original in a
        MultiCompartmentModel. For example, to do NODDI with multiple
        orientations.
        """
        return copy.copy(self)

    def _quadrature_rotational_harmonics(self, acquisition_scheme, kwargs):
        """The harmonics of this model's signal along z (``kwargs`` pin its axis): Gauss-Legendre in cos(theta) over
        as many angles as the kernel's width asks (``zonal_harmonics_by_quadrature``)."""
        kwargs = dict(kwargs)
        sh_order = kwargs.pop('sh_order', None)
        return zonal_harmonics_by_quadrature(
            lambda rh_scheme: self(rh_scheme, **kwargs), acquisition_scheme, type(self).__name__, sh_order,
            diffusivity=largest_diffusivity(kwargs), axial_diffusivity=self._axial_diffusivity(kwargs),
            exponent_cap=self._exponent_cap(kwargs))

    def _axial_diffusivity(self, kwargs):
        """The smallest ``lambda_ax`` of the models this one sums or averages without spreading their axes (a bundle of
        fixed axes; ``|sum f_i E_i| <= sum f_i |E_i| <= exp(-b min lambda_i u^2)`` for fractions summing to one), or
        ``None`` where one of them has no such factor or the distribution spreads the axes (a Watson or Bingham: the
        spread widens the kernel beyond ``exp(-b lambda u^2)``)."""
        if getattr(self, 'distribution', None) is not None:
            return None
        kwargs = self.add_linked_parameters_to_parameters(dict(kwargs))
        values = []
        for model in self.models:
            inner = {p: kwargs.get(self._inverted_parameter_map[(model, p)]) for p in model.parameter_ranges}
            value = getattr(model, '_axial_diffusivity', lambda _kwargs: None)(inner)
            if value is None:
                return None
            values.append(value)
        return min(values) if values else None

    # A dispersed kernel is the inner kernel smoothed by the density: Funk-Hecke, its harmonics are the inner ones times
    # the density's ``r_l``, which fall as ``exp(-l (l + 1) / (4 kappa))`` for a Watson of concentration kappa (a Bingham's
    # concentrations are at most kappa, its coefficients no wider). Above ``l = sqrt(84 kappa)`` less than 1e-9 is left,
    # however narrow the inner kernel. The harmonics of ``exp(-e u^2)`` reach about ``9 sqrt(e)`` (what the node count of
    # ``quadrature_nodes`` is made for), so a dispersed kernel is carried by the nodes of ``e = 84 kappa / 81``: the cap
    # is four times that, ``4 kappa``, and no more nodes are spent on the inner kernel's width.
    _DISPERSION_EXPONENT_PER_KAPPA = 4.0

    def _exponent_cap(self, kwargs):
        """The largest exponent ``b lambda`` of this model's kernel on the interval: ``4 kappa`` of a Watson or Bingham
        density (above), ``None`` where there is no such density."""
        distribution = getattr(self, 'distribution', None)
        if not isinstance(distribution, (distributions.SD1Watson, distributions.SD2Bingham)):
            return None
        odi = kwargs.get(self._inverted_parameter_map[(distribution, 'odi')])
        if odi is None:
            return None
        kappa = float(np.max(distributions.odi2kappa(np.asarray(odi, dtype=float))))
        return self._DISPERSION_EXPONENT_PER_KAPPA * kappa

    def _set_required_acquisition_parameters(self):
        self._required_acquisition_parameters = []
        for model in self.models:
            self._required_acquisition_parameters += (
                model._required_acquisition_parameters)
        self._required_acquisition_parameters = np.unique(
            self._required_acquisition_parameters).tolist()

    @property
    def parameter_names(self):
        "Retuns the DistributedModel parameter names."
        return self.parameter_ranges.keys()

    def __call__(self, acquisition_scheme, **kwargs):
        """
        The DistributedModel function call. If the model is spherical
        distribution it will return a spherical harmonics-convolved model.
        If it is a spatial distribution then it returns an integrated model.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
            An acquisition scheme that has been instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.
        """
        if hasattr(self, 'distribution'):
            if self._model_type == 'SphericalDistributedModel':
                return self.sh_convolved_model(acquisition_scheme, **kwargs)
            elif self._model_type == 'SpatialDistributedModel':
                return self.integrated_model(acquisition_scheme, **kwargs)
            else:
                raise RuntimeError(
                    'Cannot generate signal for unknown distribution type '
                    '{}'.format(self._model_type))
        else:
            return self.bundle_model(acquisition_scheme, **kwargs)

    def bundle_model(self, acquisition_scheme, **kwargs):
        """
        Simple bundle model that does not apply any distribution. It can be
        considered a sub-multi-compartment model that allows for tortuosity
        constraints.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
            An acquisition scheme that has been instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.
        """
        kwargs = self.add_linked_parameters_to_parameters(
            kwargs
        )

        if len(self.models) > 1:
            partial_volumes = [
                kwargs[p] for p in self.partial_volume_names
            ]
        else:
            partial_volumes = []

        remaining_volume_fraction = 1.
        E = 0.
        for model_name, model, partial_volume in zip(
                self.model_names, self.models,
                chain(partial_volumes, [None])
        ):
            parameters = {}
            for parameter in model.parameter_ranges:
                parameter_name = self._inverted_parameter_map[
                    (model, parameter)
                ]
                parameters[parameter] = kwargs.get(
                    parameter_name
                )

            if partial_volume is not None:
                volume_fraction = remaining_volume_fraction * partial_volume
                remaining_volume_fraction = (
                    remaining_volume_fraction - volume_fraction)
            else:
                volume_fraction = remaining_volume_fraction
            E += volume_fraction * model(acquisition_scheme, **parameters)
        return E

    # --- the harmonic order of the waveform path -----------------------------------------------------------
    # A Watson density is truncated at order L and the kernel with it; the error of that truncation is bounded
    # (``watson_truncation_bound``) and L is the smallest of 8, 12, ..., ``_WAVEFORM_L_MAX_CEILING`` whose bound is
    # within ``sh_tolerance`` for every measurement. Other distributions have no such bound here and keep the
    # order 8 their waveform path always used.
    distribution: Any          # set by the concrete distributed model
    models: list[Any]          # the compartments, set by the concrete distributed model
    l_max = None
    sh_tolerance = DEFAULT_SH_TOLERANCE
    # never below 8, the order the waveform path always used: where it already meets the tolerance the values do not
    # move (a lower order within the tolerance would only add truncation error to a value that was closer)
    _WAVEFORM_L_MAX_FLOOR = 8
    # The order the declared range needs (odi 0.02 to 0.99, beta_fraction 0 to 1, b up to 150 ms/um^2, lambda up to
    # 3 um^2/ms; a stick, the narrowest kernel): the smallest order within 1e-4 of the truncation bound is at most 32,
    # and 44 within the lowest tolerance admitted (1e-7). Beyond the range, or a tolerance below that, the ceiling's order
    # is taken and a warning says what bound is left. The cost of the kernel's coefficients grows with the order.
    _WAVEFORM_L_MAX_CEILING = 48
    _ANALYTIC_WATSON_MAX_ORDER = 14   # the Watson recurrence of dmipy-analytic holds to here (it loses digits above ~24)
    _FIRST_PASS_ORDER = 20         # the PGSE path's first look at the kernels' spectrum (clinical weighting stops here)

    @staticmethod
    def _kernel_takes_order(model):
        """True where ``model.signal_lm`` takes an explicit harmonic order and the model gives ``int E^2``, the two
        things the truncation bound needs. A kernel with a fixed order of its own keeps it."""
        try:
            takes_l_max = 'l_max' in inspect.signature(model.signal_lm).parameters
        except (TypeError, ValueError):
            takes_l_max = False
        return takes_l_max and hasattr(model, 'signal_squared_integral')

    # the rounding of the coefficients: ``S`` is a sum of ``n_coef`` products of float64 coefficients, each built by a
    # quadrature (a few ulp, and a Watson coefficient a recurrence's worth more); ``16 n_coef eps sum|E_lm w_lm|`` is
    # that sum's worst-case rounding at 16 ulp per term, many orders below any truncation bound the tolerance admits
    _COEFFICIENT_ULP = 16.0

    def _checked_attenuation(self, S, E_lm, w_lm, bound_row, acquisition_scheme, model_name, kappa, L):
        """The dispersed attenuation ``S`` of each row, or a refusal.

        A row's value may leave [0, 1] only by what its own truncation bound (the order ``L`` it was expanded at) and
        the rounding of its coefficients explain; it is then the expansion's ringing and is clipped into [0, 1]. A
        weak signal can be zeroed that way (at high b and a narrow dispersion the true value is of the order of the
        bound). Beyond that the coefficients are wrong or the input is not a tissue (a kernel gain, a negative
        diffusivity), and clipping would hide it: refused. An exact b = 0 row has attenuation exactly 1 whatever the
        distribution, so its normalisation is checked within the rounding and the value is never clipped.
        """
        eps = np.finfo(np.float64).eps
        rounding = self._COEFFICIENT_ULP * E_lm.shape[1] * eps * (np.abs(E_lm) @ np.abs(w_lm))
        zero_b = np.asarray(acquisition_scheme.bvalues) == 0
        slack = bound_row + rounding
        finite = np.isfinite(S)
        with np.errstate(invalid='ignore'):
            ok = finite & np.where(zero_b, np.abs(S - 1.0) <= rounding, (S >= -slack) & (S <= 1.0 + slack))
        if not np.all(ok):
            bad = int(np.flatnonzero(~ok)[0])
            raise ValueError(
                "{}: l_max={} gives an unphysical attenuation (range {:.6g} to {:.6g}) for '{}' at kappa={:.4g}: row {}"
                " ({}) is {:.9g}, outside what its truncation bound {:.3g} and coefficient rounding {:.3g} explain; "
                "a kernel or an input (a negative diffusivity) is at fault, or use a lower l_max or leave it "
                "unset.".format(
                    type(self).__name__, L, float(np.nanmin(S)), float(np.nanmax(S)), model_name, kappa, bad,
                    "b = 0, normalisation" if zero_b[bad] else "physical range [0, 1]", float(S[bad]),
                    float(bound_row[bad]), float(rounding[bad])))
        return np.where(zero_b, S, np.clip(S, 0.0, 1.0))

    def _waveform_dispersed_signal(self, model_name, model, acquisition_scheme, parameters,
                                   distribution_parameters, odf_lm):
        """``int E(n) w(n) dOmega`` of one compartment on a waveform scheme: ``E_lm . w_lm`` at the order the
        distribution requires (see above)."""
        bounded = isinstance(self.distribution, (distributions.SD1Watson, distributions.SD2Bingham))
        if not bounded or not self._kernel_takes_order(model):
            # no bound for this pair: the kernel's own fixed order (8 for the built-in kernels), as before
            if self.l_max is not None:
                raise ValueError(
                    "{}: l_max={} was requested, but '{}' has no order to set here (its signal_lm takes no l_max, or "
                    "it gives no signal_squared_integral) or the distribution is neither a Watson nor a Bingham".format(
                        type(self).__name__, self.l_max, model_name))
            E_lm = model.signal_lm(acquisition_scheme, **parameters)
            n = min(E_lm.shape[1], len(odf_lm))
            if self._first_warning_of(acquisition_scheme, 'unbounded'):
                warnings.warn(
                    "{}: '{}' has no truncation bound on a waveform scheme (its signal_lm takes no l_max, or it gives no "
                    "signal_squared_integral): the density is expanded to the {} coefficients the kernel gives, with "
                    "no bound on the error left.".format(type(self).__name__, model_name, n), UserWarning, stacklevel=3)
            return E_lm[:, :n] @ odf_lm[:n]
        kappa = float(np.asarray(distributions.odi2kappa(distribution_parameters['odi'])).flat[0])
        # the density's energy above each order, the same for a Watson and a Bingham (``beta_fraction`` 0 is a Watson)
        tail = self._distribution_tail_energy(distribution_parameters, DENSITY_TOP_ORDER)
        sq = model.signal_squared_integral(acquisition_scheme, **parameters)
        tol = self.sh_tolerance
        if self.l_max is not None:
            candidates = [self.l_max]
        else:
            candidates = range(self._WAVEFORM_L_MAX_FLOOR, self._WAVEFORM_L_MAX_CEILING + 1, 4)
        bound = np.inf
        for L in candidates:
            E_lm = model.signal_lm(acquisition_scheme, l_max=L, **parameters)
            bound_row = truncation_bound(E_lm, sq, tail[L // 2] if L // 2 < len(tail) else 0.0, L)
            bound = float(np.max(bound_row))
            if bound <= tol:
                break
        else:
            # the bound is not met at the ceiling (or at the order the user chose): the last order is taken and said so, once
            self._warn_truncation(
                acquisition_scheme, model_name, kappa, None, L, bound, tol,
                "l_max={} was chosen".format(self.l_max) if self.l_max is not None else
                "no order up to {} meets it".format(self._WAVEFORM_L_MAX_CEILING))
        # the density's coefficients by quadrature: the upward recurrence of the analytic Watson ones loses every digit
        # above order ~24 at small kappa
        if isinstance(self.distribution, distributions.SD1Watson):
            w_lm = watson_sh_stable(utils.unitsphere2cart_1d(distribution_parameters['mu']), kappa, L)
        else:
            w_lm = np.asarray(self.distribution.spherical_harmonics_representation(
                sh_order=L, **distribution_parameters))
        S = E_lm @ w_lm
        return self._checked_attenuation(S, E_lm, w_lm, bound_row, acquisition_scheme, model_name, kappa, L)

    def _first_warning_of(self, acquisition_scheme, kind):
        """True the first time this model warns of ``kind`` for this scheme, False after. The mark is held weakly by the
        scheme and by the model: a model or scheme deleted and one that later gets its ``id()`` do not share it."""
        seen = _WARNED.setdefault(acquisition_scheme, {}).setdefault(kind, weakref.WeakSet())
        if self in seen:
            return False
        seen.add(self)
        return True

    def _warn_truncation(self, acquisition_scheme, model_name, kappa, b, order, bound, tol, reason):
        """ONE ``UserWarning`` per model and scheme: the harmonic order is what ``reason`` allows and the truncation bound
        left is ``bound`` (above ``tol``). An evaluation inside a parameter's range never raises (a fit visits all of it)."""
        if not self._first_warning_of(acquisition_scheme, 'truncation'):
            return
        warnings.warn(
            "{}: '{}' at kappa={:.4g}{}: {}; harmonic order {} leaves a truncation bound of {:.3g}, above "
            "sh_tolerance={:g}. The signal carries up to that error (and is within the physical range). Relax the "
            "tolerance, or use a larger odi (smaller concentration), a lower b, or raise the ceiling "
            "(_WAVEFORM_L_MAX_CEILING).".format(
                type(self).__name__, model_name, kappa, '' if b is None else ", b = {:g} s/m^2".format(b), reason, order,
                bound, tol), UserWarning, stacklevel=3)

    def sh_convolved_model(self, acquisition_scheme, **kwargs):
        """
        The spherical harmonics convolved function call for spherically
        distributions like Watson and Bingham.

        For waveform-based acquisition schemes (those with a stored G(t) array,
        i.e. acquisition_scheme._G is not None), a direct SH inner product path
        is used: each model must implement signal_lm(scheme, **params) returning
        E_lm of shape (n_m, 45), and the dispersed signal is E_lm @ odf_lm.
        This path is exact for arbitrary rotating waveforms (STE / PTE and other
        tensor-valued encodings) where the fiber response is not axisymmetric.

        For PGSE schemes (acquisition_scheme._G is None), the classical
        rotational-harmonics (RH) convolution path is used: the model's
        rotational_harmonics_representation() is convolved with the ODF SH
        per shell.

        Parameters
        ----------
        acquisition_scheme : AcquisitionScheme or PGSEAcquisitionScheme,
            An acquisition scheme instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.
        """
        kwargs = self.add_linked_parameters_to_parameters(kwargs)

        distribution_parameters = {}
        for parameter in self.distribution.parameter_ranges:
            parameter_name = self._inverted_parameter_map[
                (self.distribution, parameter)
            ]
            distribution_parameters[parameter] = kwargs.get(parameter_name)
        adaptive = (not (hasattr(acquisition_scheme, '_G') and acquisition_scheme._G is not None)
                    and isinstance(self.distribution, (distributions.SD1Watson, distributions.SD2Bingham)))
        if not adaptive:
            sh_distribution = self.distribution.spherical_harmonics_representation(**distribution_parameters)

        if len(self.models) > 1:
            partial_volumes = [
                kwargs[p] for p in self.partial_volume_names
            ]
        else:
            partial_volumes = []

        remaining_volume_fraction = 1.

        # --- Waveform path: SH inner product E_lm @ odf_lm ---
        use_waveform_path = (
            hasattr(acquisition_scheme, '_G')
            and acquisition_scheme._G is not None
        )

        if use_waveform_path:
            E = np.zeros(acquisition_scheme.number_of_measurements)
            odf_lm = np.asarray(sh_distribution, dtype=np.float64)

            for model_name, model, partial_volume in zip(
                    self.model_names, self.models,
                    chain(partial_volumes, [None])
            ):
                if not hasattr(model, 'signal_lm'):
                    raise AttributeError(
                        "Model '{}' does not implement signal_lm() and cannot "
                        "be used with a waveform-based acquisition scheme. "
                        "signal_lm(scheme) is required for dispersed-signal "
                        "computation with rotating/tensor-valued waveforms. "
                        "Use a PGSE scheme or add signal_lm() to the "
                        "model.".format(model_name)
                    )
                parameters = {}
                for parameter in model.parameter_ranges:
                    parameter_name = self._inverted_parameter_map[
                        (model, parameter)
                    ]
                    parameters[parameter] = kwargs.get(parameter_name)

                if partial_volume is not None:
                    volume_fraction = remaining_volume_fraction * partial_volume
                    remaining_volume_fraction -= volume_fraction
                else:
                    volume_fraction = remaining_volume_fraction

                S = self._waveform_dispersed_signal(
                    model_name, model, acquisition_scheme, parameters,
                    distribution_parameters, odf_lm)   # (n_m,)

                T2 = parameters.get('T2')
                if (T2 is not None
                        and not np.isnan(np.asarray(T2, dtype=float).flat[0])
                        and acquisition_scheme.TE is not None):
                    S = S * np.exp(-acquisition_scheme.TE / T2)

                E += volume_fraction * S
            return E

        # --- PGSE path: classical rotational-harmonics convolution ---
        # an adaptive order follows the truncation bound (see ``_pgse_shell_orders``): the kernels' harmonics to a
        # first order, and to the ceiling only where that cannot show the bound met; the distribution's up to the
        # order the shells end up needing
        compartments = []     # (name, model, parameters, volume fraction)
        for model_name, model, partial_volume in zip(
                self.model_names, self.models,
                chain(partial_volumes, [None])
        ):
            parameters = {}
            for parameter in model.parameter_ranges:
                parameter_name = self._inverted_parameter_map[
                    (model, parameter)
                ]
                parameters[parameter] = kwargs.get(
                    parameter_name
                )

            if partial_volume is not None:
                volume_fraction = remaining_volume_fraction * partial_volume
                remaining_volume_fraction = (
                    remaining_volume_fraction - volume_fraction)
            else:
                volume_fraction = remaining_volume_fraction
            compartments.append((model_name, model, parameters, volume_fraction))

        def harmonics(order):
            """(harmonics summed over the compartments, each compartment's own, (volume fraction, T2) pairs)."""
            asked = {} if order is None else {'sh_order': order}
            rh_models = 0.
            kernels = []      # (name, harmonics before the volume fraction and T2)
            vf_t2_pairs = []  # (volume_fraction, T2) for compartments with T2
            for model_name, model, parameters, volume_fraction in compartments:
                rh_model = model.rotational_harmonics_representation(
                    acquisition_scheme, **parameters, **asked)
                kernels.append((model_name, rh_model))
                T2 = parameters.get('T2')
                if (T2 is not None and
                        not np.isnan(np.asarray(T2, dtype=float).flat[0]) and
                        acquisition_scheme.TE is not None):
                    dwi_TEs = acquisition_scheme.shell_TE[
                        acquisition_scheme.unique_dwi_indices]
                    rh_model = rh_model * np.exp(-dwi_TEs / T2)[:, None]
                    vf_t2_pairs.append((volume_fraction, T2))
                if order is not None and rh_model.shape[1] < order // 2 + 1:
                    # a kernel with a fixed order of its own: nothing above it (its bound is checked, see
                    # ``_pgse_shell_orders``), not the order-0 term broadcast over the missing columns
                    rh_model = np.pad(rh_model, ((0, 0), (0, order // 2 + 1 - rh_model.shape[1])))
                rh_models = rh_models + volume_fraction * rh_model
            return rh_models, kernels, vf_t2_pairs

        shell_orders = {shell: int(acquisition_scheme.shell_sh_orders[shell])
                        for shell in acquisition_scheme.unique_dwi_indices}
        if adaptive:
            fixed = getattr(self, 'l_max', None)
            ceiling = max(self._WAVEFORM_L_MAX_CEILING, int(fixed) if fixed is not None else 0)
            for top in ((ceiling,) if fixed is not None else (self._FIRST_PASS_ORDER, ceiling)):
                rh_models, kernels, vf_t2_pairs = harmonics(top)
                orders = self._pgse_shell_orders(
                    acquisition_scheme, kernels, distribution_parameters, shell_orders, top, final=top == ceiling)
                if orders is not None:
                    break
            shell_orders = orders
            if not isinstance(self.distribution, distributions.SD1Watson):
                sh_distribution = self._distribution_sh(distribution_parameters, max(shell_orders.values()))
        else:
            rh_models, kernels, vf_t2_pairs = harmonics(None)

        E = np.ones(acquisition_scheme.number_of_measurements)
        # apply T2 weighting to b0 measurements (DWI shells handled via rh_model)
        if vf_t2_pairs and acquisition_scheme.TE is not None:
            b0_mask = acquisition_scheme.b0_mask
            b0_TEs = acquisition_scheme.TE[b0_mask]
            total_t2_vf_weighted = sum(
                vf * np.exp(-b0_TEs / t2) for vf, t2 in vf_t2_pairs)
            total_vf_with_t2 = sum(vf for vf, _ in vf_t2_pairs)
            E[b0_mask] = total_t2_vf_weighted + (1. - total_vf_with_t2)
        zonal = adaptive and isinstance(self.distribution, distributions.SD1Watson)
        if zonal:
            # a Watson density is zonal about mu: the addition theorem sum_m Y_lm(g) Y_lm(mu) = (2l+1)/4pi P_l(g.mu)
            # turns the convolution into S(g) = sum_l rh_l r_l sqrt((2l+1)/4pi) P_l(g.mu), no harmonics of g or mu
            kappa = float(np.asarray(distributions.odi2kappa(distribution_parameters['odi'])).flat[0])
            mu_cart = utils.unitsphere2cart_1d(distribution_parameters['mu'])
            degrees = np.arange(0, max(shell_orders.values()) + 1, 2)
            zonal_weights = watson_zonal_ratios_stable(kappa, degrees[-1]) * np.sqrt((2.0 * degrees + 1.0) / (4.0 * np.pi))
        for i, shell_index in enumerate(acquisition_scheme.unique_dwi_indices):
            shell_mask = acquisition_scheme.shell_indices == shell_index
            sh_order = shell_orders[shell_index]
            if zonal:
                n = sh_order // 2 + 1
                cosines = acquisition_scheme.gradient_directions[shell_mask] @ mu_cart
                E[shell_mask] = eval_legendre(degrees[:n, None], cosines[None, :]).T @ (
                    rh_models[i, :n] * zonal_weights[:n])
                continue
            sh_mat = self._shell_sh_matrix(acquisition_scheme, shell_index, sh_order, shell_mask)
            E_dispersed_sh = sh_convolution(
                sh_distribution, rh_models[i, :sh_order // 2 + 1])
            E[shell_mask] = np.dot(sh_mat[:, :len(E_dispersed_sh)],
                                   E_dispersed_sh)
        return E

    # --- the harmonic order of the PGSE path ---------------------------------------------------------------
    # The shell's own order (from its b) stays the floor. Above it the order is the smallest even L whose truncation
    # bound sqrt(W(L) R(L)) is within ``sh_tolerance``, W the distribution's energy above L and R the kernel's
    # (Cauchy-Schwarz on the orders above L, as for a waveform scheme), for every shell and compartment, up to the
    # ceiling. R(L) is the kernel's zonal energy between L and the ceiling plus the geometric continuation of its last
    # step. Where even the ceiling does not meet it the model is refused, naming the b up to which it holds.

    def _distribution_sh(self, distribution_parameters, order):
        """The density's Tournier coefficients to ``order`` (a Watson one by quadrature, accurate at every order)."""
        if isinstance(self.distribution, distributions.SD1Watson) and order > self._ANALYTIC_WATSON_MAX_ORDER:
            kappa = float(np.asarray(distributions.odi2kappa(distribution_parameters['odi'])).flat[0])
            return watson_sh_stable(utils.unitsphere2cart_1d(distribution_parameters['mu']), kappa, order)
        return np.asarray(self.distribution.spherical_harmonics_representation(sh_order=order, **distribution_parameters))

    @staticmethod
    def _energy_per_order(coefficients, top):
        """The squared norm of each even order 0, 2, ..., ``top`` of a Tournier coefficient vector."""
        energy, start = [], 0
        for order in range(0, top + 1, 2):
            n = 2 * order + 1
            energy.append(float(np.sum(np.square(coefficients[start:start + n]))))
            start += n
        return np.array(energy)

    def _distribution_tail_energy(self, distribution_parameters, top):
        """``W[k]``, the energy of the density above order ``2k``, for ``k = 0 .. top / 2``. The energy per order is known
        to order 160 for a Watson density (``(2 l + 1) r_l^2 / 4 pi``) and for a Bingham one (the squared norm of its
        coefficients by quadrature, :func:`~dmipy_fit.utils.sh_analytical.bingham_energy_per_order`); above 160 less than
        1e-30 is left for the concentrations of the declared range (odi 0.02 and up)."""
        kappa = float(np.asarray(distributions.odi2kappa(distribution_parameters['odi'])).flat[0])
        if isinstance(self.distribution, distributions.SD1Watson):
            orders = np.arange(0, DENSITY_TOP_ORDER + 1, 2)
            energy = (2.0 * orders + 1.0) / (4.0 * np.pi) * watson_zonal_ratios_stable(kappa, DENSITY_TOP_ORDER) ** 2
        else:
            beta_fraction = float(np.asarray(distribution_parameters['beta_fraction']).flat[0])
            energy = bingham_energy_per_order(kappa, kappa * (1.0 - beta_fraction), DENSITY_TOP_ORDER)
        above = np.cumsum(energy[::-1])[::-1]
        above = np.r_[above[1:], 0.0]
        return above[:top // 2 + 1]

    def _pgse_shell_orders(self, acquisition_scheme, kernels, distribution_parameters, floor, top, final):
        """The order of each shell, or ``None`` where the kernels known to order ``top`` cannot show the bound met and
        ``top`` is not yet the ceiling (``final``: take the order ``top`` and warn, once, what bound is left).

        A kernel that gives fewer columns than ``top`` asks (its harmonics stop at an order of its own: a stored tissue
        response, an isotropic one) is held to the bound of the columns it does give, and warned about the same way where
        that is not met; it never asks for a second pass, which it could not answer."""
        tol = self.sh_tolerance if hasattr(self, 'sh_tolerance') else DEFAULT_SH_TOLERANCE
        tail_w = self._distribution_tail_energy(distribution_parameters, top)
        shells = list(acquisition_scheme.unique_dwi_indices)
        orders = dict(floor)
        fixed = getattr(self, 'l_max', None)
        unmet = []          # (bound, compartment, shell index, order, reason)
        for model_name, rh in kernels:
            columns = rh.shape[1]
            kernel_top = min(top, 2 * (columns - 1))
            limited = kernel_top < top
            for i, shell in enumerate(shells):
                energy = rh[i, :kernel_top // 2 + 1] ** 2           # E_l0^2 = rh_l^2 (zonal)
                if len(energy) > 1:
                    prev, last = energy[-2], energy[-1]
                    ratio = min(last / prev, 0.99) if prev > 0 else 0.0
                else:
                    last, ratio = energy[-1], 0.0
                extra = last * ratio / (1.0 - ratio)
                tail_r = np.cumsum(energy[::-1])[::-1]
                tail_r = np.r_[tail_r[1:], 0.0] + extra       # R above order 2k
                bound = np.sqrt(tail_w[:len(tail_r)] * tail_r)
                if fixed is not None:
                    candidates = [int(fixed)] if int(fixed) <= kernel_top else [kernel_top]
                else:
                    candidates = list(range(min(floor[shell], kernel_top), kernel_top + 1, 2))
                for L in candidates:
                    if bound[L // 2] <= tol:
                        orders[shell] = max(orders[shell], L)
                        break
                else:
                    if not final and not limited:
                        return None
                    L = candidates[-1] if len(candidates) else kernel_top
                    orders[shell] = max(orders[shell], L)
                    if limited:
                        reason = "its kernel's harmonics stop at order {}".format(kernel_top)
                    elif fixed is not None:
                        reason = "l_max={} was chosen".format(fixed)
                    else:
                        reason = "no order up to {} meets it".format(top)
                    unmet.append((float(bound[L // 2]), model_name, shell, L, reason))
        if unmet:       # before the ceiling only a kernel with an order of its own gets here (any other asks for the next pass)
            bound, model_name, shell, L, reason = max(unmet)
            kappa = float(np.asarray(distributions.odi2kappa(distribution_parameters['odi'])).flat[0])
            self._warn_truncation(
                acquisition_scheme, model_name, kappa, float(acquisition_scheme.shell_bvalues[shell]), L, bound, tol,
                reason)
        return orders

    @staticmethod
    def _shell_sh_matrix(acquisition_scheme, shell_index, sh_order, shell_mask):
        """The shell's observation matrix at ``sh_order``: the scheme's own where it has that order."""
        if sh_order == int(acquisition_scheme.shell_sh_orders[shell_index]):
            return acquisition_scheme.shell_sh_matrices[shell_index]
        from ..utils.sh_basis import real_sh_tournier
        cache = acquisition_scheme.__dict__.setdefault('_raised_order_sh_matrices', {})
        key = (shell_index, sh_order)
        if key not in cache:
            cache[key] = real_sh_tournier(sh_order, acquisition_scheme.gradient_directions[shell_mask])
        return cache[key]

    def integrated_model(self, acquisition_scheme, **kwargs):
        """
        The spatially integrated function call for spatial distributions like
        Gamma. Currently, the model assumed we are distributing diameters.

        First, the linked parameters are added to the optimized parameters, and
        the probability that a water particle exists inside a cylinder of a
        certain size in the distribution is sampled for a range of diameters.
        The volume fractions are also converted from nested to regular ones
        (although typically not more than 1 model is used for a Gamma
        distribution).

        Then, for every model in the DistributedModel, the signal attenuations
        of the model are are recovered for the sampled diameters and multiplied
        and integrated over their probabilities. The resulting
        values are multiplied with the volume fractions and finally the
        integrated signal attenuation is returned.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
            An acquisition scheme that has been instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.
        """
        values = 0.
        kwargs = self.add_linked_parameters_to_parameters(
            kwargs
        )

        distribution_parameters = {}
        for parameter in self.distribution.parameter_ranges:
            parameter_name = self._inverted_parameter_map[
                (self.distribution, parameter)
            ]
            distribution_parameters[parameter] = kwargs.get(
                parameter_name)
        radii, P_radii = self.distribution(**distribution_parameters)

        if len(self.models) > 1:
            partial_volumes = [
                kwargs[p] for p in self.partial_volume_names
            ]
        else:
            partial_volumes = []
        remaining_volume_fraction = 1.
        for model_name, model, partial_volume in zip(
                self.model_names, self.models,
                chain(partial_volumes, [None])
        ):
            parameters = {}
            for parameter in model.parameter_ranges:
                parameter_name = self._inverted_parameter_map[
                    (model, parameter)
                ]
                parameters[parameter] = kwargs.get(
                    parameter_name
                )
            E = np.empty(
                (len(radii),
                 acquisition_scheme.number_of_measurements))
            for i, radius in enumerate(radii):
                parameters[self.target_parameter] = radius * 2
                E[i] = P_radii[i] * model(acquisition_scheme, **parameters)
            E = np.trapezoid(E, x=radii, axis=0)

            if partial_volume is not None:
                volume_fraction = remaining_volume_fraction * partial_volume
                remaining_volume_fraction = (
                    remaining_volume_fraction - volume_fraction)
            else:
                volume_fraction = remaining_volume_fraction

            values = values + volume_fraction * E
        return values

    def fod(self, vertices, **kwargs):
        """
        Returns the Fiber Orientation Distribution (FOD) of a dispersed model.

        Parameters
        ----------
        vertices: array of size (N_samples, 3)
            cartesian unit vectors at which to sample the FOD
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.
        """
        distribution_parameters = {}
        for parameter in self.distribution.parameter_ranges:
            parameter_name = self._inverted_parameter_map[
                (self.distribution, parameter)
            ]
            distribution_parameters[parameter] = kwargs.get(
                parameter_name)
        return self.distribution(vertices, **distribution_parameters)


class BundleModel(DistributedModel, AnisotropicSignalModelProperties):
    """
    The DistributedModel instantiation for a simple, non-distributed bundle
    model. This allows to join models in a secondary layer that allows for
    tortuosity constraints.

    Parameters
    ----------
    models: list of length 1 or more,
        list of models to be Watson-dispersed.
    parameters_links: list of length 1 or more,
        deprecated for testing use only.
    """
    _model_type = 'BundleModel'

    def __init__(self, models, parameter_links=None):
        self.models = models
        self._set_required_acquisition_parameters()
        self._check_for_double_model_class_instances()

        self.parameter_links = parameter_links
        if parameter_links is None:
            self.parameter_links = []

        _models_and_distribution = list(self.models)
        self._prepare_parameters(_models_and_distribution)
        self._prepare_partial_volumes()
        self._prepare_parameter_links()
        self.mu_params = []
        for param in self.parameter_names:
            if param.endswith('mu'):
                self.mu_params.append(param)

    def rotational_harmonics_representation(
            self, acquisition_scheme, **kwargs):
        r""" The rotational harmonics of the model, such that Y_lm = Yl0.
        Axis aligned with z-axis to be used as kernel for spherical
        convolution. Returns an array with rotational harmonics for each shell.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
            An acquisition scheme that has been instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.

        Returns
        -------
        rh_array : array, shape(Nshells, N_rh_coef),
            Rotational harmonics coefficients for each shell.
        """
        for param in self.mu_params:
            kwargs.update({param: [0., 0.]})
        return self._quadrature_rotational_harmonics(acquisition_scheme, kwargs)


class SD1WatsonDistributed(DistributedModel, AnisotropicSignalModelProperties):
    """
    The DistributedModel instantiation for a Watson-dispersed model. Multiple
    models can be dispersed at the same time (like a Stick and Zeppelin for
    NODDI for example). The parameter 'mu' of the models will be removed and
    replaced by the 'mu' and 'odi' of the Watson distribution.

    After instantiation the WatsonDistributed model can be treated exactly the
    same as a CompartmentModel as an input for a MultiCompartmentModel.

    Parameters
    ----------
    models: list of length 1 or more,
        list of models to be Watson-dispersed.
    parameters_links: list of length 1 or more,
        deprecated for testing use only.
    sh_tolerance: float,
        on a waveform (OGSE, b-tensor) scheme the dispersed signal is the inner product of the kernel's and the
        Watson density's harmonics, truncated at an order ``l_max``. The error of that truncation is bounded
        (``utils.sh_analytical.watson_truncation_bound``: Cauchy-Schwarz on the orders above ``l_max``) and
        ``l_max`` is the smallest of 8, 12, ..., 40 whose bound is within ``sh_tolerance`` (an absolute
        attenuation) for every measurement; a ``kappa`` no order up to 40 resolves is refused. Finite, and not below
        ``utils.sh_analytical.MIN_TRUNCATION_TOLERANCE``. The same tolerance is the physical-range contract: the
        dispersed attenuation is returned inside [0, 1]. A row outside it by no more than its own truncation bound
        (order-aware, computed per row) plus the rounding of the coefficients is the expansion's ringing and is clipped;
        a weak signal, of the order of that bound, may be zeroed there. A row beyond it is refused, by name: a
        faulty kernel or an invalid input would otherwise pass as a physical value. An exact b = 0 row is checked to be
        normalised (attenuation 1 within rounding) and never clipped.
    l_max: int or None,
        an even order to use instead of the derived one; refused, by name, where its bound exceeds
        ``sh_tolerance``.
    """
    _model_type = 'SphericalDistributedModel'

    def __init__(self, models, parameter_links=None, *, sh_tolerance=DEFAULT_SH_TOLERANCE, l_max=None):
        if not (np.isfinite(sh_tolerance) and sh_tolerance >= MIN_TRUNCATION_TOLERANCE):
            raise ValueError(
                "SD1WatsonDistributed: sh_tolerance={!r} is not finite or is below {:g}, the smallest the truncation "
                "bound resolves in float64".format(sh_tolerance, MIN_TRUNCATION_TOLERANCE))
        self.sh_tolerance = float(sh_tolerance)
        self.l_max = None if l_max is None else even_order(l_max, "SD1WatsonDistributed: l_max")
        self.models = models
        self._set_required_acquisition_parameters()
        self._check_for_double_model_class_instances()
        self._check_for_dispersable_models()

        self.parameter_links = parameter_links
        if parameter_links is None:
            self.parameter_links = []
        self.distribution = distributions.SD1Watson()

        _models_and_distribution = list(self.models)
        _models_and_distribution.append(self.distribution)
        self._prepare_parameters(_models_and_distribution)
        self._delete_orientation_from_parameters()
        self._prepare_partial_volumes()
        self._prepare_parameter_links()
        for param in self.parameter_names:
            if param.endswith('mu'):
                self.mu_param = param

    def rotational_harmonics_representation(
            self, acquisition_scheme, **kwargs):
        r""" The rotational harmonics of the model, such that Y_lm = Yl0.
        Axis aligned with z-axis to be used as kernel for spherical
        convolution. Returns an array with rotational harmonics for each shell.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
            An acquisition scheme that has been instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.

        Returns
        -------
        rh_array : array, shape(Nshells, N_rh_coef),
            Rotational harmonics coefficients for each shell.
        """
        # Isotropic distributed compartments have no orientation parameter: only pin the fibre axis when one exists.
        if getattr(self, 'mu_param', None) is not None:
            kwargs.update({self.mu_param: [0., 0.]})
        return self._quadrature_rotational_harmonics(acquisition_scheme, kwargs)


class SD2BinghamDistributed(DistributedModel,
                            AnisotropicSignalModelProperties):
    """
    The DistributedModel instantiation for a Bingham-dispersed model. Multiple
    models can be dispersed at the same time (like a Stick and Zeppelin for
    NODDI for example). The parameter 'mu' of the models will be removed and
    replaced by the 'mu', 'odi', 'beta_fraction' and 'psi' of the Bingham
    distribution.

    After instantiation the BinghamDistributed model can be treated exactly the
    same as a CompartmentModel as an input for a MultiCompartmentModel.

    Parameters
    ----------
    models: list of length 1 or more,
        list of models to be Bingham-dispersed.
    parameters_links: list of length 1 or more,
        deprecated for testing use only.
    """
    _model_type = 'SphericalDistributedModel'

    def __init__(self, models, parameter_links=None):
        self.models = models
        self._set_required_acquisition_parameters()
        self._check_for_double_model_class_instances()
        self._check_for_dispersable_models()

        self.parameter_links = parameter_links
        if parameter_links is None:
            self.parameter_links = []
        self.distribution = distributions.SD2Bingham()

        _models_and_distribution = list(self.models)
        _models_and_distribution.append(self.distribution)
        self._prepare_parameters(_models_and_distribution)
        self._delete_orientation_from_parameters()
        self._prepare_partial_volumes()
        self._prepare_parameter_links()
        for param in self.parameter_names:
            if param.endswith('mu'):
                self.mu_param = param


class SD3SphericalHarmonicsDistributed(DistributedModel,
                                       AnisotropicSignalModelProperties):
    """
    The DistributedModel instantiation of the SphericalHarmonicsDistributed
    model. Multiple models can be dispersed at the same time.

    Its use is intended for estimating the convolution kernel given some
    distribution in the regular MC-model. To fit spherical harmonics of a
    distributed model one must use the MC-SH approach.

    To estimate the kernel, however, The SH parameters must be fixed before
    fitting the model

    Parameters
    ----------
    models: list of length 1 or more,
        list of models to be SH-dispersed.
    sh_order: int,
        maximum spherical harmonics order to use.
    parameters_links: list of length 1 or more,
        deprecated for testing use only.
    """

    _model_type = 'SphericalDistributedModel'

    def __init__(self, models, sh_order, parameter_links=None):
        self.models = models
        self._set_required_acquisition_parameters()
        self._check_for_double_model_class_instances()
        self._check_for_dispersable_models()
        self.parameter_links = parameter_links
        if parameter_links is None:
            self.parameter_links = []
        self.distribution = distributions.SD3SphericalHarmonics(sh_order)

        _models_and_distribution = list(self.models)
        _models_and_distribution.append(self.distribution)
        self._prepare_parameters(_models_and_distribution)
        self._delete_orientation_from_parameters()
        self._prepare_partial_volumes()
        self._prepare_parameter_links()
        for param in self.parameter_names:
            if param.endswith('mu'):
                self.mu_param = param


class _GammaOrPoissonDistributed(DistributedModel, AnisotropicSignalModelProperties):
    """What the diameter-distributed models share: their rotational harmonics, with the fibre axis pinned to z."""

    models: list[Any]          # set by the concrete model
    target_parameter: str

    def rotational_harmonics_representation(
            self, acquisition_scheme, **kwargs):
        r""" The rotational harmonics of the model, such that Y_lm = Yl0.
        Axis aligned with z-axis to be used as kernel for spherical
        convolution. Returns an array with rotational harmonics for each shell.

        The harmonics are linear in the signal, so they are the diameter-weighted integral (the trapezoid rule of
        :meth:`integrated_model`) of each model's own harmonics at each diameter: a model with a closed form
        (the Gaussian-phase cylinder) keeps it, and one without is sampled at its own angles as before.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
            An acquisition scheme that has been instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.

        Returns
        -------
        rh_array : array, shape(Nshells, N_rh_coef),
            Rotational harmonics coefficients for each shell.
        """
        kwargs = dict(kwargs)
        sh_order = kwargs.pop('sh_order', None)           # the highest order asked for: handed on to every inner model
        asked = {} if sh_order is None else {'sh_order': sh_order}
        if not all(isinstance(model, AnisotropicSignalModelProperties) for model in self.models):
            # an isotropic model has no harmonics beyond the zeroth: sampled as before
            return self._sampled_rotational_harmonics(acquisition_scheme, **kwargs, **asked)
        kwargs = self.add_linked_parameters_to_parameters(kwargs)
        distribution_parameters = {
            parameter: kwargs.get(self._inverted_parameter_map[(self.distribution, parameter)])
            for parameter in self.distribution.parameter_ranges}
        radii, P_radii = self.distribution(**distribution_parameters)
        partial_volumes = [kwargs[p] for p in self.partial_volume_names] if len(self.models) > 1 else []
        remaining_volume_fraction = 1.
        total = 0.
        for model, partial_volume in zip(self.models, chain(partial_volumes, [None])):
            parameters = {parameter: kwargs.get(self._inverted_parameter_map[(model, parameter)])
                          for parameter in model.parameter_ranges}
            weighted: list[Any] = []
            for radius, probability in zip(radii, P_radii):
                parameters[self.target_parameter] = radius * 2
                weighted.append(probability * model.rotational_harmonics_representation(
                    acquisition_scheme, **{**parameters, **self._pinned_axis(model), **asked}))
            rh = np.trapezoid(np.array(weighted), x=radii, axis=0)
            if partial_volume is not None:
                volume_fraction = remaining_volume_fraction * partial_volume
                remaining_volume_fraction = remaining_volume_fraction - volume_fraction
            else:
                volume_fraction = remaining_volume_fraction
            total = total + volume_fraction * rh
        return total

    @staticmethod
    def _pinned_axis(model):
        """The fibre axis along z for a model that has one (its orientation parameter)."""
        return {name: [0., 0.] for name, kind in model.parameter_types.items() if kind == 'orientation'}

    def _sampled_rotational_harmonics(self, acquisition_scheme, **kwargs):
        # Isotropic distributed compartments (e.g. a Gamma-distributed sphere)
        # have no orientation parameter, so mu_param is never set. Their signal
        # is orientation-independent -> the RH kernel is the l=0 term and no mu
        # needs fixing. Only pin the fibre axis when an orientation exists.
        if getattr(self, 'mu_param', None) is not None:
            kwargs.update({self.mu_param: [0., 0.]})
        return self._quadrature_rotational_harmonics(acquisition_scheme, kwargs)


class DD1GammaDistributed(_GammaOrPoissonDistributed):
    """
    The DistributedModel instantiation for a Gamma-distributed model for
    cylinder or sphere models. Multiple models can be distributed at the same
    time (but such multi-cylinder-distribution models have never been used as
    far as we know). The parameter 'diameter' of the models will be removed and
    replaced by the 'alpha' and 'beta', of the Gamma distribution.

    After instantiation the GammaDistributed model can be treated exactly the
    same as a CompartmentModel as an input for a MultiCompartmentModel.

    Parameters
    ----------
    models: list of length 1 or more,
        list of models to be Watson-dispersed.
    parameters_links: list of length 1 or more,
        deprecated for testing use only.
    """
    _model_type = 'SpatialDistributedModel'

    def __init__(self, models, parameter_links=None,
                 target_parameter='diameter'):
        self.models = models
        self._set_required_acquisition_parameters()
        self.target_parameter = target_parameter
        self._check_for_double_model_class_instances()
        self._check_for_distributable_models()
        self._check_for_same_parameter_type()

        self.parameter_links = parameter_links
        if parameter_links is None:
            self.parameter_links = []

        self.normalization = models[0].parameter_types[target_parameter]
        self.distribution = distributions.DD1Gamma(
            normalization=self.normalization)

        _models_and_distribution = list(self.models)
        _models_and_distribution.append(self.distribution)
        self._prepare_parameters(_models_and_distribution)
        self._delete_target_parameter_from_parameters()
        self._prepare_partial_volumes()
        self._prepare_parameter_links()
        for param in self.parameter_names:
            if param.endswith('mu'):
                self.mu_param = param

    def set_diameter_constrained_parameter_beta(
            self, diameter_min, diameter_max):
        # append new parameter to parameters
        for parameter in self.parameter_names:
            if parameter.endswith('beta'):
                beta_param = parameter
            if parameter.endswith('alpha'):
                alpha_param = parameter
        new_parameter_name = beta_param + '_fraction'
        parameters = [alpha_param, new_parameter_name]
        self.parameter_ranges.update({new_parameter_name: [0., 1.]})
        self.parameter_scales.update({new_parameter_name: 1.})
        self.parameter_cardinality.update({new_parameter_name: 1})
        self.parameter_types.update({new_parameter_name: 'normal'})

        self._parameter_map.update({new_parameter_name: (None, 'fraction')})
        self._inverted_parameter_map.update(
            {(None, 'fraction'): new_parameter_name})

        # add parmeter link to fractional parameter
        opt_function = ReturnConstrainedBeta(diameter_min, diameter_max)
        model, name = self._parameter_map[beta_param]
        self.parameter_links.append([model, name, opt_function,
                                     [self._parameter_map[param]
                                      for param in parameters]])
        del self.parameter_ranges[beta_param]
        del self.parameter_scales[beta_param]
        del self.parameter_cardinality[beta_param]
        del self.parameter_types[beta_param]


class ReturnConstrainedBeta:
    "Optimization parameter class to constrain gamma distribution mean."

    def __init__(self, diameter_min, diameter_max):
        self.diameter_min = diameter_min
        self.diameter_max = diameter_max
        self.diameter_range = diameter_max - diameter_min

    def __call__(self, alpha, beta_fraction):
        "Diameter = 2 * alpha * beta"
        beta_max = self.diameter_max / (2.0 * alpha)
        beta_min = self.diameter_min / (2.0 * alpha)
        beta_range = beta_max - beta_min
        beta = beta_min + beta_fraction * beta_range
        return beta


class DD2PoissonDistributed(_GammaOrPoissonDistributed):
    """
    The DistributedModel instantiation for a Poisson-parameterized diameter
    distribution for cylinder models. Uses :class:`DD2Poisson` (Gamma with
    fixed scale = 1 µm) as the diameter distribution, replacing the 'diameter'
    parameter of the wrapped model with a single free parameter 'mu' (mean
    diameter in meters).

    After instantiation the PoissonDistributed model can be treated exactly the
    same as a CompartmentModel as an input for a MultiCompartmentModel.

    Parameters
    ----------
    models : list
        List of models to be distributed (typically a single cylinder model).
    parameter_links : list, optional
        Deprecated parameter linking mechanism (testing use only).
    target_parameter : str
        Name of the model parameter to be replaced by the distribution.
    """
    _model_type = 'SpatialDistributedModel'

    def __init__(self, models, parameter_links=None,
                 target_parameter='diameter'):
        self.models = models
        self._set_required_acquisition_parameters()
        self.target_parameter = target_parameter
        self._check_for_double_model_class_instances()
        self._check_for_distributable_models()
        self._check_for_same_parameter_type()

        self.parameter_links = parameter_links
        if parameter_links is None:
            self.parameter_links = []

        self.normalization = models[0].parameter_types[target_parameter]
        self.distribution = distributions.DD2Poisson(
            normalization=self.normalization)

        _models_and_distribution = list(self.models)
        _models_and_distribution.append(self.distribution)
        self._prepare_parameters(_models_and_distribution)
        self._delete_target_parameter_from_parameters()
        self._prepare_partial_volumes()
        self._prepare_parameter_links()
        for param in self.parameter_names:
            if param.endswith('mu'):
                self.mu_param = param

class ReturnFixedValue:
    "Parameter fixing class for parameter links."

    def __init__(self, value):
        self.value = value

    def __call__(self):
        return self.value
