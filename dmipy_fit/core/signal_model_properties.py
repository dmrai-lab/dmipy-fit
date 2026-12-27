import math

import numpy as np

from ..utils.construct_observation_matrix import construct_model_based_A_matrix
from ..utils.sh_analytical import gauss_legendre

# The kernel of an axially symmetric compartment along a gradient at angle theta to its axis is a function of
# u = cos(theta); its harmonics are Gauss-Legendre sums in u on u > 0 (the kernel is even in u).
#
# * A compartment whose axis is free (a stick, a cylinder, a zeppelin: the axial displacement is Gaussian) carries the
#   factor ``exp(-b lambda_ax u^2)`` and every other factor of its signal is an attenuation, of modulus at most one
#   (the radial restricted signal, a relaxation or surface-relaxivity gate). So ``|E(u)| <= exp(-b lambda_ax u^2)``:
#   beyond ``u = 7 / sqrt(b lambda_ax)`` less than ``exp(-49) = 5e-22`` is left, and the rule is laid on
#   ``[0, min(1, 7 / sqrt(b lambda_ax))]``, where the kernel is a function of ``v = u / u_cut`` whose Gaussian is
#   ``exp(-49 v^2)`` at most: a fixed number of nodes carries any ``b lambda_ax``. The model says it has the factor
#   (:meth:`AnisotropicSignalModelProperties._axial_diffusivity`); the cut is rounded up to a ladder of fourth roots
#   of two, so that a fit that moves ``lambda_ax`` meets a handful of rules per scheme, not one per evaluation.
# * A model without that factor (a replayed substrate, a dispersed kernel whose inner spread widens it) is integrated
#   on the whole interval, with as many nodes as its width asks: about ``5 sqrt(b lambda)`` and one per half order.
RH_DIFFUSIVITY_BOUND = 3e-9      # m^2/s, the upper end of every model's parameter range for lambda
RH_AXIAL_CUT = 7.0               # exp(-RH_AXIAL_CUT^2) = 5e-22 of the kernel is left beyond u_cut
_RH_PANEL_NODES = 256            # a rule of more nodes than this is composed of panels of this many (an eigenproblem
                                 # of the size of the rule is not solved for 1e5 nodes)


def _axial_cut(b_axial_lambda):
    """``u_cut``, the end of the interval of a kernel that carries ``exp(-b lambda_ax u^2)``: ``7 / sqrt(b lambda_ax)``
    rounded up to ``2^(-k/4)``, and 1 where that is beyond 1."""
    if b_axial_lambda <= RH_AXIAL_CUT ** 2:
        return 1.0
    steps = int(math.floor(4.0 * math.log2(math.sqrt(b_axial_lambda) / RH_AXIAL_CUT)))
    return 2.0 ** (-steps / 4.0)


def quadrature_nodes(b_lambda, sh_order=0, u_cut=1.0):
    """``(u, w)``: the positive nodes in ``u = cos(theta)`` on ``[0, u_cut]`` and their weights doubled (even kernels),
    for a kernel of exponent ``b lambda`` on that interval (``b lambda u_cut^2`` at its end) carrying harmonics up to
    ``sh_order``.

    The count is ``(10 + ceil(5 sqrt(b lambda u_cut^2)) + 1) / 2`` and at least ten, plus one per half order over
    the interval; a rule larger than ``_RH_PANEL_NODES`` is made of panels."""
    width = max(float(b_lambda), 0.0) * u_cut ** 2
    n = max(10, (10 + int(math.ceil(5.0 * math.sqrt(width))) + 1) // 2 + int(math.ceil(0.5 * sh_order * u_cut)))
    if n <= _RH_PANEL_NODES:
        x, w = gauss_legendre(2 * n)
        return u_cut * x[n:], 2.0 * u_cut * w[n:]
    panels = int(math.ceil(n / _RH_PANEL_NODES))
    edges = np.linspace(0.0, u_cut, panels + 1)
    half = 0.5 * (edges[1:] - edges[:-1])
    centre = 0.5 * (edges[1:] + edges[:-1])
    nodes, weights = gauss_legendre(_RH_PANEL_NODES)          # panel p: Gauss-Legendre on [edges[p], edges[p + 1]]
    u = (centre[:, None] + half[:, None] * nodes[None, :]).ravel()
    wt = (half[:, None] * weights[None, :]).ravel()
    return u, 2.0 * wt


def zonal_harmonics_by_quadrature(evaluate, acquisition_scheme, owner, sh_order=None, *, diffusivity=None,
                                  axial_diffusivity=None, exponent_cap=None):
    """The rotational harmonics, shape ``(n_dwi_shells, sh_order // 2 + 1)``, of a kernel ``evaluate(rh_scheme)``
    (the signal of a z-aligned compartment at the quadrature angles of every shell, ``n_shells x n_nodes`` values).

    ``sh_order`` defaults to the largest order of the shells. ``axial_diffusivity`` is the ``lambda_ax`` of a kernel
    that carries ``exp(-b lambda_ax u^2)`` (see above): the rule is laid on the interval it leaves. ``diffusivity``
    (the largest ``lambda`` of the model, else :data:`RH_DIFFUSIVITY_BOUND`) sets the width of a kernel without that
    factor, ``exponent_cap`` the largest exponent such a kernel can have (a kernel smoothed by a dispersion has one).
    """
    shells = acquisition_scheme.unique_dwi_indices
    b_max = float(np.max(acquisition_scheme.shell_bvalues[shells]))
    lam = RH_DIFFUSIVITY_BOUND if diffusivity is None else float(diffusivity)
    if sh_order is None:
        order = max(int(acquisition_scheme.shell_sh_orders[s]) for s in shells)
    else:
        order = int(sh_order)
    if not np.isfinite(b_max * lam) or (axial_diffusivity is not None and not np.isfinite(axial_diffusivity)):
        raise ValueError(
            "{}: the width of the kernel is not finite (b = {:g} s/m^2, lambda = {:g} m^2/s, axial lambda = {}): a "
            "missing or non-physical diffusivity is refused by name, not read as zero".format(
                owner, b_max, lam, axial_diffusivity))
    if axial_diffusivity is not None and axial_diffusivity > 0:
        u_cut = _axial_cut(b_max * float(axial_diffusivity))
        b_lambda = min(b_max * lam, RH_AXIAL_CUT ** 2 / u_cut ** 2)
    else:
        u_cut = 1.0
        b_lambda = b_max * lam if exponent_cap is None else min(b_max * lam, float(exponent_cap))
    u, w = quadrature_nodes(b_lambda, order, u_cut)
    key = (len(u), round(u_cut, 12))
    cache = acquisition_scheme.__dict__.setdefault('_quadrature_rh_schemes', {})
    if key not in cache:
        from .acquisition_scheme import RotationalHarmonicsAcquisitionScheme
        cache[key] = RotationalHarmonicsAcquisitionScheme(acquisition_scheme, thetas=np.arccos(u))
    rh_scheme = cache[key]
    rh_scheme.rotational_harmonics_scheme = rh_scheme    # a distributed model evaluated on it asks for its own harmonics
    E = np.asarray(evaluate(rh_scheme), dtype=float).reshape(-1, rh_scheme.Nsamples)
    if sh_order is None:
        sh_order = max(rh_scheme.shell_sh_orders.values())
    degrees = np.arange(0, int(sh_order) + 1, 2)
    # P_l at the positive nodes of the interval
    from scipy.special import eval_legendre
    table = eval_legendre(degrees[:, None], u[None, :])
    scale = 2.0 * np.pi * np.sqrt((2.0 * degrees + 1.0) / (4.0 * np.pi))
    weights = (scale[:, None] * table * w).T
    return E @ weights


def largest_diffusivity(kwargs):
    """The largest of the keyword values whose name contains ``lambda`` (m^2/s), or ``None`` where the model gives none."""
    values = [float(np.max(v)) for k, v in kwargs.items()
              if 'lambda' in k and v is not None and np.size(v) > 0]
    return max(values) if values else None


class AnisotropicSignalModelProperties:
    def __init__(self):
        pass

    def __call__(self):
        raise NotImplementedError()

    # True where the model's signal is exp(-b lambda_par u^2) times factors of modulus at most one (see the top of this
    # module): the model then declares its ``lambda_par`` as the axial diffusivity of its kernel
    _axial_factor_in_lambda_par = False

    def _axial_diffusivity(self, kwargs):
        """The ``lambda_ax`` with ``|E(u)| <= exp(-b lambda_ax u^2)`` for the kernel of this model along its axis, or
        ``None`` where the model does not carry that factor: then its kernel is integrated on the whole interval. A
        model says it has the factor only where its signal is a free (Gaussian) axial attenuation times factors of
        modulus at most one."""
        return self._axial_diffusivity_of_parameter(kwargs) if self._axial_factor_in_lambda_par else None

    def _axial_diffusivity_of_parameter(self, kwargs):
        """``lambda_par`` of the call (else the model's own) for a model whose axial attenuation is ``exp(-b lambda_par
        u^2)``; the smallest where it is an array (a longer interval is the safe side)."""
        value = kwargs.get('lambda_par')
        if value is None:
            value = getattr(self, 'lambda_par', None)
        if value is None or np.size(value) == 0:
            return None
        return float(np.min(value))

    def _exponent_cap(self, kwargs):
        """The largest ``b lambda`` a kernel without the axial factor can have on the interval, or ``None``: a kernel
        smoothed by a dispersion is no narrower than the dispersion (see the distributed models)."""
        return None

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
        kwargs.update({getattr(self, 'mu_param', 'mu'): [0., 0.]})   # a distributed model names its own axis
        sh_order = kwargs.pop('sh_order', None)    # the highest order asked for; by default the shells' own
        return zonal_harmonics_by_quadrature(
            lambda rh_scheme: self(rh_scheme, **kwargs), acquisition_scheme, type(self).__name__, sh_order,
            diffusivity=largest_diffusivity({**{k: getattr(self, k, None) for k in ('lambda_par', 'lambda_perp')},
                                            **kwargs}),
            axial_diffusivity=self._axial_diffusivity(kwargs), exponent_cap=self._exponent_cap(kwargs))

    def spherical_mean(self, acquisition_scheme, **kwargs):
        """
        Estimates spherical mean for every shell in acquisition scheme.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
            An acquisition scheme that has been instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.

        Returns
        -------
        E_mean : float,
            spherical mean of the model for every acquisition shell.
        """
        E_mean = np.ones_like(acquisition_scheme.shell_bvalues)
        rh_array = self.rotational_harmonics_representation(
            acquisition_scheme, **kwargs)
        E_mean[acquisition_scheme.unique_dwi_indices] = (
            rh_array[:, 0] / (2 * np.sqrt(np.pi))
        )
        return E_mean

    def convolution_kernel_matrix(self, acquisition_scheme, lmax, **kwargs):
        """Constructs the multi-shell observation matrix from spherical_harmonics
        to DWIs. Follows the notation of Eq. (2) in [1]_.

        The dmipy acquisition_scheme object contains all the information on
        which DWIs belong to which acquisition shells, what are the maximum
        spherical harmonics order used for each shell, and the observation
        matrix that maps the DWIs of each shell to a spherical harmonics
        representation.

        The dmipy model must be have all parameters fixed to be able to
        generate the rotational harmonics of each shell.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
                An acquisition scheme that has been instantiated using dmipy.
        lmax: even positive integer,
            even maximum spherical harmonics order of the to-be-estimated FOD.

        Returns
        -------
        Ams: array of size (N_DWIs, N_sh_coef),
            observation matrix to map spherical harmonics to DWIs.

        References
        ----------
        .. [1] Jeurissen, Ben, et al. "Multi-tissue constrained spherical
            deconvolution for improved analysis of multi-shell diffusion MRI
            data." NeuroImage 103 (2014): 411-426.
        """
        model_rh = self.rotational_harmonics_representation(
            acquisition_scheme, **kwargs)
        return construct_model_based_A_matrix(
            acquisition_scheme, model_rh, lmax)


class IsotropicSignalModelProperties:
    def __init__(self):
        pass

    def __call__(self):
        raise NotImplementedError()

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
        rh_scheme = acquisition_scheme.rotational_harmonics_scheme
        E_kernel_sf = self(rh_scheme, **kwargs)
        E_reshaped = E_kernel_sf.reshape([-1, rh_scheme.Nsamples])
        rh_array = np.zeros((len(E_reshaped), 1))

        for i, sh_order in enumerate(rh_scheme.shell_sh_orders):
            rh_array[i, :sh_order // 2 + 1] = (
                np.dot(
                    rh_scheme.inverse_rh_matrix[0],
                    E_reshaped[i])
            )
        return rh_array

    def spherical_mean(self, acquisition_scheme, **kwargs):
        """
        Estimates spherical mean for every shell in acquisition scheme.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
            An acquisition scheme that has been instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.

        Returns
        -------
        E_mean : float,
            spherical mean of the model for every acquisition shell.
        """
        return self(acquisition_scheme.spherical_mean_scheme, **kwargs)

    def convolution_kernel_matrix(self, acquisition_scheme, lmax, **kwargs):
        """Constructs the multi-shell observation matrix from spherical_harmonics
        to DWIs. Follows the notation of Eq. (2) in [1]_.

        The dmipy acquisition_scheme object contains all the information on
        which DWIs belong to which acquisition shells, what are the maximum
        spherical harmonics order used for each shell, and the observation
        matrix that maps the DWIs of each shell to a spherical harmonics
        representation.

        The dmipy model must be have all parameters fixed to be able to
        generate the rotational harmonics of each shell.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
                An acquisition scheme that has been instantiated using dmipy.
        lmax: even positive integer,
            even maximum spherical harmonics order of the to-be-estimated FOD.

        Returns
        -------
        Ams: array of size (N_DWIs, N_sh_coef),
            observation matrix to map spherical harmonics to DWIs.

        References
        ----------
        .. [1] Jeurissen, Ben, et al. "Multi-tissue constrained spherical
            deconvolution for improved analysis of multi-shell diffusion MRI
            data." NeuroImage 103 (2014): 411-426.
        """

        model_rh = self.rotational_harmonics_representation(
            acquisition_scheme, **kwargs)

        Ncoef = int((lmax + 2) * (lmax + 1) // 2)
        Ams = np.zeros([acquisition_scheme.number_of_measurements, Ncoef])

        Ams[:, :1] = construct_model_based_A_matrix(
            acquisition_scheme, model_rh, 0)
        return Ams
