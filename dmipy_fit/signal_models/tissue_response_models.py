import numpy as np
from dmipy_fit.utils.spherical_convolution import real_sym_rh_basis
from dmipy_fit.utils.tensor_backend import tensor_fa_and_direction
from ..core.modeling_framework import ModelProperties
from ..core.signal_model_properties import (
    AnisotropicSignalModelProperties,
    IsotropicSignalModelProperties)
from ..utils import utils


MAX_ZONAL_CONDITION = 30.0
"""Largest condition number of a shell's zonal fit, over the tested fibre directions, at which its order is used."""

_N_FIBRE_DIRECTIONS = 2000


def _fibre_directions():
    """Directions spread evenly over a half sphere, on which a shell's zonal fit is tested."""
    i = np.arange(_N_FIBRE_DIRECTIONS) + 0.5
    z = 1 - i / _N_FIBRE_DIRECTIONS
    phi = np.pi * (1 + np.sqrt(5)) * i
    r = np.sqrt(1 - z**2)
    return np.column_stack((r * np.cos(phi), r * np.sin(phi), z))


def zonal_order(directions, requested):
    """Highest even order up to ``requested`` that a shell determines for an axially symmetric signal.

    The fit about one fibre direction has ``order / 2 + 1`` unknowns, far fewer than a full spherical
    harmonics expansion. The order is used when the fit's condition number is at most
    ``MAX_ZONAL_CONDITION`` for each of 2000 fibre directions spread over the half sphere, about 0.06 rad
    apart, so it depends on the gradient directions alone and not on the data. A fibre direction at which
    the fit is singular lies close enough to a tested one to exceed the limit there: three perpendicular
    gradient directions, which make one angle with the space diagonal, reach 65. Order zero determines
    only the mean.
    """
    cos = np.clip(_fibre_directions() @ np.asarray(directions, float).T, -1., 1.)
    for order in range(int(requested), 0, -2):
        if order // 2 + 1 > cos.shape[1]:
            continue
        basis = real_sym_rh_basis(order, np.arccos(cos)).reshape(cos.shape + (-1,))
        if np.linalg.cond(basis).max() <= MAX_ZONAL_CONDITION:
            return order
    return 0


def _check_single_te(acquisition_scheme):
    if acquisition_scheme.N_TE > 1:
        msg = 'tissue response estimation not yet implemented for data with '\
              'multiple TE. Current data has {} TEs.'
        raise NotImplementedError(msg.format(acquisition_scheme.N_TE))


def estimate_TR1_isotropic_tissue_response_model(acquisition_scheme, data):
    """
    Estimates isotropic TissueResponseModel describing the convolution
    kernel of e.g. CSF or grey matter from array of candidate voxels.

    For each acquisition shell the Y00 spherical-harmonic coefficient of every
    voxel's signal is estimated using the shell's angular integration weights. Their
    average over the voxels, divided by the average b = 0 signal (the S0
    response), is the model's rotational-harmonics representation.

    Parameters
    ----------
    acquisition_scheme : PGSEAcquisitionScheme instance,
        An acquisition scheme that has been instantiated using dMipy.
    data : 2D array of size (N_voxels, N_DWIs),
            Candidate diffusion signal array to generate isotropic tissue
            response from.

    Returns
    -------
    S0_response: positive float,
        average positive S0 response value of the input data.
    TR1: Dmipy TR1IsotropicTissueResponse instance,
        average shape model of the input data, defined only on the input data
        shells. Can be used as usual CompartmentModel.
    """
    _check_single_te(acquisition_scheme)
    data = np.atleast_2d(np.asarray(data, float))
    S0_response = np.mean(data[:, acquisition_scheme.b0_mask])
    rh = np.zeros((acquisition_scheme.N_dwi_shells, 1))
    operators = acquisition_scheme.shell_mean_operators
    for j, shell_index in enumerate(acquisition_scheme.unique_dwi_indices):
        shell_mask = acquisition_scheme.shell_indices == shell_index
        y00 = operators[shell_index].y00
        rh[j, 0] = np.mean(data[:, shell_mask] @ y00)
    TR1 = TR1IsotropicTissueResponseModel(acquisition_scheme, rh / S0_response)
    return S0_response, TR1


def estimate_TR2_anisotropic_tissue_response_model(
        acquisition_scheme, data, *, backend='torch'):
    """
    Estimates the anisotropic convolution kernel from candidate voxels.

    Each voxel's frame is its diffusion tensor's principal eigenvector (the
    tensor fitted on ``backend``, :func:`~dmipy_fit.utils.tensor_backend.tensor_fa_and_direction`);
    the rotational harmonic (RH) coefficients (the Y_l0 spherical harmonics
    about that axis) are estimated per voxel and shell by least squares. Their
    average over the voxels, divided by the average b = 0 signal (the S0
    response), is the model's rotational-harmonics representation.

    Each diffusion shell uses the order its b-value asks for, or the highest
    lower one that its directions determine (:func:`zonal_order`). Coefficients
    above that order are zero. A shell that determines only the mean raises
    ValueError.

    Parameters
    ----------
    acquisition_scheme : PGSEAcquisitionScheme instance,
        An acquisition scheme that has been instantiated using Dmipy.
    data : 2D array of size (N_voxels, N_DWIs),
            Candidate diffusion signal array to generate anisotropic tissue
            response from.
    backend : 'torch' or 'jax',
        where the tensor is fitted.

    Returns
    -------
    S0_response: positive float,
        average positive S0 response value of the input data.
    TR2: Dmipy TR2AnisotropicTissueResponse instance,
        average shape model of the input data, defined only on the input data
        shells. Can be used as usual CompartmentModel.
    """
    _check_single_te(acquisition_scheme)
    if not acquisition_scheme.N_dwi_shells:
        raise ValueError("Anisotropic tissue response requires a diffusion shell.")
    orders = {}
    for shell_index in acquisition_scheme.unique_dwi_indices:
        shell_mask = acquisition_scheme.shell_indices == shell_index
        orders[shell_index] = zonal_order(
            acquisition_scheme.gradient_directions[shell_mask],
            acquisition_scheme.shell_sh_orders[shell_index])
        if orders[shell_index] == 0:
            raise ValueError(
                f"Anisotropic tissue response for shell {shell_index} "
                f"(b={acquisition_scheme.shell_bvalues[shell_index]:g} s/m²): its "
                f"{shell_mask.sum()} directions determine the mean only, not an "
                "order 2 response about every fibre direction.")

    data = np.atleast_2d(np.asarray(data, float))
    _, v1 = tensor_fa_and_direction(acquisition_scheme, data, backend=backend, float64=True)

    max_sh_order = max(acquisition_scheme.shell_sh_orders.values())
    rh = np.zeros((acquisition_scheme.N_dwi_shells, int(max_sh_order // 2 + 1)))
    S0_response = np.mean(data[:, acquisition_scheme.b0_mask])
    cos = np.clip(v1 @ acquisition_scheme.gradient_directions.T, -1., 1.)        # (N, N_meas)
    for j, shell_index in enumerate(acquisition_scheme.unique_dwi_indices):
        shell_sh = orders[shell_index]
        shell_mask = acquisition_scheme.shell_indices == shell_index
        theta = np.arccos(cos[:, shell_mask])                                     # (N, n_shell)
        B = real_sym_rh_basis(shell_sh, theta).reshape(theta.shape + (-1,))       # (N, n_shell, n_l)
        Bt = np.swapaxes(B, 1, 2)
        coef = np.linalg.solve(Bt @ B, Bt @ data[:, shell_mask, None])           # least squares, (N, n_l, 1)
        rh[j, :shell_sh // 2 + 1] = coef[:, :, 0].mean(0)

    TR2 = TR2AnisotropicTissueResponseModel(acquisition_scheme, rh / S0_response)
    return S0_response, TR2


def _spherical_mean_of_response(model, acquisition_scheme):
    """The spherical mean of a tissue response in every shell: ``b = 0`` shells are 1, the others the response's
    ``l = 0`` rotational harmonic over ``2 sqrt(pi)``."""
    E_mean = np.ones(acquisition_scheme.N_shells)
    rh_coef = model.rotational_harmonics_representation(acquisition_scheme)
    E_mean[~acquisition_scheme.shell_b0_mask] = (
        rh_coef[:, 0] / (2 * np.sqrt(np.pi)))
    return E_mean


class TR1IsotropicTissueResponseModel(
        ModelProperties, IsotropicSignalModelProperties):
    """
    The isotropic tissue response model is a non-parametric multi-shell
    representation of some signal attenuation.
    """
    _citations = {
        'definition': [
            {'key': 'tournier2013', 'authors': 'Tournier J-D, Calamante F, Connelly A',
             'title': 'Determination of the appropriate b-value and number of gradient directions for high-angular-resolution diffusion-weighted imaging',
             'journal': 'NMR in Biomedicine',
             'year': 2013, 'doi': '10.1002/nbm.2903'}
        ],
        'default_parameters': {},
    }
    _validity_constraints = [
        {'id': 'voxel_selection_quality',
         'name': 'Input voxel selection quality',
         'condition_human': 'The tissue response is derived by averaging signals from voxels segmented as the target tissue type (WM/GM/CSF). No outlier rejection is applied. The response validity depends on the input voxels being representative of a single tissue population -- mixing single-bundle and crossing-fiber voxels in the WM response will bias it.',
         'severity': 'warning'},
        {'id': 'macroscopic_signal_average',
         'name': 'Macro-signal averaging',
         'condition_human': 'The response represents the average MACRO-SIGNAL of the selected voxels, which includes effects of sub-voxel orientation dispersion, partial volume, and microstructure heterogeneity. It is NOT a single-fiber response kernel -- it is the empirical average signal of voxels classified as that tissue type.',
         'severity': 'info'},
    ]
    r"""

    NOTE: T2 weighting is implicit in the empirical RH coefficients; adding an
    explicit T2 parameter would double-count the relaxation effect. For this
    reason, TR models intentionally do NOT have a T2 parameter. It can be instantiated with any
    rotational harmonics and accompanying PGSEAcquisitionScheme, but is
    usually instantiated from a set of segmented input data using the
    estimate_TR1_anisotropic_tissue_response_model function.

    Once estimated, this class behaves as a CompartmentModel object (so as if
    it were e.g. a cylinder or Gaussian compartment), but has no parameters.
    A TissueResponseModel can be input any MultiCompartment model
    representation in Dmipy, including together with parametric models.

    NOTE: TR models can ONLY generate signal attenuation at the same shells as
    the input rotational harmonics. However, TR models can be called with
    partial acquisition schemes. Meaning, ifthe TR model was instantiated with
    multi-shell acquisition scheme, and there is another scheme which is a
    subset of that scheme, it can be used to generate the partial data.

    Parameters
    ----------
    acquisition_scheme: PGSEAcquisitionScheme instance,
        An acquisition scheme that has been instantiated using Dmipy.
    rotational_harmonics: array, shape(Nshells, 1),
            Y00 rotational harmonics coefficients for each shell.
    """
    _required_acquisition_parameters = []
    _parameter_ranges = {}
    _parameter_scales = {}
    _parameter_types = {}
    _model_type = 'TissueResponseModel'

    def __init__(self, acquisition_scheme, rotational_harmonics):
        self.acquisition_scheme = acquisition_scheme
        self._rotational_harmonics = rotational_harmonics

    def __call__(self, acquisition_scheme, **kwargs):
        r'''
        Returns the signal attenuation. As a tissue response model, it cannot
        estimate any signal intensities outside the shells that were in the
        acquisition scheme that was used to estimate the model. However, it can
        estimate any gradient directions on the estimated shells.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
            An acquisition scheme that has been instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.

        Returns
        -------
        E : float or array, shape(N),
            signal attenuation
        '''
        E = np.ones(acquisition_scheme.number_of_measurements, dtype=float)
        E_mean = self.spherical_mean(acquisition_scheme)
        for shell_index in acquisition_scheme.unique_dwi_indices:
            shell_mask = acquisition_scheme.shell_indices == shell_index
            E[shell_mask] = E_mean[shell_index]
        return E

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
        rh_array : array, shape(Nshells, 1),
            Y00 rotational harmonics coefficients for each shell.
        """
        rh_scheme = acquisition_scheme.rotational_harmonics_scheme
        rh_array = np.zeros((rh_scheme.N_dwi_shells, 1))
        stored_fps = self.acquisition_scheme.shell_fingerprints
        stored_dwi_fps = [stored_fps[idx]
                          for idx in self.acquisition_scheme.unique_dwi_indices]
        for i, dwi_shell_index in enumerate(rh_scheme.unique_dwi_indices):
            query_fp = acquisition_scheme.shell_fingerprints[dwi_shell_index]
            matches = [j for j, fp in enumerate(stored_dwi_fps)
                       if (np.isclose(fp[0], query_fp[0], atol=1e6) and
                           np.isclose(fp[1], query_fp[1], atol=1.0))]
            if not matches:
                raise ValueError(
                    'Shell (b={:.0f}s/mm², f={:.0f}Hz) not in tissue response '
                    'shells. Available: {}'.format(
                        query_fp[0] / 1e6, query_fp[1],
                        [('{:.0f}s/mm²'.format(fp[0] / 1e6),
                          '{:.0f}Hz'.format(fp[1]))
                         for fp in stored_dwi_fps]))
            native_dwi_shell_index = matches[0]
            rh_array[i] = self._rotational_harmonics[native_dwi_shell_index]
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
            spherical mean of the tissue response for every acquisition shell.
        """
        return _spherical_mean_of_response(self, acquisition_scheme)


class TR2AnisotropicTissueResponseModel(
        ModelProperties, AnisotropicSignalModelProperties):
    """
    The anisotropic tissue response model is a non-parametric multi-shell
    representation of some signal attenuation.
    """
    _citations = {
        'definition': [
            {'key': 'tournier2013', 'authors': 'Tournier J-D, Calamante F, Connelly A',
             'title': 'Determination of the appropriate b-value and number of gradient directions for high-angular-resolution diffusion-weighted imaging',
             'journal': 'NMR in Biomedicine',
             'year': 2013, 'doi': '10.1002/nbm.2903'}
        ],
        'default_parameters': {},
    }
    _validity_constraints = [
        {'id': 'voxel_selection_quality',
         'name': 'Input voxel selection quality',
         'condition_human': 'The tissue response is derived by averaging signals from voxels segmented as the target tissue type (WM/GM/CSF). No outlier rejection is applied. The response validity depends on the input voxels being representative of a single tissue population -- mixing single-bundle and crossing-fiber voxels in the WM response will bias it.',
         'severity': 'warning'},
        {'id': 'macroscopic_signal_average',
         'name': 'Macro-signal averaging',
         'condition_human': 'The response represents the average MACRO-SIGNAL of the selected voxels, which includes effects of sub-voxel orientation dispersion, partial volume, and microstructure heterogeneity. It is NOT a single-fiber response kernel -- it is the empirical average signal of voxels classified as that tissue type.',
         'severity': 'info'},
    ]
    r"""

    NOTE: T2 weighting is implicit in the empirical RH coefficients; adding an
    explicit T2 parameter would double-count the relaxation effect. For this
    reason, TR models intentionally do NOT have a T2 parameter. It can be instantiated with any
    rotational harmonics and accompanying PGSEAcquisitionScheme, but is
    usually instantiated from a set of segmented input data using the
    estimate_TR2_anisotropic_tissue_response_model function.

    Once instantiated, this class behaves as a CompartmentModel object (so as
    if it were e.g. a cylinder or Gaussian compartment), but only has an
    orientation parameter. A TissueResponseModel can be input any
    MultiCompartment model representation in Dmipy, including together with
    parametric models.

    NOTE: TR models can ONLY generate signal attenuation at the same shells as
    the input rotational harmonics. However, TR models can be called with
    partial acquisition schemes. Meaning, ifthe TR model was instantiated with
    multi-shell acquisition scheme, and there is another scheme which is a
    subset of that scheme, it can be used to generate the partial data.

    Parameters
    ----------
    acquisition_scheme : PGSEAcquisitionScheme instance,
        An acquisition scheme that has been instantiated using Dmipy.
    rotational_harmonics: array of shape (N_shell_DWI, N_rh_coeff),
        Rotational harmonics that define the shape of the TR model.
    mu : array, shape(2),
        angles [theta, phi] representing main orientation on the sphere.
        theta is inclination of polar angle of main angle mu [0, pi].
        phi is polar angle of main angle mu [-pi, pi].
    """
    _required_acquisition_parameters = []
    _parameter_ranges = {'mu': ([0, np.pi], [-np.pi, np.pi])}
    _parameter_scales = {'mu': np.r_[1., 1.]}
    _parameter_types = {'mu': 'orientation'}
    _model_type = 'TissueResponseModel'

    def __init__(self, acquisition_scheme, rotational_harmonics, mu=None):
        self.acquisition_scheme = acquisition_scheme
        self._rotational_harmonics = rotational_harmonics
        self.mu = mu

    def __call__(self, acquisition_scheme, **kwargs):
        r'''
        Returns the signal attenuation. As a tissue response model, it cannot
        estimate any signal intensities outside the shells that were in the
        acquisition scheme that was used to estimate the model. However, it can
        estimate any gradient directions on the estimated shells as it just
        maps the rotational harmonics to the shell for each shell.

        Parameters
        ----------
        acquisition_scheme : PGSEAcquisitionScheme instance,
            An acquisition scheme that has been instantiated using dMipy.
        kwargs: keyword arguments to the model parameter values,
            Is internally given as **parameter_dictionary.

        Returns
        -------
        E : float or array, shape(N),
            signal attenuation
        '''
        mu = kwargs.get('mu', self.mu)
        mu = utils.unitsphere2cart_1d(mu)

        # rotate gradient vectors according to orientation parameters
        R = utils.rotation_matrix_001_to_xyz(*mu)
        bvecs = acquisition_scheme.gradient_directions
        bvecs_rot = np.dot(bvecs, R)

        # now map the rotational harmonics to the rotated gradient vectors.
        rh_coef = self.rotational_harmonics_representation(acquisition_scheme)
        E = np.ones(acquisition_scheme.number_of_measurements, dtype=float)
        scheme = acquisition_scheme
        for i, dwi_shell_index in enumerate(scheme.unique_dwi_indices):
            shell_sh = scheme.shell_sh_orders[dwi_shell_index]
            shell_mask = scheme.shell_indices == dwi_shell_index
            shell_bvecs = bvecs_rot[shell_mask]
            theta = np.arccos(np.clip(shell_bvecs[:, 2], -1., 1.))
            rh_mat = real_sym_rh_basis(shell_sh, theta)
            E[shell_mask] = np.dot(rh_mat, rh_coef[i, :shell_sh // 2 + 1])
        return E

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
        max_sh_order = max(rh_scheme.shell_sh_orders.values())
        rh_array = np.zeros((rh_scheme.N_dwi_shells, max_sh_order // 2 + 1))
        stored_fps = self.acquisition_scheme.shell_fingerprints
        stored_dwi_fps = [stored_fps[idx]
                          for idx in self.acquisition_scheme.unique_dwi_indices]
        for i, dwi_shell_index in enumerate(rh_scheme.unique_dwi_indices):
            query_fp = acquisition_scheme.shell_fingerprints[dwi_shell_index]
            matches = [j for j, fp in enumerate(stored_dwi_fps)
                       if (np.isclose(fp[0], query_fp[0], atol=1e6) and
                           np.isclose(fp[1], query_fp[1], atol=1.0))]
            if not matches:
                raise ValueError(
                    'Shell (b={:.0f}s/mm², f={:.0f}Hz) not in tissue response '
                    'shells. Available: {}'.format(
                        query_fp[0] / 1e6, query_fp[1],
                        [('{:.0f}s/mm²'.format(fp[0] / 1e6),
                          '{:.0f}Hz'.format(fp[1]))
                         for fp in stored_dwi_fps]))
            native_dwi_shell_index = matches[0]
            rh_array[i] = self._rotational_harmonics[
                native_dwi_shell_index, :max_sh_order // 2 + 1]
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
            spherical mean of the tissue response for every acquisition shell.
        """
        return _spherical_mean_of_response(self, acquisition_scheme)
