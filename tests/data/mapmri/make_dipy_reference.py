"""Writes ``dipy_reference.npz`` (and prints its sha256): what DIPY's MAP-MRI returns for one synthetic signal, so that
the tests compare dmipy-fit with a second program without needing it installed. DIPY is *called* here, never imported by
the package. Run it from an empty directory, giving the output directory:

    python -I make_dipy_reference.py <output directory>

The signal (a bi-exponential two-tensor mixture, five shells of 30 directions and four b = 0, delta = 10 ms, Delta = 30 ms,
built through dmipy-fit's own scheme so that the timings are the scheme's) is deterministic (seed 0). DIPY's units:
b-values s/mm^2, lengths mm. Stored: the scheme's quantities, the signal, DIPY's scale ``mu`` (mm), frame ``R``, the
coefficients in DIPY's order (``index``), DIPY's fitted signal and its rtop, rtap, rtpp, msd and Laplacian norm, and the
coefficients of its Laplacian-regularised fit at weight 0.05."""
import hashlib
import os
import sys

import numpy as np
from dipy.core.gradients import gradient_table
from dipy.reconst.mapmri import MapmriModel, mapmri_index_matrix

from dmipy_fit.core.acquisition_scheme import AcquisitionScheme


def main(out_dir):
    rng = np.random.default_rng(0)

    def dirs(n):
        d = rng.normal(size=(n, 3))
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    b = np.r_[[0] * 4, np.repeat([1e9, 2e9, 3e9, 4e9, 5e9], 30)]
    d = np.r_[[[1, 0, 0]] * 4, np.concatenate([dirs(30) for _ in range(5)])]
    scheme = AcquisitionScheme.from_pgse(b, d, 0.01, 0.03)
    delta, Delta = float(scheme.delta[0]), float(scheme.Delta[0])
    E = np.exp(-b * np.einsum('mi,ij,mj->m', d, np.diag([.5e-9, .7e-9, 1.6e-9]), d))
    E = E + 0.3 * np.exp(-b * np.einsum('mi,ij,mj->m', d, np.diag([.2e-9, .3e-9, .2e-9]), d))
    E = E / E[0]
    gtab = gradient_table(b / 1e6, bvecs=d, big_delta=Delta, small_delta=delta, b0_threshold=0)
    kw = dict(radial_order=6, positivity_constraint=False, anisotropic_scaling=True, bval_threshold=1e4)
    fit = MapmriModel(gtab, laplacian_regularization=False, **kw).fit(E)
    fit_l = MapmriModel(gtab, laplacian_regularization=True, laplacian_weighting=0.05, **kw).fit(E)
    path = os.path.join(out_dir, 'dipy_reference.npz')
    np.savez(path, bvalues=b, directions=d, delta=delta, Delta=Delta, signal=E, mu_mm=fit.mu, frame=fit.R,
             index=mapmri_index_matrix(6), coefficients=fit.mapmri_coeff, fitted_signal=fit.fitted_signal(),
             rtop=fit.rtop(), rtap=fit.rtap(), rtpp=fit.rtpp(), msd=fit.msd(), laplacian_norm=fit.norm_of_laplacian_signal(),
             coefficients_laplacian=fit_l.mapmri_coeff)
    digest = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    with open(os.path.join(out_dir, 'dipy_reference.sha256'), 'w') as fh:
        fh.write(digest + '  dipy_reference.npz\n')
    print(digest)


if __name__ == '__main__':
    main(sys.argv[1])
