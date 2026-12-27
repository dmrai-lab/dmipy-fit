"""Convergence numbers from several chains: split R-hat and the effective sample size.

Both take ``x`` of shape ``(..., chains, n)`` (any leading axes are batch axes) and follow Gelman et al., *Bayesian
Data Analysis*, 3rd ed. (2013), ch. 11.4-11.5, in the form of Vehtari et al. (2021), Bayesian Analysis 16(2):667,
doi:10.1214/20-BA1221 (without the rank normalisation: the draws are used as they are):

- **split R-hat**: every chain is cut in two halves, which are treated as chains of their own, so that a chain that
  drifts (non-stationary within itself) is caught as well as chains that disagree. With ``m`` split chains of length
  ``n``, within-chain variance ``W`` and between-chain variance ``B``, ``R-hat = sqrt(((n - 1) / n * W + B / n) / W)``.
  Values above about 1.01 say that the chains have not mixed.
- **effective sample size**: ``m n / tau`` with the integrated autocorrelation time
  ``tau = -1 + 2 * sum_k P_k``, ``P_k = rho_{2k} + rho_{2k+1}`` the sums of pairs of autocorrelations
  (``rho`` estimated from the pooled variance and the chains' autocovariances), summed while the pairs are positive
  and made monotone (Geyer 1992, Statistical Science 7:473, the initial monotone sequence), and
  ``tau >= 1 / log10(m n)`` as Vehtari et al. (2021, eq. 12).
"""
import numpy as np

__all__ = ["split_rhat", "effective_sample_size"]


def _split(x):
    x = np.asarray(x, float)
    n = x.shape[-1] // 2
    if n < 4:
        raise ValueError("the convergence numbers need at least 8 draws per chain")
    return np.concatenate([x[..., :n], x[..., n:2 * n]], axis=-2)


def split_rhat(x):
    """Split R-hat of ``x`` ``(..., chains, n)``: an array of the leading shape (NaN where the draws are constant)."""
    y = _split(x)
    n = y.shape[-1]
    W = y.var(axis=-1, ddof=1).mean(axis=-1)
    B = n * y.mean(axis=-1).var(axis=-1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(((n - 1.0) / n * W + B / n) / W)


def _autocovariance(y):
    """Biased autocovariance ``(1/n) sum_t (y_t - mean)(y_{t+k} - mean)`` along the last axis, by FFT."""
    n = y.shape[-1]
    yc = y - y.mean(axis=-1, keepdims=True)
    f = np.fft.rfft(yc, n=2 * n, axis=-1)
    return np.fft.irfft(f * np.conj(f), axis=-1)[..., :n] / n


def effective_sample_size(x):
    """Effective sample size of ``x`` ``(..., chains, n)``, an array of the leading shape."""
    y = _split(x)
    m, n = y.shape[-2:]
    acov = _autocovariance(y)                                   # (..., m, n)
    W = acov[..., 0].mean(axis=-1) * n / (n - 1.0)
    B = n * y.mean(axis=-1).var(axis=-1, ddof=1)
    var_plus = W * (n - 1.0) / n + B / n
    mean_acov = acov.mean(axis=-2)                              # (..., n)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = 1.0 - (W[..., None] - mean_acov) / var_plus[..., None]
        pairs = rho[..., 0:2 * (n // 2):2] + rho[..., 1:2 * (n // 2):2]
        pairs = np.minimum.accumulate(pairs, axis=-1)           # monotone sequence
        positive = np.cumprod(pairs >= 0, axis=-1).astype(bool)  # summed while the pairs stay positive
        tau = -1.0 + 2.0 * np.where(positive, pairs, 0.0).sum(axis=-1)
        tau = np.maximum(tau, 1.0 / np.log10(m * n))
        return m * n / tau
