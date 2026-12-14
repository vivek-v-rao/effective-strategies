"""Effective strategy counts from aligned returns or test-statistic correlations.

Requires NumPy and SciPy.  Run this file for examples and numerical checks.

Paper: David Zwetzich (2026), An axiomatic characterization of the effective
number of tests under Gaussian dependence, SSRN 7730618.  The paper proves
results for positive definite Gaussian correlation matrices and TWO-SIDED
statistics. One-sided, bootstrap, and expected-maximum matching are extensions.
All counts are real-valued, not rounded. Monte Carlo estimates are not clipped
at 1 or K; small violations of theoretical bounds can be simulation noise.
"""
from __future__ import annotations

import warnings
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import erf, log_ndtr, ndtr
from scipy.stats import norm


def _returns(returns):
    """Rows are common dates, columns strategies; no missing values."""
    r = np.asarray(returns, dtype=float)
    if r.ndim == 1:
        r = r[:, None]
    if r.ndim != 2 or r.shape[0] < 3 or r.shape[1] < 1:
        raise ValueError('Require at least 3 rows and 1 strategy.')
    if not np.isfinite(r).all():
        raise ValueError('Align dates and handle missing/nonfinite returns first.')
    if np.any(np.ptp(r, axis=0) == 0):
        raise ValueError('Constant return columns do not define a test statistic.')
    return r


def _correlation(correlation):
    c = np.asarray(correlation, dtype=float)
    if (c.ndim != 2 or c.shape[0] != c.shape[1] or not c.size
            or not np.isfinite(c).all()):
        raise ValueError('Require a finite, nonempty square correlation matrix.')
    if not np.allclose(c, c.T, atol=1e-10, rtol=0):
        raise ValueError('Correlation matrix must be symmetric.')
    if not np.allclose(np.diag(c), 1.0, atol=1e-10, rtol=0):
        raise ValueError('Correlation diagonal must equal one.')
    c = (c + c.T) / 2
    np.fill_diagonal(c, 1.0)
    return c


def _eigh(correlation):
    c = _correlation(correlation)
    v, u = np.linalg.eigh(c)
    tol = 64 * np.finfo(float).eps * max(1., v[-1]) * len(v)
    if v[0] < -tol:
        raise ValueError('Correlation matrix must be positive semidefinite.')
    return c, np.maximum(v, 0), u


def test_statistic_correlation(returns, hac_lags=0, shrinkage=0.0):
    """Return (correlation, observed standardized sample means).

    hac_lags=0: ordinary correlation; statistic is sqrt(T)*mean/population SD.
    hac_lags>0: multivariate Bartlett/Newey-West long-run covariance, with
    a common lag bandwidth for every series. The statistic is sqrt(T)*mean
    divided by the estimated long-run SD. Large-sample Gaussian calibration.
    shrinkage: convex weight on identity for correlation, not the marginal SE.
    Deduplicate identical strategies BEFORE shrinkage if duplicates are present.
    """
    r = _returns(returns)
    n, k = r.shape
    if not isinstance(hac_lags, (int, np.integer)) or not 0 <= hac_lags < n:
        raise ValueError('hac_lags must be an integer in [0, T).')
    if not 0 <= shrinkage <= 1:
        raise ValueError('shrinkage must be between zero and one.')
    mu = r.mean(axis=0)
    x = r - mu
    cov = x.T @ x / n
    for lag in range(1, hac_lags + 1):
        gamma = x[lag:].T @ x[:-lag] / n
        cov += (1 - lag / (hac_lags + 1)) * (gamma + gamma.T)
    d = np.sqrt(np.diag(cov))
    if np.any(~np.isfinite(d)) or np.any(d <= 0):
        raise ValueError('Nonpositive long-run variance.')
    c = cov / d[:, None] / d[None, :]
    c = (1 - shrinkage) * c + shrinkage * np.eye(k)
    c = (c + c.T) / 2
    np.fill_diagonal(c, 1.)
    return c, np.sqrt(n) * mu / d


def spectral_counts(correlation):
    """Raw spectral formulas (paper Sec. 7), plus Nyholt and DSR heuristic.

    No merging of columns: these heuristics need not be duplication invariant.
    Li-Ji is discontinuous at eigenvalues 2, 3, ...; near-integer eigenvalues
    are snapped to the integer only at floating-point roundoff scale.
    DSR average-correlation heuristic is from Bailey & Lopez de Prado (2014),
    Appendix 3, Eq. (9), not a result of Zwetzich's axioms.
    """
    c, ev, _ = _eigh(correlation)
    k = len(ev)
    rounded = np.rint(ev)
    ev_lj = np.where(np.isclose(ev, rounded, rtol=0, atol=1e-12), rounded, ev)
    lj = np.sum((ev_lj >= 1).astype(float) + ev_lj - np.floor(ev_lj))
    rho = (c.sum() - k) / (k * (k - 1)) if k > 1 else 0.
    return {
        'li_ji': float(lj),
        'galwey': float(np.sqrt(ev).sum()**2 / ev.sum()),
        'cheverud_nyholt': float(k - np.sum((ev - 1)**2) / k),
        'dsr_average_correlation': float(k - (k - 1) * rho),
    }


def gaussian_maxima(correlation, n_sim=200_000, two_sided=True, seed=12345,
                    batch_size=4096):
    """Simulate maxima of N(0, correlation); works for PSD/singular matrices.

    Theoretical two-sided results in the paper assume positive definiteness
    after merging perfectly +/- correlated tests. Simulation also works for
    singular matrices, but the paper's full attainable-range theorem is then
    not asserted. Runtime can be substantial for very many strategies.
    """
    c, ev, u = _eigh(correlation)
    if n_sim < 2 or batch_size < 1:
        raise ValueError('Require n_sim >= 2 and batch_size >= 1.')
    k = len(ev)
    keep = ev > np.finfo(float).eps * k * max(1., ev[-1])
    factor = u[:, keep] * np.sqrt(ev[keep])
    # Preserve unit marginal variance after dropping numerical null directions.
    factor /= np.linalg.norm(factor, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    out = np.empty(n_sim)
    # Limit temporary matrices to a manageable size for large K.
    batch_size = min(batch_size, max(1, 2_000_000 // k))
    for i in range(0, n_sim, batch_size):
        j = min(i + batch_size, n_sim)
        z = rng.standard_normal((j - i, factor.shape[1])) @ factor.T
        if two_sided:
            np.abs(z, out=z)
        out[i:j] = z.max(axis=1)
    return out


def _log_g(t, two_sided):
    """Log single-test non-rejection probability, stable near one."""
    t = np.asarray(t, dtype=float)
    if not two_sided:
        return log_ndtr(t)
    if np.any(t <= 0):
        raise ValueError('Two-sided thresholds must be positive.')
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(t < 1., np.log(erf(t / np.sqrt(2))),
                        np.log1p(-2 * norm.sf(t)))


def _maxima(maxima):
    m = np.asarray(maxima, dtype=float)
    if m.ndim != 1 or len(m) < 2 or not np.isfinite(m).all():
        raise ValueError('Require a finite vector of at least 2 simulated maxima.')
    return m


def effective_count_at_level(maxima, fwer=0.05, two_sided=True):
    """(count, critical statistic) matching a family-wise error rate (FWER).

    Zwetzich's h_alpha with alpha=1-fwer. Accepts scalars or arrays of FWERs.
    Reuse one simulation for all levels. One-sided is an extension.
    """
    m = _maxima(maxima)
    fwer = np.asarray(fwer, dtype=float)
    if np.any(~np.isfinite(fwer)) or np.any((fwer <= 0) | (fwer >= 1)):
        raise ValueError('FWER must be strictly between zero and one.')
    if np.any(np.minimum(fwer, 1 - fwer) * len(m) < 100):
        warnings.warn('Fewer than 100 expected draws in one tail; increase n_sim.',
                      RuntimeWarning)
    t = np.quantile(m, 1 - fwer)
    count = np.log1p(-fwer) / _log_g(t, two_sided)
    return count, t


def effective_count_at_threshold(maxima, threshold, two_sided=True):
    """(count, empirical FWER) at a specified individual test threshold.

    Jeffreys smoothing (0.5 pseudo-count in each outcome) avoids log(0).
    Warns for poorly supported extremes rather than silently treating rare
    events as precisely estimated. See adjusted_pvalue for direct p-values.
    """
    m = np.sort(_maxima(maxima))
    t = np.asarray(threshold, dtype=float)
    if not np.isfinite(t).all():
        raise ValueError('Threshold must be finite.')
    inside = np.searchsorted(m, t, side='right')
    if np.any(np.minimum(inside, len(m) - inside) < 100):
        warnings.warn('Fewer than 100 simulated outcomes in one tail; unreliable.',
                      RuntimeWarning)
    fwer = (len(m) - inside + .5) / (len(m) + 1.)
    return np.log1p(-fwer) / _log_g(t, two_sided), fwer


def index_curve_floor(maxima, two_sided=True, probabilities=None):
    """Approximate min of index curve, via a grid of maximum CDF probabilities.

    Only a numerical grid minimum, NOT a certified lower bound or confidence
    bound. Tail truncation and Monte Carlo error can affect it. For two-sided
    PD Gaussian tests the true global minimum is the paper's admissible floor.
    Returns count, threshold, FWER, grid and corresponding count estimates.
    """
    m = _maxima(maxima)
    if probabilities is None:
        probabilities = np.unique(np.r_[np.geomspace(.001, .1, 80),
                                      np.linspace(.1, .9, 321),
                                      1 - np.geomspace(.001, .1, 80)])
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or len(p) < 2 or not np.all(np.diff(p) > 0):
        raise ValueError('Provide an increasing probability grid.')
    counts, t = effective_count_at_level(m, 1-p, two_sided)
    i = int(np.argmin(counts))
    if i in (0, len(p)-1):
        warnings.warn('Minimum at grid boundary; expand grid or use integration.',
                      RuntimeWarning)
    return {'count': float(counts[i]), 'threshold': float(t[i]),
            'fwer': float(1-p[i]), 'probabilities': p, 'counts': counts,
            'thresholds': t}


def adjusted_pvalue(maxima, observed_statistic):
    """Single-step max-statistic adjusted p-value (global-null calibration).

    For two-sided tests pass abs(observed_statistic); for one-sided use signed.
    The +1 convention prevents reporting zero from finite simulation.
    """
    m = np.sort(_maxima(maxima))
    t = np.asarray(observed_statistic, dtype=float)
    if not np.isfinite(t).all():
        raise ValueError('Observed statistic must be finite.')
    return (1 + len(m) - np.searchsorted(m, t, side='left')) / (len(m) + 1)


def independent_expected_max(count, two_sided=False):
    """Expected max of count independent standard normals (or abs normals).

    For fractional count use the CDF G(t)**count. count>=1. Integrate survival
    probabilities rather than use the extreme-value asymptotic approximation.
    """
    if not np.isfinite(count) or count < 1:
        raise ValueError('count must be at least one.')
    def survival(t):
        return -np.expm1(count * _log_g(t, two_sided))
    pos = quad(survival, 0., np.inf, epsabs=2e-9)[0]
    if two_sided:
        return pos
    neg = quad(lambda t: np.exp(count * log_ndtr(-t)), 0., np.inf,
               epsabs=2e-9)[0]
    return pos - neg


def expected_max_count(maxima, two_sided=False):
    """Count matching the mean maximum, not a fixed-FWER count.

    Useful for the expected-best-Sharpe benchmark. Negative dependence can
    give one-sided counts above K. Returns NaN if simulation puts the mean
    below the single-test benchmark (no solution with count>=1).
    """
    target = _maxima(maxima).mean()
    baseline = independent_expected_max(1., two_sided)
    if target < baseline - 1e-10:
        return float('nan')
    if target <= baseline + 1e-10:
        return 1.
    hi = 2.
    while independent_expected_max(hi, two_sided) < target:
        hi *= 2
        if hi > 1e15:
            raise ValueError('Expected maximum is outside numerical range.')
    return brentq(lambda n: independent_expected_max(n, two_sided) - target,
                  1., hi, xtol=1e-8)


def circular_block_bootstrap_maxima(returns, block_length=10, n_sim=20_000,
                                    two_sided=True, seed=12345, batch_size=128):
    """Return (bootstrap null maxima, observed standardized means).

    Center each strategy, sample the SAME circular date blocks for all columns,
    and use the conditional bootstrap SD of each resampled mean as a fixed
    studentizer. A partial final block maintains the original sample length.
    No iid Gaussian return assumption. Approximate stationary block bootstrap;
    choose block_length by sensitivity analysis. This is NOT the paper's model.
    Prefer direct bootstrap adjusted p-values to a Gaussian-reference count.
    """
    r = _returns(returns)
    n, k = r.shape
    if (not isinstance(block_length, (int, np.integer)) or
            not 1 <= block_length < n or n_sim < 2 or batch_size < 1):
        raise ValueError('Require 1 <= block_length < T and n_sim >= 2.')
    x = r - r.mean(axis=0)
    L = block_length
    b, rem = divmod(n, L)
    xx = np.concatenate([x, x[:L-1]], axis=0)
    cs = np.vstack([np.zeros((1, k)), np.cumsum(xx, axis=0)])
    def sums(length):
        s = cs[length:length+n] - cs[:n]
        return s - s.mean(axis=0)
    full = sums(L)
    var_sum = b * full.var(axis=0)
    partial = sums(rem) if rem else None
    if rem:
        var_sum += partial.var(axis=0)
    scale = np.sqrt(var_sum)
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError('Nonpositive bootstrap variance; change block length.')
    rng = np.random.default_rng(seed)
    out = np.empty(n_sim)
    batch_size = min(batch_size, max(1, 2_000_000 // max(n, k)))
    for i in range(0, n_sim, batch_size):
        j = min(i + batch_size, n_sim)
        # A multinomial count of uniform block starts equals b sampled blocks.
        weights = rng.multinomial(b, np.full(n, 1/n), size=j-i)
        total = weights @ full
        if rem:
            total += partial[rng.integers(n, size=j-i)]
        z = total / scale
        if two_sided:
            np.abs(z, out=z)
        out[i:j] = z.max(axis=1)
    return out, n * r.mean(axis=0) / scale


def effective_counts_from_returns(returns, fwers=(.10, .05, .01),
                                   hac_lags=0, shrinkage=0.,
                                   two_sided=True, n_sim=200_000, seed=12345):
    """High-level Gaussian analysis. Return a dictionary of all estimates.

    No silent deletion of missing values or duplicated columns. The nominal
    count is the input column count; for the paper's theorem merge exact
    duplicates (including sign reversals for two-sided tests) beforehand.
    """
    c, z = test_statistic_correlation(returns, hac_lags, shrinkage)
    k = len(z)
    m = gaussian_maxima(c, n_sim=n_sim, two_sided=two_sided, seed=seed)
    fwers = np.atleast_1d(np.asarray(fwers, dtype=float))
    counts, t = effective_count_at_level(m, fwers, two_sided)
    floor = index_curve_floor(m, two_sided)
    stats = np.abs(z) if two_sided else z
    return {
        'nominal_count': k, 'correlation': c, 'test_statistics': z,
        'spectral_counts': spectral_counts(c),
        'level_counts': {float(p): {'count': float(a), 'critical_value': float(b)}
                         for p, a, b in zip(fwers, counts, t)},
        'grid_floor': floor, 'mean_maximum': float(m.mean()),
        'mean_matching_count': expected_max_count(m, two_sided),
        'adjusted_pvalues': adjusted_pvalue(m, stats),
        'global_pvalue': float(adjusted_pvalue(m, stats.max())),
        'maxima': m,
    }


def equicorrelated_cdf(t, k, rho, two_sided=True):
    """Numerical 1D quadrature for nonnegative equicorrelation, 0<=rho<1.

    Condition on the common factor W in Z_i=sqrt(rho)*W+sqrt(1-rho)*eps_i.
    Useful for exact-model validation or very large one-factor examples.
    Not suitable for probabilities below quadrature accuracy or rho=1.
    """
    if not isinstance(k, (int, np.integer)) or k < 1 or not 0 <= rho < 1:
        raise ValueError('Require positive integer k and 0 <= rho < 1.')
    if two_sided and t <= 0:
        return 0.
    if rho == 0 or k == 1:
        return float(np.exp(k * _log_g(t, two_sided)))
    a, b = np.sqrt(rho), np.sqrt(1-rho)
    def integrand(w):
        u = (t-a*w)/b
        if two_sided:
            v = (-t-a*w)/b
            # Difference of cdfs, using symmetry in the right tail.
            p = ndtr(u)-ndtr(v) if v <= 0 else ndtr(-v)-ndtr(-u)
            p = np.clip(p, 0, 1)
            return p**k * norm.pdf(w)
        return np.exp(k * log_ndtr(u)) * norm.pdf(w)
    if two_sided:
        return float(2 * quad(integrand, 0., np.inf, epsabs=1e-12,
                              epsrel=1e-10, limit=200)[0])
    return float(quad(integrand, -np.inf, np.inf, epsabs=1e-12,
                      epsrel=1e-10, limit=200)[0])


def quadrature_summary(cdf, two_sided=True, fwers=(.10,.05,.01),
                       probability_bounds=(.00001,.99999)):
    """For an externally supplied continuous max CDF, compute level readings
    and a grid-bracketed minimum, refined by local scalar minimization.
    The grid spans the specified CDF probabilities, not the entire real line.
    No guarantee of finding every minimum for arbitrary CDFs.
    """
    def quantile(p):
        lo, hi = (0., 1.) if two_sided else (-1., 1.)
        while cdf(hi) < p:
            hi *= 2
        if not two_sided:
            while cdf(lo) > p:
                lo *= 2
        return brentq(lambda t: cdf(t)-p, lo, hi, xtol=1e-10)
    def index(t):
        f = cdf(t)
        return float(np.log(f) / _log_g(t, two_sided))
    levels = {}
    for p in fwers:
        t = quantile(1-p)
        levels[p] = (float(np.log1p(-p)/_log_g(t, two_sided)), t)
    lo, hi = [quantile(p) for p in probability_bounds]
    grid = np.linspace(lo, hi, 81)
    y = np.array([index(t) for t in grid])
    i = np.argmin(y)
    best = (float(y[i]), float(grid[i]))
    for i in range(1,len(grid)-1):
        if y[i] <= min(y[i-1],y[i+1]):
            res = minimize_scalar(index, bounds=(grid[i-1],grid[i+1]),
                                  method='bounded', options={'xatol':1e-7})
            if res.fun < best[0]:
                best = (float(res.fun),float(res.x))
    return {'floor': best[0], 'min_threshold': best[1], 'levels': levels}


def _demo():
    # Reproduce the two matrices of Zwetzich Lemma 5.7, and a larger example.
    a = np.eye(3); a[0,1] = a[1,0] = .8
    b = .6*np.ones((3,3)) + .4*np.eye(3)
    for name, c, cdf in [
        ('one correlated pair', a, lambda t: equicorrelated_cdf(t,2,.8)*erf(t/np.sqrt(2))),
        ('equicorrelated three', b, lambda t: equicorrelated_cdf(t,3,.6)),
        ('100 strategies, rho=.8', .8*np.ones((100,100))+.2*np.eye(100),
         lambda t: equicorrelated_cdf(t,100,.8)),
    ]:
        q = quadrature_summary(cdf)
        print(name, '\n ', spectral_counts(c), '\n ', q)
        if len(c) == 3:
            m = gaussian_maxima(c, n_sim=400_000)
            count, _ = effective_count_at_level(m, .05)
            print('  simulated floor:', index_curve_floor(m)['count'],
                  'simulated 5% count:', float(count))
            assert abs(count-q['levels'][.05][0]) < .07
            assert abs(index_curve_floor(m)['count']-q['floor']) < .04
            assert abs(q['floor']-(2.514 if name.startswith('one') else 2.351)) < .002
    # Simulated returns, not empirical financial data.
    rng = np.random.default_rng(42)
    returns = .01*(np.sqrt(.8)*rng.normal(size=(1000,1)) +
                   np.sqrt(.2)*rng.normal(size=(1000,20)))
    s = effective_counts_from_returns(returns, two_sided=False, n_sim=120_000)
    print('\nReturn example: one-sided level counts', s['level_counts'])
    print('Expected-max equivalent:', s['mean_matching_count'])
    print('Global adjusted p-value:', s['global_pvalue'])
    m, z = circular_block_bootstrap_maxima(returns, block_length=10,
                                          n_sim=3000, two_sided=False)
    print('Bootstrap global p-value:', adjusted_pvalue(m, z.max()))


if __name__ == '__main__':
    _demo()
