# Effective Number of Trading Strategies

The write-up and code of this project were written by ChatGPT using Extra High thinking on 2026-12-14 and have not been verified by me.

Python functions for estimating the effective number of independent strategies in a collection of correlated backtests, comparing alternative definitions of effective sample size for multiple testing, and assessing the statistical significance of the best-performing strategy.

The main motivation is David Zwetzich's October 2026 paper, [*An axiomatic characterization of the effective number of tests under Gaussian dependence*](https://ssrn.com/abstract=7730618). The implementation also includes several extensions relevant to quantitative finance.

## Motivation

Suppose a researcher backtests 100 trading strategies and reports the one with the highest Sharpe ratio. Even if none has a positive expected excess return, the best backtest may look impressive simply because so many strategies were tried.

If the strategies are identical, testing all 100 is equivalent to testing one. If their test statistics are independent, there are 100 independent opportunities to obtain a significant result. Most realistic strategy families lie between these extremes, at least for the two-sided Gaussian setting discussed below.

How many independent tests is a collection of correlated tests worth? There is no universally appropriate single answer. The effective count depends on whether the objective is to match a tail probability, the expected maximum performance, or some measure of dimensionality.

## Installation and quick start

The project consists of one Python module, `effective_strategies.py`, and this README. It requires NumPy and SciPy; pandas is optional for reading CSV files.

```sh
python -m pip install numpy scipy pandas
python effective_strategies.py
```

The second command runs numerical examples and basic validation checks, including the two three-strategy examples in Zwetzich's paper. No market data are downloaded.

The main input is a matrix of returns with **dates in rows and strategies in columns**. All columns should cover the same dates, in chronological order, and use the same return frequency. Use excess returns if testing for positive expected excess returns. Returns must be finite and nonconstant within each column; missing values are not silently removed.

For example, suppose `strategy_returns.csv` has a date column followed by one column for each strategy:

```python
import pandas as pd
from effective_strategies import effective_counts_from_returns

returns = pd.read_csv("strategy_returns.csv", index_col=0).to_numpy()

result = effective_counts_from_returns(
    returns,
    fwers=(0.10, 0.05, 0.01, 0.001),
    hac_lags=0,
    two_sided=False,
    n_sim=1_000_000,
    seed=12345,
)

print("Number of strategies:", result["nominal_count"])
print("\nFamily-wise error rate, effective count, critical statistic:")
for p, row in result["level_counts"].items():
    print(f"{p:7.3%}  {row['count']:10.3f}  "
          f"{row['critical_value']:10.4f}")

print("\nAlternative counts:")
for name, value in result["spectral_counts"].items():
    print(f"{name:30s} {value:10.3f}")

print("\nExpected maximum:", result["mean_maximum"])
print("Mean-matching count:", result["mean_matching_count"])
print("Adjusted p-value of best strategy:", result["global_pvalue"])
```

Set `two_sided=True` to use the two-sided statistic studied in the paper. The explicit `False` above is intentional: it is usually the appropriate choice when the researcher selects a strategy for its positive performance, rather than for performance of either sign.

One million simulations may take considerable time for a large collection of strategies. Start with fewer simulations while exploring the data. The module's default is 200,000 for the high-level Gaussian analysis.

## 1. The paper's main results

### Axioms

Zwetzich considers a vector of standardized statistics under the global null hypothesis,

$$Z=(Z_1,\ldots,Z_K)\sim N(0,\Sigma),$$

where $K$ is the nominal number of distinct tests and $\Sigma$ is a correlation matrix. The paper assumes positive definiteness after merging tests that are perfectly positively or negatively correlated.

The author imposes three axioms:

- **Calibration:** If the maximum statistic of a family is stochastically larger (smaller) than that of $x$ independent tests, its effective count must be at least (at most) $x$, including fractional $x$.
- **Detection:** An effective count equal to the nominal count $K$ is attained only for independent tests.
- **Monotonicity:** A family with a stochastically larger maximum cannot have a smaller effective count. In particular, adding a test cannot reduce the effective count; adding an exact duplicate or its sign reversal leaves it unchanged for two-sided tests.

These are natural requirements if the effective count is intended to describe multiple-testing risk rather than the dimensionality of a covariance matrix.

### The index curve: Moskvina–Schmidt effective count

For two-sided tests, define

$$M=\max_{1\leq i\leq K}|Z_i|,$$

$$F_\Sigma(t)=P(M\leq t),\qquad G(t)=P(|Z_1|\leq t)=2\Phi(t)-1,$$

where $\Phi$ is the standard normal CDF. If the tests were independent, their maximum would have CDF $G(t)^K$.

The effective number of tests at threshold $t>0$ is consequently

$$r_\Sigma(t)=\frac{\log F_\Sigma(t)}{\log G(t)}.$$

This is the level-dependent effective count of Moskvina and Schmidt (2008), called the *index curve* in Zwetzich's paper. A fractional count is meaningful: it is the exponent that matches the actual maximum CDF at the specified threshold.

If $a=1-G(t)$ denotes the individual test's significance level, the family-wise error rate (FWER) is

$$p=1-F_\Sigma(t)=1-(1-a)^{r_\Sigma(t)}.$$

The equality is exact under the assumed model; the exponent generally changes with $t$.

### Effective count at a fixed family-wise error rate

Let $q_{1-p}=F_\Sigma^{-1}(1-p)$ be the maximum's critical value at an overall significance level $p$. The corresponding count is

$$K_{\mathrm{eff},p}=\frac{\log(1-p)}{\log[2\Phi(q_{1-p})-1]}.$$

For instance, set $p=0.05$ for a 5% probability of at least one false rejection under the global null. The paper denotes the same reading by $h_\alpha(\Sigma)$, where $\alpha=1-p$ is a CDF probability rather than an error rate.

Theorem 5.5 establishes that, among the admissible counts evaluated at a common overall significance level, the Moskvina–Schmidt count is unique. It is therefore useful to report several FWER levels, rather than an effective count without its associated level.

### The admissible range

For a nonidentity, positive definite correlation matrix, the paper establishes that the range of admissible counts is

$$[r_{\min},K),\qquad r_{\min}=\min_{t>0}r_\Sigma(t).$$

The minimum is attained and is itself an admissible effective-count definition. For independent tests, the index curve is constant at $K$. For correlated positive definite families, the index curve approaches $K$ both as $t\to0$ and as $t\to\infty$, but never reaches it at an interior threshold.

The minimum is the **mildest** correction consistent with the axioms, not the most conservative one. The nominal count provides a conservative independent-test benchmark for the paper's two-sided model. Checking a conclusion at both ends of the range can reveal sensitivity to the choice of count; a correction calibrated to the intended FWER is preferable when that level is known.

The paper's Figure 1 gives an example in which two index curves cross, demonstrating that two admissible counts can rank the same strategy families differently. Section 6 also establishes that for large equicorrelated families the minimum can grow much more slowly than $K$.

## 2. Alternative counts

Let $\lambda_1,\ldots,\lambda_K$ be the eigenvalues of $\Sigma$, and let $\bar\rho$ be the mean off-diagonal correlation. The following real-valued formulas are implemented by `spectral_counts`. They are reported without rounding or deduplicating the input.

### Li–Ji (2005)

$$K_{\mathrm{LJ}}=\sum_{i=1}^K\left[\mathbf{1}_{\{\lambda_i\geq1\}}+\lambda_i-\lfloor\lambda_i\rfloor\right].$$

Zwetzich's Proposition 7.1 shows that this formula returns $K$ whenever the largest eigenvalue is less than 2, including many correlated families. It therefore violates the detection axiom. The formula is discontinuous at eigenvalues 2, 3, and so on, which can also make it sensitive to estimation error.

### Galwey (2009)

$$K_{\mathrm{G}}=\frac{\left(\sum_i\sqrt{\lambda_i}\right)^2}{\sum_i\lambda_i}.$$

This is an effective dimensionality measure. Proposition 7.2 gives a counterexample to monotonicity: start with two independent tests, then add a test nearly identical to one of them. The Galwey count can decline below 2 even though the researcher now has an additional opportunity to reject the null.

The formula is still of interest for describing redundancy, but it is not generally a calibrated multiple-testing correction.

### Cheverud–Nyholt (2001, 2004)

$$K_{\mathrm{CN}}=K-\frac{1}{K}\sum_i(\lambda_i-1)^2$$

$$=K-\frac{1}{K}\sum_{i\ne j}\rho_{ij}^2.$$

The second equality follows from the trace identities for a correlation matrix. This is the eigenvalue-variance formula associated with Cheverud and Nyholt, which the paper discusses in its introduction. Its behavior for highly correlated tests is known to be problematic. The raw formula is implemented here, without Nyholt's separate preprocessing of redundant markers.

### Bailey–López de Prado (2014)

$$K_{\mathrm{DSR}}=\bar\rho+(1-\bar\rho)K=1+(K-1)(1-\bar\rho).$$

This simple interpolation is described in Appendix 3, equation (9), of *The Deflated Sharpe Ratio*. It matches the independent and perfectly positively correlated cases but does not generally match the distribution or mean of the maximum. In particular, negative mean correlation can give a count above $K$. The implementation reports the raw formula, without clipping.

These four counts are useful comparisons, but none should automatically be substituted for a count calibrated to the desired error probability. The module does not implement the complete deflated Sharpe ratio procedure.

## 3. Numerical examples

The following matrices describe the correlations of Gaussian test statistics, not empirical estimates from real trading data:

- **A:** Three tests, with correlation 0.8 between the first two and zero correlation with the third.
- **B:** Three tests, with all pairwise correlations equal to 0.6.
- **C:** 100 tests, with all pairwise correlations equal to 0.8.

A and B are the examples from Lemma 5.7 and Figure 1 of the paper. C illustrates its implications for a larger family of trading strategies.

| Method | A | B | C |
|:---|---:|---:|---:|
| Nominal count | 3 | 3 | 100 |
| Moskvina–Schmidt, minimum | 2.514 | 2.351 | 7.882 |
| Moskvina–Schmidt, 10% FWER | 2.597 | 2.469 | 12.203 |
| Moskvina–Schmidt, 5% FWER | 2.635 | 2.547 | 14.494 |
| Moskvina–Schmidt, 1% FWER | 2.713 | 2.701 | 20.308 |
| Li–Ji | 3.000 | 2.000 | 21.000 |
| Galwey | 2.593 | 2.517 | 28.334 |
| Cheverud–Nyholt | 2.573 | 2.280 | 36.640 |
| Bailey–López de Prado | 2.467 | 1.800 | 20.800 |

The Moskvina–Schmidt values in this table use numerical quadrature rather than Monte Carlo. The built-in demo reproduces them. The minima for A and B agree with the values reported on page 14 of Zwetzich's paper. C is an additional example, not a result quoted from the paper.

In example C, the appropriate effective count for a 5% FWER is approximately 14.5, not 7.9 (the minimum), 28.3 (Galwey), or 36.6 (Cheverud–Nyholt). Each of the latter numbers would imply a different correction.

## 4. Estimating the correlation matrix from returns

The paper assumes a correlation matrix for the test statistics, not necessarily the correlation matrix of observed daily returns. The distinction matters.

Suppose $r_{ti}$ is the return of strategy $i$ on date $t$, with $T$ common observations. For independent observations over time and zero expected returns under the null, the large-sample statistic is

$$Z_i=\frac{\sqrt{T}\,\bar r_i}{s_i},$$

where $s_i$ estimates the marginal return standard deviation. Under suitable regularity conditions, the correlation matrix of returns estimates the asymptotic correlation matrix of these standardized means. The module uses the population-divisor estimate of variance (`ddof=0`), not an exact finite-sample Student t distribution.

When returns are serially correlated, the appropriate covariance is the long-run covariance matrix,

$$\Omega=\sum_{h=-\infty}^{\infty}\Gamma(h),\qquad \Gamma(h)=\operatorname{Cov}(r_t,r_{t-h}).$$

The corresponding standardized mean statistics and their correlation matrix are

$$Z_i=\frac{\sqrt{T}\,\bar r_i}{\sqrt{\widehat\Omega_{ii}}},\qquad \widehat\Sigma_{ij}=\frac{\widehat\Omega_{ij}}{\sqrt{\widehat\Omega_{ii}\widehat\Omega_{jj}}}.$$

`test_statistic_correlation` implements a multivariate Bartlett/Newey–West (HAC) estimator:

```python
from effective_strategies import test_statistic_correlation

corr, z = test_statistic_correlation(returns, hac_lags=10)
```

The number of lags should be chosen with the return frequency, holding periods, sample size and dependence structure in mind. Ten lags is an illustration, not a universal default.

Optional linear shrinkage toward the identity is available, e.g. `shrinkage=0.05`:

$$\widehat\Sigma_{\delta}=(1-\delta)\widehat\Sigma+\delta I.$$

This regularizes the estimated correlation matrix but changes the modeled dependence. The code does not estimate an optimal shrinkage intensity; compare results across plausible values. Shrinkage affects the Gaussian null correlations, not the marginal standard errors of the observed statistics.

Exact duplicate columns should be removed before shrinkage. For the paper's two-sided setting, exact sign reversals also represent redundant tests. The module does not automatically remove either; its nominal count is always the number of supplied columns.

## 5. Extension to one-sided tests

The paper studies $M=\max_i|Z_i|$. In many financial applications, the researcher instead selects the strategy with the highest positive performance. The relevant statistic is then

$$M^+=\max_i Z_i.$$

The matching count at threshold $t$ is

$$K_{\mathrm{eff}}^+(t)=\frac{\log P(M^+\leq t)}{\log\Phi(t)},$$

and the fixed-FWER count is

$$K_{\mathrm{eff},p}^+=\frac{\log(1-p)}{\log\Phi(q_{1-p}^+)}.$$

Both are implemented by passing `two_sided=False` to the relevant functions. This is an extension, not a theorem proved by Zwetzich. Negative correlations may produce one-sided effective counts above the nominal count: a strategy and its exact opposite provide two opportunities for positive performance, whereas they are one test in the two-sided setting. The paper's two-sided bounds, interior-minimum result and admissibility characterization must not be applied without further justification to one-sided tests.

For the 100-strategy equicorrelation example C:

| Family-wise error rate | Two-sided | One-sided |
|:---|---:|---:|
| 10% | 12.203 | 9.625 |
| 5% | 14.494 | 11.908 |
| 1% | 20.308 | 17.658 |

## 6. Computing the distribution of the maximum

### Gaussian simulation

A single simulation of the maximum can be reused for many thresholds and significance levels:

```python
import numpy as np
from effective_strategies import (
    gaussian_maxima,
    effective_count_at_level,
    effective_count_at_threshold,
    index_curve_floor,
    adjusted_pvalue,
)

corr = 0.8 * np.ones((100, 100)) + 0.2 * np.eye(100)
maxima = gaussian_maxima(corr, n_sim=200_000, two_sided=True)

count, critical = effective_count_at_level(maxima, fwer=0.05)
print("5% effective count and critical statistic:", count, critical)

count, fwer = effective_count_at_threshold(maxima, threshold=3.0)
print("Effective count and family-wise error rate at t=3:", count, fwer)

floor = index_curve_floor(maxima)
print("Numerical grid minimum:", floor["count"])
print("Threshold at grid minimum:", floor["threshold"])
print("Adjusted p-value for an absolute statistic of 3:",
      adjusted_pvalue(maxima, 3.0))
```

The module uses an eigendecomposition to generate correlated normal variables, including those with a positive semidefinite but singular correlation matrix. Tiny numerical null directions are discarded and marginal variances are renormalized. The nominal-count ceiling and the full admissible-range theorem in the paper assume positive definiteness after merging perfectly correlated tests; they do not automatically extend to an arbitrary singular matrix.

The simulation estimates the exact Moskvina–Schmidt definition, rather than implementing the fast pairwise approximation described in Moskvina and Schmidt (2008).

### Numerical integration for an equicorrelation model

When every pair of tests has the same correlation $0\leq\rho<1$, write

$$Z_i=\sqrt{\rho}W+\sqrt{1-\rho}\,\epsilon_i,$$

where $W,\epsilon_1,\ldots,\epsilon_K$ are independent standard normals. Conditional on $W=w$, the statistics are independent, so the two-sided maximum CDF is the one-dimensional integral

$$F_\Sigma(t)=\int_{-\infty}^{\infty}\phi(w)\left[\Phi\left(\frac{t-\sqrt{\rho}w}{\sqrt{1-\rho}}\right)-\Phi\left(\frac{-t-\sqrt{\rho}w}{\sqrt{1-\rho}}\right)\right]^K\,dw.$$

For one-sided tests, the conditional non-rejection probability inside the power is simply the first CDF term. Here $\phi$ denotes the standard normal density.

```python
from effective_strategies import equicorrelated_cdf, quadrature_summary

summary = quadrature_summary(
    lambda t: equicorrelated_cdf(t, 100, 0.8),
    fwers=(0.10, 0.05, 0.01),
)
print(summary)
```

This is especially useful for large equicorrelated families and for validating Monte Carlo results. `quadrature_summary` also accepts a user-supplied continuous maximum CDF. It searches over a finite probability interval and refines candidate minima; it is not a certified global optimizer.

## 7. Extension: matching the expected maximum

A tail-matching effective count is not necessarily appropriate when the objective is estimating the expected inflation of the best Sharpe ratio, as in the deflated Sharpe ratio literature.

Define $\mu_\Sigma=E[M^+]$, and define a mean-matching count $k$ by

$$E[\max_{1\leq i\leq k}X_i]=\mu_\Sigma,$$

where the $X_i$ are independent standard normals and fractional $k\geq1$ is interpreted through the CDF $\Phi(t)^k$. The independent expected maximum can be calculated exactly in the sense of numerical quadrature:

$$\mu(k)=\int_0^\infty[1-\Phi(x)^k] \, dx-\int_0^\infty\Phi(-x)^k \, dx.$$

`expected_max_count` estimates the correlated expected maximum from simulations and solves the matching equation by root finding. `independent_expected_max` computes the reference expectation. Both functions also support two-sided maxima.

The paper discusses asymptotic growth calibration using expected maxima in Section 5.5, but does not explicitly propose this exact mean-matching calculation. The latter is an additional feature of this implementation.

For one-sided equicorrelated statistics,

$$E[M^+]=\sqrt{1-\rho}\,E[\max_i\epsilon_i],$$

since the common factor has zero mean. For 100 tests with correlation 0.8, the implied independent count matching the expected maximum is about 4.659. By comparison, the one-sided counts matching a 5% and 1% FWER are 11.908 and 17.658, respectively.

These answers differ because the mean and the upper tail are different features of a distribution. In applications with heterogeneous Sharpe-ratio standard errors or nonzero benchmarks, the distribution of the actual selection statistic should be modeled rather than assuming that a single standardized-mean maximum represents it. The mean-matching calculation is not a complete implementation of the DSR.

## 8. Extension: synchronized circular block bootstrap

A Gaussian approximation to test statistics can be unreliable when return histories are short, heavy-tailed or serially dependent. A complementary approach estimates the distribution of the maximum directly from the historical returns.

The module provides a circular block bootstrap that:

1. Centers each strategy's return series to impose the zero-mean global null.
2. Resamples common blocks of dates across every strategy, preserving the contemporaneous cross-strategy dependence and approximately preserving serial dependence within blocks.
3. Standardizes each resampled mean using a fixed conditional bootstrap standard error for that strategy.
4. Records the largest standardized statistic (or largest absolute statistic for two-sided tests).

A partial final block maintains the original sample size. The bootstrap assumes that the returns can reasonably be treated as stationary over the historical period; it is not a remedy for structural breaks or severe nonstationarity.

```python
from effective_strategies import (
    circular_block_bootstrap_maxima,
    effective_count_at_level,
    adjusted_pvalue,
)

maxima, observed = circular_block_bootstrap_maxima(
    returns,
    block_length=20,
    n_sim=50_000,
    two_sided=False,
    seed=12345,
)

count, critical = effective_count_at_level(
    maxima, fwer=0.05, two_sided=False
)
print("Gaussian-equivalent count:", count)
print("Critical statistic:", critical)
print("Global adjusted p-value:", adjusted_pvalue(maxima, observed.max()))
```

For a two-sided bootstrap, pass `two_sided=True` to both functions and use `abs(observed).max()` when computing the global p-value.

Vary the block length to assess sensitivity. The appropriate length depends on holding periods, return autocorrelation and sample size. The bootstrap count matches a *Gaussian* independent-test reference; deviations of the marginal null distributions from Gaussianity can therefore affect the count. The directly bootstrapped adjusted p-value is often the more informative output.

## 9. Direct inference instead of an effective count

Once the distribution of the maximum is available, an effective count is not needed to compute a global-null p-value. If $m_{\mathrm{obs}}$ is the largest observed statistic in the relevant direction, then

$$p_{\mathrm{global}}=P_0(M\geq m_{\mathrm{obs}}).$$

Given $B$ simulated maxima $M_b$, the code estimates this probability by

$$\widehat p_{\mathrm{global}}=\frac{1+\sum_{b=1}^B\mathbf{1}_{\{M_b\geq m_{\mathrm{obs}}\}}}{B+1}.$$

The same maximum distribution can be used for single-step adjusted p-values for each strategy. For strong family-wise control under partial nulls, additional assumptions (such as subset pivotality) are needed; the implementation calibrates the global-null distribution and does not claim general finite-sample strong control.

The critical statistic and expected maximum are also directly available. Thus, for a fixed set of strategies and a credible null model, one can often avoid choosing a single scalar count entirely.

## 10. Function reference

| Function | Inputs and outputs |
|:---|:---|
| `effective_counts_from_returns` | Returns matrix and options; dictionary of Gaussian effective counts, critical values, correlation matrix, observed statistics, adjusted p-values and simulated maxima. |
| `test_statistic_correlation` | Returns matrix, HAC lags and optional shrinkage; returns `(correlation, observed_statistics)`. |
| `gaussian_maxima` | Correlation matrix; returns a vector of simulated null maxima. |
| `effective_count_at_level` | Maxima, FWER(s); returns `(count, critical_value)`. |
| `effective_count_at_threshold` | Maxima and threshold(s); returns `(count, estimated_fwer)` using Jeffreys-smoothed empirical probabilities. |
| `index_curve_floor` | Maxima and optional CDF-probability grid; returns a dictionary with the grid minimum, threshold, FWER and curve arrays. |
| `spectral_counts` | Correlation matrix; returns Li–Ji, Galwey, Cheverud–Nyholt and DSR average-correlation counts. |
| `independent_expected_max` | Possibly fractional independent count; returns its expected maximum by quadrature. |
| `expected_max_count` | Simulated maxima; returns the independent count matching their mean. |
| `adjusted_pvalue` | Simulated maxima and observed statistic(s); returns single-step adjusted p-values. Pass absolute statistics for two-sided tests. |
| `circular_block_bootstrap_maxima` | Returns matrix and bootstrap options; returns `(null_maxima, observed_statistics)`. |
| `equicorrelated_cdf` | Threshold, integer number of tests and nonnegative common correlation below one; returns the maximum CDF by quadrature. |
| `quadrature_summary` | Continuous maximum CDF; returns level readings and a numerical minimum. |

Use the same `two_sided` setting for simulation and all subsequent count calculations. Most functions default to two-sided tests; the expected-maximum functions default to one-sided tests. The high-level routine passes its sidedness consistently to the individual functions.

## 11. Evaluation of the paper and the implementation

### Strengths

The paper gives a precise statistical meaning to the effective number of tests, rather than relying exclusively on eigenvalue-based measures of redundancy. Its strongest practical contributions are the level-dependent characterization, the identification of the mildest admissible correction, and explicit counterexamples showing that some commonly used spectral measures do not satisfy intuitive multiple-testing requirements.

The results also distinguish between two different questions: how many dimensions are present in a correlation matrix, and how many independent opportunities there are for an extreme result. They need not have the same answer.

The implementation makes these distinctions operational with a small dependency footprint. It compares the paper's examples with numerical simulation, supports standard return matrices and arbitrary Gaussian correlation matrices, and adds one-sided, HAC and bootstrap methods relevant to financial applications.

### Limitations

- **Gaussian statistics:** The paper assumes joint Gaussianity under the global null. It does not require Gaussian raw returns, but the asymptotic approximation may be poor for short or dependent histories, or for very large strategy families.
- **One-sided selection:** The original theorems are for two-sided tests. The one-sided analog is useful but its theoretical properties differ. In particular, the `grid_floor` for one-sided tests is merely a descriptive grid minimum, not the paper's admissible lower bound.
- **Correlation estimation:** Plug-in correlations are noisy, particularly when there are many strategies relative to observations. HAC lag choice and shrinkage affect the results. The module does not propagate uncertainty in the estimated correlation matrix or automatically fit a factor model.
- **Singular matrices and duplicates:** Simulation supports singular matrices, but the paper's positive-definiteness assumptions matter for the attainable-range theorem. The code does not automatically merge redundant tests. The raw spectral estimates can change when duplicates are added.
- **Numerical accuracy:** The Monte Carlo grid minimum is not a certified global minimum, and searching over many noisy estimates can bias the estimated minimum downward. Finite simulation can also yield counts slightly outside theoretical bounds; the module does not clip them. A minimum at a grid boundary triggers a warning. For mean matching, if a simulated mean falls below the single-test benchmark, the count is returned as `NaN`.
- **Rare events and scale:** At a 0.1% FWER, one million simulations provide about 1,000 expected tail observations; fewer simulations can yield substantial relative error. Use more draws, independent seeds, or quadrature when feasible. The code warns when there are fewer than 100 expected or observed draws in a relevant tail. Dense matrix estimation, eigendecomposition and simulation can be costly for thousands of strategies.
- **Selection and data snooping:** The analysis treats the supplied family as given. It does not reconstruct unrecorded trials, parameter searches, alternative samples, repeated tuning or stopping decisions. Adaptive strategy development may require reproducing the entire research/selection procedure under the null or independent out-of-sample validation. A small p-value is not evidence of future profitability by itself.
- **Empirical validation:** The paper is primarily theoretical, and the module's included examples are analytical or synthetic, not a comprehensive empirical study of trading strategies. The code has basic demonstration checks, not an exhaustive test suite. The original fast Moskvina–Schmidt pairwise estimator is not implemented.

### Suggested use

| Objective | Method |
|:---|:---|
| Control the FWER at a specified level | Effective count matched to that level, or use the maximum's critical value directly. |
| Assess significance of the best positive-return strategy | One-sided Gaussian maximum with an appropriate covariance estimate; compare with block bootstrap. |
| Estimate expected selection inflation | Expected-maximum matching, or use the mean maximum directly. |
| Describe covariance redundancy | Galwey or other dimensionality measures, without treating them as calibrated error corrections. |
| Examine sensitivity to the choice of effective count | The index curve and, under the paper's assumptions, its minimum and the nominal count. |
| Benchmark computationally cheap alternatives | Compare Li–Ji, Galwey, Cheverud–Nyholt and the DSR interpolation. |

The central lesson is that the definition should follow the inferential objective. When possible, estimating the whole distribution of the relevant maximum is more informative than reducing the dependence structure to a single number.

## References

- Zwetzich, D. (2026). [An axiomatic characterization of the effective number of tests under Gaussian dependence](https://ssrn.com/abstract=7730618). October 2026 preprint.
- Moskvina, V., and Schmidt, K. M. (2008). On multiple-testing correction in genome-wide association studies. *Genetic Epidemiology*, 32(6), 567–573.
- Cheverud, J. M. (2001). [A simple correction for multiple comparisons in interval mapping genome scans](https://doi.org/10.1038/sj.hdy.6889010). *Heredity*, 87, 52–58.
- Nyholt, D. R. (2004). A simple correction for multiple testing for single-nucleotide polymorphisms in linkage disequilibrium with each other. *American Journal of Human Genetics*, 74, 765–769.
- Li, J., and Ji, L. (2005). Adjusting multiple testing in multilocus analyses using the eigenvalues of a correlation matrix. *Heredity*, 95, 221–227.
- Galwey, N. W. (2009). A new measure of the effective number of tests, a practical tool for comparing families of non-independent significance tests. *Genetic Epidemiology*, 33, 559–568.
- Salyakina, D., Seaman, S. R., Browning, B. L., Dudbridge, F., and Müller-Myhsok, B. (2005). Evaluation of Nyholt's procedure for multiple testing correction. *Human Heredity*, 60, 19–25.
- Bailey, D. H., and López de Prado, M. (2014). [The deflated Sharpe ratio: correcting for selection bias, backtest overfitting and non-normality](https://ssrn.com/abstract=2460551). *Journal of Portfolio Management*, 40(5), 94–107. See also [the working paper, Appendix 3](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf).
- Newey, W. K., and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.

For a convenient independent reference for the three eigenvalue-based formulas, see the [R package `poolr` documentation](https://ozancinar.github.io/poolr/reference/meff.html). The Python implementation here reports fractional counts rather than rounding them down.
