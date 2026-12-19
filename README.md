# PS-UIP / rPS-UIP: Robust Propensity-Score-Calibrated Unit Information Prior

## 1. Repository Overview

This repository provides the reference Python and C11 implementation for **PS-UIP** and its heavy-tailed Student-$t$ extension **rPS-UIP** (*A robust propensity-score-calibrated unit information prior for borrowing from multiple external control sources in randomized clinical trials*), a three-stage empirical Bayes framework for augmenting the control arm of a randomized controlled trial with patient-level external controls.

1. **Stage 1 (Moment-calibrated covariate transport and sandwich summary):** Study-membership propensity-score screening defines common covariate support, ridge-stabilized entropy balancing aligns first and marginal second covariate moments within numerical tolerance (falling back sequentially to first-moment balance and winsorized membership-odds weights when needed), and fixed-weight HC3 (continuous) or weakly $L_2$-penalized logistic (binary) sandwich estimation quantifies transported intercept uncertainty.
2. **Stage 2 (Conflict-screened two-resolution discounting):** Control-only summaries are compared at the concurrent-control covariate mean via source-specific ($T_k \to \rho_k$) and conflict-screened pooled ($T_g \to \rho_g$) discrepancies using a fixed-weight plug-in working pooled variance, assigning $\rho_k^\star = \min(\rho_k, \rho_g)$.
3. **Stage 3 (Precision-capped and heavy-tailed unit prior):** Working borrowed precision is capped at a prespecified multiple $\gamma$ of concurrent-control precision ($P_H \le \gamma \hat s_0^{-2}$), and rPS-UIP places a Student-$t_3$ scale-mixture prior on the centered control intercept $\beta_0$. The concurrent treatment arm enters only in the final joint likelihood.

The repository uses a compact, code-only three-script layout:

```text
PS-UIP/
├── methods.py              # Self-contained scikit-learn-style estimators (rPS-UIP, PS-UIP, benchmarks) + C11/Numba Gibbs backend
├── run_studies.py          # Unified CLI for simulations, sweeps, sensitivity, MCMC audit, size calibration, and ACTG175
├── build_paper_assets.py   # Generates publication-grade LaTeX tables and vector PDF/PNG figures from saved CSVs
├── csrc/
│   ├── sampler.c           # C11 blocked Gibbs, Polya-Gamma, and Student-t scale-mixture sampler
│   └── build.sh            # Shared-library build script (-O3 -Wall)
├── requirements.txt        # Python package dependencies
├── LICENSE                 # MIT License
└── README.md
```

Manuscript source files, compiled binaries, and generated simulation outputs (`results/`, `data/`, `paper_assets/`) are excluded from version control and generated locally when running the commands below.

## 2. Quick Start: Calling rPS-UIP in a New Study

`methods.py` is self-contained and implements scikit-learn-compatible estimators (`BaseEstimator` with `.fit()`), including `RPSUIPEstimator` (recommended Student-$t_3$ default) and `PSUIPEstimator` (Gaussian):

```python
import numpy as np
from methods import RPSUIPEstimator

rng = np.random.default_rng(42)

# Current two-arm trial: n_T = 100 treated, n_C = 100 controls, p = 6 covariates
X_cur = rng.normal(size=(200, 6))
Z_cur = np.r_[np.ones(100), np.zeros(100)]
beta = np.array([0.5, 0.4, 0.3, 0.2, 0.2, 0.1])
Y_cur = 0.4 * Z_cur + X_cur @ beta + rng.normal(size=200)

# External control sources (one compatible, one negatively drifted)
historical_sources = [
    {"X": rng.normal(loc=0.2, size=(120, 6)), "Y": None},
    {"X": rng.normal(loc=0.5, size=(120, 6)), "Y": None},
]
historical_sources[0]["Y"] = historical_sources[0]["X"] @ beta + rng.normal(size=120)
historical_sources[1]["Y"] = -0.6 + historical_sources[1]["X"] @ beta + rng.normal(size=120)

est = RPSUIPEstimator(outcome="continuous", rho_c=1.0, cap_ratio=1.5, prior_df=3.0,
                      draws=600, tune=300, chains=2, random_state=7)
est.fit(X_cur, Z_cur, Y_cur, historical_sources=historical_sources)

print(f"Posterior mean theta: {est.theta_mean_:.3f}, 95% CrI: {est.ci_}")
print(f"Pr(theta > 0 | data): {est.prob_superiority_:.3f}, M: {est.M_:.1f}, R-hat: {est.rhat_:.4f}")
```

For standalone calls to `RPSUIPEstimator` and `PSUIPEstimator`, `backend="auto"` uses the compiled C11 shared library when present in `csrc/` (or pointed to by `PSUIP_CSAMPLER_LIB`) and falls back automatically to the Numba/Python blocked Gibbs sampler otherwise.

## 3. Reproducing All Simulations, Applications, and Figures Locally

### Prerequisites

1. **Python 3.10+** with packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

2. **C11 compiler (`gcc` or `clang`)** to build the shared sampler library, which is **required** for `methods.py --verify` (C11-versus-Numba parity checks) and `run_studies.py`:

```bash
bash csrc/build.sh
```

3. **LaTeX distribution (TeX Live or MiKTeX with `pdflatex`, `elsarticle`, `tikz`, `standalone`, and `booktabs`)** plus `pymupdf` (included in `requirements.txt`) if regenerating the vector architecture schematic (`fig_architecture.pdf`) via `build_paper_assets.py`.
4. **ACTG175 dataset (`data/ACTG175.txt`):** Obtain the publicly available de-identified `ACTG175` table from the CRAN R package `speff2trial` (version `>= 1.0.5`, `write.table(speff2trial::ACTG175, "data/ACTG175.txt", row.names = FALSE)`) before running the `--application` or `--all` study modes.

### Verification and Full Reproduction

Verify algebraic invariants, estimator APIs, multi-chain diagnostics, binary numerical guards, and C11-versus-Numba parity:

```bash
python methods.py --verify
```

Run a lightweight primary-study smoke check (reduced Monte Carlo replicates, primary simulation grid only):

```bash
python run_studies.py --quick --out-dir results
```

Reproduce the full $R = 1000$ simulation grids, drift sweep, sensitivity study, four-chain MCMC convergence audit, independent-null size calibration, and continuous/binary ACTG175 illustrations:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python run_studies.py --all --out-dir results --data-path data/ACTG175.txt
```

Generate all publication-grade LaTeX tables and vector PDF/300-DPI PNG figures locally from the saved CSV outputs:

```bash
python build_paper_assets.py --outputs-dir results --app-dir results --out-dir paper_assets
```

## 4. Contact, Citation, and License

**Authors:** Hengtao Zhang, Yuanke Qu, and Xiaoya Xu (`xuxiaoya@szpu.edu.cn`).

If you use this software in your research, please cite:

```bibtex
@article{zhang2026rpsuip,
  author  = {Zhang, Hengtao and Qu, Yuanke and Xu, Xiaoya},
  title   = {A robust propensity-score-calibrated unit information prior for borrowing from multiple external control sources in randomized clinical trials},
  journal = {Contemporary Clinical Trials},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

This project is released under the [MIT License](LICENSE).
