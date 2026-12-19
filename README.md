# PS-UIP: Propensity-Score-Calibrated Unit Information Prior

## 1. Repository Overview

This repository provides the reference Python and C implementation for **PS-UIP** (*A propensity-score-calibrated unit information prior for borrowing from multiple external control sources in randomized clinical trials*), a two-stage empirical Bayes framework for augmenting the control arm of a randomized controlled trial with patient-level data from multiple historical or external control sources.

PS-UIP separates covariate alignment from outcome-conflict attenuation before joint regression modeling:

1. **Stage 1 (Propensity-score covariate transport):** Study-membership propensity-score weighting aligns each external control source with the concurrent-control covariate distribution, summarizing retained design-stage information via the Kish effective sample size $m_k$ and empirical propensity-score overlap $r_k$.
2. **Stage 2 (Control-only conflict discounting):** Covariate-adjusted control summaries are compared at the concurrent-control covariate mean using both per-source ($T_k \to \rho_k$) and pooled ($T_g \to \rho_g$) discrepancy statistics, assigning $\rho_k^\star = \min(\rho_k, \rho_g)$. The concurrent treatment arm is excluded from both stages.
3. **Unit information prior assembly:** Each source contributes $M_k = m_k r_k \rho_k^\star$ calibrated information units to the centered control intercept $\beta_0$, bounded deterministically by $0 \le M = \sum_k M_k \le \sum_k n_k$.

The repository is organized as a compact, code-only three-script layout:

```text
PS-UIP/
├── methods.py              # Self-contained scikit-learn-style estimators + C/Python blocked Gibbs backend
├── run_studies.py          # Unified CLI for simulations, sweeps, sensitivity analyses, and ACTG175
├── build_paper_assets.py   # Generates publication-grade LaTeX tables and PDF/PNG figures from saved CSVs
├── csrc/
│   ├── sampler.c           # C11 blocked Gibbs and Polya-Gamma sampler
│   └── build.sh            # Shared-library build script (-O3 -Wall)
├── requirements.txt        # Minimal Python dependencies
├── LICENSE                 # MIT License
└── README.md
```

Manuscript source files and local simulation outputs (`results/`, `runs/`, `paper/`) are excluded from version control and generated locally when running the scripts below.

## 2. Quick Start: Calling PS-UIP in a New Study

`methods.py` is fully self-contained and can be copied directly into an external project. Both PS-UIP and all study-specific benchmark comparators implement a scikit-learn-compatible estimator interface (`BaseEstimator` with `.fit()`):

```python
import numpy as np
from methods import PSUIPEstimator

rng = np.random.default_rng(42)

# Current two-arm trial: n_T = 100 treated, n_C = 100 controls, p = 6 covariates
X_cur = rng.normal(size=(200, 6))
Z_cur = np.r_[np.ones(100), np.zeros(100)]
beta = np.array([0.5, 0.4, 0.3, 0.2, 0.2, 0.1])
Y_cur = 0.4 * Z_cur + X_cur @ beta + rng.normal(size=200)

# Two external control sources (each with covariates X and control outcomes Y)
historical_sources = [
    {"X": rng.normal(loc=0.2, size=(120, 6)), "Y": None},
    {"X": rng.normal(loc=0.5, size=(120, 6)), "Y": None},
]
historical_sources[0]["Y"] = historical_sources[0]["X"] @ beta + rng.normal(size=120)
historical_sources[1]["Y"] = -0.6 + historical_sources[1]["X"] @ beta + rng.normal(size=120)

est = PSUIPEstimator(outcome="continuous", rho_c=1.0, draws=600, tune=300, random_state=7)
est.fit(X_cur, Z_cur, Y_cur, historical_sources=historical_sources)

print(f"Posterior mean theta: {est.theta_mean_:.3f}, 95% CrI: {est.ci_}")
print(f"Pr(theta > 0 | data): {est.prob_superiority_:.3f}, Borrowed units M: {est.M_:.1f}")
```

`PSUIPEstimator` defaults to `backend="auto"`, using the compiled C11 sampler when available and falling back automatically to the Numba/Python blocked Gibbs sampler otherwise. To compile the optional C extension:

```bash
bash csrc/build.sh
```

## 3. Reproducing All Simulations, Applications, and Figures Locally

Install the required Python packages (Python 3.10+):

```bash
pip install -r requirements.txt
```

Verify algebraic invariants, estimator APIs, and C-versus-Python sampler parity:

```bash
python methods.py --verify
```

Run a fast end-to-end smoke check (under 15 seconds):

```bash
python run_studies.py --quick --out-dir results
```

Reproduce the full Monte Carlo grids, conflict-magnitude sweep, component comparison, smaller concurrent-control design point, discount sensitivity study, and ACTG175 constructed borrowing illustration:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python run_studies.py --all --out-dir results
```

Generate all publication-grade LaTeX tables and vector PDF/300-DPI PNG figures locally from the saved CSV outputs:

```bash
python build_paper_assets.py --outputs-dir results --app-dir results --out-dir paper_assets
```

Individual study blocks can also be run selectively via `--primary`, `--second-cell`, `--ablation`, `--sweep`, `--sensitivity`, and `--application` in `run_studies.py`.

## 4. Contact, Citation, and License

**Authors:** Hengtao Zhang, Yuanke Qu, and Xiaoya Xu (`xuxiaoya@szpu.edu.cn`).

If you use this software in your research, please cite:

```bibtex
@article{zhang2026psuip,
  author  = {Zhang, Hengtao and Qu, Yuanke and Xu, Xiaoya},
  title   = {A propensity-score-calibrated unit information prior for borrowing from multiple external control sources in randomized clinical trials},
  journal = {Contemporary Clinical Trials},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

This project is released under the [MIT License](LICENSE).
