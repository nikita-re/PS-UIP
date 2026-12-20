# Partition-averaged Bayesian rPS-UIP

rPS-UIP estimates a treatment effect in a randomized trial with external controls. The effect is a mean difference for continuous outcomes and a log odds ratio for binary outcomes.

## Two parts

1. **Transport.** For each historical source, a study-membership propensity score restricts observations to the current controls' support. Stable balancing weights (SBW) minimize weight dispersion while matching means and nonredundant marginal second moments. The estimator excludes sources that fail balance, support, effective sample size or regression checks. Each retained source contributes a control intercept estimate, its variance and a Kish effective size $m_k$.
2. **Bayesian borrowing (M3).** The prior assigns equal mass to each possible cluster count and divides that mass equally among partitions with that count. The model updates these weights using the Gaussian marginal likelihood. Conditional on borrowing, it selects a block uniformly within each partition and averages over partitions. The prior probability of borrowing is $w=\sqrt{\lambda n_C}/(\sqrt{\lambda n_C}+\sqrt{M_{\max}})$, where $M_{\max}=\sum_k m_k$ and $\lambda=1$ by default. The empty subset has probability $1-w$. The reference normal has mean zero and SD 1 for continuous or 2 for binary outcomes. With no eligible sources the sampler uses the NB intercept prior.

For continuous outcomes, collapsed Gibbs sampling uses a Schur complement to integrate out treatment and covariate coefficients before sampling the subset and intercept. A random-walk Metropolis step updates the log residual scale.

For binary outcomes, independent Metropolis-Hastings (IMH) uses a mixture of Laplace-based Student-$t$ proposals. The acceptance ratio uses the exact logistic posterior summed over subsets and the full proposal density. Posterior subset probabilities give the expected units borrowed from each source. Exact partition enumeration is intended for small numbers of sources.

## Estimators

| Label | Registry key | Method |
|---|---|---|
| NB | no_borrowing | Current trial alone |
| Pool | pooling | Pool all controls |
| UIP | standard_uip | Full borrowing from raw summaries |
| PS-PP | ps_power_prior | Fixed-budget power prior |
| PS-AM | ps_sam | Matched adaptive mixture |
| NoPS-UIP | no_ps | Raw summaries with partition averaging |
| rPS-UIP-EB | rps_uip_ebal | Strict entropy balance with partition averaging |
| rPS-UIP-Flat | rps_uip_nopart | SBW with an all-or-none link |
| rPS-UIP | rps_uip | SBW with partition averaging |

```python
from methods import RPSUIPEstimator

# X is an n by p matrix, Z is 0 for controls and 1 for treatment.
model = RPSUIPEstimator(outcome="continuous", lam=1.0, random_state=7)
model.fit(X, Z, Y, [(X1, Y1), (X2, Y2)])
print(model.theta_mean_, model.ci_, model.M_k_, model.prob_any_borrow_)
```

The estimator uses C11 when available for up to six covariates and falls back to Numba in automatic mode. Production studies require C11. Production fits start with two chains, each with 1,000 warm-up and 1,000 retained draws. The sampler doubles both lengths with deterministic new seeds if rank R-hat exceeds 1.01 or bulk or tail ESS falls below 400. The four-chain audit starts at 2,000 warm-up and 4,000 retained draws per chain.

## Reproduction

Run these PowerShell commands from the repository root. Adjust the interpreter path for your installation. On Unix, build the shared library with `sh csrc/build.sh`. Table checks require pdfLaTeX and elsarticle.

```powershell
$py = 'C:\Users\bobzh\anaconda3\python.exe'
& $py -m pip install -r requirements.txt
gcc -O3 -std=c11 -Wall -Wextra -shared csrc/sampler.c -o csrc/_csampler.dll -lm
& $py -B methods.py --verify
& $py -B run_studies.py --all --quick --reps 20 --jobs 1 --out-dir runs/smoke
& $py -B build_paper_assets.py --results-dir runs/smoke --out-dir runs/smoke/assets
```

Run `& $py -B run_studies.py --separation-audit --quick --reps 20 --out-dir runs/smoke` to check accepted binary R1, R2 and S2 sources for complete separation. The audit uses the requested replicate count even in quick mode. It reuses primary seeds and compares decisions before and after excluding separated sources. It writes `psuipc_separation_audit.csv` and `psuipc_separation_affected.csv`. Production runs use C. Quick audits use Python if C is unavailable. `--all` includes this audit.

Outside the separation audit, the smoke run uses one replicate per scenario and effect, two calibration replicates per regime and two ACTG175 splits. It audits the available boundary cases. Use `--data-path` to supply ACTG175.txt locally. Otherwise the driver looks for a local copy and downloads missing data from the CRAN speff2trial mirror.

For production, run `run_studies.py --all --reps 1000` and then `build_paper_assets.py` with the same interpreter. The driver writes CSVs to `results/`. In raw study files, `u0`, `u1` and `u2` give expected units in source order. The S4 outlier is `u2`. The builder writes four figures, grayscale previews and eight LaTeX tables to `paper_assets/`.
