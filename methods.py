"""Two-stage propensity-score unit information priors for external controls.

Examples
--------
>>> from methods import PSUIPEstimator
>>> model = PSUIPEstimator(random_state=7)
>>> model.fit(X, Z, Y, [(X_history, Y_history)])
>>> print(model.theta_mean_, model.ci_, model.M_)
"""

import argparse
import ctypes
import math
import warnings
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import statsmodels.api as sm
from numba import njit
from scipy.special import expit

try:
    from sklearn.base import BaseEstimator
    from sklearn.linear_model import LogisticRegression
except ImportError:
    LogisticRegression = None

    class BaseEstimator:
        def get_params(self, deep=True):
            return {k: v for k, v in vars(self).items() if not k.endswith("_")}

        def set_params(self, **params):
            if params.keys() - self.get_params().keys():
                raise ValueError("Unknown estimator parameter")
            vars(self).update(params)
            return self


DECISION_CUT = 0.95
PS_CLIP = (0.01, 0.99)
MIN_RETAINED, MIN_ESS, N_BINS, WINSOR = 10, 5.0, 20, 99.0


def _membership(X, y):
    if LogisticRegression is not None:
        return (
            LogisticRegression(max_iter=1000, solver="lbfgs")
            .fit(X, y)
            .predict_proba(X)[:, 1]
        )
    # Unit L2 penalty, unpenalized intercept, as for sklearn C=1.
    from scipy.optimize import minimize

    D = np.column_stack((np.ones(len(y)), X))

    def loss(b):
        z = D @ b
        return (np.logaddexp(0, z).sum() - y @ z + 0.5 * b[1:] @ b[1:]) / len(y), (
            D.T @ (expit(z) - y) + np.r_[0.0, b[1:]]
        ) / len(y)

    result = minimize(
        loss,
        np.zeros(D.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(gtol=1e-4, maxiter=1000, ftol=64 * np.finfo(float).eps),
    )
    return expit(D @ result.x)


def kish_ess(omega) -> float:
    omega = np.asarray(omega, float)
    s2 = np.sum(omega**2)
    return float(omega.sum() ** 2 / s2) if s2 > 0 else 0.0


def membership_overlap(e_cur, e_hist, omega) -> float:
    """Overlap coefficient of the membership-PS densities (current controls vs
    omega-weighted historical controls)."""
    e_cur, e_hist, omega = (
        np.asarray(e_cur),
        np.asarray(e_hist),
        np.asarray(omega, float),
    )
    pooled = np.concatenate([e_cur, e_hist])
    edges = np.unique(np.quantile(pooled, np.linspace(0, 1, N_BINS + 1)))
    if edges.size < 2:
        return 0.0
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    pc, _ = np.histogram(e_cur, bins=edges)
    ph, _ = np.histogram(e_hist, bins=edges, weights=omega)
    pc, ph = pc.astype(float), ph.astype(float)
    if pc.sum() <= 0 or ph.sum() <= 0:
        return 0.0
    pc /= pc.sum()
    ph /= ph.sum()
    return float(min(1.0, max(0.0, np.sum(np.minimum(pc, ph)))))


def control_summary(outcome, X_cur_C, X_hist, Y_hist) -> Optional[Dict]:
    """Membership PS + stabilized IPTW -> PS-balanced control summary for one
    historical source. Returns {muC, SE, m, r} or None if unusable."""
    X_cur_C = np.asarray(X_cur_C)
    X_hist = np.asarray(X_hist)
    Y_hist = np.asarray(Y_hist)
    n_cur = X_cur_C.shape[0]
    Xp = np.vstack([X_cur_C, X_hist])
    G = np.concatenate([np.ones(n_cur), np.zeros(X_hist.shape[0])]).astype(int)
    try:
        e = np.clip(_membership(Xp, G), PS_CLIP[0], PS_CLIP[1])
    except Exception:
        return None
    e_cur, e_hist = e[:n_cur], e[n_cur:]

    # Common support: keep historical controls within the current-control PS range.
    L, U = e_cur.min(), e_cur.max()
    mask = (e_hist >= L) & (e_hist <= U)
    if mask.sum() < MIN_RETAINED:
        return None
    e_h = e_hist[mask]
    Y_h = Y_hist[mask]
    X_h = X_hist[mask]

    # Transport historical controls to the current covariate distribution:
    # weight by the odds of being a current control. Stabilize + winsorize.
    omega = e_h / (1.0 - e_h)
    omega = np.minimum(omega, np.percentile(omega, WINSOR))
    omega *= len(omega) / omega.sum()  # mean weight 1

    m = min(kish_ess(omega), int(mask.sum()))
    if m < MIN_ESS:
        return None

    # PS-weighted, covariate-adjusted control summary. Covariates are centered at
    # the current control mean, so the intercept is the control outcome at the
    # current covariate centroid -- exactly the parameter the analysis-stage model
    # places the unit information prior on (continuous: marginal control mean;
    # binary: conditional-at-mean log-odds). The IPTW weights make the summary
    # doubly robust to the historical outcome model: covariate adjustment removes
    # shift when the model is correct, transport removes it when the model is not.
    Xd = np.column_stack([np.ones(len(Y_h)), X_h - X_cur_C.mean(0)])
    try:
        if outcome == "continuous":
            res = sm.WLS(Y_h, Xd, weights=omega).fit()
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = sm.GLM(
                    Y_h, Xd, family=sm.families.Binomial(), freq_weights=omega
                ).fit()
        muC, SE = float(res.params[0]), float(res.bse[0])
    except Exception:
        return None
    if not (np.isfinite(muC) and np.isfinite(SE) and SE > 0):
        return None

    r = membership_overlap(e_cur, e_h, omega)
    return {"muC": muC, "SE": SE, "m": float(m), "r": float(r)}


def current_control_summary(outcome, X_cur_C, Y_cur_C) -> Optional[Dict]:
    """Covariate-adjusted intercept of the CURRENT control arm at its own centroid:
    the reference (muC_cur, SE_cur) that the prior-data-conflict discount compares
    each historical source against. Covariates are centered at the current control
    mean, so the intercept is the current control outcome at exactly the centroid
    that control_summary() centers the historical summaries on, making the
    discrepancy a like-for-like control-mean comparison. Uses control data only, so
    the treatment effect theta is never involved. Returns {muC, SE} or None."""
    X = np.asarray(X_cur_C)
    Y = np.asarray(Y_cur_C)
    n = len(Y)
    Xd = np.column_stack([np.ones(n), X - X.mean(0)])
    try:
        if outcome == "continuous":
            res = sm.OLS(Y, Xd).fit()
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = sm.GLM(Y, Xd, family=sm.families.Binomial()).fit()
        muC, SE = float(res.params[0]), float(res.bse[0])
    except Exception:
        return None
    if not (np.isfinite(muC) and np.isfinite(SE) and SE > 0):
        return None
    return {"muC": muC, "SE": SE}


def conflict_discount(muC_k, SE_k, muC_cur, SE_cur, c, shape="exp") -> float:
    """Single-prior prior-data-conflict discount rho_k in (0, 1] for source k.

        T_k = (muC_k - muC_cur)^2 / (SE_k^2 + SE_cur^2)
        rho_k = min(1, exp(c - T_k)) = exp(-max(0, T_k - c))

    T_k is the standardized current-vs-historical CONTROL-mean discrepancy
    (chi-square_1 under exchangeability, E[T_k] = 1). The discount borrows fully
    (rho_k = 1) until T_k exceeds the threshold c = one chi-square unit, then decays
    EXPONENTIALLY in the excess conflict T_k - c. The exponential shape matches the
    steep, Bayes-factor-style discounting of self-adapting mixture and elastic priors
    (Yang et al. 2023; Jiang et al. 2023): below one unit it is identical to no
    discount, so exchangeable-case power is untouched, but beyond one unit it falls
    far faster than a c / T_k rule, which is what lets it catch the moderate,
    information-poor outcome drift (binary endpoints, small control arms) that a
    gentle rule leaves near full borrow. It stays parameter-free (threshold at the
    chi-square unit c = 1), capped at 1 (Pareto-safe: M_k = m_k r_k rho_k <= n_k),
    and is a deterministic scale on the borrowed unit count, NOT a mixture
    component."""
    v = SE_k * SE_k + SE_cur * SE_cur
    if not (np.isfinite(v) and v > 0):
        return 1.0
    T = (muC_k - muC_cur) ** 2 / v
    if not np.isfinite(T) or T <= c:
        return 1.0
    # shape="exp": the default exponential (Bayes-factor-style) decay exp(c - T);
    # shape="invT": a gentler 1/T decay c / T, both equal to 1 at T = c and decreasing
    # in T. The alternative is used only by the sensitivity analysis.
    if shape == "invT":
        return float(c / T)
    return float(np.exp(c - T))


def raw_control_summary(outcome, X_cur_C, X_hist, Y_hist) -> Optional[Dict]:
    """No-PS ablation: covariate-adjusted but UNWEIGHTED historical-control
    summary, with no transport, no trimming, m = n_k and r = 1. It shares the
    centered covariate adjustment of control_summary so the only difference from
    PS-UIP is the propensity-score stage, which isolates the value of the PS."""
    X_cur_C = np.asarray(X_cur_C)
    Xh = np.asarray(X_hist)
    Y = np.asarray(Y_hist)
    n = len(Y)
    Xd = np.column_stack([np.ones(n), Xh - X_cur_C.mean(0)])
    try:
        if outcome == "continuous":
            res = sm.WLS(Y, Xd, weights=np.ones(n)).fit()
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = sm.GLM(Y, Xd, family=sm.families.Binomial()).fit()
        muC, SE = float(res.params[0]), float(res.bse[0])
    except Exception:
        return None
    if not (np.isfinite(muC) and np.isfinite(SE) and SE > 0):
        return None
    return {"muC": muC, "SE": SE, "m": float(n), "r": 1.0}


def _uip_prior(summaries, units):
    """Unit information prior on beta0 (Zhang & Yin 2023; Jin & Yin 2021). Given valid
    per-source summaries [{muC,SE,m,...}] and the effective borrowed unit counts
    ``units``, return (mu_prior, prec_prior, M_det, w). Each source contributes
    units_k * I_{U,k} = units_k / (m_k SE_k^2) to the prior precision, where
    I_{U,k} = 1/(m_k SE_k^2) is the Fisher information of ONE source-k observation;
    mu_prior is the precision-weighted mean of the source control means and
    M_det = sum_k units_k is the borrowed effective sample size, the UIP parameter."""
    contrib = np.array(
        [u / (s["m"] * s["SE"] ** 2) for u, s in zip(units, summaries)], float
    )
    prec = float(contrib.sum())
    if not np.isfinite(prec) or prec <= 0:
        return 0.0, 0.0, 0.0, np.zeros(len(summaries))
    muC = np.array([s["muC"] for s in summaries], float)
    mu = float(np.sum(contrib * muC) / prec)
    return mu, prec, float(np.sum(units)), contrib / prec


def _aggregate_discount(summaries, base_units, ref, c=None, shape="exp"):
    """Aggregate prior-data-conflict factor rho_g for the OVERLAP-WEIGHTED COMBINED
    control summary. A drift shared across sources can leave each per-source
    discrepancy T_k below one chi-square unit (so rho_k = 1) yet move the combined
    borrowed mean well away from the current control, because the combined summary
    has a much smaller standard error (it pools the sources). Forming the combined
    (mu_pool, SE_pool) from the inverse-variance, overlap-weighted sources and
    applying the same exponential discount as conflict_discount() catches that common
    drift. The per-source factor catches a single deviant source; the aggregate
    factor catches a coordinated one; the borrowing uses whichever is stronger."""
    if ref is None:
        return 1.0
    c = 1.0 if c is None else c
    idx = [i for i, s in enumerate(summaries) if s is not None and base_units[i] > 0]
    if not idx:
        return 1.0
    mu_pool, prec_pool, _, _ = _uip_prior(
        [summaries[i] for i in idx], [base_units[i] for i in idx]
    )
    se_pool2 = 1.0 / max(prec_pool, 1e-12)
    T = (mu_pool - ref["muC"]) ** 2 / (se_pool2 + ref["SE"] ** 2)
    if not np.isfinite(T) or T <= c:
        return 1.0
    return float(c / T) if shape == "invT" else float(math.exp(c - T))


def _mixture_theta(mI, sI, mV, sV, W):
    """Summarize the two-component Gaussian mixture posterior of theta,
    W * N(mI, sI^2) + (1 - W) * N(mV, sV^2): posterior mean, sd, central 95% interval
    (by bisection on the mixture CDF), superiority probability Pr(theta > 0), and the
    one-sided decision. The theta posterior of each fixed-prior fit is approximately
    Gaussian, so the mixture-prior posterior is the corresponding Gaussian mixture."""

    def Phi(z):
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    prob = W * Phi(mI / sI) + (1.0 - W) * Phi(mV / sV)
    mean = W * mI + (1.0 - W) * mV
    var = W * (sI**2 + mI**2) + (1.0 - W) * (sV**2 + mV**2) - mean**2
    sd = math.sqrt(max(var, 1e-12))

    def F(t):
        return W * Phi((t - mI) / sI) + (1.0 - W) * Phi((t - mV) / sV)

    def quant(p):
        lo = min(mI - 8 * sI, mV - 8 * sV)
        hi = max(mI + 8 * sI, mV + 8 * sV)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if F(mid) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    return {
        "theta_mean": mean,
        "theta_sd": sd,
        "ci_lo": quant(0.025),
        "ci_hi": quant(0.975),
        "prob_sup": prob,
        "decision": int(prob > DECISION_CUT),
        "rhat": np.nan,
    }


PI = math.pi
TRUNC = 0.64


# --------------------------------------------------------------------------- #
# Polya-Gamma PG(1, z) sampler (Polson, Scott & Windle 2013, Devroye method).
# --------------------------------------------------------------------------- #
@njit(cache=True, fastmath=True)
def _log_phi(x):
    # log standard-normal CDF via erfc, numerically fine over the used range.
    return math.log(0.5 * math.erfc(-x / math.sqrt(2.0)))


@njit(cache=True, fastmath=True)
def _mass_texpon(z):
    t = TRUNC
    fz = 0.125 * PI * PI + 0.5 * z * z
    b = math.sqrt(1.0 / t) * (t * z - 1.0)
    a = -math.sqrt(1.0 / t) * (t * z + 1.0)
    x0 = math.log(fz) + fz * t
    xb = x0 - z + _log_phi(b)
    xa = x0 + z + _log_phi(a)
    qdivp = 4.0 / PI * (math.exp(xb) + math.exp(xa))
    return 1.0 / (1.0 + qdivp)


@njit(cache=True, fastmath=True)
def _a_coef(n, x):
    k = (n + 0.5) * PI
    if x > TRUNC:
        return k * math.exp(-0.5 * k * k * x)
    elif x > 0.0:
        return k * (2.0 / (PI * x)) ** 1.5 * math.exp(-2.0 * (n + 0.5) ** 2 / x)
    return 0.0


@njit(cache=True, fastmath=True)
def _rtigauss(z):
    # Truncated (on (0, TRUNC)) inverse-Gaussian, mean 1/z, shape 1.
    z = abs(z)
    t = TRUNC
    x = t + 1.0
    if (1.0 / z) > t:
        alpha = 0.0
        while np.random.random() > alpha:
            e1 = np.random.exponential()
            e2 = np.random.exponential()
            while e1 * e1 > 2.0 * e2 / t:
                e1 = np.random.exponential()
                e2 = np.random.exponential()
            x = t / ((1.0 + t * e1) * (1.0 + t * e1))
            alpha = math.exp(-0.5 * z * z * x)
    else:
        mu = 1.0 / z
        while x > t:
            y = np.random.normal()
            y = y * y
            half_mu = 0.5 * mu
            mu_y = mu * y
            x = mu + half_mu * mu_y - half_mu * math.sqrt(4.0 * mu_y + mu_y * mu_y)
            if np.random.random() > mu / (mu + x):
                x = mu * mu / x
    return x


@njit(cache=True, fastmath=True)
def _pg1(zin):
    # One draw X ~ PG(1, zin).
    z = abs(zin) * 0.5
    fz = 0.125 * PI * PI + 0.5 * z * z
    while True:
        if np.random.random() < _mass_texpon(z):
            x = TRUNC + np.random.exponential() / fz
        else:
            x = _rtigauss(z)
        s = _a_coef(0, x)
        y = np.random.random() * s
        n = 0
        while True:
            n += 1
            if n % 2 == 1:
                s -= _a_coef(n, x)
                if y <= s:
                    return 0.25 * x
            else:
                s += _a_coef(n, x)
                if y > s:
                    break


# --------------------------------------------------------------------------- #
# Gibbs core.
# --------------------------------------------------------------------------- #
@njit(cache=True, fastmath=True)
def _gibbs(
    D,
    y,
    is_binary,
    has_uip,
    K,
    muC,
    I_U,
    gamma,
    M_lo,
    M_hi,
    beta0_mean0,
    beta0_prec0,
    weak_theta_var,
    b_var,
    n_draws,
    n_tune,
    seed,
):
    np.random.seed(seed)
    n = D.shape[0]
    q = D.shape[1]

    DtD = D.T @ D
    Dty = D.T @ y
    kappa = y - 0.5  # binary working response

    # Diagonal prior precisions for theta and b (index 0 = beta0, set per iter).
    P0 = np.empty(q)
    P0[0] = 0.0
    P0[1] = 1.0 / weak_theta_var
    for j in range(2, q):
        P0[j] = 1.0 / b_var
    m0 = np.zeros(q)

    # Initialise phi by ridge-regularised least squares on the working response.
    yw = kappa if is_binary else y
    A0 = DtD.copy()
    for j in range(q):
        A0[j, j] += 1.0
    phi = np.linalg.solve(A0, D.T @ yw)
    resid = y - D @ phi
    sigma = max(np.sqrt(np.sum(resid * resid) / max(n - q, 1)), 1e-2)

    w = np.empty(K)
    gsum = 0.0
    for k in range(K):
        gsum += gamma[k]
    for k in range(K):
        w[k] = gamma[k] / gsum
    M = min(M_hi, max(M_lo, 0.5 * (M_lo + M_hi)))

    # Adaptive RW step sizes. NSWEEP inner Metropolis sweeps per outer draw for
    # the cheap (w, M) scalars so they mix as well as NUTS.
    NSWEEP = 8
    step_sig = 0.2
    step_M = 0.5
    conc_w = 200.0
    acc_sig = 0.0
    acc_M = 0.0
    acc_w = 0.0
    tot = 0.0

    theta_out = np.empty(n_draws)
    M_out = np.empty(n_draws)
    w_out = np.zeros(K)
    omega = np.empty(n)

    total = n_tune + n_draws
    for it in range(total):
        # ---- beta0 prior from (w, M) ----
        if has_uip:
            sW = 0.0
            muW = 0.0
            for k in range(K):
                sW += w[k] * I_U[k]
                muW += w[k] * muC[k]
            P0[0] = M * sW
            m0[0] = muW
        else:
            P0[0] = beta0_prec0
            m0[0] = beta0_mean0

        # ---- phi update (Gaussian block) ----
        if is_binary:
            eta = D @ phi
            for i in range(n):
                # Clamp the linear predictor before the PG draw and floor omega.
                # |eta| > 30 is an already-saturated logit; without this guard a
                # stray large draw makes omega ~ 0, Lam near-singular, and the
                # Gaussian phi update runs away (rare divergent chains at small n).
                e = eta[i]
                if e > 30.0:
                    e = 30.0
                elif e < -30.0:
                    e = -30.0
                om = _pg1(e)
                if om < 1e-6:
                    om = 1e-6
                omega[i] = om
            Lam = (D.T * omega) @ D
            rhs = D.T @ kappa
        else:
            inv_s2 = 1.0 / (sigma * sigma)
            Lam = DtD * inv_s2
            rhs = Dty * inv_s2
        for j in range(q):
            Lam[j, j] += P0[j]
            rhs[j] += P0[j] * m0[j]
        L = np.linalg.cholesky(Lam)
        mean = np.linalg.solve(Lam, rhs)
        z = np.random.standard_normal(q)
        noise = np.linalg.solve(np.ascontiguousarray(L.T), z)
        phi = mean + noise

        # ---- sigma update (continuous), MH on log sigma ----
        if not is_binary:
            r = y - D @ phi
            ssr = np.sum(r * r)
            ls = math.log(sigma)
            lp = -n * ls - 0.5 * ssr / (sigma * sigma) - 0.125 * sigma * sigma + ls
            ls_p = ls + step_sig * np.random.normal()
            sp = math.exp(ls_p)
            lp_p = -n * ls_p - 0.5 * ssr / (sp * sp) - 0.125 * sp * sp + ls_p
            if math.log(np.random.random() + 1e-300) < lp_p - lp:
                sigma = sp
                if it < n_tune:
                    acc_sig += 1.0

        # ---- M and w updates (UIP only). These scalars are cheap (no Cholesky /
        # no PG), so several inner Metropolis sweeps per outer draw sharpen their
        # mixing to match NUTS at negligible cost. ----
        b0 = phi[0]
        nsw = NSWEEP if has_uip else 0
        for _sweep in range(nsw):
            sW = 0.0
            muW = 0.0
            for k in range(K):
                sW += w[k] * I_U[k]
                muW += w[k] * muC[k]
            d2 = (b0 - muW) * (b0 - muW)
            # M: target log f(M) = 1.5*logM - 0.5*M*sW*d2 (jacobian incl.), in (M_lo,M_hi)
            lM = math.log(M)
            lM_p = lM + step_M * np.random.normal()
            Mp = math.exp(lM_p)
            if M_lo < Mp < M_hi:
                cur = 1.5 * lM - 0.5 * M * sW * d2
                prop = 1.5 * lM_p - 0.5 * Mp * sW * d2
                if math.log(np.random.random() + 1e-300) < prop - cur:
                    M = Mp
                    if it < n_tune:
                        acc_M += 1.0

            # w: Dirichlet RW proposal, target Dir(gamma) * N(beta0 | muW, 1/(M sW))
            if K >= 2:
                a_prop = np.empty(K)
                for k in range(K):
                    a_prop[k] = conc_w * w[k] + 1e-6
                wp = np.empty(K)
                gtot = 0.0
                for k in range(K):
                    wp[k] = np.random.gamma(a_prop[k], 1.0)
                    gtot += wp[k]
                for k in range(K):
                    wp[k] = wp[k] / gtot
                sWp = 0.0
                muWp = 0.0
                for k in range(K):
                    sWp += wp[k] * I_U[k]
                    muWp += wp[k] * muC[k]
                # log target (up to const): Dirichlet + Normal(beta0)
                lt_cur = 0.0
                lt_prop = 0.0
                for k in range(K):
                    lt_cur += (gamma[k] - 1.0) * math.log(w[k] + 1e-300)
                    lt_prop += (gamma[k] - 1.0) * math.log(wp[k] + 1e-300)
                precc = M * sW
                precp = M * sWp
                lt_cur += 0.5 * math.log(precc) - 0.5 * precc * (b0 - muW) ** 2
                lt_prop += 0.5 * math.log(precp) - 0.5 * precp * (b0 - muWp) ** 2
                # proposal correction q(w|wp)/q(wp|w), Dirichlet densities
                a_back = np.empty(K)
                for k in range(K):
                    a_back[k] = conc_w * wp[k] + 1e-6
                lq_fwd = 0.0
                lq_bwd = 0.0
                sfa = 0.0
                sba = 0.0
                for k in range(K):
                    sfa += a_prop[k]
                    sba += a_back[k]
                lq_fwd += math.lgamma(sfa)
                lq_bwd += math.lgamma(sba)
                for k in range(K):
                    lq_fwd += -math.lgamma(a_prop[k]) + (a_prop[k] - 1.0) * math.log(
                        wp[k] + 1e-300
                    )
                    lq_bwd += -math.lgamma(a_back[k]) + (a_back[k] - 1.0) * math.log(
                        w[k] + 1e-300
                    )
                if math.log(np.random.random() + 1e-300) < (lt_prop - lt_cur) + (
                    lq_bwd - lq_fwd
                ):
                    for k in range(K):
                        w[k] = wp[k]
                    if it < n_tune:
                        acc_w += 1.0

        # ---- adapt during warmup ----
        if it < n_tune:
            tot += 1.0
            if (it + 1) % 50 == 0 and tot > 0:
                if not is_binary:
                    ar = acc_sig / tot
                    step_sig *= 1.15 if ar > 0.4 else (0.85 if ar < 0.25 else 1.0)
                if has_uip:
                    denom = tot * NSWEEP
                    arM = acc_M / denom
                    step_M *= 1.15 if arM > 0.4 else (0.85 if arM < 0.25 else 1.0)
                    if K >= 2:
                        arw = acc_w / denom
                        # higher concentration -> smaller step
                        conc_w = (
                            min(8000.0, conc_w * 0.8)
                            if arw > 0.4
                            else (max(20.0, conc_w * 1.25) if arw < 0.2 else conc_w)
                        )
                acc_sig = 0.0
                acc_M = 0.0
                acc_w = 0.0
                tot = 0.0
        else:
            i_store = it - n_tune
            theta_out[i_store] = phi[1]
            M_out[i_store] = M
            for k in range(K):
                w_out[k] += w[k]

    if n_draws > 0:
        for k in range(K):
            w_out[k] /= n_draws
    return theta_out, M_out, w_out


# --------------------------------------------------------------------------- #
# Python wrappers returning the same summary dict shape as methods._summary.
# --------------------------------------------------------------------------- #
def _design(X, Z, center):
    Xc = np.asarray(X, float) - center
    n = Xc.shape[0]
    D = np.empty((n, Xc.shape[1] + 2))
    D[:, 0] = 1.0
    D[:, 1] = np.asarray(Z, float)
    D[:, 2:] = Xc
    return np.ascontiguousarray(D)


def _collect(theta, Mdraws, w_mean, K, decision_cut=DECISION_CUT):
    th = np.asarray(theta)
    ps = float(np.mean(th > 0.0))
    out = {
        "theta_mean": float(th.mean()),
        "theta_sd": float(th.std(ddof=1)),
        "ci_lo": float(np.quantile(th, 0.025)),
        "ci_hi": float(np.quantile(th, 0.975)),
        "prob_sup": ps,
        "decision": int(ps > decision_cut),
        "M_mean": float(np.mean(Mdraws)),
        "rhat": np.nan,
    }
    out["samples"] = th
    return out


def _library():
    here = Path(__file__).resolve().parent
    for folder in (here, here / "psuipc", here.parent / "psuipc"):
        for ext in ("dll", "so"):
            path = folder / ("_csampler." + ext)
            if path.is_file():
                try:
                    lib = ctypes.CDLL(str(path))
                    _ = lib.gibbs
                    return lib
                except (OSError, AttributeError):
                    continue
    return None


_lib = _library()
_dptr = ctypes.POINTER(ctypes.c_double)
if _lib is not None:
    _lib.gibbs.restype = None
    _lib.gibbs.argtypes = [
        _dptr,  # D
        _dptr,  # y
        ctypes.c_int,  # n
        ctypes.c_int,  # q
        ctypes.c_int,  # is_binary
        ctypes.c_int,  # has_uip
        ctypes.c_int,  # K
        _dptr,  # muC
        _dptr,  # I_U
        _dptr,  # gamma
        ctypes.c_double,  # M_lo
        ctypes.c_double,  # M_hi
        ctypes.c_double,  # beta0_mean0
        ctypes.c_double,  # beta0_prec0
        ctypes.c_double,  # weak_theta_var
        ctypes.c_double,  # b_var
        ctypes.c_int,  # n_draws
        ctypes.c_int,  # n_tune
        ctypes.c_ulonglong,  # seed
        _dptr,  # theta_out
        _dptr,  # M_out
        _dptr,  # w_out
    ]


def _c(arr):
    """Coerce to a C-contiguous float64 array and return (array, pointer)."""
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    return a, a.ctypes.data_as(_dptr)


def _c_gibbs(
    D,
    y,
    is_binary,
    has_uip,
    K,
    muC,
    I_U,
    gamma,
    M_lo,
    M_hi,
    beta0_mean0,
    beta0_prec0,
    weak_theta_var,
    b_var,
    n_draws,
    n_tune,
    seed,
):
    """Thin wrapper calling the C gibbs(); returns (theta, M_out, w_mean)."""
    D, Dp = _c(D)
    y, yp = _c(y)
    n, q = int(D.shape[0]), int(D.shape[1])
    muC, muCp = _c(muC)
    I_U, I_Up = _c(I_U)
    gamma, gammap = _c(gamma)

    n_draws = int(n_draws)
    n_tune = int(n_tune)
    theta_out = np.empty(max(n_draws, 1), dtype=np.float64)
    M_out = np.empty(max(n_draws, 1), dtype=np.float64)
    w_out = np.zeros(int(K), dtype=np.float64)
    tp = theta_out.ctypes.data_as(_dptr)
    Mp = M_out.ctypes.data_as(_dptr)
    wp = w_out.ctypes.data_as(_dptr)

    _lib.gibbs(
        Dp,
        yp,
        n,
        q,
        int(bool(is_binary)),
        int(bool(has_uip)),
        int(K),
        muCp,
        I_Up,
        gammap,
        float(M_lo),
        float(M_hi),
        float(beta0_mean0),
        float(beta0_prec0),
        float(weak_theta_var),
        float(b_var),
        n_draws,
        n_tune,
        ctypes.c_ulonglong(int(seed) & 0xFFFFFFFFFFFFFFFF),
        tp,
        Mp,
        wp,
    )

    return theta_out[:n_draws], M_out[:n_draws], w_out


class _TrialEstimator(BaseEstimator):
    def __init__(
        self,
        outcome="continuous",
        *,
        draws=1000,
        tune=1000,
        chains=2,
        random_state=7,
        backend="auto",
    ):
        self.outcome = outcome
        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.random_state = random_state
        self.backend = backend

    def fit(self, X_cur, Z_cur, Y_cur, historical_sources=None):
        """Estimate the treatment coefficient and conditional 95% interval.

        Parameters
        ----------
        X_cur : array of shape (n, p)
            Current covariates without an intercept.
        Z_cur, Y_cur : vectors of length n
            Binary treatment indicator and continuous or binary outcome.
        historical_sources : iterable, optional
            Control (X, Y) pairs or dictionaries with X and Y keys.

        Returns
        -------
        self
            samples_ contains draws * chains retained values after one burn-in,
            following the study sampler. SAM draws use the fitted Gaussian mixture.
            source_weights_ gives normalized prior precision contributions.
        """
        X, Z, Y = [np.asarray(v, float) for v in (X_cur, Z_cur, Y_cur)]
        if (
            X.ndim != 2
            or Z.shape != Y.shape
            or Y.shape != (len(X),)
            or set(Z) != {0, 1}
        ):
            raise ValueError(
                "Expected an n by p matrix and two vectors with both treatment arms"
            )
        if self.outcome not in ("continuous", "binary") or self.backend not in (
            "auto",
            "c",
            "python",
            "numba",
        ):
            raise ValueError("Invalid outcome or backend")
        if self.draws < 2 or self.tune < 0 or self.chains < 1:
            raise ValueError("Invalid sampler lengths")
        src = []
        for h in () if historical_sources is None else historical_sources:
            x, y = (h["X"], h["Y"]) if isinstance(h, dict) else h
            src.append((np.asarray(x, float), np.asarray(y, float)))
        for x, y in [(X, Y)] + src:
            if (
                x.ndim != 2
                or x.shape[1] != X.shape[1]
                or y.shape != (len(x),)
                or not (np.isfinite(x).all() and np.isfinite(y).all())
            ):
                raise ValueError("Check covariate dimensions and missing values")
            if self.outcome == "binary" and not np.isin(y, [0, 1]).all():
                raise ValueError("Binary outcomes must be zero or one")
        use_c = _lib is not None and X.shape[1] <= 6 and self.backend in ("auto", "c")
        if self.backend == "c" and not use_c:
            raise ValueError("C requires a compiled library and at most six covariates")
        self.backend_used_ = "c" if use_c else "numba"
        self.n_features_in_ = X.shape[1]
        controls = X[Z == 0]
        center = controls.mean(0)
        self.source_weights_ = np.zeros(len(src))
        self.source_diagnostics_ = [dict(m=0.0, r=0.0, rho=1.0, units=0.0) for _ in src]
        self.M_ = 0.0
        mu, prec = 0.0, 0.01
        mix = None
        if self.method == "pooling" and src:
            X = np.vstack([X] + [x for x, y in src])
            Y = np.concatenate([Y] + [y for x, y in src])
            Z = np.pad(Z, (0, len(Y) - len(Z)))
            self.M_ = float(sum(len(y) for x, y in src))
            for d, (x, y) in zip(self.source_diagnostics_, src):
                d.update(m=len(y), r=1.0, units=len(y))
            if self.M_:
                self.source_weights_ = np.array([len(y) for x, y in src]) / self.M_
        elif self.method not in ("no_borrowing", "pooling") and src:
            mu, prec, mix = self._prior(controls, Y[Z == 0], src)
        D = _design(X, Z, center)
        sampler = _c_gibbs if use_c else _gibbs
        seed = int(self.random_state)

        def sample(precision, seed):
            dummy = np.ones(1)
            th, md, wm = sampler(
                D,
                np.ascontiguousarray(Y),
                self.outcome == "binary",
                False,
                1,
                dummy,
                dummy,
                dummy,
                0.001,
                1.0,
                float(mu),
                float(precision),
                100.0,
                6.25,
                int(self.draws * self.chains),
                int(self.tune),
                seed,
            )
            return _collect(th, md, wm, 1)

        out = sample(prec, seed)
        if mix is not None:
            vague = sample(1 / self.vague_sd**2, seed + 1)
            a, b = out["theta_mean"], out["theta_sd"]
            c, d = vague["theta_mean"], vague["theta_sd"]
            out = _mixture_theta(a, b, c, d, mix)
            rng = np.random.default_rng(seed)
            flag = rng.random(self.draws * self.chains) < mix
            out["samples"] = rng.normal(np.where(flag, a, c), np.where(flag, b, d))
        self.theta_mean_ = out["theta_mean"]
        self.theta_sd_ = out["theta_sd"]
        self.ci_ = (out["ci_lo"], out["ci_hi"])
        self.prob_superiority_ = out["prob_sup"]
        self.decision_ = out["decision"]
        self.samples_ = out["samples"]
        return self

    def _prior(self, X, Y, src):
        # Stage 1 uses only current controls and each external source.
        full = self.method == "standard_uip"
        summarize = raw_control_summary if full else control_summary
        summaries = [summarize(self.outcome, X, x, y) for x, y in src]
        valid = [i for i, s in enumerate(summaries) if s is not None]
        base = np.zeros(len(src))
        for i in valid:
            s = summaries[i]
            self.source_diagnostics_[i].update(s)
            base[i] = s["m"] * s["r"]
        units = base.copy()
        mix = None
        if self.method == "ps_power_prior":
            budget = len(Y) if self.budget is None else self.budget
            if budget < 0:
                raise ValueError("Negative budget")
            total = sum(summaries[i]["r"] for i in valid)
            if total:
                for i in valid:
                    s = summaries[i]
                    units[i] = min(budget * s["r"] / total, s["m"])
        elif not full:
            # Stage 2 compares transported estimates with the current control fit.
            ref = current_control_summary(self.outcome, X, Y)
            if ref is None:
                return 0.0, 0.01, None
            if self.method != "ps_sam":
                if self.decay not in ("exp", "invT") or self.rho_c <= 0:
                    raise ValueError("Invalid discount")
                pool = (
                    _aggregate_discount(summaries, base, ref, self.rho_c, self.decay)
                    if self.use_pooled_discount
                    else 1.0
                )
                for i in valid:
                    s = summaries[i]
                    local = conflict_discount(
                        s["muC"], s["SE"], ref["muC"], ref["SE"], self.rho_c, self.decay
                    )
                    rho = min(local, pool)
                    self.source_diagnostics_[i].update(rho=rho, rho_k=local, rho_g=pool)
                    units[i] *= rho
        if units.sum() <= 1e-8:
            return 0.0, 0.01, None
        mu, prec, total, w = _uip_prior([summaries[i] for i in valid], units[valid])
        if self.method == "ps_sam":
            if self.vague_sd <= 0:
                raise ValueError("Positive vague_sd required")
            # Equal prior odds. Apply the marginal likelihood ratio again
            # when updating the adaptive prior to posterior component odds.
            vi = 1 / prec + ref["SE"] ** 2
            vv = self.vague_sd**2 + ref["SE"] ** 2
            mix = float(
                expit(math.log(vv / vi) - (ref["muC"] - mu) ** 2 * (1 / vi - 1 / vv))
            )
            units *= mix
        self.M_ = float(units.sum())
        self.source_weights_[valid] = w
        for i in valid:
            self.source_diagnostics_[i]["units"] = float(units[i])
        return mu, prec, mix


class NoBorrowingEstimator(_TrialEstimator):
    """Current trial alone."""

    method = "no_borrowing"


class PoolingEstimator(_TrialEstimator):
    """Stack all external controls with the trial."""

    method = "pooling"


class FullBorrowUIPEstimator(_TrialEstimator):
    """Combine unweighted control fits at full information."""

    method = "standard_uip"


class MatchedPSPPEstimator(_TrialEstimator):
    """Allocate a fixed budget by overlap, capped at source ESS."""

    method = "ps_power_prior"

    def __init__(
        self,
        outcome="continuous",
        budget=None,
        *,
        draws=1000,
        tune=1000,
        chains=2,
        random_state=7,
        backend="auto",
    ):
        super().__init__(
            outcome,
            draws=draws,
            tune=tune,
            chains=chains,
            random_state=random_state,
            backend=backend,
        )
        self.budget = budget


class PSUIPEstimator(_TrialEstimator):
    """Transport controls and discount conflict using exp or invT decay."""

    method = "ps_uip_c"

    def __init__(
        self,
        outcome="continuous",
        rho_c=1.0,
        decay="exp",
        use_pooled_discount=True,
        *,
        draws=1000,
        tune=1000,
        chains=2,
        random_state=7,
        backend="auto",
    ):
        super().__init__(
            outcome,
            draws=draws,
            tune=tune,
            chains=chains,
            random_state=random_state,
            backend=backend,
        )
        self.rho_c = rho_c
        self.decay = decay
        self.use_pooled_discount = use_pooled_discount


class PSUIPSourceOnlyEstimator(_TrialEstimator):
    """Apply only the source-specific conflict discount."""

    method = "ps_uip_psonly"

    def __init__(
        self,
        outcome="continuous",
        rho_c=1.0,
        decay="exp",
        *,
        draws=1000,
        tune=1000,
        chains=2,
        random_state=7,
        backend="auto",
    ):
        super().__init__(
            outcome,
            draws=draws,
            tune=tune,
            chains=chains,
            random_state=random_state,
            backend=backend,
        )
        self.rho_c = rho_c
        self.decay = decay

    use_pooled_discount = False


class SAMMatchedMixtureEstimator(_TrialEstimator):
    """Fit the SAM-inspired mixture with matched transport."""

    method = "ps_sam"

    def __init__(
        self,
        outcome="continuous",
        vague_sd=10.0,
        *,
        draws=1000,
        tune=1000,
        chains=2,
        random_state=7,
        backend="auto",
    ):
        super().__init__(
            outcome,
            draws=draws,
            tune=tune,
            chains=chains,
            random_state=random_state,
            backend=backend,
        )
        self.vague_sd = vague_sd


ESTIMATORS = {
    cls.method: cls
    for cls in (
        NoBorrowingEstimator,
        PoolingEstimator,
        FullBorrowUIPEstimator,
        MatchedPSPPEstimator,
        PSUIPEstimator,
        PSUIPSourceOnlyEstimator,
        SAMMatchedMixtureEstimator,
    )
}


def verify():
    rng = np.random.default_rng(41)
    X = rng.normal(size=(180, 3))
    Z = np.arange(len(X)) % 2
    for shape in ("exp", "invT"):
        assert (
            conflict_discount(0, 1, 0, 1, 1, shape)
            == 1
            > conflict_discount(5, 1, 0, 1, 1, shape)
            > conflict_discount(50, 1, 0, 1, 1, shape)
        )
        summary = dict(muC=0.0, SE=0.2, m=100.0, r=1.0)
        ref = dict(muC=0.0, SE=0.2)
        assert _aggregate_discount([summary], [100.0], ref, 1, shape) == 1
        assert (
            _aggregate_discount([dict(summary, muC=50.0)], [100.0], ref, 1, shape)
            < 0.001
        )
    for outcome in ("continuous", "binary"):

        def response(x, z, outcome=outcome):
            eta = x[:, 0] * 0.3 + 0.4 * z
            return (
                rng.binomial(1, expit(eta))
                if outcome == "binary"
                else eta + rng.normal(size=len(x))
            )

        Y = response(X, Z)
        src = [(x, response(x, 0)) for x in rng.normal(size=(3, 120, 3))]
        for cls in ESTIMATORS.values():
            fit = cls(outcome, draws=300, tune=150).fit(X, Z, Y, src)
            assert 0 <= fit.M_ <= 360 and np.isfinite(fit.samples_).all()
            assert fit.ci_[0] < fit.theta_mean_ < fit.ci_[1] and fit.theta_sd_ > 0
            assert fit.decision_ == int(fit.prob_superiority_ > 0.95)
            if fit.M_:
                np.testing.assert_allclose(fit.source_weights_.sum(), 1)
            for d in fit.source_diagnostics_:
                assert 0 <= d["units"] <= d["m"] <= 120 and 0 <= d["r"] <= 1
        model = PSUIPEstimator(outcome, draws=100, tune=50)
        model.fit(X, Z, Y, src)
        before = model.M_
        np.testing.assert_allclose(
            before, sum(d["m"] * d["r"] * d["rho"] for d in model.source_diagnostics_)
        )
        for d in model.source_diagnostics_:
            if d["m"]:
                assert d["rho"] == min(d["rho_k"], d["rho_g"])
        changed = Y.copy()
        changed[Z == 1] = 1 - changed[Z == 1]
        assert model.fit(X, Z, changed, src).M_ == before
        if _lib is not None:
            a, b = [
                PSUIPEstimator(outcome, backend=k, draws=4000).fit(X, Z, Y, src)
                for k in ("c", "python")
            ]
            assert a.M_ == b.M_ and a.M_ > 0
            np.testing.assert_allclose(
                [a.theta_mean_, a.theta_sd_, *a.ci_],
                [b.theta_mean_, b.theta_sd_, *b.ci_],
                atol=0.15 * a.theta_sd_,
            )
            print(outcome, "C/Numba parity passed")
    if _lib is None:
        print("C parity skipped: no loadable shared library")
    print("All seven estimators passed for both outcomes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    if parser.parse_args().verify:
        verify()
    else:
        parser.print_help()
