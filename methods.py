"""Three-stage propensity-score unit information priors for external controls.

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
import os
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DECISION_CUT = 0.95
PS_CLIP = (0.01, 0.99)
MIN_RETAINED, MIN_ESS, N_BINS, WINSOR = 10, 5.0, 20, 99.0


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
        return 1.0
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


def _balance(g):
    def objective(b):
        scores = g @ b
        offset = scores.max()
        weights = np.exp(scores - offset)
        total = weights.sum()
        q = weights / total
        return (offset + math.log(total)) + 1e-6 * (b @ b), q @ g + 2e-6 * b

    res = minimize(
        objective,
        np.zeros(g.shape[1]),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-6, "maxiter": 100},
    )
    scores = g @ res.x
    q = np.exp(scores - scores.max())
    q /= q.sum()
    if res.success and q.min() > 0 and abs(q @ g).max() <= 1e-4 and kish_ess(q) >= 5:
        return q


def _regression(outcome, target, x, y, q, mode):
    z = x - target.mean(0)
    if outcome == "binary":
        z /= np.where(x.std(0) > 0, x.std(0), 1.0)
    D = np.column_stack((np.ones(len(x)), z))
    if len(x) <= D.shape[1] or np.linalg.matrix_rank(D) < D.shape[1]:
        return

    def gram(w):
        return D.T @ (w[:, None] * D)

    try:
        if outcome == "continuous":
            A = np.linalg.inv(gram(q))
            coef = A @ (D.T @ (q * y))
            residual = y - D @ coef
            alpha = coef[0]
            leverage = np.minimum(0.95, q * np.sum((D @ A) * D, axis=1))
            model = A[0, 0] * (q @ residual**2) / (len(x) - D.shape[1])
            residual = residual / (1 - leverage)
        else:
            penalty = np.diag([1e-4] + [0.05] * x.shape[1])
            b = np.zeros(D.shape[1])
            for _ in range(60):
                p = expit(D @ b)
                H = gram(q * p * (1 - p)) + penalty
                grad = D.T @ (q * (p - y)) + penalty @ b
                if abs(grad).max() < 1e-8:
                    break
                step = np.linalg.solve(H, grad)
                # Dampen large Newton steps in sparse, separated samples.
                b -= step / max(1.0, abs(D @ step).max() / 4)
            else:
                return
            A = np.linalg.inv(H)
            alpha = b[0]
            residual = y - p
            model = A[0, 0]
        variance = (
            model if mode == "model" else np.sum((q * residual * (D @ A[:, 0])) ** 2)
        )
        if np.isfinite(alpha) and abs(alpha) <= 20 and 0 < variance <= 400:
            return dict(muC=float(alpha), SE=math.sqrt(variance))
    except np.linalg.LinAlgError:
        return


def _source(outcome, target, x, y, transport, mode):
    if len(x) < MIN_RETAINED:
        return dict(reason="support")
    r = 1.0
    label = "raw"
    q = np.ones(len(x))
    if transport != "raw":
        z = StandardScaler().fit_transform(np.vstack((target, x)))
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        n = len(target)
        clf.fit(z, np.r_[np.ones(n), np.zeros(len(x))])
        if clf.n_iter_.max() >= 1000:
            return dict(reason="fit")
        e = np.clip(clf.predict_proba(z)[:, 1], *PS_CLIP)
        ec, eh = e[:n], e[n:]
        keep = (eh >= ec.min()) & (eh <= ec.max())
        if keep.sum() < MIN_RETAINED:
            return dict(reason="support", h=int(keep.sum()))
        eh, x, y = eh[keep], x[keep], y[keep]
        g = z[n:][keep] - z[:n].mean(0)
        q = None
        if transport == "ebal":
            label = "ebal2"
            q = _balance(np.column_stack((g, g**2 - z[:n].var(0))))
            if q is None:
                label = "ebal1"
                q = _balance(g)
        if q is None:
            label = "odds"
            q = eh / (1 - eh)
            q = np.minimum(q, np.percentile(q, WINSOR))
        q = q * (len(q) / q.sum())
        r = membership_overlap(ec, eh, q)
    m = min(kish_ess(q), len(q))
    result = dict(h=len(q), m=m, r=r, transport=label)
    if m < MIN_ESS:
        return dict(result, reason="ess")
    fit = _regression(outcome, target, x, y, q, mode)
    return dict(result, **(fit or dict(reason="fit")))


def control_summary(
    outcome, X_cur_C, X_hist, Y_hist, transport="ebal", variance_mode="sandwich"
):
    s = _source(outcome, X_cur_C, X_hist, Y_hist, transport, variance_mode)
    return None if "reason" in s else s


def current_control_summary(outcome, X_cur_C, Y_cur_C, variance_mode="sandwich"):
    return _regression(
        outcome, X_cur_C, X_cur_C, Y_cur_C, np.ones(len(Y_cur_C)), variance_mode
    )


def conflict_discount(muC_k, SE_k, muC_cur, SE_cur, c=1.0, shape="exp"):
    T = (muC_k - muC_cur) ** 2 / (SE_k**2 + SE_cur**2)
    return 1 / max(1, T) if shape == "invT" else math.exp(min(0, c - T))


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
    beta0_mean0,
    beta0_prec0,
    prior_df,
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

    step_sig = 0.2
    acc_sig = tot = 0.0
    theta_out = np.empty(n_draws)
    omega = np.empty(n)
    for it in range(n_tune + n_draws):
        tau = 1.0
        if prior_df > 0:
            tau = np.random.gamma(
                (prior_df + 1) / 2,
                2 / (prior_df + beta0_prec0 * (phi[0] - beta0_mean0) ** 2),
            )
        P0[0] = tau * beta0_prec0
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
                om = max(om, 1e-6)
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

        # ---- adapt during warmup ----
        if it < n_tune:
            tot += 1.0
            if (it + 1) % 50 == 0 and tot > 0:
                if not is_binary:
                    ar = acc_sig / tot
                    step_sig *= 1.15 if ar > 0.4 else (0.85 if ar < 0.25 else 1.0)

                acc_sig = tot = 0.0
        else:
            theta_out[it - n_tune] = phi[1]
    return theta_out


def _design(X, Z, center):
    Xc = np.asarray(X, float) - center
    n = Xc.shape[0]
    D = np.empty((n, Xc.shape[1] + 2))
    D[:, 0] = 1.0
    D[:, 1] = np.asarray(Z, float)
    D[:, 2:] = Xc
    return np.ascontiguousarray(D)


def _library():
    here = Path(__file__).resolve().parent
    override = os.environ.get("PSUIP_CSAMPLER_LIB")
    candidates = [Path(override)] if override else []
    candidates.extend(
        folder / ("_csampler." + ext)
        for folder in (here / "csrc", here)
        for ext in ("dll", "so")
    )
    for path in candidates:
        if path.is_file():
            try:
                lib = ctypes.CDLL(str(path.resolve()))
                _ = lib.gibbs_v2
                return lib
            except (OSError, AttributeError):
                continue
    return None


_lib = _library()
_dptr = ctypes.POINTER(ctypes.c_double)

if _lib is not None:
    I, F = ctypes.c_int, ctypes.c_double
    _lib.gibbs_v2.restype = None
    _lib.gibbs_v2.argtypes = [
        _dptr,
        _dptr,
        I,
        I,
        I,
        F,
        F,
        F,
        F,
        F,
        I,
        I,
        ctypes.c_ulonglong,
        _dptr,
    ]


def _c_gibbs(D, y, is_binary, mu, prec, prior_df, weak, bvar, draws, tune, seed):
    th = np.empty(draws)
    _lib.gibbs_v2(
        D.ctypes.data_as(_dptr),
        y.ctypes.data_as(_dptr),
        *D.shape,
        is_binary,
        mu,
        prec,
        prior_df,
        weak,
        bvar,
        draws,
        tune,
        seed,
        th.ctypes.data_as(_dptr),
    )
    return th


class _TrialEstimator(BaseEstimator):
    def __init__(
        self,
        outcome="continuous",
        *,
        draws=1000,
        tune=1000,
        chains=2,
        min_ess=400.0,
        max_rhat=1.01,
        random_state=7,
        backend="auto",
        transport="ebal",
        variance_mode="sandwich",
        prior_df="default",
        cap_ratio=1.5,
        rho_c=1.0,
        decay="exp",
        use_pooled_discount=True,
        budget=None,
        vague_sd=10.0,
    ):
        self.outcome = outcome
        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.min_ess = min_ess
        self.max_rhat = max_rhat
        self.random_state = random_state
        self.backend = backend

        self.transport = transport
        self.variance_mode = variance_mode
        self.prior_df = prior_df
        self.cap_ratio = cap_ratio
        self.rho_c = rho_c
        self.decay = decay
        self.use_pooled_discount = use_pooled_discount
        self.budget = budget
        self.vague_sd = vague_sd

    def fit(self, X_cur, Z_cur, Y_cur, historical_sources=None, *, _cache=None):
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
        self.source_diagnostics_ = [
            dict(units=0.0, precision=0.0, rho=1.0) for _ in src
        ]
        self.unit_shares_ = np.zeros(len(src))
        self.precision_shares_ = np.zeros(len(src))
        self.n_excluded_fit_ = 0
        self.current_fit_failed_ = False
        self.M_ = self.P_H_ = self.mu_H_ = 0.0
        self.eta_ = 1.0
        self.mixture_weight_ = None
        self.rho_g_ = 1.0
        self.s_g_ = self.mu_g_ = np.nan
        if (
            self.transport not in ("ebal", "odds")
            or self.variance_mode not in ("sandwich", "model")
            or self.decay not in ("exp", "invT")
        ):
            raise ValueError("Invalid transport, variance or discount")
        if self.cap_ratio is not None and self.cap_ratio < 0:
            raise ValueError("Negative cap")
        if self.method == "pooling" and src:
            X = np.vstack([X] + [x for x, y in src])
            Y = np.concatenate([Y] + [y for x, y in src])
            Z = np.pad(Z, (0, len(Y) - len(Z)))
            self.M_ = sum(len(y) for x, y in src)
            for i, (x, y) in enumerate(src):
                self.source_diagnostics_[i].update(units=len(y))
                self.unit_shares_[i] = len(y) / max(1, self.M_)
        elif self.method != "no_borrowing" and src:
            self._prior(controls, Y[Z == 0], src, {} if _cache is None else _cache)
        self.source_weights_ = self.precision_shares_
        self.fallback_no_borrow_ = self.method != "no_borrowing" and self.M_ == 0
        self.n_excluded_fit = self.n_excluded_fit_
        self.fallback_no_borrow = self.fallback_no_borrow_
        D = _design(X, Z, center)
        sampler = _c_gibbs if use_c else _gibbs
        df = self.prior_df
        if df == "default":
            df = 3.0 if self.method in ("rps_uip", "no_ps", "ps_uip_psonly") else None
        df = float(df or 0) if self.P_H_ else 0.0
        if df == np.inf:
            df = 0.0

        def draw(seed, prec):
            return sampler(
                D,
                np.ascontiguousarray(Y),
                self.outcome == "binary",
                self.mu_H_,
                prec,
                df,
                100.0,
                6.25,
                int(draws),
                int(tune),
                seed,
            )

        def diagnostics(samples):
            if self.chains < 2:
                return (np.nan,) * 3  # Single-chain pilot only.
            import arviz as az

            if samples.shape[1] < 4 or not np.isfinite(samples).all():
                return (np.nan,) * 3
            return (
                float(az.rhat(samples, method="rank")),
                float(az.ess(samples, method="bulk")),
                float(az.ess(samples, method="tail", prob=(0.05, 0.95))),
            )

        draws, tune = self.draws, self.tune
        root = np.random.SeedSequence(self.random_state)
        self.mcmc_extended_ = False
        while True:
            # Spawn fresh streams on every retry. Restart both SAM components
            # together so selection always uses equally long, checked streams.
            seeds = [tuple(map(int, child.generate_state(3)))
                     for child in root.spawn(self.chains)]
            self.chain_seeds_ = [seed for seed, _, _ in seeds]
            samples = np.stack([draw(seed, self.P_H_ or 0.01)
                                for seed in self.chain_seeds_])
            self.component_diagnostics_ = {}
            if self.mixture_weight_ is not None:
                vague = np.stack([draw(other, 1 / self.vague_sd**2)
                                  for _, other, _ in seeds])
                self.component_diagnostics_ = {
                    "informative": diagnostics(samples),
                    "vague": diagnostics(vague),
                }
                uniforms = np.stack([np.random.default_rng(select).random(draws)
                                     for _, _, select in seeds])
                samples = np.where(uniforms < self.mixture_weight_, samples, vague)
            final = diagnostics(samples)
            checks = [final, *self.component_diagnostics_.values()]
            if self.chains == 1 or all(
                np.isfinite((r, bulk, tail)).all() and r <= self.max_rhat
                and min(bulk, tail) >= self.min_ess for r, bulk, tail in checks
            ):
                break
            if draws >= 128000:
                raise RuntimeError(f"{self.method} failed convergence at {draws} draws: {checks}")
            self.mcmc_extended_ = True
            draws *= 2
            tune *= 2

        self.draws_, self.tune_ = draws, tune
        self.rhat_, self.ess_bulk_, self.ess_tail_ = final
        self.chains_ = samples
        self.samples_ = th = self.chains_.ravel()
        self.theta_mean_ = float(th.mean())
        self.theta_sd_ = float(th.std(ddof=1))
        self.ci_ = tuple(np.quantile(th, [0.025, 0.975]))
        self.prob_superiority_ = float(np.mean(th > 0))
        self.decision_ = int(self.prob_superiority_ > DECISION_CUT)
        return self

    def _prior(self, X, Y, src, cache):
        # The study driver shares this cache only within a single dataset.
        mode = self.variance_mode
        transport = (
            "raw" if self.method in ("standard_uip", "no_ps") else self.transport
        )
        key = (transport, mode)
        if key not in cache:
            cache[key] = [
                _source(self.outcome, X, x, y, transport, mode) for x, y in src
            ]
        for d, s in zip(self.source_diagnostics_, cache[key]):
            d.update(s)
            self.n_excluded_fit_ += int(s.get("reason") == "fit")
        ids = [i for i, d in enumerate(cache[key]) if "reason" not in d]
        if not ids:
            return
        a, se, m, r = np.array(
            [[cache[key][i][k] for k in ("muC", "SE", "m", "r")] for i in ids]
        ).T
        units = m * r
        prec = r / se**2
        if self.method == "ps_power_prior":
            budget = len(Y) if self.budget is None else min(len(Y), self.budget)
            if budget < 0:
                raise ValueError("Negative budget")
            units = np.minimum(m, budget * r / max(r.sum(), 1e-12))
            prec = units / m / se**2
        elif self.method != "standard_uip":
            if ("ref", mode) not in cache:
                cache["ref", mode] = current_control_summary(self.outcome, X, Y, mode)
            ref = cache["ref", mode]
            if ref is None:
                self.current_fit_failed_ = True
                return
            b, s = ref["muC"], ref["SE"]
            if self.method != "ps_sam":

                def discount(x, y):
                    return conflict_discount(x, y, b, s, self.rho_c, self.decay)

                local = np.array([discount(x, y) for x, y in zip(a, se)])
                v = prec * local
                if (
                    v.sum() > 1e-12
                    and self.method != "ps_uip_psonly"
                    and self.use_pooled_discount
                ):
                    w = v / v.sum()
                    self.mu_g_ = w @ a
                    self.s_g_ = np.linalg.norm(w * se)
                    self.rho_g_ = discount(self.mu_g_, self.s_g_)
                rho = np.minimum(local, self.rho_g_)
                units *= rho
                prec *= rho
                for i, l, t in zip(ids, local, rho):
                    self.source_diagnostics_[i].update(
                        rho_k=l, rho=t, rho_g=self.rho_g_
                    )
                # Conditional on the fitted discounts, not a marginal variance.
                if self.cap_ratio is not None and prec.sum() > 0:
                    self.eta_ = min(1.0, self.cap_ratio / s**2 / prec.sum())
                    units *= self.eta_
                    prec *= self.eta_
        if units.sum() <= 1e-8 or prec.sum() <= 1e-8:
            return
        self.P_H_ = prec.sum()
        self.mu_H_ = prec @ a / self.P_H_
        if self.method == "ps_sam":
            if self.vague_sd <= 0:
                raise ValueError("Positive vague_sd required")
            vi, vv = s * s + 1 / self.P_H_, s * s + self.vague_sd**2
            # Equal prior odds, one normal-summary predictive likelihood ratio.
            self.mixture_weight_ = expit(
                0.5 * (math.log(vv / vi) - (b - self.mu_H_) ** 2 * (1 / vi - 1 / vv))
            )
            units *= self.mixture_weight_
        self.M_ = units.sum()
        if self.M_:
            self.unit_shares_[ids] = units / self.M_
        self.precision_shares_[ids] = prec / self.P_H_
        for i, u, p in zip(ids, units, prec):
            self.source_diagnostics_[i].update(units=u, precision=p)


class NoBorrowingEstimator(_TrialEstimator):
    method = "no_borrowing"


class PoolingEstimator(_TrialEstimator):
    method = "pooling"


class FullBorrowUIPEstimator(_TrialEstimator):
    method = "standard_uip"


class FixedBudgetPSPPEstimator(_TrialEstimator):
    method = "ps_power_prior"


class NoPSUIPEstimator(_TrialEstimator):
    method = "no_ps"


class PSUIPEstimator(_TrialEstimator):
    method = "ps_uip_c"


class RPSUIPEstimator(_TrialEstimator):
    method = "rps_uip"


class RPSUIPSourceOnlyEstimator(_TrialEstimator):
    method = "ps_uip_psonly"


class MatchedAdaptiveMixtureEstimator(_TrialEstimator):
    method = "ps_sam"


ESTIMATORS = {
    cls.method: cls
    for cls in (
        NoBorrowingEstimator,
        PoolingEstimator,
        FullBorrowUIPEstimator,
        FixedBudgetPSPPEstimator,
        NoPSUIPEstimator,
        PSUIPEstimator,
        RPSUIPEstimator,
        RPSUIPSourceOnlyEstimator,
        MatchedAdaptiveMixtureEstimator,
    )
}


def verify():
    from run_studies import build_scenario_ctrl

    assert _lib is not None
    assert membership_overlap([0.5] * 3, [0.5] * 4, np.ones(4)) == 1
    for oc in ("continuous", "binary"):

        def dataset(sc, seed, oc=oc):
            data = build_scenario_ctrl(
                sc, oc, 0.0, 100, 100, 3, np.random.default_rng(seed)
            )
            c = data["current"]
            return c["X"], c["Z"], c["Y"], data["historical_controls"]

        args = dataset("I", 1)
        for cls in ESTIMATORS.values():
            m = cls(oc, backend="c", chains=4, draws=500, tune=300).fit(*args)
            assert np.isfinite([m.theta_mean_, m.rhat_, m.ess_bulk_, m.ess_tail_]).all()
            assert (
                len(set(m.chain_seeds_)) == 4 and len(np.unique(m.chains_, axis=0)) == 4
            )
            print(oc, cls.method, m.rhat_, m.ess_bulk_, m.ess_tail_)
        for cls in (PSUIPEstimator, RPSUIPEstimator):
            a, b = [
                cls(oc, backend=backend, draws=6000, tune=500, chains=2).fit(*args)
                for backend in ("c", "numba")
            ]
            assert a.P_H_ > 0
            print(
                "parity",
                oc,
                cls.method,
                a.theta_mean_,
                b.theta_mean_,
                a.theta_sd_,
                b.theta_sd_,
            )
            assert abs(a.theta_mean_ - b.theta_mean_) < 5 * a.theta_sd_ * np.sqrt(
                1 / a.ess_bulk_ + 1 / b.ess_bulk_
            )
            assert abs(a.theta_sd_ / b.theta_sd_ - 1) < 0.08
    for sc in ("R2", "S2"):
        models = [
            RPSUIPEstimator("binary", chains=1, draws=32, tune=20).fit(*dataset(sc, i))
            for i in range(50)
        ]
        failures = sum(m.n_excluded_fit_ + m.current_fit_failed_ for m in models)
        print(sc, "fit failures", failures)
        assert failures == 0
    print("Verification passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    if parser.parse_args().verify:
        verify()
