"""Partition-averaged Bayesian rPS-UIP and external-control comparators."""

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


def _newton(evaluate, size, tol, steps=25):
    """Damped Newton with a fresh start in the caller's fallback on failure."""
    b = np.zeros(size)
    for iteration in range(steps + 1):
        value, grad, H = evaluate(b, True)
        if np.max(np.abs(grad)) < tol:
            return b
        if iteration == steps:
            break
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        descent = grad @ step
        if not (0 < descent < np.inf):
            break
        rate = 1.
        for _ in range(25):
            trial = b - rate * step
            if evaluate(trial, False) <= value - 1e-4 * rate * descent:
                b = trial
                break
            rate *= 0.5
        else:
            break


def _fit_ps_l2(target, x):
    z = np.vstack((target, x)).astype(float, copy=False)
    z -= z.mean(axis=0)
    sd = z.std(axis=0)
    z /= np.where(sd > 0, sd, 1.)
    D = np.column_stack((np.ones(len(z)), z))
    y = (np.arange(len(z)) < len(target)).astype(float)
    penalty = np.eye(D.shape[1])
    penalty[0, 0] = 0.

    def evaluate(b, derivatives):
        eta = D @ b
        value = np.logaddexp(0., (1 - 2*y)*eta).sum() + 0.5 * (b[1:] @ b[1:])
        if not derivatives:
            return value
        prob = expit(eta)
        grad = D.T @ (prob - y) + penalty @ b
        return value, grad, (D.T * (prob * (1 - prob))) @ D + penalty

    b = _newton(evaluate, D.shape[1], 1e-10, 50)
    if b is not None:
        return expit(D @ b), z
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=1., solver="lbfgs", max_iter=1000, tol=1e-12).fit(z, y)
    if clf.n_iter_.max() < 1000:
        return clf.predict_proba(z)[:, 1], z


def _support(target, x):
    fit = _fit_ps_l2(target, x)
    if fit is None:
        return None
    e, z = fit
    n = len(target)
    ec, eh = np.split(np.clip(e, *PS_CLIP), [n])
    keep = (eh >= ec.min()) & (eh <= ec.max())
    return ec, eh[keep], keep, z[n:][keep] - z[:n].mean(0), z[:n].var(0)


def _balance(g, *, fast=True):
    ridge = 2e-6 * np.eye(g.shape[1])

    def evaluate(b, derivatives):
        scores = g @ b
        offset = scores.max()
        weights = np.exp(scores - offset)
        total = weights.sum()
        value = offset + math.log(total) + 1e-6 * (b @ b)
        if not derivatives:
            return value
        q = weights / total
        mean = q @ g
        return value, mean + 2e-6 * b, (g.T * q) @ g - np.outer(mean, mean) + ridge

    def checked(b):
        scores = g @ b
        q = np.exp(scores - scores.max())
        q /= q.sum()
        if q.min() > 0 and abs(q @ g).max() <= 1e-4 and kish_ess(q) >= MIN_ESS:
            return q

    if fast:
        b = _newton(evaluate, g.shape[1], 1e-8)
        if b is not None:
            q = checked(b)
            if q is not None:
                return q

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
    if res.success:
        return checked(res.x)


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


def _sbw(F, *, fast=True):
    """Solve the nonnegative minimum-variance balancing dual."""

    def obj(lam):
        u = np.maximum(0.0, 1 + F @ lam)
        return 0.5 * (u @ u), F.T @ u

    def checked(b):
        u = np.maximum(0., 1 + F @ b)
        if u.sum() > 1e-8:
            q = u / u.sum()
            if (
                abs(q @ F).max() <= 1e-3
                and (q > 1e-12).sum() >= MIN_RETAINED
                and kish_ess(q) >= MIN_ESS
            ):
                return q

    if fast:
        ridge = 1e-12 * np.eye(F.shape[1])

        def evaluate(b, derivatives):
            u = np.maximum(0., 1 + F @ b)
            value = 0.5 * (u @ u)
            if not derivatives:
                return value
            active = u > 0
            A = F[active]
            return value, A.T @ u[active], A.T @ A + ridge

        b = _newton(evaluate, F.shape[1], 1e-10)
        if b is not None:
            q = checked(b)
            if q is not None:
                return q

    res = minimize(
        obj,
        np.zeros(F.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(gtol=1e-10, ftol=1e-15, maxiter=500),
    )
    return checked(res.x)


def _source(outcome, target, x, y, transport, mode, *, audit=False, _cache=None, source_idx=None):
    if transport not in ("raw", "sbw", "ebal_strict", "ebal", "odds"):
        raise ValueError("Unknown transport")
    if len(x) < MIN_RETAINED:
        return dict(reason="support")
    r = 1.0
    label = "raw"
    q = np.ones(len(x))
    if transport != "raw":
        cache = {} if _cache is None or source_idx is None else _cache
        key = ("ps", source_idx)
        if key not in cache:
            cache[key] = _support(target, x)
        if cache[key] is None:
            return dict(reason="fit")
        ec, eh, keep, g, z_cur_var = cache[key]
        if len(eh) < MIN_RETAINED:
            return dict(reason="support", h=len(eh))
        x, y = x[keep], y[keep]
        q = None
        if transport in ("sbw", "ebal_strict"):
            label = transport
            # Variance mode affects regression only, not balancing weights.
            key = ("weights", transport, source_idx)
            if key not in cache:
                cols = [
                    j
                    for j in range(x.shape[1])
                    if np.unique(x[:, j]).size > 2 and np.unique(target[:, j]).size > 2
                ]
                F = np.column_stack((g, g[:, cols] ** 2 - z_cur_var[cols]))
                cache[key] = _sbw(F) if transport == "sbw" else _balance(F)
            q = cache[key]
            if q is None or kish_ess(q) < MIN_ESS:
                return dict(reason="balance", transport=label, h=len(x))
        elif transport == "ebal":
            label = "ebal2"
            q = _balance(np.column_stack((g, g**2 - z_cur_var)))
            if q is None:
                label = "ebal1"
                q = _balance(g)
        if q is None:
            label = "odds"
            q = eh / (1 - eh)
            q = np.minimum(q, np.percentile(q, WINSOR))
        q = q * (len(q) / q.sum())
        if label not in ("sbw", "ebal_strict"):
            r = membership_overlap(ec, eh, q)
    m = min(kish_ess(q), len(q))
    result = dict(h=len(q), m=m, r=r, transport=label)
    if m < MIN_ESS:
        return dict(result, reason="ess")
    fit = _regression(outcome, target, x, y, q, mode)
    if audit and fit:
        result["positive_rows"] = (x[q > 1e-12], y[q > 1e-12])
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

def _binary_kernel(D, y, R, mu, P, df):
    """Damped Newton fit for one proposal component."""
    def objective(x):
        v = P * (x[0] - mu)**2
        penalty = (df + 1) * np.log1p(v / df) if df > 0 else v
        return -np.logaddexp(0., (1 - 2*y) * (D @ x)).sum() - 0.5 * (
            penalty + (R*x) @ x
        )

    x = np.zeros(D.shape[1])
    value = objective(x)
    for it in range(31):
        eta = D @ x
        w = expit(eta) * expit(-eta)
        residual = np.where(y, expit(-eta), -expit(eta))
        grad = D.T @ residual - R*x
        H = (D.T * w) @ D + np.diag(R)
        d = x[0] - mu
        v = P*d*d
        prec = P*(df + 1)/(df + v) if df > 0 else P
        curvature = prec*(df - v)/(df + v) if df > 0 else P
        grad[0] -= prec*d
        H[0, 0] += curvature
        try:
            L = np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            H[0, 0] += prec - curvature
            H += 1e-9 * np.eye(len(x))
            L = np.linalg.cholesky(H)
        if np.max(np.abs(grad)) < 1e-9 or it == 30:
            break
        step = np.linalg.solve(H, grad)
        for h in range(54):
            candidate = x + step * 0.5**h
            new = objective(candidate)
            if new > value:
                x, value = candidate, new
                break
        else:
            break
    return x, L, value


@njit(nogil=True)
def _imh_chain(D, y, R, base, mu, P, df, modes, factors, weights, log_norm,
               single, draws, tune, seed):
    np.random.seed(seed)
    n, q = D.shape
    m = len(base)
    nu, scale = 8., 1.0
    out = np.empty(draws)
    alloc = np.zeros(m)
    wt, trial, proposal = np.zeros(m), np.empty(m), np.empty(m)
    x = np.zeros(q)
    lp = lg = 0.
    accepted = 0
    # Iteration -1 draws an independent initial state.
    for it in range(-1, tune + draws):
        rw = single and tune >= 200 and it >= 200 and accepted < 50 and it % 2 == 1
        s = 0
        if m > 1:
            u = np.random.random()
            while s < m - 1 and u >= weights[s]:
                u -= weights[s]
                s += 1
        delta = triangular(factors[s], np.random.randn(q), True)
        if rw:
            z = x + (2.38 / math.sqrt(q)) * delta
        else:
            z = modes[s] + scale * math.sqrt(nu / np.random.chisquare(nu)) * delta
        value = 0.
        for i in range(n):
            e = 0.
            for j in range(q):
                e += D[i, j] * z[j]
            if y[i]:
                e = -e
            value -= max(e, 0.) + math.log1p(math.exp(-abs(e)))
        for j in range(1, q):
            value -= 0.5 * R[j] * z[j]**2
        for k in range(m):
            v = P[k] * (z[0] - mu[k])**2
            trial[k] = base[k] - 0.5 * ((df+1)*math.log1p(v/df) if df > 0 else v)
            dist = 0.
            for j in range(q):
                b = 0.
                for h in range(j, q):
                    b += factors[k, h, j] * (z[h] - modes[k, h])
                dist += b*b
            proposal[k] = log_norm[k] - 0.5*(nu+q)*math.log1p(dist/(scale*scale*nu))
        peak, top = trial.max(), proposal.max()
        mass = total = 0.
        for k in range(m):
            trial[k] = math.exp(trial[k] - peak)
            mass += trial[k]
            total += math.exp(proposal[k] - top)
        value += peak + math.log(mass)
        density = top + math.log(total)
        if it == -1 and not (math.isfinite(value) and math.isfinite(density)):
            raise ValueError("Nonfinite initial IMH density")
        if it == -1 or math.log(np.random.random()) < value - lp + (0. if rw else lg - density):
            lp, lg, x = value, density, z
            for k in range(m):
                wt[k] = trial[k] / mass
            if 0 <= it < 200:
                accepted += 1
        if it >= tune:
            out[it - tune] = x[1]
            alloc += wt
    return out, alloc / draws


def _binary_imh(D, y, log_pi, mu, P, weak, bvar, draws, tune, seed, df=0., single=False):
    ids = np.flatnonzero(np.isfinite(log_pi))
    if not len(ids):
        raise ValueError("No active binary prior component")
    R = np.full(D.shape[1], 1. / bvar)
    R[:2] = 0., 1. / weak
    mu, P = mu[ids], P[ids]
    base = log_pi[ids] + 0.5 * np.log(P)
    fits = [_binary_kernel(D, y, R, a, b, df) for a, b in zip(mu, P)]
    modes, factors, values = map(np.stack, zip(*fits))
    logdet = np.log(factors.diagonal(axis1=1, axis2=2)).sum(axis=1)
    evidence = base + values - logdet
    raw = np.exp(evidence - evidence.max())
    weights = 0.98 * raw / raw.sum() + 0.02 / len(ids)
    out, active = _imh_chain(D, y, R, base, mu, P, df, modes, factors, weights,
                             np.log(weights) + logdet, single, draws, tune, seed)
    alloc = np.zeros(len(log_pi))
    alloc[ids] = active
    return out, alloc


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
    if is_binary:
        return _binary_imh(D, y, np.zeros(1), np.array([beta0_mean0]),
                           np.array([beta0_prec0]), weak_theta_var, b_var,
                           n_draws, n_tune, seed, prior_df, True)[0]
    return _continuous_gibbs(
        D, y, is_binary, beta0_mean0, beta0_prec0, prior_df, weak_theta_var, b_var, n_draws, n_tune, seed,
    )


@njit(cache=False, fastmath=True)
def _continuous_gibbs(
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

    # Diagonal prior precisions for theta and b (index 0 = beta0, set per iter).
    P0 = np.empty(q)
    P0[0] = 0.0
    P0[1] = 1.0 / weak_theta_var
    for j in range(2, q):
        P0[j] = 1.0 / b_var
    m0 = np.zeros(q)

    # Initialise phi by ridge-regularised least squares on the working response.
    yw = y
    A0 = DtD.copy()
    for j in range(q):
        A0[j, j] += 1.0
    phi = np.linalg.solve(A0, D.T @ yw)
    resid = y - D @ phi
    sigma = max(np.sqrt(np.sum(resid * resid) / max(n - q, 1)), 1e-2)

    step_sig = 0.2
    acc_sig = tot = 0.0
    theta_out = np.empty(n_draws)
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


# Each integer encodes a subset. Insert the newest element into one block or its own.
def partitions(k):
    if not k:
        yield ()
        return
    bit = 1 << (k - 1)
    for p in partitions(k - 1):
        yield p + (bit,)
        for j, b in enumerate(p):
            yield p[:j] + (b | bit,) + p[j + 1 :]


def _partition_mixture(
    src,
    nC,
    outcome,
    w_mode="budget",
    u_mode="fixed",
    lam=1.0,
    partition_mode="partition",
):
    """Return log masses, means, precisions, subset masks and effective sizes."""
    k = len(src)
    if partition_mode not in ("partition", "flat"):
        raise ValueError("Unknown partition mode")
    if k and partition_mode == "flat":
        mask = np.vstack((np.zeros(k), np.ones(k)))
    else:
        mask = ((np.arange(2**k)[:, None] >> np.arange(k)) & 1).astype(float)
    if not k:
        return np.zeros(1), np.zeros(1), np.array([0.01]), mask, np.empty(0)
    a, v, m = np.array(src).T
    U = (
        (1.0 if outcome == "continuous" else 2.0)
        if u_mode == "fixed"
        else max(0.5, np.sqrt(np.mean(m * v)))
    )
    P = U**-2 + mask @ (1 / v)
    mu = (mask @ (a / v)) / P
    scale = math.sqrt(lam * nC)
    w = scale / (scale + math.sqrt(m.sum())) if w_mode == "budget" else 0.5
    if partition_mode == "flat":
        return np.log([1 - w, w]), mu, P, mask, m
    # Integrate the shared intercept of each block against N(0, U**2).
    quad = (mu / U) ** 2 + np.sum(mask * (a - mu[:, None]) ** 2 / v, axis=1)
    ll = -0.5 * (
        mask @ (np.log(2 * np.pi) + np.log(v)) + np.log(P) + quad
    ) - np.log(U)
    parts = list(partitions(k))
    counts = np.bincount([len(p) for p in parts])
    # The common 1/k factor cancels when normalizing the partition masses.
    lp = np.array([sum(ll[b] for b in p) - math.log(counts[len(p)]) for p in parts])
    pi = np.zeros(len(mask))
    pi[0] = 1 - w
    for p, h in zip(parts, np.exp(lp - np.logaddexp.reduce(lp))):
        for b in p:
            pi[b] += w * h / len(p)
    assert abs(pi.sum() - 1) < 1e-10
    with np.errstate(divide="ignore"):
        return np.log(pi), mu, P, mask, m


@njit(cache=False)
def triangular(L, x, back):
    n = len(x)
    a = x.copy()
    for t in range(n):
        i = n - 1 - t if back else t
        if back:
            for j in range(i + 1, n):
                a[i] -= L[j, i] * a[j]
        else:
            for j in range(i):
                a[i] -= L[i, j] * a[j]
        a[i] /= L[i, i]
    return a


@njit(cache=False)
def _collapsed_log_weights(log_pi, mu, P, q, r):
    v_eff = 1.0 / P + 1.0 / q
    diff = mu - r / q
    return log_pi - 0.5 * np.log(v_eff) - 0.5 * diff * diff / v_eff


@njit(cache=False)
def component(log_pi, mu, P, q, r):
    lw = _collapsed_log_weights(log_pi, mu, P, q, r)
    wt = np.exp(lw - lw.max())
    wt /= wt.sum()
    u = np.random.random()
    s = 0
    while s < len(wt) - 1 and u > wt[s]:
        u -= wt[s]
        s += 1
    return (r + P[s] * mu[s]) / (q + P[s]) + np.random.randn() / np.sqrt(q + P[s]), wt


def _collapsed_gibbs(
    D,
    y,
    is_binary,
    log_pi,
    mu_s,
    P_s,
    mask_mat,
    m_vec,
    weak_theta_var,
    b_var,
    n_draws,
    n_tune,
    seed,
):
    if is_binary:
        out, alloc = _binary_imh(D, y, log_pi, mu_s, P_s, weak_theta_var, b_var,
                                 n_draws, n_tune, seed)
        return out, (alloc @ mask_mat) * m_vec, alloc[1:].sum()
    return _continuous_collapsed_gibbs(
        D, y, is_binary, log_pi, mu_s, P_s, mask_mat, m_vec, weak_theta_var, b_var, n_draws, n_tune, seed,
    )


@njit(cache=False, nogil=True)
def _continuous_collapsed_gibbs(
    D,
    y,
    is_binary,
    log_pi,
    mu_s,
    P_s,
    mask_mat,
    m_vec,
    weak_theta_var,
    b_var,
    n_draws,
    n_tune,
    seed,
):
    np.random.seed(seed)
    n, p = D.shape
    gram = D.T @ D
    rhs = D.T @ y
    phi = np.linalg.solve(gram + np.eye(p), rhs)
    sigma = max(np.sqrt(np.sum((y - D @ phi) ** 2) / max(n - p, 1)), 0.01)
    step = 0.2
    accepted = 0
    out = np.empty(n_draws)
    prob = 0.0
    alloc = np.zeros(len(P_s))
    for it in range(n_draws + n_tune):
        M = gram / sigma**2
        c = rhs / sigma**2
        for j in range(1, p):
            M[j, j] += 1 / (weak_theta_var if j == 1 else b_var)
        L = np.linalg.cholesky(M[1:, 1:])
        d = M[1:, 0].copy()
        bd = triangular(L, triangular(L, d, False), True)
        bc = triangular(L, triangular(L, c[1:], False), True)
        phi[0], wt = component(
            log_pi, mu_s, P_s, max(1e-12, M[0, 0] - d @ bd), c[0] - d @ bc
        )
        phi[1:] = bc - bd * phi[0] + triangular(L, np.random.randn(p - 1), True)
        if not is_binary:
            ssr = np.sum((y - D @ phi) ** 2)
            ls = math.log(sigma)
            lp = -n * ls - 0.5 * ssr / (sigma * sigma) - 0.125 * sigma * sigma + ls
            lsp = ls + step * np.random.normal()
            sp = math.exp(lsp)
            lpp = -n * lsp - 0.5 * ssr / (sp * sp) - 0.125 * sp * sp + lsp
            if math.log(np.random.random() + 1e-300) < lpp - lp:
                sigma = sp
                if it < n_tune:
                    accepted += 1
            if it < n_tune and (it + 1) % 50 == 0:
                step *= (
                    1.15
                    if accepted / 50 > 0.4
                    else (0.85 if accepted / 50 < 0.25 else 1.0)
                )
                accepted = 0
        if it >= n_tune:
            out[it - n_tune] = phi[1]
            alloc += wt
            prob += float(np.sum(wt[1:]))
    # Linear accumulation allows one matrix product after the loop.
    mk = (alloc / n_draws @ mask_mat) * m_vec
    return out, mk, prob / n_draws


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
                _ = lib.gibbs_v2, lib.collapsed_gibbs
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

    _lib.collapsed_gibbs.restype = None
    _lib.collapsed_gibbs.argtypes = [
        _dptr,
        _dptr,
        I,
        I,
        I,
        *([_dptr] * 5),
        I,
        I,
        F,
        F,
        I,
        I,
        ctypes.c_ulonglong,
        _dptr,
        _dptr,
        _dptr,
    ]


def _c_collapsed(D, y, binary, log_pi, mu, P, mask, m, weak, bvar, draws, tune, seed):
    arrays = [
        np.ascontiguousarray(x, dtype=np.float64)
        for x in (D, y, log_pi, mu, P, mask, m)
    ]
    ptr = [x.ctypes.data_as(_dptr) for x in arrays]
    out, mk, prob = np.empty(draws), np.empty(len(m)), ctypes.c_double()
    _lib.collapsed_gibbs(
        *ptr[:2],
        *D.shape,
        binary,
        *ptr[2:],
        len(P),
        len(m),
        weak,
        bvar,
        draws,
        tune,
        seed,
        out.ctypes.data_as(_dptr),
        mk.ctypes.data_as(_dptr),
        ctypes.byref(prob),
    )
    if not np.isfinite(prob.value):
        raise RuntimeError("Collapsed sampler failed")
    return out, mk, prob.value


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
    if is_binary and not np.isfinite(th).all():
        raise RuntimeError("Binary sampler failed")
    return th


class _TrialEstimator(BaseEstimator):
    partition_mode = None
    transport = "ebal"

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
        lam=1.0,
        w_mode="budget",
        u_mode="fixed",
        variance_mode="sandwich",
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

        self.lam = lam
        self.w_mode = w_mode
        self.u_mode = u_mode
        self.variance_mode = variance_mode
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
            dict(
                units=0.0,
                precision=0.0,
                inclusion_prob=0.0,
                transport=self.transport,
                m=0.0,
                muC=np.nan,
                SE=np.nan,
            )
            for _ in src
        ]
        self.unit_shares_ = np.zeros(len(src))
        self.precision_shares_ = np.zeros(len(src))
        self.n_excluded_fit_ = 0
        self.current_fit_failed_ = False
        self.M_ = self.P_H_ = self.mu_H_ = 0.0
        self.mixture_weight_ = None
        self.w_prior_ = self.prob_any_borrow_ = 0.0
        self.u_scale_ = 1.0 if self.outcome == "continuous" else 2.0
        self._ids = []
        if (
            self.variance_mode not in ("sandwich", "model")
            or self.w_mode not in ("budget", "neutral")
            or self.u_mode not in ("fixed", "hist_uip")
            or not np.isfinite(self.lam)
            or self.lam <= 0
        ):
            raise ValueError("Invalid variance, link probability or reference prior")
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
        D = _design(X, Z, center)
        sampler = _c_gibbs if use_c else _gibbs
        Y = np.ascontiguousarray(Y)
        if self.partition_mode:
            ids = self._ids
            hist = [
                (d["muC"], d["SE"] ** 2, d["m"])
                for d in (self.source_diagnostics_[i] for i in ids)
            ]
            mixture = _partition_mixture(
                hist,
                len(controls),
                self.outcome,
                self.w_mode,
                self.u_mode,
                self.lam,
                self.partition_mode,
            )
            self.w_prior_ = -np.expm1(mixture[0][0])
            self.u_scale_ = mixture[2][0] ** -0.5
            collapsed = _c_collapsed if use_c else _collapsed_gibbs

        def draw(seed, prec):
            return sampler(
                D,
                Y,
                self.outcome == "binary",
                self.mu_H_,
                prec,
                0.0,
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
            seeds = [
                tuple(map(int, child.generate_state(3)))
                for child in root.spawn(self.chains)
            ]
            self.chain_seeds_ = [seed for seed, _, _ in seeds]
            if self.partition_mode:
                runs = [
                    collapsed(
                        D,
                        Y,
                        self.outcome == "binary",
                        *mixture,
                        100.0,
                        6.25,
                        draws,
                        tune,
                        seed,
                    )
                    for seed in self.chain_seeds_
                ]
                samples = np.stack([run[0] for run in runs])
            else:
                samples = np.stack(
                    [draw(seed, self.P_H_ or 0.01) for seed in self.chain_seeds_]
                )
            self.component_diagnostics_ = {}
            if self.mixture_weight_ is not None:
                vague = np.stack(
                    [draw(other, 1 / self.vague_sd**2) for _, other, _ in seeds]
                )
                self.component_diagnostics_ = {
                    "informative": diagnostics(samples),
                    "vague": diagnostics(vague),
                }
                uniforms = np.stack(
                    [
                        np.random.default_rng(select).random(draws)
                        for _, _, select in seeds
                    ]
                )
                samples = np.where(uniforms < self.mixture_weight_, samples, vague)
            final = diagnostics(samples)
            checks = [final, *self.component_diagnostics_.values()]
            if self.chains == 1 or all(
                np.isfinite((r, bulk, tail)).all()
                and r <= self.max_rhat
                and min(bulk, tail) >= self.min_ess
                for r, bulk, tail in checks
            ):
                break
            if draws >= 128000:
                raise RuntimeError(
                    f"{self.method} failed convergence at {draws} draws: {checks}"
                )
            self.mcmc_extended_ = True
            draws *= 2
            tune *= 2

        if self.partition_mode:
            units = np.mean([run[1] for run in runs], axis=0)
            self.prob_any_borrow_ = np.mean([run[2] for run in runs])
            self.M_ = units.sum()
            for i, u in zip(ids, units):
                d = self.source_diagnostics_[i]
                inc = u / d["m"]
                d.update(units=u, inclusion_prob=inc, precision=inc / d["SE"] ** 2)
                self.P_H_ += d["precision"]
            if self.M_:
                self.unit_shares_[ids] = units / self.M_
            if self.P_H_:
                for i in ids:
                    self.precision_shares_[i] = (
                        self.source_diagnostics_[i]["precision"] / self.P_H_
                    )
        self.M_k_ = np.array([d["units"] for d in self.source_diagnostics_])
        self.source_weights_ = self.precision_shares_
        if self.partition_mode:
            self.fallback_no_borrow_ = len(ids) == 0
        else:
            self.fallback_no_borrow_ = self.method != "no_borrowing" and self.M_ == 0
        self.n_excluded_fit = self.n_excluded_fit_
        self.fallback_no_borrow = self.fallback_no_borrow_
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
        transport = self.transport
        key = (transport, mode)
        if key not in cache:
            cache[key] = [
                _source(self.outcome, X, x, y, transport, mode, _cache=cache, source_idx=i)
                for i, (x, y) in enumerate(src)
            ]
        for d, s in zip(self.source_diagnostics_, cache[key]):
            d.update(s)
            if self.partition_mode:
                d.pop("r", None)
            self.n_excluded_fit_ += int(s.get("reason") == "fit")
        ids = [i for i, d in enumerate(cache[key]) if "reason" not in d]
        self._ids = ids
        if self.partition_mode or not ids:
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
    transport = "none"


class PoolingEstimator(_TrialEstimator):
    method = "pooling"
    transport = "raw"


class FullBorrowUIPEstimator(_TrialEstimator):
    method = "standard_uip"
    transport = "raw"


class FixedBudgetPSPPEstimator(_TrialEstimator):
    method = "ps_power_prior"


class MatchedAdaptiveMixtureEstimator(_TrialEstimator):
    method = "ps_sam"


class RPSUIPEstimator(_TrialEstimator):
    method = "rps_uip"
    transport = "sbw"
    partition_mode = "partition"


class NoPSUIPEstimator(RPSUIPEstimator):
    method = "no_ps"
    transport = "raw"


class RPSUIPEbalEstimator(RPSUIPEstimator):
    method = "rps_uip_ebal"
    transport = "ebal_strict"


class RPSUIPFlatEstimator(RPSUIPEstimator):
    method = "rps_uip_nopart"
    partition_mode = "flat"


ESTIMATORS = {
    cls.method: cls
    for cls in (
        NoBorrowingEstimator,
        PoolingEstimator,
        FullBorrowUIPEstimator,
        FixedBudgetPSPPEstimator,
        MatchedAdaptiveMixtureEstimator,
        NoPSUIPEstimator,
        RPSUIPEbalEstimator,
        RPSUIPFlatEstimator,
        RPSUIPEstimator,
    )
}


@njit(cache=False)
def check_draws(l, m, p):
    np.random.seed(57)
    a = np.empty(100000)
    for i in range(len(a)):
        a[i] = component(l, m, p, 4.0, 2.0)[0]
    return a


def _verify_math():
    from scipy.integrate import quad

    rng = np.random.default_rng(77)
    g = rng.normal(0.2, size=(400, 3))
    F = np.column_stack((g, g**2 - 1))
    q = _sbw(F)
    e = _balance(F)
    assert (
        abs(q @ F).max() < 1e-6
        and q.min() >= 0
        and abs(q.sum() - 1) < 1e-12
        and kish_ess(q) >= kish_ess(e)
    )
    assert [len(list(partitions(i))) for i in range(4)] == [1, 1, 2, 5]
    l, m, p, *_ = _partition_mixture(
        [(-0.5, 0.05, 20.0), (0.8, 0.04, 25.0)], 50, "continuous", "budget", "fixed"
    )

    def moment(j):
        return quad(
            lambda x: (
                x**j
                * np.exp(-2 * (x - 0.5) ** 2)
                * sum(np.exp(l - 0.5 * p * (x - m) ** 2) * np.sqrt(p))
            ),
            -np.inf,
            np.inf,
        )[0]

    mean = moment(1) / moment(0)
    sd = np.sqrt(moment(2) / moment(0) - mean**2)
    x = check_draws(l, m, p)
    mcse = np.array([x.std(), ((x - x.mean()) ** 2).std() / (2 * x.std())]) / np.sqrt(
        len(x)
    )
    z = abs(np.array([x.mean() - mean, x.std() - sd]) / mcse)
    assert max(z) < 3
    print("SBW residual", abs(q @ F).max(), "quadrature MCSE", z)


def _verify_continuous(sampler):
    """Integrate over log sigma after analytically integrating both coefficients."""
    from scipy.integrate import quad_vec

    D = np.column_stack((np.ones(20), np.repeat([0.0, 1.0], 10)))
    y = np.random.default_rng(145).normal(0.35 + 0.4 * D[:, 1], 0.85)
    mix = _partition_mixture(
        [(-0.4, 0.04, 15.0), (0.6, 0.09, 10.0)], 10, "continuous", "budget", "fixed"
    )
    l, m, p = mix[:3]

    def integrand(t):
        v = np.exp(2 * t)
        moments = np.zeros(3)
        for lp, a, b in zip(l, m, p):
            A = D.T @ D / v + np.diag([b, 0.01])
            c = D.T @ y / v + np.array([b * a, 0.0])
            V = np.linalg.inv(A)
            u = V @ c
            logmass = (
                lp
                - 19 * t
                - v / 8
                + 0.5
                * (np.log(0.01 * b / np.linalg.det(A)) - y @ y / v - b * a * a + c @ u)
            )
            moments += np.exp(logmass) * np.array([1.0, u[1], u[1] ** 2 + V[1, 1]])
        return moments

    z, f, g = quad_vec(integrand, -8, 6, epsabs=1e-20)[0]
    exact = np.array([f / z, np.sqrt(g / z - (f / z) ** 2)])
    x = np.array(
        [
            sampler(D, y, False, *mix, 100.0, 6.25, 30000, 1000, s)[0]
            for s in [
                int(c.generate_state(1)[0])
                for c in np.random.SeedSequence(736).spawn(2)
            ]
        ]
    )
    blocks = x.reshape(120, -1)
    se = np.array(
        [
            blocks.mean(1).std(ddof=1),
            ((blocks - x.mean()) ** 2).mean(1).std(ddof=1) / (2 * x.std()),
        ]
    ) / np.sqrt(len(blocks))
    diff = abs(exact - [x.mean(), x.std()]) / se
    assert max(diff) < 3, diff
    return f" Full continuous chain with unknown sigma gave theta mean {x.mean():.6f} and SD {x.std():.6f} versus {exact[0]:.6f} and {exact[1]:.6f} by quadrature ({diff[0]:.3f} and {diff[1]:.3f} batch MCSE)."


def _verify_binary():
    from scipy.special import roots_legendre

    # Independent integration in control and treated logits (unit Jacobian).
    # Each arm has 10 trials, with 3 and 6 events respectively.
    D = np.column_stack((np.ones(20), np.repeat([0., 1.], 10)))
    y = np.r_[np.arange(10) < 3, np.arange(10) < 6].astype(float)
    pi, mu, P = np.array([.45, .55]), np.array([0., -1.4]), np.array([.25, 9.])
    mix = (np.log(pi), mu, P, np.array([[0.], [1.]]), np.array([20.]))

    def quadrature(order, df=None):
        nodes, w = roots_legendre(order)
        b = 32 * nodes
        p = expit(b)
        control = w * p**3 * (1-p)**7
        treated = w * p**6 * (1-p)**4
        theta = b[None, :] - b[:, None]
        joint = np.outer(control, treated) * np.exp(-theta**2 / 200)
        if df is None:
            prior = pi * np.sqrt(P) * np.exp(-.5 * P * (b[:, None]-mu)**2)
            mass = joint.sum(axis=1) @ prior
            prob = mass[1] / mass.sum()
            joint *= prior.sum(axis=1)[:, None]
        else:
            v = P[1] * (b - mu[1])**2
            joint *= ((1+v/df)**(-.5*(df+1)) if df else np.exp(-.5*v))[:, None]
        joint /= joint.sum()
        mean = (joint * theta).sum()
        sd = np.sqrt((joint * (theta-mean)**2).sum())
        return np.array([mean, sd, 20*prob, prob] if df is None else [mean, sd])

    def summary(rows):
        # Independent chains as batches. Pool raw moments before computing SD.
        a = np.asarray(rows)
        avg = a.mean(axis=0)
        sd = np.sqrt(avg[1] - avg[0]**2)
        a[:, 1] = (a[:, 1] - 2*avg[0]*a[:, 0]) / (2*sd)
        avg[1] = sd
        return avg, a.std(axis=0, ddof=1) / np.sqrt(len(a))

    backends = (("c", _c_collapsed, _c_gibbs), ("python", _collapsed_gibbs, _gibbs))
    for df in (None, 0., 4.):
        ref = quadrature(1280, df)
        np.testing.assert_allclose(ref, quadrature(1024, df), atol=1e-11, rtol=0)
        for name, sampler, single in backends:
            rows = []
            for seed in range(128):
                args = (100., 6.25, 16000, 250, seed)
                if df is None:
                    x, units, prob = sampler(D, y, True, *mix, *args)
                    rows.append([x.mean(), np.mean(x*x), units.sum(), prob])
                else:
                    x = single(D, y, True, mu[1], P[1], df, *args)
                    rows.append([x.mean(), np.mean(x*x)])
            avg, se = summary(rows)
            z = np.abs(avg-ref)/se
            print("binary quadrature", name, df, ref, avg, "MCSE multiples", z)
            assert np.all(z < 2)

    # Conflicting precise sources produce separated intercept modes.
    rng = np.random.default_rng(352)
    X = rng.normal(size=(40, 6))
    Z = np.repeat([0., 1.], 20)
    Y = np.tile([0., 1.], 20)
    hist = [(X, Y), (X, Y)]
    cache = {("sbw", "sandwich"): [
        dict(muC=-.85, SE=.07, m=60.), dict(muC=.85, SE=.07, m=90.)]}
    results = []
    for name, sampler, _ in backends:
        rows = []
        for seed in range(128):
            fit = RPSUIPEstimator("binary", backend=name, chains=2, draws=32000,
                                  tune=300, random_state=seed, lam=100.).fit(
                                      X, Z, Y, hist, _cache=cache)
            assert np.all(fit.M_k_ > 0)
            rows.append([fit.theta_mean_, np.mean(fit.samples_**2), fit.M_,
                         fit.prob_any_borrow_])
        results.append(summary(rows))
        tiny = (np.array([0., math.log(1e-18)]), np.zeros(2), np.ones(2),
                np.array([[0.], [1.]]), np.array([20.]))
        _, units, prob = sampler(D, y, True, *tiny, 100., 6.25, 100, 20, 7)
        assert math.isclose(prob, 1e-18) and math.isclose(units[0], 2e-17)
        conflict = (np.log(pi), np.array([0., -200.]), np.array([1., 1e5]), *mix[3:])
        x, units, prob = sampler(D, y, True, *conflict, 100., 6.25, 500, 100, 7)
        assert np.isfinite(x).all() and units[0] == prob == 0
    (a, sa), (b, sb) = results
    z = np.abs(a-b)/np.hypot(sa, sb)
    print("binary conflict", a, b, "combined MCSE multiples", z)
    assert np.all(z < 2)


def _verify_numerics():
    from unittest.mock import patch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(81)
    x = rng.normal(size=(200, 4))
    target = rng.normal(0.2, size=(150, 4))
    z = StandardScaler().fit_transform(np.vstack((target, x)))
    # Tighten the reference stopping tolerance to compare objective minimizers.
    ref = LogisticRegression(C=1., solver="lbfgs", tol=1e-12, max_iter=1000)
    ref.fit(z, np.arange(len(z)) < len(target))
    with patch.object(LogisticRegression, "fit", side_effect=AssertionError):
        prob, _ = _fit_ps_l2(target, x)
    err = abs(prob - ref.predict_proba(z)[:, 1]).max()
    assert err < 1e-6, err
    print(f"PS vs sklearn max error {err:.3g}")
    g = x - target.mean(0)
    F = np.column_stack((g, g**2 - target.var(0)))
    for solver, method in ((_sbw, "L-BFGS-B"), (_balance, "BFGS")):
        with patch(__name__ + ".minimize", side_effect=AssertionError):
            q = solver(F)
        err = abs(q - solver(F, fast=False)).max()
        assert err < 1e-7, err
        print(f"{solver.__name__} vs {method} max error {err:.3g}")


    _verify_binary()
    # With negligible precision all partitions have equal likelihood.
    lp = _partition_mixture([(0., 1e20, 20.)] * 3, 15, "continuous")[0]
    mass = np.exp(lp)
    w = math.sqrt(15) / (math.sqrt(15) + math.sqrt(60))
    assert np.isclose(mass[0], 1 - w)
    # A pair occurs in one two-block partition. Singletons also occur in the split.
    assert np.isclose(mass[7] / w, 1 / 3)
    assert np.allclose(2 * mass[[3, 5, 6]] / w, 1 / 9)
    assert np.allclose(3 * (mass[[1, 2, 4]] - mass[[6, 5, 3]]) / w, 1 / 3)

    rng = np.random.default_rng(81)
    X = rng.normal(size=(400, 2))
    Z = np.repeat([0., 1.], 200)
    Y = rng.normal(0., 0.1, len(Z))
    D = np.column_stack((np.ones(len(Z)), Z))
    # Identical components leave posterior odds equal to prior odds.
    tiny = (np.array([0., math.log(1e-18)]), np.zeros(2), np.ones(2),
            np.array([[0.], [1.]]), np.array([20.]))
    for backend, sampler in (("c", _c_collapsed), ("python", _collapsed_gibbs)):
        _, units, prob = sampler(D, Y, False, *tiny, 100., 6.25, 32, 20, 7)
        assert units.sum() > 0 and math.isclose(prob, 1e-18)
        model = RPSUIPEstimator("continuous", backend=backend, chains=1, draws=32, tune=20)
        cache = {("sbw", "sandwich"): [dict(muC=-6., SE=0.01, m=200.)]}
        model.fit(X, Z, Y, [(X[:200], Y[:200] - 6)], _cache=cache)
        assert model._ids == [0] and model.M_ == 0 and not model.fallback_no_borrow_
        model.fit(X, Z, Y, [])
        assert model.fallback_no_borrow_

    lw = _collapsed_log_weights(np.zeros(1), np.ones(1), np.array([1e18]), 20., 20.)
    assert abs(lw[0] - 0.5 * np.log(20.0)) < 1e-10
    _lib.verify_numerics.argtypes = []
    _lib.verify_numerics.restype = ctypes.c_int
    assert _lib.verify_numerics() == 1
    print("Extreme-precision log weights passed (Python and C)")


def verify():
    from run_studies import build_scenario_ctrl

    assert _lib is not None
    _verify_numerics()
    _verify_math()
    src = [(-0.2, 0.04, 20.0), (0.5, 0.09, 10.0)]
    for mode in ("flat", "partition"):
        lp, mu, P, mask, m = _partition_mixture(
            src, 10, "binary", lam=2.0, partition_mode=mode
        )
        assert np.isclose(np.exp(lp[0]), math.sqrt(30) / (math.sqrt(20) + math.sqrt(30))) and np.isclose(P[0], 0.25)
        assert len(lp) == (2 if mode == "flat" else 4)
        assert np.all(mask[0] == 0) and np.all(mask[-1] == 1)
        assert np.isclose(np.exp(lp).sum(), 1.0)
    lp, _, P, _, _ = _partition_mixture(src, 10, "continuous", "neutral", "hist_uip")
    assert np.isclose(np.exp(lp[0]), 0.5) and np.isclose(1 / P[0], 0.85)
    for sampler in (_c_collapsed, _collapsed_gibbs):
        print(sampler.__name__, _verify_continuous(sampler))
    mix = _partition_mixture([(0.0, 0.1, 10.0)] * 8, 80, "continuous")
    assert len(mix[0]) == 256 and np.isclose(np.exp(mix[0][0]), 0.5)
    D = np.column_stack((np.ones(20), np.repeat([0.0, 1.0], 10)))
    _, units, prob = _c_collapsed(
        D, np.arange(20.0), False, *mix, 100.0, 6.25, 100, 100, 7
    )
    assert 0 <= prob <= 1 and np.all((units >= 0) & (units <= 10))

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
            m = cls(oc, backend="c", chains=2, draws=1000, tune=1000).fit(*args)
            assert np.isfinite([m.theta_mean_, m.rhat_, m.ess_bulk_, m.ess_tail_]).all()
            assert (
                len(set(m.chain_seeds_)) == 2 and len(np.unique(m.chains_, axis=0)) == 2
            )
            assert m.rhat_ <= 1.01 and min(m.ess_bulk_, m.ess_tail_) >= 400
            print(oc, cls.method, m.rhat_, m.ess_bulk_, m.ess_tail_)
        for cls in (RPSUIPEstimator,):
            a, b = [
                cls(oc, backend=backend, draws=6000, tune=500, chains=2).fit(*args)
                for backend in ("c", "python")
            ]
            assert a.P_H_ > 0 and abs(a.M_ / b.M_ - 1) < 0.03
            print(
                "parity",
                a.M_,
                b.M_,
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
