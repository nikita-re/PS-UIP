"""Reproduce the PS-UIP simulation grids and ACTG175 analysis."""

import argparse
import math
import os
import urllib.request
from pathlib import Path
from typing import Dict, List

for name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(name, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from methods import ESTIMATORS

P_COVARIATES = 6
AR1_RHO = 0.3
CONT_BETA0 = 0.0
CONT_BETA = [0.5, 0.4, 0.3, 0.2, 0.2, 0.1]
CONT_SIGMA = 1.0
BIN_BETA0 = -0.5
BIN_BETA = [0.6, 0.5, 0.4, 0.3, 0.3, 0.2]
K_SOURCES = 3


def make_ar1_cov(p: int = None, rho: float = None) -> np.ndarray:
    """AR(1) covariance matrix Sigma with Sigma_ij = rho ** |i - j|."""
    p = P_COVARIATES if p is None else p
    rho = AR1_RHO if rho is None else rho
    idx = np.arange(p)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


# Control-borrowing scenarios, grouped into three regimes of agreement between the
# historical and the current controls:
#   IDEAL      (I)      : exchangeable sources, borrowing should help and cost nothing;
#   REALISTIC  (R1, R2) : moderate heterogeneity, the everyday external-control case
#                         where naive borrowing already starts to mislead but selective
#                         borrowing still extracts information;
#   STRESS     (S1..S3) : large conflict, where borrowing should collapse to no borrow.
# mu = covariate-shift mean, u = control-outcome drift (continuous additive / binary
# log-odds), nl = omitted outcome nonlinearity nl*(X1^2-1) (a functional-form
# misspecification the linear analysis model cannot represent), split = fraction of the
# historical pool in each source.
_EQUAL = [1 / 3, 1 / 3, 1 / 3]
SCENARIOS_CTRL = {
    # ---- Ideal ----
    "I": {
        "mu": [0.0, 0.0, 0.0],
        "u": {"continuous": [0.0, 0.0, 0.0], "binary": [0.0, 0.0, 0.0]},
        "split": _EQUAL,
        "regime": "Ideal",
        "desc": "Exchangeable controls.",
    },
    # ---- Realistic (moderate heterogeneity) ----
    # R1: moderate covariate shift with a mild outcome misspecification. Covariate
    # adjustment alone removes a pure linear shift, so the discriminating, realistic
    # case is misspecification: a non-transporting fit averages the omitted curvature
    # over the shifted region and is biased, while the PS fit transports to the current
    # region and stays robust, so it keeps borrowing where the others must not.
    "R1": {
        "mu": [0.4, 0.7, 1.0],
        "u": {"continuous": [0.0, 0.0, 0.0], "binary": [0.0, 0.0, 0.0]},
        "nl": [0.3, 0.3, 0.3],
        "split": _EQUAL,
        "regime": "Realistic",
        "desc": "Moderate covariate shift with outcome misspecification.",
    },
    # R2: heterogeneous covariate shift with misspecification. The sources differ from
    # the current population to varying degrees, from mildly to strongly dissimilar,
    # with the same omitted nonlinearity. The membership PS transports each by its own
    # overlap, so borrowing is kept where it is safe and trimmed where it is not.
    "R2": {
        "mu": [0.3, 0.8, 1.3],
        "u": {"continuous": [0.0, 0.0, 0.0], "binary": [0.0, 0.0, 0.0]},
        "nl": [0.3, 0.3, 0.3],
        "split": _EQUAL,
        "regime": "Realistic",
        "desc": "Heterogeneous covariate shift with misspecification.",
    },
    # ---- Stress (large conflict) ----
    # S1: a large shared positive control drift, as when the standard of care has
    # improved so the historical controls fare worse than the concurrent controls.
    "S1": {
        "mu": [0.0, 0.0, 0.0],
        "u": {"continuous": [0.4, 0.6, 0.9], "binary": [0.5, 0.8, 1.1]},
        "split": _EQUAL,
        "regime": "Stress",
        "desc": "Large positive outcome drift.",
    },
    # S2: an adversarial, strongly dissimilar and lower-risk source that is also the
    # largest of the three, plus a misspecification.
    "S2": {
        "mu": [0.8, 1.2, 1.6],
        "u": {"continuous": [-0.4, -0.6, -0.9], "binary": [-0.5, -0.8, -1.1]},
        "nl": [0.3, 0.3, 0.3],
        "split": [0.2, 0.2, 0.6],
        "regime": "Stress",
        "desc": "Adversarial dissimilar lower-risk sources.",
    },
    # S3: a large shared negative control drift, which biases the control mean down and
    # the treatment effect up, the direction that inflates the type-I error.
    "S3": {
        "mu": [0.0, 0.0, 0.0],
        "u": {"continuous": [-0.4, -0.6, -0.9], "binary": [-0.5, -0.8, -1.1]},
        "split": _EQUAL,
        "regime": "Stress",
        "desc": "Large negative outcome drift (type-I stress).",
    },
}
ALL_SCEN_CTRL = ["I", "R1", "R2", "S1", "S2", "S3"]


def _split_sizes(n_total: int, split: List[float]) -> List[int]:
    raw = [int(round(f * n_total)) for f in split]
    raw[-1] += n_total - sum(raw)
    return raw


def generate_current_rct(outcome, theta, nT, nC, rng) -> Dict:
    """Current two-arm RCT with randomized allocation (nT treated, nC control)."""
    p = P_COVARIATES
    Sig = make_ar1_cov()
    n = nT + nC
    X = rng.multivariate_normal(np.zeros(p), Sig, size=n)
    Z = np.concatenate([np.ones(nT), np.zeros(nC)])
    rng.shuffle(Z)
    if outcome == "continuous":
        b0, b = CONT_BETA0, np.asarray(CONT_BETA)
        Y = b0 + theta * Z + X @ b + rng.normal(0, CONT_SIGMA, n)
    else:
        b0, b = BIN_BETA0, np.asarray(BIN_BETA)
        Y = rng.binomial(1, _sigmoid(b0 + theta * Z + X @ b)).astype(float)
    return {
        "X": X,
        "Z": Z,
        "Y": Y,
        "nT": nT,
        "nC": nC,
        "X_C": X[Z == 0],
        "Y_C": Y[Z == 0],
        "X_T": X[Z == 1],
        "Y_T": Y[Z == 1],
    }


def generate_historical_control(outcome, n_k, mu_k, u_k, rng, nl_k=0.0) -> Dict:
    """One CONTROL-only historical source with covariate shift mu_k, outcome
    drift u_k, and an optional omitted nonlinearity nl_k. The nonlinear term
    nl_k * (X1^2 - 1) is centered (E[X1^2] = 1) so it does not act as a pure
    intercept shift; it is a functional-form misspecification that the linear
    analysis model cannot represent."""
    p = P_COVARIATES
    Sig = make_ar1_cov()
    X = rng.multivariate_normal(np.full(p, mu_k), Sig, size=n_k)
    g = nl_k * (X[:, 0] ** 2 - 1.0) if nl_k else 0.0
    if outcome == "continuous":
        b0, b = CONT_BETA0, np.asarray(CONT_BETA)
        Y = b0 + u_k + g + X @ b + rng.normal(0, CONT_SIGMA, n_k)
    else:
        b0, b = BIN_BETA0, np.asarray(BIN_BETA)
        Y = rng.binomial(1, _sigmoid(b0 + u_k + g + X @ b)).astype(float)
    return {"X": X, "Y": Y, "n": n_k}


def build_scenario_ctrl(
    scenario,
    outcome,
    theta,
    nT,
    nC,
    RH,
    rng,
    u_override=None,
    mu_override=None,
    nl_override=None,
) -> Dict:
    """Build one current RCT + K historical control sources for a scenario. The
    optional u_override / mu_override / nl_override (length-K lists) replace the
    scenario's control-outcome drift / covariate-shift means / omitted nonlinearity,
    used by the conflict-magnitude sweep and scenario-tuning experiments."""
    spec = SCENARIOS_CTRL[scenario]
    nC_pool = RH * nC
    sizes = _split_sizes(nC_pool, spec["split"])
    nl = nl_override if nl_override is not None else spec.get("nl", [0.0] * K_SOURCES)
    mu = mu_override if mu_override is not None else spec["mu"]
    u = u_override if u_override is not None else spec["u"][outcome]
    cur = generate_current_rct(outcome, theta, nT, nC, rng)
    sources = []
    for k in range(K_SOURCES):
        sources.append(
            generate_historical_control(outcome, sizes[k], mu[k], u[k], rng, nl_k=nl[k])
        )
    return {"current": cur, "historical_controls": sources}


METHOD_SETS = {
    "main": ["no_borrowing", "pooling", "standard_uip", "ps_power_prior", "ps_uip_c"],
    "ablation": [
        "no_borrowing",
        "standard_uip",
        "ps_power_prior",
        "ps_uip_c",
        "ps_uip_psonly",
        "ps_sam",
    ],
    "all": [
        "no_borrowing",
        "pooling",
        "standard_uip",
        "ps_power_prior",
        "ps_uip_c",
        "ps_uip_psonly",
        "ps_sam",
    ],
}
THETA = {"continuous": [0.0, 0.4], "binary": [0.0, math.log(1.8)]}
DELTAS = [-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]
SETTINGS = [
    ("c0.5", 0.5, "exp"),
    ("default", 1.0, "exp"),
    ("c2.0", 2.0, "exp"),
    ("invT", 1.0, "invT"),
]


def replicate(mode, outcome, scenario, theta, idx, quick):
    sweep = mode == "sweep"
    base = 20260629 if sweep else 20260627
    rng = np.random.default_rng(np.random.SeedSequence([base, idx]))
    sizes = (120, 60, 5) if mode == "second_cell" else (100, 100, 3)
    overrides = dict(mu_override=[0.0] * 3, u_override=[scenario] * 3) if sweep else {}
    data = build_scenario_ctrl(
        "I" if sweep else scenario, outcome, theta, *sizes, rng, **overrides
    )
    cur = data["current"]
    length = 400 if sweep else 300
    options = [(m, m, {}) for m in METHOD_SETS.get(mode, METHOD_SETS["main"])]
    if sweep:
        options = options[2:]
    if mode == "sensitivity":
        options = options[:1] + [
            (label, "ps_uip_c", dict(rho_c=c, decay=shape))
            for label, c, shape in SETTINGS
        ]
    rows = []
    for j, (label, key, kwargs) in enumerate(options):
        seed = int(np.random.SeedSequence([base, idx, j]).generate_state(1)[0])
        model = ESTIMATORS[key](
            outcome,
            random_state=seed,
            draws=32 if quick else length,
            tune=20 if quick else length,
            **kwargs,
        )
        model.fit(cur["X"], cur["Z"], cur["Y"], data["historical_controls"])
        rows.append(
            dict(
                outcome=outcome,
                scenario=scenario,
                theta_true=theta,
                method=label,
                failed=0,
                decision=model.decision_,
                ci_lo=model.ci_[0],
                ci_hi=model.ci_[1],
                theta_mean=model.theta_mean_,
                M_mean=model.M_,
                rhat=np.nan,
            )
        )
    return rows


def aggregate(raw):
    out = []
    for (oc, sc, th, m), g in raw.groupby(
        ["outcome", "scenario", "theta_true", "method"]
    ):
        ok = g[g["failed"].fillna(0).astype(int) == 0]
        R = len(ok)
        if R == 0:
            continue
        dec = ok["decision"].astype(float).mean()
        err = ok["theta_mean"].astype(float) - th
        cov = ((ok["ci_lo"] <= th) & (th <= ok["ci_hi"])).astype(float).mean()
        out.append(
            {
                "outcome": oc,
                "scenario": sc,
                "theta_true": round(th, 4),
                "method": m,
                "R": R,
                "decision": dec,
                "decision_mcse": math.sqrt(max(dec * (1 - dec), 0) / R),
                "coverage": cov,
                "coverage_mcse": math.sqrt(max(cov * (1 - cov), 0) / R),
                "bias": float(err.mean()),
                "rmse": float(np.sqrt((err**2).mean())),
                "mean_M": float(ok["M_mean"].astype(float).mean()),
                "mean_rhat": float(ok["rhat"].astype(float).mean()),
            }
        )
    return pd.DataFrame(out)


def simulate(mode, args):
    scenarios = DELTAS if mode == "sweep" else ALL_SCEN_CTRL
    if args.quick:
        scenarios = scenarios[:1]
    reps = 1 if args.quick else args.reps
    cells = [(o, s, t) for o in THETA for s in scenarios for t in THETA[o]]
    rows = Parallel(n_jobs=1 if args.quick else args.n_jobs)(
        delayed(replicate)(mode, *cell, i * reps + j, args.quick)
        for i, cell in enumerate(cells)
        for j in range(reps)
    )
    df = aggregate(pd.DataFrame([r for block in rows for r in block]))
    if mode == "sweep":
        df = df.rename(columns={"scenario": "delta"})[
            [
                "outcome",
                "delta",
                "theta_true",
                "method",
                "R",
                "decision",
                "rmse",
                "bias",
            ]
        ]
    if mode == "sensitivity":
        df = df.rename(columns={"method": "setting"})[
            [
                "outcome",
                "scenario",
                "theta_true",
                "setting",
                "R",
                "decision",
                "decision_mcse",
                "rmse",
                "bias",
                "mean_M",
            ]
        ]
    name = dict(
        primary="summary", second_cell="summary_nc60rh5", ablation="summary_ablation"
    ).get(mode, mode)
    save(df, args.out_dir, name)


def save(df, folder, name):
    path = folder / f"psuipc_{name}.csv"
    df.to_csv(path, index=False)
    print(path, len(df), "rows")


DATA_URL = "https://raw.githubusercontent.com/cran/speff2trial/master/data/ACTG175.txt"
COVS = ["age", "wtkg", "karnof", "cd40", "cd80", "symptom"]  # p = 6 covariates
SEED = 20260701
NC_CUR, NT_CUR = 50, 100  # current-trial control and treatment sizes
SRC_CAP = 150  # cap per external source


def _fetch(path):
    """Download ACTG175 robustly (full read), validating the row count."""
    with urllib.request.urlopen(DATA_URL, timeout=60) as resp:
        text = resp.read().decode("utf-8")
    if text.count("\n") < 2000:
        raise RuntimeError("ACTG175 download looks truncated; retry")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def load(path):
    if not path.exists():
        _fetch(path)
    df = (
        pd.read_csv(path, sep=r"\s+")
        .dropna(subset=COVS + ["cd420", "arms", "strat"])
        .copy()
    )
    ymu, ysd = df["cd420"].mean(), df["cd420"].std()
    df["Yz"] = (df["cd420"] - ymu) / ysd
    for c in COVS[:5]:  # standardize the continuous covariates
        df[c] = (df[c] - df[c].mean()) / df[c].std()
    return df, ymu, ysd


def _xy(df, idx):
    d = df.loc[idx]
    return d[COVS].to_numpy(float), d["Yz"].to_numpy(float)


def gold_standard(df):
    """Reference effect estimated from the FULL trial: all ZDV-monotherapy controls
    versus all ZDV+ddI treated, covariate-adjusted. Serves as the truth the small
    current trial plus borrowing should recover."""
    import statsmodels.api as sm

    d = df[df.arms.isin([0, 1])].copy()
    d["Z"] = (d.arms == 1).astype(float)
    X = sm.add_constant(d[["Z"] + COVS].to_numpy(float))
    return float(sm.OLS(d["Yz"].to_numpy(float), X).fit().params[1])


def build(df, rng=None, adversarial=False):
    """Build the current trial and three external control sources.

    The default ("friendly") configuration uses two held-out ZDV-monotherapy sources
    (the current control regimen; compatible) and one ddI-monotherapy source (a
    different regimen; conflicting). The "adversarial" configuration reverses the
    majority, one compatible ZDV-monotherapy source and two conflicting ddI-monotherapy
    sources, to test the method where most external controls are in conflict.
    """
    if rng is None:
        rng = np.random.default_rng(SEED)
    ctrl = df[df.arms == 0]  # ZDV monotherapy = control regimen
    trt = df[df.arms == 1]  # ZDV + ddI = treatment regimen
    ddi = df[df.arms == 3]  # ddI monotherapy = a different control regimen (conflict)
    cur_c = rng.choice(ctrl.index, size=NC_CUR, replace=False)
    cur_t = rng.choice(trt.index, size=NT_CUR, replace=False)
    ext = ctrl.drop(index=cur_c)

    Xc, Yc = _xy(df, cur_c)
    Xt, Yt = _xy(df, cur_t)
    cur = {
        "X": np.vstack([Xt, Xc]),
        "Z": np.r_[np.ones(NT_CUR), np.zeros(NC_CUR)],
        "Y": np.r_[Yt, Yc],
        "X_C": Xc,
        "Y_C": Yc,
        "X_T": Xt,
        "Y_T": Yt,
        "nT": NT_CUR,
        "nC": NC_CUR,
    }

    def take(idx):
        idx = np.asarray(idx)
        if len(idx) > SRC_CAP:
            idx = rng.choice(idx, size=SRC_CAP, replace=False)
        Xs, Ys = _xy(df, idx)
        return {"X": Xs, "Y": Ys, "n": len(idx)}

    zdv = rng.permutation(ext.index.to_numpy())
    ddi_idx = rng.permutation(ddi.index.to_numpy())
    if not adversarial:
        h = len(zdv) // 2
        srcs = [take(zdv[:h]), take(zdv[h:]), take(ddi_idx)]
        labels = ("ZDV-mono A", "ZDV-mono B", "ddI-mono")
    else:
        h = len(ddi_idx) // 2
        srcs = [take(zdv), take(ddi_idx[:h]), take(ddi_idx[h:])]
        labels = ("ZDV-mono", "ddI-mono A", "ddI-mono B")
    return cur, srcs, labels


def application(args):
    df, _, _ = load(args.data_path)
    theta = gold_standard(df)
    keys = ["no_borrowing", "standard_uip", "ps_power_prior", "ps_uip_c"]

    def fit(key, cur, sources, seed, length):
        model = ESTIMATORS[key](
            draws=length, tune=length, random_state=seed, backend="numba"
        )
        return model.fit(cur["X"], cur["Z"], cur["Y"], sources)

    cur, sources, labels = build(df)
    model = fit("ps_uip_c", cur, sources, 7, 1000)
    rep = pd.DataFrame(model.source_diagnostics_)
    rep["source"] = labels
    rep["seed"] = SEED
    rep["theta_star"] = theta
    rep["theta_mean"] = model.theta_mean_
    rep["weight"] = model.source_weights_
    print(rep[["source", "rho", "units", "theta_star"]])
    save(rep, args.out_dir, "application_rep")
    rows = []
    for count in (1, 2):
        errors = {k: [] for k in keys}
        widths = {k: [] for k in keys}
        for i in range(30):
            cur, sources, _ = build(df, np.random.default_rng(1000 + i), count == 2)
            for k in keys:
                model = fit(k, cur, sources, 100 + i, 800)
                errors[k].append(abs(model.theta_mean_ - theta))
                widths[k].append(model.ci_[1] - model.ci_[0])
        for k in keys:
            rows.append(
                dict(
                    method=k,
                    ddi_sources=count,
                    theta_star=theta,
                    splits=30,
                    error_mean=np.mean(errors[k]),
                    error_sd=np.std(errors[k]),
                    width_mean=np.mean(widths[k]),
                    width_sd=np.std(widths[k]),
                )
            )
    save(pd.DataFrame(rows), args.out_dir, "application_summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = [
        "primary",
        "second_cell",
        "ablation",
        "sweep",
        "sensitivity",
        "application",
    ]
    for mode in modes + ["all", "quick"]:
        parser.add_argument("--" + mode.replace("_", "-"), action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--data-path", type=Path, default=Path("ACTG175.txt"))
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    selected = [m for m in modes if args.all or getattr(args, m)]
    if args.quick and not selected:
        selected = ["primary"]
    if not selected:
        parser.error("Select a study or --quick")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for mode in selected:
        if mode == "application":
            application(args)
        else:
            simulate(mode, args)


if __name__ == "__main__":
    main()
