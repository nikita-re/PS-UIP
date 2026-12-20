"""Reproduce the rPS-UIP simulation grids and ACTG175 analysis."""

import argparse
import hashlib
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
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linprog
from methods import ESTIMATORS, RPSUIPEstimator, _source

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


# Covariate shifts, endpoint-specific intercept drift and omitted curvature.
_EQUAL = [1 / 3] * 3
_ZERO = {"continuous": [0.0] * 3, "binary": [0.0] * 3}
_CURVATURE = {"continuous": [0.35] * 3, "binary": [0.50] * 3}
SCENARIOS_CTRL = {
    "I": dict(mu=[0.0] * 3, u=_ZERO, split=_EQUAL, regime="Ideal"),
    "R1": dict(mu=[0.5, 0.8, 1.1], u=_ZERO, nl=_CURVATURE, split=_EQUAL, regime="Realistic"),
    "R2": dict(mu=[0.3, 0.9, 1.5], u=_ZERO, nl=_CURVATURE, split=_EQUAL, regime="Realistic"),
    "S1": dict(
        mu=[0.0] * 3,
        u={"continuous": [0.30, 0.45, 0.65], "binary": [0.50, 0.80, 1.10]},
        split=_EQUAL, regime="Stress",
    ),
    "S2": dict(
        mu=[0.8, 1.2, 1.6],
        u={"continuous": [-0.40, -0.60, -0.90], "binary": [-0.50, -0.80, -1.10]},
        nl=_CURVATURE, split=[0.2, 0.2, 0.6], regime="Stress",
    ),
    "S3": dict(
        mu=[0.0] * 3,
        u={"continuous": [-0.25, -0.35, -0.45], "binary": [-0.50, -0.80, -1.10]},
        split=_EQUAL, regime="Stress",
    ),
    "S4": dict(
        mu=[0.0] * 3,
        u={"continuous": [0.0, 0.0, -0.80], "binary": [0.0, 0.0, -1.20]},
        split=_EQUAL, regime="Stress",
    ),
    "S5": dict(
        mu=[0.0] * 3,
        u={"continuous": [0.0, -0.50, -0.80], "binary": [0.0, -0.80, -1.20]},
        split=_EQUAL, regime="Stress",
    ),
}
ALL_SCEN_CTRL = list(SCENARIOS_CTRL)
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def method_seed(base, idx, key):
    digest = hashlib.blake2s(key.encode(), digest_size=4).digest()
    return int(
        np.random.SeedSequence(
            [base, idx, int.from_bytes(digest, "little")]
        ).generate_state(1)[0]
    )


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
    """Center both quadratic terms under the concurrent control distribution."""
    p = P_COVARIATES
    Sig = make_ar1_cov()
    X = rng.multivariate_normal(np.full(p, mu_k), Sig, size=n_k)
    g = nl_k * ((X[:, 0] ** 2 - 1.0) + (X[:, 1] ** 2 - 1.0)) if nl_k else 0.0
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
    if isinstance(nl, dict):
        nl = nl[outcome]
    mu = mu_override if mu_override is not None else spec["mu"]
    u = u_override if u_override is not None else spec["u"][outcome]
    cur = generate_current_rct(outcome, theta, nT, nC, rng)
    sources = []
    for k in range(K_SOURCES):
        sources.append(
            generate_historical_control(outcome, sizes[k], mu[k], u[k], rng, nl_k=nl[k])
        )
    return {"current": cur, "historical_controls": sources}


MAIN_METHODS = tuple(ESTIMATORS)
SECOND_CELL_METHODS = (
    "no_borrowing",
    "standard_uip",
    "ps_power_prior",
    "ps_sam",
    "rps_uip",
)
SWEEP_METHODS = SECOND_CELL_METHODS[1:]
PILOT = SECOND_CELL_METHODS
PILOT_LABELS = dict(zip(PILOT, ("NB", "UIP", "PS-PP", "PS-AM", "rPS-UIP")))
METHOD_SETS = {
    "main": MAIN_METHODS,
    "primary": MAIN_METHODS,
    "ablation": MAIN_METHODS,
    "second_cell": SECOND_CELL_METHODS,
    "sweep": SWEEP_METHODS,
    "pilot": PILOT,
    "pilot60": PILOT,
}
THETA = {"continuous": [0.0, 0.4], "binary": [0.0, math.log(1.8)]}
DELTAS = [-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]
SENSITIVITY_SETTINGS = (
    ("no_borrowing", "no_borrowing", {}),
    ("lam0.5", "rps_uip", dict(lam=0.5)),
    ("default", "rps_uip", dict(lam=1.0)),
    ("lam2.0", "rps_uip", dict(lam=2.0)),
    ("neutral", "rps_uip", dict(w_mode="neutral")),
    ("hist_uip", "rps_uip", dict(u_mode="hist_uip")),
    ("model", "rps_uip", dict(variance_mode="model")),
)


def _diagnostic_stats(rhat, bulk, tail):
    return dict(
        max_rhat=np.max(rhat),
        min_ess_bulk=np.min(bulk),
        min_ess_tail=np.min(tail),
        n_rhat_gt_1_01=int(np.sum(rhat > 1.01)),
        n_ess_bulk_lt_400=int(np.sum(bulk < 400)),
        n_ess_tail_lt_400=int(np.sum(tail < 400)),
    )


def _summary(group):
    return _diagnostic_stats(group.rhat, group.ess_bulk, group.ess_tail)


def _fit_info(model):
    info = dict(
        chains=model.chains, tune=model.tune_, draws_per_chain=model.draws_,
        retained_draws=model.samples_.size, mcmc_extended=model.mcmc_extended_,
        rhat=model.rhat_, ess_bulk=model.ess_bulk_, ess_tail=model.ess_tail_,
    )
    info.update(M_total=model.M_, P_total=model.P_H_)
    if model.partition_mode:
        info.update(w_prior=model.w_prior_, prob_any_borrow=model.prob_any_borrow_)
    for k, d in enumerate(model.source_diagnostics_):
        info[f"u{k}"] = d["units"]
        info[f"unit_share{k}"] = model.unit_shares_[k]
        if model.partition_mode:
            info[f"inc_prob{k}"] = d["inclusion_prob"]
            info[f"m{k}"] = d["m"]
    for component, diagnostics in model.component_diagnostics_.items():
        for key, value in zip(("rhat", "ess_bulk", "ess_tail"), diagnostics):
            info[f"{component}_{key}"] = value
    return info


def _study_data(mode, outcome, scenario, theta, idx):
    sweep = mode == "sweep"
    base = 20260629 if sweep else 20260627
    rng = np.random.default_rng(np.random.SeedSequence([base, idx]))
    sizes = (120, 60, 5) if mode in ("second_cell", "pilot60") else (100, 100, 3)
    overrides = dict(mu_override=[0.0] * 3, u_override=[scenario] * 3) if sweep else {}
    data = build_scenario_ctrl(
        "I" if sweep else scenario, outcome, theta, *sizes, rng, **overrides
    )
    return base, data


def replicate(mode, outcome, scenario, theta, idx, quick):
    base, data = _study_data(mode, outcome, scenario, theta, idx)
    cur = data["current"]
    options = [(m, m, {}) for m in METHOD_SETS.get(mode, METHOD_SETS["main"])]
    if mode == "sensitivity":
        options = SENSITIVITY_SETTINGS
    rows = []
    cache = {}
    pilot = mode.startswith("pilot")
    for label, key, kwargs in options:
        seed = method_seed(base, idx, key)
        model = ESTIMATORS[key](
            outcome,
            random_state=seed,
            draws=300 if pilot else 1000,
            tune=150 if pilot else 1000,
            chains=1 if pilot else 2,
            backend="c",
            **kwargs,
        )
        model.fit(
            cur["X"], cur["Z"], cur["Y"], data["historical_controls"], _cache=cache
        )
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
                **_fit_info(model),
                idx=idx,
                seed=seed,
                n_excluded_fit=model.n_excluded_fit_,
                fallback_no_borrow=model.fallback_no_borrow_,
                current_fit_failed=model.current_fit_failed_,
                prob_sup=model.prob_superiority_,
                P_H=model.P_H_,
                transport="|".join(
                    d.get("transport", d.get("reason", "-"))
                    for d in model.source_diagnostics_
                ),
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
                **_summary(ok),
                "n_extended": int(ok.mcmc_extended.sum()),
                "n_excluded_fit_total": ok.n_excluded_fit.sum(),
                "fallback_rate": ok.fallback_no_borrow.mean(),
                "mean_rhat": float(ok["rhat"].astype(float).mean()),
            }
        )
    return pd.DataFrame(out)


def _cells(scenarios):
    return [(o, s, t) for o in THETA for s in scenarios for t in THETA[o]]


def _batch_size(n_tasks):
    return 1 if n_tasks < 64 else 16


def simulate(mode, args):
    scenarios = DELTAS if mode == "sweep" else ALL_SCEN_CTRL
    if mode == "second_cell":
        scenarios = scenarios[:-1]
    if mode == "sensitivity":
        scenarios = ["I","R2","S1","S2","S3","S4"]
    reps = 1 if args.quick else (100 if mode.startswith("pilot") else args.reps)
    cells = _cells(scenarios)
    rows = Parallel(n_jobs=1 if args.quick else args.n_jobs, verbose=5,
                    batch_size=_batch_size(len(cells) * reps))(
        delayed(replicate)(mode, *cell, i * 1000000 + j, args.quick)
        for i, cell in enumerate(cells)
        for j in range(reps)
    )
    raw = pd.DataFrame([r for block in rows for r in block])
    save(raw, args.out_dir, mode + "_raw")
    df = aggregate(raw)
    if mode == "sweep":
        df = df.rename(columns={"scenario":"delta"})
    if mode == "sensitivity":
        df = df.rename(columns={"method":"setting"})
    name = dict(
        primary="summary", second_cell="summary_nc60rh5", ablation="summary_ablation"
    ).get(mode, mode)
    save(df, args.out_dir, name)


def _completely_separated(x, y):
    # Centering and scaling preserve feasibility with an unrestricted intercept.
    D = np.column_stack((np.ones(len(y)), x))
    result = linprog(
        np.zeros(D.shape[1]), A_ub=-(2 * y - 1)[:, None] * D,
        b_ub=-np.ones(len(y)), bounds=(None, None), method="highs",
    )
    if result.status not in (0, 2):
        raise RuntimeError(result.message)
    return result.success


def _separation_one(scenario, theta, idx, quick):
    base, data = _study_data("primary", "binary", scenario, theta, idx)
    cur, hist = data["current"], data["historical_controls"]
    controls = cur["X"][cur["Z"] == 0]
    accepted = 0
    separated = []
    for k, source in enumerate(hist):
        info = _source("binary", controls, source["X"], source["Y"],
                       "sbw", "sandwich", audit=True)
        if "reason" not in info:
            accepted += 1
            if _completely_separated(*info["positive_rows"]):
                separated.append(k)
    affected = None
    changed = False
    if separated:
        seed = method_seed(base, idx, "rps_uip")

        def probability(sources):
            model = RPSUIPEstimator("binary", random_state=seed, draws=1000,
                                    tune=1000, chains=2, backend="auto" if quick else "c")
            model.fit(cur["X"], cur["Z"], cur["Y"], sources)
            return model.prob_superiority_

        before = probability(hist)
        after = probability([h for k, h in enumerate(hist) if k not in separated])
        changed = (before > 0.95) != (after > 0.95)
        affected = (scenario, theta, idx, seed, "|".join(str(k + 1) for k in separated),
                    before, after, int(changed))
    return (scenario, accepted, len(separated), int(changed and theta == 0),
            int(changed and theta != 0), affected)


def separation_audit(args):
    scenarios = ("R1", "R2", "S2")
    # Enumerate the full grid before filtering to retain the primary seed indices.
    n_tasks = len(scenarios) * len(THETA["binary"]) * args.reps
    rows = Parallel(n_jobs=1 if args.quick else args.n_jobs, batch_size=_batch_size(n_tasks))(
        delayed(_separation_one)(s, t, i * 1000000 + j, args.quick)
        for i, (o, s, t) in enumerate(_cells(ALL_SCEN_CTRL))
        if o == "binary" and s in scenarios
        for j in range(args.reps)
    )
    summary = []
    for scenario in (*scenarios, "Total"):
        subset = [r for r in rows if scenario == "Total" or r[0] == scenario]
        accepted, separated, null, alt = (sum(r[j] for r in subset) for j in range(1, 5))
        summary.append(dict(
            scenario=scenario, n_datasets=len(subset), accepted_sources=accepted,
            separated_sources=separated,
            pct_separated=100 * separated / accepted if accepted else np.nan,
            null_decisions_changed=null, alt_decisions_changed=alt,
        ))
    save(pd.DataFrame(summary), args.out_dir, "separation_audit")
    columns = ["scenario", "theta_true", "idx", "seed", "separated_sources",
               "prob_before", "prob_after", "decision_changed"]
    save(pd.DataFrame([r[-1] for r in rows if r[-1] is not None], columns=columns),
         args.out_dir, "separation_affected")


def save(df, folder, name):
    path = folder / f"psuipc_{name}.csv"
    df.to_csv(path, index=False)
    print(path, len(df), "rows")


DATA_URL = "https://raw.githubusercontent.com/cran/speff2trial/master/data/ACTG175.txt"
COVS = ["age", "wtkg", "karnof", "cd40", "cd80", "symptom"]  # p = 6 covariates
SEED = 20260701
NC_CUR, NT_CUR = 70, 100  # current-trial control and treatment sizes
SRC_CAP = 120  # cap per external source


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
        path.parent.mkdir(parents=True, exist_ok=True)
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


def reference_effect(df, outcome):
    """Adjusted full-trial reference, sharing observations with each split."""
    import statsmodels.api as sm

    d = df[(df.strat >= 2) & (df.arms.isin([0, 1]))]
    design = np.column_stack([np.ones(len(d)), d.arms, d[COVS]])
    model = sm.OLS if outcome == "continuous" else sm.Logit
    return float(model(d.Yz.to_numpy(), design).fit(disp=False).params[1])


def build(df, rng=None, adversarial=False):
    """Pair experienced trial arms with held-out ZDV and naive alternative regimens."""
    if rng is None:
        rng = np.random.default_rng(SEED)
    ctrl = df[(df.arms == 0) & (df.strat >= 2)]
    trt = df[(df.arms == 1) & (df.strat >= 2)]
    conf = df[df.arms.isin([2, 3]) & (df.strat == 1)]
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
    conf_idx = rng.permutation(conf.index.to_numpy())
    if not adversarial:
        h = len(zdv) // 2
        srcs = [take(zdv[:h]), take(zdv[h:]), take(conf_idx)]
        labels = ("ZDV-exp A", "ZDV-exp B", "Naive alt.")
    else:
        h = len(conf_idx) // 2
        srcs = [take(zdv), take(conf_idx[:h]), take(conf_idx[h:])]
        labels = ("ZDV-exp", "Naive alt. A", "Naive alt. B")
    return cur, srcs, labels


def _borrowed_units(model, labels):
    pairs = list(zip(model.source_diagnostics_, labels))
    return {
        name: sum(d["units"] for d, label in pairs if label.startswith(prefix))
        for name, prefix in (("conflict_units", "Naive"), ("compat_units", "ZDV"))
    }


def application_split(df, outcome, reference, sd, i):
    rows = []
    for count in (1, 2):
        cur, sources, labels = build(df, np.random.default_rng(1000 + i), count == 2)
        cache = {}
        for key, cls in ESTIMATORS.items():
            model = cls(
                outcome,
                draws=1000,
                tune=1000,
                chains=2,
                random_state=method_seed(SEED, i, key),
                backend="c",
            )
            model.fit(cur["X"], cur["Z"], cur["Y"], sources, _cache=cache)
            rows.append(
                dict(
                    outcome=outcome,
                    method=key,
                    split=i,
                    conflict_sources=count,
                    reference=reference,
                    estimate=model.theta_mean_,
                    bias=model.theta_mean_ - reference,
                    error=abs(model.theta_mean_ - reference),
                    covered=int(model.ci_[0] <= reference <= model.ci_[1]),
                    cd4_difference=sd * model.theta_mean_
                    if outcome == "continuous"
                    else np.nan,
                    width=model.ci_[1] - model.ci_[0],
                    **_borrowed_units(model, labels),
                    M=model.M_,
                    **_fit_info(model),
                    n_excluded_fit=model.n_excluded_fit_,
                    fallback=model.fallback_no_borrow_,
                )
            )
    return rows


def application(args):
    df, _, sd = load(args.data_path)
    rows = []
    for oc in THETA:
        sample = (
            df if oc == "continuous" else df.assign(Yz=(df.cd420 > 350).astype(float))
        )
        reference = reference_effect(sample, oc)
        blocks = Parallel(n_jobs=args.n_jobs)(
            delayed(application_split)(sample, oc, reference, sd, i) for i in range(2 if args.quick else 100)
        )
        rows.extend(r for block in blocks for r in block)
    raw = pd.DataFrame(rows)
    save(raw, args.out_dir, "application_raw")
    keys = ["outcome", "method"]
    paired = raw.pivot(index=keys + ["split"], columns="conflict_sources", values="estimate")
    change = (paired[2] - paired[1]).abs().groupby(level=keys).mean().rename("D")
    summary = raw.groupby(keys + ["conflict_sources"]).agg(
        splits=("split", "size"),
        max_rhat=("rhat", "max"),
        min_ess_bulk=("ess_bulk", "min"),
        min_ess_tail=("ess_tail", "min"),
        n_rhat_gt_1_01=("rhat", lambda x: (x > 1.01).sum()),
        n_ess_bulk_lt_400=("ess_bulk", lambda x: (x < 400).sum()),
        n_ess_tail_lt_400=("ess_tail", lambda x: (x < 400).sum()),
        n_extended=("mcmc_extended", "sum"),
        reference=("reference", "first"),
        bias=("bias", "mean"),
        mae=("error", "mean"),
        coverage=("covered", "mean"),
        width=("width", "mean"),
        conflict_median=("conflict_units", "median"),
        conflict_q1=("conflict_units", lambda x: x.quantile(0.25)),
        conflict_q3=("conflict_units", lambda x: x.quantile(0.75)),
        compat_median=("compat_units", "median"),
        compat_q1=("compat_units", lambda x: x.quantile(0.25)),
        compat_q3=("compat_units", lambda x: x.quantile(0.75)),
        M_median=("M", "median"),
        M_q1=("M", lambda x: x.quantile(0.25)),
        M_q3=("M", lambda x: x.quantile(0.75)),
    )
    save(summary.join(change).reset_index(), args.out_dir, "application_summary")


def pilot_table(folder):
    rows = []
    for mode, n in [("pilot", 100), ("pilot60", 60)]:
        df = pd.read_csv(folder / f"psuipc_{mode}.csv")
        for oc in THETA:
            for sc in ALL_SCEN_CTRL:
                for method in PILOT:
                    pair = df[
                        (df.outcome == oc) & (df.scenario == sc) & (df.method == method)
                    ].sort_values("theta_true")
                    assert len(pair) == 2 and (pair.R == 100).all()
                    a, b = pair.iloc[0], pair.iloc[1]
                    rows.append(
                        [
                            n,
                            oc,
                            sc,
                            PILOT_LABELS[method],
                            a.decision,
                            b.decision,
                            a.coverage,
                            b.coverage,
                            a.rmse,
                            a.mean_M,
                        ]
                    )
    table = pd.DataFrame(
        rows,
        columns="nC outcome scenario method TypeI Power Cov0 Cov+ RMSE0 M0".split(),
    )
    table.to_csv(folder / "pilot_table.csv", index=False)
    return table


# Representative ACTG175 partition
OUTPUT_NAME = "psuipc_application_rep.csv"


def _source_row(outcome, reference, labels, source, index, model):
    label = labels[index]
    diagnostic = model.source_diagnostics_[index]
    units = diagnostic.get("units", 0.0)
    precision = diagnostic.get("precision", 0.0)
    unit_share = model.unit_shares_[index]
    precision_share = model.precision_shares_[index]
    return {
        "outcome": outcome,
        "method": "rps_uip",
        "seed": SEED,
        "conflict_sources": 1,
        **_borrowed_units(model, labels),
        "source_index": index + 1,
        "source": label,
        "source_group": "Naive alt." if label.startswith("Naive") else "ZDV-exp",
        "compatible": not label.startswith("Naive"),
        "n_source": source["n"],
        "reference": reference,
        "theta_mean": model.theta_mean_,
        "theta_sd": model.theta_sd_,
        "ci_lower": model.ci_[0],
        "ci_upper": model.ci_[1],
        "prob_sup": model.prob_superiority_,
        "decision": model.decision_,
        "m_k": diagnostic.get("m", np.nan),
        "inc_prob": diagnostic["inclusion_prob"],
        "transport": diagnostic["transport"],
        "units": units,
        "precision": precision,
        "unit_share": unit_share,
        "precision_share": precision_share,
        **_fit_info(model),
        "n_excluded_fit": model.n_excluded_fit_,
        "fallback": model.fallback_no_borrow_,
        "backend": model.backend_used_,
        "chain_seeds": "|".join(str(seed) for seed in model.chain_seeds_),
        "draws": model.draws_,
    }


def representative_application(out: Path, data_path: Path) -> Path:
    """Fit the fixed one-conflict partition and write one diagnostic row per source."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df, _, _ = load(data_path)
    rows = []
    for outcome in ("continuous", "binary"):
        sample = (
            df
            if outcome == "continuous"
            else df.assign(Yz=(df.cd420 > 350).astype(float))
        )
        reference = reference_effect(sample, outcome)
        current, sources, labels = build(
            sample, np.random.default_rng(SEED), adversarial=False
        )
        model = RPSUIPEstimator(
            outcome,
            chains=2,
            draws=1000,
            tune=1000,
            random_state=SEED,
            backend="c",
        )
        model.fit(
            current["X"], current["Z"], current["Y"], sources, _cache={}
        )
        if model.backend_used_ != "c":
            raise RuntimeError("The representative application fit did not use C")
        rows.extend(
            _source_row(outcome, reference, labels, source, index, model)
            for index, source in enumerate(sources)
        )
    path = out / OUTPUT_NAME
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# Long-run MCMC and size calibration
BASE_SEED = 20260627
CALIBRATION_SEED = 20260801
AUDIT_SCENARIOS = ("I", "R2", "S2", "S3")
TEST_SCENARIOS = ("I", "R1", "R2", "S1", "S2", "S3", "S4", "S5")
CALIBRATION_METHODS = (
    "no_borrowing",
    "ps_power_prior",
    "ps_sam",
    "rps_uip",
)
MODERATE_DRIFT = {"continuous": -0.25, "binary": -0.35}


def _env_int(name, default):
    value = int(os.environ.get(name, default))
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _read_raw(path):
    if not path.is_file():
        raise FileNotFoundError(f"Run the required production study first: {path}")
    raw = pd.read_csv(path, float_precision="round_trip")
    required = {
        "outcome",
        "scenario",
        "theta_true",
        "method",
        "decision",
        "theta_mean",
        "idx",
        "prob_sup",
        "n_excluded_fit",
        "fallback_no_borrow",
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    if "failed" in raw:
        raw = raw[raw["failed"].fillna(0).astype(int) == 0]
    return raw


def _rps_rows(raw):
    return raw[
        (raw["method"] == "rps_uip")
        & np.isclose(raw["theta_true"].astype(float), 0.0)
    ].copy()


def _audit_plan(primary, second, quick=False):
    """Choose 16 fixed cells and eight near-boundary primary fits."""
    selected = []
    for nC, frame in ((100, primary), (60, second)):
        rps = _rps_rows(frame)
        for outcome in ("continuous", "binary"):
            for scenario in AUDIT_SCENARIOS:
                cell = rps[(rps.outcome == outcome) & (rps.scenario == scenario)]
                if cell.empty:
                    raise ValueError(
                        f"No rPS-UIP null fit for {outcome}, {scenario}, nC={nC}"
                    )
                row = cell.sort_values("idx").iloc[0].to_dict()
                row.update(selection="prespecified", nC=nC)
                selected.append(row)

    selected_ids = {int(row["idx"]) for row in selected if row["nC"] == 100}
    candidates = _rps_rows(primary)
    candidates = candidates[~candidates["idx"].astype(int).isin(selected_ids)]
    candidates = candidates[candidates.prob_sup.between(0.92, 0.98, inclusive="both")]
    # Sample both sides of the decision cutoff for each endpoint. Selecting
    # only the nearest eight would concentrate on exact ties.
    picks = []
    for outcome in ("continuous", "binary"):
        pool = candidates[candidates.outcome == outcome]
        for target in (0.925, 0.945, 0.955, 0.975):
            ranked = pool.assign(distance=(pool.prob_sup - target).abs())
            if ranked.empty:
                break
            choice = ranked.sort_values(["distance", "idx"]).index[0]
            picks.append(choice)
            pool = pool.drop(index=choice)
    boundary = candidates.loc[picks]
    if len(boundary) != 8 and not quick:
        raise ValueError(
            "Primary raw results contain fewer than eight distinct rPS-UIP null "
            "fits with 0.92 <= prob_sup <= 0.98"
        )
    for _, item in boundary.iterrows():
        row = item.to_dict()
        row.update(selection="boundary", nC=100)
        selected.append(row)
    return selected


def _audit_one(spec, draws, tune):
    nC = int(spec["nC"])
    sizes = (100, 100, 3) if nC == 100 else (120, 60, 5)
    idx = int(spec["idx"])
    outcome = str(spec["outcome"])
    scenario = str(spec["scenario"])
    theta = float(spec["theta_true"])
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, idx]))
    data = build_scenario_ctrl(scenario, outcome, theta, *sizes, rng)
    cur = data["current"]
    # Even an extended production fit must have fewer draws than its audit.
    while 4 * draws <= spec.get("retained_draws", 0):
        draws *= 2
        tune *= 2
    seed = method_seed(BASE_SEED, idx, "rps_uip_audit")
    model = ESTIMATORS["rps_uip"](
        outcome,
        random_state=seed,
        chains=4,
        draws=draws,
        tune=tune,
        backend="c",
    )
    model.fit(cur["X"], cur["Z"], cur["Y"], data["historical_controls"])
    production_mean = float(spec["theta_mean"])
    production_decision = int(spec["decision"])
    return {
        "record_type": "audit_fit",
        "method": "rps_uip",
        "selection": spec["selection"],
        "outcome": outcome,
        "scenario": scenario,
        "theta_true": theta,
        "nC": nC,
        "idx": idx,
        "audit_seed": seed,
        "chain_seeds": "|".join(map(str, model.chain_seeds_)),
        **_fit_info(model),
        **_diagnostic_stats(model.rhat_, model.ess_bulk_, model.ess_tail_),
        "production_theta_mean": production_mean,
        "audit_theta_mean": model.theta_mean_,
        "theta_mean_difference": model.theta_mean_ - production_mean,
        "abs_theta_mean_difference": abs(model.theta_mean_ - production_mean),
        "production_prob_sup": float(spec["prob_sup"]),
        "audit_prob_sup": model.prob_superiority_,
        "production_decision": production_decision,
        "audit_decision": model.decision_,
        "decision_agreement": int(model.decision_ == production_decision),
        "n_excluded_fit": model.n_excluded_fit_,
        "fallback_no_borrow": int(model.fallback_no_borrow_),
    }


def audit(out, quick=False):
    """Run 24 representative four-chain rPS-UIP convergence checks."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    primary = _read_raw(out / "psuipc_primary_raw.csv")
    second = _read_raw(out / "psuipc_second_cell_raw.csv")
    plan = _audit_plan(primary, second, quick)
    draws = 4000
    tune = 2000
    rows = [_audit_one(spec, draws, tune) for spec in plan]

    # Keep all-scenario production exclusions and fallbacks in the same tidy file.
    for study, frame in (("primary", primary), ("second_cell", second)):
        for (outcome, scenario, method), group in frame.groupby(
            ["outcome", "scenario", "method"]
        ):
            rows.append({
                "record_type": "production_diagnostics",
                "study": study,
                "method": method,
                "outcome": outcome,
                "scenario": scenario,
                "n_production_fits": len(group),
                **_summary(group),
                "n_excluded_fit": int(group.n_excluded_fit.sum()),
                "fallback_no_borrow": int(
                    group.fallback_no_borrow.fillna(False).astype(bool).sum()
                ),
            })
    result = pd.DataFrame(rows)
    path = out / "psuipc_mcmc_audit.csv"
    result.to_csv(path, index=False)
    print(path, len(result), "rows")
    return result


def _calibration_one(outcome, regime, rep, draws, tune):
    regime_index = 0 if regime == "I" else 1
    outcome_index = 0 if outcome == "continuous" else 1
    dataset_id = outcome_index * 2_000_000 + regime_index * 1_000_000 + rep
    dataset_seed = int(
        np.random.SeedSequence([CALIBRATION_SEED, dataset_id]).generate_state(1)[0]
    )
    rng = np.random.default_rng(dataset_seed)
    overrides = {}
    if regime == "moderate_drift":
        overrides["u_override"] = [MODERATE_DRIFT[outcome]] * 3
    data = build_scenario_ctrl("I", outcome, 0.0, 100, 100, 3, rng, **overrides)
    cur = data["current"]
    rows = []
    cache = {}
    for method in CALIBRATION_METHODS:
        seed = method_seed(CALIBRATION_SEED, dataset_id, method)
        model = ESTIMATORS[method](
            outcome,
            random_state=seed,
            chains=2,
            draws=draws,
            tune=tune,
            backend="c",
        )
        model.fit(
            cur["X"], cur["Z"], cur["Y"], data["historical_controls"], _cache=cache
        )
        rows.append(
            {
                "outcome": outcome,
                "calibration_regime": regime,
                "rep": rep,
                "dataset_id": dataset_id,
                "base_seed": CALIBRATION_SEED,
                "dataset_seed": dataset_seed,
                "method": method,
                "method_seed": seed,
                "chain_seeds": "|".join(map(str, model.chain_seeds_)),
                **_fit_info(model),
                "prob_sup": model.prob_superiority_,
                "theta_mean": model.theta_mean_,
                "ci_lo": model.ci_[0],
                "ci_hi": model.ci_[1],
                "M_mean": model.M_,
                "n_excluded_fit": model.n_excluded_fit_,
                "fallback_no_borrow": int(model.fallback_no_borrow_),
                "current_fit_failed": int(model.current_fit_failed_),
            }
        )
    return rows


def _strict_empirical_threshold(values, alpha=0.05):
    """Smallest observed cutoff with at most floor(alpha*n) strict exceedances."""
    values = np.sort(np.asarray(values, float))
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Calibration probabilities must be finite and nonempty")
    allowed = math.floor(alpha * values.size)
    index = max(0, values.size - allowed - 1)
    cutoff = float(values[index])
    if np.count_nonzero(values > cutoff) > allowed:
        raise RuntimeError("Strict empirical calibration failed")
    return cutoff


def calibrated(out, jobs, quick=False):
    """Calibrate posterior-probability cutoffs and evaluate independent test fits."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    primary = _read_raw(out / "psuipc_primary_raw.csv")
    reps = 2 if quick else _env_int("PSUIPC_CALIBRATION_REPS", 1000)
    draws = 1000
    tune = 1000
    tasks = [
        (outcome, regime, rep)
        for outcome in ("continuous", "binary")
        for regime in ("I", "moderate_drift")
        for rep in range(reps)
    ]
    blocks = Parallel(n_jobs=jobs, verbose=5, batch_size=_batch_size(len(tasks)))(
        delayed(_calibration_one)(outcome, regime, rep, draws, tune)
        for outcome, regime, rep in tasks
    )
    raw = pd.DataFrame([row for block in blocks for row in block])
    raw_path = out / "psuipc_calibration_raw.csv"
    raw.to_csv(raw_path, index=False)
    print(raw_path, len(raw), "rows")

    rows = []
    test = primary[
        primary.method.isin(CALIBRATION_METHODS)
        & primary.scenario.isin(TEST_SCENARIOS)
    ].copy()
    for outcome in ("continuous", "binary"):
        for method in CALIBRATION_METHODS:
            cell = raw[(raw.outcome == outcome) & (raw.method == method)]
            values = {
                regime: cell[cell.calibration_regime == regime].prob_sup.to_numpy()
                for regime in ("I", "moderate_drift")
            }
            separate = {
                regime: _strict_empirical_threshold(prob)
                for regime, prob in values.items()
            }
            cutoffs = {
                "agreement_I": separate["I"],
                "worst_case": max(separate.values()),
            }
            stats = _summary(cell)
            for rule, cutoff in cutoffs.items():
                # Use a fit that supplied this order statistic, even after extension.
                source = cell[cell.prob_sup == cutoff]
                if rule == "agreement_I":
                    source = source[source.calibration_regime == "I"]
                denom = int(source.retained_draws.iloc[0])
                calibration_rates = {
                    regime: float(np.mean(prob > cutoff))
                    for regime, prob in values.items()
                }
                tested = test[(test.outcome == outcome) & (test.method == method)]
                for (scenario, theta), group in tested.groupby(
                    ["scenario", "theta_true"], sort=False
                ):
                    rejection = float(np.mean(group.prob_sup.to_numpy(float) > cutoff))
                    n = len(group)
                    rows.append(
                        {
                            "outcome": outcome,
                            "method": method,
                            "calibration_rule": rule,
                            "c_alpha": cutoff,
                            "cutoff_retained_draws": denom,
                            **stats,
                            **{f"test_{k}": v for k, v in _summary(group).items()},
                            "calibration_R_per_regime": reps,
                            "calibration_I_rejection": calibration_rates["I"],
                            "calibration_drift_rejection": calibration_rates[
                                "moderate_drift"
                            ],
                            "test_scenario": scenario,
                            "theta_true": float(theta),
                            "test_R": n,
                            "rejection": rejection,
                            "rejection_mcse": math.sqrt(
                                max(rejection * (1.0 - rejection), 0.0) / n
                            ),
                            "comparison": "prob_sup > c_alpha",
                        }
                    )
    result = pd.DataFrame(rows)
    path = out / "psuipc_calibrated_oc.csv"
    result.to_csv(path, index=False)
    print(path, len(result), "rows")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = [
        "primary",
        "second_cell",
        "mcmc_audit",
        "separation_audit",
        "calibrated_oc",
        "sweep",
        "sensitivity",
        "application",
    ]
    for mode in modes + ["all", "quick", "pilot", "ablation"]:
        parser.add_argument("--" + mode.replace("_", "-"), action="store_true")
    parser.add_argument("--main", dest="primary", action="store_true")
    parser.add_argument("--calibration", dest="calibrated_oc", action="store_true")
    parser.add_argument("--application-rep", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=RESULTS)
    data_path = ROOT / "data" / "ACTG175.txt"
    if not data_path.exists() and (ROOT.parent / data_path.name).is_file():
        data_path = ROOT.parent / data_path.name
    parser.add_argument("--data-path", type=Path, default=data_path)
    parser.add_argument("--reuse-existing", action="store_true",
                        help="Reuse application raw and summary CSVs when both exist")
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--n-jobs", "--jobs", type=int, default=20)
    args = parser.parse_args()
    selected = [m for m in modes if args.all or getattr(args, m)]
    if args.application_rep and "application" not in selected:
        selected.append("application_rep")
    if args.ablation:
        selected.append("ablation")
    if args.pilot and args.quick:
        parser.error("Choose either --pilot or --quick")
    if args.pilot:
        selected.extend(["pilot", "pilot60"])
    if args.quick and not selected:
        selected = ["primary"]
    if not selected:
        parser.error("Select a study or --quick")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for mode in selected:
        if mode == "application":
            if not args.reuse_existing or not all(
                (args.out_dir / f"psuipc_application_{k}.csv").is_file()
                for k in ("raw", "summary")
            ):
                application(args)
            representative_application(args.out_dir, args.data_path)
        elif mode == "application_rep":
            representative_application(args.out_dir, args.data_path)
        elif mode == "separation_audit":
            separation_audit(args)
        elif mode == "mcmc_audit":
            audit(args.out_dir, args.quick)
        elif mode == "calibrated_oc":
            calibrated(args.out_dir, args.n_jobs, args.quick)
        else:
            simulate(mode, args)
    if args.pilot:
        print(pilot_table(args.out_dir).to_string(index=False))


if __name__ == "__main__":
    main()
