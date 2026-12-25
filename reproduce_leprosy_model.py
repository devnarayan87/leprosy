"""Reproduces every number in the calibration, scenario and sensitivity sections of
"Leprosy Transmission Dynamics under Post-Exposure Prophylaxis and Case Detection".

Requires Python >= 3.8 with numpy, scipy and pandas.  Run:  python reproduce_leprosy_model.py
Data files nlep_ancdr.csv and nlep_prevalence.csv must sit next to this script.
Model A: PEP at a constant per-capita rate phi (blanket delivery).
Model B: PEP triggered by detected cases, per-capita rate kappa*tau*I/N (contact tracing).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, brentq
from scipy.stats import f as Fdist, qmc, rankdata

HERE = Path(__file__).resolve().parent
data = pd.read_csv(HERE / "nlep_ancdr.csv")          # columns fy, t0, new_cases, ancdr
prev = pd.read_csv(HERE / "nlep_prevalence.csv")     # columns fy_end, t, pr
N0 = 1e5                                             # population scaled to 100,000
base = dict(mu=0.01412, sigma=0.2, tau=1.333, rho=1.333, eps=0.57,
            phi=0.00126, omega=0.10, alpha=0.003, kappa=18.4)


def rhs(t, x, p, beta, model):
    S, P, E, I, T, C, Nint = x
    N = S + P + E + I + T
    lam = beta * I / N
    psi = p["phi"] if model == "A" else p["kappa"] * p["tau"] * I / N
    mu, om, eps, sig, tau, rho, al = (p[k] for k in ("mu", "omega", "eps", "sigma", "tau", "rho", "alpha"))
    return [mu * N0 - lam * S - mu * S - psi * S + om * P + rho * T,
            psi * S - (1 - eps) * lam * P - (mu + om) * P,
            lam * S + (1 - eps) * lam * P - (sig + mu) * E,
            sig * E - (tau + mu + al) * I,
            tau * I - (rho + mu) * T,
            tau * I,          # cumulative detections
            N]                # person-time


def R0(p, beta, model):
    k1, k2 = p["sigma"] + p["mu"], p["tau"] + p["mu"] + p["alpha"]
    theta = 1.0
    if model == "A":
        theta = (p["mu"] + p["omega"] + (1 - p["eps"]) * p["phi"]) / (p["mu"] + p["omega"] + p["phi"])
    return beta * p["sigma"] / (k1 * k2) * theta


def initial_state(p, beta, I0, model):
    """Infected classes on the slowest eigenvector of the linearised (E, I, T) subsystem."""
    mu, om, eps, sig, tau, rho, al = (p[k] for k in ("mu", "omega", "eps", "sigma", "tau", "rho", "alpha"))
    theta = R0(p, beta, model) * (sig + mu) * (tau + mu + al) / (beta * sig)
    M = np.array([[-(sig + mu), beta * theta, 0], [sig, -(tau + mu + al), 0], [0, tau, -(rho + mu)]])
    ev, V = np.linalg.eig(M)
    v = np.real(V[:, np.argmax(ev.real)])
    E0, _, T0 = v / v[1] * I0
    psi = p["phi"] if model == "A" else p["kappa"] * tau * I0 / N0
    ratio = psi / (mu + om + (1 - eps) * beta * I0 / N0)
    S0 = (N0 - E0 - I0 - T0) / (1 + ratio)
    return [S0, ratio * S0, E0, I0, T0, 0.0, 0.0]


def simulate(p, beta, I0, model, tmax):
    return solve_ivp(rhs, (0, tmax), initial_state(p, beta, I0, model), args=(p, beta, model),
                     method="LSODA", rtol=1e-10, atol=1e-12, dense_output=True)


def annual_ancdr(sol, years):
    """Detections in fiscal year [y, y+1) per mean population, x 1e5 (matches NLEP ANCDR)."""
    out = []
    for y in years:
        a, b = sol.sol(y), sol.sol(y + 1)
        out.append(1e5 * (b[5] - a[5]) / (b[6] - a[6]))
    return np.array(out)


def fit(model, mask, p=base):
    d = data[mask]

    def res(th):
        return annual_ancdr(simulate(p, th[0], th[1], model, d.t0.max() + 1), d.t0.values) - d.ancdr.values

    r = least_squares(res, [1.2, 8.0], bounds=([0.1, 0.1], [10, 200]), xtol=1e-12, ftol=1e-12)
    beta, I0 = r.x
    rss, n = 2 * r.cost, int(mask.sum())

    def profile(b):
        def res1(z):
            return annual_ancdr(simulate(p, b, z[0], model, d.t0.max() + 1), d.t0.values) - d.ancdr.values
        return 2 * least_squares(res1, [I0], bounds=([0.1], [200]), xtol=1e-12, ftol=1e-12).cost

    thr = rss * (1 + Fdist.ppf(0.95, 1, n - 2) / (n - 2))
    lo = brentq(lambda b: profile(b) - thr, 0.5 * beta, beta)
    hi = brentq(lambda b: profile(b) - thr, beta, 1.5 * beta)
    return dict(beta=beta, I0=I0, rss=rss, n=n, beta_lo=lo, beta_hi=hi)


def Delta(p):
    """Backward bifurcation in Model A iff Delta > 0 (Theorem 4)."""
    mu, om, eps, sig, tau, rho, al, ph = (p[k] for k in ("mu", "omega", "eps", "sigma", "tau", "rho", "alpha", "phi"))
    k1, k2, k3 = sig + mu, tau + mu + al, rho + mu
    K = sig + k2 + sig * tau / k3
    return eps * (1 - eps) * ph * k1 * k2 - K * (mu + om + (1 - eps) * ph) ** 2


def prcc(X, y):
    R = np.column_stack([rankdata(c) for c in X.T])
    ry = rankdata(y)
    out = []
    for j in range(X.shape[1]):
        Z = np.column_stack([np.ones(len(y)), np.delete(R, j, 1)])
        ex = R[:, j] - Z @ np.linalg.lstsq(Z, R[:, j], rcond=None)[0]
        ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
        out.append(np.corrcoef(ex, ey)[0, 1])
    return np.array(out)


if __name__ == "__main__":
    pre, allyrs = data.t0 <= 8, data.t0 >= 0
    for model in ("B", "A"):
        for label, mask in (("FY2010-11..2018-19", pre), ("all ten years", allyrs)):
            r = fit(model, mask)
            print(f"Model {model}, {label}: beta={r['beta']:.4f} (95% CI {r['beta_lo']:.4f}-{r['beta_hi']:.4f}), "
                  f"I0={r['I0']:.3f}, RSS={r['rss']:.4f}, RMSE={np.sqrt(r['rss'] / r['n']):.3f}, "
                  f"R0={R0(base, r['beta'], model):.3f} ({R0(base, r['beta_lo'], model):.3f}-{R0(base, r['beta_hi'], model):.3f})")
    rp, ra = fit("B", pre), fit("B", allyrs)
    sp = simulate(base, rp["beta"], rp["I0"], "B", 16)
    print("Hold-out forecast FY2023-24, FY2024-25:", annual_ancdr(sp, np.array([13, 14])).round(2), "observed [7.55 7.00]")
    sa = simulate(base, ra["beta"], ra["I0"], "B", 16)
    pr = [1e4 * sa.sol(t)[4] / sa.sol(t)[:5].sum() for t in prev.t]
    print("Registered prevalence, model vs NLEP:", np.round(pr, 3), prev.pr.values)
    print("Delta at baseline:", Delta(base))

    # scenarios from 1 April 2025 (t = 15)
    scen = {"Status quo": {}, "Delay 9->6 months": {"tau": 2.0},
            "PEP contacts doubled": {"kappa": 36.8}, "Both": {"tau": 2.0, "kappa": 36.8}}
    x15 = sa.sol(15)
    for name, change in scen.items():
        p = {**base, **change}
        s2 = solve_ivp(rhs, (15, 30), x15, args=(p, ra["beta"], "B"), method="LSODA",
                       rtol=1e-10, atol=1e-12, dense_output=True)
        print(f"{name:22s} ANCDR FY2039-40 = {annual_ancdr(s2, np.array([29]))[0]:.2f}")


    # residuals of the all-years fit (Fig. 6b)
    res = annual_ancdr(sa, data.t0.values) - data.ancdr.values
    print("Residuals (model - observed):", dict(zip(data.fy, res.round(3))))

    # grid of mean diagnostic delay x contacts given PEP per case (Fig. 9)
    delays = np.arange(3, 12.01, 0.5)
    kgrid = np.arange(0, 61, 5)
    Z = np.zeros((len(kgrid), len(delays)))
    for i, kv in enumerate(kgrid):
        for j, dm in enumerate(delays):
            p = {**base, "tau": 12 / dm, "kappa": kv}
            s2 = solve_ivp(rhs, (15, 30), x15, args=(p, ra["beta"], "B"), method="LSODA",
                           rtol=1e-9, atol=1e-11, dense_output=True)
            Z[i, j] = annual_ancdr(s2, np.array([29]))[0]
    j9 = np.argmin(abs(delays - 9))
    print(f"FY2039-40 rate at 9-month delay, kappa 0-60: {Z[:, j9].min():.2f}-{Z[:, j9].max():.2f}")
    print(f"FY2039-40 rate at kappa 20, delay 3-12 months: {Z[4].min():.2f}-{Z[4].max():.2f}")
    R0d = [R0({**base, "tau": 12 / dm}, ra["beta"], "B") for dm in delays]
    print(f"Mean delay at which R0 = 1: {np.interp(1.0, R0d, delays):.2f} months")

    # LHS-PRCC, Model B, +-50 %
    names = ["beta", "sigma", "tau", "rho", "eps", "kappa", "omega", "mu", "alpha"]
    cent = {**base, "beta": ra["beta"]}
    U = qmc.LatinHypercube(d=len(names), seed=20261225).random(1000)
    X = np.array([[cent[k] * (0.5 + u) for k, u in zip(names, row)] for row in U])
    X[:, names.index("eps")] = np.clip(X[:, names.index("eps")], 0, 1)
    yR0, yA = [], []
    for row in X:
        p = {**base, **{k: v for k, v in zip(names, row) if k != "beta"}}
        yR0.append(R0(p, row[0], "B"))
        yA.append(annual_ancdr(simulate(p, row[0], ra["I0"], "B", 30), np.array([29]))[0])
    print(pd.DataFrame({"parameter": names, "PRCC_R0": prcc(X, np.array(yR0)).round(3),
                        "PRCC_ANCDR_FY2039_40": prcc(X, np.array(yA)).round(3)}).to_string(index=False))
