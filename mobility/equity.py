"""Who gained? Small Area change in official-rule coverage (400 m, all operators) between the baseline and
latest feeds, outside the cities, regressed on CSO class, households without a car and baseline coverage.

Usage: python -m mobility.equity
Population-weighted least squares with county fixed effects; standard errors clustered by county (counties
are the spatial blocks). Stability: every coefficient re-estimated leaving out one county at a time.
Writes results/equity.csv. Deprivation is not included: the Pobal HP index was not available here.
"""
import numpy as np
import pandas as pd

from mobility import CFG, path

BASE, LATEST = CFG["baseline"]["all"], max(k for k, f in CFG["feeds"].items() if not f.get("large_only"))


def wls(y, X, w, cl):
    """Coefficients and cluster-robust standard errors (CR1)."""
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], y * sw
    XtX_inv = np.linalg.pinv(Xw.T @ Xw)
    b = XtX_inv @ Xw.T @ yw
    u = yw - Xw @ b
    meat = sum(np.outer(Xw[cl == g].T @ u[cl == g], Xw[cl == g].T @ u[cl == g]) for g in np.unique(cl))
    G, N, K = len(np.unique(cl)), len(y), X.shape[1]
    V = XtX_inv @ meat @ XtX_inv * G / (G - 1) * (N - 1) / (N - K)
    return b, np.sqrt(np.diag(V))


def design(d):
    X = pd.get_dummies(d.ur.astype(int), prefix="class", dtype=float).drop(columns="class_2")
    X["nocar_share_10pt"] = d.hh_nocar / d.hh.where(d.hh > 0) * 10  # per 10 points of households without a car
    X["baseline_coverage"] = d[BASE]
    X = X.join(pd.get_dummies(d.county, prefix="cty", dtype=float).iloc[:, 1:]).fillna(0)
    X.insert(0, "const", 1.0)
    return X


def main():
    areas = pd.read_parquet(path("derived_dir", "areas.parquet"))
    cov = pd.read_parquet(path("results_dir", "coverage_sa.parquet"))
    c = cov[(cov.series == "all") & (cov.walk_m == CFG["walk_m"][0]) & (cov.rule == "official")]
    c = c.pivot(index="sa", columns="feed", values="share")[[BASE, LATEST]]
    d = areas.join(c, on="sa")
    d = d[(d.ur >= 2) & (d["pop"] > 0)].reset_index(drop=True)
    d["change_pt"] = (d[LATEST] - d[BASE]) * 100
    X = design(d)
    keep = [k for k in X.columns if not k.startswith("cty_")]
    b, se = wls(d.change_pt.values, X.values, d["pop"].values.astype(float), d.county.values)
    out = pd.DataFrame({"term": X.columns, "coef": b, "se": se}).query("term in @keep").set_index("term")
    loo = []
    for cty in d.county.unique():
        m = (d.county != cty).values
        Xm = design(d[m].reset_index(drop=True))
        bm, _ = wls(d.change_pt.values[m], Xm.values, d["pop"].values[m].astype(float), d.county.values[m])
        loo.append(pd.Series(bm, index=Xm.columns)[keep])
    loo = pd.concat(loo, axis=1)
    out["loo_min"], out["loo_max"] = loo.min(axis=1), loo.max(axis=1)
    out["n_small_areas"], out["n_counties"] = len(d), d.county.nunique()
    out.round(4).to_csv(path("results_dir", "equity.csv"))
    print(out.round(3).to_string())


def _selfcheck():
    rng = np.random.default_rng(0)
    X = np.c_[np.ones(400), rng.normal(size=400)]
    y = X @ [1.0, 2.0] + rng.normal(scale=0.1, size=400)
    b, se = wls(y, X, np.ones(400), np.repeat(np.arange(20), 20))
    assert abs(b[1] - 2) < 0.05 and se[1] < 0.05, (b, se)


_selfcheck()

if __name__ == "__main__":
    main()
