"""Division effects, size of the heterogeneity and out-of-sample fit
(Supplementary Tables S18 and S19).

Usage: python3 division_dispersion_cv.py [mics_punjab_analysis.dta]
Cross-validation is grouped by cluster: five folds, repeated three times.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import chi2
import robustness_tests as R


def oos_loglik(train, test, xcols):
    m = R.fit(train, xcols)
    pr = R._probs(m, test[xcols].values.astype(float))
    cats = np.sort(train[R.OUTCOME].unique())
    yi = np.searchsorted(cats, test[R.OUTCOME].values)
    return np.log(np.clip(pr[np.arange(len(test)), yi], 1e-12, 1)).mean()


def dersimonian_laird(b, v):
    w = 1 / v; mu = np.sum(w * b) / w.sum(); q = np.sum(w * (b - mu) ** 2)
    tau2 = max(0.0, (q - (len(b) - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    return np.sqrt(tau2)


def main(path):
    df = R.build_data(path)
    d = df.dropna(subset=R.DISC + R.CTRL + [R.OUTCOME, R.CLUSTER]).reset_index(drop=True)
    print(f"N = {len(d)}")

    R.header("Division fixed effects (Table S18)")
    dv = pd.get_dummies(d["division"].astype(str), prefix="div", dtype=float)
    dv = dv.drop(columns=dv.columns[0]); dcols = list(dv.columns); d = pd.concat([d, dv], axis=1)
    m = R.fit(d, R.DISC + R.CTRL + dcols)
    R.all_walds(m, "division effects")
    j = [m["xcols"].index(c) for c in dcols]; b = m["beta"][j]
    w = float(b @ np.linalg.solve(m["V"][np.ix_(j, j)], b))
    print(f"  division indicators jointly: chi2({len(j)}) = {w:.1f}, p = {1 - chi2.cdf(w, len(j)):.3g}")
    jb = m["xcols"].index("beat_as_hard_one_could")
    print(f"  beating coefficient: {m['beta'][jb]:.3f} (SE {m['se'][jb]:.3f})")

    R.header("Size of the heterogeneity (Table S19)")
    m = R.fit(d, R.DISC + R.CTRL)
    for lab, items in [("eight violent items", R.VIOLENT), ("seven violent items, excl. beating", R.VIOL_NB)]:
        idx = [m["xcols"].index(v) for v in items]
        b, v = m["beta"][idx], m["se"][idx] ** 2
        print(f"  {lab:38s} SD = {np.std(b, ddof=1):.3f}   between-item SD (DerSimonian-Laird) = {dersimonian_laird(b, v):.3f}")

    R.header("Out-of-sample fit, grouped 5-fold cross-validation, 3 repeats (Table S19)")
    specs = {"practice level (11 items)": R.DISC + R.CTRL,
             "three domain counts": ["nv_count", "ps_count", "ph_count"] + R.CTRL,
             "violent count + 3 non-violent items": R.NONVIOLENT + ["viol_count"] + R.CTRL}
    clusters = d[R.CLUSTER].unique(); res = {s: [] for s in specs}
    for rep in range(3):
        rng = np.random.default_rng(rep); fold_of = dict(zip(clusters, rng.permutation(len(clusters)) % 5))
        f = d[R.CLUSTER].map(fold_of).values
        for s, cols in specs.items():
            ll = [oos_loglik(d[f != k], d[f == k], cols) * (f == k).sum() for k in range(5)]
            res[s].append(sum(ll) / len(d))
    for s, v in res.items():
        print(f"  {s:38s} mean log-likelihood per child = {np.mean(v):.5f}   (repeats: {', '.join(f'{x:.5f}' for x in v)})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mics_punjab_analysis.dta")
