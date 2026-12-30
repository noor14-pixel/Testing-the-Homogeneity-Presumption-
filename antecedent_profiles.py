"""Antecedent profiles of the eleven practices (main-text Table 5; Supplementary
Tables S14, S16 and S17).

One logit per practice on a constant and the 19 covariates of the extended
specification. The eleven models are stacked and their scores summed within
cluster, so the covariance matrix includes the cross-practice terms. The script
then runs (a) Wald tests of equal coefficients across practices and (b) a
rank-one (proportionality) test fitted by minimum distance.

Usage: python3 antecedent_profiles.py [mics_punjab_analysis.dta]
Writes profile_homogeneity_wald.csv, table_s16_coefficients.csv and
table_s17_proportionality.csv.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import chi2
import robustness_tests as R

RETAINED = ["take_away_privileges", "explain_behaviour", "gave_something_else", "shouted_yelled_child",
            "name_calling_dumb_lazy", "shook_child", "spanked_hit_slapped", "hit_face_head_ears", "hand_arm_leg"]


def logit_irls(X, y):
    k = X.shape[1]; b = np.zeros(k)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X, X.T @ (y - p)); b += step
        if np.abs(step).max() < 1e-9: break
    p = 1 / (1 + np.exp(-X @ b))
    return b, np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X), (y - p)[:, None] * X


def stacked(path):
    df = R.build_data(path)
    d = df.dropna(subset=R.DISC + R.CTRL + [R.OUTCOME, R.CLUSTER] + R.EXTRA).reset_index(drop=True)
    covs = R.CTRL + R.EXTRA
    X = np.column_stack([np.ones(len(d)), d[covs].values.astype(float)])
    k = X.shape[1]; P = len(R.DISC)
    fits = [logit_irls(X, d[v].values.astype(float)) for v in R.DISC]
    cl = pd.factorize(d[R.CLUSTER])[0]; G = cl.max() + 1
    S = np.zeros((G, P * k)); Ainv = np.zeros((P * k, P * k))
    for j, (b, A, sc) in enumerate(fits):
        np.add.at(S[:, j * k:(j + 1) * k], cl, sc); Ainv[j * k:(j + 1) * k, j * k:(j + 1) * k] = A
    V = Ainv @ (S.T @ S * (G / (G - 1))) @ Ainv
    beta = np.concatenate([f[0] for f in fits])
    return d, ["const"] + covs, k, P, beta, V, G


def equality_tests(names, k, P, beta, V):
    def test(vars_, plist, label):
        rows = []
        for var in vars_:
            ci = names.index(var)
            for a, b in zip(plist[:-1], plist[1:]):
                r = np.zeros(P * k); r[R.DISC.index(a) * k + ci] = 1; r[R.DISC.index(b) * k + ci] = -1; rows.append(r)
        Rm = np.array(rows); rb = Rm @ beta
        w = float(rb @ np.linalg.solve(Rm @ V @ Rm.T, rb)); df_ = len(rows); p = 1 - chi2.cdf(w, df_)
        print(f"  {label:60s} chi2({df_:3d}) = {w:8.2f}  p = {p:.4g}")
        return w, df_, p
    res = []
    for plist, pl in [(R.DISC, "all 11 practices"), (RETAINED, "9 retained practices"), (R.VIOLENT, "8 violent items")]:
        res.append(("belief", pl) + test(["belief"], plist, f"belief equal across {pl}"))
        res.append(("child_aggr", pl) + test(["child_aggr"], plist, f"perceived child aggression equal across {pl}"))
        res.append(("all covariates", pl) + test(names[1:], plist, f"all {len(names) - 1} covariates equal across {pl}"))
    pd.DataFrame(res, columns=["covariate", "practices", "chi2", "df", "p"]).to_csv("profile_homogeneity_wald.csv", index=False)


def proportionality(names, k, P, beta, V):
    """Rank-one restriction B[j, c] = lambda_j * gamma_c on the non-constant coefficients."""
    idx = [j * k + c for j in range(P) for c in range(1, k)]
    b = beta[idx]; Vb = V[np.ix_(idx, idx)]; W = np.linalg.inv(Vb); K = k - 1
    B = b.reshape(P, K)
    u, s, vt = np.linalg.svd(B, full_matrices=False)
    lam, gam = u[:, 0] * s[0], vt[0]                      # unweighted rank-one start
    for _ in range(500):                                  # alternating GLS
        A = np.kron(lam[:, None], np.eye(K)); gam = np.linalg.solve(A.T @ W @ A, A.T @ W @ b)
        C = np.kron(np.eye(P), gam[:, None]); lam_new = np.linalg.solve(C.T @ W @ C, C.T @ W @ b)
        if np.abs(lam_new - lam).max() < 1e-10: lam = lam_new; break
        lam = lam_new
    e = b - np.kron(lam, gam); Q = float(e @ W @ e); df_ = P * K - (P + K - 1)
    share_w = 1 - Q / float(b @ W @ b)
    share_unw = 1 - np.sum((B - np.outer(lam, gam)) ** 2) / np.sum(B ** 2)   # at the weighted fit
    print(f"  rank-one test: chi2({df_}) = {Q:.1f}, p = {1 - chi2.cdf(Q, df_):.3g}")
    print(f"  share of coefficient variation captured: {100 * share_w:.0f}% weighted, {100 * share_unw:.0f}% unweighted")
    rows = []
    for c in range(K):                                    # one covariate at a time, loadings fixed
        ic = [j * K + c for j in range(P)]
        Wc = np.linalg.inv(Vb[np.ix_(ic, ic)]); bc = b[ic]
        g = float(lam @ Wc @ bc) / float(lam @ Wc @ lam); r = bc - lam * g; q = float(r @ Wc @ r)
        rows.append({"covariate": names[c + 1], "chi2": round(q, 2), "df": P - 1, "p": 1 - chi2.cdf(q, P - 1)})
    t = pd.DataFrame(rows).sort_values("chi2", ascending=False)
    print(t.to_string(index=False))
    print(f"  rejected at 5%: {(t['p'] < 0.05).sum()} of {K} covariates")
    t.to_csv("table_s17_proportionality.csv", index=False)


def main(path):
    d, names, k, P, beta, V, G = stacked(path)
    print(f"N = {len(d)}, clusters = {G}")
    se = np.sqrt(np.diag(V))
    tab = pd.DataFrame({v: beta[j * k:(j + 1) * k] for j, v in enumerate(R.DISC)}, index=names)
    zt = pd.DataFrame({v: (beta / se)[j * k:(j + 1) * k] for j, v in enumerate(R.DISC)}, index=names)
    tab.round(3).to_csv("table_s16_coefficients.csv"); zt.round(2).to_csv("table_s16_zstats.csv")
    print("\nbelief and perceived child aggression by practice (log-odds, SE):")
    for j, v in enumerate(R.DISC):
        ib, ia = j * k + names.index("belief"), j * k + names.index("child_aggr")
        print(f"  {v:26s} belief {beta[ib]:6.3f} ({se[ib]:.3f})   aggression {beta[ia]:6.3f} ({se[ia]:.3f})")
    R.header("Equality of coefficients across practices (Table 5, Table S14)")
    equality_tests(names, k, P, beta, V)
    R.header("Proportionality of the covariate profile (Table S17)")
    proportionality(names, k, P, beta, V)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mics_punjab_analysis.dta")
