"""Generalized (partial proportional odds) ordered logit for Tables S3 and S4 and Fig. S6.

Python counterpart of the `gologit2 ..., vce(cluster HH1) autofit` command in ordered_logit.do.
Starting from a model in which every coefficient differs by threshold, the variable with the
least significant Wald test of equality is constrained to one coefficient, the model is
refitted, and this repeats until every remaining test is significant at 5 percent.
Standard errors are clustered by HH1; average marginal effects use the delta method.

Usage:  python3 generalized_ordered_logit.py DATA.dta
Writes: gologit_coefficients.csv, gologit_margins.csv, figure_S6.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2

DOMAINS = [
    ("Non-violent discipline", "o", [
        ("take_away_privileges", "Took away privileges"),
        ("explain_behaviour", "Explained behavior"),
        ("gave_something_else", "Gave something else to do")]),
    ("Psychological aggression", "s", [
        ("shouted_yelled_child", "Shouted or yelled at child"),
        ("name_calling_dumb_lazy", "Called dumb or lazy")]),
    ("Physical punishment", "^", [
        ("shook_child", "Shook child"),
        ("spanked_hit_slapped", "Spanked, hit or slapped"),
        ("hit_bottom_with_item", "Hit with object"),
        ("hit_face_head_ears", "Hit face, head or ears"),
        ("hand_arm_leg", "Hit hand, arm or leg"),
        ("beat_as_hard_one_could", "Beat child hard")]),
]
# Reference categories: richest quintile, urban, no education or preschool only, male.
XS = (["poor", "second", "middle", "fourth", "Rural", "Higher", "Secondary", "Middle",
       "Primary", "Female", "cage", "func_difficulty"]
      + [v for _, _, items in DOMAINS for v, _ in items] + ["school"])


def expit(z):
    return 1 / (1 + np.exp(-z))


class GeneralizedOrderedLogit:
    """P(y > e) = expit(a_e + x'b_e) for e = 0, 1, 2."""

    def __init__(self, data, xs):
        self.xs = xs
        self.X = data[xs].to_numpy(float)
        self.y = data["learning_score"].to_numpy(int)
        self.g = pd.factorize(data["HH1"])[0]
        self.n, self.k = self.X.shape
        self.K = self.k + 1
        self.mu, self.sd = self.X.mean(0), self.X.std(0)
        self.Z = np.column_stack([(self.X - self.mu) / self.sd, np.ones(self.n)])

    def _design(self, free):
        """Map free parameters to the 3 x K coefficients (constrained ones are shared)."""
        cols = []
        for j in range(self.k):
            if self.xs[j] in free:
                for e in range(3):
                    v = np.zeros(3 * self.K); v[e * self.K + j] = 1; cols.append(v)
            else:
                v = np.zeros(3 * self.K); v[[e * self.K + j for e in range(3)]] = 1; cols.append(v)
        for e in range(3):
            v = np.zeros(3 * self.K); v[e * self.K + self.k] = 1; cols.append(v)
        return np.array(cols).T

    def _score(self, b):
        F = expit(self.Z @ b.reshape(3, self.K).T)
        f = F * (1 - F)
        P = np.column_stack([1 - F[:, 0], F[:, 0] - F[:, 1], F[:, 1] - F[:, 2], F[:, 2]])
        py = P[np.arange(self.n), self.y]
        ok = bool((py > 0).all())
        py = np.where(py > 0, py, 1e-300)
        side = np.column_stack([(self.y == e + 1) * 1.0 - (self.y == e) * 1.0 for e in range(3)])
        return np.log(py).sum(), side * f / py[:, None], side, F, f, py, ok

    def _hessian(self, b):
        _, S, side, F, f, py, _ = self._score(b)
        fp = f * (1 - 2 * F)
        H = np.zeros((3 * self.K, 3 * self.K))
        for a in range(3):
            for c in range(3):
                w = -S[:, a] * S[:, c]
                if a == c:
                    w = w + side[:, a] * fp[:, a] / py
                H[a * self.K:(a + 1) * self.K, c * self.K:(c + 1) * self.K] = (self.Z * w[:, None]).T @ self.Z
        return H

    def fit(self, free, start=None):
        T = self._design(free)
        if start is None:
            start = np.zeros(3 * self.K)
            for e in range(3):
                q = (self.y > e).mean(); start[e * self.K + self.k] = np.log(q / (1 - q))
        th = np.linalg.lstsq(T, start, rcond=None)[0]
        ll = self._score(T @ th)[0]
        for _ in range(100):                                   # Newton-Raphson with step halving
            S = self._score(T @ th)[1]
            grad = T.T @ np.concatenate([self.Z.T @ S[:, e] for e in range(3)])
            step = np.linalg.solve(-(T.T @ self._hessian(T @ th) @ T), grad)
            a = 1.0
            while a > 1e-8:
                new, *_, ok = self._score(T @ (th + a * step))
                if ok and new >= ll - 1e-10:
                    break
                a /= 2
            th, ll = th + a * step, new
            if abs(grad @ step) < 1e-10:
                break
        b = T @ th
        S = self._score(b)[1]
        bread = np.linalg.inv(-(T.T @ self._hessian(b) @ T))
        U = np.concatenate([self.Z * S[:, [e]] for e in range(3)], 1) @ T
        G = self.g.max() + 1
        UG = np.zeros((G, U.shape[1])); np.add.at(UG, self.g, U)
        V = T @ (bread @ (UG.T @ UG) @ bread * G / (G - 1)) @ T.T
        A = np.zeros((3 * self.K, 3 * self.K))                 # back to the original units
        for e in range(3):
            for j in range(self.k):
                A[e * self.K + j, e * self.K + j] = 1 / self.sd[j]
                A[e * self.K + self.k, e * self.K + j] = -self.mu[j] / self.sd[j]
            A[e * self.K + self.k, e * self.K + self.k] = 1
        return {"b": A @ b, "V": A @ V @ A.T, "ll": ll, "start": b, "free": list(free)}

    def equality_p(self, r, x):
        j = self.xs.index(x)
        R = np.zeros((2, 3 * self.K))
        R[:, j] = 1; R[0, self.K + j] = -1; R[1, 2 * self.K + j] = -1
        t = R @ r["b"]
        return chi2.sf(t @ np.linalg.solve(R @ r["V"] @ R.T, t), 2)

    def autofit(self, alpha=0.05):
        free = list(self.xs)
        r = self.fit(free)
        while free:
            p = {x: self.equality_p(r, x) for x in free}
            worst = max(p, key=p.get)
            if p[worst] <= alpha:
                break
            free.remove(worst)
            r = self.fit(free, r["start"])
        return r

    def margins(self, r):
        X1 = np.column_stack([self.X, np.ones(self.n)])
        B = r["b"].reshape(3, self.K)
        F = expit(X1 @ B.T); f = F * (1 - F); fp = f * (1 - 2 * F)
        rows = []
        for j in range(self.k):
            m, J = [], []
            for e in range(3):
                g = np.zeros(3 * self.K)
                g[e * self.K:(e + 1) * self.K] = (fp[:, [e]] * B[e, j] * X1).mean(0)
                g[e * self.K + j] += f[:, e].mean()
                m.append((f[:, e] * B[e, j]).mean()); J.append(g)
            est, se = [], []
            for w in [(-1, 0, 0), (1, -1, 0), (0, 1, -1), (0, 0, 1)]:   # categories 0 to 3
                g = sum(w[e] * J[e] for e in range(3))
                est.append(sum(w[e] * m[e] for e in range(3))); se.append(np.sqrt(g @ r["V"] @ g))
            rows.append(est + se)
        return pd.DataFrame(rows, index=self.xs, columns=[f"a{c}" for c in range(4)] + [f"s{c}" for c in range(4)])


def figure(A, path):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 4, figsize=(6.5, 3.5), sharey=True, layout="constrained")
    pos, lab, heads = [], [], []
    for c, (ax, title) in enumerate(zip(axs, ["No skills", "One skill", "Two skills", "All three skills"])):
        y = 0
        for domain, marker, items in DOMAINS:
            if c == 0:
                heads.append(len(lab)); pos.append(y); lab.append(domain)
            y += 1
            for v, name in items:
                ax.errorbar(100 * A.loc[v, f"a{c}"], y, xerr=196 * A.loc[v, f"s{c}"], fmt=marker,
                            color="black", ms=3.6, lw=0.9, capsize=1.8)
                if c == 0:
                    pos.append(y); lab.append(name)
                y += 1
            y += 0.35
        ax.axvline(0, color="#8a8a8a", lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.set_xlim(-9.2, 9.2); ax.set_xticks([-8, -4, 0, 4, 8]); ax.set_title(title)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(pos); axs[0].set_yticklabels(lab); axs[0].set_ylim(y - 0.6, -0.7)
    for i in heads:
        axs[0].get_yticklabels()[i].set_fontweight("bold")
    fig.supxlabel("Average marginal effect on the probability (percentage points)", fontsize=9)
    fig.savefig(path, dpi=400, bbox_inches="tight")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    d = pd.read_stata(sys.argv[1], convert_categoricals=False)
    keep = [x for x in XS if x != "func_difficulty"] + ["cdisability", "learning_score", "HH1"]
    data = d[keep].dropna()
    data = data.assign(func_difficulty=2 - data["cdisability"])        # 1 = has a functional difficulty
    print("N =", len(data), "| clusters =", data["HH1"].nunique())
    model = GeneralizedOrderedLogit(data, XS)
    r = model.autofit()
    print("Coefficients that differ by threshold:", ", ".join(r["free"]))
    B = r["b"].reshape(3, model.K).T
    S = np.sqrt(np.diag(r["V"])).reshape(3, model.K).T
    pd.DataFrame(np.hstack([B, S]), index=XS + ["_cons"],
                 columns=["b0", "b1", "b2", "se0", "se1", "se2"]).to_csv("gologit_coefficients.csv")
    A = model.margins(r)
    A.to_csv("gologit_margins.csv")
    figure(A, "figure_S6.png")
