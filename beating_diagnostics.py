"""Diagnostics for the beating estimate and the psychological-physical contrast
(Supplementary Section S10).

Usage: python3 beating_diagnostics.py [mics_punjab_analysis.dta]
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import chi2
import robustness_tests as R

BEAT, OBJ = "beat_as_hard_one_could", "hit_bottom_with_item"


def coef(m, v):
    j = m["xcols"].index(v)
    return m["beta"][j], m["se"][j]


def show(label, m, v):
    b, se = coef(m, v)
    print(f"  {label:52s} b = {b:7.3f}  (SE {se:.3f})  AME no skills = {R.ame_binary(m, v)[0]:6.2f} pp")


def contrast(m, a, b, label):
    """Average coefficient of group a minus average of group b."""
    r = np.zeros(len(m["beta"]))
    for v in a: r[m["xcols"].index(v)] += 1 / len(a)
    for v in b: r[m["xcols"].index(v)] -= 1 / len(b)
    est = r @ m["beta"]; se = np.sqrt(r @ m["V"] @ r); w = (est / se) ** 2
    print(f"  {label:52s} {est:7.3f}  (SE {se:.3f})  chi2(1) = {w:6.2f}  p = {1 - chi2.cdf(w, 1):.4g}")


def main(path):
    df = R.build_data(path)
    d = df.dropna(subset=R.DISC + R.CTRL + [R.OUTCOME, R.CLUSTER]).reset_index(drop=True)
    print(f"N = {len(d)}")

    R.header("Collinearity")
    others = [v for v in R.DISC if v != BEAT]
    print("  correlation of beating with other practices:")
    print(d[others].corrwith(d[BEAT]).round(3).sort_values(ascending=False).to_string())
    X = d[others + R.CTRL].values.astype(float); X = np.column_stack([np.ones(len(d)), X])
    y = d[BEAT].values.astype(float)
    resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    print(f"  variance inflation factor = {1 / (resid.var() / y.var()):.2f}")

    R.header("Beating coefficient under different sets of practices")
    show("alone with the controls", R.fit(d, [BEAT] + R.CTRL), BEAT)
    show("with the six physical items", R.fit(d, R.PHYSICAL + R.CTRL), BEAT)
    show("with the eight violent items", R.fit(d, R.VIOLENT + R.CTRL), BEAT)
    show("full model (all eleven practices)", R.fit(d, R.DISC + R.CTRL), BEAT)
    for drop in [OBJ, "hand_arm_leg", "shook_child"]:
        show(f"full model without {drop}", R.fit(d, [v for v in R.DISC if v != drop] + R.CTRL), BEAT)

    R.header("Overlap with hitting with an object")
    nb, no = int(d[BEAT].sum()), int(d[OBJ].sum()); both = int((d[BEAT] * d[OBJ]).sum())
    print(f"  hit with object: {no}; also beaten: {both} ({100 * both / no:.1f}%)")
    print(f"  beaten: {nb}; also hit with object: {both} ({100 * both / nb:.1f}%); beaten without object: {nb - both}")
    other_phys = [v for v in R.PHYSICAL if v != BEAT]
    print(f"  beaten children with at least one other physical practice: {100 * (d.loc[d[BEAT] == 1, other_phys].max(axis=1)).mean():.1f}%")
    d["beat_only"] = ((d[BEAT] == 1) & (d[OBJ] == 0)).astype(float)
    d["beat_and_obj"] = ((d[BEAT] == 1) & (d[OBJ] == 1)).astype(float)
    d["obj_only"] = ((d[BEAT] == 0) & (d[OBJ] == 1)).astype(float)
    rest = [v for v in R.DISC if v not in (BEAT, OBJ)]
    m = R.fit(d, ["beat_only", "beat_and_obj", "obj_only"] + rest + R.CTRL)
    for v in ["beat_only", "beat_and_obj", "obj_only"]:
        b, se = coef(m, v); z = b / se
        print(f"  {v:14s} b = {b:7.3f}  (SE {se:.3f}, p = {1 - chi2.cdf(z * z, 1):.3f})")

    R.header("Ad hoc severity grouping")
    d["minor_phys"] = d[["shook_child", "spanked_hit_slapped", "hand_arm_leg"]].max(axis=1)
    d["severe_phys"] = d[["hit_face_head_ears", OBJ, BEAT]].max(axis=1)
    print(f"  prevalence: minor {100 * d['minor_phys'].mean():.1f}%, severe {100 * d['severe_phys'].mean():.1f}%")
    m = R.fit(d, R.NONVIOLENT + R.PSYCH + ["minor_phys", "severe_phys"] + R.CTRL)
    for v in ["minor_phys", "severe_phys"]:
        b, se = coef(m, v); z = b / se
        print(f"  {v:14s} b = {b:7.3f}  (SE {se:.3f}, p = {1 - chi2.cdf(z * z, 1):.3f})")

    R.header("Contrasts between domains (practice-level model)")
    m = R.fit(d, R.DISC + R.CTRL)
    contrast(m, R.PSYCH, R.PHYS_NB, "psychological minus physical (excl. beating)")
    contrast(m, R.NONVIOLENT, R.PSYCH, "non-violent minus psychological")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mics_punjab_analysis.dta")
