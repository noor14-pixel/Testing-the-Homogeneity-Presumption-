"""Descriptive statistics for all variables used in the analysis (Table 2).

Usage: python3 descriptives.py [mics_punjab_analysis.dta]
Writes table2_descriptives.csv.
"""
import sys
import numpy as np
import pandas as pd
import robustness_tests as R

ROWS = [("cage", "Age (months)"), ("Female", "Female"), ("cdisability", "Functional difficulty"),
        ("school", "Attended preschool"), ("mother_edu", "Mother's education level"),
        ("wealth", "Wealth index"), ("Urban", "Urban"),
        ("take_away_privileges", "Took away privileges"), ("explain_behaviour", "Explained behavior"),
        ("shook_child", "Shook child"), ("shouted_yelled_child", "Shouted or yelled at child"),
        ("gave_something_else", "Gave something else to do"), ("spanked_hit_slapped", "Spanked, hit or slapped"),
        ("hit_bottom_with_item", "Hit bottom with object"), ("name_calling_dumb_lazy", "Called dumb, lazy or stupid"),
        ("hit_face_head_ears", "Hit face, head or ears"), ("hand_arm_leg", "Hit hand, arm or leg"),
        ("beat_as_hard_one_could", "Beat as hard as one could"), ("learning_score", "Learning score")]


def main(path):
    df = R.build_data(path)
    # mother's education 0 (none or preschool) to 4 (higher); wealth quintile 1 (poorest) to 5 (richest)
    df["mother_edu"] = df["melevel"].cat.codes.replace(-1, np.nan)
    wq = {"Poorest": 1, "Second": 2, "Middle": 3, "Fourth": 4, "Richest": 5}
    df["wealth"] = df["windex5"].astype(str).map(wq)
    df["Female"] = R.to_numeric(df["Female"]); df["Urban"] = pd.to_numeric(df["Urban"])
    d = df[df["cage"].notna()]          # all children with a recorded age
    out = []
    for v, lab in ROWS:
        s = d[v].dropna().astype(float)
        out.append({"Variable": lab, "Obs": len(s), "Mean": s.mean(), "Std. dev.": s.std(),
                    "Min": s.min(), "Max": s.max()})
    t = pd.DataFrame(out)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    t.to_csv("table2_descriptives.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mics_punjab_analysis.dta")
