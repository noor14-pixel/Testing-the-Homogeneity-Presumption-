# Replication materials

Syed, N., Shakoor, A. K., Shehzad, M., & Imtiaz, E. Testing the homogeneity presumption behind
composite household-behavior indicators: Child discipline and early learning in Punjab, Pakistan.
Submitted to *Survey Research Methods*.

These files reproduce the results reported in the article and its Supplementary Material. The
analysis tests whether the items that a composite indicator pools share one coefficient, using the
child discipline module of the Punjab Multiple Indicator Cluster Survey (MICS) 2017-18.

## Data

The microdata are not included, because UNICEF's terms of use do not allow redistribution.

- Source: Bureau of Statistics, Punjab, & United Nations Children's Fund (2021). *Multiple Indicator
  Cluster Survey 2017-2018, Punjab* (Reference ID PAK_2017_MICS-PUN_v01_M) [Data set].
  IHSN Central Data Catalog. https://catalog.ihsn.org/catalog/8809
- Access: the data can be requested free of charge from UNICEF's MICS programme
  (https://mics.unicef.org) after registering.

All scripts read one analysis file, `mics_punjab_analysis.dta`. It contains 15,739 children aged 3 to 4 years
from the under-five questionnaire, merged with their
household record and their mother's or caregiver's record (keys HH1, HH2 and LN). The variables
used in the analysis are the eleven discipline items, the three literacy and numeracy items
(EC6 to EC8) and the Learning Index built from them, the controls listed in the article, and the
MICS child weight (`chweight`). The code that built `mics_punjab_analysis.dta` from the original MICS files is not
included; the analysis starts from this file. Place `mics_punjab_analysis.dta` in the same folder as the scripts.

The estimation sample is the 15,590 children with complete data on the model variables
(15,460 for the specifications with the added controls). Children are selected by MICS on age in
years (3 or 4); age in months, computed from the dates of birth and interview, ranges from 35 to
60 for 36 children.

## Software

- Stata with `estout` and `gologit2` (`ssc install estout`, `ssc install gologit2`)
- Python 3.12 with numpy, pandas and scipy (`generalized_ordered_logit.py` also needs matplotlib); `random_forests.ipynb` also needs scikit-learn,
  imbalanced-learn, matplotlib, seaborn and graphviz

## Files and what they reproduce

| File | Reproduces |
| --- | --- |
| `descriptives.py` | Table 2 (descriptive statistics) |
| `ordered_logit.do` | Table 3 and Fig. 1 (ordered logit, average marginal effects); Tables S2-S4 and Fig. S6 (generalized ordered logit) |
| `generalized_ordered_logit.py` | Tables S3 and S4 and Fig. S6: Python version of the generalized ordered logit in `ordered_logit.do`; draws the published Fig. S6 |
| `homogeneity_tests.py` | Table 4 (aggregate versus practice-level codings, Wald tests of homogeneity) |
| `robustness_tests.py` | Section 5.5 and Section S7: survey weights, added controls, count models (Tables S8-S13). Also holds the data preparation and model functions used by the other Python scripts |
| `antecedent_profiles.py` | Table 5 and Sections S8 and S11: stacked logits, equality tests and the proportionality test (Tables S14, S16, S17) |
| `beating_diagnostics.py` | Section S10: diagnostics for the beating estimate and the psychological-physical contrast |
| `division_dispersion_cv.py` | Tables S18 and S19: division effects, size of the heterogeneity, cross-validated fit |
| `item_level_outcomes.py` | Section S13: tests with each literacy and numeracy item as the outcome (Table S21) |
| `simulation_size_power.py` | Section S12: size and power of the Wald test (Table S20) |
| `random_forests.ipynb` | Sections S5 and S9: exploratory Random Forests (Tables S5 and S15, Figs. S7-S9). The Leave-One-Covariate-Out analysis (Section S6, Tables S6 and S7) is not included |

## How to run

```
python3 descriptives.py
stata -b do ordered_logit.do
python3 generalized_ordered_logit.py mics_punjab_analysis.dta
python3 homogeneity_tests.py
python3 robustness_tests.py
python3 antecedent_profiles.py
python3 beating_diagnostics.py
python3 division_dispersion_cv.py
python3 item_level_outcomes.py --data mics_punjab_analysis.dta --out item_results.json
python3 simulation_size_power.py --data mics_punjab_analysis.dta --out results.jsonl
```

Then open `random_forests.ipynb` in Jupyter and run all cells.

`simulation_size_power.py --check` only verifies the baseline and runs in seconds; the full
simulation takes about an hour or more. `division_dispersion_cv.py` refits each model fifteen
times for the cross-validation and takes several minutes.

## Notes

- `homogeneity_tests.py` and `robustness_tests.py` check their output against the published
  values and print PASS or FAIL.
- The average marginal effects in Tables 3 and 4 come from Stata, where `margins, dydx(*)` treats
  the 0/1 practice indicators as continuous. The Python scripts compute discrete changes from 0 to 1
  instead, so their marginal effects differ slightly (by up to about 0.25 percentage points). The
  coefficients and all Wald statistics agree exactly.
- The cross-validation folds are drawn with fixed seeds (0, 1 and 2), so the values in Table S19
  are reproduced exactly.
- `ordered_logit.do` also estimates a multilevel ordered logit (`meologit`) as an additional
  check; it is not reported in the article.

## License

MIT (see `LICENSE`).
