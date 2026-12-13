# Real-World Data Project (Health): Predicting Diabetes from Patient Records

End-to-end analysis of **768 real patient records** (Pima Indians Diabetes dataset, US National Institute of Diabetes and Digestive and Kidney Diseases): data audit and cleaning, exploratory and statistical analysis, predictive modelling, a screening-threshold analysis, and a written report.

**Read the full report: [REPORT.md](REPORT.md)** (also available as `REPORT.pdf`).

## Question

Which routinely collected measurements are linked to diabetes, and can a model reliably flag patients who need follow-up testing?

## What was done

| Stage | Details |
|---|---|
| Data audit | No empty cells, but **374 insulin and 227 skinfold values are 0**, which is physically impossible: disguised missing data. 5 columns affected. |
| Cleaning | Impossible zeros set to missing; median imputation done **inside the model pipeline on training data only** (no leakage). Missingness tested for informativeness (not significant). |
| EDA and statistics | Distributions by outcome, Spearman correlations, diabetes rate by glucose/BMI/age band with Wilson confidence intervals, Mann-Whitney tests with Bonferroni correction. |
| Modelling | Stratified 80/20 split made first. Logistic Regression, Random Forest and Gradient Boosting tuned with 5-fold CV. Simplest model within 0.01 AUC of the best was chosen (rule fixed in advance). |
| Evaluation | ROC AUC with bootstrap confidence intervals on the held-out test set (used once), precision-recall, calibration, Brier score. |
| Decision threshold | Chosen on **out-of-fold training predictions** to reach 80% sensitivity; compared with the default 0.5 on the test set, translated into outcomes per 1,000 patients. |
| Interpretation | Permutation importance, bootstrap odds ratios, partial-dependence curves, and a glucose-ablation check. |

## Headline results

- **Test ROC AUC 0.82** (95% CI 0.74-0.88) for Logistic Regression; the three algorithms are statistically indistinguishable.
- At the default 0.5 cut-off the model **misses 46% of diabetic patients** (sensitivity 54%); lowering the cut-off to 0.29 gives **81% sensitivity and 68% specificity**, at the price of more false alarms (PPV 58%).
- **Glucose dominates**: removing it drops cross-validated AUC from 0.84 to 0.77. Because diabetes is diagnosed from glucose results, this is partly circular, and the report says so.
- Age and insulin look strong alone but have no clear adjusted effect, because they share information with pregnancies and glucose.

> **Not a clinical tool.** The data covers one population (Pima women aged 21+), is small, and dates from the 1980s. See the Limitations section of the report.

## Project structure

```
.
├── diabetes_analysis.py     # full pipeline; regenerates everything below
├── REPORT.md / REPORT.pdf   # the written report with all figures
├── requirements.txt
├── data/
│   ├── diabetes_raw.csv     # original file (copy of plotly/datasets diabetes.csv)
│   └── diabetes_clean.csv   # impossible zeros converted to missing
└── outputs/
    ├── 01_...12_*.png       # 12 figures
    └── *.csv, results.json  # cleaning log, tests, model comparison, thresholds, odds ratios, importances
```

## How to run

```bash
pip install -r requirements.txt
python diabetes_analysis.py
```

Runs in about a minute. Random seed fixed at 42, so results are reproducible.

## Data source

Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C. and Johannes, R.S. (1988). *Using the ADAP learning algorithm to forecast the onset of diabetes mellitus.* Proceedings of the Symposium on Computer Applications and Medical Care. The CSV is a copy from the public `plotly/datasets` GitHub repository.

## Tools

Python, pandas, NumPy, SciPy, scikit-learn, Matplotlib, Seaborn.
