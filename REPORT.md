# Predicting Diabetes from Patient Records: A Health Data Project

*Domain: healthcare. Data: 768 real patient records (Pima Indians Diabetes dataset, US National Institute of Diabetes and Digestive and Kidney Diseases). Tools: Python, pandas, SciPy, scikit-learn, Matplotlib, Seaborn.*

## 1. Executive summary

**Question.** Which routinely collected measurements are linked to diabetes, and can a model reliably flag patients who need follow-up testing?

**Answer in short**

- **35% of the 768 patients have diabetes.** 8 of the 8 measurements differ significantly between diabetic and non-diabetic patients (Section 5); the strongest single signals are Glucose, Insulin, BMI.
- **A Logistic Regression model ranks patients well but not perfectly:** test ROC AUC **0.82** (95% CI 0.74-0.88), against 0.50 for guessing. At the default 0.5 cut-off it is right for 71% of patients (always answering "no diabetes" scores 65%) but **misses 46% of the diabetic patients**, which is why the cut-off needs adjusting for screening.
- **For screening, the cut-off matters more than the algorithm.** Tuned to catch at least 80% of cases on training data, the model detected **81%** of diabetic test patients and cleared **68%** of healthy ones. The price is false alarms: only **58%** of flagged patients actually have diabetes.
- **Three different algorithms perform about the same** (CV AUC range 0.012), so the simplest one, Logistic Regression, was chosen: nothing is gained by a more complex model on this data.
- **One measurement does most of the work:** glucose. Without it, cross-validated AUC falls from 0.84 to 0.77. Since diabetes is diagnosed from glucose results, this is partly circular (Section 7).
- **Data quality was the biggest practical issue:** 374 insulin and 227 skinfold readings were recorded as 0, which is physically impossible. Treating these zeros as real values would have corrupted every average and model.

> **Not a clinical tool.** The data covers one population, is small, and dates from 1988. See Limitations.

## 2. Context and data

| | |
|---|---|
| Source | Smith et al. (1988), NIDDK; copy from the `plotly/datasets` GitHub repository |
| Population | Women aged 21 or older of Pima Indian heritage, Phoenix, Arizona |
| Rows / columns | 768 patients, 8 measurements + 1 outcome |
| Outcome | `outcome` = 1 if the patient was diagnosed with diabetes (268 patients, 34.9%) |
| Missing cells | 0 (but see below: missing values are disguised as zeros) |
| Duplicates | 0 |

| Measurement | Meaning |
|---|---|
| Pregnancies | number of times pregnant |
| Glucose | plasma glucose 2 hours into an oral glucose tolerance test |
| Blood pressure | diastolic, mmHg |
| Skin thickness | triceps skinfold, mm (a body-fat proxy) |
| Insulin | serum insulin 2 hours into the test |
| BMI | body mass index |
| Pedigree | diabetes pedigree function: a score of diabetes history in relatives |
| Age | years |

## 3. Data audit and cleaning

The file has no empty cells, which looks clean but is misleading. Five columns contain zeros where 0 is physiologically impossible (a living patient cannot have 0 blood pressure or 0 BMI):

![Hidden missing values](outputs/01_hidden_missing_values.png)

| column | impossible_zeros | pct_of_rows | treatment |
|---|---|---|---|
| glucose | 5 | 0.7 | set to missing; median-imputed inside the model pipeline (train only) |
| blood_pressure | 35 | 4.6 | set to missing; median-imputed inside the model pipeline (train only) |
| skin_thickness | 227 | 29.6 | set to missing; median-imputed inside the model pipeline (train only) |
| insulin | 374 | 48.7 | set to missing; median-imputed inside the model pipeline (train only) |
| bmi | 11 | 1.4 | set to missing; median-imputed inside the model pipeline (train only) |

**Treatment.** The zeros were converted to missing values. They were *not* filled in at this stage; imputation (median) happens inside the modelling pipeline and is fitted on training data only, so no information from the test set leaks in. The model also receives an indicator for "was missing". Insulin is missing for 49% of patients, so it is the lowest-quality measurement.

**Is the missingness informative?** Patients with no insulin reading have a diabetes rate of 37% versus 33% for those with one (chi-square p = 0.290); for skinfold it is 39% versus 33% (p = 0.169). Neither difference is statistically significant, so there is no evidence that a missing reading signals diabetes status; median imputation is reasonable.

## 4. Exploratory analysis

![Distributions](outputs/02_distributions_by_outcome.png)

The diabetic group sits higher on every measurement; the shift is largest for Glucose, Insulin and smallest for Diastolic BP, Diabetes pedigree function (see the table in Section 5).

![Correlation heatmap](outputs/04_correlation_heatmap.png)

The most strongly related pairs of measurements are **Triceps skinfold and BMI** (Spearman rho = 0.69), **Glucose and Insulin** (0.66) and **Pregnancies and Age** (0.61). Overlapping measurements share information, so a model's importance scores for them should be read as a group, not as precise single-variable effects.

### Risk by clinical band

![Risk by band](outputs/05_risk_by_band.png)

The widest spread in diabetes rate across bands is for **glucose**.

- **Glucose:** 9% of patients with glucose <100 have diabetes versus 82% of those at 160+.
- **Age:** 21% in the 21-29 group versus 55% at the highest band (40-49).
- **BMI:** 6% for BMI <25 versus 47% for 35+.

(Error bars are 95% Wilson confidence intervals; bands with few patients have wide intervals.)

## 5. Statistical comparison of the two groups

Each measurement was compared between diabetic and non-diabetic patients with a Mann-Whitney U test (no normality assumption; Bonferroni-corrected for 8 tests). The "univariate AUC" is the probability that a randomly chosen diabetic patient has a higher value than a randomly chosen non-diabetic patient (0.5 = no difference).

| Measurement | Patients with a reading | Median (no diabetes) | Median (diabetes) | Univariate AUC | p (Bonferroni) |
|---|---|---|---|---|---|
| Glucose (mg/dL, 2h OGTT) | 763 | 107.00 | 140.00 | 0.79 | <0.001 |
| Insulin (mu U/ml, 2h) | 394 | 102.50 | 169.50 | 0.73 | <0.001 |
| BMI (kg/m²) | 757 | 30.10 | 34.30 | 0.69 | <0.001 |
| Age (years) | 768 | 27.00 | 36.00 | 0.69 | <0.001 |
| Triceps skinfold (mm) | 541 | 27.00 | 32.00 | 0.66 | <0.001 |
| Pregnancies | 768 | 2.00 | 4.00 | 0.62 | <0.001 |
| Diastolic BP (mmHg) | 733 | 70.00 | 74.50 | 0.61 | <0.001 |
| Diabetes pedigree function | 768 | 0.34 | 0.45 | 0.61 | <0.001 |

![Univariate effect](outputs/03_univariate_effect.png)

8 of 8 measurements differ significantly after correction. Even the strongest (Glucose, AUC 0.79) leaves large overlap between the groups, which is why combining measurements in a model helps but cannot be perfect.

## 6. Predictive modelling

**Design**

- 80/20 stratified split (614 training / 154 test patients) made **before** any fitting; the test set was used once at the end.
- Three models were tuned with 5-fold cross-validation on the training set, maximising ROC AUC: Logistic Regression, Random Forest and Gradient Boosting. Median imputation and scaling are part of the pipeline so they are re-fitted inside each fold.
- **Model choice rule, fixed in advance:** the simplest model within 0.01 CV-AUC of the best one. Selected: **Logistic Regression**.
- Metrics: ROC AUC (ranking quality), average precision, Brier score (probability quality), and sensitivity/specificity/PPV/NPV at chosen thresholds. Accuracy alone is misleading here because 65% of patients are non-diabetic.

| Model | CV AUC (train) | Test AUC | Test AUC 95% CI | Avg precision | Brier |
|---|---|---|---|---|---|
| Logistic Regression | 0.840 | 0.815 | 0.74-0.88 | 0.683 | 0.170 |
| Random Forest | 0.838 | 0.807 | 0.73-0.87 | 0.674 | 0.169 |
| Gradient Boosting | 0.829 | 0.817 | 0.75-0.88 | 0.668 | 0.166 |
| Baseline (always predict prior) | n/a | 0.500 | 0.50-0.50 | 0.351 | 0.228 |

![Model comparison](outputs/06_model_comparison.png)

All models' test-set confidence intervals overlap, so the data cannot distinguish them. With only 154 test patients, a single AUC value is uncertain by roughly ±0.07, so small differences between models should not be over-interpreted. (Cross-validation scores of tuned models are slightly optimistic because the same folds picked the settings.)

![ROC and PR curves](outputs/07_roc_and_pr.png)

### Choosing a decision threshold

A model outputs a probability; turning it into "flag / don't flag" needs a threshold. For a screening setting, missing a diabetic patient costs more than an extra confirmatory test, so the threshold was chosen to reach at least 80% sensitivity on **out-of-fold predictions from the training set only**, giving **0.29**.

![Threshold trade-off](outputs/09_threshold_tradeoff.png)

Results on the held-out test patients:

| Operating point | threshold | sensitivity | specificity | PPV | NPV | accuracy | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| Default threshold 0.5 | 0.50 | 0.54 | 0.81 | 0.60 | 0.76 | 0.71 | 29 | 19 | 81 | 25 |
| Screening threshold 0.29 | 0.29 | 0.81 | 0.68 | 0.58 | 0.87 | 0.73 | 44 | 32 | 68 | 10 |

![Confusion matrices](outputs/08_confusion_matrices.png)

**What this means for 1,000 patients with the same diabetes rate as this dataset (35%, about 349 diabetic):**

| | Caught | Missed | False alarms |
|---|---|---|---|
| Default threshold 0.5 | 187 | 162 | 124 |
| Screening threshold 0.29 | 284 | 65 | 208 |

Lowering the threshold catches about 97 more diabetic patients per 1,000 at the cost of about 84 extra false alarms. Whether that trade is worthwhile depends on the cost of a confirmatory test relative to a missed case, which is a clinical and economic decision, not a statistical one. These per-1,000 figures rest on only 54 diabetic test patients, so treat them as rough. Note that this dataset's diabetes rate (35%) is far above the general population's, so the PPV values here would be **lower** in routine screening.

### Calibration

![Calibration](outputs/10_calibration_and_scores.png)

Calibration asks whether "30% predicted risk" really means about 30% of such patients have diabetes. With 154 test patients and 5 bins the curve is noisy; the Brier score is 0.170 (the always-predict-prevalence baseline is 0.228). Probabilities should be recalibrated and validated on new data before being shown to anyone as a risk percentage.

## 7. What drives the predictions

![Importance and odds ratios](outputs/11_importance_and_odds_ratios.png)

- **Permutation importance** (how much test AUC drops when a feature is shuffled): the most relied-upon measurements are Glucose, Pregnancies, BMI.
- **Odds ratios** from logistic regression show the effect of a one-standard-deviation increase while holding the other measurements fixed. Intervals excluding 1 (clearly associated after adjustment): Glucose, BMI, Pregnancies. Intervals including 1 (not clearly distinguishable from no effect in this sample): Diabetes pedigree function, Age, Triceps skinfold, Insulin, Diastolic BP.

| Measurement | Odds ratio (+1 SD) | 95% CI |
|---|---|---|
| Glucose (mg/dL, 2h OGTT) | 2.77 | 2.30-3.40 |
| BMI (kg/m²) | 1.79 | 1.46-2.17 |
| Pregnancies | 1.38 | 1.11-1.71 |
| Diabetes pedigree function | 1.23 | 0.99-1.52 |
| Age (years) | 1.17 | 0.96-1.45 |
| Triceps skinfold (mm) | 1.07 | 0.89-1.30 |
| Insulin (mu U/ml, 2h) | 1.00 | 0.81-1.27 |
| Diastolic BP (mmHg) | 1.00 | 0.83-1.22 |

![Partial dependence](outputs/12_partial_dependence.png)

The partial-dependence curves show the model's average predicted risk as one measurement varies (between its 5th and 95th percentile) with the others left as observed. Predicted risk climbs steeply with glucose (12% at 80 mg/dL to 74% at 181), rises moderately with BMI (21% at 22 to 55% at 46), and changes little with age (32% at 21 to 40% at 58).

**Age looks strong on its own but adds little once other measurements are known.** The diabetes rate rises from 21% to 55% across age bands, yet the adjusted odds ratio is 1.17 (CI 0.96-1.45). Age is correlated with pregnancies (rho 0.61), so much of its signal is shared. **Insulin is the second-best single signal but has no adjusted effect** (odds ratio 1.00). It is strongly correlated with glucose (rho 0.66) and 49% of its values are missing and imputed, so it contributes little beyond glucose here.

**An important caveat on glucose.** Diabetes is diagnosed *from* glucose test results, so glucose predicting diabetes is partly true by definition rather than a discovery. To measure how much the model leans on it, the same model was cross-validated on the training set without glucose: ROC AUC falls from **0.84** to **0.77** (test set not used for this check). A tool meant to find patients *before* a glucose test would have to work without it, and that version is clearly weaker.

Glucose is by far the most relied-upon measurement (shuffling it costs 0.15 AUC, against 0.027 for the next, Pregnancies). Several measurements show importance near zero or slightly negative (for example Triceps skinfold); that means the model gains nothing from them on this test set, often because correlated measurements already carry the same information, not that they are unrelated to diabetes.

## 8. Conclusions

1. Diabetes in this cohort is associated with higher values of every measurement, most strongly glucose (Glucose univariate AUC 0.79). In the model, glucose dominates; Pregnancies, BMI come next, and the rest add little once these are known.
2. A model reaches a test AUC of about 0.82. That is useful for prioritising who gets follow-up testing, but it is not accurate enough to diagnose anyone on its own.
3. The practical lever is the threshold: moving from 0.5 to 0.29 raises sensitivity from 54% to 81% and lowers specificity from 81% to 68%. The right setting depends on the cost of missed cases versus false alarms.
4. Logistic Regression was chosen because it was within 0.01 AUC of the best model, and the confidence intervals of all three models overlap: there is no accuracy reason to prefer a more complex or less explainable model here.
5. Cleaning mattered: disguised missing values were the largest data-quality risk.

## 9. Limitations and ethics

- **Small sample:** 768 patients (154 in the test set). Confidence intervals are wide and a different split would give somewhat different numbers.
- **One population:** all patients are Pima women aged 21+ in one US region. Results must not be assumed to hold for men, other ethnic groups or other countries, and the model should not be used on them without fresh validation.
- **Age of the data:** collected in the 1980s, with different diagnostic practices and lifestyles.
- **Association, not causation.** The analysis does not show that raising any measurement causes diabetes.
- **Outcome definition and timing** are only coarsely documented in the public file, and glucose is part of the diagnosis (Section 7).
- **Imputation** of insulin (about 49% missing) and skinfold (30%) uses the median; better-quality data would be preferable.
- **No external validation** and no nested cross-validation (model selection and its score share the same folds).
- **Fairness:** a model trained on one population can systematically mis-rank others. Any real deployment needs subgroup performance checks and clinical oversight.

## 10. Reproducibility

`python diabetes_analysis.py` regenerates all figures, tables and this report from `data/diabetes_raw.csv`; random seed fixed at 42.
