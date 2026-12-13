"""
Real-World Data Project (Health): Predicting Diabetes from Patient Records
==========================================================================
Data   : Pima Indians Diabetes dataset - 768 real patient records collected by the US National
         Institute of Diabetes and Digestive and Kidney Diseases (Smith et al., 1988); women aged 21+
         of Pima heritage, Phoenix, Arizona. Loaded from data/diabetes_raw.csv
         (copy of https://github.com/plotly/datasets/blob/master/diabetes.csv).
Goal   : Which patient measurements are associated with diabetes, and how well can a model flag
         patients who need follow-up testing?

Pipeline
  1  Audit raw data (hidden missing values)      7  Tune + compare models with cross-validation
  2  Clean (impossible zeros -> missing)         8  Choose final model (simplest within tolerance)
  3  Univariate comparison + significance        9  Choose a screening threshold on training data only
  4  Correlations                               10  One-time evaluation on the held-out test set
  5  Risk by clinical band (with CIs)           11  Explain the model (importance, odds ratios, PDP)
  6  Train/test split BEFORE any fitting        12  Write REPORT.md

Leakage rule: imputation, scaling, tuning and threshold choice use training data only.
"""
import json
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, brier_score_loss,
                             confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)

C_NEG, C_POS, BLUE, GREY, GREEN = "#2F5D8C", "#E07A5F", "#2F5D8C", "#8D99AE", "#3D9970"
sns.set_theme(style="whitegrid", context="notebook",
              rc={"axes.spines.top": False, "axes.spines.right": False,
                  "axes.titleweight": "bold", "axes.titlesize": 12})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {name}")


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def md_table(df, index=True, index_name="", digits=2):
    cols = ([index_name or (df.index.name or "")] if index else []) + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for idx, row in df.astype(object).iterrows():
        vals = [str(idx)] if index else []
        for v in row:
            vals.append(f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def clf_metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    return {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn), "sensitivity": sens,
            "specificity": spec, "PPV": ppv, "NPV": npv, "accuracy": (tp + tn) / len(y),
            "balanced_acc": (sens + spec) / 2, "F1": 2 * tp / (2 * tp + fp + fn)}


# =====================================================================
# 1. LOAD + AUDIT
# =====================================================================
print("=" * 70, "\n1. AUDIT\n" + "=" * 70)
raw = pd.read_csv("data/diabetes_raw.csv")
raw.columns = ["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin", "bmi",
               "pedigree", "age", "outcome"]
FEATS = [c for c in raw.columns if c != "outcome"]
LABEL = {"pregnancies": "Pregnancies", "glucose": "Glucose (mg/dL, 2h OGTT)",
         "blood_pressure": "Diastolic BP (mmHg)", "skin_thickness": "Triceps skinfold (mm)",
         "insulin": "Insulin (mu U/ml, 2h)", "bmi": "BMI (kg/m²)",
         "pedigree": "Diabetes pedigree function", "age": "Age (years)"}
n = len(raw)
prev = raw["outcome"].mean()
print(f"  {n} rows | NaN cells {int(raw.isna().sum().sum())} | duplicates {int(raw.duplicated().sum())} | "
      f"prevalence {prev:.1%}")

ZERO_INVALID = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
zero_counts = {c: int((raw[c] == 0).sum()) for c in ZERO_INVALID}
print("  zeros in columns where 0 is physiologically impossible:", zero_counts)
log = pd.DataFrame({"column": ZERO_INVALID,
                    "impossible_zeros": [zero_counts[c] for c in ZERO_INVALID],
                    "pct_of_rows": [zero_counts[c] / n * 100 for c in ZERO_INVALID],
                    "treatment": ["set to missing; median-imputed inside the model pipeline (train only)"] * 5})
log.round(2).to_csv(f"{OUT}/cleaning_log.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4.2))
ordc = sorted(ZERO_INVALID, key=lambda c: zero_counts[c])
bars = ax.barh([LABEL[c] for c in ordc], [zero_counts[c] / n * 100 for c in ordc], color=C_POS)
for b, c in zip(bars, ordc):
    ax.text(b.get_width() + .8, b.get_y() + b.get_height() / 2,
            f"{zero_counts[c]} rows ({zero_counts[c] / n:.0%})", va="center", fontsize=9)
ax.set_xlim(0, 62)
ax.set_xlabel("% of patients with an impossible value of 0")
ax.set_title("Hidden missing data: zeros recorded where 0 cannot be true")
save(fig, "01_hidden_missing_values.png")

# =====================================================================
# 2. CLEAN
# =====================================================================
df = raw.copy()
for c in ZERO_INVALID:
    df.loc[df[c] == 0, c] = np.nan
df.to_csv("data/diabetes_clean.csv", index=False)
neg, pos = df[df["outcome"] == 0], df[df["outcome"] == 1]

# is missingness informative? (insulin / skinfold missing vs outcome)
miss_tests = {}
for c in ["insulin", "skin_thickness"]:
    m = df[c].isna()
    tab = pd.crosstab(m, df["outcome"])
    chi2, pval, _, _ = stats.chi2_contingency(tab)
    miss_tests[c] = {"rate_if_missing": float(df.loc[m, "outcome"].mean()),
                     "rate_if_present": float(df.loc[~m, "outcome"].mean()), "p": float(pval)}
    print(f"  {c} missing -> diabetes rate {miss_tests[c]['rate_if_missing']:.1%} vs "
          f"{miss_tests[c]['rate_if_present']:.1%} when measured (chi2 p={pval:.3g})")

# =====================================================================
# 3. UNIVARIATE COMPARISON
# =====================================================================
print("\n" + "=" * 70, "\n3. UNIVARIATE COMPARISON\n" + "=" * 70)
rows = []
for c in FEATS:
    a, b = neg[c].dropna(), pos[c].dropna()
    U, p = stats.mannwhitneyu(b, a, alternative="two-sided")
    auc = U / (len(a) * len(b))
    rows.append({"feature": c, "n_used": len(a) + len(b), "median_no_diabetes": a.median(),
                 "median_diabetes": b.median(), "uni_AUC": auc, "p_value": p,
                 "p_bonferroni": min(p * len(FEATS), 1.0)})
uni = pd.DataFrame(rows).set_index("feature").sort_values("uni_AUC", ascending=False)
uni.round(5).to_csv(f"{OUT}/univariate_tests.csv")
print(uni[["median_no_diabetes", "median_diabetes", "uni_AUC", "p_bonferroni"]].round(3).to_string())

fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, c in zip(axes.ravel(), FEATS):
    sns.kdeplot(neg[c].dropna(), ax=ax, fill=True, alpha=.35, color=C_NEG, label="No diabetes", common_norm=False)
    sns.kdeplot(pos[c].dropna(), ax=ax, fill=True, alpha=.35, color=C_POS, label="Diabetes", common_norm=False)
    ax.set_title(f"{LABEL[c]}\nunivariate AUC {uni.loc[c, 'uni_AUC']:.2f}", fontsize=10)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_yticks([])
axes[0, 0].legend(fontsize=8)
fig.suptitle("Patient measurements by diabetes status (zeros removed)", fontsize=14, fontweight="bold", y=1.0)
fig.tight_layout()
save(fig, "02_distributions_by_outcome.png")

fig, ax = plt.subplots(figsize=(7.5, 4.6))
u = uni["uni_AUC"].sort_values()
ax.barh([LABEL[c] for c in u.index], u.values, color=BLUE)
ax.axvline(.5, color=GREY, ls="--")
for i, v in enumerate(u.values):
    ax.text(v + .005, i, f"{v:.2f}", va="center", fontsize=9)
ax.set_xlim(.4, .9)
ax.set_xlabel("probability a random diabetic patient scores higher than a random non-diabetic (0.5 = no signal)")
ax.xaxis.label.set_size(8.5)
ax.set_title("How well does each measurement alone separate the groups?")
save(fig, "03_univariate_effect.png")

# =====================================================================
# 4. CORRELATIONS
# =====================================================================
corr = df[FEATS + ["outcome"]].corr(method="spearman")
corr.round(3).to_csv(f"{OUT}/correlation_matrix.csv")
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool), 1), annot=True, fmt=".2f", cmap="coolwarm",
            center=0, vmin=-1, vmax=1, annot_kws={"size": 9}, ax=ax, cbar_kws={"label": "Spearman rho"})
ax.set_title("Correlation between measurements and diabetes (pairwise-complete)")
save(fig, "04_correlation_heatmap.png")
fe = corr.drop(index="outcome", columns="outcome").where(
    np.tril(np.ones((len(FEATS), len(FEATS)), dtype=bool), -1)).stack().sort_values(key=abs, ascending=False)
top_pair = fe.index[0]
second_pair = fe.index[1]

# =====================================================================
# 5. RISK BY CLINICAL BAND
# =====================================================================
bands = {
    "age": ([20, 29, 39, 49, 100], ["21-29", "30-39", "40-49", "50+"], "Age (years)"),
    "bmi": ([0, 25, 30, 35, 100], ["<25", "25-29.9", "30-34.9", "35+"], "BMI band"),
    "glucose": ([0, 100, 120, 140, 160, 300], ["<100", "100-119", "120-139", "140-159", "160+"], "Glucose (mg/dL)"),
}
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
band_tables = {}
for ax, (c, (edges, labs, ttl)) in zip(axes, bands.items()):
    g = pd.cut(df[c], edges, labels=labs)
    t = df.groupby(g, observed=True)["outcome"].agg(["sum", "count"])
    t["rate"] = t["sum"] / t["count"]
    ci = np.array([wilson(k, m) for k, m in zip(t["sum"], t["count"])])
    t["lo"], t["hi"] = ci[:, 0], ci[:, 1]
    band_tables[c] = t
    ax.bar(t.index.astype(str), t["rate"] * 100, color=BLUE,
           yerr=[(t["rate"] - t["lo"]) * 100, (t["hi"] - t["rate"]) * 100], capsize=4, ecolor="#555")
    for i, (r, m) in enumerate(zip(t["rate"], t["count"])):
        ax.text(i, 3, f"n={m}", ha="center", color="white", fontsize=9, fontweight="bold")
    ax.axhline(prev * 100, color=C_POS, ls="--", lw=1.3)
    ax.set_title(ttl)
    ax.set_xlabel("")
axes[0].set_ylabel("% with diabetes (95% CI)")
axes[0].text(-.4, prev * 100 + 1.5, f"overall {prev:.0%}", color=C_POS, fontsize=9)
fig.suptitle("Diabetes rate by clinical band", fontsize=14, fontweight="bold")
save(fig, "05_risk_by_band.png")
pd.concat({k: v[["sum", "count", "rate", "lo", "hi"]] for k, v in band_tables.items()}).round(4).to_csv(
    f"{OUT}/risk_by_band.csv")

# =====================================================================
# 6. SPLIT FIRST
# =====================================================================
print("\n" + "=" * 70, "\n6-7. SPLIT + MODEL COMPARISON\n" + "=" * 70)
X, y = df[FEATS], df["outcome"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=y)
print(f"  train {len(X_tr)} (prevalence {y_tr.mean():.1%}) | test {len(X_te)} (prevalence {y_te.mean():.1%})")
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)


def imp():
    return SimpleImputer(strategy="median", add_indicator=True)


specs = {
    "Logistic Regression": (make_pipeline(imp(), StandardScaler(), LogisticRegression(max_iter=3000)),
                            {"logisticregression__C": [0.01, 0.1, 1, 10]}),
    "Random Forest": (make_pipeline(imp(), RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1)),
                      {"randomforestclassifier__max_depth": [3, 5, None],
                       "randomforestclassifier__min_samples_leaf": [3, 5, 10]}),
    "Gradient Boosting": (HistGradientBoostingClassifier(min_samples_leaf=20, l2_regularization=1.0, random_state=SEED),
                          {"learning_rate": [0.03, 0.1], "max_depth": [2, 3], "max_iter": [100, 200]}),
}
dummy = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
fitted, cvrows = {}, []
for name, (est, grid) in specs.items():
    gs = GridSearchCV(est, grid, cv=cv, scoring="roc_auc", n_jobs=-1).fit(X_tr, y_tr)
    fitted[name] = gs.best_estimator_
    sd = gs.cv_results_["std_test_score"][gs.best_index_]
    cvrows.append({"model": name, "cv_auc": gs.best_score_, "cv_auc_sd": sd,
                   "best_params": str(gs.best_params_).replace("logisticregression__", "")
                   .replace("randomforestclassifier__", "")})
    print(f"  {name:20s} CV AUC {gs.best_score_:.3f} (sd {sd:.3f})  {gs.best_params_}")
cvdf = pd.DataFrame(cvrows).set_index("model")

# select: simplest model within 0.01 AUC of the best
best_cv = cvdf["cv_auc"].max()
final_name = next(m for m in specs if cvdf.loc[m, "cv_auc"] >= best_cv - 0.01)
final = fitted[final_name]
print(f"  -> final model: {final_name} (simplest within 0.01 CV-AUC of the best, {best_cv:.3f})")

# =====================================================================
# 9. THRESHOLD, chosen on training data only (out-of-fold predictions)
# =====================================================================
oof = cross_val_predict(clone(final), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
fpr_o, tpr_o, thr_o = roc_curve(y_tr, oof)
TARGET_SENS = 0.80
k = int(np.where(tpr_o >= TARGET_SENS)[0][0])
thr_screen = float(thr_o[k])
youden = float(thr_o[np.argmax(tpr_o - fpr_o)])
print(f"  screening threshold {thr_screen:.3f} (sens >= {TARGET_SENS:.0%} on out-of-fold train); "
      f"default 0.5; Youden {youden:.3f}")

# =====================================================================
# 10. TEST SET: evaluated once
# =====================================================================
print("\n" + "=" * 70, "\n10. TEST SET (touched once)\n" + "=" * 70)
proba_te = {nm: m.predict_proba(X_te)[:, 1] for nm, m in fitted.items()}
proba_te["Baseline (always predict prior)"] = dummy.predict_proba(X_te)[:, 1]


def boot_auc(yt, p, B=2000):
    yt = np.asarray(yt)
    a = []
    for _ in range(B):
        i = rng.integers(0, len(yt), len(yt))
        if yt[i].min() != yt[i].max():
            a.append(roc_auc_score(yt[i], p[i]))
    return np.percentile(a, [2.5, 97.5])


trows = []
for nm, p in proba_te.items():
    lo, hi = boot_auc(y_te, p)
    trows.append({"model": nm, "test_auc": roc_auc_score(y_te, p), "auc_lo": lo, "auc_hi": hi,
                  "avg_precision": average_precision_score(y_te, p), "brier": brier_score_loss(y_te, p)})
tdf = pd.DataFrame(trows).set_index("model")
comp = cvdf[["cv_auc", "cv_auc_sd"]].join(tdf, how="outer").round(4)
comp.to_csv(f"{OUT}/model_comparison.csv")
print(tdf.round(3).to_string())

p_final = proba_te[final_name]
ops = {"Default threshold 0.5": 0.5, f"Screening threshold {thr_screen:.2f}": thr_screen}
mrows = {}
for lab, t in ops.items():
    mrows[lab] = {"threshold": t, **clf_metrics(y_te, (p_final >= t).astype(int))}
mdf = pd.DataFrame(mrows).T
mdf.to_csv(f"{OUT}/threshold_metrics.csv")
major_acc = max(y_te.mean(), 1 - y_te.mean())
print(mdf[["threshold", "sensitivity", "specificity", "PPV", "NPV", "accuracy"]].astype(float).round(3).to_string())

# ----- figures: models -----
fig, ax = plt.subplots(figsize=(9, 4.6))
names = list(specs)
yy = np.arange(len(names))
ax.errorbar(cvdf.loc[names, "cv_auc"], yy + .13, xerr=cvdf.loc[names, "cv_auc_sd"], fmt="o", color=GREY,
            capsize=4, label="5-fold CV on training set (± 1 sd)")
ax.errorbar(tdf.loc[names, "test_auc"], yy - .13,
            xerr=[tdf.loc[names, "test_auc"] - tdf.loc[names, "auc_lo"],
                  tdf.loc[names, "auc_hi"] - tdf.loc[names, "test_auc"]],
            fmt="s", color=BLUE, capsize=4, label="Held-out test set (95% bootstrap CI)")
ax.axvline(.5, color=C_POS, ls="--", lw=1)
ax.text(.505, .42, "chance (0.5)", color=C_POS, fontsize=9)
ax.set_yticks(yy)
ax.set_yticklabels(names)
ax.set_xlim(.45, 1.0)
ax.set_xlabel("ROC AUC")
ax.set_title("Model comparison: the differences are within the noise")
ax.invert_yaxis()
ax.legend(loc="upper left", fontsize=8.5, frameon=True)
save(fig, "06_model_comparison.png")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.5))
for nm in names:
    f_, t_, _ = roc_curve(y_te, proba_te[nm])
    lw = 3 if nm == final_name else 1.6
    a1.plot(f_, t_, lw=lw, label=f"{nm} ({tdf.loc[nm, 'test_auc']:.2f})")
    pr, rc, _ = precision_recall_curve(y_te, proba_te[nm])
    a2.plot(rc, pr, lw=lw, label=f"{nm} (AP {tdf.loc[nm, 'avg_precision']:.2f})")
a1.plot([0, 1], [0, 1], "k--", lw=1)
a1.set(xlabel="False positive rate (1 - specificity)", ylabel="True positive rate (sensitivity)",
       title="ROC curve (test set)")
a2.axhline(y_te.mean(), color="k", ls="--", lw=1, label=f"prevalence ({y_te.mean():.2f})")
a2.set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)", title="Precision-recall curve (test set)", ylim=(0, 1.02))
a1.legend(loc="lower right", fontsize=9)
a2.legend(loc="upper right", fontsize=9)
save(fig, "07_roc_and_pr.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, (lab, t) in zip(axes, ops.items()):
    ConfusionMatrixDisplay.from_predictions(y_te, (p_final >= t).astype(int), display_labels=["No diabetes", "Diabetes"],
                                            cmap="Blues", colorbar=False, ax=ax)
    m = mrows[lab]
    ax.set_title(f"{lab}\nsensitivity {m['sensitivity']:.0%}, specificity {m['specificity']:.0%}", fontsize=11)
fig.suptitle(f"{final_name}: what each threshold does on the {len(y_te)} test patients", fontsize=13, fontweight="bold")
save(fig, "08_confusion_matrices.png")

ths = np.linspace(.05, .95, 91)
sens_c, spec_c, ppv_c = [], [], []
for t in ths:
    mm = clf_metrics(y_tr, (oof >= t).astype(int))
    sens_c.append(mm["sensitivity"])
    spec_c.append(mm["specificity"])
    ppv_c.append(mm["PPV"])
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.plot(ths, sens_c, color=C_POS, lw=2.2, label="Sensitivity (diabetics caught)")
ax.plot(ths, spec_c, color=BLUE, lw=2.2, label="Specificity (healthy cleared)")
ax.plot(ths, ppv_c, color=GREEN, lw=2.2, label="PPV (flagged who are diabetic)")
ax.axvline(.5, color=GREY, ls=":", lw=1.5)
ax.text(.505, .04, "default 0.5", color=GREY, fontsize=9)
ax.axvline(thr_screen, color="k", ls="--", lw=1.5)
ax.text(thr_screen + .005, .04, f"screening {thr_screen:.2f}", fontsize=9)
ax.set(xlabel="decision threshold on predicted probability", ylabel="rate", ylim=(0, 1.02),
       title="Threshold trade-off (out-of-fold predictions, training data only)")
ax.legend(loc="center right", fontsize=9)
save(fig, "09_threshold_tradeoff.png")

fr, mp = calibration_curve(y_te, p_final, n_bins=5, strategy="quantile")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
a1.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
a1.plot(mp, fr, "o-", color=BLUE, lw=2, label=final_name)
a1.set(xlabel="mean predicted probability", ylabel="observed fraction with diabetes",
       title=f"Calibration (test set, 5 quantile bins; Brier {tdf.loc[final_name, 'brier']:.3f})")
a1.legend()
a2.hist(p_final[y_te == 0], bins=15, alpha=.6, color=C_NEG, label="No diabetes")
a2.hist(p_final[y_te == 1], bins=15, alpha=.6, color=C_POS, label="Diabetes")
a2.set(xlabel="predicted probability", ylabel="patients", title="Predicted risk by true status")
a2.legend()
save(fig, "10_calibration_and_scores.png")

# =====================================================================
# 11. EXPLAIN
# =====================================================================
print("\n" + "=" * 70, "\n11. EXPLAIN\n" + "=" * 70)
pi = permutation_importance(final, X_te, y_te, scoring="roc_auc", n_repeats=30, random_state=SEED, n_jobs=-1)
imp_df = pd.DataFrame({"feature": FEATS, "auc_drop": pi.importances_mean, "sd": pi.importances_std}
                      ).set_index("feature").sort_values("auc_drop", ascending=False)
imp_df.round(4).to_csv(f"{OUT}/permutation_importance.csv")
print(imp_df.round(3).to_string())

# odds ratios from an interpretable logistic regression (median impute + scale, no indicators)
best_C = float(cvdf.loc["Logistic Regression", "best_params"].split(":")[1].strip(" }"))


def or_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=best_C, max_iter=3000))


coef = or_model().fit(X_tr, y_tr)[-1].coef_[0]
boots = []
Xa, ya = X_tr.reset_index(drop=True), y_tr.reset_index(drop=True)
for _ in range(400):
    i = rng.integers(0, len(ya), len(ya))
    boots.append(or_model().fit(Xa.iloc[i], ya.iloc[i])[-1].coef_[0])
boots = np.array(boots)
orr = pd.DataFrame({"odds_ratio_per_SD": np.exp(coef), "ci_lo": np.exp(np.percentile(boots, 2.5, axis=0)),
                    "ci_hi": np.exp(np.percentile(boots, 97.5, axis=0))}, index=FEATS)
orr = orr.sort_values("odds_ratio_per_SD", ascending=False)
orr.round(3).to_csv(f"{OUT}/odds_ratios.csv")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
d = imp_df.sort_values("auc_drop")
a1.barh([LABEL[c] for c in d.index], d["auc_drop"], xerr=d["sd"], color=BLUE, ecolor="#555", capsize=3)
a1.set_title(f"What the {final_name} model relies on\n(test AUC lost when a feature is shuffled)")
a1.set_xlabel("drop in ROC AUC")
o = orr.sort_values("odds_ratio_per_SD")
a2.errorbar(o["odds_ratio_per_SD"], range(len(o)), xerr=[o["odds_ratio_per_SD"] - o["ci_lo"], o["ci_hi"] - o["odds_ratio_per_SD"]],
            fmt="o", color=C_POS, capsize=4)
a2.axvline(1, color="k", ls="--", lw=1)
a2.set_xscale("log")
a2.set_yticks(range(len(o)))
a2.set_yticklabels([LABEL[c] for c in o.index])
a2.set_xlabel("odds ratio for +1 standard deviation (log scale, 95% bootstrap CI)")
a2.set_title("Logistic regression: effect of each measurement,\nadjusted for the others")
fig.tight_layout()
save(fig, "11_importance_and_odds_ratios.png")

# ablation: how much does glucose carry? (cross-validation on TRAINING data only; test set stays untouched)
from sklearn.model_selection import cross_val_score
no_glu = [c for c in FEATS if c != "glucose"]
cv_with = cross_val_score(clone(final), X_tr, y_tr, cv=cv, scoring="roc_auc")
cv_without = cross_val_score(clone(final), X_tr[no_glu], y_tr, cv=cv, scoring="roc_auc")
print(f"  ablation: CV AUC with glucose {cv_with.mean():.3f}, without {cv_without.mean():.3f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
disp = PartialDependenceDisplay.from_estimator(final, X_tr.astype(float), ["glucose", "bmi", "age"], ax=axes,
                                               kind="average", line_kw={"color": BLUE, "lw": 2.5}, grid_resolution=40)
pdv = {f: (float(r["grid_values"][0][0]), float(r["grid_values"][0][-1]),
           float(r["average"][0][0]), float(r["average"][0][-1]))
       for f, r in zip(["glucose", "bmi", "age"], disp.pd_results)}
axes[0].set_ylabel("predicted probability of diabetes")
fig.suptitle(f"Partial dependence ({final_name}): average predicted risk as one measurement varies",
             fontsize=13, fontweight="bold")
save(fig, "12_partial_dependence.png")

# =====================================================================
# SAVE KEY NUMBERS
# =====================================================================
summary = {
    "n": n, "prevalence": prev, "final_model": final_name, "screening_threshold": thr_screen,
    "test_auc": float(tdf.loc[final_name, "test_auc"]),
    "majority_baseline_accuracy": float(major_acc),
}
with open(f"{OUT}/results.json", "w") as f:
    json.dump(summary, f, indent=2)

# =====================================================================
# 12. REPORT
# =====================================================================
print("\n" + "=" * 70, "\n12. REPORT\n" + "=" * 70)
r_def, r_scr = mrows["Default threshold 0.5"], mrows[f"Screening threshold {thr_screen:.2f}"]
ta = tdf.loc[final_name]
top_uni = uni.index[:3].tolist()
top_perm = imp_df.index[:3].tolist()
n_sig = int((uni["p_bonferroni"] < 0.05).sum())
miss_i, miss_s = miss_tests["insulin"], miss_tests["skin_thickness"]
per1000_pos = prev * 1000
sc_tp, sc_fn = round(r_scr["sensitivity"] * per1000_pos), round((1 - r_scr["sensitivity"]) * per1000_pos)
sc_fp = round((1 - r_scr["specificity"]) * (1000 - per1000_pos))
df_tp, df_fn = round(r_def["sensitivity"] * per1000_pos), round((1 - r_def["sensitivity"]) * per1000_pos)
df_fp = round((1 - r_def["specificity"]) * (1000 - per1000_pos))
n_pos_te = int(y_te.sum())
range_cv = cvdf["cv_auc"].max() - cvdf["cv_auc"].min()
overlap_all = all((tdf.loc[m, "auc_lo"] <= tdf.loc[final_name, "auc_hi"]) and
                  (tdf.loc[m, "auc_hi"] >= tdf.loc[final_name, "auc_lo"]) for m in names)
band_glu, band_age, band_bmi = band_tables["glucose"], band_tables["age"], band_tables["bmi"]

L = {c: LABEL[c].split(" (")[0] for c in LABEL}
uni_tbl = uni[["n_used", "median_no_diabetes", "median_diabetes", "uni_AUC", "p_bonferroni"]].copy()
uni_tbl["p_bonferroni"] = uni_tbl["p_bonferroni"].map(fmt_p)
uni_tbl.columns = ["Patients with a reading", "Median (no diabetes)", "Median (diabetes)", "Univariate AUC", "p (Bonferroni)"]
uni_tbl.index = [LABEL[c] for c in uni_tbl.index]

cmp_tbl = comp.loc[names + ["Baseline (always predict prior)"], ["cv_auc", "test_auc", "auc_lo", "auc_hi", "avg_precision", "brier"]].copy()
cmp_tbl["auc_ci"] = cmp_tbl.apply(lambda r: f"{r['auc_lo']:.2f}-{r['auc_hi']:.2f}", axis=1)
cmp_tbl = cmp_tbl[["cv_auc", "test_auc", "auc_ci", "avg_precision", "brier"]].astype(object)
cmp_tbl.loc["Baseline (always predict prior)", "cv_auc"] = "n/a"
cmp_tbl.columns = ["CV AUC (train)", "Test AUC", "Test AUC 95% CI", "Avg precision", "Brier"]

op_tbl = mdf[["threshold", "sensitivity", "specificity", "PPV", "NPV", "accuracy", "TP", "FP", "TN", "FN"]].copy()
for c in ["TP", "FP", "TN", "FN"]:
    op_tbl[c] = op_tbl[c].astype(int)
op_tbl[["threshold", "sensitivity", "specificity", "PPV", "NPV", "accuracy"]] = \
    op_tbl[["threshold", "sensitivity", "specificity", "PPV", "NPV", "accuracy"]].astype(float)

or_tbl = orr.copy()
or_tbl["95% CI"] = or_tbl.apply(lambda r: f"{r['ci_lo']:.2f}-{r['ci_hi']:.2f}", axis=1)
or_tbl = or_tbl[["odds_ratio_per_SD", "95% CI"]]
or_tbl.columns = ["Odds ratio (+1 SD)", "95% CI"]
or_tbl.index = [LABEL[c] for c in or_tbl.index]
or_sig = [L[c] for c in orr.index if orr.loc[c, "ci_lo"] > 1]
or_ns = [L[c] for c in orr.index if orr.loc[c, "ci_lo"] <= 1 <= orr.loc[c, "ci_hi"]]


age_or, ins_or = orr.loc["age"], orr.loc["insulin"]
rho_pa = corr.loc["pregnancies", "age"]
rho_gi = corr.loc["glucose", "insulin"]
age_note = (f"**Age looks strong on its own but adds little once other measurements are known.** The diabetes rate rises from {band_age['rate'].iloc[0]:.0%} to {band_age['rate'].max():.0%} across age bands, "
            f"yet the adjusted odds ratio is {age_or['odds_ratio_per_SD']:.2f} (CI {age_or['ci_lo']:.2f}-{age_or['ci_hi']:.2f}). Age is correlated with pregnancies (rho {rho_pa:.2f}), so much of its signal is shared. "
            if age_or["ci_lo"] <= 1 else "")
ins_note = (f"**Insulin is the second-best single signal but has no adjusted effect** (odds ratio {ins_or['odds_ratio_per_SD']:.2f}). It is strongly correlated with glucose (rho {rho_gi:.2f}) "
            f"and {zero_counts['insulin'] / n:.0%} of its values are missing and imputed, so it contributes little beyond glucose here."
            if ins_or["ci_lo"] <= 1 else "")

report = f"""# Predicting Diabetes from Patient Records: A Health Data Project

*Domain: healthcare. Data: {n} real patient records (Pima Indians Diabetes dataset, US National Institute of Diabetes and Digestive and Kidney Diseases). Tools: Python, pandas, SciPy, scikit-learn, Matplotlib, Seaborn.*

## 1. Executive summary

**Question.** Which routinely collected measurements are linked to diabetes, and can a model reliably flag patients who need follow-up testing?

**Answer in short**

- **{prev:.0%} of the {n} patients have diabetes.** {n_sig} of the 8 measurements differ significantly between diabetic and non-diabetic patients (Section 5); the strongest single signals are {', '.join(L[c] for c in top_uni)}.
- **A {final_name} model ranks patients well but not perfectly:** test ROC AUC **{ta['test_auc']:.2f}** (95% CI {ta['auc_lo']:.2f}-{ta['auc_hi']:.2f}), against 0.50 for guessing. At the default 0.5 cut-off it is right for {r_def['accuracy']:.0%} of patients (always answering "no diabetes" scores {major_acc:.0%}) but **misses {1 - r_def['sensitivity']:.0%} of the diabetic patients**, which is why the cut-off needs adjusting for screening.
- **For screening, the cut-off matters more than the algorithm.** Tuned to catch at least {TARGET_SENS:.0%} of cases on training data, the model detected **{r_scr['sensitivity']:.0%}** of diabetic test patients and cleared **{r_scr['specificity']:.0%}** of healthy ones. The price is false alarms: only **{r_scr['PPV']:.0%}** of flagged patients actually have diabetes.
- **Three different algorithms perform about the same** (CV AUC range {range_cv:.3f}), so the simplest one, {final_name}, was chosen: nothing is gained by a more complex model on this data.
- **One measurement does most of the work:** glucose. Without it, cross-validated AUC falls from {cv_with.mean():.2f} to {cv_without.mean():.2f}. Since diabetes is diagnosed from glucose results, this is partly circular (Section 7).
- **Data quality was the biggest practical issue:** {zero_counts['insulin']} insulin and {zero_counts['skin_thickness']} skinfold readings were recorded as 0, which is physically impossible. Treating these zeros as real values would have corrupted every average and model.

> **Not a clinical tool.** The data covers one population, is small, and dates from 1988. See Limitations.

## 2. Context and data

| | |
|---|---|
| Source | Smith et al. (1988), NIDDK; copy from the `plotly/datasets` GitHub repository |
| Population | Women aged 21 or older of Pima Indian heritage, Phoenix, Arizona |
| Rows / columns | {n} patients, 8 measurements + 1 outcome |
| Outcome | `outcome` = 1 if the patient was diagnosed with diabetes ({int(raw['outcome'].sum())} patients, {prev:.1%}) |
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

{md_table(log.round(1), index=False, digits=1)}

**Treatment.** The zeros were converted to missing values. They were *not* filled in at this stage; imputation (median) happens inside the modelling pipeline and is fitted on training data only, so no information from the test set leaks in. The model also receives an indicator for "was missing". Insulin is missing for {zero_counts['insulin'] / n:.0%} of patients, so it is the lowest-quality measurement.

**Is the missingness informative?** Patients with no insulin reading have a diabetes rate of {miss_i['rate_if_missing']:.0%} versus {miss_i['rate_if_present']:.0%} for those with one (chi-square p = {fmt_p(miss_i['p'])}); for skinfold it is {miss_s['rate_if_missing']:.0%} versus {miss_s['rate_if_present']:.0%} (p = {fmt_p(miss_s['p'])}). {'Neither difference is statistically significant, so there is no evidence that a missing reading signals diabetes status; median imputation is reasonable.' if max(miss_i['p'], miss_s['p']) >= 0.05 else 'At least one difference is significant, so the missing-value indicators were kept as model inputs.'}

## 4. Exploratory analysis

![Distributions](outputs/02_distributions_by_outcome.png)

The diabetic group sits higher on every measurement; the shift is largest for {', '.join(L[c] for c in uni.index[:2])} and smallest for {', '.join(L[c] for c in uni.index[-2:])} (see the table in Section 5).

![Correlation heatmap](outputs/04_correlation_heatmap.png)

The most strongly related pairs of measurements are **{L[top_pair[1]]} and {L[top_pair[0]]}** (Spearman rho = {fe.iloc[0]:.2f}), **{L[second_pair[1]]} and {L[second_pair[0]]}** ({fe.iloc[1]:.2f}) and **{L[fe.index[2][1]]} and {L[fe.index[2][0]]}** ({fe.iloc[2]:.2f}). Overlapping measurements share information, so a model's importance scores for them should be read as a group, not as precise single-variable effects.

### Risk by clinical band

![Risk by band](outputs/05_risk_by_band.png)

The widest spread in diabetes rate across bands is for **{max(band_tables, key=lambda c: band_tables[c]['rate'].max() - band_tables[c]['rate'].min())}**.

- **Glucose:** {band_glu['rate'].iloc[0]:.0%} of patients with glucose {band_glu.index[0]} have diabetes versus {band_glu['rate'].iloc[-1]:.0%} of those at {band_glu.index[-1]}.
- **Age:** {band_age['rate'].iloc[0]:.0%} in the {band_age.index[0]} group versus {band_age['rate'].max():.0%} at the highest band ({band_age['rate'].idxmax()}).
- **BMI:** {band_bmi['rate'].iloc[0]:.0%} for BMI {band_bmi.index[0]} versus {band_bmi['rate'].iloc[-1]:.0%} for {band_bmi.index[-1]}.

(Error bars are 95% Wilson confidence intervals; bands with few patients have wide intervals.)

## 5. Statistical comparison of the two groups

Each measurement was compared between diabetic and non-diabetic patients with a Mann-Whitney U test (no normality assumption; Bonferroni-corrected for 8 tests). The "univariate AUC" is the probability that a randomly chosen diabetic patient has a higher value than a randomly chosen non-diabetic patient (0.5 = no difference).

{md_table(uni_tbl, index_name="Measurement", digits=2)}

![Univariate effect](outputs/03_univariate_effect.png)

{n_sig} of 8 measurements differ significantly after correction. Even the strongest ({L[top_uni[0]]}, AUC {uni.loc[top_uni[0], 'uni_AUC']:.2f}) leaves large overlap between the groups, which is why combining measurements in a model helps but cannot be perfect.

## 6. Predictive modelling

**Design**

- 80/20 stratified split ({len(X_tr)} training / {len(X_te)} test patients) made **before** any fitting; the test set was used once at the end.
- Three models were tuned with 5-fold cross-validation on the training set, maximising ROC AUC: Logistic Regression, Random Forest and Gradient Boosting. Median imputation and scaling are part of the pipeline so they are re-fitted inside each fold.
- **Model choice rule, fixed in advance:** the simplest model within 0.01 CV-AUC of the best one. Selected: **{final_name}**.
- Metrics: ROC AUC (ranking quality), average precision, Brier score (probability quality), and sensitivity/specificity/PPV/NPV at chosen thresholds. Accuracy alone is misleading here because {1 - prev:.0%} of patients are non-diabetic.

{md_table(cmp_tbl, index_name="Model", digits=3)}

![Model comparison](outputs/06_model_comparison.png)

{"All models' test-set confidence intervals overlap, so the data cannot distinguish them." if overlap_all else "Some intervals do not overlap; see the figure."} With only {len(X_te)} test patients, a single AUC value is uncertain by roughly ±{(ta['auc_hi'] - ta['auc_lo']) / 2:.2f}, so small differences between models should not be over-interpreted. (Cross-validation scores of tuned models are slightly optimistic because the same folds picked the settings.)

![ROC and PR curves](outputs/07_roc_and_pr.png)

### Choosing a decision threshold

A model outputs a probability; turning it into "flag / don't flag" needs a threshold. For a screening setting, missing a diabetic patient costs more than an extra confirmatory test, so the threshold was chosen to reach at least {TARGET_SENS:.0%} sensitivity on **out-of-fold predictions from the training set only**, giving **{thr_screen:.2f}**.

![Threshold trade-off](outputs/09_threshold_tradeoff.png)

Results on the held-out test patients:

{md_table(op_tbl, index_name="Operating point", digits=2)}

![Confusion matrices](outputs/08_confusion_matrices.png)

**What this means for 1,000 patients with the same diabetes rate as this dataset ({prev:.0%}, about {per1000_pos:.0f} diabetic):**

| | Caught | Missed | False alarms |
|---|---|---|---|
| Default threshold 0.5 | {df_tp:.0f} | {df_fn:.0f} | {df_fp:.0f} |
| Screening threshold {thr_screen:.2f} | {sc_tp:.0f} | {sc_fn:.0f} | {sc_fp:.0f} |

Lowering the threshold catches about {sc_tp - df_tp:.0f} more diabetic patients per 1,000 at the cost of about {sc_fp - df_fp:.0f} extra false alarms. Whether that trade is worthwhile depends on the cost of a confirmatory test relative to a missed case, which is a clinical and economic decision, not a statistical one. These per-1,000 figures rest on only {n_pos_te} diabetic test patients, so treat them as rough. Note that this dataset's diabetes rate ({prev:.0%}) is far above the general population's, so the PPV values here would be **lower** in routine screening.

### Calibration

![Calibration](outputs/10_calibration_and_scores.png)

Calibration asks whether "30% predicted risk" really means about 30% of such patients have diabetes. With {len(X_te)} test patients and 5 bins the curve is noisy; the Brier score is {ta['brier']:.3f} (the always-predict-prevalence baseline is {tdf.loc['Baseline (always predict prior)', 'brier']:.3f}). Probabilities should be recalibrated and validated on new data before being shown to anyone as a risk percentage.

## 7. What drives the predictions

![Importance and odds ratios](outputs/11_importance_and_odds_ratios.png)

- **Permutation importance** (how much test AUC drops when a feature is shuffled): the most relied-upon measurements are {', '.join(L[c] for c in top_perm)}.
- **Odds ratios** from logistic regression show the effect of a one-standard-deviation increase while holding the other measurements fixed. Intervals excluding 1 (clearly associated after adjustment): {', '.join(or_sig) if or_sig else 'none'}. Intervals including 1 (not clearly distinguishable from no effect in this sample): {', '.join(or_ns) if or_ns else 'none'}.

{md_table(or_tbl, index_name="Measurement", digits=2)}

![Partial dependence](outputs/12_partial_dependence.png)

The partial-dependence curves show the model's average predicted risk as one measurement varies (between its 5th and 95th percentile) with the others left as observed. Predicted risk climbs steeply with glucose ({pdv['glucose'][2]:.0%} at {pdv['glucose'][0]:.0f} mg/dL to {pdv['glucose'][3]:.0%} at {pdv['glucose'][1]:.0f}), rises moderately with BMI ({pdv['bmi'][2]:.0%} at {pdv['bmi'][0]:.0f} to {pdv['bmi'][3]:.0%} at {pdv['bmi'][1]:.0f}), and changes little with age ({pdv['age'][2]:.0%} at {pdv['age'][0]:.0f} to {pdv['age'][3]:.0%} at {pdv['age'][1]:.0f}).

{age_note}{ins_note}

**An important caveat on glucose.** Diabetes is diagnosed *from* glucose test results, so glucose predicting diabetes is partly true by definition rather than a discovery. To measure how much the model leans on it, the same model was cross-validated on the training set without glucose: ROC AUC falls from **{cv_with.mean():.2f}** to **{cv_without.mean():.2f}** (test set not used for this check). A tool meant to find patients *before* a glucose test would have to work without it, and {'that version is clearly weaker' if cv_with.mean() - cv_without.mean() > 0.05 else 'the loss is small'}.

Glucose is {'by far ' if imp_df['auc_drop'].iloc[0] > 3 * imp_df['auc_drop'].iloc[1] else ''}the most relied-upon measurement (shuffling it costs {imp_df['auc_drop'].iloc[0]:.2f} AUC, against {imp_df['auc_drop'].iloc[1]:.3f} for the next, {L[imp_df.index[1]]}). Several measurements show importance near zero or slightly negative (for example {L[imp_df.index[-1]]}); that means the model gains nothing from them on this test set, often because correlated measurements already carry the same information, not that they are unrelated to diabetes.

## 8. Conclusions

1. Diabetes in this cohort is associated with higher values of every measurement, most strongly glucose ({L[top_uni[0]]} univariate AUC {uni.loc[top_uni[0], 'uni_AUC']:.2f}). In the model, glucose dominates; {', '.join(L[c] for c in top_perm[1:3])} come next, and the rest add little once these are known.
2. A model reaches a test AUC of about {ta['test_auc']:.2f}. That is useful for prioritising who gets follow-up testing, but it is not accurate enough to diagnose anyone on its own.
3. The practical lever is the threshold: moving from 0.5 to {thr_screen:.2f} raises sensitivity from {r_def['sensitivity']:.0%} to {r_scr['sensitivity']:.0%} and lowers specificity from {r_def['specificity']:.0%} to {r_scr['specificity']:.0%}. The right setting depends on the cost of missed cases versus false alarms.
4. {final_name} was chosen because it was within 0.01 AUC of the best model, and {'the confidence intervals of all three models overlap' if overlap_all else 'the models differ little'}: there is no accuracy reason to prefer a more complex or less explainable model here.
5. Cleaning mattered: disguised missing values were the largest data-quality risk.

## 9. Limitations and ethics

- **Small sample:** {n} patients ({len(X_te)} in the test set). Confidence intervals are wide and a different split would give somewhat different numbers.
- **One population:** all patients are Pima women aged 21+ in one US region. Results must not be assumed to hold for men, other ethnic groups or other countries, and the model should not be used on them without fresh validation.
- **Age of the data:** collected in the 1980s, with different diagnostic practices and lifestyles.
- **Association, not causation.** The analysis does not show that raising any measurement causes diabetes.
- **Outcome definition and timing** are only coarsely documented in the public file, and glucose is part of the diagnosis (Section 7).
- **Imputation** of insulin (about {zero_counts['insulin'] / n:.0%} missing) and skinfold ({zero_counts['skin_thickness'] / n:.0%}) uses the median; better-quality data would be preferable.
- **No external validation** and no nested cross-validation (model selection and its score share the same folds).
- **Fairness:** a model trained on one population can systematically mis-rank others. Any real deployment needs subgroup performance checks and clinical oversight.

## 10. Reproducibility

`python diabetes_analysis.py` regenerates all figures, tables and this report from `data/diabetes_raw.csv`; random seed fixed at {SEED}.
"""
with open("REPORT.md", "w", encoding="utf-8") as f:
    f.write(report)
print("  wrote REPORT.md\nDone.")
