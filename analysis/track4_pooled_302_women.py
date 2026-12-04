# ======================================================================
# 1. Setup & load data
# ======================================================================
import os, glob, warnings, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, ElasticNetCV
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, LeaveOneGroupOut,
                                     KFold, cross_val_score, cross_val_predict, RandomizedSearchCV)
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix, classification_report,
                             accuracy_score, balanced_accuracy_score, brier_score_loss,
                             mean_absolute_error, r2_score)
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier, XGBRegressor
import joblib
from IPython.display import display

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
N_JOBS = -1
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# Find the CSV automatically (works on Kaggle: /kaggle/input/<your-dataset>/...)
candidates = (glob.glob("/kaggle/input/**/*women_proteins*.csv", recursive=True)
              + glob.glob("**/*women_proteins*.csv", recursive=True))
assert candidates, "CSV not found - add the dataset to the notebook (Add Data) or set DATA_PATH manually"
DATA_PATH = candidates[0]
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
print("Data:", DATA_PATH, "| outputs ->", OUT_DIR)

df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
display(df.head())

# ======================================================================
# 2. Understand the data
# ======================================================================
ID_COL, TARGET = "woman_id", "preterm_birth"
LEAKAGE = ["week_of_delivery"]          # the label is derived from this -> must not be a feature
META = ["study", "country_site", "week_of_blood_sample"]
PROTEINS = [c for c in df.columns if c not in [ID_COL, TARGET, *LEAKAGE, *META]]
print(f"Proteins: {len(PROTEINS)} | Women: {len(df)} | Duplicate IDs: {df[ID_COL].duplicated().sum()}")
print("Missing values (total):", int(df.isna().sum().sum()))
print("Zero-variance proteins:", int((df[PROTEINS].std() == 0).sum()))
print("\nTarget balance:\n", df[TARGET].value_counts().rename({0: "term", 1: "preterm"}))
print("\nSites x study:\n", pd.crosstab(df.country_site, df.study, margins=True))
print("\nPreterm rate by site:\n", df.groupby("country_site")[TARGET].mean().round(2))
print("\nLeakage check (target == delivery<37):", (df[TARGET] == (df.week_of_delivery < 37)).all())

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for lab, g in df.groupby(TARGET):
    ax[0].hist(g.week_of_delivery, bins=25, alpha=.6, label=["term", "preterm"][lab])
    ax[1].hist(g.week_of_blood_sample, bins=20, alpha=.6, label=["term", "preterm"][lab])
ax[0].axvline(37, c="k", ls="--"); ax[0].set_title("Gestational week at delivery"); ax[0].legend()
ax[1].set_title("Gestational week at blood draw"); ax[1].legend()
ax[2].hist(df[PROTEINS].values.ravel(), bins=100, color="gray"); ax[2].set_title("All protein values (NPX, log2)")
plt.tight_layout(); plt.show()
p = stats.mannwhitneyu(*[g.week_of_blood_sample for _, g in df.groupby(TARGET)]).pvalue
print(f"Blood-draw week differs between classes? Mann-Whitney p = {p:.3f} (no -> not a confounder)")

# ---- Batch effect check (PCA) ----
Z = StandardScaler().fit_transform(df[PROTEINS])
pca = PCA(5, random_state=SEED).fit(Z); pcs = pca.transform(Z)
print("Explained variance:", pca.explained_variance_ratio_.round(3))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for a, col in zip(ax, ["study", "country_site", TARGET]):
    for v in sorted(df[col].unique()):
        m = df[col] == v; a.scatter(pcs[m, 0], pcs[m, 1], s=12, alpha=.7, label=str(v))
    a.set_title(f"PC1 vs PC2 coloured by {col}"); a.set_xlabel("PC1"); a.set_ylabel("PC2"); a.legend(fontsize=7)
plt.tight_layout(); plt.show()
for col in ["study", "country_site", TARGET]:
    pv = [stats.kruskal(*[pcs[df[col] == v, i] for v in df[col].unique()]).pvalue for i in range(3)]
    print(f"{col:15s} association with PC1-3 (Kruskal p):", np.round(pv, 4))

# ---- Univariate signal: which proteins differ between preterm and term? ----
def bh_fdr(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)

Zs = df.groupby("study")[PROTEINS].transform(lambda s: (s - s.mean()) / s.std())
y_all = df[TARGET].values
uni = pd.DataFrame({
    "log2FC": Zs[y_all == 1].mean() - Zs[y_all == 0].mean(),
    "p": [stats.mannwhitneyu(Zs.loc[y_all == 1, c], Zs.loc[y_all == 0, c]).pvalue for c in PROTEINS]},
    index=PROTEINS)
uni["q_FDR"] = bh_fdr(uni.p)
uni = uni.sort_values("p")
print(f"p<0.05: {(uni.p < .05).sum()} proteins (≈{.05*len(PROTEINS):.0f} expected by chance) | FDR<0.1: {(uni.q_FDR < .1).sum()}")
display(uni.head(15).round(5))

plt.figure(figsize=(7, 4.5))
plt.scatter(uni.log2FC, -np.log10(uni.p), s=8, c=np.where(uni.p < .01, "crimson", "gray"))
for g in uni.index[:10]: plt.annotate(g, (uni.loc[g, "log2FC"], -np.log10(uni.loc[g, "p"])), fontsize=7)
plt.xlabel("Mean difference (z-units, preterm − term)"); plt.ylabel("-log10 p"); plt.title("Volcano plot")
plt.show()

# ======================================================================
# 3. Preprocessing
#    - drop leakage column (week_of_delivery) and the ID
#    - per-batch (study x site) z-scoring of proteins, fitted on training folds only
#    - week_of_blood_sample kept as a covariate
# ======================================================================
class BatchStandardizer(BaseEstimator, TransformerMixin):
    # Per-batch z-scoring of protein columns. Expects a '__batch__' column in X.
    def __init__(self, covariates=("week_of_blood_sample",)):
        self.covariates = covariates

    def fit(self, X, y=None):
        X = X.copy(); b = X.pop("__batch__")
        self.cov_ = [c for c in self.covariates if c in X]
        self.prot_ = [c for c in X.columns if c not in self.cov_]
        self.stats_ = {k: (g[self.prot_].mean(), g[self.prot_].std(ddof=0).replace(0, 1))
                       for k, g in X.groupby(b)}
        self.cov_stats_ = (X[self.cov_].mean(), X[self.cov_].std(ddof=0).replace(0, 1))
        return self

    def transform(self, X):
        X = X.copy(); b = X.pop("__batch__")
        P = X[self.prot_].astype(float).copy()
        for k, idx in P.groupby(b).groups.items():
            if k in self.stats_: mu, sd = self.stats_[k]
            else:  # unseen batch -> standardise with its own (label-free) statistics
                mu, sd = P.loc[idx].mean(), P.loc[idx].std(ddof=0).replace(0, 1)
            P.loc[idx] = (P.loc[idx] - mu) / sd
        C = (X[self.cov_] - self.cov_stats_[0]) / self.cov_stats_[1]
        return np.hstack([C.values, P.values])

    def get_feature_names_out(self, input_features=None):
        return np.array(self.cov_ + self.prot_)


def make_xy(data, batch="study_site"):
    X = data[["week_of_blood_sample"] + PROTEINS].copy()
    key = {"none": pd.Series("all", index=data.index),
           "study": data["study"],
           "study_site": data["study"] + "|" + data["country_site"]}[batch]
    X.insert(0, "__batch__", key.values)
    y = data[TARGET].values if TARGET in data else None
    return X, y

X, y = make_xy(df, "study_site")
groups_site, groups_study = df["country_site"].values, df["study"].values
print("X:", X.shape, "| y:", np.bincount(y))

# ---- Does batch correction help? (quick check) ----
cv_quick = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
quick_models = {"L2-logreg": LogisticRegression(C=0.01, max_iter=5000),
                "RandomForest": RandomForestClassifier(300, min_samples_leaf=3, n_jobs=N_JOBS, random_state=SEED)}
rows = []
for batch in ["none", "study", "study_site"]:
    Xb, _ = make_xy(df, batch)
    for n, m in quick_models.items():
        s = cross_val_score(make_pipeline(BatchStandardizer(), m), Xb, y, cv=cv_quick, scoring="roc_auc")
        rows.append({"batch_correction": batch, "model": n, "AUC": s.mean(), "sd": s.std()})
display(pd.DataFrame(rows).pivot(index="batch_correction", columns="model", values="AUC").round(3))

# ======================================================================
# 4. Model comparison (repeated stratified 5-fold CV)
# ======================================================================
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
pre = BatchStandardizer()
models = {
    "Logistic L2":          LogisticRegression(C=0.01, max_iter=5000),
    "Logistic L1 (Lasso)":  LogisticRegression(penalty="l1", C=0.1, solver="liblinear"),
    "Logistic ElasticNet":  LogisticRegression(penalty="elasticnet", l1_ratio=.5, C=.05, solver="saga", max_iter=5000),
    "Top50 + Logistic":     make_pipeline(SelectKBest(f_classif, k=50), LogisticRegression(C=.1, max_iter=5000)),
    "Top100 + SVM-RBF":     make_pipeline(SelectKBest(f_classif, k=100), SVC(C=1, probability=True, random_state=SEED)),
    "Random Forest":        RandomForestClassifier(500, min_samples_leaf=3, n_jobs=N_JOBS, random_state=SEED),
    "Extra Trees":          ExtraTreesClassifier(500, min_samples_leaf=3, n_jobs=N_JOBS, random_state=SEED),
    "XGBoost":              XGBClassifier(n_estimators=300, max_depth=2, learning_rate=.03, subsample=.8,
                                          colsample_bytree=.3, n_jobs=N_JOBS, random_state=SEED, eval_metric="logloss"),
}
results = {}
for name, m in models.items():
    t = time.time()
    results[name] = cross_val_score(make_pipeline(clone(pre), m), X, y, cv=cv, scoring="roc_auc")
    print(f"{name:22s} AUC {results[name].mean():.3f} ± {results[name].std():.3f}  ({time.time()-t:.0f}s)")

res = pd.DataFrame(results)
order = res.mean().sort_values().index
plt.figure(figsize=(8, 4.5)); plt.boxplot([res[c] for c in order], vert=False); plt.yticks(range(1, len(order) + 1), order)
plt.axvline(.5, c="gray", ls=":", label="chance"); plt.xlabel("ROC-AUC (15 CV folds)"); plt.legend()
plt.title("Model comparison"); plt.tight_layout(); plt.show()

# ======================================================================
# 5. Hyperparameter tuning (nested CV) + ensemble      (~5 min)
# ======================================================================
outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
inner = StratifiedKFold(3, shuffle=True, random_state=SEED)

search_spaces = {
    "XGBoost": (XGBClassifier(n_jobs=N_JOBS, random_state=SEED, eval_metric="logloss"), {
        "model__n_estimators": [200, 300, 500], "model__max_depth": [1, 2, 3],
        "model__learning_rate": [.01, .03, .05], "model__subsample": [.6, .8],
        "model__colsample_bytree": [.1, .2, .3], "model__min_child_weight": [1, 3, 5]}),
    "Random Forest": (RandomForestClassifier(n_jobs=N_JOBS, random_state=SEED), {
        "model__n_estimators": [300, 500], "model__max_features": ["sqrt", 0.05, 0.1],
        "model__min_samples_leaf": [1, 3, 5, 10]}),
    "Logistic L2": (LogisticRegression(max_iter=5000), {"model__C": np.logspace(-4, 0, 12)}),
}
tuned = {}
for name, (est, grid) in search_spaces.items():
    t = time.time()
    pipe = Pipeline([("prep", BatchStandardizer()), ("model", est)])
    search = RandomizedSearchCV(pipe, grid, n_iter=12, cv=inner, scoring="roc_auc",
                                random_state=SEED, n_jobs=1)
    s = cross_val_score(search, X, y, cv=outer, scoring="roc_auc")
    tuned[name] = s
    print(f"{name:15s} nested-CV AUC {s.mean():.3f} ± {s.std():.3f}  ({time.time()-t:.0f}s)")

# Soft-voting ensemble of diverse models
ensemble = Pipeline([("prep", BatchStandardizer()), ("model", VotingClassifier([
    ("lr",  LogisticRegression(C=0.01, max_iter=5000)),
    ("rf",  RandomForestClassifier(500, min_samples_leaf=3, n_jobs=N_JOBS, random_state=SEED)),
    ("et",  ExtraTreesClassifier(500, min_samples_leaf=3, n_jobs=N_JOBS, random_state=SEED)),
    ("xgb", XGBClassifier(n_estimators=300, max_depth=2, learning_rate=.03, subsample=.8, colsample_bytree=.3,
                          n_jobs=N_JOBS, random_state=SEED, eval_metric="logloss")),
], voting="soft"))])
s = cross_val_score(ensemble, X, y, cv=cv, scoring="roc_auc")
results["Ensemble (LR+RF+ET+XGB)"] = s
print(f"Ensemble AUC {s.mean():.3f} ± {s.std():.3f}")

summary = pd.DataFrame({k: [v.mean(), v.std()] for k, v in results.items()}, index=["AUC", "sd"]).T
display(summary.sort_values("AUC", ascending=False).round(3))

# ======================================================================
# 6. Robustness: hold out a whole site / whole study
# ======================================================================
FINAL_MODEL = ensemble   # swap in any pipeline above if you prefer another model
rows = []
for gname, groups in [("site", groups_site), ("study", groups_study)]:
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        m = clone(FINAL_MODEL).fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        rows.append({"held_out": f"{gname}: {groups[te][0]}", "n_test": len(te),
                     "AUC": roc_auc_score(y[te], p)})
lo = pd.DataFrame(rows); display(lo.round(3))
print("Mean leave-one-site-out AUC:", lo[lo.held_out.str.startswith("site")].AUC.mean().round(3))

# ======================================================================
# 7. Final model performance (out-of-fold predictions)
# ======================================================================
oof = np.zeros(len(y)); n_rep = 3
for r in range(n_rep):   # average OOF probabilities over 3 different 5-fold splits
    oof += cross_val_predict(clone(FINAL_MODEL), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=r),
                             method="predict_proba")[:, 1] / n_rep

auc = roc_auc_score(y, oof)
fpr, tpr, thr = roc_curve(y, oof)
best = np.argmax(tpr - fpr); THRESHOLD = float(thr[best])          # Youden's J
pred = (oof >= THRESHOLD).astype(int)

rng = np.random.default_rng(SEED); boots = []                       # bootstrap 95% CI for AUC
for _ in range(1000):
    i = rng.integers(0, len(y), len(y))
    if len(np.unique(y[i])) == 2: boots.append(roc_auc_score(y[i], oof[i]))
print(f"OOF ROC-AUC = {auc:.3f}  (95% CI {np.percentile(boots, 2.5):.3f}–{np.percentile(boots, 97.5):.3f})")
print(f"Threshold (Youden) = {THRESHOLD:.3f}")
print(f"Accuracy {accuracy_score(y, pred):.3f} | Balanced acc {balanced_accuracy_score(y, pred):.3f} | Brier {brier_score_loss(y, oof):.3f}")
print(classification_report(y, pred, target_names=["term", "preterm"]))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}"); ax[0].plot([0, 1], [0, 1], "k:")
ax[0].scatter(fpr[best], tpr[best], c="crimson", zorder=3, label="Youden threshold")
ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].set_title("ROC curve"); ax[0].legend()
cm = confusion_matrix(y, pred); ax[1].imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm): ax[1].text(j, i, v, ha="center", va="center", fontsize=14)
ax[1].set_xticks([0, 1], ["term", "preterm"]); ax[1].set_yticks([0, 1], ["term", "preterm"])
ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("Actual"); ax[1].set_title("Confusion matrix")
fp, mp = calibration_curve(y, oof, n_bins=8, strategy="quantile")
ax[2].plot(mp, fp, "o-"); ax[2].plot([0, 1], [0, 1], "k:")
ax[2].set_xlabel("Predicted probability"); ax[2].set_ylabel("Observed preterm rate"); ax[2].set_title("Calibration")
plt.tight_layout(); plt.show()

# ======================================================================
# 8. Feature importance: which proteins drive the prediction?
# ======================================================================
final = clone(FINAL_MODEL).fit(X, y)
feat = final.named_steps["prep"].get_feature_names_out()
vc = final.named_steps["model"]
imp = pd.DataFrame({
    "XGB_gain":    vc.named_estimators_["xgb"].feature_importances_,
    "RF_impurity": vc.named_estimators_["rf"].feature_importances_,
    "LR_coef":     vc.named_estimators_["lr"].coef_[0],
}, index=feat)
imp["consensus_rank"] = (imp.XGB_gain.rank(ascending=False) + imp.RF_impurity.rank(ascending=False)
                         + imp.LR_coef.abs().rank(ascending=False)) / 3
imp = imp.sort_values("consensus_rank")
imp = imp.join(uni[["p", "q_FDR"]])
display(imp.head(20).round(4))

top = imp.head(20)[::-1]
plt.figure(figsize=(7, 6))
plt.barh(top.index, top.LR_coef, color=np.where(top.LR_coef > 0, "crimson", "steelblue"))
plt.xlabel("Logistic coefficient (red = higher in preterm)"); plt.title("Top 20 consensus proteins")
plt.tight_layout(); plt.show()

# ======================================================================
# 9. Bonus: regression of gestational age at delivery
# ======================================================================
y_reg = df["week_of_delivery"].values
reg_models = {
    "ElasticNet": make_pipeline(BatchStandardizer(), ElasticNetCV(l1_ratio=[.1, .5, .9], cv=3, n_jobs=N_JOBS, random_state=SEED)),
    "XGBRegressor": make_pipeline(BatchStandardizer(), XGBRegressor(n_estimators=300, max_depth=2, learning_rate=.03,
                                  subsample=.8, colsample_bytree=.3, n_jobs=N_JOBS, random_state=SEED)),
}
kf = KFold(5, shuffle=True, random_state=SEED)
print(f"Baseline (predict mean) MAE: {mean_absolute_error(y_reg, np.full_like(y_reg, y_reg.mean())):.2f} weeks")
for n, m in reg_models.items():
    p = cross_val_predict(m, X, y_reg, cv=kf)
    print(f"{n:13s} MAE {mean_absolute_error(y_reg, p):.2f} wk | R² {r2_score(y_reg, p):.3f} | "
          f"Spearman r {stats.spearmanr(y_reg, p)[0]:.3f}")

# ======================================================================
# 10. Save model + outputs, and predict on new data
# ======================================================================
bundle = {"model": final, "threshold": THRESHOLD, "proteins": PROTEINS, "batch": "study_site",
          "cv_auc": float(auc)}
joblib.dump(bundle, f"{OUT_DIR}/ptb_model.joblib")

Xp = pd.DataFrame(final.named_steps["prep"].transform(X), columns=feat)   # preprocessed matrix
Xp.insert(0, ID_COL, df[ID_COL].values); Xp[TARGET] = y
Xp.to_csv(f"{OUT_DIR}/preprocessed_proteins.csv", index=False)

pd.DataFrame({ID_COL: df[ID_COL], "site": df.country_site, "actual": y,
              "oof_prob_preterm": oof.round(4), "pred": pred}).to_csv(f"{OUT_DIR}/oof_predictions.csv", index=False)
imp.to_csv(f"{OUT_DIR}/protein_importance.csv")
print(os.listdir(OUT_DIR))

def predict_new(new_df, bundle_path=f"{OUT_DIR}/ptb_model.joblib"):
    # new_df needs: study, country_site, week_of_blood_sample + the same protein columns.
    b = joblib.load(bundle_path)
    Xn, _ = make_xy(new_df.drop(columns=[TARGET, *LEAKAGE], errors="ignore"), b["batch"])
    prob = b["model"].predict_proba(Xn)[:, 1]
    return pd.DataFrame({ID_COL: new_df[ID_COL].values, "prob_preterm": prob.round(4),
                         "predicted_preterm": (prob >= b["threshold"]).astype(int)})

display(predict_new(df.sample(5, random_state=1)))   # smoke test (these rows were in training)
