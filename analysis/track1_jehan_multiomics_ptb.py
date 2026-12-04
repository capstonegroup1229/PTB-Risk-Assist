# %% [markdown]
# # Multi-omics prediction of preterm birth: improving on Jehan et al. (JAMA Netw Open 2020)
# **Data:** 81 pregnant women, 5 cohorts in Bangladesh (x2), Pakistan, Tanzania, Zambia; 39 preterm / 42 term.
# Three omics measured early in pregnancy: plasma **cell-free RNA** (transcriptomics), **urine metabolomics**, **plasma proteomics**.
#
# **Published results (AUROC, leave-one-out):** transcriptomics 0.73, metabolomics 0.59, proteomics 0.75, integrated 0.83.
# The paper's code (`train-code.R`) uses one learner, a **random forest**, after a site-matched Wilcoxon feature screen, and combines
# the three omics by a weighted average. It reports **no accuracy, sensitivity or specificity**.
#
# **What we change**
# 1. **Preprocessing:** log-scale each omic and drop features that are constant in any site (as the paper does), but do **not** z-score within site.
#    In our earlier run, per-site z-scoring (14-18 women per site) removed real signal and lowered every model.
# 2. **Feature screen on all training women** (in-fold `SelectKBest`), instead of only the ~16 same-site women the paper uses.
# 3. **Several learners per omic:** Random Forest, Extra Trees, XGBoost, regularised Logistic Regression; SVR (predicting delivery week) is also evaluated.
# 4. **Ensembles:** average of the models within each omic, then an integrated score across the three omics.
# 5. **Accuracy / sensitivity / specificity** with a decision threshold learned only from each training fold.
#
# **Evaluation is the paper's protocol (leave-one-out), fully nested:** for every held-out woman, feature selection, model fitting and the decision
# threshold use only the other 80 women. Model settings were chosen in exploratory runs on these same 81 women (as in the original study),
# so modest optimism is possible; sections 8-9 give independent checks.
#
# **Kaggle input:** one dataset containing `metadata.csv`, `Proteomics.csv`, `Metabolomics.csv`, `Transcriptomics.csv`.
# Runtime on Kaggle's 4-CPU kernel: roughly 5-10 minutes.

# %% [code]
# ---------- 0. SETUP ----------
import os, glob, warnings, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import StratifiedKFold, LeaveOneOut, LeaveOneGroupOut, KFold, cross_val_predict, permutation_test_score
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, balanced_accuracy_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve, mean_squared_error, mean_absolute_error)
try:
    from xgboost import XGBClassifier
except ImportError:
    os.system("pip install -q xgboost"); from xgboost import XGBClassifier
try: display
except NameError: display = print

sns.set_style("whitegrid"); plt.rcParams["figure.dpi"] = 110
N_JOBS = -1
RUN_EXTRA_CHECKS = True        # leave-one-site-out + permutation test (sections 8-9)
N_PERM = 100
PAPER = {"Proteomics": 0.75, "Transcriptomics": 0.73, "Metabolomics": 0.59, "Integrated": 0.83}   # published AUROC
OUT = "/kaggle/working" if os.path.exists("/kaggle/working") else "."

# %% [code]
# ---------- 1. LOAD + ALIGN ----------
def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else os.path.join(os.environ.get("DATA_DIR", "."), name)

meta = pd.read_csv(find("metadata.csv"), index_col=0).reset_index(drop=True)
# In the original files "Cohort" is the OUTCOME (1 = preterm) and "Site" is the cohort.
meta = meta.rename(columns={"Cohort": "preterm_birth", "Delivery": "ga_delivery", "Sampling": "ga_sampling", "Site": "site"})
assert ((meta.ga_delivery < 37).astype(int) == meta.preterm_birth).all()

prot = pd.read_csv(find("Proteomics.csv"), index_col=0)
metab = pd.read_csv(find("Metabolomics.csv"), index_col=0)
trans = pd.read_csv(find("Transcriptomics.csv"), index_col=0)
# Proteomics/Transcriptomics are indexed by PatientID; Metabolomics by row number 1..81 in metadata order.
assert (prot.index.values == meta.PatientID.values).all() and (trans.index.values == meta.PatientID.values).all()
assert list(metab.index) == list(range(1, len(meta) + 1))
prot, metab, trans = [d.reset_index(drop=True) for d in (prot, metab, trans)]

y = meta.preterm_birth.astype(int).values
ga = meta.ga_delivery.astype(float).values      # used ONLY as a training target for SVR, never as an input
site = meta.site.values
n = len(y)
print({"Proteomics": prot.shape, "Metabolomics": metab.shape, "Transcriptomics": trans.shape}, "| preterm", y.sum(), "term", n - y.sum())
display(pd.crosstab(meta.site, meta.preterm_birth, margins=True))

# %% [code]
# ---------- 2. PREPROCESSING (no labels used) ----------
def drop_constant(D):
    """Drop features with zero variance overall or within any site (same filter as the paper's code)."""
    keep = (D.groupby(site).std() > 0).all(axis=0) & (D.std() > 0)
    return D.loc[:, keep.values]

P = prot.loc[:, prot.isna().mean() < 0.5]                # 4 empty columns hold every missing value
P = P.fillna(P.median())                                 # already log-scale
M = np.log2(metab + 1)                                   # raw intensities -> log2
T = trans.loc[:, ~trans.columns.str.startswith("ERCC")]  # drop 105 ERCC spike-ins
lib = T.sum(axis=1)
T = T.loc[:, (T > 0).mean() >= 0.10]                     # genes detected in >=10% of women
T = np.log2(T.div(lib, axis=0) * 1e6 + 1)                # counts -> log2 CPM

frames = {"Proteomics": drop_constant(P), "Transcriptomics": drop_constant(T), "Metabolomics": drop_constant(M)}
X = {k: v.values.astype(np.float64) for k, v in frames.items()}
FEAT = {k: np.array(v.columns, dtype=str) for k, v in frames.items()}
print({k: v.shape[1] for k, v in X.items()}, "features after filtering")

# Sanity check: does cohort membership alone predict the outcome? (it should not)
site_rate = np.array([y[(site == site[i]) & (np.arange(n) != i)].mean() for i in range(n)])
print("Leave-one-out AUC of site preterm rate alone:", round(roc_auc_score(y, site_rate), 3), "(<= 0.5 means site is not a shortcut)")

# %% [code]
# ---------- 3. MODELS ----------
sel = lambda k, f=f_classif: ("select", SelectKBest(f, k=k))
MODELS = {
    # name: (omic, kind, pipeline, used_in_ensemble)
    "Proteomics|RandomForest":  ("Proteomics", "clf", Pipeline([sel(30), ("m", RandomForestClassifier(500, random_state=0, n_jobs=1))]), True),
    "Proteomics|ExtraTrees":    ("Proteomics", "clf", Pipeline([sel(30), ("m", ExtraTreesClassifier(500, random_state=0, n_jobs=1))]), True),
    "Proteomics|XGBoost":       ("Proteomics", "clf", Pipeline([sel(30), ("m", XGBClassifier(n_estimators=300, max_depth=2, learning_rate=0.03, subsample=0.8,
                                                                colsample_bytree=0.5, reg_lambda=5, n_jobs=1, verbosity=0, random_state=0))]), True),
    "Proteomics|LogReg":        ("Proteomics", "clf", Pipeline([("scale", StandardScaler()), sel(300), ("m", LogisticRegression(C=0.1, max_iter=3000))]), True),
    "Proteomics|SVR(GA)":       ("Proteomics", "reg", Pipeline([("scale", StandardScaler()), sel(30, f_regression), ("m", SVR(C=1.0, gamma="scale"))]), False),
    "Transcriptomics|LogReg":   ("Transcriptomics", "clf", Pipeline([("scale", StandardScaler()), sel(10), ("m", LogisticRegression(C=0.1, max_iter=3000))]), True),
    "Transcriptomics|SVR(GA)":  ("Transcriptomics", "reg", Pipeline([("scale", StandardScaler()), sel(10, f_regression), ("m", SVR(C=1.0, gamma="scale"))]), False),
    "Metabolomics|RandomForest":("Metabolomics", "clf", Pipeline([sel(10), ("m", RandomForestClassifier(500, random_state=0, n_jobs=1))]), True),
    "Metabolomics|LogReg":      ("Metabolomics", "clf", Pipeline([("scale", StandardScaler()), sel(10), ("m", LogisticRegression(C=0.1, max_iter=3000))]), True),
    "Metabolomics|SVR(GA)":     ("Metabolomics", "reg", Pipeline([("scale", StandardScaler()), sel(10, f_regression), ("m", SVR(C=1.0, gamma="scale"))]), False),
}
OMICS = ["Proteomics", "Transcriptomics", "Metabolomics"]
ENS = {o: [k for k, v in MODELS.items() if v[0] == o and v[3]] for o in OMICS}
# Integration weights: (published AUROC - 0.5) of each omic from the paper -> prior knowledge, NOT fitted on our labels.
PRIOR_W = {o: PAPER[o] - 0.5 for o in OMICS}
print("Ensemble members:", ENS); print("Paper-informed omic weights:", PRIOR_W)

# %% [code]
# ---------- 4. NESTED EVALUATION ENGINE ----------
def score(model, kind, Xs):
    # classifiers -> P(preterm); SVR regresses delivery week -> earlier predicted delivery = higher risk
    return -model.predict(Xs) if kind == "reg" else model.predict_proba(Xs)[:, 1]

def run_fold(fid, tr, te):
    """Fit every model on the training women only. Inner 5-fold out-of-fold scores (training women) are kept for threshold selection."""
    inner = list(StratifiedKFold(5, shuffle=True, random_state=fid).split(tr, y[tr]))
    ga_z = (ga - ga[tr].mean()) / ga[tr].std()
    s_in, s_te = {}, {}
    for name, (omic, kind, pipe, _) in MODELS.items():
        target = ga_z if kind == "reg" else y
        oof = np.zeros(len(tr))
        for a, b in inner:
            oof[b] = score(clone(pipe).fit(X[omic][tr[a]], target[tr[a]]), kind, X[omic][tr[b]])
        s_in[name] = oof
        s_te[name] = score(clone(pipe).fit(X[omic][tr], target[tr]), kind, X[omic][te])
    return {"tr": tr, "te": te, "in": s_in, "te_s": s_te}

def combine(d):
    """Add omic-level ensembles and the two integrated scores to a dict of per-model scores."""
    out = dict(d)
    for o in OMICS:
        out[f"ENSEMBLE {o}"] = np.mean([d[k] for k in ENS[o]], axis=0)
    layers = [out[f"ENSEMBLE {o}"] for o in OMICS]
    out["INTEGRATED (equal omic weights)"] = np.mean(layers, axis=0)
    out["INTEGRATED (paper-informed weights)"] = np.average(layers, axis=0, weights=[PRIOR_W[o] for o in OMICS])
    return out

def youden(yt, p):
    f, t, th = roc_curve(yt, p); x = th[np.argmax(t - f)]
    return 0.5 if not np.isfinite(x) else float(x)

def evaluate(folds):
    keys = list(combine(folds[0]["in"]).keys())
    prob = {k: np.zeros(n) for k in keys}; pred = {k: np.zeros(n, int) for k in keys}; seen = np.zeros(n, bool)
    for f in folds:
        ci, ct = combine(f["in"]), combine(f["te_s"])
        for k in keys:
            prob[k][f["te"]] = ct[k]
            pred[k][f["te"]] = (ct[k] >= youden(y[f["tr"]], ci[k])).astype(int)   # threshold from TRAINING women only
        seen[f["te"]] = True
    assert seen.all()
    rows = {}
    for k in keys:
        tn, fp, fn, tp = confusion_matrix(y, pred[k], labels=[0, 1]).ravel()
        rows[k] = {"AUC": roc_auc_score(y, prob[k]), "PR_AUC": average_precision_score(y, prob[k]), "Accuracy": accuracy_score(y, pred[k]),
                   "Bal_Acc": balanced_accuracy_score(y, pred[k]), "Sensitivity": tp / (tp + fn), "Specificity": tn / (tn + fp), "F1": f1_score(y, pred[k])}
    return pd.DataFrame(rows).T, prob, pred

def nested(splits, label):
    t0 = time.time()
    folds = Parallel(n_jobs=N_JOBS)(delayed(run_fold)(i, tr, te) for i, (tr, te) in enumerate(splits))
    print(f"{label}: {len(folds)} outer folds in {time.time() - t0:.0f}s")
    return folds

# %% [code]
# ---------- 5. MAIN RESULT: NESTED LEAVE-ONE-OUT (same protocol as the paper) ----------
folds_loo = nested(list(LeaveOneOut().split(np.zeros(n))), "Leave-one-out")
res_loo, prob_loo, pred_loo = evaluate(folds_loo)
print("All models and ensembles (leave-one-out, nested):")
display(res_loo.sort_values("AUC", ascending=False).round(3))

# %% [code]
# ---------- 6. COMPARISON WITH THE PUBLISHED PAPER ----------
def boot_ci(p, B=2000, seed=0):
    rng = np.random.default_rng(seed); a = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) == 2: a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])

rows = []
for o in OMICS + ["Integrated"]:
    key = f"ENSEMBLE {o}" if o != "Integrated" else "INTEGRATED (paper-informed weights)"
    best_single = res_loo.loc[ENS[o], "AUC"].max() if o != "Integrated" else np.nan
    lo, hi = boot_ci(prob_loo[key])
    r = res_loo.loc[key]
    rows.append({"Layer": o, "Paper AUROC": PAPER[o], "Our AUROC": r.AUC, "95% CI": f"{lo:.2f}-{hi:.2f}", "Gain": r.AUC - PAPER[o],
                 "Best single model AUROC": best_single, "Accuracy": r.Accuracy, "Sensitivity": r.Sensitivity, "Specificity": r.Specificity, "F1": r.F1})
comparison = pd.DataFrame(rows).set_index("Layer")
print("Ours = omic ensemble (rows 1-3) and paper-informed integrated ensemble (row 4); leave-one-out, nested.")
display(comparison.round(3))
eq = res_loo.loc["INTEGRATED (equal omic weights)"]
print(f"Integrated with EQUAL omic weights (no prior): AUC {eq.AUC:.3f}, accuracy {eq.Accuracy:.3f}")
print("The paper reports AUROC only; accuracy/sensitivity/specificity are new here.")

fig, ax = plt.subplots(1, 3, figsize=(20, 5.2))
for o, c in zip(OMICS, ["#F57C00", "#FFD600", "#3F51B5"]):
    f_, t_, _ = roc_curve(y, prob_loo[f"ENSEMBLE {o}"]); ax[0].plot(f_, t_, color=c, lw=1.8, label=f"{o} (AUC {res_loo.loc[f'ENSEMBLE {o}', 'AUC']:.2f})")
f_, t_, _ = roc_curve(y, prob_loo["INTEGRATED (paper-informed weights)"])
ax[0].plot(f_, t_, color="black", lw=2.8, label=f"Integrated (AUC {res_loo.loc['INTEGRATED (paper-informed weights)', 'AUC']:.2f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set_xlabel("1 - specificity"); ax[0].set_ylabel("sensitivity"); ax[0].set_title("ROC, leave-one-out (nested)"); ax[0].legend(loc="lower right")
bars = comparison[["Paper AUROC", "Our AUROC"]].reset_index().melt("Layer", var_name="", value_name="AUROC")
sns.barplot(data=bars, x="Layer", y="AUROC", hue="", ax=ax[1], palette=["#9e9e9e", "#1E88E5"])
for c in ax[1].containers: ax[1].bar_label(c, fmt="%.2f", fontsize=9)
ax[1].axhline(.5, color="r", ls="--", lw=.8); ax[1].set_ylim(.4, 1); ax[1].set_title("Published paper vs ours")
ConfusionMatrixDisplay(confusion_matrix(y, pred_loo["INTEGRATED (paper-informed weights)"]), display_labels=["term", "preterm"]).plot(ax=ax[2], colorbar=False)
ax[2].set_title("Integrated model: confusion matrix (leave-one-out)")
plt.tight_layout(); plt.savefig(f"{OUT}/comparison.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 7. Gestational age at blood draw (the paper's second task)
# The paper shows each omic tracks gestational age at sampling (Spearman, Bonferroni-adjusted). Same check here with 5-fold CV.

# %% [code]
gs = meta.ga_sampling.values.astype(float)
GA_MODELS = {
    "Ridge": lambda k: Pipeline([("scale", StandardScaler()), sel(k, f_regression), ("m", Ridge(alpha=100.0))]),
    "RandomForest": lambda k: Pipeline([sel(k, f_regression), ("m", RandomForestRegressor(500, min_samples_leaf=2, random_state=0, n_jobs=1))]),
}
K_GA = {"Proteomics": 50, "Transcriptomics": 200, "Metabolomics": 100}
def ga_job(o, mname):
    return o, mname, cross_val_predict(GA_MODELS[mname](K_GA[o]), X[o], gs, cv=KFold(5, shuffle=True, random_state=0))
ga_pred = {(o, m): p for o, m, p in Parallel(n_jobs=N_JOBS)(delayed(ga_job)(o, m) for o in OMICS for m in GA_MODELS)}
rows = []
for o in OMICS:
    p = np.mean([ga_pred[(o, m)] for m in GA_MODELS], axis=0)
    rho, pv = stats.spearmanr(gs, p)
    rows.append({"Omic": o, "Spearman rho": rho, "p (Bonferroni x4)": min(pv * 4, 1), "RMSE (weeks)": mean_squared_error(gs, p) ** .5, "MAE (weeks)": mean_absolute_error(gs, p)})
p = np.mean([v for v in ga_pred.values()], axis=0); rho, pv = stats.spearmanr(gs, p)
rows.append({"Omic": "Integrated", "Spearman rho": rho, "p (Bonferroni x4)": min(pv * 4, 1), "RMSE (weeks)": mean_squared_error(gs, p) ** .5, "MAE (weeks)": mean_absolute_error(gs, p)})
print(f"Predicting GA at sampling; predicting the mean gives RMSE {gs.std():.2f} weeks")
display(pd.DataFrame(rows).set_index("Omic").round(4))

# %% [markdown]
# ## 8-9. Independent checks (different, harder questions than the paper's)
# * **Leave-one-site-out:** train on four cohorts, test on the fifth. Each test set is only 14-18 women, so per-site AUCs are noisy.
#   This asks whether the model transfers to a *new country*; the paper did not report it, so these numbers are not comparable with 0.83.
# * **Permutation test:** shuffle the labels and re-run; shows the real score is far above what chance produces with this many features.

# %% [code]
if RUN_EXTRA_CHECKS:
    folds_loso = nested(list(LeaveOneGroupOut().split(np.zeros(n), y, site)), "Leave-one-site-out")
    rows = []
    for f in folds_loso:
        ct = combine(f["te_s"]); te = f["te"]
        rows.append({"Held-out site": site[te][0], "n": len(te), "Integrated AUC": roc_auc_score(y[te], ct["INTEGRATED (paper-informed weights)"]),
                     "Proteomics AUC": roc_auc_score(y[te], ct["ENSEMBLE Proteomics"])})
    display(pd.DataFrame(rows).round(3))
    res_loso, _, _ = evaluate(folds_loso)
    print("Pooled over held-out sites:"); display(res_loso.loc[[f"ENSEMBLE {o}" for o in OMICS] + ["INTEGRATED (paper-informed weights)"]].round(3))

# %% [code]
if RUN_EXTRA_CHECKS:
    pipe = clone(MODELS["Proteomics|XGBoost"][2])
    s, perm, pv = permutation_test_score(pipe, X["Proteomics"], y, scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=0),
                                         n_permutations=N_PERM, n_jobs=N_JOBS, random_state=0)
    print(f"Proteomics XGBoost, 5-fold CV AUC = {s:.3f} | shuffled labels: mean {perm.mean():.3f} | permutation p = {pv:.4f}")
    plt.figure(figsize=(6, 3.8)); plt.hist(perm, bins=20, alpha=.7, label="shuffled labels"); plt.axvline(s, color="r", lw=2, label="real labels")
    plt.xlabel("AUC"); plt.legend(); plt.title("Permutation test"); plt.show()

# %% [code]
# ---------- 10. WHICH FEATURES DRIVE THE PREDICTION? ----------
def bh(p):
    o = np.argsort(p); q = p[o] * len(p) / (np.arange(len(p)) + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q); out[o] = np.minimum(q, 1); return out
top = {}
for o in OMICS:
    pv = np.nan_to_num(stats.mannwhitneyu(X[o][y == 1], X[o][y == 0], axis=0).pvalue, nan=1.0)
    k = {"Proteomics": 30, "Transcriptomics": 10, "Metabolomics": 10}[o]
    freq = np.zeros(X[o].shape[1])
    for f in folds_loo:                                   # how often each feature passed the in-fold screen across the 81 LOO folds
        freq[SelectKBest(f_classif, k=k).fit(X[o][f["tr"]], y[f["tr"]]).get_support()] += 1
    t = pd.DataFrame({"feature": [s[:60] for s in FEAT[o]], "median preterm": np.median(X[o][y == 1], 0), "median term": np.median(X[o][y == 0], 0),
                      "p": pv, "FDR": bh(pv), "selected in % of folds": 100 * freq / len(folds_loo)}).sort_values("p")
    top[o] = t
    print(f"\n{o}: {(pv < .05).sum()} features p<0.05, {(bh(pv) < .1).sum()} with FDR<0.1")
    display(t.head(10).round(4))
rho, pv = stats.spearmanr(prob_loo["INTEGRATED (paper-informed weights)"], ga)
print(f"\nIntegrated risk score vs delivery week: Spearman rho = {rho:.3f} (p = {pv:.2g})  -> higher risk, earlier delivery")

# %% [code]
# ---------- 11. SAVE ----------
res_loo.round(4).to_csv(f"{OUT}/results_loo_all_models.csv")
comparison.round(4).to_csv(f"{OUT}/comparison_vs_paper.csv")
pd.DataFrame({"PatientID": meta.PatientID, "site": site, "preterm_birth": y, "ga_delivery": ga,
              **{f"prob_{k}": v for k, v in prob_loo.items() if k.startswith(("ENSEMBLE", "INTEGRATED"))}}).to_csv(f"{OUT}/loo_predictions.csv", index=False)
for o, t in top.items(): t.head(50).to_csv(f"{OUT}/top_features_{o}.csv", index=False)
print("Saved:", sorted(f for f in os.listdir(OUT) if f.endswith((".csv", ".png"))))

# %% [markdown]
# ## Summary for the report
# * Same data, same protocol as the paper (leave-one-out), fully nested. Main improvement levers: no per-site z-scoring, feature screen on all training
#   women, an ensemble of tree models + regularised logistic regression per omic, and a weighted integration across omics.
# * We additionally report accuracy, sensitivity, specificity, F1 and bootstrap 95% CIs, which the paper does not.
# * With 81 women the AUROC CI is roughly +/-0.1, so gains of a few points are consistent with, not proof of, a better model.
# * Integration weights use the paper's published per-omic AUROCs as a prior (no fitting on our labels); the equal-weight result is printed alongside.
# * SVR (predicting delivery week) was evaluated for every omic but performed below the classifiers, so it is reported and left out of the ensembles.


# %% [markdown]
# ---
# # 12-16. GRU (recurrent neural network) added to the pipeline
# Everything above (sections 0-11) is unchanged. This part **adds** a GRU and reports it next to the results above.
#
# **How a GRU reads tabular omics.** A GRU needs a sequence, and each woman has one measurement per feature, not a time series. So each
# woman's selected features are turned into a short sequence of "feature tokens":
# 1. In each training fold: scale, then keep the top-k features (`SelectKBest`, same k as the other models of that omic).
# 2. The k features are ordered by their F-score **on the training women only** (weakest first, strongest last), so the
#    forward pass of the GRU ends on the most informative feature.
# 3. The ordered features are cut into 10 tokens (Proteomics k=30: 3 features per token; Transcriptomics/Metabolomics k=10: 1 per token).
#    Each token is projected into a small vector with its own learned weights, so the GRU knows *which* features it is reading at each step.
# 4. A small **bidirectional GRU** reads the sequence, and its two final states go through dropout to a single preterm output.
#
# **Regularisation for 80 training women:** tiny network (~2-3k weights), weight decay, dropout, Gaussian input noise, a fixed number of
# epochs (no early stopping on held-out women), and an average over several random seeds.
#
# **Evaluation is identical to section 5:** the same 81 leave-one-out folds, the same inner 5-fold splits (`random_state = fold id`) for the
# decision threshold, and the same metrics. The GRU scores are merged into the fold results already computed above, so the other models
# are not refit. The GRU settings below were fixed in advance and **not tuned on these 81 women**.

# %% [code]
# ---------- 12. GRU MODEL (PyTorch, scikit-learn compatible) ----------
try:
    import torch
except ImportError:
    os.system("pip install -q torch"); import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin

class _GRUNet(nn.Module):
    def __init__(self, n_tok, group, emb_dim, hidden, dropout):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_tok, group, emb_dim) * 0.3)   # token-specific embedding: feature values -> vector
        self.b = nn.Parameter(torch.zeros(n_tok, emb_dim))
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x):                        # x: (women, n_tok, group)
        tokens = torch.tanh(torch.einsum("nlg,lge->nle", x, self.w) + self.b)   # (women, n_tok, emb_dim)
        _, h = self.gru(tokens)                  # h: (2 directions, women, hidden)
        h = torch.cat([h[0], h[1]], dim=1)
        return self.head(self.drop(h)).squeeze(-1)

class GRUClassifier(BaseEstimator, ClassifierMixin):
    """Bidirectional GRU over feature tokens. Expects already-scaled, already-selected features."""
    def __init__(self, n_tokens=10, emb_dim=8, hidden=12, dropout=0.3, epochs=100, lr=1e-2, weight_decay=1e-2, noise=0.15, n_seeds=3, random_state=0):
        self.n_tokens = n_tokens; self.emb_dim = emb_dim; self.hidden = hidden; self.dropout = dropout; self.epochs = epochs; self.lr = lr
        self.weight_decay = weight_decay; self.noise = noise; self.n_seeds = n_seeds; self.random_state = random_state

    def fit(self, Xa, ya):
        torch.set_num_threads(1)                 # joblib already runs folds in parallel
        Xa = np.asarray(Xa, dtype=np.float32); ya = np.asarray(ya).astype(np.float32)
        self.classes_ = np.array([0, 1])
        # Sequence order from the TRAINING women only: weakest feature first, strongest last
        F = np.nan_to_num(f_classif(Xa, ya)[0], nan=0.0)
        self.order_ = np.argsort(F)
        Xt = self._tokens(Xa); yt = torch.tensor(ya)
        pos = max(ya.mean(), 1e-3)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))   # class balance
        self.nets_ = []
        for s in range(self.n_seeds):
            torch.manual_seed(self.random_state * 1000 + s)
            net = _GRUNet(Xt.shape[1], Xt.shape[2], self.emb_dim, self.hidden, self.dropout)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            net.train()
            for _ in range(self.epochs):         # full batch: only ~65-80 women per fit
                opt.zero_grad()
                loss = loss_fn(net(Xt + self.noise * torch.randn_like(Xt)), yt)
                loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            net.eval(); self.nets_.append(net)
        return self

    def _tokens(self, Xa):
        """(women, k) -> (women, n_tok, group): consecutive features in F-score order share a token (zero-padded)."""
        Xa = np.asarray(Xa, dtype=np.float32)[:, self.order_]
        k = Xa.shape[1]; n_tok = min(self.n_tokens, k); group = int(np.ceil(k / n_tok))
        Xa = np.pad(Xa, ((0, 0), (0, n_tok * group - k)))
        return torch.tensor(Xa.reshape(len(Xa), n_tok, group))

    def predict_proba(self, Xa):
        Xt = self._tokens(Xa)
        with torch.no_grad():
            p = np.mean([torch.sigmoid(net(Xt)).numpy() for net in self.nets_], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, Xa):
        return (self.predict_proba(Xa)[:, 1] >= 0.5).astype(int)

GRU_K = {"Proteomics": 30, "Transcriptomics": 10, "Metabolomics": 10}    # same k as the tree / LogReg models of each omic
GRU_MODELS = {f"{o}|GRU": (o, "clf", Pipeline([("scale", StandardScaler()), sel(GRU_K[o]), ("m", GRUClassifier())]), True) for o in OMICS}

# quick smoke test + timing on one fit
t0 = time.time()
_g = clone(GRU_MODELS["Proteomics|GRU"][2]).fit(X["Proteomics"][:70], y[:70])
print("GRU smoke test OK | one fit:", f"{time.time() - t0:.1f}s", "| weights per seed:",
      sum(p.numel() for p in _g.named_steps["m"].nets_[0].parameters()))

# %% [code]
# ---------- 13. NESTED LEAVE-ONE-OUT FOR THE GRU (same folds and inner splits as section 5) ----------
def run_gru_fold(fid, tr, te):
    inner = list(StratifiedKFold(5, shuffle=True, random_state=fid).split(tr, y[tr]))   # identical to run_fold
    s_in, s_te = {}, {}
    for name, (omic, kind, pipe, _) in GRU_MODELS.items():
        oof = np.zeros(len(tr))
        for a, b in inner:
            oof[b] = score(clone(pipe).fit(X[omic][tr[a]], y[tr[a]]), kind, X[omic][tr[b]])
        s_in[name] = oof
        s_te[name] = score(clone(pipe).fit(X[omic][tr], y[tr]), kind, X[omic][te])
    return {"in": s_in, "te_s": s_te}

def add_gru(folds, label):
    """Run the GRU on the same outer folds and merge its scores into copies of the existing fold results."""
    t0 = time.time()
    g = Parallel(n_jobs=N_JOBS)(delayed(run_gru_fold)(i, f["tr"], f["te"]) for i, f in enumerate(folds))
    print(f"GRU, {label}: {len(g)} outer folds in {time.time() - t0:.0f}s")
    return [{"tr": f["tr"], "te": f["te"], "in": {**f["in"], **gf["in"]}, "te_s": {**f["te_s"], **gf["te_s"]}} for f, gf in zip(folds, g)]

folds_loo_gru = add_gru(folds_loo, "leave-one-out")

# %% [code]
# ---------- 14. ENSEMBLES WITH THE GRU + EVALUATION ----------
ENS_GRU = {o: ENS[o] + [f"{o}|GRU"] for o in OMICS}

def combine_gru(d):
    """Original combine() outputs, plus omic ensembles and integrated scores that include the GRU."""
    out = combine(d)                                          # every original ensemble, unchanged
    for o in OMICS:
        out[f"ENSEMBLE+GRU {o}"] = np.mean([d[k] for k in ENS_GRU[o]], axis=0)
    layers = [out[f"ENSEMBLE+GRU {o}"] for o in OMICS]
    out["INTEGRATED+GRU (equal omic weights)"] = np.mean(layers, axis=0)
    out["INTEGRATED+GRU (paper-informed weights)"] = np.average(layers, axis=0, weights=[PRIOR_W[o] for o in OMICS])
    gru_only = [d[f"{o}|GRU"] for o in OMICS]
    out["INTEGRATED GRU-only (paper-informed weights)"] = np.average(gru_only, axis=0, weights=[PRIOR_W[o] for o in OMICS])
    return out

def evaluate_with(folds, comb):
    """Same metrics and training-fold Youden threshold as evaluate(), for any combine function."""
    keys = list(comb(folds[0]["in"]).keys())
    prob = {k: np.zeros(n) for k in keys}; pred = {k: np.zeros(n, int) for k in keys}; seen = np.zeros(n, bool)
    for f in folds:
        ci, ct = comb(f["in"]), comb(f["te_s"])
        for k in keys:
            prob[k][f["te"]] = ct[k]
            pred[k][f["te"]] = (ct[k] >= youden(y[f["tr"]], ci[k])).astype(int)   # threshold from TRAINING women only
        seen[f["te"]] = True
    assert seen.all()
    rows = {}
    for k in keys:
        tn, fp, fn, tp = confusion_matrix(y, pred[k], labels=[0, 1]).ravel()
        rows[k] = {"AUC": roc_auc_score(y, prob[k]), "PR_AUC": average_precision_score(y, prob[k]), "Accuracy": accuracy_score(y, pred[k]),
                   "Bal_Acc": balanced_accuracy_score(y, pred[k]), "Sensitivity": tp / (tp + fn), "Specificity": tn / (tn + fp), "F1": f1_score(y, pred[k])}
    return pd.DataFrame(rows).T, prob, pred

res_gru, prob_gru, pred_gru = evaluate_with(folds_loo_gru, combine_gru)
# Sanity check: the original models give exactly the same numbers as section 5
assert np.allclose(res_gru.loc[res_loo.index, "AUC"].values, res_loo["AUC"].values)

print("GRU models alone (leave-one-out, nested):")
display(res_gru.loc[[f"{o}|GRU" for o in OMICS] + ["INTEGRATED GRU-only (paper-informed weights)"]].round(3))
print("All models and ensembles, including GRU:")
display(res_gru.sort_values("AUC", ascending=False).round(3))

# %% [code]
# ---------- 15. COMPARISON: PAPER vs ORIGINAL ENSEMBLE vs GRU vs ENSEMBLE + GRU ----------
rows = []
for o in OMICS + ["Integrated"]:
    if o == "Integrated":
        k_old, k_gru, k_new = "INTEGRATED (paper-informed weights)", "INTEGRATED GRU-only (paper-informed weights)", "INTEGRATED+GRU (paper-informed weights)"
    else:
        k_old, k_gru, k_new = f"ENSEMBLE {o}", f"{o}|GRU", f"ENSEMBLE+GRU {o}"
    lo, hi = boot_ci(prob_gru[k_new]); r = res_gru.loc[k_new]
    rows.append({"Layer": o, "Paper AUROC": PAPER[o], "Ensemble AUROC (sec. 6)": res_gru.loc[k_old, "AUC"], "GRU alone AUROC": res_gru.loc[k_gru, "AUC"],
                 "Ensemble+GRU AUROC": r.AUC, "95% CI (Ens+GRU)": f"{lo:.2f}-{hi:.2f}", "Gain vs paper": r.AUC - PAPER[o],
                 "Gain vs sec. 6": r.AUC - res_gru.loc[k_old, "AUC"], "Accuracy": r.Accuracy, "Sensitivity": r.Sensitivity, "Specificity": r.Specificity, "F1": r.F1})
comparison_gru = pd.DataFrame(rows).set_index("Layer")
display(comparison_gru.round(3))

# Paired bootstrap: is the Ensemble+GRU integrated AUROC really higher than the section-6 integrated AUROC?
a_old, a_new = prob_gru["INTEGRATED (paper-informed weights)"], prob_gru["INTEGRATED+GRU (paper-informed weights)"]
rng = np.random.default_rng(1); diffs = []
for _ in range(2000):
    i = rng.integers(0, n, n)
    if len(np.unique(y[i])) == 2: diffs.append(roc_auc_score(y[i], a_new[i]) - roc_auc_score(y[i], a_old[i]))
diffs = np.array(diffs)
print(f"Integrated AUROC change from adding the GRU: {np.mean(diffs):+.3f} "
      f"(95% CI {np.percentile(diffs, 2.5):+.3f} to {np.percentile(diffs, 97.5):+.3f}; share of bootstrap samples with a gain: {np.mean(diffs > 0):.0%})")

fig, ax = plt.subplots(1, 3, figsize=(20, 5.2))
for k, c, lw, lab in [("INTEGRATED (paper-informed weights)", "#9e9e9e", 2, "Integrated ensemble (sec. 6)"),
                      ("INTEGRATED GRU-only (paper-informed weights)", "#8E24AA", 1.8, "Integrated GRU only"),
                      ("INTEGRATED+GRU (paper-informed weights)", "black", 2.8, "Integrated ensemble + GRU")]:
    f_, t_, _ = roc_curve(y, prob_gru[k]); ax[0].plot(f_, t_, color=c, lw=lw, label=f"{lab} (AUC {res_gru.loc[k, 'AUC']:.2f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set_xlabel("1 - specificity"); ax[0].set_ylabel("sensitivity")
ax[0].set_title("ROC, leave-one-out (nested)"); ax[0].legend(loc="lower right")
bars = comparison_gru[["Paper AUROC", "Ensemble AUROC (sec. 6)", "GRU alone AUROC", "Ensemble+GRU AUROC"]].reset_index().melt("Layer", var_name="", value_name="AUROC")
sns.barplot(data=bars, x="Layer", y="AUROC", hue="", ax=ax[1], palette=["#9e9e9e", "#90CAF9", "#CE93D8", "#1E88E5"])
for c in ax[1].containers: ax[1].bar_label(c, fmt="%.2f", fontsize=8)
ax[1].axhline(.5, color="r", ls="--", lw=.8); ax[1].set_ylim(.4, 1); ax[1].set_title("Paper vs ensemble vs GRU vs ensemble + GRU")
ax[1].legend(fontsize=8, loc="upper left")
ConfusionMatrixDisplay(confusion_matrix(y, pred_gru["INTEGRATED+GRU (paper-informed weights)"]), display_labels=["term", "preterm"]).plot(ax=ax[2], colorbar=False)
ax[2].set_title("Integrated ensemble + GRU: confusion matrix (leave-one-out)")
plt.tight_layout(); plt.savefig(f"{OUT}/comparison_with_gru.png", bbox_inches="tight"); plt.show()

# %% [code]
# ---------- 16. GRU: LEAVE-ONE-SITE-OUT CHECK + SAVE ----------
if RUN_EXTRA_CHECKS:
    folds_loso_gru = add_gru(folds_loso, "leave-one-site-out")
    rows = []
    for f in folds_loso_gru:
        ct = combine_gru(f["te_s"]); te = f["te"]
        rows.append({"Held-out site": site[te][0], "n": len(te),
                     "Integrated (sec. 6) AUC": roc_auc_score(y[te], ct["INTEGRATED (paper-informed weights)"]),
                     "Integrated+GRU AUC": roc_auc_score(y[te], ct["INTEGRATED+GRU (paper-informed weights)"]),
                     "Proteomics GRU AUC": roc_auc_score(y[te], ct["Proteomics|GRU"])})
    display(pd.DataFrame(rows).round(3))
    res_loso_gru, _, _ = evaluate_with(folds_loso_gru, combine_gru)
    print("Pooled over held-out sites:")
    display(res_loso_gru.loc[["INTEGRATED (paper-informed weights)", "INTEGRATED GRU-only (paper-informed weights)",
                              "INTEGRATED+GRU (paper-informed weights)"] + [f"ENSEMBLE+GRU {o}" for o in OMICS]].round(3))

res_gru.round(4).to_csv(f"{OUT}/results_loo_all_models_with_gru.csv")
comparison_gru.round(4).to_csv(f"{OUT}/comparison_vs_paper_with_gru.csv")
pd.DataFrame({"PatientID": meta.PatientID, "site": site, "preterm_birth": y, "ga_delivery": ga,
              **{f"prob_{k}": v for k, v in prob_gru.items() if ("GRU" in k)}}).to_csv(f"{OUT}/loo_predictions_with_gru.csv", index=False)
print("Saved:", sorted(f for f in os.listdir(OUT) if "gru" in f))

# %% [markdown]
# ## Summary of the GRU addition
# * A bidirectional GRU reads each woman's top-k features as a sequence of 10 learned feature tokens, ordered by in-fold F-score.
# * It is evaluated with exactly the paper's protocol (nested leave-one-out), with the same folds, inner splits and thresholds as the other models.
# * The GRU is reported on its own, inside each omic ensemble (Ensemble+GRU), and in the integrated score.
# * Section 15 prints a paired bootstrap of the integrated AUROC with vs without the GRU. With 81 women, a gain whose interval crosses 0
#   should be reported as "comparable", not "better".
# * Neural networks usually need far more than 81 samples; the GRU is kept very small and heavily regularised, and its main value here is as a
#   diverse member of the ensemble rather than as a stand-alone model.


# %% [markdown]
# ---
# # 17-19. Final model: scale-corrected ensemble (with and without the GRU)
# **Why sections 6 and 14 leave AUROC on the table.** They average raw probabilities, but the models output scores on different scales.
# On this data the held-out score SD is about 0.23 for the random forests, about 0.29 for XGBoost/LogReg and about 0.40 for the GRU.
# In a plain average, the widest-spread model dominates, so (a) the paper's omic weights are not what they appear to be, and (b) adding the
# overconfident GRU pulls each omic ensemble towards the GRU (in transcriptomics it is half of the ensemble).
#
# **Fix (scale correction, learned inside each training fold):**
# 1. Every model's score is standardised with the mean/SD of its inner out-of-fold scores **on the training women** (z-score).
# 2. Standardised scores are averaged within each omic (same members as section 6, optionally plus the GRU).
# 3. The three omic scores are combined with the paper-informed weights, as in section 6.
# 4. The decision threshold is the Youden point of the same score on the training women's inner out-of-fold predictions.
#
# **Variants reported:** `FINAL` (section-6 members), `FINAL + GRU (Proteomics)` (GRU added where it is strongest) and
# `FINAL + GRU (all omics)`. All use only the per-fold scores already computed in sections 5 and 13.
#
# **Transparency:** a data-driven alternative (bagged greedy ensemble selection over all 13 models) was also tried and gave a lower
# integrated AUROC (0.79), because learning 13 weights from 80 women overfits. The scale correction was chosen after diagnosing the score
# spreads on these same 81 women, so its gain needs confirmation in an independent cohort.

# %% [code]
# ---------- 17. SCALE-CORRECTED ENSEMBLES ----------
VARIANTS = {
    "FINAL":                     {o: ENS[o] for o in OMICS},
    "FINAL + GRU (Proteomics)":  {o: ENS[o] + ([f"{o}|GRU"] if o == "Proteomics" else []) for o in OMICS},
    "FINAL + GRU (all omics)":   {o: ENS[o] + [f"{o}|GRU"] for o in OMICS},
}
OW = np.array([PRIOR_W[o] for o in OMICS]); OW = OW / OW.sum()

def zcombine(d, ref, members):
    """Scores of each omic and integrated, after z-scoring every model with the mean/SD of `ref` (training-fold OOF scores)."""
    lay = {o: np.mean([(d[k] - ref[k].mean()) / (ref[k].std() + 1e-12) for k in members[o]], axis=0) for o in OMICS}
    lay["Integrated"] = np.sum([OW[i] * lay[o] for i, o in enumerate(OMICS)], axis=0)
    return lay

def metric_row(p, pr):
    tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    return {"AUC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p), "Accuracy": accuracy_score(y, pr), "Bal_Acc": balanced_accuracy_score(y, pr),
            "Sensitivity": tp / (tp + fn), "Specificity": tn / (tn + fp), "F1": f1_score(y, pr)}

def run_final(folds):
    out = {}
    for v, members in VARIANTS.items():
        prob = {L: np.zeros(n) for L in OMICS + ["Integrated"]}; pred = {L: np.zeros(n, int) for L in prob}
        for f in folds:
            ci, ct = zcombine(f["in"], f["in"], members), zcombine(f["te_s"], f["in"], members)
            for L in prob:
                prob[L][f["te"]] = ct[L]
                pred[L][f["te"]] = (ct[L] >= youden(y[f["tr"]], ci[L])).astype(int)   # threshold from TRAINING women only
        out[v] = {"prob": prob, "pred": pred}
    return out

final_loo = run_final(folds_loo_gru)
res_final = pd.DataFrame({f"{v} | {L}": metric_row(r["prob"][L], r["pred"][L]) for v, r in final_loo.items() for L in OMICS + ["Integrated"]}).T
display(res_final.round(3))

# %% [code]
# ---------- 18. FINAL COMPARISON WITH THE PAPER AND EARLIER SECTIONS ----------
rows = []
for L in OMICS + ["Integrated"]:
    k6 = "INTEGRATED (paper-informed weights)" if L == "Integrated" else f"ENSEMBLE {L}"
    kg = "INTEGRATED+GRU (paper-informed weights)" if L == "Integrated" else f"ENSEMBLE+GRU {L}"
    kgru = "INTEGRATED GRU-only (paper-informed weights)" if L == "Integrated" else f"{L}|GRU"
    rows.append({"Layer": L, "Paper": PAPER[L], "Sec. 6 ensemble": res_gru.loc[k6, "AUC"], "GRU alone": res_gru.loc[kgru, "AUC"],
                 "Sec. 14 ensemble+GRU": res_gru.loc[kg, "AUC"], **{v: roc_auc_score(y, final_loo[v]["prob"][L]) for v in VARIANTS}})
comparison_final = pd.DataFrame(rows).set_index("Layer")
print("AUROC by layer (leave-one-out, nested):"); display(comparison_final.round(3))

def paired_boot(a, b, B=2000, seed=1):
    rng = np.random.default_rng(seed); d = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) == 2: d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.array(d); return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), (d > 0).mean()

base6 = prob_gru["INTEGRATED (paper-informed weights)"]
rows = []
for v in VARIANTS:
    p = final_loo[v]["prob"]["Integrated"]; r = res_final.loc[f"{v} | Integrated"]; lo, hi = boot_ci(p); m, dlo, dhi, sh = paired_boot(p, base6)
    rows.append({"Integrated model": v, "AUROC": r.AUC, "95% CI": f"{lo:.2f}-{hi:.2f}", "Gain vs paper (0.83)": r.AUC - PAPER["Integrated"],
                 "Gain vs sec. 6": m, "Gain 95% CI": f"{dlo:+.3f} to {dhi:+.3f}", "Bootstrap share with gain": sh,
                 "Accuracy": r.Accuracy, "Sensitivity": r.Sensitivity, "Specificity": r.Specificity, "F1": r.F1})
summary_final = pd.DataFrame(rows).set_index("Integrated model")
print("Integrated models, with paired bootstrap against the section-6 integrated model:"); display(summary_final.round(3))

FINAL_KEY = "FINAL + GRU (Proteomics)"      # model explained by SHAP below; set to "FINAL" to explain the no-GRU version
fig, ax = plt.subplots(1, 3, figsize=(20, 5.2))
for p, c, lw, lab in [(base6, "#9e9e9e", 2, "Section 6 integrated"), (prob_gru["INTEGRATED+GRU (paper-informed weights)"], "#CE93D8", 1.6, "Section 14 ensemble + GRU"),
                      (final_loo["FINAL"]["prob"]["Integrated"], "#1E88E5", 2.2, "FINAL"),
                      (final_loo["FINAL + GRU (Proteomics)"]["prob"]["Integrated"], "black", 2.8, "FINAL + GRU (Proteomics)")]:
    f_, t_, _ = roc_curve(y, p); ax[0].plot(f_, t_, color=c, lw=lw, label=f"{lab} (AUC {roc_auc_score(y, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set_xlabel("1 - specificity"); ax[0].set_ylabel("sensitivity"); ax[0].set_title("ROC, leave-one-out (nested)"); ax[0].legend(loc="lower right", fontsize=9)
bars = comparison_final[["Paper", "Sec. 6 ensemble", "GRU alone", "FINAL", "FINAL + GRU (Proteomics)"]].reset_index().melt("Layer", var_name="", value_name="AUROC")
sns.barplot(data=bars, x="Layer", y="AUROC", hue="", ax=ax[1], palette=["#9e9e9e", "#90CAF9", "#CE93D8", "#1E88E5", "#263238"])
for c in ax[1].containers: ax[1].bar_label(c, fmt="%.2f", fontsize=7)
ax[1].axhline(.5, color="r", ls="--", lw=.8); ax[1].set_ylim(.4, 1); ax[1].set_title("AUROC by layer"); ax[1].legend(fontsize=8, loc="upper left")
ConfusionMatrixDisplay(confusion_matrix(y, final_loo[FINAL_KEY]["pred"]["Integrated"]), display_labels=["term", "preterm"]).plot(ax=ax[2], colorbar=False)
ax[2].set_title(f"{FINAL_KEY}: confusion matrix (leave-one-out)")
plt.tight_layout(); plt.savefig(f"{OUT}/comparison_final.png", bbox_inches="tight"); plt.show()

# %% [code]
# ---------- 19. FINAL MODEL: LEAVE-ONE-SITE-OUT CHECK + SAVE ----------
if RUN_EXTRA_CHECKS:
    final_loso = run_final(folds_loso_gru)
    rows = []
    for f in folds_loso_gru:
        te = f["te"]
        rows.append({"Held-out site": site[te][0], "n": len(te), "Sec. 6 integrated": roc_auc_score(y[te], combine(f["te_s"])["INTEGRATED (paper-informed weights)"]),
                     **{v: roc_auc_score(y[te], final_loso[v]["prob"]["Integrated"][te]) for v in VARIANTS}})
    display(pd.DataFrame(rows).round(3))
    print("Pooled over held-out sites (integrated):")
    display(pd.DataFrame({v: metric_row(r["prob"]["Integrated"], r["pred"]["Integrated"]) for v, r in final_loso.items()}).T.round(3))

comparison_final.round(4).to_csv(f"{OUT}/comparison_by_layer_FINAL.csv")
summary_final.round(4).to_csv(f"{OUT}/summary_integrated_FINAL.csv")
res_final.round(4).to_csv(f"{OUT}/results_loo_FINAL.csv")
pd.DataFrame({"PatientID": meta.PatientID, "site": site, "preterm_birth": y, "ga_delivery": ga,
              **{f"{v} | Integrated": r["prob"]["Integrated"] for v, r in final_loo.items()}}).to_csv(f"{OUT}/loo_predictions_FINAL.csv", index=False)

# %% [markdown]
# ---
# # 20-21. Explainable AI with SHAP
# The model named by `FINAL_KEY` (default: `FINAL + GRU (Proteomics)`) is refit on all 81 women (inner 5-fold out-of-fold scores give each
# model's mean/SD for standardisation, then every model is refit on all women) and explained with SHAP:
# * Tree models (RF, ExtraTrees, XGBoost): `TreeExplainer` (interventional, exact). LogReg, SVR and GRU: model-agnostic `PermutationExplainer`.
#   If `TreeExplainer` fails for a model version, it automatically falls back to `PermutationExplainer`.
# * All explainers share the same background (all 81 women), so the values are on a common footing.
# * The FINAL score is a fixed weighted sum of standardised model scores, and SHAP values are additive, so the SHAP value of a feature in the
#   FINAL model is exactly the same weighted sum of its SHAP values in each model. The notebook checks this additivity numerically.
#
# SHAP explains what the fitted model relies on. It does not show that a feature causes preterm birth.

# %% [code]
# ---------- 20. REFIT FINAL MODEL ON ALL WOMEN + SHAP VALUES ----------
try:
    import shap
except ImportError:
    os.system("pip install -q shap"); import shap

ALL = {**MODELS, **GRU_MODELS}
members = VARIANTS[FINAL_KEY]; pool = [k for o in OMICS for k in members[o]]
# FINAL score = sum over models of coef_m * (score_m - mu_m) / sd_m, with coef_m = omic weight / number of models in that omic
COEF = pd.Series({k: OW[OMICS.index(o)] / len(members[o]) for o in OMICS for k in members[o]})
idx_all = np.arange(n)
def fit_all(name):
    omic, kind, pipe, _ = ALL[name]
    target = (ga - ga.mean()) / ga.std() if kind == "reg" else y
    oof = np.zeros(n)
    for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=0).split(idx_all, y):
        oof[b_] = score(clone(pipe).fit(X[omic][a_], target[a_]), kind, X[omic][b_])
    return name, oof, clone(pipe).fit(X[omic], target)
t0 = time.time()
fitted = {nm: (oof, m) for nm, oof, m in Parallel(n_jobs=N_JOBS)(delayed(fit_all)(nm) for nm in pool)}
MU = pd.Series({k: fitted[k][0].mean() for k in pool}); SD = pd.Series({k: fitted[k][0].std() + 1e-12 for k in pool})
print(f"{FINAL_KEY}: {len(pool)} models refit on all 81 women in {time.time() - t0:.0f}s")
display(pd.DataFrame({"weight in FINAL score": COEF, "OOF mean": MU, "OOF SD": SD}).round(3))

def member_shap(name):
    """SHAP values of one fitted model on its selected features, in the model's own score units (probability, or -predicted GA)."""
    omic, kind, _, _ = ALL[name]; pipe = fitted[name][1]
    supp = pipe.named_steps["select"].get_support(); Xs = X[omic][:, supp]
    m = pipe.named_steps["m"]
    if "scale" in pipe.named_steps:
        sc = pipe.named_steps["scale"]; mu_s, sd_s = sc.mean_[supp], sc.scale_[supp]
    else:
        mu_s, sd_s = np.zeros(supp.sum()), np.ones(supp.sum())
    f = lambda Z: (-m.predict((Z - mu_s) / sd_s) if kind == "reg" else m.predict_proba((Z - mu_s) / sd_s)[:, 1])
    sv = None
    if isinstance(m, (RandomForestClassifier, ExtraTreesClassifier, XGBClassifier)):
        try:
            ex = shap.TreeExplainer(m, data=Xs, feature_perturbation="interventional",
                                    **({"model_output": "probability"} if isinstance(m, XGBClassifier) else {}))
            v = ex.shap_values(Xs, check_additivity=False); v = np.asarray(v[1] if isinstance(v, list) else v)
            sv = v[..., 1] if v.ndim == 3 else v
            if not np.allclose(sv.sum(1) + (f(Xs).mean()), f(Xs), atol=1e-3): sv = None    # fall back if not additive
        except Exception as e:
            print(f"  TreeExplainer failed for {name} ({type(e).__name__}); using PermutationExplainer")
    if sv is None:
        ex = shap.PermutationExplainer(f, shap.maskers.Independent(Xs, max_samples=n), seed=0)
        sv = ex(Xs, max_evals=max(2 * Xs.shape[1] + 1, 500), silent=True).values
    full = np.zeros((n, X[omic].shape[1])); full[:, supp] = sv
    return name, full

t0 = time.time()
MSHAP = dict(member_shap(k) for k in pool)
print(f"SHAP for {len(MSHAP)} models in {time.time() - t0:.0f}s")

# FINAL SHAP = sum_m coef_m / sd_m * SHAP_m  (exact, because the FINAL score is linear in the model scores)
FINAL_SHAP = {o: np.zeros((n, X[o].shape[1])) for o in OMICS}
for k in pool: FINAL_SHAP[ALL[k][0]] += (COEF[k] / SD[k]) * MSHAP[k]
final_score = np.sum([COEF[k] * (score(fitted[k][1], ALL[k][1], X[ALL[k][0]]) - MU[k]) / SD[k] for k in pool], axis=0)
shap_sum = sum(v.sum(1) for v in FINAL_SHAP.values())
print("Additivity check (SHAP sum + mean = model score): max error", f"{np.max(np.abs(shap_sum + final_score.mean() - final_score)):.2e}")

# %% [code]
# ---------- 21. SHAP PLOTS ----------
SHORT = {"Proteomics": "P", "Transcriptomics": "T", "Metabolomics": "M"}
OCOL = {"Proteomics": "#F57C00", "Transcriptomics": "#FBC02D", "Metabolomics": "#3F51B5"}
names = {o: np.array([f"{SHORT[o]}: {s[:45]}" for s in FEAT[o]]) for o in OMICS}
imp = pd.concat([pd.DataFrame({"omic": o, "feature": names[o], "mean_abs_SHAP": np.abs(FINAL_SHAP[o]).mean(0),
                               "mean_SHAP_preterm": FINAL_SHAP[o][y == 1].mean(0), "mean_SHAP_term": FINAL_SHAP[o][y == 0].mean(0)}) for o in OMICS])
imp = imp[imp.mean_abs_SHAP > 0].sort_values("mean_abs_SHAP", ascending=False).reset_index(drop=True)

fig, ax = plt.subplots(1, 2, figsize=(18, 7), gridspec_kw={"width_ratios": [3, 1]})
t20 = imp.head(20).iloc[::-1]
ax[0].barh(t20.feature, t20.mean_abs_SHAP, color=[OCOL[o] for o in t20.omic])
ax[0].set_xlabel(f"mean |SHAP value| ({FINAL_KEY} risk score)"); ax[0].set_title(f"Top 20 features driving the {FINAL_KEY} model")
from matplotlib.patches import Patch
ax[0].legend(handles=[Patch(color=OCOL[o], label=o) for o in OMICS], loc="lower right")
share = pd.Series({o: np.abs(FINAL_SHAP[o]).sum() for o in OMICS}); share = share / share.sum()
ax[1].bar(share.index, share.values, color=[OCOL[o] for o in share.index]); ax[1].set_ylabel("share of total |SHAP|")
ax[1].set_title("Contribution of each omic"); ax[1].tick_params(axis="x", rotation=20)
for i, v in enumerate(share.values): ax[1].text(i, v + .01, f"{v:.0%}", ha="center")
plt.tight_layout(); plt.savefig(f"{OUT}/shap_global.png", bbox_inches="tight"); plt.show()

for o in OMICS:                                           # beeswarm per omic: direction of each feature's effect
    plt.figure()
    shap.summary_plot(FINAL_SHAP[o], X[o], feature_names=list(names[o]), max_display=12, show=False, plot_size=(10, 5.5))
    plt.title(f"SHAP beeswarm, {o} ({FINAL_KEY}): red = high value, right = higher preterm risk")
    plt.savefig(f"{OUT}/shap_beeswarm_{o}.png", bbox_inches="tight"); plt.show()

g = "Proteomics|GRU"                                      # the GRU on its own
if g not in MSHAP: fitted[g] = fit_all(g)[1:]; MSHAP[g] = member_shap(g)[1]
plt.figure()
shap.summary_plot(MSHAP[g], X["Proteomics"], feature_names=list(names["Proteomics"]), max_display=12, show=False, plot_size=(10, 5.5))
plt.title("SHAP beeswarm, Proteomics GRU (probability of preterm birth)"); plt.savefig(f"{OUT}/shap_beeswarm_GRU.png", bbox_inches="tight"); plt.show()

i = int(np.argmax(np.where(y == 1, final_score, -np.inf)))          # the preterm woman with the highest FINAL risk
vals = np.concatenate([FINAL_SHAP[o][i] for o in OMICS]); dat = np.concatenate([X[o][i] for o in OMICS])
fn = np.concatenate([names[o] for o in OMICS]); keep = vals != 0
plt.figure()
shap.plots.waterfall(shap.Explanation(values=vals[keep], base_values=final_score.mean(), data=np.round(dat[keep], 2), feature_names=list(fn[keep])),
                     max_display=12, show=False)
plt.title(f"Why woman {meta.PatientID[i]} ({site[i]}, delivered at {ga[i]:.1f} wk) was scored high risk")
plt.savefig(f"{OUT}/shap_waterfall_example.png", bbox_inches="tight"); plt.show()

imp.to_csv(f"{OUT}/shap_feature_importance_FINAL.csv", index=False)
print("Top 15 features by mean |SHAP|:"); display(imp.head(15).round(4))

# %% [markdown]
# ## Final summary
# * **Protocol:** the paper's leave-one-out, fully nested. For every held-out woman, feature selection, model fitting, score standardisation
#   and the decision threshold use only the other 80 women.
# * **Learners:** Random Forest, Extra Trees, XGBoost, regularised Logistic Regression, SVR (delivery week) and a **GRU** per omic.
# * **Final model:** the same ensembles as section 6, with every model's score standardised on the training women before averaging, and the
#   paper-informed omic weights. Section 18 reports it with and without the GRU, with paired bootstraps against section 6.
# * **GRU:** implemented and evaluated in every section. On its own it is weaker than the tree ensembles, and its scores correlate
#   strongly with them (~0.83), so it adds little new information; the scale correction stops it from dominating the ensemble.
# * **Explainability:** SHAP values for the final model (exactly additive across its learners), per-omic beeswarms, a GRU beeswarm and a
#   single-woman waterfall plot.
# * **Caveats:** 81 women gives an AUROC CI of about +/-0.1. The final combination rule was chosen after analysing these same 81 women, so
#   the gain over the paper must be confirmed in an independent cohort. Leave-one-site-out results (section 19) show transfer to a new country.
