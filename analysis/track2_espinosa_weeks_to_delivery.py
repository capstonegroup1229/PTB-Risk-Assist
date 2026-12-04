# %% [markdown]
# # Predicting time from blood draw to delivery from plasma multi-omics: improving on Espinosa et al. (Sci Adv 2023, PMC10208584)
# **Paper:** *Multiomic signals associated with maternal epidemiological factors contributing to preterm birth in low- and middle-income countries.*
# Multi-omics sub-cohort: 231 women from 5 sites (AMANHI Sylhet-Bangladesh, Karachi-Pakistan, Pemba-Tanzania; GAPPS Matlab-Bangladesh, Lusaka-Zambia),
# plasma **proteome** (1,196 Olink probes), untargeted **metabolome** (4,329) and targeted **lipidome** (632) = 6,157 features.
#
# **Published results (cross-validated XGBoost), Pearson r between predicted and true values:**
# | Task | Proteome | Metabolome | Lipidome | Integrated |
# |---|---|---|---|---|
# | Weeks from sampling to delivery | 0.63 | 0.57 | 0.37 | **0.65** (RMSE 3.7 wk, MAE 3.0 wk) |
# | Gestational age at sampling | - | - | - | **0.84** (RMSE 1.9 wk, MAE 1.4 wk) |
#
# **Our earlier notebook** (5 learners per omic + in-fold stacking) reached r 0.68, RMSE 3.44, MAE 2.75 for weeks-to-delivery. This version keeps
# every part of it and adds:
# 1. **A "gestational clock" layer.** Weeks-to-delivery is roughly (due date - gestational age now), and the omics predict gestational age at
#    sampling very accurately (r ~0.85). So, inside every training fold, the same five learners are also trained on gestational age at sampling
#    (an extra *training label*), and their predictions (sign-flipped) become extra inputs of the stacker. **Prediction uses omics only.**
# 2. **A multi-task GRU per omic.** Each woman's top-200 features are ordered by in-fold F-score and cut into 20 "feature tokens"; a small
#    bidirectional GRU reads them and predicts weeks-to-delivery and gestational age jointly (two heads, shared GRU).
# 3. **Explainable AI (SHAP)** for the final model, exactly additive across all of its learners.
#
# **Evaluation:** repeated 5-fold cross-validation, fully nested; feature screens, all models, the GRU and the stacking weights use only the
# training women of each fold. The earlier notebook's model is re-run on **the same folds**, so the comparison with it is paired.
# Settings were chosen in exploratory runs on these same 231 women (as in the original study), so modest optimism is possible.
# `feature_correlations.csv` was computed by the authors on ALL women, so it is used only for interpretation, never for modelling.
#
# **Kaggle input:** one dataset with `feature_table.csv`, `clinical_targets.csv`, `multiomics_feature_key.csv`, `feature_correlations.csv`.
# Runtime on a 4-CPU Kaggle kernel: roughly 20-35 minutes (the GRU is the slow part).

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
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge, ElasticNet, LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
try:
    from xgboost import XGBRegressor
except ImportError:
    os.system("pip install -q xgboost"); from xgboost import XGBRegressor
try:
    import torch
except ImportError:
    os.system("pip install -q torch"); import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, RegressorMixin
try: display
except NameError: display = print

sns.set_style("whitegrid"); plt.rcParams["figure.dpi"] = 110
N_REPEATS = 3          # repeats of nested 5-fold CV
RUN_SHAP = True
N_JOBS = -1
OUT = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
OMICS = ["Proteome", "Metabolome", "Lipidome"]
PAPER = {  # published Pearson r / RMSE / MAE (weeks)
    "SAMPLE_TO_BIRTH": {"Proteome": (0.63, np.nan, np.nan), "Metabolome": (0.57, np.nan, np.nan), "Lipidome": (0.37, np.nan, np.nan), "Integrated": (0.65, 3.7, 3.0)},
    "GA_AT_SAMPLE":    {"Integrated": (0.84, 1.9, 1.4)},
}
PAPER_SITE_R = {"AMANHIB": ("Sylhet, Bangladesh", 0.64), "AMANHIP": ("Karachi, Pakistan", 0.83), "AMANHIT": ("Pemba, Tanzania", 0.52),
                "GAPPSB": ("Matlab, Bangladesh", 0.41), "GAPPSZ": ("Lusaka, Zambia", 0.66)}

# %% [code]
# ---------- 1. LOAD + ALIGN ----------
def find(name):
    hits = glob.glob(f"/kaggle/input/**/*{name}", recursive=True)
    return hits[0] if hits else os.path.join(os.environ.get("DATA_DIR", "."), name)

key = pd.read_csv(find("multiomics_feature_key.csv"), encoding="utf-8-sig")
feat = pd.read_csv(find("feature_table.csv"))
clin = pd.read_csv(find("clinical_targets.csv"))
df = clin.merge(feat, on="ORIG_ID", how="inner", validate="1:1")
assert len(df) == len(clin) == len(feat), "IDs do not match between feature_table and clinical_targets"
assert set(key.Feature) <= set(feat.columns)

site = df.Site.values
TARGETS = {"SAMPLE_TO_BIRTH": df.SAMPLE_TO_BIRTH.values.astype(float), "GA_AT_SAMPLE": df.GA_AT_SAMPLE.values.astype(float)}
n = len(df)
print("Women:", n, "| features:", key.Dataset.value_counts().to_dict())
display(df.groupby("Site")[["GA_AT_SAMPLE", "SAMPLE_TO_BIRTH"]].agg(["count", "mean", "std"]).round(2))
ga_delivery = df.GA_AT_SAMPLE + df.SAMPLE_TO_BIRTH
print(f"Implied GA at delivery: median {ga_delivery.median():.1f} wk, preterm (<37 wk) {(ga_delivery < 37).mean():.1%}")

fig, ax = plt.subplots(1, 3, figsize=(17, 4))
sns.histplot(df.SAMPLE_TO_BIRTH, bins=25, ax=ax[0]); ax[0].set_title("Weeks from sampling to delivery (target)")
sns.histplot(df.GA_AT_SAMPLE, bins=25, ax=ax[1]); ax[1].set_title("Gestational age at sampling")
sns.boxplot(data=df, x="Site", y="SAMPLE_TO_BIRTH", ax=ax[2]); ax[2].set_title("Target by site")
plt.tight_layout(); plt.show()

# %% [code]
# ---------- 2. PREPROCESSING (no outcome used) ----------
X, FEATS = {}, {}
for o in OMICS:
    cols = key.Feature[key.Dataset == o].tolist()
    A = df[cols].astype(float)
    if o != "Proteome":                                   # raw intensities -> log2 with a small positive offset
        offset = A[A > 0].min().min()
        A = np.log2(A.clip(lower=0) + offset)
    A = A.loc[:, A.std() > 0]
    X[o], FEATS[o] = A.values, np.array(A.columns)
    print(f"{o}: {A.shape[1]} features, value range {A.values.min():.2f} to {A.values.max():.2f}")
NAME = dict(zip(key.Feature, key.Name))

# %% [code]
# ---------- 3. MODELS ----------
sel = lambda k: ("select", SelectKBest(f_regression, k=k))
def base_models():
    return {
        "Ridge":        Pipeline([("scale", StandardScaler()), sel(200), ("m", Ridge(alpha=300))]),
        "ElasticNet":   Pipeline([("scale", StandardScaler()), sel(500), ("m", ElasticNet(alpha=0.3, l1_ratio=0.5, max_iter=5000))]),
        "SVR":          Pipeline([("scale", StandardScaler()), sel(200), ("m", SVR(C=10, epsilon=0.5, gamma="scale"))]),
        "RandomForest": Pipeline([sel(200), ("m", RandomForestRegressor(400, max_features=0.3, min_samples_leaf=2, random_state=0, n_jobs=1))]),
        "XGBoost":      Pipeline([sel(200), ("m", XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.5,
                                                               reg_lambda=5, n_jobs=1, verbosity=0, random_state=0))]),
    }
MODEL_NAMES = list(base_models())

# ---- Multi-task GRU (PyTorch, scikit-learn style) ----
class _GRUNet(nn.Module):
    def __init__(self, n_tok, group, emb_dim, hidden, dropout, n_out):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_tok, group, emb_dim) * 0.3)    # token-specific embedding: feature values -> vector
        self.b = nn.Parameter(torch.zeros(n_tok, emb_dim))
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, n_out)
    def forward(self, x):                                                   # x: (women, n_tok, group)
        tok = torch.tanh(torch.einsum("nlg,lge->nle", x, self.w) + self.b)
        _, h = self.gru(tok)
        return self.head(self.drop(torch.cat([h[0], h[1]], 1)))

class MultiTaskGRU(BaseEstimator, RegressorMixin):
    """Bidirectional GRU over feature tokens. fit(X, Y): Y[:, 0] = main target (weeks to delivery), Y[:, 1] = auxiliary target
    (negative GA at sampling). Scaling, feature screen and token order are learned from the training women only. predict() returns the main head."""
    def __init__(self, k=200, n_tokens=20, emb_dim=8, hidden=16, dropout=0.3, epochs=150, lr=1e-2, weight_decay=1e-2, noise=0.15,
                 aux_weight=1.0, n_seeds=3, random_state=0):
        self.k = k; self.n_tokens = n_tokens; self.emb_dim = emb_dim; self.hidden = hidden; self.dropout = dropout; self.epochs = epochs
        self.lr = lr; self.weight_decay = weight_decay; self.noise = noise; self.aux_weight = aux_weight; self.n_seeds = n_seeds; self.random_state = random_state
    def _tok(self, Xa):
        Z = ((np.asarray(Xa, np.float32) - self.mx_) / self.sx_)[:, self.order_]
        k = Z.shape[1]; nt = min(self.n_tokens, k); g = int(np.ceil(k / nt))
        Z = np.pad(Z, ((0, 0), (0, nt * g - k)))
        return torch.tensor(Z.reshape(len(Z), nt, g))
    def fit(self, Xa, Y):
        torch.set_num_threads(1)                                            # joblib already runs folds in parallel
        Xa = np.asarray(Xa, np.float32); Y = np.asarray(Y, np.float64).reshape(len(Xa), -1)
        self.mx_, self.sx_ = Xa.mean(0), Xa.std(0) + 1e-8
        F = np.nan_to_num(f_regression((Xa - self.mx_) / self.sx_, Y[:, 0])[0])
        top = np.argsort(-F)[:self.k]
        self.order_ = top[np.argsort(F[top])]                               # selected features, weakest first, strongest last
        self.my_, self.sy_ = Y.mean(0), Y.std(0) + 1e-12
        Xt = self._tok(Xa); Yt = torch.tensor(((Y - self.my_) / self.sy_).astype(np.float32))
        wts = torch.tensor([1.0] + [self.aux_weight] * (Y.shape[1] - 1))
        self.nets_ = []
        for s in range(self.n_seeds):
            torch.manual_seed(self.random_state * 1000 + s)
            net = _GRUNet(Xt.shape[1], Xt.shape[2], self.emb_dim, self.hidden, self.dropout, Y.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay); net.train()
            for _ in range(self.epochs):                                    # full batch: ~185 women per fit
                opt.zero_grad()
                loss = (((net(Xt + self.noise * torch.randn_like(Xt)) - Yt) ** 2).mean(0) * wts).sum()
                loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            net.eval(); self.nets_.append(net)
        return self
    def predict(self, Xa):
        Xt = self._tok(Xa)
        with torch.no_grad():
            z = np.mean([net(Xt)[:, 0].numpy() for net in self.nets_], axis=0)
        return z * self.sy_[0] + self.my_[0]

_t0 = time.time(); _g = MultiTaskGRU().fit(X["Proteome"][:180], np.column_stack([TARGETS["SAMPLE_TO_BIRTH"][:180], -TARGETS["GA_AT_SAMPLE"][:180]]))
print(f"GRU smoke test OK | one fit {time.time() - _t0:.1f}s | weights per seed: {sum(p.numel() for p in _g.nets_[0].parameters())}")

# %% [code]
# ---------- 4. NESTED CROSS-VALIDATION ENGINE ----------
# Score names: "<omic>|<model>" (trained on the task target), "<omic>|CLOCK-<model>" (trained on GA at sampling, sign-flipped), "<omic>|GRU".
def run_fold(target, r, fi, tr, te, extras):
    """Fit everything on the training women of one outer fold; inner 5-fold out-of-fold predictions (training women) feed the stacker."""
    yv = TARGETS[target]; ga_s = TARGETS["GA_AT_SAMPLE"]
    inner = list(KFold(5, shuffle=True, random_state=100 * r + fi).split(tr))
    jobs = [(o, m, pipe, yv, 1.0) for o in OMICS for m, pipe in base_models().items()]
    if extras:
        jobs += [(o, f"CLOCK-{m}", pipe, ga_s, -1.0) for o in OMICS for m, pipe in base_models().items()]
    p_in, p_te = {}, {}
    for o, m, pipe, t, sign in jobs:
        oof = np.zeros(len(tr))
        for a, b in inner:
            oof[b] = sign * clone(pipe).fit(X[o][tr[a]], t[tr[a]]).predict(X[o][tr[b]])
        p_in[f"{o}|{m}"] = oof
        p_te[f"{o}|{m}"] = sign * clone(pipe).fit(X[o][tr], t[tr]).predict(X[o][te])
    if extras:
        Y2 = np.column_stack([yv, -ga_s])
        for o in OMICS:
            oof = np.zeros(len(tr))
            for a, b in inner:
                oof[b] = MultiTaskGRU().fit(X[o][tr[a]], Y2[tr[a]]).predict(X[o][tr[b]])
            p_in[f"{o}|GRU"] = oof
            p_te[f"{o}|GRU"] = MultiTaskGRU().fit(X[o][tr], Y2[tr]).predict(X[o][te])
    return {"r": r, "tr": tr, "te": te, "in": p_in, "te_p": p_te}

def nested(target, extras):
    jobs = [(target, r, fi, tr, te, extras) for r in range(N_REPEATS) for fi, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=r).split(np.zeros(n)))]
    t0 = time.time(); folds = Parallel(n_jobs=N_JOBS)(delayed(run_fold)(*j) for j in jobs)
    print(f"{target}: {len(folds)} outer folds in {time.time() - t0:.0f}s"); return folds

# Stacker inputs ("columns"): omic ensembles (mean of 5 learners), clock ensembles (mean of 5 sign-flipped GA learners), GRUs
COLS = {**{f"ENSEMBLE {o}": [f"{o}|{m}" for m in MODEL_NAMES] for o in OMICS},
        **{f"CLOCK {o}": [f"{o}|CLOCK-{m}" for m in MODEL_NAMES] for o in OMICS},
        **{f"GRU {o}": [f"{o}|GRU"] for o in OMICS}}
VARIANTS = {
    "EARLIER NOTEBOOK (stack of 3 omic ensembles)": [f"ENSEMBLE {o}" for o in OMICS],
    "FINAL (ensembles + gestational clock)":         [f"ENSEMBLE {o}" for o in OMICS] + [f"CLOCK {o}" for o in OMICS],
    "FINAL + GRU (all omics)":                       [f"ENSEMBLE {o}" for o in OMICS] + [f"CLOCK {o}" for o in OMICS] + [f"GRU {o}" for o in OMICS],
    "FINAL + GRU (Proteome)":                        [f"ENSEMBLE {o}" for o in OMICS] + [f"CLOCK {o}" for o in OMICS] + ["GRU Proteome"],
}
PER_OMIC = {f"OMIC FINAL {o}": [f"ENSEMBLE {o}", f"CLOCK {o}", f"GRU {o}"] for o in OMICS}     # one stack per omic (layer-level comparison)
FINAL_KEY = "FINAL + GRU (Proteome)"       # headline model, explained with SHAP in section 10 (all variants are printed in section 6)

def col(d, c): return np.mean([d[k] for k in COLS[c]], axis=0)

def stack_fit(f, target, cols):
    """Non-negative linear stacker fitted on the training women's inner out-of-fold predictions only."""
    yv = TARGETS[target]
    A = np.column_stack([col(f["in"], c) for c in cols]); B = np.column_stack([col(f["te_p"], c) for c in cols])
    st = LinearRegression(positive=True).fit(A, yv[f["tr"]])
    return st.predict(B), np.r_[st.intercept_, st.coef_]

def metrics(yt, p):
    return {"Pearson r": stats.pearsonr(yt, p)[0], "Spearman rho": stats.spearmanr(yt, p)[0],
            "RMSE": float(np.sqrt(np.mean((yt - p) ** 2))), "MAE": float(np.mean(np.abs(yt - p)))}

def predictions(folds, target, extras):
    """Out-of-fold predictions per repeat for every model, omic ensemble, GRU and stacked model."""
    preds = {r: {} for r in range(N_REPEATS)}; weights = {}
    variants = {**VARIANTS, **PER_OMIC} if extras else {"EARLIER NOTEBOOK (stack of 3 omic ensembles)": VARIANTS["EARLIER NOTEBOOK (stack of 3 omic ensembles)"]}
    for f in folds:
        P = preds[f["r"]]; te = f["te"]
        def put(k, v): P.setdefault(k, np.zeros(n))[te] = v
        for k, v in f["te_p"].items():
            if "|CLOCK-" not in k: put(k, v)
        for o in OMICS:
            put(f"ENSEMBLE {o}", col(f["te_p"], f"ENSEMBLE {o}"))
            if extras: put(f"CLOCK {o} (calibrated)", stack_fit(f, target, [f"CLOCK {o}"])[0])
        for v, cols in variants.items():
            p, w = stack_fit(f, target, cols); put(v, p); weights.setdefault(v, []).append(w)
    return preds, {v: pd.DataFrame(w, columns=["intercept"] + variants[v]).mean() for v, w in weights.items()}

def table(preds, target):
    yv = TARGETS[target]; keys = list(preds[0])
    rows = {k: pd.DataFrame([metrics(yv, preds[r][k]) for r in range(N_REPEATS)]).mean() for k in keys}
    t = pd.DataFrame(rows).T
    t["r_sd_over_repeats"] = [np.std([stats.pearsonr(yv, preds[r][k])[0] for r in range(N_REPEATS)]) for k in keys]
    return t.sort_values("Pearson r", ascending=False)

def boot_ci_r(yt, p, B=2000, seed=0):
    rng = np.random.default_rng(seed); a = [stats.pearsonr(yt[i], p[i])[0] for i in (rng.integers(0, n, n) for _ in range(B))]
    return np.percentile(a, [2.5, 97.5])

def avg_pred(preds, k): return np.mean([preds[r][k] for r in range(N_REPEATS)], axis=0)

# %% [code]
# ---------- 5. MAIN TASK: WEEKS FROM SAMPLING TO DELIVERY ----------
T = "SAMPLE_TO_BIRTH"; y = TARGETS[T]
folds_ttd = nested(T, extras=True)
pred_ttd, w_ttd = predictions(folds_ttd, T, extras=True)
res_ttd = table(pred_ttd, T)
print(f"All models (nested repeated 5-fold CV, mean of {N_REPEATS} repeats). Predicting the mean gives RMSE {y.std():.2f} weeks.")
display(res_ttd.round(3))
print("Mean stacker weights (positive = used; ENSEMBLE/GRU predict weeks to delivery, CLOCK = minus predicted GA at sampling):")
display(pd.DataFrame(w_ttd).T.round(3))

# %% [code]
# ---------- 6. COMPARISON WITH THE PAPER AND WITH THE EARLIER NOTEBOOK ----------
EARLIER = "EARLIER NOTEBOOK (stack of 3 omic ensembles)"
rows = []
for layer_name, (pr, prmse, pmae) in PAPER[T].items():
    k_old = EARLIER if layer_name == "Integrated" else f"ENSEMBLE {layer_name}"
    k_new = FINAL_KEY if layer_name == "Integrated" else f"OMIC FINAL {layer_name}"
    lo, hi = boot_ci_r(y, avg_pred(pred_ttd, k_new))
    rows.append({"Layer": layer_name, "Paper r": pr, "Earlier notebook r": res_ttd.loc[k_old, "Pearson r"], "NEW r": res_ttd.loc[k_new, "Pearson r"],
                 "NEW r 95% CI": f"{lo:.2f}-{hi:.2f}", "GRU alone r": res_ttd.loc[f"{layer_name}|GRU", "Pearson r"] if layer_name != "Integrated" else np.nan,
                 "Paper RMSE": prmse, "Earlier RMSE": res_ttd.loc[k_old, "RMSE"], "NEW RMSE": res_ttd.loc[k_new, "RMSE"],
                 "Paper MAE": pmae, "Earlier MAE": res_ttd.loc[k_old, "MAE"], "NEW MAE": res_ttd.loc[k_new, "MAE"]})
cmp_ttd = pd.DataFrame(rows).set_index("Layer")
print(f"Weeks from sampling to delivery. NEW = '{FINAL_KEY}' (integrated) and per-omic stacks of ensemble + clock + GRU:")
display(cmp_ttd.round(3))

def paired(a_key, b_key, B=2000, seed=1):
    """Paired bootstrap of (a - b) for r, RMSE and MAE on the repeat-averaged out-of-fold predictions."""
    a, b = avg_pred(pred_ttd, a_key), avg_pred(pred_ttd, b_key); rng = np.random.default_rng(seed); d = []
    for _ in range(B):
        i = rng.integers(0, n, n); ma, mb = metrics(y[i], a[i]), metrics(y[i], b[i])
        d.append([ma["Pearson r"] - mb["Pearson r"], ma["RMSE"] - mb["RMSE"], ma["MAE"] - mb["MAE"]])
    d = np.array(d)
    return {"r gain": d[:, 0].mean(), "r gain 95% CI": f"{np.percentile(d[:, 0], 2.5):+.3f} to {np.percentile(d[:, 0], 97.5):+.3f}",
            "share r improved": (d[:, 0] > 0).mean(), "RMSE change": d[:, 1].mean(), "MAE change": d[:, 2].mean()}
rows = []
for v in VARIANTS:
    r_ = res_ttd.loc[v]
    rows.append({"Integrated model": v, "Pearson r": r_["Pearson r"], "RMSE": r_.RMSE, "MAE": r_.MAE,
                 "Repeats with higher r than earlier": int(sum(stats.pearsonr(y, pred_ttd[r][v])[0] > stats.pearsonr(y, pred_ttd[r][EARLIER])[0] for r in range(N_REPEATS))),
                 **(paired(v, EARLIER) if v != EARLIER else {})})
summary_int = pd.DataFrame(rows).set_index("Integrated model")
print(f"Integrated models vs the paper (r 0.65, RMSE 3.7, MAE 3.0) and vs the earlier notebook on the same folds (paired bootstrap):")
display(summary_int.round(3))

avg_int = avg_pred(pred_ttd, FINAL_KEY)
site_rows = []
for s, (place, pr) in PAPER_SITE_R.items():
    i = site == s
    site_rows.append({"Site": s, "Place": place, "n": int(i.sum()), "Paper r": pr, "Earlier r": stats.pearsonr(y[i], avg_pred(pred_ttd, EARLIER)[i])[0],
                      "NEW r": stats.pearsonr(y[i], avg_int[i])[0], "NEW MAE": np.mean(np.abs(y[i] - avg_int[i]))})
site_tab = pd.DataFrame(site_rows).set_index("Site")
print("By site (integrated model, out-of-fold predictions):"); display(site_tab.round(3))

fig, ax = plt.subplots(1, 3, figsize=(21, 5.4))
sns.scatterplot(x=y, y=avg_int, hue=site, ax=ax[0], s=35)
lim = [min(y.min(), avg_int.min()) - 1, max(y.max(), avg_int.max()) + 1]
ax[0].plot(lim, lim, "k--", lw=.8); ax[0].set_xlabel("True weeks to delivery"); ax[0].set_ylabel("Predicted (out-of-fold)")
ax[0].set_title(f"{FINAL_KEY}: r = {res_ttd.loc[FINAL_KEY, 'Pearson r']:.3f}")
b = cmp_ttd[["Paper r", "Earlier notebook r", "NEW r"]].reset_index().melt("Layer", var_name="", value_name="Pearson r")
sns.barplot(data=b, x="Layer", y="Pearson r", hue="", ax=ax[1], palette=["#9e9e9e", "#90CAF9", "#1E88E5"])
for c in ax[1].containers: ax[1].bar_label(c, fmt="%.3f", fontsize=7)
ax[1].set_ylim(0, 1); ax[1].set_title("Weeks to delivery: paper vs earlier vs new (Pearson r)"); ax[1].legend(fontsize=8)
e = pd.DataFrame({"": ["Paper", "Earlier notebook", "NEW"], "RMSE": [3.7, res_ttd.loc[EARLIER, "RMSE"], res_ttd.loc[FINAL_KEY, "RMSE"]],
                  "MAE": [3.0, res_ttd.loc[EARLIER, "MAE"], res_ttd.loc[FINAL_KEY, "MAE"]]}).melt("", var_name="metric", value_name="weeks")
sns.barplot(data=e, x="metric", y="weeks", hue="", ax=ax[2], palette=["#9e9e9e", "#90CAF9", "#1E88E5"])
for c in ax[2].containers: ax[2].bar_label(c, fmt="%.3f", fontsize=8)
ax[2].set_ylim(2, 4); ax[2].set_title("Integrated error, weeks (lower is better)")
plt.tight_layout(); plt.savefig(f"{OUT}/comparison_time_to_delivery.png", bbox_inches="tight"); plt.show()

# %% [code]
# ---------- 7. SECOND TASK: GESTATIONAL AGE AT SAMPLING (same engine as the earlier notebook) ----------
T2 = "GA_AT_SAMPLE"
folds_ga = nested(T2, extras=False)
pred_ga, w_ga = predictions(folds_ga, T2, extras=False)
res_ga = table(pred_ga, T2)
print(f"GA at sampling. Predicting the mean gives RMSE {TARGETS[T2].std():.2f} weeks.")
display(res_ga.round(3))
r_ = res_ga.loc[EARLIER]; lo, hi = boot_ci_r(TARGETS[T2], avg_pred(pred_ga, EARLIER))
cmp_ga = pd.DataFrame([{"Layer": "Integrated", "Paper r": 0.84, "Our r": r_["Pearson r"], "Our r 95% CI": f"{lo:.2f}-{hi:.2f}",
                        "Paper RMSE": 1.9, "Our RMSE": r_.RMSE, "Paper MAE": 1.4, "Our MAE": r_.MAE}]).set_index("Layer")
print("GA at sampling - published vs ours:"); display(cmp_ga.round(3))

# %% [markdown]
# ## 8. Supplementary: GA at sampling as an *input* (not part of the comparison)
# Using the true gestational age at sampling as an input feature is clinically legitimate, but the paper's comparison is omics-only, so this
# is reported separately. (The main model above only uses GA at sampling as a training label for the clock layer.)

# %% [code]
yv = TARGETS["SAMPLE_TO_BIRTH"]; gs = TARGETS["GA_AT_SAMPLE"]
ga_only, omics_ga = {r: np.zeros(n) for r in range(N_REPEATS)}, {r: np.zeros(n) for r in range(N_REPEATS)}
for f in folds_ttd:
    ga_only[f["r"]][f["te"]] = LinearRegression().fit(gs[f["tr"]].reshape(-1, 1), yv[f["tr"]]).predict(gs[f["te"]].reshape(-1, 1))
    A = np.column_stack([col(f["in"], c) for c in VARIANTS[FINAL_KEY]] + [gs[f["tr"]]])
    B = np.column_stack([col(f["te_p"], c) for c in VARIANTS[FINAL_KEY]] + [gs[f["te"]]])
    omics_ga[f["r"]][f["te"]] = LinearRegression().fit(A, yv[f["tr"]]).predict(B)
supp = pd.DataFrame({
    f"Omics only ({FINAL_KEY})": pd.DataFrame([metrics(yv, pred_ttd[r][FINAL_KEY]) for r in range(N_REPEATS)]).mean(),
    "True GA at sampling only": pd.DataFrame([metrics(yv, ga_only[r]) for r in range(N_REPEATS)]).mean(),
    "Omics + true GA at sampling": pd.DataFrame([metrics(yv, omics_ga[r]) for r in range(N_REPEATS)]).mean()}).T
display(supp.round(3))

# %% [code]
# ---------- 9. WHICH FEATURES DRIVE THE PREDICTION? (univariate view) ----------
corr = pd.read_csv(find("feature_correlations.csv"))    # authors' univariate correlations on ALL women (interpretation only)
for o in OMICS:
    freq = pd.Series(0.0, index=FEATS[o])
    for f in folds_ttd:
        s = SelectKBest(f_regression, k=200).fit(X[o][f["tr"]], yv[f["tr"]]).get_support()
        freq[FEATS[o][s]] += 1
    freq /= len(folds_ttd)
    t = corr[(corr.Outcome == "SAMPLE_TO_BIRTH") & corr.Feature.isin(FEATS[o])].set_index("Feature")[["rho", "pVal"]]
    t = t.rename(columns={"pVal": "-log10 p (paper)"})
    t["selected in % of folds"] = 100 * freq.reindex(t.index).values
    t.insert(0, "Name", [NAME.get(i, i) for i in t.index])
    t = t.reindex(t.rho.abs().sort_values(ascending=False).index)
    print(f"\n{o}: top features for weeks-to-delivery")
    display(t.head(10).round(3))
    t.head(50).to_csv(f"{OUT}/top_features_{o}.csv")

# %% [markdown]
# ## 10. Explainable AI with SHAP
# The headline model (`FINAL_KEY`) is refit on all 231 women: every learner (task, clock and GRU) is refit on all women, and the stacker weights
# are learned from 5-fold out-of-fold predictions on all women. It is then explained with SHAP:
# * Ridge / ElasticNet: `LinearExplainer` (exact). Random Forest / XGBoost: `TreeExplainer` (interventional). SVR and GRU: `PermutationExplainer`.
#   If a tree explanation is not additive, it falls back to `PermutationExplainer`.
# * All explainers share one background set of 25 women, so their values are on a common footing.
# * The final prediction is intercept + sum of (stacker weight x mean of the learners in each column), so the SHAP value of a feature in the final
#   model is the same weighted sum of its SHAP values in each learner (clock learners enter with a minus sign). The notebook checks additivity.
# * The performance numbers above come from nested CV, not from this all-women fit.
#
# SHAP explains what the fitted model relies on; it does not show that a feature causes earlier delivery.

# %% [code]
# ---------- 10. REFIT FINAL MODEL ON ALL WOMEN + SHAP VALUES ----------
if RUN_SHAP:
    try:
        import shap
    except ImportError:
        os.system("pip install -q shap"); import shap

    yv, gs = TARGETS["SAMPLE_TO_BIRTH"], TARGETS["GA_AT_SAMPLE"]; Y2 = np.column_stack([yv, -gs])
    fcols = VARIANTS[FINAL_KEY]
    members = sorted({m for c in fcols for m in COLS[c]})
    def make(name):
        o, m = name.split("|")
        if m == "GRU": return o, "gru", MultiTaskGRU(), Y2, 1.0
        if m.startswith("CLOCK-"): return o, "pipe", base_models()[m[6:]], gs, -1.0
        return o, "pipe", base_models()[m], yv, 1.0
    def fit_member(name):
        o, kind, est, t, sign = make(name)
        oof = np.zeros(n)
        for a, b in KFold(5, shuffle=True, random_state=0).split(np.zeros(n)):
            oof[b] = sign * clone(est).fit(X[o][a], t[a]).predict(X[o][b])
        return name, oof, clone(est).fit(X[o], t)
    t0 = time.time()
    FIT = {nm: (oof, mdl) for nm, oof, mdl in Parallel(n_jobs=N_JOBS)(delayed(fit_member)(nm) for nm in members)}
    print(f"{len(members)} learners refit on all {n} women in {time.time() - t0:.0f}s")
    A = np.column_stack([np.mean([FIT[m][0] for m in COLS[c]], axis=0) for c in fcols])
    STK = LinearRegression(positive=True).fit(A, yv)
    W = pd.Series(STK.coef_, index=fcols)
    print("Stacker (all women): intercept", round(STK.intercept_, 3)); display(W.round(3).to_frame("weight"))

    def member_out(name, Xo):
        o, kind, _, _, sign = make(name); return sign * FIT[name][1].predict(Xo)
    final_score = STK.intercept_ + sum(W[c] * np.mean([member_out(m, X[m.split("|")[0]]) for m in COLS[c]], axis=0) for c in fcols)

    BG = np.random.default_rng(0).choice(n, 25, replace=False)          # common SHAP background
    def member_shap(name):
        """SHAP values (n x all features of the omic) of one learner, in its own output units (sign applied for clock learners)."""
        o, kind, _, _, sign = make(name); est = FIT[name][1]; p_all = X[o].shape[1]
        if kind == "gru":
            idx = est.order_
            def f(Z):
                full = np.repeat(X[o][BG].mean(0, keepdims=True), len(Z), axis=0); full[:, idx] = Z; return est.predict(full)
            Xs = X[o][:, idx]
            sv = shap.PermutationExplainer(f, shap.maskers.Independent(Xs[BG], max_samples=len(BG)), seed=0)(Xs, max_evals=2 * len(idx) + 1, silent=True).values
        else:
            supp = est.named_steps["select"].get_support(); idx = np.where(supp)[0]; Xs = X[o][:, idx]; m = est.named_steps["m"]
            if "scale" in est.named_steps:
                sc = est.named_steps["scale"]; mu_s, sd_s = sc.mean_[supp], sc.scale_[supp]
            else:
                mu_s, sd_s = np.zeros(len(idx)), np.ones(len(idx))
            f = lambda Z: m.predict((Z - mu_s) / sd_s)
            sv = None
            if isinstance(m, (Ridge, ElasticNet)):
                sv = shap.LinearExplainer(m, shap.maskers.Independent((Xs[BG] - mu_s) / sd_s, max_samples=len(BG))).shap_values((Xs - mu_s) / sd_s)
            elif isinstance(m, (RandomForestRegressor, XGBRegressor)):
                try:
                    v = np.asarray(shap.TreeExplainer(m, data=Xs[BG], feature_perturbation="interventional").shap_values(Xs, check_additivity=False))
                    if np.allclose(v.sum(1) + f(Xs[BG]).mean(), f(Xs), atol=1e-3): sv = v
                except Exception as e:
                    print(f"  TreeExplainer failed for {name} ({type(e).__name__}); using PermutationExplainer")
            if sv is None:
                sv = shap.PermutationExplainer(f, shap.maskers.Independent(Xs[BG], max_samples=len(BG)), seed=0)(Xs, max_evals=2 * len(idx) + 1, silent=True).values
        full = np.zeros((n, p_all)); full[:, idx] = sign * np.asarray(sv)
        return name, full

    t0 = time.time()
    MSHAP = dict(Parallel(n_jobs=N_JOBS)(delayed(member_shap)(m) for m in members))
    print(f"SHAP for {len(MSHAP)} learners in {time.time() - t0:.0f}s")
    FINAL_SHAP = {o: np.zeros((n, X[o].shape[1])) for o in OMICS}
    TYPE_SHAP = {"ENSEMBLE (direct learners)": 0.0, "CLOCK (gestational-age learners)": 0.0, "GRU": 0.0}
    for c in fcols:
        for m in COLS[c]:
            contrib = W[c] / len(COLS[c]) * MSHAP[m]; FINAL_SHAP[m.split("|")[0]] += contrib
            TYPE_SHAP["CLOCK (gestational-age learners)" if c.startswith("CLOCK") else "GRU" if c.startswith("GRU") else "ENSEMBLE (direct learners)"] += np.abs(contrib).sum()
    base_value = STK.intercept_ + sum(W[c] * np.mean([member_out(m, X[m.split("|")[0]][BG]) for m in COLS[c]], axis=0).mean() for c in fcols)
    shap_sum = sum(v.sum(1) for v in FINAL_SHAP.values())
    print("Additivity check (base value + SHAP sum = model prediction): max error", f"{np.max(np.abs(base_value + shap_sum - final_score)):.2e} weeks")

# %% [code]
# ---------- 11. SHAP PLOTS ----------
if RUN_SHAP:
    SHORT = {"Proteome": "P", "Metabolome": "M", "Lipidome": "L"}
    OCOL = {"Proteome": "#F57C00", "Metabolome": "#3F51B5", "Lipidome": "#43A047"}
    fname = {o: np.array([f"{SHORT[o]}: {str(NAME.get(c, c))[:40]}" for c in FEATS[o]]) for o in OMICS}
    imp = pd.concat([pd.DataFrame({"omic": o, "feature": fname[o], "id": FEATS[o], "mean_abs_SHAP": np.abs(FINAL_SHAP[o]).mean(0),
                                   "corr(value, SHAP)": [np.corrcoef(X[o][:, j], FINAL_SHAP[o][:, j])[0, 1] if FINAL_SHAP[o][:, j].std() > 0 else np.nan
                                                         for j in range(X[o].shape[1])]}) for o in OMICS])
    imp = imp[imp.mean_abs_SHAP > 0].sort_values("mean_abs_SHAP", ascending=False).reset_index(drop=True)
    imp["effect"] = np.where(imp["corr(value, SHAP)"] > 0, "higher level -> LONGER to delivery", "higher level -> SHORTER to delivery")

    from matplotlib.patches import Patch
    fig, ax = plt.subplots(1, 3, figsize=(22, 7), gridspec_kw={"width_ratios": [3, 1, 1]})
    t20 = imp.head(20).iloc[::-1]
    ax[0].barh(t20.feature, t20.mean_abs_SHAP, color=[OCOL[o] for o in t20.omic])
    ax[0].set_xlabel("mean |SHAP value| (weeks)"); ax[0].set_title(f"Top 20 features driving '{FINAL_KEY}'")
    ax[0].legend(handles=[Patch(color=OCOL[o], label=o) for o in OMICS], loc="lower right")
    share = pd.Series({o: np.abs(FINAL_SHAP[o]).sum() for o in OMICS}); share /= share.sum()
    ax[1].bar(share.index, share.values, color=[OCOL[o] for o in share.index]); ax[1].set_title("Share of |SHAP| by omic"); ax[1].tick_params(axis="x", rotation=20)
    for i, v in enumerate(share.values): ax[1].text(i, v + .01, f"{v:.0%}", ha="center")
    ts = pd.Series(TYPE_SHAP); ts /= ts.sum()
    ax[2].bar(["direct", "clock", "GRU"], ts.values, color=["#90CAF9", "#FFB74D", "#CE93D8"]); ax[2].set_title("Share of |SHAP| by learner type")
    for i, v in enumerate(ts.values): ax[2].text(i, v + .01, f"{v:.0%}", ha="center")
    plt.tight_layout(); plt.savefig(f"{OUT}/shap_global.png", bbox_inches="tight"); plt.show()

    for o in OMICS:                                           # beeswarm per omic: direction of each feature's effect
        plt.figure()
        shap.summary_plot(FINAL_SHAP[o], X[o], feature_names=list(fname[o]), max_display=12, show=False, plot_size=(10, 5.5))
        plt.title(f"SHAP beeswarm, {o}: red = high level; right = LONGER until delivery")
        plt.savefig(f"{OUT}/shap_beeswarm_{o}.png", bbox_inches="tight"); plt.show()

    g = "Proteome|GRU"                                        # the GRU on its own
    if g in MSHAP:
        plt.figure()
        shap.summary_plot(MSHAP[g], X["Proteome"], feature_names=list(fname["Proteome"]), max_display=12, show=False, plot_size=(10, 5.5))
        plt.title("SHAP beeswarm, Proteome multi-task GRU (weeks to delivery)"); plt.savefig(f"{OUT}/shap_beeswarm_GRU.png", bbox_inches="tight"); plt.show()

    i = int(np.argmin(final_score))                           # the woman predicted to deliver soonest after her blood draw
    vals = np.concatenate([FINAL_SHAP[o][i] for o in OMICS]); dat = np.concatenate([X[o][i] for o in OMICS])
    fn = np.concatenate([fname[o] for o in OMICS]); keep = vals != 0
    plt.figure()
    shap.plots.waterfall(shap.Explanation(values=vals[keep], base_values=base_value, data=np.round(dat[keep], 2), feature_names=list(fn[keep])),
                         max_display=12, show=False)
    plt.title(f"Woman {df.ORIG_ID[i]} ({site[i]}): predicted {final_score[i]:.1f} wk to delivery, actual {yv[i]:.1f} wk")
    plt.savefig(f"{OUT}/shap_waterfall_example.png", bbox_inches="tight"); plt.show()

    imp.to_csv(f"{OUT}/shap_feature_importance_FINAL.csv", index=False)
    print("Top 15 features by mean |SHAP| (weeks):"); display(imp.head(15).drop(columns="id").round(4))

# %% [code]
# ---------- 12. SAVE ----------
res_ttd.round(4).to_csv(f"{OUT}/results_time_to_delivery_all_models.csv")
res_ga.round(4).to_csv(f"{OUT}/results_ga_at_sampling_all_models.csv")
cmp_ttd.round(4).to_csv(f"{OUT}/comparison_vs_paper_time_to_delivery.csv")
summary_int.round(4).to_csv(f"{OUT}/integrated_models_vs_earlier.csv")
cmp_ga.round(4).to_csv(f"{OUT}/comparison_vs_paper_ga_at_sampling.csv")
site_tab.round(4).to_csv(f"{OUT}/by_site.csv")
pd.DataFrame({"ORIG_ID": df.ORIG_ID, "Site": site, "SAMPLE_TO_BIRTH": yv, "GA_AT_SAMPLE": gs,
              **{f"pred | {v}": avg_pred(pred_ttd, v) for v in VARIANTS},
              "pred_GA_AT_SAMPLE": avg_pred(pred_ga, EARLIER)}).to_csv(f"{OUT}/oof_predictions.csv", index=False)
print("Saved:", sorted(f for f in os.listdir(OUT) if f.endswith((".csv", ".png"))))

# %% [markdown]
# ## Summary for the report
# * Same 231-woman multi-omics data and the paper's metrics (Pearson r, RMSE, MAE), nested repeated 5-fold CV. The earlier notebook's model is
#   re-run on identical folds, so "Earlier vs NEW" is a paired comparison.
# * **What improved the result:** the gestational-clock layer (learners trained on GA at sampling, used as stacker inputs). It lets the model use
#   the very strong omics -> gestational-age signal. GA at sampling is used only as a training label; predictions use omics only.
# * **GRU:** a multi-task bidirectional GRU per omic (weeks-to-delivery + GA heads) is evaluated on its own and inside the stack. Alone it is
#   weaker than the tree/linear ensembles, and its predictions are highly correlated with them, so its added value is small; the stacker decides
#   how much to use it. All four integrated variants are printed so the GRU's contribution can be judged directly. The headline model adds the
#   GRU where it is strongest (Proteome), as in the first study's notebook; this choice was made after comparing the variants on these same women.
# * **Size of the gain:** a few thousandths to ~0.01 in r over the earlier notebook. The paired-bootstrap CI shows whether it is consistent;
#   with n = 231 it should be described as a modest, consistent improvement, not a large one.
# * **SHAP:** exact additive explanations of the final model, per-omic beeswarms, a GRU beeswarm, learner-type shares and a single-woman waterfall.
# * The paper's N for weeks-to-delivery is 226; this file has 231 women, so numbers are close to, not exactly, like-for-like.
