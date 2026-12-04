# %% [markdown]
# # Predicting spontaneous preterm delivery from maternal plasma proteomics (Detroit cohort, GEO GSE150167)
# **Paper:** Tarca AL et al., *Crowdsourcing assessment of maternal blood multi-omics for predicting gestational age and preterm birth*,
# Cell Reports Medicine 2021 (DREAM Preterm Birth Prediction Challenge, sub-challenge 2, proteomics scenario "DP2").
#
# **Data:** 105 women, each sampled twice while asymptomatic (17-23 and 27-33 weeks): 39 term controls, 62 spontaneous preterm deliveries
# with intact membranes (sPTD) and 4 PPROM; 1,125 SomaLogic plasma proteins (log2).
#
# **Published benchmark (winning DREAM team "Team 1"):** standardise -> random forest (100 trees) -> keep the 50 most important proteins ->
# refit a random forest on them. Evaluated on 10 random 50/50 train/test splits of the women, predictions pooled over the 10 test sets:
# * sPTD vs control, profile at 27-33 weeks: **AUROC 0.76 [0.72-0.80]**
# * sPTD vs control, profile at 17-22 weeks: **AUROC 0.62 [0.58-0.67]**
# * Other teams: Team 2 = Gaussian process regression on 50 abundant proteins x 2 time points; Team 3 = t-test top 50 + SVM.
# * Challenge rule kept here: at most **50 proteins** per model.
#
# **Our earlier notebook** (stable top-50 + average probability of Random Forest and Extra Trees) reached AUROC 0.780 / 0.631 / 0.790.
#
# **What this version changes (same 50-protein limit, same split protocol):**
# 1. **More stable protein selection** (kept): importance averaged over a 1,000-tree Random Forest and a 1,000-tree Extra Trees.
# 2. **Scale-corrected ensemble (new):** Random Forest and Extra Trees output probabilities on different scales (Extra Trees' are much flatter),
#    so a plain average lets one model dominate. Each model's score is now standardised with the mean/SD of its own out-of-fold scores
#    **on the training women** (RF: out-of-bag; others: inner 5-fold CV) before averaging. Same idea as the first study's final notebook.
# 3. **GRU (new):** a small bidirectional GRU reads each woman's 50 selected proteins as a sequence of 10 "feature tokens" (ordered by in-fold
#    F-score). It is reported on its own and as a third member of the scale-corrected ensemble ("FINAL + GRU"). In our full run it did not
#    improve on the earlier notebook, so the headline model is the scale-corrected RF + Extra Trees ensemble; set `FINAL_KEY = FINAL_GRU` to switch.
#    A longitudinal GRU over the two blood draws was also tried in exploratory runs and was clearly weaker (AUROC ~0.66), so it is not used.
# 4. **SHAP explainability (section 7b)** for the headline model, exactly additive across its learners.
# 5. Team 1's method and our earlier notebook's model are re-run on **exactly the same splits**, so all comparisons are paired.
#
# Accuracy, sensitivity, specificity and AUPRC use a threshold learned only from training women. The model settings were chosen in
# exploratory runs on these data (as in the challenge's own post-hoc analyses), so modest optimism is possible.
#
# **Kaggle input:** `GSE150167_proteomics.csv` (series matrix reshaped: one row per sample) and `GPL28509_annotation.csv` (protein ID -> gene).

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

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, confusion_matrix
try:
    from xgboost import XGBClassifier
except ImportError:
    os.system("pip install -q xgboost"); from xgboost import XGBClassifier
try:
    import torch
except ImportError:
    os.system("pip install -q torch"); import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_selection import f_classif
try: display
except NameError: display = print

sns.set_style("whitegrid"); plt.rcParams["figure.dpi"] = 110
N_JOBS = -1
N_PROTOCOL_REPS = 10     # each rep = the paper's protocol (10 stratified 50/50 splits, pooled); 10 reps = 100 splits
K = 50                   # DREAM challenge limit: max 50 proteins per model
RUN_MODEL_ZOO = True     # extra learners (XGBoost, logistic regression, SVM) for the 27-33 week task
OUT = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
PAPER = {"sPTD @ 27-33 wk": (0.76, "0.72-0.80"), "sPTD @ 17-23 wk": (0.62, "0.58-0.67"), "sPTB @ 27-33 wk": (np.nan, "not given in text")}

# %% [code]
# ---------- 1. LOAD ----------
def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else os.path.join(os.environ.get("DATA_DIR", "."), name)

d = pd.read_csv(find("GSE150167_proteomics.csv"))
ann = pd.read_csv(find("GPL28509_annotation.csv")).set_index("SomaId")
PROT = [c for c in d.columns if c.startswith("SL")]
d["timepoint"] = np.where(d.ga_sample >= 25, "T2 (27-33 wk)", "T1 (17-23 wk)")
print("Samples:", d.shape[0], "| women:", d.individual.nunique(), "| proteins:", len(PROT), "| missing values:", int(d[PROT].isna().sum().sum()))
assert d.groupby("individual").timepoint.nunique().eq(2).all(), "each woman should have one sample per window"
display(pd.crosstab(d.group, d.timepoint))
display(d.groupby(["timepoint", "group"]).ga_sample.describe()[["mean", "min", "max"]].round(1))

# one row per woman for each time point, same woman order
wide = {tp: d[d.timepoint == tp].set_index("individual").sort_index() for tp in d.timepoint.unique()}
women = wide["T2 (27-33 wk)"].index
assert (wide["T1 (17-23 wk)"].index == women).all()
X = {tp: w[PROT].values.astype(float) for tp, w in wide.items()}
group = wide["T2 (27-33 wk)"].group.values
ga_delivery = wide["T2 (27-33 wk)"].ga_delivery.values

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(data=d, x="ga_sample", hue="timepoint", bins=30, ax=ax[0]); ax[0].set_title("Gestational age at blood draw")
sns.boxplot(x=group, y=ga_delivery, ax=ax[1]); ax[1].set_title("Gestational age at delivery by group"); ax[1].axhline(37, ls="--", c="k")
plt.tight_layout(); plt.show()

# %% [code]
# ---------- 2. TASKS (as in the paper) ----------
def task(outcome, tp):
    keep = (group == "Control") | ((group == "sPTD") if outcome == "sPTD" else (group != "Control"))
    return X[tp][keep], (group[keep] != "Control").astype(int), np.where(keep)[0]
TASKS = {"sPTD @ 27-33 wk": ("sPTD", "T2 (27-33 wk)"), "sPTD @ 17-23 wk": ("sPTD", "T1 (17-23 wk)"), "sPTB @ 27-33 wk": ("sPTB", "T2 (27-33 wk)")}
for name, (o, tp) in TASKS.items():
    _, yy, _ = task(o, tp); print(f"{name}: {len(yy)} women, {yy.sum()} cases, {len(yy) - yy.sum()} controls")

def protocol_splits(y, rep):
    """The paper's protocol: 10 random 50/50 splits of the women, stratified by outcome."""
    return list(StratifiedShuffleSplit(n_splits=10, test_size=0.5, random_state=rep).split(np.zeros(len(y)), y))

# %% [code]
# ---------- 3. MODELS ----------
def team1(Ztr, ytr, Zte, seed):
    """Published winning method (Team 1): RF(100) importance -> top 50 -> RF(100). Returns test probs and training OOB probs (for the threshold)."""
    top = np.argsort(-RandomForestClassifier(100, random_state=seed).fit(Ztr, ytr).feature_importances_)[:K]
    rf = RandomForestClassifier(100, random_state=seed, oob_score=True).fit(Ztr[:, top], ytr)
    return rf.predict_proba(Zte[:, top])[:, 1], np.nan_to_num(rf.oob_decision_function_[:, 1], nan=0.5), top

def stable_top(Ztr, ytr, seed):
    imp = (RandomForestClassifier(1000, random_state=seed, n_jobs=1).fit(Ztr, ytr).feature_importances_ +
           ExtraTreesClassifier(1000, random_state=seed, n_jobs=1).fit(Ztr, ytr).feature_importances_)
    return np.argsort(-imp)[:K]

# ---- GRU over feature tokens (PyTorch, scikit-learn style) ----
class _GRUNet(nn.Module):
    def __init__(self, n_tok, group, emb_dim, hidden, dropout):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_tok, group, emb_dim) * 0.3)     # token-specific embedding: protein values -> vector
        self.b = nn.Parameter(torch.zeros(n_tok, emb_dim))
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout); self.head = nn.Linear(2 * hidden, 1)
    def forward(self, x):                                                    # x: (women, n_tok, group)
        _, h = self.gru(torch.tanh(torch.einsum("nlg,lge->nle", x, self.w) + self.b))
        return self.head(self.drop(torch.cat([h[0], h[1]], 1))).squeeze(-1)

class GRUClassifier(BaseEstimator, ClassifierMixin):
    """Bidirectional GRU over feature tokens. Expects scaled, already-selected proteins. Token order (weakest -> strongest F-score)
    is learned from the training women only; several seeds are averaged; heavy regularisation for ~50 training women."""
    def __init__(self, n_tokens=10, emb_dim=8, hidden=12, dropout=0.3, epochs=100, lr=1e-2, weight_decay=1e-2, noise=0.15, n_seeds=3, random_state=0):
        self.n_tokens = n_tokens; self.emb_dim = emb_dim; self.hidden = hidden; self.dropout = dropout; self.epochs = epochs
        self.lr = lr; self.weight_decay = weight_decay; self.noise = noise; self.n_seeds = n_seeds; self.random_state = random_state
    def _tok(self, Xa):
        Xa = np.asarray(Xa, np.float32)[:, self.order_]; k = Xa.shape[1]; nt = min(self.n_tokens, k); g = int(np.ceil(k / nt))
        return torch.tensor(np.pad(Xa, ((0, 0), (0, nt * g - k))).reshape(len(Xa), nt, g))
    def fit(self, Xa, ya):
        torch.set_num_threads(1)                                             # joblib already parallelises over splits
        Xa = np.asarray(Xa, np.float32); ya = np.asarray(ya).astype(np.float32); self.classes_ = np.array([0, 1])
        self.order_ = np.argsort(np.nan_to_num(f_classif(Xa, ya)[0]))
        Xt = self._tok(Xa); yt = torch.tensor(ya); pos = max(ya.mean(), 1e-3)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos)); self.nets_ = []
        for s in range(self.n_seeds):
            torch.manual_seed(self.random_state * 1000 + s)
            net = _GRUNet(Xt.shape[1], Xt.shape[2], self.emb_dim, self.hidden, self.dropout)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay); net.train()
            for _ in range(self.epochs):
                opt.zero_grad(); loss = loss_fn(net(Xt + self.noise * torch.randn_like(Xt)), yt)
                loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            net.eval(); self.nets_.append(net)
        return self
    def predict_proba(self, Xa):
        Xt = self._tok(Xa)
        with torch.no_grad(): p = np.mean([torch.sigmoid(net(Xt)).numpy() for net in self.nets_], axis=0)
        return np.column_stack([1 - p, p])
    def predict(self, Xa): return (self.predict_proba(Xa)[:, 1] >= 0.5).astype(int)

MAKE = {   # members of our ensembles, all trained on the stable top-50 proteins
    "RF":  lambda s: RandomForestClassifier(500, min_samples_leaf=2, random_state=s, oob_score=True, n_jobs=1),
    "ET":  lambda s: ExtraTreesClassifier(500, min_samples_leaf=2, random_state=s, n_jobs=1),
    "GRU": lambda s: GRUClassifier(random_state=s),
}
def member_scores(Ztr, ytr, Zte, seed, top):
    """Test probabilities and TRAINING-ONLY out-of-fold probabilities for each member (RF: out-of-bag; ET/GRU: inner 5-fold CV)."""
    out = {}
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    for m, mk in MAKE.items():
        model = mk(seed).fit(Ztr[:, top], ytr)
        oof = (np.nan_to_num(model.oob_decision_function_[:, 1], nan=.5) if m == "RF"
               else cross_val_predict(mk(seed), Ztr[:, top], ytr, cv=inner, method="predict_proba")[:, 1])
        out[m] = (model.predict_proba(Zte[:, top])[:, 1], oof)
    return out

def zavg(ms, names):
    """Scale-corrected ensemble: z-score each member with the mean/SD of its training out-of-fold scores, then average."""
    te = np.mean([(ms[m][0] - ms[m][1].mean()) / (ms[m][1].std() + 1e-12) for m in names], axis=0)
    tr = np.mean([(ms[m][1] - ms[m][1].mean()) / (ms[m][1].std() + 1e-12) for m in names], axis=0)
    return te, tr

BASE = "Team 1 (published method)"
LAST = "LAST NOTEBOOK (RF + ExtraTrees, plain average)"
FINAL_NO_GRU = "FINAL (scale-corrected RF + ExtraTrees)"
FINAL_GRU = "FINAL + GRU (scale-corrected RF + ExtraTrees + GRU)"
GRU_ALONE = "GRU alone (top-50 proteins)"
FINAL_KEY = FINAL_NO_GRU       # headline model (explained with SHAP in section 7b); FINAL + GRU and GRU alone are printed alongside
METHODS = [BASE, LAST, FINAL_NO_GRU, FINAL_GRU, GRU_ALONE]

ZOO = {
    "XGBoost":  lambda s: XGBClassifier(n_estimators=300, max_depth=2, learning_rate=0.03, subsample=.8, colsample_bytree=.5, reg_lambda=5, n_jobs=1, verbosity=0, random_state=s),
    "LogReg":   lambda s: LogisticRegression(C=0.05, max_iter=5000),
    "SVM (linear)": lambda s: SVC(kernel="linear", C=0.01),
}

def run_split(Xt, y, rep, j, tr, te, zoo):
    seed = 100 * rep + j
    sc = StandardScaler().fit(Xt[tr]); Ztr, Zte = sc.transform(Xt[tr]), sc.transform(Xt[te])
    out = {"rep": rep, "tr": tr, "te": te}
    out["Team 1 (published method)"] = team1(Ztr, y[tr], Zte, seed)[:2]
    top = stable_top(Ztr, y[tr], seed)
    ms = member_scores(Ztr, y[tr], Zte, seed, top)
    out[LAST] = ((ms["RF"][0] + ms["ET"][0]) / 2, (ms["RF"][1] + ms["ET"][1]) / 2)       # earlier notebook, unchanged
    out[FINAL_NO_GRU] = zavg(ms, ["RF", "ET"])
    out[FINAL_GRU] = zavg(ms, ["RF", "ET", "GRU"])
    out[GRU_ALONE] = ms["GRU"]
    out["top"] = top
    if zoo:
        for mname, mk in ZOO.items():
            m = mk(seed).fit(Ztr[:, top], y[tr])
            out[f"{mname} on our top-50"] = ((m.decision_function(Zte[:, top]) if hasattr(m, "decision_function") else m.predict_proba(Zte[:, top])[:, 1]), None)
    return out

# %% [code]
# ---------- 4. EVALUATION HELPERS ----------
def delong_ci(y, p, alpha=0.95):
    """AUROC with DeLong 95% CI (as reported in the paper)."""
    pos, neg = p[y == 1], p[y == 0]; m, n = len(pos), len(neg)
    v10 = np.array([(np.sum(x > neg) + .5 * np.sum(x == neg)) / n for x in pos])
    v01 = np.array([(np.sum(pos > x) + .5 * np.sum(pos == x)) / m for x in neg])
    auc = v10.mean(); se = np.sqrt(v10.var(ddof=1) / m + v01.var(ddof=1) / n); z = stats.norm.ppf(1 - (1 - alpha) / 2)
    return auc, max(0, auc - z * se), min(1, auc + z * se)

def youden(y, p):
    f, t, th = roc_curve(y, p); x = th[np.argmax(t - f)]; return 0.5 if not np.isfinite(x) else float(x)

def evaluate(res, y, method):
    """Per protocol rep: pool the 10 test sets (as the paper), AUROC/AUPRC; accuracy etc. with a threshold from training OOB predictions."""
    rows = []
    for rep in sorted({r["rep"] for r in res}):
        R = [r for r in res if r["rep"] == rep]
        yy = np.concatenate([y[r["te"]] for r in R]); pp = np.concatenate([r[method][0] for r in R])
        row = {"rep": rep, "AUROC": roc_auc_score(yy, pp), "AUPRC": average_precision_score(yy, pp)}
        if R[0][method][1] is not None:
            pred = np.concatenate([(r[method][0] >= youden(y[r["tr"]], r[method][1])).astype(int) for r in R])
            tn, fp, fn, tp = confusion_matrix(yy, pred, labels=[0, 1]).ravel()
            row.update({"Accuracy": (tp + tn) / len(yy), "Bal_Acc": .5 * (tp / (tp + fn) + tn / (tn + fp)), "Sensitivity": tp / (tp + fn), "Specificity": tn / (tn + fp)})
        rows.append(row)
    return pd.DataFrame(rows).set_index("rep")

# %% [code]
# ---------- 5. RUN ALL TASKS (identical splits for Team 1 and ours) ----------
RESULTS, YS = {}, {}
for name, (o, tp) in TASKS.items():
    Xt, y, _ = task(o, tp); YS[name] = y
    jobs = [(rep, j, tr, te) for rep in range(N_PROTOCOL_REPS) for j, (tr, te) in enumerate(protocol_splits(y, rep))]
    t0 = time.time()
    RESULTS[name] = Parallel(n_jobs=N_JOBS)(delayed(run_split)(Xt, y, rep, j, tr, te, RUN_MODEL_ZOO and name == "sPTD @ 27-33 wk") for rep, j, tr, te in jobs)
    print(f"{name}: {len(jobs)} splits in {time.time() - t0:.0f}s")

# %% [code]
# ---------- 6. RESULTS vs THE PAPER AND vs THE EARLIER NOTEBOOK ----------
summary, per_rep = [], {}
for name in TASKS:
    y, res = YS[name], RESULTS[name]
    ev = {m: evaluate(res, y, m) for m in METHODS}; per_rep[name] = ev
    f = ev[FINAL_KEY]
    R0 = [r for r in res if r["rep"] == 0]; yy = np.concatenate([y[r["te"]] for r in R0])
    _, lo, hi = delong_ci(yy, np.concatenate([r[FINAL_KEY][0] for r in R0]))
    summary.append({"Task": name, "Paper AUROC": PAPER[name][0], "Paper 95% CI": PAPER[name][1],
                    "Team 1 re-run": ev[BASE].AUROC.mean(), "Last notebook": ev[LAST].AUROC.mean(),
                    "FINAL (no GRU)": ev[FINAL_NO_GRU].AUROC.mean(), "FINAL + GRU": ev[FINAL_GRU].AUROC.mean(), "GRU alone": ev[GRU_ALONE].AUROC.mean(),
                    "Headline DeLong CI (rep 0)": f"{lo:.2f}-{hi:.2f}",
                    "Headline: reps beating last notebook": int((f.AUROC > ev[LAST].AUROC).sum()),
                    "Headline: reps beating Team 1": int((f.AUROC > ev[BASE].AUROC).sum()),
                    "AUPRC last / headline": f"{ev[LAST].AUPRC.mean():.3f} / {f.AUPRC.mean():.3f}",
                    "Accuracy last / headline": f"{ev[LAST].Accuracy.mean():.3f} / {f.Accuracy.mean():.3f}",
                    "Headline Sensitivity": f.Sensitivity.mean(), "Headline Specificity": f.Specificity.mean()})
summary = pd.DataFrame(summary).set_index("Task")
print(f"AUROC, mean over {N_PROTOCOL_REPS} repetitions of the paper's protocol ({10 * N_PROTOCOL_REPS} train/test splits); identical splits for every method.")
print(f"Headline model = {FINAL_KEY}")
display(summary.round(3))

if RUN_MODEL_ZOO:
    y, res = YS["sPTD @ 27-33 wk"], RESULTS["sPTD @ 27-33 wk"]
    zoo = {m: evaluate(res, y, m)[["AUROC", "AUPRC"]].mean() for m in METHODS + [f"{k} on our top-50" for k in ZOO]}
    print("All learners, sPTD @ 27-33 wk (same splits):"); display(pd.DataFrame(zoo).T.sort_values("AUROC", ascending=False).round(3))

fig, ax = plt.subplots(1, 3, figsize=(21, 5.2))
bars = summary[["Paper AUROC", "Team 1 re-run", "Last notebook", "GRU alone", "FINAL (no GRU)", "FINAL + GRU"]].reset_index().melt("Task", var_name="", value_name="AUROC")
sns.barplot(data=bars, x="Task", y="AUROC", hue="", ax=ax[0], palette=["#9e9e9e", "#bdbdbd", "#90CAF9", "#CE93D8", "#1E88E5", "#263238"])
for c in ax[0].containers: ax[0].bar_label(c, fmt="%.3f", fontsize=6)
ax[0].set_ylim(.5, .9); ax[0].set_title("AUROC: paper vs re-run vs last notebook vs new"); ax[0].legend(fontsize=7, loc="upper left")
ev = per_rep["sPTD @ 27-33 wk"]
ax[1].plot([0, 1], np.vstack([ev[LAST].AUROC, ev[FINAL_KEY].AUROC]), color="gray", alpha=.6)
ax[1].scatter(np.zeros(N_PROTOCOL_REPS), ev[LAST].AUROC, c="#90CAF9"); ax[1].scatter(np.ones(N_PROTOCOL_REPS), ev[FINAL_KEY].AUROC, c="#263238")
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["Last notebook", "Headline (new)"]); ax[1].set_ylabel("Pooled AUROC per protocol repetition")
ax[1].set_title("sPTD @ 27-33 wk: paired comparison")
y, res = YS["sPTD @ 27-33 wk"], RESULTS["sPTD @ 27-33 wk"]; R0 = [r for r in res if r["rep"] == 0]; yy = np.concatenate([y[r["te"]] for r in R0])
for m, c in [(BASE, "#9e9e9e"), (LAST, "#90CAF9"), (FINAL_KEY, "#263238")]:
    pp = np.concatenate([r[m][0] for r in R0]); f_, t_, _ = roc_curve(yy, pp); ax[2].plot(f_, t_, c=c, lw=2, label=f"{m.split('(')[0].strip()} AUC {roc_auc_score(yy, pp):.3f}")
ax[2].plot([0, 1], [0, 1], "k--", lw=.8); ax[2].legend(loc="lower right"); ax[2].set_title("ROC, sPTD @ 27-33 wk (pooled, rep 0 as in paper)")
plt.tight_layout(); plt.savefig(f"{OUT}/comparison.png", bbox_inches="tight"); plt.show()

# %% [code]
# ---------- 7. WHICH PROTEINS? ----------
y, res = YS["sPTD @ 27-33 wk"], RESULTS["sPTD @ 27-33 wk"]
freq = pd.Series(0.0, index=PROT)
for r in res: freq.iloc[r["top"]] += 1
freq /= len(res)
Xt, _, _ = task("sPTD", "T2 (27-33 wk)")
t, p = stats.ttest_ind(Xt[y == 1], Xt[y == 0], equal_var=False)
o = np.argsort(p); q = np.empty_like(p); qq = p[o] * len(p) / (np.arange(len(p)) + 1); q[o] = np.minimum(np.minimum.accumulate(qq[::-1])[::-1], 1)
prot_tab = pd.DataFrame({"Gene": ann.reindex(PROT).EntrezGeneSymbol.values, "Target": ann.reindex(PROT).TargetFullName.values,
                         "log2 FC (sPTD-control)": Xt[y == 1].mean(0) - Xt[y == 0].mean(0), "p": p, "FDR": q,
                         "selected in % of splits": 100 * freq.values}, index=PROT).sort_values("selected in % of splits", ascending=False)
print(f"27-33 wk: {(q < 0.1).sum()} proteins with FDR < 0.1 (Welch t-test; the paper's moderated t-test found 90).")
display(prot_tab.head(20).round(4))
paper_hits = ["PDE11A", "ITGA2B", "IL6", "ANGPT1", "MMP7"]
print("Proteins highlighted in the paper:"); display(prot_tab[prot_tab.Gene.isin(paper_hits)].round(4))

# %% [markdown]
# ## 7b. Explainable AI: SHAP for the headline model (sPTD @ 27-33 weeks)
# The headline model scores a woman as the average of standardised member scores: (p_m - mean_m) / SD_m for Random Forest, Extra Trees
# (and the GRU, if `FINAL_KEY` includes it), where mean_m and SD_m come from each member's out-of-fold scores. Because this is a fixed weighted sum,
# the SHAP value of a protein in the final score is exactly the same weighted sum of its SHAP values in each member.
# * Random Forest / Extra Trees: `TreeExplainer` (interventional). GRU: model-agnostic `PermutationExplainer`. All share one background (all women).
# * For explanation only, every member is refitted on **all** 101 women with the same 50-protein selection rule; the performance numbers above
#   come from the held-out splits, not from this fit.
# SHAP shows what the fitted model relies on; it does not show that a protein causes preterm birth.

# %% [code]
# ---------- 7b. SHAP EXPLANATIONS ----------
try:
    import shap
except ImportError:
    os.system("pip install -q shap"); import shap

Xs, ys, _ = task("sPTD", "T2 (27-33 wk)")
Zs = StandardScaler().fit_transform(Xs)
top_all = stable_top(Zs, ys, seed=0)
genes = ann.reindex(np.array(PROT)[top_all]).EntrezGeneSymbol.fillna(pd.Series(np.array(PROT)[top_all], index=np.array(PROT)[top_all])).values
labels = [f"{g} ({s})" if list(genes).count(g) > 1 else str(g) for g, s in zip(genes, np.array(PROT)[top_all])]
Xtop = pd.DataFrame(Zs[:, top_all], columns=labels); Xv = Xtop.values

members = ["RF", "ET", "GRU"] if FINAL_KEY == FINAL_GRU else ["RF", "ET"]          # members of the headline score
ms_all = member_scores(Zs, ys, Zs, 0, top_all)                 # fit on all women; second element = out-of-fold scores
FIT = {m: MAKE[m](0).fit(Xv, ys) for m in MAKE}                 # the GRU is always fitted, so it can be explained on its own
MU = {m: ms_all[m][1].mean() for m in MAKE}; SD = {m: ms_all[m][1].std() + 1e-12 for m in MAKE}
prob = {m: FIT[m].predict_proba(Xv)[:, 1] for m in MAKE}
final_score = np.mean([(prob[m] - MU[m]) / SD[m] for m in members], axis=0)
display(pd.DataFrame({"OOF mean": MU, "OOF SD": SD, "weight in final score": {m: (1 / (len(members) * SD[m]) if m in members else 0.0) for m in MAKE}}).round(3))

def member_shap(m):
    """SHAP values (women x 50 proteins) of one member, in probability units, with all women as background."""
    model = FIT[m]
    if m in ("RF", "ET"):
        v = np.asarray(shap.TreeExplainer(model, data=Xv, feature_perturbation="interventional").shap_values(Xv, check_additivity=False))
        v = v[1] if v.ndim == 3 and v.shape[0] == 2 else (v[..., 1] if v.ndim == 3 else v)
        if np.allclose(v.sum(1) + prob[m].mean(), prob[m], atol=1e-3): return v
        print(f"  {m}: TreeExplainer not additive here, using PermutationExplainer")
    f = lambda Z: model.predict_proba(Z)[:, 1]
    return shap.PermutationExplainer(f, shap.maskers.Independent(Xv, max_samples=len(Xv)), seed=0)(Xv, max_evals=2 * Xv.shape[1] + 1, silent=True).values

t0 = time.time()
MSHAP = {m: member_shap(m) for m in MAKE}
print(f"SHAP for {len(MSHAP)} models in {time.time() - t0:.0f}s (headline members: {members})")
SV = np.sum([MSHAP[m] / (len(members) * SD[m]) for m in members], axis=0)          # exact: final score is linear in member scores
BASE_VAL = final_score.mean()
print("Additivity check (base + sum of SHAP = final score): max error", f"{np.max(np.abs(BASE_VAL + SV.sum(1) - final_score)):.2e}")
share = pd.Series({m: np.abs(MSHAP[m] / (len(members) * SD[m])).sum() for m in members}); share /= share.sum()
print("Share of total |SHAP| by member:", share.round(3).to_dict())

# (a) global importance and (b) direction of effect
plt.figure(); shap.summary_plot(SV, Xtop, plot_type="bar", max_display=20, show=False)
plt.title(f"Mean |SHAP|: proteins driving sPTD risk (27-33 wk), {FINAL_KEY.split('(')[0].strip()}"); plt.tight_layout(); plt.savefig(f"{OUT}/shap_bar.png", bbox_inches="tight"); plt.show()
plt.figure(); shap.summary_plot(SV, Xtop, max_display=20, show=False)
plt.title("SHAP beeswarm (red = high protein level; right = higher sPTD risk)"); plt.tight_layout(); plt.savefig(f"{OUT}/shap_beeswarm.png", bbox_inches="tight"); plt.show()
if "GRU" in MSHAP:                                              # GRU explained on its own (whether or not it is in the headline score)
    print("GRU additivity check: max error", f"{np.max(np.abs(MSHAP['GRU'].sum(1) + prob['GRU'].mean() - prob['GRU'])):.2e}")
    plt.figure(); shap.summary_plot(MSHAP["GRU"], Xtop, max_display=15, show=False)
    plt.title("SHAP beeswarm, GRU on its own (probability of sPTD)"); plt.tight_layout(); plt.savefig(f"{OUT}/shap_beeswarm_GRU.png", bbox_inches="tight"); plt.show()

# (c) dependence plots for the 3 most important proteins
order = np.argsort(-np.abs(SV).mean(0))
fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
for a, j in zip(ax, order[:3]):
    shap.dependence_plot(j, SV, Xtop, interaction_index=None, ax=a, show=False)
    a.set_title(f"{Xtop.columns[j]}"); a.set_xlabel(f"{Xtop.columns[j]} (z-scored log2 level)")
plt.tight_layout(); plt.savefig(f"{OUT}/shap_dependence.png", bbox_inches="tight"); plt.show()

# (d) local explanations: highest-risk preterm case and lowest-risk control
expl = shap.Explanation(values=SV, base_values=np.full(len(ys), BASE_VAL), data=Xv, feature_names=list(Xtop.columns))
for title, i in [("Preterm case with highest predicted risk", int(np.argmax(np.where(ys == 1, final_score, -np.inf)))),
                 ("Control with lowest predicted risk", int(np.argmin(np.where(ys == 0, final_score, np.inf))))]:
    plt.figure(); shap.plots.waterfall(expl[i], max_display=12, show=False)
    plt.title(f"{title} (risk score {final_score[i]:+.2f})"); plt.tight_layout(); plt.savefig(f"{OUT}/shap_waterfall_{'case' if 'Preterm' in title else 'control'}.png", bbox_inches="tight"); plt.show()

shap_tab = pd.DataFrame({"protein": Xtop.columns, "mean |SHAP|": np.abs(SV).mean(0),
                         "corr(level, SHAP)": [np.corrcoef(Xv[:, j], SV[:, j])[0, 1] for j in range(SV.shape[1])]}).sort_values("mean |SHAP|", ascending=False)
shap_tab["effect"] = np.where(shap_tab["corr(level, SHAP)"] > 0, "higher level -> higher risk", "higher level -> lower risk")
display(shap_tab.head(20).round(4))
shap_tab.to_csv(f"{OUT}/shap_importance_sPTD_27-33wk.csv", index=False)

# %% [code]
# ---------- 8. SAVE ----------
summary.round(4).to_csv(f"{OUT}/comparison_vs_paper.csv")
for name, ev in per_rep.items():
    pd.concat(ev, axis=1).round(4).to_csv(f"{OUT}/per_protocol_rep_{name.replace(' ', '_').replace('@', 'at')}.csv")
prot_tab.head(100).to_csv(f"{OUT}/top_proteins_sPTD_27-33wk.csv")
print("Saved:", sorted(f for f in os.listdir(OUT) if f.endswith((".csv", ".png"))))

# %% [markdown]
# ## Summary for the report
# * **Models used before (paper):** Team 1 random forest with RF-importance top-50 proteins (winner), Team 2 Gaussian process regression on
#   abundant proteins at two time points, Team 3 t-test top-50 + SVM; post-hoc LASSO-logistic stacking for the multi-omics subset.
# * **Our model:** the same 50-protein budget; proteins ranked by averaged importance from 1,000-tree Random Forest + Extra Trees; a
#   **scale-corrected** ensemble of Random Forest + Extra Trees (+ a feature-token **GRU** in the headline model): each member's score is
#   standardised with its own training out-of-fold mean/SD before averaging. XGBoost, logistic regression and linear SVM were also tested.
# * **What improved over the earlier notebook:** the scale correction (the plain average let one model's probability scale dominate).
#   Headline = scale-corrected RF + Extra Trees. The GRU is weaker on its own (AUROC ~0.75 at 27-33 wk) and adding it did not beat the earlier
#   notebook, so it is reported (alone and as "FINAL + GRU") but not in the headline. A longitudinal GRU over the two visits was weaker still.
# * **Comparison:** the paper's protocol repeated 10 times (100 splits); Team 1 re-run on identical splits reproduces the published numbers,
#   so the gain is measured like-for-like. With 101 women, gains of 0.01-0.03 AUROC are modest; the "reps won" column shows how consistent they are.
# * **Explainability:** section 7b gives exactly additive SHAP values for the headline model (TreeExplainer, interventional): global bar and
#   beeswarm plots, dependence plots and two single-woman waterfall plots, plus a separate SHAP beeswarm for the GRU (PermutationExplainer).
# * **Not reproduced:** the 30-woman same-blood-draw transcriptomics + proteomics comparison (needs the GSE149440 transcriptomes).
