"""
Step 1 of the app: train the final Detroit model and save everything the app needs.

Final model (same as detroit_ptb_gru_shap_final.py, headline "FINAL (no GRU)"):
  task      = spontaneous preterm delivery (sPTD) vs term control, blood drawn at 27-33 weeks
  features  = 50 proteins, chosen by averaged importance of a 1,000-tree Random Forest + 1,000-tree Extra Trees
  model     = Random Forest (500) + Extra Trees (500); each model's probability is z-scored with the mean/SD
              of its own out-of-fold training scores, then the two are averaged ("scale-corrected ensemble")

Run once (about 1 minute):
    python export_model.py      # reads ../data/detroit_gse150167/ by default

Outputs in model/:
    ptb_detroit_model.joblib   the model bundle the app loads
    demo_patients.csv          held-out women the model never saw (for the live demo)
    input_template.csv         one-row CSV with the 50 required protein columns (cohort medians)

--holdout 10 keeps 10 women (5 sPTD + 5 control) out of training so the demo is honest.
Use --holdout 0 to train on all 101 women (then the demo women are training women).
"""
import argparse, json, os, platform
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

K = 50          # DREAM challenge limit: at most 50 proteins
SEED = 0


def stable_top(Z, y, seed):
    imp = (RandomForestClassifier(1000, random_state=seed, n_jobs=-1).fit(Z, y).feature_importances_ +
           ExtraTreesClassifier(1000, random_state=seed, n_jobs=-1).fit(Z, y).feature_importances_)
    return np.argsort(-imp)[:K]


def youden(y, p):
    f, t, th = roc_curve(y, p)
    x = th[np.argmax(t - f)]
    return 0.5 if not np.isfinite(x) else float(x)


def shap_pos(model, X):
    """SHAP values for the preterm class, using the built-in exact TreeSHAP (no `shap` package needed)."""
    from ptb.tree_shap import TreeEnsembleExplainer
    ex = TreeEnsembleExplainer(model)
    return ex.shap_values(X), ex.expected_value


DETROIT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "detroit_gse150167")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(DETROIT_DIR, "GSE150167_proteomics.csv"))
    ap.add_argument("--annot", default=os.path.join(DETROIT_DIR, "GPL28509_annotation.csv"))
    ap.add_argument("--out", default="model")
    ap.add_argument("--holdout", type=int, default=10, help="women kept out of training for the demo (even number)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---- 1. load the 27-33 week samples, sPTD vs control (same task as the paper) ----
    d = pd.read_csv(args.data)
    ann = pd.read_csv(args.annot).set_index("SomaId")
    PROT = [c for c in d.columns if c.startswith("SL")]
    t2 = d[(d.ga_sample >= 25) & d.group.isin(["Control", "sPTD"])].copy().reset_index(drop=True)
    t2["label"] = (t2.group == "sPTD").astype(int)
    print(f"27-33 wk samples: {len(t2)} women | sPTD {t2.label.sum()} | control {(t2.label == 0).sum()}")

    # ---- 2. hold out demo women (never used for training) ----
    rng = np.random.default_rng(SEED)
    hold = []
    if args.holdout > 0:
        for lab in (1, 0):
            idx = np.where(t2.label.values == lab)[0]
            hold += list(rng.choice(idx, args.holdout // 2, replace=False))
    hold = np.array(sorted(hold), dtype=int)
    train = np.setdiff1d(np.arange(len(t2)), hold)
    Xall = t2[PROT].values.astype(float)
    Xtr, ytr = Xall[train], t2.label.values[train]
    print(f"training women: {len(train)} | demo (held-out) women: {len(hold)}")

    # ---- 3. scale with training statistics, pick the stable top-50 proteins ----
    mu_all, sd_all = Xtr.mean(0), Xtr.std(0)
    sd_all[sd_all == 0] = 1.0
    Ztr = (Xtr - mu_all) / sd_all
    top = stable_top(Ztr, ytr, SEED)
    prot_ids = [PROT[i] for i in top]
    Zt = Ztr[:, top]

    # ---- 4. fit Random Forest + Extra Trees; out-of-fold scores on training women ----
    rf = RandomForestClassifier(500, min_samples_leaf=2, random_state=SEED, oob_score=True, n_jobs=-1).fit(Zt, ytr)
    et = ExtraTreesClassifier(500, min_samples_leaf=2, random_state=SEED, n_jobs=-1).fit(Zt, ytr)
    oof_rf = np.nan_to_num(rf.oob_decision_function_[:, 1], nan=0.5)
    oof_et = cross_val_predict(ExtraTreesClassifier(500, min_samples_leaf=2, random_state=SEED, n_jobs=-1), Zt, ytr,
                               cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
    MU = {"RF": float(oof_rf.mean()), "ET": float(oof_et.mean())}
    SD = {"RF": float(oof_rf.std() + 1e-12), "ET": float(oof_et.std() + 1e-12)}
    oof_score = ((oof_rf - MU["RF"]) / SD["RF"] + (oof_et - MU["ET"]) / SD["ET"]) / 2

    # ---- 5. decision threshold (Youden) + probability calibration (Platt), both from training OOF scores ----
    thr = youden(ytr, oof_score)
    platt = LogisticRegression(C=1e3).fit(oof_score.reshape(-1, 1), ytr)
    oof_auc = roc_auc_score(ytr, oof_score)
    print(f"training out-of-fold AUROC {oof_auc:.3f} (optimistic: proteins were picked on these women) | threshold {thr:+.3f}")

    # ---- 6. global SHAP importance on training women ----
    sv_rf, ev_rf = shap_pos(rf, Zt)
    sv_et, ev_et = shap_pos(et, Zt)
    SV = sv_rf / (2 * SD["RF"]) + sv_et / (2 * SD["ET"])
    corr = [np.corrcoef(Zt[:, j], SV[:, j])[0, 1] if SV[:, j].std() > 0 else 0.0 for j in range(K)]

    genes = ann.reindex(prot_ids).EntrezGeneSymbol.fillna(pd.Series(prot_ids, index=prot_ids)).astype(str).values
    names = ann.reindex(prot_ids).TargetFullName.fillna("").astype(str).values
    raw_tr = Xtr[:, top]
    proteins = pd.DataFrame({
        "soma_id": prot_ids, "gene": genes, "name": names,
        "train_mean": mu_all[top], "train_sd": sd_all[top],
        "median": np.median(raw_tr, 0), "median_control": np.median(raw_tr[ytr == 0], 0),
        "median_sptd": np.median(raw_tr[ytr == 1], 0), "p05": np.percentile(raw_tr, 5, 0), "p95": np.percentile(raw_tr, 95, 0),
        "mean_abs_shap": np.abs(SV).mean(0), "direction": np.where(np.array(corr) > 0, "higher -> higher risk", "higher -> lower risk"),
    })

    # ---- 7. check the held-out demo women ----
    if len(hold):
        Zh = (Xall[hold][:, top] - mu_all[top]) / sd_all[top]
        s = ((rf.predict_proba(Zh)[:, 1] - MU["RF"]) / SD["RF"] + (et.predict_proba(Zh)[:, 1] - MU["ET"]) / SD["ET"]) / 2
        yh = t2.label.values[hold]
        print(f"held-out demo women: {int(((s >= thr).astype(int) == yh).sum())}/{len(hold)} correct"
              + (f", AUROC {roc_auc_score(yh, s):.3f}" if len(set(yh)) == 2 else ""))

    # ---- 8. save ----
    bundle = {
        "rf": rf, "et": et, "MU": MU, "SD": SD, "threshold": thr,
        "platt": {"coef": float(platt.coef_[0, 0]), "intercept": float(platt.intercept_[0])},
        # plain lists/floats only, so loading the model never depends on pandas' internal string types (e.g. pyarrow)
        "proteins": {c: proteins[c].tolist() for c in proteins.columns},
        "base_rate": float(ytr.mean()),
        "shap_base": float(((ev_rf - MU["RF"]) / SD["RF"] + (ev_et - MU["ET"]) / SD["ET"]) / 2),
        "meta": {
            "task": "Spontaneous preterm delivery (sPTD) vs term control, maternal plasma at 27-33 weeks",
            "dataset": "Detroit cohort, GEO GSE150167 (Tarca et al., Cell Rep Med 2021, DREAM challenge)",
            "n_train": int(len(train)), "n_train_sptd": int(ytr.sum()), "n_holdout": int(len(hold)),
            "train_oof_auroc": float(oof_auc),
            "benchmark": {"paper_auroc": 0.76, "team1_rerun": 0.766, "ours_auroc": 0.784, "ours_ci": "0.74-0.82",
                          "accuracy": 0.706, "sensitivity": 0.721, "specificity": 0.682,
                          "protocol": "10 x (10 random 50/50 train/test splits), same splits for all methods"},
            "created": str(date.today()), "sklearn": sklearn.__version__, "numpy": np.__version__,
            "python": platform.python_version(),
        },
    }
    joblib.dump(bundle, os.path.join(args.out, "ptb_detroit_model.joblib"), compress=3)

    demo = t2.iloc[hold][["individual", "group", "ga_sample", "ga_delivery"] + prot_ids].copy()
    demo.insert(0, "sample_id", ["demo_" + str(i) for i in demo.individual])
    demo.drop(columns="individual").to_csv(os.path.join(args.out, "demo_patients.csv"), index=False)
    tmpl = pd.DataFrame([proteins["median"].values], columns=prot_ids)
    tmpl.insert(0, "sample_id", "woman_1")
    tmpl.to_csv(os.path.join(args.out, "input_template.csv"), index=False)
    print("saved:", sorted(os.listdir(args.out)))
    print(json.dumps(bundle["meta"], indent=1)[:400])


if __name__ == "__main__":
    main()
