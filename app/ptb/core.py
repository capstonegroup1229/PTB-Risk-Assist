"""
Model loading, input preparation, prediction and explanation. No UI code here.
Same logic as the Streamlit app's ptb_core.py, but SHAP comes from ptb.tree_shap (no `shap` package needed).
"""
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from .tree_shap import TreeEnsembleExplainer


@dataclass
class PreparedInput:
    sample_ids: list
    raw: np.ndarray                                   # women x 50, log2 levels (missing filled with cohort median)
    Z: np.ndarray                                     # women x 50, standardised with training statistics
    filled: dict = field(default_factory=dict)        # sample_id -> proteins that were missing and filled
    unmatched_columns: list = field(default_factory=list)


@dataclass
class Result:
    risk_score: float
    probability: float          # mean of RF and ET probabilities
    high_risk: bool
    base: float                 # SHAP base value (risk score of an average training woman)
    contributions: pd.DataFrame  # one row per protein, sorted by |contribution|


class PTBModel:
    ID_COLUMNS = ("sample_id", "id", "woman_id", "patient_id")

    def __init__(self, path):
        b = joblib.load(path)
        self.b = b
        self.rf, self.et = b["rf"], b["et"]
        self.MU, self.SD = b["MU"], b["SD"]
        self.threshold = float(b["threshold"])
        P = b["proteins"]
        self.proteins = (pd.DataFrame(P) if isinstance(P, dict) else P).reset_index(drop=True)
        self.meta = b["meta"]
        self.base_rate = float(b["base_rate"])
        self.ids = list(self.proteins.soma_id)
        dup = self.proteins.gene.duplicated(keep=False)
        self.labels = [f"{g} ({s})" if d else g for g, s, d in zip(self.proteins.gene, self.ids, dup)]
        self.lookup = {s.upper(): s for s in self.ids}
        self.lookup.update({g.upper(): s for g, s, d in zip(self.proteins.gene, self.ids, dup) if not d})
        self._explainers = None

    # ---------------- input ----------------
    def prepare(self, df: pd.DataFrame) -> PreparedInput:
        id_col = next((c for c in df.columns if str(c).strip().lower() in self.ID_COLUMNS), None)
        sample_ids = df[id_col].astype(str).tolist() if id_col else [f"woman_{i + 1}" for i in range(len(df))]
        rename, unmatched = {}, []
        for c in df.columns:
            if c == id_col:
                continue
            key = str(c).strip().upper()
            if key in self.lookup:
                rename[c] = self.lookup[key]
            else:
                unmatched.append(str(c))
        df = df.rename(columns=rename)
        raw = np.full((len(df), len(self.ids)), np.nan)
        for j, s in enumerate(self.ids):
            if s in df.columns:
                raw[:, j] = pd.to_numeric(df[s], errors="coerce").values
        miss = np.isnan(raw)
        filled = {sid: [self.labels[j] for j in np.where(miss[i])[0]] for i, sid in enumerate(sample_ids) if miss[i].any()}
        raw = np.where(miss, self.proteins["median"].values, raw)
        Z = (raw - self.proteins.train_mean.values) / self.proteins.train_sd.values
        return PreparedInput(sample_ids, raw, Z, filled, unmatched)

    def prepare_values(self, values, sample_id="patient"):
        """values: 50 numbers in model order (self.ids)."""
        return self.prepare(pd.DataFrame([list(values)], columns=self.ids).assign(sample_id=sample_id))

    # ---------------- prediction ----------------
    def score(self, Z):
        Z = np.atleast_2d(Z)
        p_rf, p_et = self.rf.predict_proba(Z)[:, 1], self.et.predict_proba(Z)[:, 1]
        s = ((p_rf - self.MU["RF"]) / self.SD["RF"] + (p_et - self.MU["ET"]) / self.SD["ET"]) / 2
        return s, (p_rf + p_et) / 2

    def explain(self, Z):
        """SHAP values of the risk score; exactly additive: base + sum(contributions) = risk score."""
        if self._explainers is None:
            self._explainers = {"RF": TreeEnsembleExplainer(self.rf), "ET": TreeEnsembleExplainer(self.et)}
        sv, base = 0.0, 0.0
        for m, ex in self._explainers.items():
            sv = sv + ex.shap_values(Z) / (2 * self.SD[m])
            base += (ex.expected_value - self.MU[m]) / (2 * self.SD[m])
        return sv, base

    def assess(self, prepared: PreparedInput, row: int = 0) -> Result:
        z = prepared.Z[[row]]
        s, p = self.score(z)
        sv, base = self.explain(z)
        t = self.proteins[["soma_id", "gene", "name", "median", "p05", "p95"]].copy()
        t["label"] = self.labels
        t["value"] = prepared.raw[row]
        t["contribution"] = sv[0]
        t = t.reindex(t.contribution.abs().sort_values(ascending=False).index).reset_index(drop=True)
        return Result(float(s[0]), float(p[0]), bool(s[0] >= self.threshold), float(base), t)

    def top_drivers(self, sv_row, n=3):
        idx = np.argsort(-np.abs(sv_row))[:n]
        return ", ".join(f"{self.labels[j]} {'↑' if sv_row[j] > 0 else '↓'}" for j in idx)
