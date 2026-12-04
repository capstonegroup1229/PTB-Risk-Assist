"""New Assessment screen: enter / load protein values, assess risk, see why (SHAP), export a PDF report."""
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout,
                               QHeaderView, QInputDialog, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea,
                               QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..charts import shap_figure
from ..report import write_pdf_report
from .widgets import ChartCanvas, Metric, RiskGauge, card, page_header

COL_PROT, COL_NAME, COL_VAL, COL_RANGE = range(4)
AMBER, RED = QColor("#fef3c7"), QColor("#fee2e2")


class AssessPage(QWidget):
    history_changed = Signal()
    status = Signal(str)

    def __init__(self, model, store, demo):
        super().__init__()
        self.model, self.store, self.demo = model, store, demo
        self.result = None
        self.demo_truth = None
        self._loading = False

        root = QVBoxLayout(self); root.setContentsMargins(24, 20, 24, 20); root.setSpacing(12)
        root.addWidget(page_header("New assessment",
                                   "Enter or load the 50 protein levels from a blood sample taken at 27–33 weeks, then click "
                                   "Assess risk. Each assessment is saved to Patient history."))
        split = QSplitter(Qt.Horizontal); split.setChildrenCollapsible(False)
        split.addWidget(self._build_input()); split.addWidget(self._build_result())
        split.setStretchFactor(0, 4); split.setStretchFactor(1, 5); split.setSizes([560, 760])
        root.addWidget(split, 1)
        self.reset_values()

    # ------------------------------------------------------------------ input side
    def _build_input(self):
        f, lay = card("Patient and protein values")
        grid = QGridLayout(); grid.setHorizontalSpacing(10); grid.setVerticalSpacing(6)
        self.pid = QLineEdit(); self.pid.setPlaceholderText("e.g. PT-0042")
        self.ga = QDoubleSpinBox(); self.ga.setRange(10, 42); self.ga.setDecimals(1); self.ga.setSingleStep(0.5)
        self.ga.setSuffix(" weeks"); self.ga.setValue(30.0)
        self.ga.valueChanged.connect(self._check_ga)
        self.notes = QLineEdit(); self.notes.setPlaceholderText("optional")
        grid.addWidget(QLabel("Patient ID"), 0, 0); grid.addWidget(self.pid, 0, 1)
        grid.addWidget(QLabel("GA at blood draw"), 0, 2); grid.addWidget(self.ga, 0, 3)
        grid.addWidget(QLabel("Notes"), 1, 0); grid.addWidget(self.notes, 1, 1, 1, 3)
        grid.setColumnStretch(1, 1); self.ga.setMinimumWidth(110)
        self.ga.setToolTip("Gestational age (weeks of pregnancy) when the blood sample was taken")
        lay.addLayout(grid)
        self.ga_warn = QLabel("The model was built for blood drawn at 27–33 weeks; results outside this window are less reliable.")
        self.ga_warn.setObjectName("warn"); self.ga_warn.setWordWrap(True); self.ga_warn.hide()
        lay.addWidget(self.ga_warn)

        load = QHBoxLayout(); load.setSpacing(6); load2 = QHBoxLayout(); load2.setSpacing(6)
        self.demo_box = QComboBox()
        for r in self.demo.itertuples():
            self.demo_box.addItem(f"{r.sample_id}  ·  {r.ga_sample:.1f} wk", r.sample_id)
        b_demo = QPushButton("Load demo patient"); b_demo.clicked.connect(self.load_demo)
        b_term = QPushButton("Typical term"); b_term.clicked.connect(lambda: self.load_typical("term"))
        b_sptd = QPushButton("Typical sPTD"); b_sptd.clicked.connect(lambda: self.load_typical("sptd"))
        b_csv = QPushButton("Import CSV…"); b_csv.clicked.connect(self.import_csv)
        b_reset = QPushButton("Reset"); b_reset.clicked.connect(self.reset_all)
        load.addWidget(self.demo_box, 1); load.addWidget(b_demo)
        for w in (b_term, b_sptd, b_csv):
            load2.addWidget(w)
        load2.addStretch(1); load2.addWidget(b_reset)
        lay.addLayout(load); lay.addLayout(load2)
        h = QLabel("Demo patients were held out of training, so the model has never seen them. "
                   "Values are log2 SomaLogic units; amber = outside the typical range (5th–95th percentile).")
        h.setObjectName("hint"); h.setWordWrap(True); lay.addWidget(h)

        self.filter = QLineEdit(); self.filter.setPlaceholderText("Search proteins…"); self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._apply_filter)
        lay.addWidget(self.filter)

        P = self.model.proteins
        self.table = QTableWidget(len(P), 4)
        self.table.setHorizontalHeaderLabels(["Protein", "Full name", "Value", "Typical range"])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(COL_PROT, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(COL_NAME, QHeaderView.Stretch)
        hh.setSectionResizeMode(COL_VAL, QHeaderView.Fixed); self.table.setColumnWidth(COL_VAL, 90)
        hh.setSectionResizeMode(COL_RANGE, QHeaderView.ResizeToContents)
        for i in range(len(P)):
            for c, txt in ((COL_PROT, self.model.labels[i]), (COL_NAME, P.name[i]), (COL_RANGE, f"{P.p05[i]:.2f} – {P.p95[i]:.2f}")):
                it = QTableWidgetItem(txt); it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                if c == COL_NAME:
                    it.setToolTip(P.name[i])
                self.table.setItem(i, c, it)
            v = QTableWidgetItem(); v.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(i, COL_VAL, v)
        self.table.itemChanged.connect(self._value_changed)
        lay.addWidget(self.table, 1)

        self.assess_btn = QPushButton("Assess risk"); self.assess_btn.setObjectName("primary")
        self.assess_btn.clicked.connect(self.assess)
        lay.addWidget(self.assess_btn)
        return f

    # ------------------------------------------------------------------ result side
    def _build_result(self):
        f, lay = card("Result")
        f.setMinimumWidth(560)
        self.res_stack = QStackedWidget()
        ph = QLabel("No assessment yet.\n\nLoad a demo patient or enter values,\nthen click  Assess risk.")
        ph.setObjectName("placeholder"); ph.setAlignment(Qt.AlignCenter)
        self.res_stack.addWidget(ph)

        body = QWidget(); body.setObjectName("resultBody"); bl = QVBoxLayout(body); bl.setContentsMargins(0, 0, 0, 0); bl.setSpacing(10)
        self.banner = QLabel(); self.banner.setAlignment(Qt.AlignCenter); self.banner.setWordWrap(True); bl.addWidget(self.banner)
        self.stale = QLabel("Values changed since this result. Click Assess risk to update."); self.stale.setObjectName("stale")
        self.stale.hide(); bl.addWidget(self.stale)
        mets = QHBoxLayout()
        self.m_prob, self.m_score, self.m_thr = Metric("Model probability of sPTD"), Metric("Risk score"), Metric("Decision threshold")
        for m in (self.m_prob, self.m_score, self.m_thr):
            mets.addWidget(m)
        bl.addLayout(mets)
        self.gauge = RiskGauge(self.model.threshold); bl.addWidget(self.gauge)
        t = QLabel("Why? The proteins that pushed this prediction up or down (SHAP)"); t.setObjectName("cardTitle"); bl.addWidget(t)
        self.chart = ChartCanvas(6.4, 4.4); self.chart.setMinimumWidth(10); bl.addWidget(self.chart, 1)
        self.chart_note = QLabel(); self.chart_note.setObjectName("hint"); self.chart_note.setWordWrap(True); bl.addWidget(self.chart_note)
        self.outcome = QLabel(); self.outcome.setObjectName("outcome"); self.outcome.setWordWrap(True); self.outcome.hide()
        bl.addWidget(self.outcome)
        btns = QHBoxLayout()
        self.pdf_btn = QPushButton("Export PDF report…"); self.pdf_btn.clicked.connect(self.export_pdf)
        self.reveal_btn = QPushButton("Reveal actual outcome"); self.reveal_btn.clicked.connect(self.reveal)
        btns.addWidget(self.pdf_btn); btns.addWidget(self.reveal_btn); btns.addStretch(1)
        bl.addLayout(btns)
        self.saved_lbl = QLabel(); self.saved_lbl.setObjectName("hint"); bl.addWidget(self.saved_lbl)

        scroll = QScrollArea(); scroll.setObjectName("resultScroll"); scroll.setWidgetResizable(True); scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); scroll.setWidget(body)
        self.res_stack.addWidget(scroll)
        lay.addWidget(self.res_stack, 1)
        return f

    # ------------------------------------------------------------------ values
    def set_values(self, values):
        self._loading = True
        for i, v in enumerate(values):
            self.table.item(i, COL_VAL).setText(f"{float(v):.3f}")
            self._color_row(i)
        self._loading = False

    def get_values(self):
        vals, bad = [], []
        for i in range(self.table.rowCount()):
            txt = self.table.item(i, COL_VAL).text().strip()
            try:
                v = float(txt)
                if not np.isfinite(v):
                    raise ValueError
                vals.append(v)
            except ValueError:
                bad.append(self.model.labels[i]); vals.append(np.nan)
        return np.array(vals), bad

    def _color_row(self, i):
        it = self.table.item(i, COL_VAL)
        P = self.model.proteins
        try:
            v = float(it.text())
            it.setBackground(AMBER if (v < P.p05[i] or v > P.p95[i]) else QColor(0, 0, 0, 0))
            it.setToolTip("Outside the typical range" if (v < P.p05[i] or v > P.p95[i]) else "")
        except ValueError:
            it.setBackground(RED); it.setToolTip("Not a number")

    def _value_changed(self, item):
        if self._loading or item.column() != COL_VAL:
            return
        self._color_row(item.row())
        if self.result is not None:
            self.stale.show()
        self.demo_truth = None
        self.reveal_btn.setEnabled(False)

    def _apply_filter(self, text):
        text = text.strip().lower()
        for i in range(self.table.rowCount()):
            hay = (self.table.item(i, COL_PROT).text() + " " + self.table.item(i, COL_NAME).text()).lower()
            self.table.setRowHidden(i, bool(text) and text not in hay)

    def _check_ga(self, v):
        self.ga_warn.setVisible(not (27 <= v <= 33))

    # ------------------------------------------------------------------ loaders
    def reset_values(self):
        self.set_values(self.model.proteins["median"].values)

    def reset_all(self):
        self.pid.clear(); self.notes.clear(); self.ga.setValue(30.0)
        self.reset_values(); self.demo_truth = None
        self.result = None; self.res_stack.setCurrentIndex(0)

    def load_demo(self):
        sid = self.demo_box.currentData()
        r = self.demo.set_index("sample_id").loc[sid]
        self.pid.setText(sid); self.ga.setValue(float(r.ga_sample))
        self.notes.setText("Demo patient (held out from training)")
        self.set_values(r[self.model.ids].astype(float).values)
        self.demo_truth = (r.group, float(r.ga_delivery))
        self._mark_loaded(f"Loaded demo patient {sid}")

    def load_typical(self, kind):
        col = "median_control" if kind == "term" else "median_sptd"
        self.pid.setText("typical_term" if kind == "term" else "typical_sptd"); self.ga.setValue(30.0)
        self.notes.setText("Median profile of " + ("term controls" if kind == "term" else "sPTD cases") + " in the training data")
        self.set_values(self.model.proteins[col].values)
        self.demo_truth = None
        self._mark_loaded("Loaded typical " + ("term" if kind == "term" else "sPTD") + " profile")

    def import_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import protein values", "", "CSV files (*.csv)")
        if not path:
            return
        try:
            df = pd.read_csv(path)
        except Exception as e:
            QMessageBox.critical(self, "Could not read file", f"This file could not be read as CSV:\n{e}")
            return
        if df.empty:
            QMessageBox.warning(self, "Empty file", "The file has no rows.")
            return
        prep = self.model.prepare(df)
        row = 0
        if len(df) > 1:
            item, ok = QInputDialog.getItem(self, "Choose a row", "The file has several women. Which one?", prep.sample_ids, 0, False)
            if not ok:
                return
            row = prep.sample_ids.index(item)
        missing = prep.filled.get(prep.sample_ids[row], [])
        if len(missing) == len(self.model.ids):
            QMessageBox.warning(self, "No protein columns found",
                                "None of the 50 protein columns were found. Use SomaLogic IDs (e.g. SL016555) or gene symbols "
                                "(e.g. PDE11A) as column headers; see Batch screening → Save template.")
            return
        self.pid.setText(prep.sample_ids[row])
        ga_col = next((c for c in df.columns if str(c).lower() in ("ga_sample", "ga", "gestational_age")), None)
        if ga_col is not None and pd.notna(df[ga_col].iloc[row]):
            self.ga.setValue(float(df[ga_col].iloc[row]))
        self.notes.setText("Imported from CSV")
        self.set_values(prep.raw[row]); self.demo_truth = None
        if missing:
            QMessageBox.information(self, "Some proteins missing",
                                    f"{len(missing)} protein(s) were missing and were set to the cohort median:\n" + ", ".join(missing))
        self._mark_loaded(f"Imported {prep.sample_ids[row]} from CSV")

    def load_record(self, rec):
        self.pid.setText(rec["patient_id"]); self.notes.setText(rec["notes"] or "")
        if rec["ga_sample"]:
            self.ga.setValue(rec["ga_sample"])
        self.set_values(rec["values"]); self.demo_truth = None
        self._run(save=False)
        self.saved_lbl.setText(f"Opened from history (record #{rec['id']}, assessed {rec['created_at'].replace('T', ' ')})")

    def _mark_loaded(self, msg):
        if self.result is not None:
            self.stale.show()
        self.reveal_btn.setEnabled(self.demo_truth is not None)
        self.status.emit(msg)

    # ------------------------------------------------------------------ assess
    def assess(self):
        self._run(save=True)

    def _run(self, save):
        values, bad = self.get_values()
        if bad:
            QMessageBox.warning(self, "Invalid values", "These proteins do not have a valid number:\n" + ", ".join(bad))
            return
        pid = self.pid.text().strip() or "unnamed"
        prep = self.model.prepare_values(values, pid)
        self.result = res = self.model.assess(prep)
        self.res_stack.setCurrentIndex(1); self.stale.hide(); self.outcome.hide()
        if res.high_risk:
            self.banner.setObjectName("bannerHigh"); self.banner.setText("HIGHER RISK of spontaneous preterm delivery")
        else:
            self.banner.setObjectName("bannerLow"); self.banner.setText("LOWER RISK of spontaneous preterm delivery")
        self.banner.style().unpolish(self.banner); self.banner.style().polish(self.banner)
        self.m_prob.set(f"{res.probability:.0%}"); self.m_score.set(f"{res.risk_score:+.2f}"); self.m_thr.set(f"{self.model.threshold:+.2f}")
        self.gauge.set_score(res.risk_score)
        shap_figure(res.contributions, n=12, fig=self.chart.figure); self.chart.draw()
        self.chart_note.setText(f"Bars add up exactly to the risk score, starting from the average training woman ({res.base:+.2f}). "
                                f"Probability is relative to the study cohort ({self.model.base_rate:.0%} preterm), not a population risk.")
        self.reveal_btn.setVisible(True); self.reveal_btn.setEnabled(self.demo_truth is not None)
        if save:
            top = ", ".join(f"{r.label} {'↑' if r.contribution > 0 else '↓'}" for r in res.contributions.head(3).itertuples())
            rid = self.store.add(pid, values, res.risk_score, res.probability, res.high_risk, top, self.notes.text().strip(),
                                 self.ga.value(), "demo" if self.demo_truth else "manual")
            self.saved_lbl.setText(f"Saved to Patient history as record #{rid}.")
            self.history_changed.emit()
            self.status.emit(f"Assessed {pid}: {'higher' if res.high_risk else 'lower'} risk (saved as #{rid})")

    def reveal(self):
        if not self.demo_truth:
            return
        grp, ga_del = self.demo_truth
        txt = "spontaneous preterm delivery" if grp == "sPTD" else "term delivery (control)"
        ok = (grp == "sPTD") == bool(self.result and self.result.high_risk)
        self.outcome.setText(f"<b>Actual outcome:</b> {txt} at {ga_del:.1f} weeks. "
                             f"The model's call was <b>{'correct' if ok else 'not correct'}</b>.")
        self.outcome.show()

    def export_pdf(self):
        if self.result is None:
            return
        pid = self.pid.text().strip() or "unnamed"
        path, _ = QFileDialog.getSaveFileName(self, "Save PDF report", f"PTB_report_{pid}.pdf", "PDF files (*.pdf)")
        if not path:
            return
        if not path.lower().endswith(".pdf"):
            path += ".pdf"
        write_pdf_report(path, self.model, self.result, pid, self.notes.text().strip(), self.ga.value())
        self.status.emit(f"PDF report saved: {path}")
        QMessageBox.information(self, "Report saved", f"PDF report saved to:\n{path}")
