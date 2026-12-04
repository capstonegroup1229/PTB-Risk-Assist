"""Batch screening: score a whole CSV (one woman per row), export results, save to history, open one in detail."""
import shutil

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
                               QProgressDialog, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .style import HIGH, LOW
from .widgets import card, page_header

HEAD = ["Sample ID", "Result", "Probability", "Risk score", "Top drivers", "Missing filled"]
MAX_ROWS = 2000


class BatchPage(QWidget):
    open_values = Signal(str, object)      # sample_id, values
    status = Signal(str)
    history_changed = Signal()

    def __init__(self, model, store, demo_path, template_path):
        super().__init__()
        self.model, self.store, self.demo_path, self.template_path = model, store, demo_path, template_path
        self.prep, self.out = None, None
        root = QVBoxLayout(self); root.setContentsMargins(24, 20, 24, 20); root.setSpacing(12)
        root.addWidget(page_header("Batch screening",
                                   "Score many women at once from a CSV file: one row per woman, one column per protein "
                                   "(SomaLogic IDs like SL016555 or gene symbols like PDE11A), optional sample_id column."))
        f, lay = card()
        top = QHBoxLayout()
        b_imp = QPushButton("Import CSV…"); b_imp.setObjectName("primary"); b_imp.clicked.connect(self.import_csv)
        b_demo = QPushButton("Load demo patients"); b_demo.clicked.connect(lambda: self.run_file(str(self.demo_path)))
        b_tmpl = QPushButton("Save input template…"); b_tmpl.clicked.connect(self.save_template)
        top.addWidget(b_imp); top.addWidget(b_demo); top.addWidget(b_tmpl); top.addStretch(1)
        lay.addLayout(top)
        self.info = QLabel("No file loaded."); self.info.setObjectName("hint"); self.info.setWordWrap(True)
        lay.addWidget(self.info)

        self.table = QTableWidget(0, len(HEAD)); self.table.setHorizontalHeaderLabels(HEAD)
        self.table.verticalHeader().setVisible(False); self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers); self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        hh = self.table.horizontalHeader()
        for c in range(len(HEAD)):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.setSortingEnabled(False)
        self.table.doubleClicked.connect(lambda _: self.open_selected())
        lay.addWidget(self.table, 1)

        bottom = QHBoxLayout()
        self.b_open = QPushButton("Open selected in assessment"); self.b_open.clicked.connect(self.open_selected)
        self.b_save = QPushButton("Save all to history"); self.b_save.clicked.connect(self.save_all)
        self.b_exp = QPushButton("Export results CSV…"); self.b_exp.clicked.connect(self.export)
        for b in (self.b_open, self.b_save, self.b_exp):
            b.setEnabled(False); bottom.addWidget(b)
        bottom.addStretch(1)
        lay.addLayout(bottom)
        root.addWidget(f, 1)

    def import_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import CSV", "", "CSV files (*.csv)")
        if path:
            self.run_file(path)

    def save_template(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save input template", "input_template.csv", "CSV files (*.csv)")
        if path:
            shutil.copyfile(self.template_path, path)
            self.status.emit(f"Template saved: {path}")

    def run_file(self, path):
        try:
            df = pd.read_csv(path)
        except Exception as e:
            QMessageBox.critical(self, "Could not read file", f"This file could not be read as CSV:\n{e}")
            return
        if df.empty:
            QMessageBox.warning(self, "Empty file", "The file has no rows."); return
        if len(df) > MAX_ROWS:
            QMessageBox.warning(self, "File too large", f"Please use at most {MAX_ROWS} rows per file."); return
        prep = self.model.prepare(df)
        if all(len(v) == len(self.model.ids) for v in prep.filled.values()) and len(prep.filled) == len(df):
            QMessageBox.warning(self, "No protein columns found",
                                "None of the 50 protein columns were found. Save the input template to see the expected columns.")
            return
        scores, probs = self.model.score(prep.Z)
        dlg = QProgressDialog("Explaining predictions…", "Skip explanations", 0, len(df), self)
        dlg.setWindowModality(Qt.WindowModal); dlg.setMinimumDuration(400)
        drivers = []
        for i in range(len(df)):
            if dlg.wasCanceled():
                drivers += [""] * (len(df) - i); break
            sv, _ = self.model.explain(prep.Z[[i]])
            drivers.append(self.model.top_drivers(sv[0]))
            dlg.setValue(i + 1); QApplication.processEvents()
        dlg.close()
        self.prep = prep
        self.out = pd.DataFrame({"sample_id": prep.sample_ids,
                                 "result": np.where(scores >= self.model.threshold, "Higher risk", "Lower risk"),
                                 "probability": probs.round(3), "risk_score": scores.round(3), "top_drivers": drivers,
                                 "missing_filled": [len(prep.filled.get(s, [])) for s in prep.sample_ids]})
        self._fill_table()
        n_high = int((scores >= self.model.threshold).sum())
        msg = f"{len(df)} women scored from {path.split('/')[-1]}: {n_high} higher risk, {len(df) - n_high} lower risk."
        if prep.filled:
            msg += f"  {len(prep.filled)} row(s) had missing proteins, filled with the cohort median (less reliable)."
        if prep.unmatched_columns:
            msg += f"  Ignored {len(prep.unmatched_columns)} unused column(s)."
        self.info.setText(msg); self.status.emit(msg)
        for b in (self.b_open, self.b_save, self.b_exp):
            b.setEnabled(True)

    def _fill_table(self):
        o = self.out
        self.table.setRowCount(len(o))
        for i, r in enumerate(o.itertuples()):
            cells = [r.sample_id, r.result, f"{r.probability:.0%}", f"{r.risk_score:+.2f}", r.top_drivers, str(r.missing_filled)]
            for c, txt in enumerate(cells):
                it = QTableWidgetItem(txt)
                if c == 1:
                    it.setForeground(QColor(HIGH if r.result == "Higher risk" else LOW))
                    f = it.font(); f.setBold(True); it.setFont(f)
                if c in (2, 3, 5):
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(i, c, it)

    def open_selected(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            QMessageBox.information(self, "Select a row", "Select a row first."); return
        i = rows[0].row()
        self.open_values.emit(self.out.sample_id[i], self.prep.raw[i])

    def save_all(self):
        for i, r in enumerate(self.out.itertuples()):
            self.store.add(r.sample_id, self.prep.raw[i], r.risk_score, r.probability, r.result == "Higher risk", r.top_drivers,
                           "Batch screening", None, "batch")
        self.history_changed.emit(); self.status.emit(f"Saved {len(self.out)} assessments to history")
        QMessageBox.information(self, "Saved", f"Saved {len(self.out)} assessments to Patient history.")

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export results", "ptb_batch_results.csv", "CSV files (*.csv)")
        if path:
            self.out.to_csv(path, index=False); self.status.emit(f"Results exported: {path}")
