"""Patient history: every saved assessment, searchable; reopen, export PDF/CSV, delete."""
import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..report import write_pdf_report
from .style import HIGH, LOW
from .widgets import card, page_header

HEAD = ["#", "Assessed", "Patient ID", "GA (wk)", "Result", "Probability", "Risk score", "Top drivers", "Notes"]


class HistoryPage(QWidget):
    open_record = Signal(int)
    status = Signal(str)
    history_changed = Signal()

    def __init__(self, model, store):
        super().__init__()
        self.model, self.store = model, store
        root = QVBoxLayout(self); root.setContentsMargins(24, 20, 24, 20); root.setSpacing(12)
        root.addWidget(page_header("Patient history", "Every assessment is saved on this computer. Double-click a row to reopen it."))
        f, lay = card()
        top = QHBoxLayout()
        self.search = QLineEdit(); self.search.setPlaceholderText("Search patient ID, notes or protein…"); self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.refresh)
        self.count = QLabel(); self.count.setObjectName("hint")
        top.addWidget(self.search, 1); top.addWidget(self.count)
        lay.addLayout(top)

        self.table = QTableWidget(0, len(HEAD)); self.table.setHorizontalHeaderLabels(HEAD)
        self.table.verticalHeader().setVisible(False); self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows); self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        hh = self.table.horizontalHeader()
        for c in range(len(HEAD)):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(7, QHeaderView.Stretch)
        self.table.doubleClicked.connect(lambda _: self._open())
        lay.addWidget(self.table, 1)

        btns = QHBoxLayout()
        b_open = QPushButton("Open in assessment"); b_open.clicked.connect(self._open)
        b_pdf = QPushButton("Export PDF report…"); b_pdf.clicked.connect(self._pdf)
        b_csv = QPushButton("Export all to CSV…"); b_csv.clicked.connect(self._csv)
        b_del = QPushButton("Delete"); b_del.setObjectName("danger"); b_del.clicked.connect(self._delete)
        for b in (b_open, b_pdf, b_csv):
            btns.addWidget(b)
        btns.addStretch(1); btns.addWidget(b_del)
        lay.addLayout(btns)
        root.addWidget(f, 1)
        self.refresh()

    def refresh(self):
        recs = self.store.list(self.search.text().strip())
        self.table.setRowCount(len(recs))
        for i, r in enumerate(recs):
            cells = [str(r["id"]), r["created_at"].replace("T", "  "), r["patient_id"],
                     f"{r['ga_sample']:.1f}" if r["ga_sample"] else "", "Higher risk" if r["high_risk"] else "Lower risk",
                     f"{r['probability']:.0%}", f"{r['risk_score']:+.2f}", r["top_drivers"] or "", r["notes"] or ""]
            for c, txt in enumerate(cells):
                it = QTableWidgetItem(txt)
                if c == 0:
                    it.setData(Qt.UserRole, r["id"])
                if c == 4:
                    it.setForeground(QColor(HIGH if r["high_risk"] else LOW))
                    f = it.font(); f.setBold(True); it.setFont(f)
                if c in (3, 5, 6):
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(i, c, it)
        self.count.setText(f"{len(recs)} of {self.store.count()} records")

    def _selected_id(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            QMessageBox.information(self, "Select a record", "Select a row first.")
            return None
        return self.table.item(rows[0].row(), 0).data(Qt.UserRole)

    def _open(self):
        rid = self._selected_id()
        if rid is not None:
            self.open_record.emit(rid)

    def _pdf(self):
        rid = self._selected_id()
        if rid is None:
            return
        rec = self.store.get(rid)
        path, _ = QFileDialog.getSaveFileName(self, "Save PDF report", f"PTB_report_{rec['patient_id']}.pdf", "PDF files (*.pdf)")
        if not path:
            return
        res = self.model.assess(self.model.prepare_values(rec["values"], rec["patient_id"]))
        write_pdf_report(path if path.lower().endswith(".pdf") else path + ".pdf", self.model, res, rec["patient_id"],
                         rec["notes"] or "", rec["ga_sample"], rec["created_at"])
        self.status.emit(f"PDF report saved: {path}")

    def _csv(self):
        recs = self.store.list()
        if not recs:
            QMessageBox.information(self, "Nothing to export", "There are no saved assessments yet.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export history", "ptb_history.csv", "CSV files (*.csv)")
        if not path:
            return
        rows = []
        for r in recs:
            vals = self.store.get(r["id"])["values"]
            rows.append({k: r[k] for k in ("id", "created_at", "patient_id", "ga_sample", "notes", "source", "probability", "risk_score",
                                           "top_drivers")} | {"result": "Higher risk" if r["high_risk"] else "Lower risk"}
                        | dict(zip(self.model.ids, vals)))
        pd.DataFrame(rows).to_csv(path, index=False)
        self.status.emit(f"Exported {len(rows)} records to {path}")

    def _delete(self):
        rid = self._selected_id()
        if rid is None:
            return
        if QMessageBox.question(self, "Delete record", f"Delete record #{rid}? This cannot be undone.") == QMessageBox.Yes:
            self.store.delete(rid)
            self.refresh(); self.history_changed.emit()
            self.status.emit(f"Deleted record #{rid}")
