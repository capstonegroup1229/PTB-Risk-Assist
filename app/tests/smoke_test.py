"""
End-to-end smoke test (no screen needed):  QT_QPA_PLATFORM=offscreen python tests/smoke_test.py
Loads the app, runs every screen's main actions, writes a PDF and screenshots to tests/out/.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["QT_API"] = "pyside6"
import matplotlib

matplotlib.use("QtAgg")
import numpy as np
import pandas as pd
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ptb.core import PTBModel  # noqa: E402
from ptb.storage import HistoryStore  # noqa: E402
from ptb.ui.main_window import MainWindow  # noqa: E402
from ptb.ui.style import QSS  # noqa: E402

OUT = ROOT / "tests" / "out"; OUT.mkdir(parents=True, exist_ok=True)
tmp = Path(tempfile.mkdtemp())

# no blocking dialogs during the test
QMessageBox.information = staticmethod(lambda *a, **k: QMessageBox.Ok)
QMessageBox.warning = staticmethod(lambda *a, **k: (print("  WARNING dialog:", a[2][:90]), QMessageBox.Ok)[1])
QMessageBox.critical = staticmethod(lambda *a, **k: (print("  CRITICAL dialog:", a[2][:90]), QMessageBox.Ok)[1])
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)

app = QApplication(sys.argv); app.setStyle("Fusion"); app.setStyleSheet(QSS)
model = PTBModel(ROOT / "model" / "ptb_detroit_model.joblib")
demo = pd.read_csv(ROOT / "model" / "demo_patients.csv")
store = HistoryStore(tmp / "history.db")
w = MainWindow(model, store, demo, ROOT / "model" / "demo_patients.csv", ROOT / "model" / "input_template.csv")
w.resize(1440, 900); w.show(); app.processEvents()
a = w.assess
checks = []


def check(name, ok):
    checks.append((name, bool(ok))); print(("PASS " if ok else "FAIL ") + name)


def shot(name):
    app.processEvents(); w.grab().save(str(OUT / f"{name}.png"))


shot("0_start")
# 1. demo patients: every one assessed, saved, revealed
correct = 0
for i in range(a.demo_box.count()):
    a.demo_box.setCurrentIndex(i); a.load_demo(); a.assess(); a.reveal()
    truth = demo.group[i] == "sPTD"
    correct += int(truth == a.result.high_risk)
    if i == 1:
        shot("1_assess_demo_sptd")
check("all 10 demo patients assessed and saved", store.count() == 10)
print(f"  demo patients correct: {correct}/10")
check("reveal shows outcome", "Actual outcome" in a.outcome.text())

# 2. SHAP additivity in the app
res = a.result
check("SHAP bars add up to risk score", abs(res.base + res.contributions.contribution.sum() - res.risk_score) < 1e-9)

# 3. typical profiles
a.load_typical("term"); a.assess(); term_high = a.result.high_risk
a.load_typical("sptd"); a.assess(); sptd_high = a.result.high_risk
check("typical term -> lower risk, typical sPTD -> higher risk", (not term_high) and sptd_high)

# 4. edit a value -> stale banner; invalid value rejected
a.table.item(0, 2).setText("15.5"); app.processEvents()
check("editing marks result stale", a.stale.isVisibleTo(a))
n_before = store.count()
a.table.item(1, 2).setText("abc"); a.assess()
check("non-numeric value blocks assessment", store.count() == n_before)
a.table.item(1, 2).setText("9.0"); a.ga.setValue(36); a.assess(); app.processEvents()
check("GA outside 27-33 shows warning", a.ga_warn.isVisibleTo(a))
shot("2_assess_edited")

# 5. PDF export
pdf = tmp / "report.pdf"
QFileDialog.getSaveFileName = staticmethod(lambda *a_, **k: (str(pdf), ""))
a.export_pdf()
check("PDF report written", pdf.exists() and pdf.stat().st_size > 20000)
os.replace(pdf, OUT / "example_report.pdf")

# 6. import CSV for one patient (gene-symbol headers, one missing protein, 2 rows)
csvp = tmp / "one.csv"
d = demo[["sample_id"] + model.ids].head(2).copy()
dup = model.proteins.gene.duplicated(keep=False)
d.columns = ["sample_id"] + [model.ids[i] if dup[i] else model.proteins.gene[i] for i in range(50)]
d = d.drop(columns=d.columns[5]); d.to_csv(csvp, index=False)
QFileDialog.getOpenFileName = staticmethod(lambda *a_, **k: (str(csvp), ""))
QInputDialog.getItem = staticmethod(lambda *a_, **k: (d.sample_id.iloc[1], True))
a.import_csv()
check("CSV import picks chosen row", a.pid.text() == d.sample_id.iloc[1])
vals, bad = a.get_values()
check("missing protein filled with median", not bad and np.isclose(vals[4], model.proteins["median"][4], atol=1e-3))

# 7. batch screening
b = w.batch
w.show_page(2); b.run_file(str(ROOT / "model" / "demo_patients.csv"))
check("batch scores 10 rows", b.table.rowCount() == 10 and b.out.top_drivers.str.len().min() > 0)
shot("3_batch")
before = store.count(); b.save_all()
check("batch save-all adds 10 records", store.count() == before + 10)
bad_csv = tmp / "bad.csv"; pd.DataFrame({"x": [1, 2], "y": [3, 4]}).to_csv(bad_csv, index=False)
b.run_file(str(bad_csv))                                       # should warn, keep previous table
check("bad CSV rejected without crash", b.table.rowCount() == 10)
outcsv = tmp / "res.csv"
QFileDialog.getSaveFileName = staticmethod(lambda *a_, **k: (str(outcsv), ""))
b.export(); check("batch results exported", pd.read_csv(outcsv).shape[0] == 10)
b.table.selectRow(3); b.open_selected()
check("open batch row in assessment", w.pages.currentIndex() == 0 and a.result is not None)

# 8. history
w.show_page(1); h = w.history
check("history lists all records", h.table.rowCount() == store.count())
h.search.setText("demo_"); app.processEvents()
n_demo = h.table.rowCount()
check("history search filters", 0 < n_demo < store.count())
shot("4_history")
h.table.selectRow(0); h._open()
check("open record from history", w.pages.currentIndex() == 0 and a.pid.text().startswith("demo_"))
w.show_page(1); h.search.clear(); app.processEvents(); h.table.selectRow(0)
QFileDialog.getSaveFileName = staticmethod(lambda *a_, **k: (str(tmp / "hist.csv"), ""))
h._csv(); check("history CSV export", pd.read_csv(tmp / "hist.csv").shape[0] == store.count())
before = store.count(); h.table.selectRow(0); h._delete()
check("delete record", store.count() == before - 1)

# 9. about
w.show_page(3); shot("5_about")
w.show_page(0); shot("6_assess_final")

print(f"\n{sum(ok for _, ok in checks)}/{len(checks)} checks passed; screenshots + example_report.pdf in {OUT}")
sys.exit(0 if all(ok for _, ok in checks) else 1)
