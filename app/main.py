"""
PTB Risk Assist: desktop app for preterm birth risk from maternal plasma proteins.
Run:  python main.py
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")
import matplotlib  # noqa: E402

matplotlib.use("QtAgg")
import pandas as pd  # noqa: E402
from PySide6.QtCore import QStandardPaths  # noqa: E402
from PySide6.QtGui import QIcon  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from ptb.core import PTBModel  # noqa: E402
from ptb.storage import HistoryStore  # noqa: E402
from ptb.ui.main_window import APP_NAME, MainWindow  # noqa: E402
from ptb.ui.style import QSS  # noqa: E402

BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))   # works from source and from the packaged app
MODEL_DIR = BASE / "model"


def selftest():
    """Check the model loads and predicts, without opening a window:  python main.py --selftest"""
    model = PTBModel(MODEL_DIR / "ptb_detroit_model.joblib")
    demo = pd.read_csv(MODEL_DIR / "demo_patients.csv")
    prep = model.prepare(demo.drop(columns=["group", "ga_sample", "ga_delivery"]))
    calls = [model.assess(prep, i).high_risk for i in range(len(demo))]
    correct = sum(c == (g == "sPTD") for c, g in zip(calls, demo.group))
    print(f"Model OK: loaded from {MODEL_DIR}; {correct}/{len(demo)} demo patients classified correctly")
    import tempfile
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(QSS)
    win = MainWindow(model, HistoryStore(Path(tempfile.mkdtemp()) / "selftest.db"), demo,
                     MODEL_DIR / "demo_patients.csv", MODEL_DIR / "input_template.csv")
    win.show(); app.processEvents()
    win.assess.load_demo(); win.assess._run(save=False); app.processEvents()
    print(f"Window OK: opened and assessed {win.assess.pid.text()} -> "
          f"{'higher' if win.assess.result.high_risk else 'lower'} risk")
    win.close()
    print("PTB Risk Assist self-test passed")
    return 0


def main():
    if "--selftest" in sys.argv:
        return selftest()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME); app.setOrganizationName("PTBRiskAssist")
    app.setStyle("Fusion"); app.setStyleSheet(QSS)
    icon = BASE / "assets" / "icon.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    try:
        model = PTBModel(MODEL_DIR / "ptb_detroit_model.joblib")
        demo = pd.read_csv(MODEL_DIR / "demo_patients.csv")
    except Exception as e:
        QMessageBox.critical(None, APP_NAME, f"Could not load the model files from\n{MODEL_DIR}\n\n{type(e).__name__}: {e}\n\n"
                                             "If you changed package versions, run:  python export_model.py")
        return 1
    data_dir = Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation))
    store = HistoryStore(data_dir / "history.db")
    win = MainWindow(model, store, demo, MODEL_DIR / "demo_patients.csv", MODEL_DIR / "input_template.csv")
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
