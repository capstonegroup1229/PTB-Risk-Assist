"""Main window: sidebar navigation + the four screens, menu bar and status bar."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QStackedWidget,
                               QVBoxLayout, QWidget)

from .about_page import AboutPage
from .assess_page import AssessPage
from .batch_page import BatchPage
from .history_page import HistoryPage

APP_NAME = "PTB Risk Assist"
VERSION = "1.0"


class MainWindow(QMainWindow):
    def __init__(self, model, store, demo, demo_path, template_path):
        super().__init__()
        self.model, self.store = model, store
        self.setWindowTitle(f"{APP_NAME} — preterm birth risk from maternal blood proteins")
        self.resize(1360, 860); self.setMinimumSize(1180, 760)

        self.assess = AssessPage(model, store, demo)
        self.history = HistoryPage(model, store)
        self.batch = BatchPage(model, store, demo_path, template_path)
        self.about = AboutPage(model)
        self.pages = QStackedWidget()
        for p in (self.assess, self.history, self.batch, self.about):
            self.pages.addWidget(p)

        # sidebar
        side = QWidget(); side.setObjectName("sidebar"); side.setFixedWidth(230)
        sl = QVBoxLayout(side); sl.setContentsMargins(14, 20, 14, 16); sl.setSpacing(4)
        t = QLabel("🩺 " + APP_NAME); t.setObjectName("appTitle")
        s = QLabel("Preterm birth risk from\nmaternal plasma proteins"); s.setObjectName("appSubtitle")
        sl.addWidget(t); sl.addWidget(s); sl.addSpacing(22)
        self.nav = QButtonGroup(self); self.nav.setExclusive(True)
        for i, (txt, key) in enumerate([("＋  New assessment", "Ctrl+1"), ("🗂  Patient history", "Ctrl+2"),
                                        ("📄  Batch screening", "Ctrl+3"), ("ℹ  About the model", "Ctrl+4")]):
            b = QPushButton(txt); b.setCheckable(True); b.setCursor(Qt.PointingHandCursor); b.setShortcut(QKeySequence(key))
            b.setToolTip(key.replace("Ctrl", "Ctrl/⌘"))
            self.nav.addButton(b, i); sl.addWidget(b)
        self.nav.idClicked.connect(self.show_page)
        sl.addStretch(1)
        foot = QLabel(f"Version {VERSION} · research prototype\nNot for clinical use"); foot.setObjectName("sideFoot")
        sl.addWidget(foot)

        content = QWidget(); content.setObjectName("content")
        cl = QVBoxLayout(content); cl.setContentsMargins(0, 0, 0, 0); cl.addWidget(self.pages)
        central = QWidget(); hl = QHBoxLayout(central); hl.setContentsMargins(0, 0, 0, 0); hl.setSpacing(0)
        hl.addWidget(side); hl.addWidget(content, 1)
        self.setCentralWidget(central)

        # wiring
        for p in (self.assess, self.history, self.batch):
            p.status.connect(self.flash)
        self.assess.history_changed.connect(self._history_changed)
        self.batch.history_changed.connect(self._history_changed)
        self.history.history_changed.connect(self._update_status)
        self.history.open_record.connect(self.open_record)
        self.batch.open_values.connect(self.open_values)

        self._menus()
        self.perm = QLabel(); self.statusBar().addPermanentWidget(self.perm)
        self._update_status()
        self.show_page(0)

    def _menus(self):
        mb = self.menuBar()
        fm = mb.addMenu("&File")
        for txt, key, fn in [("New assessment", "Ctrl+N", lambda: (self.assess.reset_all(), self.show_page(0))),
                             ("Import CSV for one patient…", "Ctrl+O", lambda: (self.show_page(0), self.assess.import_csv())),
                             ("Batch screening from CSV…", "Ctrl+B", lambda: (self.show_page(2), self.batch.import_csv())),
                             ("Export PDF report…", "Ctrl+P", self.assess.export_pdf)]:
            a = QAction(txt, self); a.setShortcut(QKeySequence(key)); a.triggered.connect(fn); fm.addAction(a)
        fm.addSeparator()
        q = QAction("Quit", self); q.setShortcut(QKeySequence.Quit); q.triggered.connect(self.close); fm.addAction(q)
        hm = mb.addMenu("&Help")
        a = QAction("About the model", self); a.triggered.connect(lambda: self.show_page(3)); hm.addAction(a)
        a = QAction(f"About {APP_NAME}", self); a.triggered.connect(self._about_box); hm.addAction(a)

    def _about_box(self):
        QMessageBox.about(self, APP_NAME,
                          f"<b>{APP_NAME} {VERSION}</b><br>Capstone project: preterm birth prediction from maternal multi-omics."
                          f"<br><br>Model: Random Forest + Extra Trees on 50 plasma proteins (AUROC "
                          f"{self.model.meta['benchmark']['ours_auroc']}).<br>History database:<br><code>{self.store.path}</code>"
                          "<br><br><b>Research prototype: not for clinical use.</b>")

    def show_page(self, i):
        self.pages.setCurrentIndex(i)
        self.nav.button(i).setChecked(True)
        if i == 1:
            self.history.refresh()

    def open_record(self, rid):
        rec = self.store.get(rid)
        if rec:
            self.assess.load_record(rec); self.show_page(0)

    def open_values(self, sid, values):
        a = self.assess
        a.pid.setText(sid); a.notes.setText("From batch screening"); a.set_values(values); a.demo_truth = None
        a._run(save=False); a.saved_lbl.setText("Opened from batch screening (not yet saved; click Assess risk to save).")
        self.show_page(0)

    def _history_changed(self):
        self.history.refresh(); self._update_status()

    def _update_status(self):
        self.perm.setText(f"Model: RF + Extra Trees · 50 proteins · AUROC {self.model.meta['benchmark']['ours_auroc']}   |   "
                          f"History: {self.store.count()} records  ")

    def flash(self, msg):
        self.statusBar().showMessage(msg, 8000)
