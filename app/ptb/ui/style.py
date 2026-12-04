PRIMARY = "#0f766e"
HIGH = "#c0392b"
LOW = "#2e86c1"

QSS = """
QWidget { font-family: "Helvetica Neue", "Segoe UI", Arial, sans-serif; font-size: 13px; color: #1e293b; }
QMainWindow, QWidget#content { background: #f1f5f9; }
QWidget#sidebar { background: #0f172a; }
QLabel#appTitle { color: white; font-size: 19px; font-weight: 700; }
QLabel#appSubtitle { color: #94a3b8; font-size: 11px; }
QLabel#sideFoot { color: #64748b; font-size: 10px; }
QWidget#sidebar QPushButton { color: #cbd5e1; background: transparent; border: none; text-align: left;
    padding: 11px 16px; border-radius: 8px; font-size: 14px; }
QWidget#sidebar QPushButton:hover { background: #1e293b; color: white; }
QWidget#sidebar QPushButton:checked { background: #0f766e; color: white; font-weight: 600; }

QLabel#pageTitle { font-size: 22px; font-weight: 700; color: #0f172a; }
QLabel#pageSubtitle { color: #64748b; font-size: 12px; }
QFrame#card { background: white; border: 1px solid #e2e8f0; border-radius: 12px; }
QLabel#cardTitle { font-size: 15px; font-weight: 600; color: #0f172a; }
QLabel#hint { color: #64748b; font-size: 11px; }
QLabel#warn { color: #b45309; font-size: 11px; }
QLabel#placeholder { color: #94a3b8; font-size: 14px; }

QPushButton { background: white; border: 1px solid #cbd5e1; border-radius: 8px; padding: 7px 14px; }
QPushButton:hover { background: #f8fafc; border-color: #94a3b8; }
QPushButton:disabled { color: #94a3b8; background: #f8fafc; }
QPushButton#primary { background: #0f766e; color: white; border: none; font-weight: 600; padding: 10px 20px; font-size: 14px; }
QPushButton#primary:hover { background: #115e59; }
QPushButton#primary:disabled { background: #94a3b8; }
QPushButton#danger { color: #b91c1c; }

QLineEdit, QDoubleSpinBox, QComboBox { background: white; border: 1px solid #cbd5e1; border-radius: 7px; padding: 6px 8px; }
QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: #0f766e; }

QTableWidget { background: white; border: 1px solid #e2e8f0; border-radius: 8px; gridline-color: #eef2f7;
    selection-background-color: #ccfbf1; selection-color: #0f172a; alternate-background-color: #f8fafc; }
QHeaderView::section { background: #f8fafc; border: none; border-bottom: 1px solid #e2e8f0; padding: 7px;
    font-weight: 600; color: #475569; }
QTextBrowser { background: white; border: none; }
QScrollArea#resultScroll, QWidget#resultBody { background: white; }

QLabel#bannerHigh { background: #fdecea; color: #b42318; border-radius: 10px; font-size: 20px; font-weight: 700; padding: 14px; }
QLabel#bannerLow { background: #e8f3fb; color: #1d6fa5; border-radius: 10px; font-size: 20px; font-weight: 700; padding: 14px; }
QLabel#metricValue { font-size: 22px; font-weight: 700; color: #0f172a; }
QLabel#metricLabel { color: #64748b; font-size: 11px; }
QFrame#metric { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; }
QLabel#stale { background: #fef3c7; color: #92400e; border-radius: 8px; padding: 8px; }
QLabel#outcome { background: #f1f5f9; border-radius: 8px; padding: 8px; }

QStatusBar { background: white; color: #475569; border-top: 1px solid #e2e8f0; }
QMenuBar { background: white; }
"""
