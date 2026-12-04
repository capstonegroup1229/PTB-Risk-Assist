"""Reusable widgets: card frame, page header, metric box, risk gauge and a matplotlib chart canvas."""
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout, QWidget

from .style import HIGH, LOW


def card(title=None):
    f = QFrame(); f.setObjectName("card")
    lay = QVBoxLayout(f); lay.setContentsMargins(18, 16, 18, 16); lay.setSpacing(10)
    if title:
        t = QLabel(title); t.setObjectName("cardTitle"); lay.addWidget(t)
    return f, lay


def page_header(title, subtitle):
    w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(0, 0, 0, 6); lay.setSpacing(2)
    t = QLabel(title); t.setObjectName("pageTitle")
    s = QLabel(subtitle); s.setObjectName("pageSubtitle"); s.setWordWrap(True)
    lay.addWidget(t); lay.addWidget(s)
    return w


class Metric(QFrame):
    def __init__(self, label):
        super().__init__(); self.setObjectName("metric")
        lay = QVBoxLayout(self); lay.setContentsMargins(12, 8, 12, 8); lay.setSpacing(0)
        self.value = QLabel("—"); self.value.setObjectName("metricValue")
        l = QLabel(label); l.setObjectName("metricLabel")
        lay.addWidget(self.value); lay.addWidget(l)

    def set(self, text):
        self.value.setText(text)


class RiskGauge(QWidget):
    """Horizontal scale from lower to higher risk, with the decision threshold and a marker for the patient's score."""

    def __init__(self, threshold, lo=-2.5, hi=2.5):
        super().__init__()
        self.threshold, self.lo, self.hi, self.score = threshold, lo, hi, None
        self.setMinimumHeight(74)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_score(self, s):
        self.score = s
        self.update()

    def _x(self, v, left, width):
        v = min(max(v, self.lo), self.hi)
        return left + (v - self.lo) / (self.hi - self.lo) * width

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        left, width, top, bar_h = 10, self.width() - 20, 26, 14
        grad = QLinearGradient(left, 0, left + width, 0)
        grad.setColorAt(0.0, QColor(LOW)); grad.setColorAt(0.5, QColor("#e2e8f0")); grad.setColorAt(1.0, QColor(HIGH))
        path = QPainterPath(); path.addRoundedRect(QRectF(left, top, width, bar_h), 7, 7)
        p.fillPath(path, grad)
        tx = self._x(self.threshold, left, width)
        p.setPen(QPen(QColor("#0f172a"), 1.5, Qt.DashLine)); p.drawLine(QPointF(tx, top - 6), QPointF(tx, top + bar_h + 6))
        f = QFont(); f.setPointSize(9); p.setFont(f); p.setPen(QColor("#64748b"))
        p.drawText(QRectF(left, top + bar_h + 8, 120, 16), Qt.AlignLeft, "lower risk")
        p.drawText(QRectF(left + width - 120, top + bar_h + 8, 120, 16), Qt.AlignRight, "higher risk")
        p.drawText(QRectF(tx - 60, top + bar_h + 8, 120, 16), Qt.AlignHCenter, "threshold")
        if self.score is not None:
            x = self._x(self.score, left, width)
            col = QColor(HIGH if self.score >= self.threshold else LOW)
            tri = QPainterPath(); tri.moveTo(x - 8, 4); tri.lineTo(x + 8, 4); tri.lineTo(x, top - 2); tri.closeSubpath()
            p.fillPath(tri, col)
            p.setPen(QPen(col, 3)); p.drawLine(QPointF(x, top), QPointF(x, top + bar_h))
        p.end()


class ChartCanvas(FigureCanvasQTAgg):
    def __init__(self, width=6.4, height=4.6):
        self.figure = Figure(figsize=(width, height), dpi=100)
        super().__init__(self.figure)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumHeight(int(height * 70))
